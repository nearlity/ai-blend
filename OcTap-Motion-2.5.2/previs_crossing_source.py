"""Recover a cropped traveller entrance only when two disjoint source prompts follow his clothing."""

from pathlib import Path
import json
import numpy as np


def _read(path):
    try:
        return json.loads(Path(path).read_text("utf8"))
    except (OSError, ValueError):
        return {}


def _seed(image, box, all_boxes):
    import cv2

    H, W = image.shape[:2]
    l, t, r, b = box
    bw = max(1, r - l)
    bh = max(1, b - t)
    yy, xx = np.indices((H, W))
    x = (xx - l) / bw
    y = (yy - t) / bh
    mask = np.zeros((H, W), np.uint8)
    mask[(x > -0.14) & (x < 1.14) & (y > -0.06) & (y < 1.06)] = cv2.GC_PR_BGD
    inside = (x > 0.05) & (x < 0.95) & (y > -0.02) & (y < 1)
    mask[inside] = cv2.GC_PR_FGD
    sure = (x > 0.40) & (x < 0.62) & (y > 0.22) & (y < 0.62)
    rival = np.zeros_like(sure)
    for a, c, ab, cd in all_boxes:
        rival |= (xx >= a) & (xx <= ab) & (yy >= c) & (yy <= cd)
    if np.mean(rival[sure]) > 0.15:
        return
    mask[rival] = cv2.GC_BGD
    mask[sure & ~rival] = cv2.GC_FGD
    try:
        cv2.grabCut(image, mask, None, np.zeros((1, 65)), np.zeros((1, 65)), 3, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return
    _, labels = cv2.connectedComponents((mask % 2).astype("uint8"))
    vals, counts = np.unique(labels[sure], return_counts=True)
    best = vals[np.argmax(counts)]
    if not best:
        return
    return labels == best


def _track(seed_t, fg, images, gray, flows):
    import cv2

    H, W = fg.shape
    y, x = np.indices((H, W), dtype="float32")
    anchor = images[seed_t]
    lum = lambda im: cv2.cvtColor(im, cv2.COLOR_BGR2LAB).astype(float)
    ref_colors = lum(anchor)
    if np.count_nonzero(fg) < 80:
        return {}
    sampled = ref_colors[fg]
    k = min(5, len(sampled) // 40)
    r, labels, colors = cv2.kmeans(
        sampled[:: max(1, len(sampled) // 3000)].astype(np.float32),
        k,
        None,
        (3, 20, 0.05),
        1,
        cv2.KMEANS_PP_CENTERS,
    )
    sd = np.array(
        [
            np.clip(
                np.std(sampled[:: max(1, len(sampled) // 3000)][labels.ravel() == j], axis=0),
                [5, 2, 2],
                [20, 6, 6],
            )
            for j in range(k)
        ]
    )
    masks = {seed_t: fg}
    src0 = np.dstack((x, y))
    first = fg.astype(np.float32)
    ref0 = ref_colors.astype(np.float32)
    for inc in [-1, 1]:
        last_t = seed_t

        ptmap = src0.copy()
        for t in range(seed_t + inc, len(gray) if inc == 1 else -1, inc):
            disp = flows[t, last_t]
            mx = x + disp[:, :, 0]
            my = y + disp[:, :, 1]
            ptmap = cv2.remap(
                ptmap, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(-999, -999)
            )
            valid = (
                (ptmap[:, :, 0] >= 0)
                & (ptmap[:, :, 0] <= W - 1)
                & (ptmap[:, :, 1] >= 0)
                & (ptmap[:, :, 1] <= H - 1)
            )
            prior = cv2.remap(first, ptmap[:, :, 0], ptmap[:, :, 1], cv2.INTER_LINEAR)
            prior_mask = prior > 0.51
            if np.count_nonzero(prior_mask) < 4:
                break
            current = lum(images[t])
            orig = cv2.remap(ref0, ptmap[:, :, 0], ptmap[:, :, 1], cv2.INTER_LINEAR)
            d = np.linalg.norm((current - orig) / [16, 4.3, 4.3], axis=2)
            color_dist = np.min(
                np.array([np.linalg.norm((current - c) / s, axis=2) for c, s in zip(colors, sd)]), axis=0
            )
            roundtrip = cv2.remap(flows[last_t, t], mx, my, cv2.INTER_LINEAR) + disp
            support = (
                valid & prior_mask & (d < 2.5) & (color_dist < 3.1) & (np.linalg.norm(roundtrip, axis=2) < 2)
            )
            mask = np.zeros(fg.shape, np.uint8)
            dil = cv2.dilate(prior_mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
            mask[dil] = cv2.GC_PR_BGD
            mask[support] = cv2.GC_PR_FGD
            strong = support & (d < 1.65) & (color_dist < 2.2)
            mask[strong] = cv2.GC_FGD
            if strong.sum() < 3 or support.sum() < 6:
                break
            try:
                cv2.grabCut(
                    images[t], mask, None, np.zeros((1, 65)), np.zeros((1, 65)), 1, cv2.GC_INIT_WITH_MASK
                )
            except cv2.error:
                mask = np.where(support, 1, 0).astype("uint8")
            binary = mask % 2 == 1
            masks[t] = binary
            last_t = t
    return masks


def _materials(directory, shot, people, key, fps, cancel):
    import cv2

    tracks = people["tracks"]
    h0, w0 = people["height"], people["width"]
    cap = cv2.VideoCapture(str(directory / "input.mp4"))
    if not cap.isOpened():
        return
    W = min(400, int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
    H = round(W * cap.get(cv2.CAP_PROP_FRAME_HEIGHT) / max(1, cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
    if min(W, H) < 32:
        cap.release()
        return
    first = shot["first"] + 1
    count = shot["end"] - shot["first"]
    ticks = [f for f in range(count) if (f + first) % 2 == 0]
    if len(ticks) < 9 or count > fps * 12:
        cap.release()
        return
    scale = np.tile([W / w0, H / h0], 2)
    images = []
    options = []
    try:
        wanted = set(ticks)
        for f in range(count):
            cancel()
            ok, raw = cap.read()
            if not ok:
                return
            if f not in wanted:
                continue
            images.append(cv2.resize(raw, (W, H), interpolation=cv2.INTER_AREA))
            observed = {}
            tick = round(f * people["fps"] / fps)
            for t in tracks:
                for run in t.get("runs", []):
                    i = tick - run["first"]
                    if 0 <= i < len(run["boxes"]) and run.get("observed", [True] * len(run["boxes"]))[i]:
                        observed[str(t["id"])] = np.asarray(run["boxes"][i][:4]) * scale
            if key not in observed:
                continue
            a = observed[key]
            area = (a[2] - a[0]) * (a[3] - a[1])
            if a[2] - a[0] < 0.04 * W or a[3] - a[1] < 0.48 * H or area <= 0:
                continue
            rivals = [b for k, b in observed.items() if k != key]
            overlap = max(
                [
                    max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1])) / area
                    for b in rivals
                ]
                + [0]
            )
            options.append((len(images) - 1, area, overlap, a, rivals))
    finally:
        cap.release()
    if len(options) < 7:
        return
    med = np.median([v[1] for v in options])

    def score(opt):
        return opt[2] * 1.5 + 0.28 * abs(np.log(opt[1] / med)) + 0.15 * (opt[3][0] < 0.1 or opt[3][2] > W - 0.1)

    left = min(options, key=score)
    separate = [v for v in options if abs(v[0] - left[0]) >= max(5, min(12, len(options) // 3))]
    if not separate:
        return
    grey = [cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) for im in images]
    flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    flow.setFinestScale(0)
    fields = {}
    for i in range(1, len(grey)):
        cancel()
        for t, u in ((i, i - 1), (i - 1, i)):
            fields[t, u] = flow.calc(grey[t], grey[u], None)
    masks = []
    anchors = []
    for candidate in (left, min(separate, key=score)):
        t, _, _, box, others = candidate
        seed = _seed(images[t], box, others)
        if seed is None:
            return
        masks.append(_track(t, seed, images, grey, fields))
        anchors.append(ticks[t])
    return ticks, masks, anchors, W, H


def measure_entry(shot, directory, people, fps, cancel):
    if not shot.get("near_seats") or not any(a.get("seated_profile") for a in shot.get("actors", [])):
        return
    focus = _read(Path(directory) / "people-focus.json")
    ids = [str(k) for k, v in focus.get("reasons", {}).items() if v == "source_confirmed_travel"]
    if len(ids) != 1:
        return
    key = ids[0]
    actors = [a for a in shot["actors"] if list(map(str, a.get("source_person_ids", []))) == [key]]
    if len(actors) != 1:
        return
    actor = actors[0]
    span = actor.get("presence", {}).get("visible_range")
    if not span or span[0] < 0.30 * fps or actor.get("schematic") or actor.get("support"):
        return
    # The binary used by the runtime owns optical-flow inference, not Blender.
    observed = _materials(Path(directory), shot, people, key, fps, cancel)
    if not observed:
        return
    ticks, masks, anchors, w, h = observed
    if min(anchors) <= span[0]:
        return
    rows = np.rint(np.asarray([0.20, 0.27, 0.35, 0.42]) * h).astype(int)
    samples = []
    first = None
    for i, t in enumerate(ticks):
        if t < span[0] - 0.65 * fps or t > span[0] + 0.24 * fps or any(i not in group for group in masks):
            continue
        mask = masks[0][i] & masks[1][i]
        slices = []
        for y in rows:
            xs = np.flatnonzero(mask[y])
            groups = np.split(xs, np.flatnonzero(np.diff(xs) > 2) + 1)
            g = max(groups, key=len)
            slices.append([float(g[0] / w), float(g[-1] / w)] if len(g) >= 2 else None)
        valid = [b for b in slices[:2] if b]
        if len(valid) != 2:
            continue
        center = np.median(np.mean(valid, axis=1))
        supported = [b for b in slices if b and abs(np.mean(b) - center) < 0.055]
        if len(supported) < 2 or np.median(np.diff(supported, axis=1)) < 0.005:
            continue
        if first is None:
            first = t
        substitute = np.median(supported, axis=0).tolist()
        samples.append([t, [b if b and abs(np.mean(b) - center) < 0.055 else substitute for b in slices]])
    if (
        first is None
        or first > span[0] - 3
        or len(samples) < 4
        or any(b[0] - a[0] > 4 for a, b in zip(samples, samples[1:]))
    ):
        return
    actor["source_exposed_entry"] = dict(
        previous=int(span[0]),
        first=first,
        rows=(rows / h).tolist(),
        samples=samples,
        anchors=anchors,
        source_id=key,
        method="two direct disjoint clothing masks and original image flow",
    )


def measure(shot, directory, fps, cancel):
    if not shot.get("near_seats") or not any(a.get("seated_profile") for a in shot.get("actors", [])):
        return
    people = _read(Path(directory) / "people.json")
    if min(people.get("fps", 0), people.get("width", 0), people.get("height", 0)) <= 0:
        return
    measure_entry(shot, directory, people, fps, cancel)
    try:
        from . import previs_crossing_gap
    except ImportError:
        import previs_crossing_gap
    previs_crossing_gap.measure(shot, directory, people, fps, cancel)
