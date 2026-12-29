"""Verify missing within-shot samples against foreground texture in the original clip."""

from pathlib import Path

import cv2
import numpy as np

try:
    from . import previs_cut_continuity as trace_tools
    from . import previs_missing_head
    from .previs_crop_continuity import write_extension
    from .previs_presence import observed_boxes
    from .storage import read_json
except ImportError:
    import previs_cut_continuity as trace_tools
    import previs_missing_head
    from previs_crop_continuity import write_extension
    from previs_presence import observed_boxes
    from storage import read_json


def _foreground(image, box, rivals):
    h, w = image.shape[:2]
    x, y, r, b = np.rint(np.clip(box, 0, [w - 1, h - 1, w, h])).astype(int)
    dx, dy = r - x, b - y
    if dx < 8 or dy < 8:
        return None
    labels = np.zeros((h, w), np.uint8)
    labels[y:b, x:r] = cv2.GC_PR_FGD
    for rival in rivals:
        if not np.isfinite(rival).all():
            continue
        lo = np.rint(rival[:2]).astype(int)
        hi = np.rint(rival[2:]).astype(int)
        cv2.rectangle(labels, lo, hi, cv2.GC_BGD, -1)
    if np.sum(labels > 0) < max(8, 0.15 * dx * dy) or np.count_nonzero(labels == 0) < 8:
        return None
    # Estimate a silhouette from the detected body, excluding all other people.
    cv2.setRNGSeed(0)
    cv2.grabCut(
        image,
        labels,
        None,
        np.zeros((1, 65), np.float64),
        np.zeros((1, 65), np.float64),
        2,
        cv2.GC_INIT_WITH_MASK,
    )
    fg = (labels % 2).astype(np.uint8)
    if fg.sum() < max(36, 0.03 * dx * dy):
        return None
    return fg


def _silhouette_path(images, box, rivals):
    h, w = images[0].shape[:2]
    mask = _foreground(images[0], box, rivals)
    if mask is None:
        return None

    def gray(x):
        return cv2.cvtColor(x, cv2.COLOR_BGR2GRAY)

    # Sample the subject's texture away from the uncertain silhouette boundary.
    prev = gray(images[0])
    mask = cv2.erode(mask, np.ones((3, 3), np.uint8))
    pts = cv2.goodFeaturesToTrack(prev, 120, 0.0015, 2.2, mask=mask)
    if pts is None or len(pts) < 7:
        return None
    orig = pts.copy()
    old = pts.copy()
    shifts = [np.zeros(2)]
    startsize = np.linalg.norm(np.ptp(orig[:, 0], axis=0))
    for im in images[1:]:
        newgray = gray(im)
        new, ok, err = cv2.calcOpticalFlowPyrLK(prev, newgray, old, None, winSize=(15, 15), maxLevel=3)
        if new is None:
            break
        back, ok2, _ = cv2.calcOpticalFlowPyrLK(newgray, prev, new, None, winSize=(15, 15), maxLevel=3)
        if back is None:
            break
        keep = (
            (ok[:, 0] > 0)
            & (ok2[:, 0] > 0)
            & (err[:, 0] < 25)
            & (np.linalg.norm(back[:, 0] - old[:, 0], axis=1) < 1.6)
        )
        keep &= ((new[:, 0] > 2) & (new[:, 0] < [w - 2, h - 2])).all(1)
        if keep.sum() < max(6, 0.11 * len(pts)):
            break
        old, orig, new = old[keep], orig[keep], new[keep]
        aff, inside = cv2.estimateAffinePartial2D(old[:, 0], new[:, 0], ransacReprojThreshold=4)
        if aff is None or not 0.68 < np.linalg.norm(aff[0, :2]) < 1.42:
            break
        keep = inside[:, 0].astype(bool)
        old, orig = new[keep], orig[keep]
        if (
            len(old) < max(6, 0.11 * len(pts))
            or np.linalg.norm(np.ptp(orig[:, 0], axis=0)) < 0.33 * startsize
        ):
            break
        shifts.append(np.median(old[:, 0] - orig[:, 0], axis=0))
        prev = newgray
    return np.array(shifts)


def _garment_path(images, box, rivals, isolated=False):
    h, w = images[0].shape[:2]
    size = np.array([w, h])
    box = np.rint(np.clip(box, 0, [w, h, w, h])).astype(int)
    wh = box[2:] - box[:2]
    if min(wh) < 12:
        return None
    fg = np.zeros((h, w), np.uint8)
    fg[box[1] : box[3], box[0] : box[2]] = 1
    near = np.zeros_like(fg)
    for r in rivals:
        if np.isfinite(r).all():
            r = np.rint(r).astype(int)
            cv2.rectangle(near, r[:2], r[2:], 1, -1)
    if near.sum() < 64:
        return None
    subject = fg.astype(bool) & ~near.astype(bool)
    if subject.sum() < max(100, 0.10 * wh.prod()):
        return None
    rival = near.astype(bool) & ~fg.astype(bool)
    background = ~(fg | near).astype(bool)
    if rival.sum() < 60 or background.sum() < 300:
        return None

    def planes(image):
        h, s, v = cv2.split(cv2.cvtColor(image, cv2.COLOR_BGR2HSV))
        return h.astype(np.int16), s, v

    hue, sat, val = planes(images[0])

    def selected(hue, sat, val, tone, minimum):
        distance = np.abs(hue - tone)
        return (np.minimum(distance, 180 - distance) < 9) & (sat > 45) & (val > minimum)

    candidates = []
    for tone in range(5, 180, 10):
        for minimum in (45, 65, 85, 105):
            mask = selected(hue, sat, val, tone, minimum)
            density = np.count_nonzero(subject & mask) / subject.sum()
            if density < 0.055:
                continue
            spill = max(
                np.count_nonzero(mask & rival) / rival.sum(),
                np.count_nonzero(mask & background) / background.sum(),
            )
            if density > 6 * (spill + 0.002):
                candidates.append((density / (0.018 + spill) ** 0.65, tone, minimum))
    if not candidates:
        return None
    _, tone, vmin = max(candidates)
    if isolated:
        initial = selected(hue, sat, val, tone, vmin)
        if np.count_nonzero(initial & fg.astype(bool)) < 0.75 * initial.sum():
            return None
    shifts = []
    old = None
    velocity = np.zeros(2)
    spread = wh
    count = initial_area = 0
    for i, image in enumerate(images):
        mask = selected(*planes(image), tone, vmin)
        if i == 0:
            mask &= subject
        else:
            predicted = old + velocity
            radius = np.maximum(22, np.maximum(0.8 * wh, 0.9 * spread))
            if isolated:
                radius = np.maximum(radius, 0.28 * size)
            lo = np.clip(np.floor(predicted - radius).astype(int), 0, size)
            hi = np.clip(np.ceil(predicted + radius).astype(int), 0, size)
            mask[: lo[1]] = False
            mask[hi[1] :] = False
            mask[:, : lo[0]] = False
            mask[:, hi[0] :] = False
        yy, xx = np.nonzero(mask)
        if not len(xx):
            break
        coords = np.c_[xx, yy]
        point = np.median(coords, axis=0)
        if i:
            if isolated:
                # A motion-blurred cropped shirt can reveal a much larger
                # patch in one frame. Require a globally distinctive colour,
                # concentrated in this search region, through the whole prefix.
                full = selected(*planes(image), tone, vmin)
                if (
                    len(xx) < max(65, 0.001 * w * h, 0.68 * full.sum())
                    or np.linalg.norm(point - old) > 0.23 * w
                ):
                    break
            elif (
                not 0.32 < len(xx) / count < 3.0
                or not 0.16 < len(xx) / initial_area < 7.0
                or np.linalg.norm(point - old) > 0.42 * np.linalg.norm(wh)
            ):
                break
            velocity = 0.5 * velocity + 0.5 * (point - old)
        else:
            initial = point
            initial_area = len(xx)
        spread = np.percentile(coords, 95, axis=0) - np.percentile(coords, 5, axis=0)
        if np.max(spread) < 7:
            break
        old = point
        count = len(xx)
        shifts.append(point - initial)
    return np.array(shifts) if len(shifts) > 1 else None


def _measure(frames, box, rivals, joints, isolated):
    """Use coherent silhouette texture or independently measured joint texture."""
    path = _silhouette_path(frames, box, rivals)
    h, w = frames[0].shape[:2]
    extent = box[2:] - box[:2]
    if (isolated or (extent[0] > 0.37 * w and extent[1] > 0.50 * h)) and (
        path is None or len(path) < len(frames)
    ):
        garment = _garment_path(frames, box, rivals, isolated)
        if garment is not None and (path is None or len(garment) > len(path)):
            path = garment
    if joints is None or (path is not None and len(path) == len(frames)):
        return path
    gray = [cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) for im in frames]
    # A failed long trace still contains a valid shorter prefix. Find that
    # prefix without assuming the body survives the first rejected image.
    lo, hi = (len(path) if path is not None else 1), len(gray)
    while lo < hi:
        size = (lo + hi + 1) // 2
        measured = trace_tools._displacements(gray[:size], box, joints, rivals)
        if measured is None:
            hi = size - 1
        else:
            path, lo = measured, size
    return path


def _read(cap, lo, hi, fps, cancel):
    video_fps = cap.get(cv2.CAP_PROP_FPS)
    if video_fps <= 0:
        return {}
    native = np.floor(np.arange(lo, hi + 1) * video_fps / fps + 0.5).astype(int)
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(native[0]))
    frames = {}
    for index in range(native[0], native[-1] + 1):
        cancel()
        ok, image = cap.read()
        if not ok:
            break
        if index in native:
            w = min(image.shape[1], 450)
            small = cv2.resize(
                image, (w, round(w * image.shape[0] / image.shape[1])), interpolation=cv2.INTER_AREA
            )
            for offset in np.flatnonzero(native == index):
                frames[int(lo + offset)] = small
    return frames


def _cuts(frames):
    """Reject sudden scene replacements even inside a supplied shot interval."""
    if len(frames) < 3:
        return set()
    samples = [cv2.resize(image, (90, 50), interpolation=cv2.INTER_AREA)[5:-5] for image in frames.values()]
    change = np.abs(np.diff(np.asarray(samples, dtype=np.int16), axis=0)).mean(axis=(1, 2, 3))
    first = next(iter(frames))
    return {
        first + i + 1
        for i, value in enumerate(change)
        if value > 25 and value > 7 + 1.55 * np.median(change[max(0, i - 5) : i + 6])
    }


def _side(cap, edge, limit, step, ix, who, boxes, results, size, rate, fps, cancel):
    margin = min(8, int(ix[-1] - ix[0]))
    anchor_limit = edge - step * margin
    frames = _read(cap, min(anchor_limit, limit), max(anchor_limit, limit), fps, cancel)
    if edge not in frames or limit not in frames:
        return None
    cuts = _cuts(frames)
    barriers = [cut for cut in cuts if min(edge, limit) < cut <= max(edge, limit)]
    if barriers:
        limit = max(barriers) if step < 0 else min(barriers) - 1
    if edge == limit:
        return None
    scale = np.array(frames[edge].shape[1::-1]) / size
    best = None
    measured = np.flatnonzero(np.isfinite(boxes[who][:, 0]))
    if not len(measured):
        return None
    edge_box = boxes[who][measured[np.argmin(np.abs(measured - edge))]]
    border_crop = edge_box[2] - edge_box[0] < 0.22 * size[0] and (
        edge_box[0] < 0.015 * size[0] or edge_box[2] > 0.985 * size[0]
    )
    starts = [rows[0] for b in boxes.values() if len(rows := np.flatnonzero(np.isfinite(b[:, 0])))]
    isolated = step < 0 and limit == 0 and 2 <= edge <= 0.50 * fps and starts and edge == min(starts)
    for offset in (0, 1, 2, 4, 6, 8):
        cancel()
        start = edge - step * offset
        if (
            offset > margin
            or start not in frames
            or any(min(start, edge) < k <= max(start, edge) for k in cuts)
        ):
            continue
        box = boxes[who][start]
        if not np.all(np.isfinite(box)) or min((box[2:] - box[:2]) * scale) < 10:
            continue
        ids = np.arange(start, limit + step, step)
        other = np.asarray([v[start] for name, v in boxes.items() if name != who]).reshape(-1, 4)
        joints = trace_tools._joint_sample(results, who, int(np.floor(start * rate / fps + 0.5)))
        if joints is not None:
            joints[:, :2] *= scale
        shifts = _measure(
            [frames[t] for t in ids], box * np.tile(scale, 2), other * np.tile(scale, 2), joints, isolated
        )
        if shifts is None or len(shifts) <= offset + 1:
            continue
        ids, shifts = ids[: len(shifts)], shifts / scale
        if border_crop and len(ids) - offset > 3 and np.ptp(shifts[offset:, 0]) < 0.012 * size[0]:
            # A thin entering/exiting crop may leave stationary set texture
            # exposed inside the detection. It cannot establish presence.
            continue
        if best is None or abs(ids[-1] - edge) > abs(best[0][-1] - edge):
            centers = 0.5 * (box[:2] + box[2:]) + shifts
            best = (ids, centers, np.rint(box + np.tile(shifts, (1, 2))).astype(int).tolist())
        if ids[-1] == limit:
            break
    return best


def refine_shot(shot, folder, data, output, cancel=lambda: None):
    """Recover visible cropped/occluded bodies in shots with multiple performers."""
    actors = shot.get("actors", [])
    if len(actors) < 2:
        if len(actors)==1:
            try:from . import previs_inverted_tail
            except ImportError:import previs_inverted_tail
            previs_inverted_tail.recover(shot,folder,data,output,cancel)
        return
    fps, length = data["fps"], shot["end"] - shot["first"]
    tracks = read_json(Path(folder) / "people.json", {}) or {}
    if not tracks.get("tracks") or length < 3:
        return
    results = (read_json(Path(folder) / "people-result.json", {}) or {}).get("results", [])
    size = np.array([tracks["width"], tracks["height"]])
    rate = tracks["fps"]
    boxes = {track["id"]: observed_boxes(track, np.arange(length), rate, fps) for track in tracks["tracks"]}
    records = []
    for slot, actor in enumerate(actors):
        origin = actor.get("source_person_ids", [])
        if (
            len(origin) != 1
            or origin[0] not in boxes
            or not actor.get("raw")
            or any(actor.get(k) for k in ("schematic", "support", "complete_partial", "low_light_pose"))
            or actor.get("role_type") == "anthropomorphic"
        ):
            continue
        with np.load(actor["data"], allow_pickle=False) as archive:
            ix = archive["indices"]
        if len(ix) < 3 or not np.all(np.diff(ix) == 1):
            continue
        visible = actor.get("presence", {}).get("visible_range", [int(ix[0]), int(ix[-1]) + 1])
        # A shorter visible interval can deliberately hide a competing
        # reconstructed body. Keep the earlier depth/occlusion decision.
        if list(visible) != [int(ix[0]), int(ix[-1]) + 1]:
            continue
        records.append((slot, actor, origin[0], ix, visible))
    cap = None
    try:
        for slot, actor, who, ix, visible in records:
            presence = actor.get("presence", {})
            if presence.get("within_shot") or presence.get("crossing_fragment"):
                continue
            paths = []
            for step, edge, bound in ((-1, int(ix[0]), 0), (1, int(ix[-1]), length - 1)):
                if edge == bound:
                    continue
                # The same already-solved identity takes precedence, including
                # another segment that was extended earlier in this pass.
                limit = edge + step * min(abs(bound - edge), round(1.85 * fps))
                for other in actors:
                    if other is actor or _actor_identity(other) != _actor_identity(actor):
                        continue
                    lo, hi = _window(other)
                    if lo <= edge <= hi - 1:
                        limit = edge
                    elif step > 0 and lo > edge:
                        limit = min(limit, lo - 1)
                    elif step < 0 and hi - 1 < edge:
                        limit = max(limit, hi)
                if edge == limit:
                    continue
                if cap is None:
                    cap = cv2.VideoCapture(str(Path(folder) / "input.mp4"))
                path = _side(cap, edge, limit, step, ix, who, boxes, results, size, rate, fps, cancel)
                if path is not None:
                    paths.append(path)
            if paths:
                write_extension(
                    actor, shot, Path(output) / f"actor-{slot + 1}", paths, visible, "within_shot"
                )
                previs_missing_head.recover(actor, cap, results, boxes, who, rate, fps, size, cancel)
    finally:
        if cap is not None:
            cap.release()
    if any(a.get("presence", {}).get("reacquired_head") for a in actors):
        previs_missing_head.reverse_angle(shot, folder, tracks, results, boxes, fps, size, cancel)
        if data.get("block_model") in ('REFERENCE','RIGIFY') and data.get("motion_profile") == "SIMPLIFIED":
            try:
                from . import previs_cropped_sleeve
            except ImportError:
                import previs_cropped_sleeve
            previs_cropped_sleeve.recover(shot, folder, output, data, boxes, cancel)
            try:from . import previs_occluded_exchange
            except ImportError:import previs_occluded_exchange
            previs_occluded_exchange.recover(shot,folder,data,output,cancel)
    _bridge_fragments(shot, Path(folder), output, fps, cancel)
    _ease_crossing_joins(shot, output, fps)


def _ease_crossing_joins(shot, output, fps):
    """Reconcile independently fitted camera distances when two identity pieces meet."""
    try:
        from .previs_geometry import sample_rotations
    except ImportError:
        from previs_geometry import sample_rotations
    if not any(a.get("presence", {}).get("crossing_fragment") for a in shot["actors"]):
        return
    with np.load(shot["camera"], allow_pickle=False) as cam:
        views = cam["camera_to_world"]
    for slot, left in enumerate(shot["actors"]):
        _, cut = _window(left)
        rights = [
            a
            for a in shot["actors"]
            if a is not left and _actor_identity(left) is not None
            and _actor_identity(a) == _actor_identity(left) and _window(a)[0] == cut
        ]
        if len(rights) != 1:
            continue
        right = rights[0]
        if not any(a.get("presence", {}).get("crossing_fragment") for a in (left, right)):
            continue
        if left.get("presence", {}).get("crossing_join"):
            continue
        poses = []
        for actor in (left, right):
            with np.load(actor["data"], allow_pickle=False) as archive:
                poses.append(dict(archive))
        t0, t1 = (p["indices"] for p in poses)
        if t0[-1] + 1 != t1[0] or min(len(t0), len(t1)) < 4:
            continue
        roots = np.stack((poses[0]["root_positions"][-1], poses[1]["root_positions"][0]))
        cam = views[[t0[-1], t1[0]]]
        points = np.einsum("tji,tj->ti", cam[:, :3, :3], roots - cam[:, :3, 3])
        distances = -points[:, 2]
        if min(distances) <= 0.15:
            continue
        bridge = left.get("presence", {}).get("fragment_bridge", {}).get("range", [])
        recently_bridged = bool(bridge and bridge[1] == cut)
        if (
            not recently_bridged
            and abs(np.log(distances[1] / distances[0])) < 0.26
            and np.linalg.norm(np.diff(points[:, :2] / distances[:, None], axis=0)) < 0.085
        ):
            continue
        n0 = min(len(t0) - 1, max(3, round(0.24 * fps)))
        n1 = min(len(t1) - 1, max(3, round(0.25 * fps)))
        frames = np.r_[t0[-n0 - 1 :], t1[: n1 + 1]]
        alpha = (frames - frames[0]) / (frames[-1] - frames[0])
        alpha = alpha**2 * (3.0 - 2.0 * alpha)
        for key in ("root_positions", "block_root_positions", "world_rotations", "block_rotations"):
            if not all(key in pose for pose in poses):
                continue
            a, b = (p[key] for p in poses)
            endpoints = np.stack((a[-n0 - 1], b[n1]))
            if key.endswith("rotations"):
                curve = sample_rotations(np.array([0.0, 1.0]), endpoints, alpha)
            else:
                # Interpolate in camera coordinates, preserving the camera path.
                bound = views[frames[[0, -1]]]
                v = np.einsum("tji,tj->ti", bound[:, :3, :3], endpoints - bound[:, :3, 3])
                v = v[0] + alpha[:, None] * (v[1] - v[0])
                curve = views[frames, :3, 3] + np.einsum("tij,tj->ti", views[frames, :3, :3], v)
            a[-n0 - 1 :] = curve[: n0 + 1]
            b[: n1 + 1] = curve[n0 + 1 :]
        for side, (actor, pose) in enumerate(zip((left, right), poses)):
            path = Path(output) / f"shot-{int(shot['id']):02d}" / "crossing-join" / f"{slot}-{side}.npz"
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(path, **pose)
            actor.setdefault("presence", {})["crossing_join"] = {
                "source": actor["data"],
                "range": [int(frames[0]), int(frames[-1]) + 1],
            }
            actor["data"] = str(path)


def _window(actor):
    bounds = actor.get("presence", {}).get("visible_range")
    if bounds:
        return tuple(bounds)
    with np.load(actor["data"], allow_pickle=False) as archive:
        ix = archive["indices"]
        return int(ix[0]), int(ix[-1]) + 1


def _appearance(actor, evidence, public):
    examples = []
    for local in actor.get("source_person_ids", []):
        for native in public.get(local, [local]):
            examples.extend(evidence.get(native, []))
    return sorted(examples, key=lambda example: example["frame"])


def _match_score(query, references):
    if not references:
        return 0.0
    a = np.asarray(query["vector"])
    b = np.asarray([sample["vector"] for sample in references])
    return float(np.max(b @ a / np.maximum(np.linalg.norm(b, axis=1) * np.linalg.norm(a), 1e-9)))


def _slice_actor(actor, lo, hi, template, dest):
    source = Path(actor["data"])
    with np.load(source, allow_pickle=False) as archive:
        ix = archive["indices"]
        keep = (ix >= lo) & (ix < hi)
        if not keep.any():
            return None
        pose = {k: (v[keep] if v.ndim and len(v) == len(ix) else v) for k, v in archive.items()}
    dest.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dest, **pose)
    result = dict(actor, data=str(dest))
    for key in ("id", "color_id", "kind", "display_color_id"):
        if key in template:
            result[key] = template[key]
    result["presence"] = {
        **actor.get("presence", {}),
        "visible_range": [int(lo), int(hi)],
        "crossing_fragment": {"source": str(source), "previous_color": actor["color_id"]},
    }
    return result


def _correct_crossing(shot, neighbors, folder, fps, output):
    """Resolve a tracker that changes people inside an observed two-person overlap."""
    roster = [{_actor_identity(a) for a in side.get("actors", ())} for side in neighbors]
    if len(roster[0]) != 2 or roster[0] != roster[1] or None in roster[0]:
        return
    pair = roster[0]
    actors = shot["actors"]
    regular = [a for a in actors if _actor_identity(a) in pair]
    extra = [a for a in actors if _actor_identity(a) not in pair]
    if len(extra) != 1 or {_actor_identity(a) for a in regular} != pair:
        return
    item = extra[0]
    if (
        not item.get("raw")
        or item.get("schematic")
        or item.get("complete_partial")
        or item.get("presence", {}).get("crossing_fragment")
    ):
        return
    lo, hi = _window(item)
    if hi - lo < 0.7 * fps or hi - lo > 0.48 * (shot["end"] - shot["first"]):
        return
    time = np.arange(lo, hi)
    occupied = {identity: np.zeros(len(time), bool) for identity in pair}
    for actor in regular:
        a, b = _window(actor)
        occupied[_actor_identity(actor)] |= (time >= a) & (time < b)
    colors = sorted(pair)
    first, second = (occupied[k] for k in colors)
    if (first & second).any() or min(first.sum(), second.sum()) < max(3, round(0.15 * fps)):
        return
    if np.flatnonzero(first)[0] > np.flatnonzero(second)[0]:
        colors.reverse()
        first, second = second, first
    left, right = time[np.flatnonzero(first)[-1]], time[np.flatnonzero(second)[0]]
    if not (0 < right - left <= 0.5 * fps):
        return
    # At the start the unassigned track must resemble the missing member,
    # and at the end the opposite member. An unrelated third person cannot
    # be ruled out based solely on neighboring shots having two actors.
    public = (read_json(folder / "people-identities.json", {}) or {}).get("public_ids", {})
    evidence = (read_json(folder / "people-appearance.json", {}) or {}).get("evidence", {})
    samples = _appearance(item, evidence, public)
    if len(samples) < 4:
        return
    references = {
        c: [x for actor in regular if _actor_identity(actor) == c for x in _appearance(actor, evidence, public)]
        for c in colors
    }
    for sample, intended, other in (
        (samples[0], colors[1], colors[0]),
        (samples[-1], colors[0], colors[1]),
    ):
        score = _match_score(sample, references[intended])
        if score < 0.64 or score - _match_score(sample, references[other]) < 0.06:
            return
    # Confirm the two observed bodies physically converge and re-emerge
    # from one connected image region before the fragment is reassigned.
    manifest = read_json(folder / "people.json", {}) or {}
    tracks = {t["id"]: t for t in manifest.get("tracks", [])}
    split = (int(left) + int(right) + 1) // 2

    def nearby_box(actor, frame):
        origins = actor.get("source_person_ids", [])
        if len(origins) != 1 or origins[0] not in tracks:
            return None
        options = np.arange(max(0, frame - 5), min(shot["end"] - shot["first"], frame + 6))
        boxes = observed_boxes(tracks[origins[0]], options, manifest["fps"], fps)
        good = np.flatnonzero(np.isfinite(boxes).all(1))
        return boxes[min(good, key=lambda j: abs(options[j] - frame))] if len(good) else None

    representatives = []
    for frame, color in ((int(left), colors[0]), (int(right), colors[1])):
        obj = next(
            (a for a in regular if _actor_identity(a) == color and _window(a)[0] <= frame < _window(a)[1]), None
        )
        if obj is None:
            return
        x, y = nearby_box(item, frame), nearby_box(obj, frame)
        if x is None or y is None:
            return
        overlap = np.maximum(0, np.minimum(x[2:], y[2:]) - np.maximum(x[:2], y[:2]))
        if np.prod(overlap) < 0.19 * min(np.prod(x[2:] - x[:2]), np.prod(y[2:] - y[:2])):
            return
        representatives.append(obj)
    dest = Path(output) / f"shot-{int(shot['id']):02d}" / "crossing"
    slot = next(i for i, a in enumerate(actors) if a is item)
    parts = [
        _slice_actor(item, lo, split, representatives[1], dest / f"{slot}-before.npz"),
        _slice_actor(item, split, hi, representatives[0], dest / f"{slot}-after.npz"),
    ]
    if all(parts):
        for part in parts:
            part["presence"]["crossing_fragment"]["switch_frame"] = split
        actors[slot : slot + 1] = parts


def reconcile_fragments(data, folder, output, cancel=lambda: None, context_shots=None):
    timeline = {int(s["id"]): s for s in (context_shots or [])}
    timeline.update((int(s["id"]), s) for s in data["shots"])
    for shot in data["shots"]:
        cancel()
        i = int(shot["id"])
        if i - 1 in timeline and i + 1 in timeline and len(shot.get("actors", [])) >= 3:
            _correct_crossing(
                shot,
                [timeline[i - 1], timeline[i + 1]],
                Path(folder) / f"shot-{i:02d}",
                data["fps"],
                output,
            )


def _bake_bridge(shot, left, right, first, end, dest):
    """Blend the two measured poses on the short interval between observations."""
    try:
        from .previs_geometry import sample_rotations
    except ImportError:
        from previs_geometry import sample_rotations
    with np.load(left["data"], allow_pickle=False) as a, np.load(right["data"], allow_pickle=False) as b:
        ai, bi = a["indices"], b["indices"]
        if ai[-1] != first - 1 or bi[0] != end or not np.all(np.diff(ai) == 1):
            return
        count = end - first
        pose = {}
        for k in a.files:
            src = a[k]
            if k == "indices":
                pose[k] = np.r_[ai, np.arange(first, end, dtype=ai.dtype)]
            elif not src.ndim or len(src) != len(ai):
                pose[k] = src
            elif k not in b or b[k].shape[1:] != src.shape[1:]:
                return
            else:
                bookends = np.stack((src[-1], b[k][0]))
                t = np.arange(1, count + 1) / (count + 1)
                if k.endswith("rotations"):
                    between = sample_rotations(np.array([0.0, 1.0]), bookends, t)
                else:
                    u = t.reshape((-1,) + (1,) * (src.ndim - 1))
                    between = src[-1] * (1 - u) + b[k][0] * u
                pose[k] = np.concatenate((src, between.astype(src.dtype)))
    dest.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dest, **pose)
    presence = left.setdefault("presence", {})
    presence["fragment_bridge"] = {
        "source": left["data"],
        "next_source": right["data"],
        "range": [first, end],
    }
    presence["visible_range"] = [int(ai[0]), end]
    left["data"] = str(dest)


def _actor_identity(actor):
    identity = actor.get("id")
    return str(identity) if identity is not None else None


def _bridge_candidates(actors, fps):
    groups = {}
    for idx, actor in enumerate(actors):
        if (
            _actor_identity(actor) is not None
            and actor.get("source_person_ids")
            and actor.get("raw")
            and not actor.get("schematic")
            and not actor.get("support")
            and not actor.get("complete_partial")
        ):
            groups.setdefault(_actor_identity(actor), []).append((idx, actor))
    candidates = []
    for group in groups.values():
        entries = sorted(group, key=lambda row: _window(row[1]))
        for index in range(1, len(entries)):
            slot, left = entries[index - 1]
            _, right = entries[index]
            first, end = _window(left)[1], _window(right)[0]
            if not 0 < end - first <= 0.45 * fps:
                continue
            # A longer segment can contain both short fragments even though
            # it isn't adjacent to them in start-time order.
            owners = [other for other in actors if other is not left and other is not right
                      and _actor_identity(other) == _actor_identity(left)]
            if any(not other.get("data") and not other.get("presence", {}).get("visible_range")
                   for other in owners):
                continue
            if not any(lo < end and hi > first for lo, hi in map(_window, owners)):
                candidates.append((slot, left, right, first, end))
    return candidates


def _bridge_fragments(shot, folder, output, fps, cancel):
    candidates = _bridge_candidates(shot["actors"], fps)
    if not candidates:
        return
    manifest = read_json(folder / "people.json", {}) or {}
    raw = read_json(folder / "people-detections.json", []) or []
    tracks = {t["id"]: t for t in manifest.get("tracks", [])}
    if not raw or not tracks:
        return
    cap = cv2.VideoCapture(str(folder / "input.mp4"))
    try:
        for slot, left, right, first, end in candidates:
            cancel()
            frames = _read(cap, first - 1, end, fps, cancel)
            if len(frames) != end - first + 2 or _cuts(frames):
                continue
            # A jointly verified crossing can briefly hide either performer.
            # Else look for raw detector boxes excluded from both final tracks.
            crossing = any(
                first <= x.get("presence", {}).get("crossing_fragment", {}).get("switch_frame", -1) <= end
                for x in (left, right)
            )
            if not (crossing and end - first <= 0.28 * fps):
                ids = left["source_person_ids"] + right["source_person_ids"]
                if len(ids) != 2 or any(k not in tracks for k in ids):
                    continue
                tips = []
                for k, t, step in ((ids[0], first - 1, -1), (ids[1], end, 1)):
                    rows = t + step * np.arange(10)
                    hit = observed_boxes(tracks[k], rows, manifest["fps"], fps)
                    good = np.flatnonzero(np.isfinite(hit).all(1))
                    if not len(good):
                        break
                    tips.append(hit[good[0]])
                if len(tips) != 2:
                    continue
                size = np.array([manifest["width"], manifest["height"]])
                centers = np.array([(b[:2] + b[2:]) * 0.5 for b in tips]) / size
                if np.linalg.norm(centers[0] - centers[1]) > 0.29:
                    continue
                votes = []
                stronger = set()
                rivals = set()
                for other in shot["actors"]:
                    if _actor_identity(other) == _actor_identity(left):
                        continue
                    for k in other.get("source_person_ids", []):
                        rivals.update(str(v) for v in tracks.get(k, {}).get("source_ids", []))
                for j, frame in enumerate(range(first, end), 1):
                    t = int(np.floor(frame * manifest["fps"] / fps + 0.5))
                    mix = j / (end - first + 1)
                    target = tips[0] * (1 - mix) + tips[1] * mix
                    present = set()
                    for row in raw[t] if 0 <= t < len(raw) else ():
                        identity = str(row.get("id"))
                        if identity in rivals or row.get("confidence", 0) < 0.1:
                            continue
                        box = np.asarray(row["box"][:4])
                        overlap = np.maximum(
                            0, np.minimum(box[2:], target[2:]) - np.maximum(box[:2], target[:2])
                        )
                        overlap = np.prod(overlap)
                        if (
                            overlap
                            / max(1, min(np.prod(box[2:] - box[:2]), np.prod(target[2:] - target[:2])))
                            > 0.48
                        ):
                            present.add(identity)
                            if row["confidence"] >= 0.25:
                                stronger.add(identity)
                    votes.append(present)
                if sum(bool(v & stronger) for v in votes) < max(1, 0.55 * len(votes)):
                    continue
            dest = Path(output) / f"shot-{int(shot['id']):02d}" / "fragment-bridge" / f"{slot}.npz"
            _bake_bridge(shot, left, right, first, end, dest)
    finally:
        cap.release()
