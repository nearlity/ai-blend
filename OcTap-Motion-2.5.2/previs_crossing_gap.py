"""Match both confirmed standing fragments to fabric in a short gap behind an observed seated person."""

import json
from pathlib import Path

import numpy as np


def _appearance(image):
    b, g, r = image.astype(np.float32).transpose(2, 0, 1)
    return np.stack(((r + g + b) / 3.0, g - r + 64.0, g - b + 64.0), axis=-1)


def _indices(features):
    return tuple(
        np.clip((features[..., i] / step).astype(int), 0, 63) for i, step in enumerate((4.0, 2.0, 2.0))
    )


def _histogram(samples):
    from scipy.ndimage import gaussian_filter

    table = np.zeros((64, 64, 64))
    np.add.at(table, _indices(np.concatenate(samples)), 1)
    table = gaussian_filter(table, (1.5, 1.1, 1.2))
    return table / max(0.0001, table.sum())


def _boxes(people, tick, size):
    scale = np.tile([size[0] / people["width"], size[1] / people["height"]], 2)
    result = {}
    for track in people["tracks"]:
        for run in track.get("runs", []):
            k = tick - run["first"]
            if 0 <= k < len(run["boxes"]) and run.get("observed", [True] * len(run["boxes"]))[k]:
                result[str(track["id"])] = np.asarray(run["boxes"][k][:4]) * scale
    return result


def _source_evidence(shot, directory, people, ids, stop, start, fps, cancel):
    import cv2

    cap = cv2.VideoCapture(str(directory / "input.mp4"))
    width = 480
    height = round(people["height"] * width / people["width"])
    if not cap.isOpened() or height < 32:
        cap.release()
        return
    size = (width, height)

    def pixels(t):
        cancel()
        if not cap.set(cv2.CAP_PROP_POS_FRAMES, int(t)):
            return
        ok, im = cap.read()
        if ok:
            return _appearance(cv2.resize(im, size, interpolation=cv2.INTER_AREA))

    try:
        densities = []
        centers = []
        widths = []
        background = []
        for sid in ids:
            records = []
            foreground = []
            target = next(t for t in people["tracks"] if str(t["id"]) == sid)
            observations = sorted(
                {
                    round((r["first"] + k) * fps / people["fps"])
                    for r in target["runs"]
                    for k in range(len(r["boxes"]))
                    if r.get("observed", [True] * len(r["boxes"]))[k]
                }
            )
            even = [v for v in observations if (v + shot["first"] + 1) % 2 == 0]
            for t in even[:: max(2, len(even) // 10)]:
                boxes = _boxes(people, round(t * people["fps"] / fps), size)
                if sid not in boxes:
                    continue
                a = boxes[sid]
                w = a[2] - a[0]
                h = a[3] - a[1]
                if not (a[1] < 0.10 * height and a[3] > 0.73 * height and 0.06 * width < w < 0.25 * width):
                    continue
                rivals = np.zeros((height, width), bool)
                for k, box in boxes.items():
                    if k == sid:
                        continue
                    x, y, u, v = np.rint(box).astype(int)
                    rivals[max(0, y) : min(height, v + 1), max(0, x) : min(width, u + 1)] = True
                inside = np.zeros_like(rivals)
                x0, x1 = round(a[0] + w * 0.33), round(a[0] + w * 0.67)
                y0, y1 = round(a[1] + h * 0.12), round(a[1] + h * 0.42)
                inside[max(0, y0) : y1, max(0, x0) : x1] = True
                if inside.sum() < 16 or np.count_nonzero(rivals & inside) > 0.10 * inside.sum():
                    continue
                features = pixels(t)
                if features is None:
                    return
                foreground.append(features[inside])
                outer = ~inside
                outer[round(0.55 * height) :] = False
                outer[:, max(0, int(a[0] - 0.1 * w)) : min(width, int(a[2] + 0.1 * w))] = False
                if outer.any():
                    background.append(features[outer][::4])
                if rivals.any():
                    background.append(features[rivals][::4])
                records.append([t, 0.5 * (a[0] + a[2]), w])
            if len(records) < 3:
                return
            densities.append(_histogram(foreground))
            records = np.array(records)
            widths.extend(records[:, 2].tolist())
            centers.append(float(np.median(records[-3:, 1] if sid == ids[0] else records[:3, 1])))
        if not background:
            return
        typical = float(np.median(widths))
        if abs(centers[0] - centers[1]) > typical * 0.85:
            return
        negatives = _histogram(background)
        yy, xx = np.indices((height, width))
        evidence = []
        for t in range(stop + 1, start):
            if (t + shot["first"] + 1) % 2:
                continue
            features = pixels(t)
            if features is None:
                return
            indices = _indices(features)
            a, b = [h[indices] for h in densities]
            center = np.interp(t, [stop, start], centers)
            area = (abs(xx - center) < 0.58 * typical) & (yy > 0.015 * height) & (yy < 0.50 * height)
            likely = (
                area
                & (a > densities[0].max() * 0.045)
                & (b > densities[1].max() * 0.045)
                & (np.minimum(a, b) > negatives[indices] * 2.15)
            )
            count, labels, stats, _ = cv2.connectedComponentsWithStats(likely.astype(np.uint8))
            if count < 2:
                continue
            best = 1 + int(np.argmax(stats[1:, 4]))
            if stats[best, 4] < 0.008 * typical * height:
                continue
            ys, xs = np.where(labels == best)
            stride = max(1, len(xs) // 240)
            evidence.append(
                [t, np.column_stack((xs[::stride] / width, ys[::stride] / height)).round(5).tolist()]
            )
        if len(evidence) < max(3, (start - stop) * 0.27):
            return
        return dict(centers=(np.array(centers) / width).tolist(), width=typical / width, evidence=evidence)
    finally:
        cap.release()


def measure(shot, directory, people, fps, cancel):
    try:
        from .previs_identity import similarity
    except ImportError:
        from previs_identity import similarity
    if not shot.get("near_seats") or not any(a.get("seated_profile") for a in shot.get("actors", [])):
        return
    actors = [
        a
        for a in shot.get("actors", [])
        if len(a.get("source_person_ids", [])) == 1
        and a.get("presence", {}).get("visible_range")
        and not any(a.get(k) for k in ("seated_profile", "schematic", "support", "complete_partial"))
    ]
    tracks = {str(t["id"]): t for t in people.get("tracks", [])}
    for left in actors:
        for right in actors:
            if left is right or str(left["id"]) != str(right["id"]):
                continue
            a, b = [str(v["source_person_ids"][0]) for v in (left, right)]
            start = right["presence"]["visible_range"][0]
            stop = left["presence"]["visible_range"][1] - 1
            if (
                a == b
                or min(len(tracks.get(k, {}).get("runs", [])) for k in (a, b)) != 1
                or not 3 <= start - stop - 1 < 0.8 * fps
            ):
                continue
            path = Path(directory) / "composition-v6/appearance.json"
            if not path.is_file():
                continue
            bank = json.loads(path.read_text("utf8"))
            if any(k not in bank or not bank[k] for k in (a, b)):
                continue
            lhs, rhs = [np.asarray([v["vector"] for v in bank[k]]) for k in (a, b)]
            score = similarity(lhs, rhs)
            if score < 0.63:
                continue
            witnesses = _source_evidence(shot, Path(directory), people, (a, b), stop, start, fps, cancel)
            if witnesses:
                right["source_crossing_gap"] = dict(
                    **witnesses, previous=start, first=stop + 1, source_ids=[a, b], similarity=round(score, 4)
                )
