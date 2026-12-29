"""Screen framing for a face reacquired after the performer's body track ended."""

from pathlib import Path

import cv2
import numpy as np


def reverse_angle(shot, folder, manifest, results, boxes, fps, size, cancel):
    try:
        from . import previs_cut_continuity, previs_within_shot
        from .storage import read_json
    except ImportError:
        import previs_cut_continuity
        import previs_within_shot
        from storage import read_json
    for first_actor in shot["actors"]:
        marked = first_actor.get("presence", {}).get("reacquired_head")
        if not marked:
            continue
        cut = first_actor["presence"]["visible_range"][1]
        n = shot["end"] - shot["first"]
        if not 0.65 * fps <= n - cut <= 3.25 * fps:
            continue
        source_rows = list(results)
        for track in manifest["tracks"]:
            who = track["id"]
            for index, run in enumerate(track["runs"], 1):
                part = read_json(Path(folder) / f"person-{who}-{index}" / "result.json", {}) or {}
                if part.get("review_data_path"):
                    source_rows.append(dict(part, person_id=who, first=run["first"], end=run["end"]))
        visible = [
            a
            for a in shot["actors"]
            if a is not first_actor
            and (bounds := previs_within_shot._window(a))[0] <= cut
            and bounds[1] == n
        ]
        if len(visible) != 1:
            continue
        actor = visible[0]
        origins = actor.get("source_person_ids", [])
        if len(origins) != 1 or origins[0] not in boxes:
            continue
        who = origins[0]
        rate = manifest["fps"]
        if np.isfinite(boxes[who][cut:, 0]).mean() < 0.86:
            continue
        cap = cv2.VideoCapture(str(Path(folder) / "input.mp4"))
        try:
            frames = previs_within_shot._read(cap, max(0, cut - 6), n - 1, fps, cancel)
        finally:
            cap.release()
        if len(frames) != n - max(0, cut - 6) or previs_within_shot._cuts(frames) != {cut}:
            continue
        classifier = cv2.CascadeClassifier(
            str(Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml")
        )
        if classifier.empty():
            continue
        scale = np.array(frames[cut].shape[1::-1]) / size
        samples = {}
        stride = max(1, round(fps / 9))
        for frame in sorted(set(range(cut, n, stride)) | {n - 1}):
            cancel()
            t = int(np.floor(frame * rate / fps + 0.5))
            kp = previs_cut_continuity._joint_sample(source_rows, who, t)
            if kp is None or kp[1:3, 2].min() < 0.58:
                continue
            eyes = kp[1:3, :2].mean(0) * scale
            gray = cv2.cvtColor(frames[frame], cv2.COLOR_BGR2GRAY)
            matches = [
                np.r_[[(x + 0.5 * w) / scale[0], (y + 0.49 * h) / scale[1]], 1.12 * w / scale[0]]
                for x, y, w, h in classifier.detectMultiScale(
                    gray, 1.08, 4, minSize=(round(0.07 * gray.shape[1]),) * 2
                )
                if np.linalg.norm(eyes - [x + 0.5 * w, y + 0.39 * h]) < 0.22 * w
            ]
            if len(matches) == 1:
                samples[frame] = matches[0]
        keys = np.array(list(samples))
        if (
            len(keys) < 6
            or keys[0] > cut + stride
            or keys[-1] < n - 1 - stride
            or np.max(np.diff(keys)) > 1.55 * fps
        ):
            continue
        vals = np.array(list(samples.values()))
        if vals[:, 2].max() / vals[:, 2].min() > 1.65:
            continue
        speed = np.linalg.norm(np.diff(vals[:, :2], axis=0) / np.diff(keys)[:, None], axis=1)
        if np.max(speed) > 0.095 * size[0]:
            continue
        timeline = np.arange(cut, n)
        head = np.stack([np.interp(timeline, keys, vals[:, axis]) for axis in range(3)], axis=1)
        actor.setdefault("occluded_faces", []).append(
            {
                "first": cut,
                "head": head.round(3).tolist(),
                "cut_entry": True,
                "frontal_frames": keys.tolist(),
            }
        )
        actor.setdefault("presence", {})["reverse_angle_head"] = {
            "frames": keys.tolist(),
            "source": "measured eyes + face detections on the reverse angle",
        }


def recover(actor, cap, results, boxes, who, rate, fps, size, cancel):
    try:
        from . import previs_cut_continuity, previs_within_shot
    except ImportError:
        import previs_cut_continuity
        import previs_within_shot
    presence = actor.get("presence", {})
    before = presence.get("within_shot", {}).get("previous_range")
    after = presence.get("visible_range")
    if not before or not after or after[1] - before[1] < 0.45 * fps or actor.get("foreground_pass"):
        return
    end, last = after[1], before[1] - 1
    lo = max(before[0], int(last - 1.85 * fps))
    frames = previs_within_shot._read(cap, lo, end - 1, fps, cancel)
    if len(frames) != end - lo:
        return
    cuts = previs_within_shot._cuts(frames)
    if any(last < cut < end for cut in cuts):
        return
    lo = max([lo] + [cut for cut in cuts if cut <= last])
    hit = boxes[who][lo : last + 1]
    hits = hit[np.isfinite(hit).all(1)]
    if len(hits) < 0.55 * fps or np.median(hits[:, 2] - hits[:, 0]) < 0.37 * size[0]:
        return
    classifier = cv2.CascadeClassifier(
        str(Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml")
    )
    if classifier.empty():
        return
    scale = np.array(frames[last].shape[1::-1]) / size
    samples = {}
    seen = 0
    step = max(1, round(fps / 9))
    for frame in sorted(set(range(lo, end, step)) | {end - 1}):
        cancel()
        gray = cv2.cvtColor(frames[frame], cv2.COLOR_BGR2GRAY)
        rects = classifier.detectMultiScale(gray, 1.08, 4, minSize=(int(0.075 * gray.shape[1]),) * 2)
        options = []
        t = int(np.floor(frame * rate / fps + 0.5))
        joints = previs_cut_continuity._joint_sample(results, who, t) if frame <= last else None
        if joints is not None and np.min(joints[1:3, 2]) < 0.60:
            joints = None
        for x, y, w, h in rects:
            eyes = np.array([x + 0.5 * w, y + 0.39 * h]) / scale
            center = np.array([x + 0.5 * w, y + 0.49 * h]) / scale
            if frame <= last:
                if joints is None:
                    continue
                own = np.mean(joints[1:3, :2], axis=0)
                error = np.linalg.norm((eyes - own) * scale) / w
                if error > 0.22:
                    continue
                if any(
                    np.isfinite(b[frame]).all()
                    and (
                        (q := previs_cut_continuity._joint_sample(results, k, t)) is not None
                        and np.min(q[1:3, 2]) >= 0.7
                        and np.linalg.norm((eyes - q[1:3, :2].mean(0)) * scale) / w < error + 0.06
                    )
                    for k, b in boxes.items()
                    if k != who
                ):
                    continue
            else:
                if len(samples) < 3:
                    continue
                keys = list(samples)
                p, q = keys[-2:]
                if frame - q > 0.55 * fps:
                    continue
                b, a = samples[q], samples[p]
                predicted = b[:2] + (b[:2] - a[:2]) * (frame - q) / (q - p)
                error = np.linalg.norm(center - predicted) / b[2]
                if error > 0.55 or not 0.7 < (w / scale[0]) / b[2] < 1.4:
                    continue
            options.append((error, np.r_[center, w / scale[0]]))
        if not options:
            continue
        options.sort(key=lambda row: row[0])
        if len(options) > 1 and options[1][0] - options[0][0] < 0.15:
            continue
        samples[frame] = options[0][1]
        if frame <= last:
            seen += 1
    keys = np.array(list(samples), int)
    if (
        seen < 4
        or (keys > last).sum() < 2
        or len(keys) < 3
        or keys[-1] < end - 1 - step
        or np.max(np.diff(keys)) > max(5, 0.53 * fps)
    ):
        return
    measured = np.array(list(samples.values()))
    timeline = np.arange(keys[0], end)
    projected = np.stack([np.interp(timeline, keys, measured[:, i]) for i in range(3)], axis=1)
    # The frontal-face box spans the cheeks; the block's painted head includes
    # the cranium. Follow the measured scale rather than the guessed body depth.
    projected[:, 2] *= 1.12
    actor.setdefault("occluded_faces", []).append(
        {
            "first": int(keys[0]),
            "head": projected.round(3).tolist(),
            "cut_entry": bool(keys[0] in cuts),
            "frontal_frames": keys.tolist(),
        }
    )
    presence["reacquired_head"] = {"frames": keys.tolist(), "source": "face detector + measured eyes"}
