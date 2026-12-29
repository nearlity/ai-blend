"""Confirm a clipped face in an otherwise detector-only shot preceding an exposure drop."""

import json
from pathlib import Path

import numpy as np


def measure(shot, actor, source, fps, size, cancel):
    import cv2

    n = shot["end"] - shot["first"]
    w, h = size
    if not (
        0.35 * fps <= n <= 0.9 * fps
        and w >= 3.3 * h
        and actor.get("raw", "").endswith("people-detections.json")
    ):
        return None
    try:
        history = json.loads(Path(actor["raw"]).read_text("utf8"))
    except (OSError, ValueError):
        return None
    ids = np.rint(np.arange(n) * 30 / fps).astype(int)
    if ids[-1] >= len(history):
        return None
    rows = [history[i] for i in ids]
    if any(len(r) != 1 for r in rows):
        return None
    detections = [r[0] for r in rows]
    if (
        len({r["id"] for r in detections}) != 1
        or min(r["confidence"] for r in detections) < 0.20
        or np.median([r["confidence"] for r in detections]) < 0.39
    ):
        return None
    box = np.array([r["box"] for r in detections])
    span = box[:, 2] - box[:, 0]
    if not np.all(
        (span > 0.70 * h)
        & (span < 1.80 * h)
        & (box[:, 0] > 0.09 * w)
        & (box[:, 2] < 0.91 * w)
        & (box[:, 1] < 0.09 * h)
        & (box[:, 3] > 0.90 * h)
    ):
        return None
    cascade_path = Path(cv2.data.haarcascades) / "haarcascade_profileface.xml"
    if not cascade_path.is_file():
        return None
    face = cv2.CascadeClassifier(str(cascade_path))
    if face.empty():
        return None
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        cap.release()
        return None
    # Face-specific evidence must agree with the original person detector and follow the same crop.
    votes = {1: [], -1: []}
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, shot["first"])
        scale = min(1.0, 1120 / w)
        padding = round(0.29 * h * scale)
        for f, body in enumerate(box):
            cancel()
            ok, image = cap.read()
            if not ok:
                return None
            gray = cv2.cvtColor(
                cv2.resize(image, None, fx=scale, fy=scale), cv2.COLOR_BGR2GRAY
            )
            gray = cv2.copyMakeBorder(
                cv2.equalizeHist(gray), padding, padding, 0, 0, cv2.BORDER_REPLICATE
            )
            for facing in (-1, 1):
                search = gray if facing == -1 else gray[:, ::-1].copy()
                candidates = []
                for x, y, dx, dy in face.detectMultiScale(
                    search, 1.08, 4, minSize=(round(0.58 * h * scale),) * 2
                ):
                    x = (x + 0.5 * dx) / scale
                    x = x if facing == -1 else w - x
                    cy = (y + 0.47 * dy - padding) / scale
                    if not (
                        body[0] < x < body[2]
                        and 0.60 * span[f] < dx / scale < 1.45 * span[f]
                        and -0.12 * h < cy < 1.1 * h
                    ):
                        continue
                    candidates.append(
                        (abs(x - 0.5 * (body[0] + body[2])), cy, dx / scale)
                    )
                if candidates:
                    _, cy, dx = min(candidates)
                    votes[facing].append((f, cy, dx))
    finally:
        cap.release()
    sign = max(votes, key=lambda v: len(votes[v]))
    rows = votes[sign]
    if len(rows) < max(5, 0.32 * n) or len(rows) < 1.55 * len(votes[-sign]):
        return None
    at, cy, dx = np.array(rows).T
    if (
        at[0] > 0.36 * fps
        or n - 1 - at[-1] > 0.22 * fps
        or np.any(np.diff(at) > 0.23 * fps)
    ):
        return None
    if np.std(dx) / np.median(dx) > 0.22:
        return None
    # The face detector box is biased toward the nose in a profile. Use the
    # person's own tight horizontal outline for its center, and the confirmed
    # vertical face location/scale for its height.
    ticks = np.arange(n)
    target = np.column_stack(
        (
            box[:, [0, 2]].mean(1),
            np.interp(ticks, at, cy),
            np.interp(ticks, at, dx) * 0.91,
        )
    )
    padded = np.pad(target, ((1, 1), (0, 0)), mode="edge")
    target = 0.25 * padded[:-2] + 0.5 * padded[1:-1] + 0.25 * padded[2:]
    return {
        "side": sign,
        "samples": target.tolist(),
        "detected_frames": at.astype(int).tolist(),
    }


def extend(shot, actor, folder, evidence):
    with np.load(actor["data"], allow_pickle=False) as old:
        idx = old["indices"]
        n = shot["end"] - shot["first"]
        sample = np.searchsorted(idx, np.arange(n)).clip(0, len(idx) - 1)
        pose = {k: old[k][sample] for k in ("root_positions", "world_rotations")}
        pose["indices"] = np.arange(n, dtype=idx.dtype)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "profile.npz"
    np.savez_compressed(path, **pose)
    actor["exposure_profile"] = {
        **evidence,
        "source": actor["data"],
        "previous_presence": dict(actor.get("presence", {})),
    }
    actor["data"] = str(path)
    actor.setdefault("presence", {})["visible_range"] = [0, n]
