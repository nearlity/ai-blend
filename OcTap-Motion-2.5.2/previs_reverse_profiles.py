"""Disambiguate similar coats in reverse shots using visible wardrobe and a later shared view."""

import json
from pathlib import Path

import numpy as np


def folder(shot):
    return Path(shot["camera"]).parent.parent


def _observations(shot, actor):
    ids = actor.get("source_person_ids", [])
    if len(ids) != 1 or actor.get("schematic"):
        return None
    try:
        result = json.loads((folder(shot) / "people-result.json").read_text("utf8"))
        rows = [r for r in result["results"] if r["person_id"] == ids[0] and r.get("review_data_path")]
        if len(rows) != 1:
            return None
        row = rows[0]
        with np.load(Path(row["review_data_path"]) / "projection-data.npz") as z:
            return int(row["first"]), z["keypoints"], float(result.get("fps") or 30)
    except (OSError, KeyError, ValueError):
        return None


def _region(image, point, radius):
    h, w = image.shape[:2]
    x, y = np.rint(point).astype(int)
    if not (radius <= x < w - radius and radius <= y < h - radius):
        return None
    patch = image[y-radius:y+radius+1, x-radius:x+radius+1]
    return np.median(patch.reshape(-1, 3), axis=0)[::-1]


def _sample(shot, info, frontal, cancel, fps=30):
    import cv2

    start, keypoints, rate = info
    maximum = min(len(keypoints), round((shot["end"] - shot["first"]) * rate / fps) - start)
    if maximum < 8:
        return None
    cap = cv2.VideoCapture(str(folder(shot) / "input.mp4"))
    collected = []
    try:
        clip_fps = cap.get(cv2.CAP_PROP_FPS) or rate
        for i in np.linspace(0, maximum - 1, 9).round().astype(int):
            cancel()
            k = keypoints[i]
            nose, eyes, shoulders = k[0, :2], k[1:3, :2].mean(0), k[5:7, :2].mean(0)
            ear = max(k[3:5], key=lambda v: np.linalg.norm(nose-v[:2]))
            if min(k[0, 2], k[1:3, 2].max(), ear[2]) < .43:
                continue
            size = max(np.linalg.norm(k[3, :2]-k[4, :2]), 1.25*np.linalg.norm(ear[:2]-nose))
            cap.set(cv2.CAP_PROP_POS_FRAMES, round((i + start) * clip_fps / rate))
            ok, frame = cap.read()
            if not ok:
                continue
            scale = lambda r: max(2, round(r * size))
            cheek = _region(frame, .63*ear[:2]+.37*nose, scale(.12))
            coat = [_region(frame, .72*s[:2]+.28*shoulders+.06*(shoulders-nose), scale(.10)) for s in k[5:7]]
            if cheek is None or any(v is None for v in coat):
                continue
            cloth = np.mean(coat, axis=0)
            relative = np.log((np.mean(cheek)+6)/(np.mean(cloth)+6))
            if frontal:
                neck = [_region(frame, shoulders + a*(shoulders-nose), scale(.08)) for a in (.05, .28)]
                if any(v is None for v in neck):
                    continue
                tie = np.mean(neck, axis=0)
                chroma = np.log((tie[0]+5)/(tie[2]+5)) - np.log((cloth[0]+5)/(cloth[2]+5))
                contrast = np.log((tie.mean()+5)/(cloth.mean()+5))
                collected.append((relative, chroma, contrast))
            else:
                collected.append((relative,))
    finally:
        cap.release()
    return np.asarray(collected) if len(collected) >= 5 else None


def _front(info, height, length, fps=30):
    if info is None:
        return False
    start, pose, rate = info
    length = round(length * rate / fps)
    k = pose[:length]
    if start or len(k) < max(8, length*.84):
        return False
    sides = k[:, 3:5, 0] - k[:, 0, None, 0]
    return np.mean(
        (np.min(sides, axis=1) < -.12*height) & (np.max(sides, axis=1) > .12*height)
        & (k[:, 1:3, 2].min(1) > .71) & (k[:, 5:7, 2].min(1) > .46)
        & (np.abs(k[:, 5, 0]-k[:, 6, 0]) > .68*height)
    ) >= .80


def _side(info, height):
    if info is None:
        return None
    start, k, _ = info
    nose = k[:, 0, :2]
    ear = max((k[:, 3], k[:, 4]), key=lambda v: np.median(abs(v[:, 0]-nose[:, 0])))
    dx = nose[:, 0]-ear[:, 0]
    side = int(np.sign(np.median(dx)))
    span = np.abs(dx)
    shoulders = k[:, 5:7, :2].mean(1)
    eyes = k[:, 1:3, :2].mean(1)
    valid = (
        (side*dx > .11*height) & (span < .36*height)
        & (k[:, 0, 2] > .48) & (ear[:, 2] > .43)
        & (k[:, 5:7, 2].max(1) > .43)
        & (np.abs(k[:, 1, 0]-k[:, 2, 0]) < .70*span)
        & (nose[:, 1] >= 0) & (shoulders[:, 1]-eyes[:, 1] > .14*height)
        & (k[:, 11:13, 1].mean(1) > .76*height)
        & (k[:, 13:17, 2].max(1) < .60)
    )
    if np.mean(valid) < .57 or np.sum(valid) < 9:
        return None
    head = .55*ear[:, :2]+.45*nose
    head[:, 1] -= .20*span
    # A seat can hide the shoulders while the face remains visible and moves
    # across the frame. Recover this part of the track from coherent facial
    # landmarks; interpolate the anatomical head-to-shoulders offset only.
    good = np.flatnonzero(valid)
    time = np.arange(len(k))
    ref_span = np.interp(time, good, span[good])
    nearest = np.searchsorted(good, time)
    before = good[np.clip(nearest-1, 0, len(good)-1)]
    after = good[np.clip(nearest, 0, len(good)-1)]
    close = np.minimum(abs(time-before), abs(after-time)) <= .70*info[2]
    face = (close & (side*dx > 0) & (span > .65*ref_span) & (span < 1.45*ref_span)
            & (k[:, 0, 2] > .32) & (ear[:, 2] > .30) & (k[:, 1:3, 2].max(1) > .38)
            & (np.linalg.norm(np.gradient(head, axis=0), axis=1) < .26*ref_span))
    coherent = np.convolve(face.astype(int), np.ones(3, dtype=int), mode="same") >= 2
    extra = face & coherent & ~valid
    offsets = shoulders[good] - head[good]
    shoulders[extra] = head[extra] + np.column_stack([np.interp(time[extra], good, col) for col in offsets.T])
    return side, start, valid | extra, np.column_stack((head, 1.5*span, shoulders))


def _shared_view(pair, width):
    (_, _, (a, start, good, p)), (_, _, (b, other, valid, q)) = pair
    frames = np.intersect1d(start + np.flatnonzero(good), other + np.flatnonzero(valid))
    if len(frames) < 8 or a == b:
        return False
    delta = q[frames-other, 0] - p[frames-start, 0]
    return np.mean(a*delta > .14*width) >= .86


def refine(data, cancel, context_shots=None):
    if (data.get("motion_profile") != "SIMPLIFIED" or data.get("block_model") not in ('REFERENCE','RIGIFY')
            or any(data.get("cast_signature", [])) or data["width"] < 2.8*data["height"]):
        return False
    current = {s["id"]: s for s in data["shots"]}
    shots = {s["id"]: s for s in (context_shots or [])}
    shots.update(current)
    shots = sorted(shots.values(), key=lambda s: s["first"])
    fronts, profiles, observations = [], [], []
    for shot in shots:
        front, pairs, observed = [], [], []
        for actor in shot["actors"]:
            info = _observations(shot, actor)
            observed.append((actor, info))
            if _front(info, data["height"], shot["end"]-shot["first"], data["fps"]):
                front.append((actor, info))
            side = _side(info, data["height"])
            if side is not None:
                pairs.append((actor, info, side))
        fronts.append(front)
        profiles.append(pairs)
        observations.append((shot, folder(shot), observed))
    for order, (first, following) in enumerate(zip(fronts, fronts[1:])):
        if len(first) != 1 or len(following) != 1:
            continue
        a, b = first[0][0], following[0][0]
        if a.get("reverse_wardrobe", {}).get("original_color", a.get("color_id")) != b.get("color_id"):
            continue
        shared = [(j, p) for j, p in enumerate(profiles) if order+1 < j <= order+5 and len(p) == 2
                  and _shared_view(p, data["width"]) and p[0][0].get("color_id") != p[1][0].get("color_id")]
        if len(shared) != 1:
            continue
        j, pair = shared[0]
        left = _sample(shots[order], first[0][1], True, cancel, data["fps"])
        right = _sample(shots[order+1], following[0][1], True, cancel, data["fps"])
        sides = [_sample(shots[j], p[1], False, cancel, data["fps"]) for p in pair]
        if any(v is None for v in (left, right, *sides)):
            continue
        f = np.array([np.median(v, axis=0) for v in (left, right)])
        # The neckwear changes both chroma and contrast against the adjacent
        # lapels. A lighting or hair change in isolation cannot split a cast ID.
        if (min(f[:, 1]) > -.18 or max(f[:, 1]) < .13 or np.ptp(f[:, 1]) < .56
                or np.ptp(f[:, 2]) < .90 or np.ptp(f[:, 0]) < .42):
            continue
        fi = np.argsort(f[:, 0])
        si = np.argsort([np.median(s[:, 0]) for s in sides])
        if (np.percentile((left, right)[fi[1]][:, 0], 25) - np.percentile((left, right)[fi[0]][:, 0], 75) < .30
                or np.percentile(sides[si[1]][:, 0], 25) - np.percentile(sides[si[0]][:, 0], 75) < .38):
            continue
        for ix, mapped in zip(fi, si):
            target, source = (a, b)[ix], pair[mapped][0]
            shot = shots[order+ix]
            if shot["id"] not in current or target["color_id"] == source["color_id"]:
                continue
            if any(other is not target and other["id"] == source["id"] for other in shot["actors"]):
                continue
            target["reverse_wardrobe"] = {"original_id": target["id"], "original_color": target["color_id"], "shared_shot": shots[j]["id"]}
            target["id"], target["color_id"] = source["id"], source["color_id"]
        # Both side-view actors are present in the same frames and face each other.
        # Apply this calibration only to solved side-view tracks in the intercut.
        for i in range(order+2, j+1):
            if shots[i]["id"] not in current:
                continue
            # Color reuse is normally allowed for non-overlapping cast groups.
            # In a verified reverse-shot dialogue it would identify a separate
            # intervening speaker as one of the two established participants.
            speakers = {str(member[0]["id"]) for member in pair}
            colors = {str(member[0]["color_id"]) for member in pair}
            for actor in shots[i]["actors"]:
                ident, color = str(actor["id"]), str(actor["color_id"])
                if ident not in speakers and color in colors and color != ident:
                    actor["color_id"] = actor["id"]
            for actor, info, (_, start, valid, values) in profiles[i]:
                good = np.flatnonzero(valid)
                actor["seated_profile"] = {"start": start, "fps": info[2], "indices": good.tolist(), "samples": values[good].round(3).tolist()}
        if data.get("people_focus") == "KEY":
            try:
                from .previs_seated_background import refine as refine_background
            except ImportError:
                from previs_seated_background import refine as refine_background
            refine_background(shots, observations[order:j+1], current, data["width"], data["height"], data["fps"], cancel)
        return True
    return False


def fit(rig, actor, indices, rotations, roots, cameras, intrinsics, fps):
    from . import base_bodies, previs_close_face_scale, previs_cropped_dialogue, previs_portrait_framing

    record = actor["seated_profile"]
    frames = (np.asarray(record["indices"]) + record["start"]) * fps / record.get("fps", 30)
    samples = np.asarray(record["samples"])
    target = np.column_stack([np.interp(indices, frames, col) for col in samples.T])
    radius = max(1, round(.09*fps))
    window = np.hanning(2*radius+3)[1:-1]
    target = np.column_stack([
        np.convolve(np.pad(col, radius, mode="edge"), window/window.sum(), mode="valid")
        for col in target.T
    ])
    rest = np.array([rig.data.bones[name].head_local[:] for name in base_bodies.NAMES]) @ base_bodies.MODEL_TO_BODY
    center = np.asarray(rig["octap_previs_head_center"]) @ base_bodies.MODEL_TO_BODY
    wanted = target[:, 3:] - target[:, :2]
    basis = cameras[:, :3, :3]
    # Rotate the existing performance about the view axis using the independently
    # observed shoulder-to-head direction. Keep the actor's bone relationships.
    posed = rotations.copy()
    for _ in range(2):
        roots = previs_cropped_dialogue._frame(rig, posed, cameras, intrinsics, target[:, :3])
        shoulders = np.mean([previs_close_face_scale._pixels(roots + previs_close_face_scale._joint_offset(posed, rest, j), cameras, intrinsics)
                             for j in (16, 17)], axis=0)
        head = previs_close_face_scale._pixels(roots + previs_portrait_framing._head_offset(posed, rest, center), cameras, intrinsics)
        actual = shoulders - head
        angle = np.arctan2(wanted[:, 0], wanted[:, 1])-np.arctan2(actual[:, 0], actual[:, 1])
        angle = np.clip(np.arctan2(np.sin(angle), np.cos(angle)), -.49, .49)
        roll = np.tile(np.eye(3), (len(angle), 1, 1))
        roll[:, 0, 0] = roll[:, 1, 1] = np.cos(angle)
        roll[:, 1, 0], roll[:, 0, 1] = np.sin(angle), -np.sin(angle)
        posed = (basis @ roll @ basis.transpose(0, 2, 1))[:, None] @ posed
    rig["octap_seated_profile_samples"] = len(samples)
    return posed, previs_cropped_dialogue._frame(rig, posed, cameras, intrinsics, target[:, :3])
