"""Continue the same passer behind a fixed divider until their image actually emerges."""
import json

import numpy as np


def _coverage(part, partition, fps, rate, width, height, first, boxes, cancel):
    import cv2

    # Compare the first coat observation to the empty doorway in coordinates
    # relative to its measured edge. This cancels the sideways camera move.
    stop = first + min(len(boxes) - 1, round(.18 * rate))
    if first < .20 * rate or first > 1.4 * rate or stop < first + 2:
        return None
    ticks = np.arange(stop + 1) * fps / rate
    indices = partition["indices"]
    if ticks[-1] > indices[-1] or ticks[0] < indices[0]:
        return None
    edges = np.interp(ticks, indices, partition["edges"])
    right = partition["side"] == "RIGHT"
    box = np.median(boxes[:stop-first+1], axis=0) / [width, height, width, height]
    if not right:
        edges = 1 - edges
        box[[0, 2]] = 1 - box[[2, 0]]
    if box[3] - box[1] < .4 or abs(box[2] - edges[first]) > .09:
        return None
    exposed_width = edges[stop] - box[0]
    if not .035 < exposed_width < .32:
        return None
    cap = cv2.VideoCapture(str(part / "people-input.mp4"))
    stack = []
    try:
        for edge in edges:
            cancel()
            ok, image = cap.read()
            if not ok:
                return None
            patch = cv2.resize(image, (400, max(40, round(400 * height / width))), interpolation=cv2.INTER_AREA)
            if not right:
                patch = patch[:, ::-1]
            x = round(edge * 400)
            y1, y2 = np.clip(np.array([box[1]+.12*(box[3]-box[1]), box[3]-.10*(box[3]-box[1])]), 0, 1)
            band = patch[round(y1*len(patch)):round(y2*len(patch)), x-round(exposed_width*400):x]
            if min(band.shape[:2]) < 5:
                return None
            stack.append(band.astype(np.float32))
    finally:
        cap.release()
    stack = np.stack(stack)
    before = np.median(stack[:3], axis=0)
    after = np.median(stack[-3:], axis=0)
    delta = after - before
    norm = np.sum(delta * delta, axis=-1)
    # No visible material change means there is no evidence for an earlier entrance.
    changed = norm > 3 * 19**2
    if changed.mean() < .20:
        return None
    similarity = np.sum((stack - before) * delta, axis=-1) / np.maximum(norm, 1)
    progress = np.clip(similarity[:, changed], 0, 1).mean(axis=1)
    progress = np.convolve(np.pad(progress, 1, mode="edge"), [.25,.5,.25], mode="valid")
    if progress[-1] - progress[0] < .55 or np.sum(np.maximum(-np.diff(progress), 0)) > .42:
        return None
    # The first few pixels of rim and compression noise belong to the doorway.
    progress = np.clip((progress - .12) / .78, 0, 1)
    progress = np.maximum.accumulate(progress)
    progress[0], progress[-1] = 0, 1
    return {"ticks": ticks.tolist(), "coverage": progress.round(4).tolist()}


def measure(shot, part, fps, cancel):
    partition = shot.get("cabin_partition")
    if not partition:
        return
    returning = {str(actor["id"]) for actor in shot["actors"] if actor.get("occluded_passer")}
    if not returning:
        return
    if not (part / "people.json").is_file():
        return
    manifest = json.loads((part / "people.json").read_text("utf8"))
    tracks = {str(item["id"]): item for item in manifest["tracks"]}
    for actor in shot["actors"]:
        ids = actor.get("source_person_ids", [])
        if actor.get("schematic") or str(actor["id"]) not in returning or len(ids) != 1:
            continue
        runs = tracks.get(str(ids[0]), {}).get("runs", [])
        if len(runs) != 1:
            continue
        run = runs[0]
        entry = _coverage(part, partition, fps, manifest["fps"], manifest["width"], manifest["height"],
                          run["first"], np.asarray(run["boxes"]), cancel)
        if entry is not None:
            actor["partition_entry"] = entry


def fit(rig, record, partition, indices, rotations, roots, cameras, intrinsics, width, center):
    from . import base_bodies, previs_close_face_scale

    end = round(record["ticks"][-1])
    start = int(indices[0])
    if start <= 0 or end < start or indices[-1] < end:
        return indices, rotations, roots
    first = np.arange(start)
    ticks = np.r_[first, indices]
    posed = np.concatenate((np.repeat(rotations[:1], start, axis=0), rotations))
    placed = np.concatenate((np.repeat(roots[:1], start, axis=0), roots))
    active = ticks <= end
    times = ticks[active]
    cams = cameras[times].copy()
    cams[:, 2, 3] -= center
    ks = intrinsics[times]
    rest = np.asarray([rig.data.bones[n].head_local[:] for n in base_bodies.NAMES]) @ base_bodies.MODEL_TO_BODY
    right = partition["side"] == "RIGHT"
    sign = 1 if right else -1
    # Include torso width and the fingers protruding past the wrist. The body
    # stays full-size; the opaque mesh physically hides it before exposure.
    extremities = []
    for joint, radius in ((15,.12),(16,.085),(17,.085),(18,.065),(19,.065),(20,.09),(21,.09),(1,.11),(2,.11)):
        worlds = placed[active] + previs_close_face_scale._joint_offset(posed[active], rest, joint)
        depth = -np.einsum("ti,ti->t", cams[:,:3,2], worlds - cams[:,:3,3])
        x = previs_close_face_scale._pixels(worlds, cams, ks)[:,0]
        extremities.append(sign*x - radius * ks[:,0,0] / np.maximum(depth, .15))
    inner = np.min(extremities, axis=0)
    edge = sign * width * np.interp(times, partition["indices"], partition["edges"])
    coverage = np.interp(times, record["ticks"], record["coverage"])
    # A rounded head or shoulder initially reveals a narrow cap. Its visible
    # area grows faster than its penetration distance at the doorway.
    penetration = np.power(coverage, 2 / 3)
    margin = width * (.006 + .020 * np.maximum(0, 1 - 4*coverage))
    pixels = (1 - penetration) * np.maximum(0, edge + margin - inner)
    depth = -np.einsum("ti,ti->t", cams[:,:3,2], placed[active] - cams[:,:3,3])
    placed[active] += (sign * pixels * depth / ks[:,0,0])[:,None] * cams[:,:3,0]
    return ticks, posed, placed
