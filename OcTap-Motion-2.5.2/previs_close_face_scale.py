"""Fit a cropped frontal foreground head when the detection box cannot measure its crown."""

from pathlib import Path

import numpy as np

from . import base_bodies, previs_closeup, previs_geometry, previs_portrait_framing
from .storage import read_json


def _candidate(observed, width, height, fps):
    if observed is None or width / height < 2.35:
        return None
    box, k = observed
    if len(box) < max(12, 0.75 * fps):
        return None
    eyes = k[:, 1:3, :2].mean(1)
    ears = k[:, 3:5, :2].mean(1)
    shoulders = k[:, 5:7, :2].mean(1)
    eye_span = k[:, 1, 0] - k[:, 2, 0]
    ear_span = k[:, 3, 0] - k[:, 4, 0]
    shoulder_span = k[:, 5, 0] - k[:, 6, 0]
    # Eye/ear signs, nose and both shoulders must belong to the same frontal torso.
    good = (
        (k[:, :5, 2].min(1) > 0.53)
        & (k[:, 5:7, 2].min(1) > 0.47)
        & (eye_span > 0.105 * height)
        & (ear_span > 1.65 * eye_span)
        & (ear_span < 3.45 * eye_span)
        & (shoulder_span > 1.55 * ear_span)
        & (shoulder_span < 3.7 * ear_span)
        & ((box[:, 1] < 0.055 * height) & (box[:, 3] > 0.91 * height))
        & (eyes[:, 1] > -0.12 * height)
        & (eyes[:, 1] < 0.26 * height)
        & (eyes[:, 1] - 0.53 * ear_span < 0.015 * height)
        & (shoulders[:, 1] > eyes[:, 1] + 0.58 * ear_span)
        & (shoulders[:, 1] < eyes[:, 1] + 2.25 * ear_span)
        & (np.abs(shoulders[:, 0] - ears[:, 0]) < 0.52 * ear_span)
        & (np.abs(k[:, 0, 0] - eyes[:, 0]) < 0.42 * eye_span)
        & (np.abs(k[:, 1, 1] - k[:, 2, 1]) < 0.36 * eye_span)
        & (k[:, 0, 1] > eyes[:, 1] - 0.1 * eye_span)
        & (eyes[:, 0] > box[:, 0] + 0.40 * ear_span)
        & (eyes[:, 0] < box[:, 2] - 0.40 * ear_span)
    )
    if good.mean() < 0.72:
        return None
    span = 0.65 * ear_span + 0.35 * eye_span * 2.45
    center = 0.55 * ears + 0.45 * eyes
    center[:, 1] += 0.07 * span
    return good, center, span, shoulders, shoulder_span


def _without_other_faces(shot, actor, indices, fps, center, span, valid):
    path = Path(shot["camera"]).parent.parent / "people.json"
    doc = read_json(path, {}) or {}
    frame = np.rint(indices * float(doc.get("fps", fps)) / fps).astype(int)
    ids = actor.get("source_person_ids", [])
    for t in doc.get("tracks", []):
        if t["id"] in ids:
            continue
        for run in t["runs"]:
            boxes = np.asarray(run["boxes"])
            if boxes.ndim != 2 or boxes.shape[1] < 4:
                continue
            at = np.flatnonzero(
                (frame >= run["first"])
                & (frame < min(run["end"], run["first"] + len(boxes)))
            )
            if not len(at):
                continue
            b = boxes[frame[at] - run["first"]]
            x, y = center[at].T
            borrowed = (
                (b[:, 2] - b[:, 0] > 0.85 * span[at])
                & (x >= b[:, 0])
                & (x <= b[:, 2])
                & (y >= b[:, 1] - 0.10 * span[at])
                & (y <= b[:, 1] + 0.48 * (b[:, 3] - b[:, 1]))
            )
            valid[at[borrowed]] = False
    return valid


def _joint_offset(rotations, rest, joint):
    offset = np.zeros((len(rotations), 3))
    while joint:
        p = previs_geometry.PARENTS[joint]
        offset += np.einsum("tij,j->ti", rotations[:, p], rest[joint] - rest[p])
        joint = p
    return offset


def _pixels(world, cameras, intrinsic):
    p = np.einsum("tji,tj->ti", cameras[:, :3, :3], world - cameras[:, :3, 3])
    return (
        p[:, :2]
        / np.maximum(0.06, -p[:, 2, None])
        * [1.0, -1.0]
        * intrinsic[:, [0, 1], [0, 1]]
        + intrinsic[:, :2, 2]
    )


def _turning_crop(rig, shot, actor, indices, observed, rotations, roots, cameras,
                  intrinsic, width, height, fps):
    """Fit the visible face and shoulder line when a cropped subject turns into profile."""
    if observed is None or len(shot['actors']) != 1 or len(indices) < fps or width < 2.35 * height:
        return None
    box, k = observed
    eyes = k[:, 1:3, :2].mean(1)
    shoulders = k[:, 5:7, :2].mean(1)
    span = np.linalg.norm(k[:, 5, :2] - k[:, 6, :2], axis=1)
    ear = k[:, 3, 0] - k[:, 4, 0]
    eye = k[:, 1, 0] - k[:, 2, 0]
    reliable = ((box[:, 1] < .055 * height) & (box[:, 3] > .92 * height)
                & (k[:, 5:7, 2].min(1) > .43) & (span > .95 * height)
                & (k[:, 0, 2] > .52) & (k[:, 1:3, 2].max(1) > .62)
                & (shoulders[:, 1] > .58 * height)
                & (k[:, 0, 1] < shoulders[:, 1] - .36 * height))
    front = (reliable & (k[:, 1:5, 2].min(1) > .53)
             & (eye > .11 * height) & (ear > 1.7 * eye) & (ear < 3.3 * eye)
             & (ear > .32 * span) & (ear < .57 * span)
             & (abs(k[:, 0, 0] - eyes[:, 0]) < .34 * ear))
    if (reliable.mean() < .85 or front.sum() < max(6, .22 * fps)
            or np.mean(reliable & (eyes[:, 1] < .08 * height)) < .45):
        return None
    ratio = np.median(ear[front] / span[front])
    size = span * ratio
    valid = _without_other_faces(shot, actor, indices, fps, eyes, size, reliable.copy())
    ix = np.flatnonzero(valid)
    if (len(ix) < .82 * len(indices) or ix[0] > .20*fps or ix[-1] < len(indices)-1-.20*fps
            or np.max(np.diff(ix)) > .42*fps):
        return None
    rest = np.array([rig.data.bones[name].head_local[:] for name in base_bodies.NAMES]) @ base_bodies.MODEL_TO_BODY
    center = np.asarray(rig['octap_previs_head_center']) @ base_bodies.MODEL_TO_BODY
    physical = float(rig['octap_previs_head_width'])
    head = roots + previs_portrait_framing._head_offset(rotations, rest, center)
    world_shoulders = [roots + _joint_offset(rotations, rest, j) for j in (16, 17)]
    model_shoulders = np.mean([_pixels(p, cameras, intrinsic) for p in world_shoulders], axis=0)
    model_head = _pixels(head, cameras, intrinsic)
    dz = -np.einsum('ij,ij->i', head - cameras[:, :3, 3], cameras[:, :3, 2])
    if np.min(dz[ix]) < .1:
        return None
    projected_width = physical * intrinsic[:, 0, 0] / dz
    # Use vertical shoulder-to-face separation when the crown is outside the
    # image. The eye spacing alone narrows as the face turns into profile.
    gap = model_shoulders[:, 1] - model_head[:, 1]
    if np.median(gap[ix]) < .12 * height:
        return None
    face_y = .65 * eyes[:, 1] + .35 * k[:, 0, 1] + .10 * size
    goal_width = np.clip(projected_width * (shoulders[:, 1] - face_y) / np.maximum(gap, .10 * height),
                         size, 1.55 * size)
    # A profile nose leads the head centre. The visible ear is the more
    # stable anchor and the frontal ear-to-shoulder calibration survives yaw.
    weights = k[:, 3:5, 2].clip(.01, 1.) ** 3
    face_x = .52 * np.average(k[:, 3:5, 0], axis=1, weights=weights) + .48 * eyes[:, 0]
    predicted_y = shoulders[:, 1] - gap * goal_width / projected_width
    target_y = face_y + .55 * np.clip(predicted_y-face_y, -.38*size, .38*size)
    controls = np.column_stack((face_x, target_y, goal_width))
    controls = np.column_stack([np.interp(indices, indices[ix], v[ix]) for v in controls.T])
    smoothed = previs_closeup._smooth(controls, max(1, round(.07 * fps)))
    rig['octap_cropped_shoulder_samples'] = len(ix)
    return previs_portrait_framing.frame_roots(rotations, rest, center, physical, smoothed,
                                               cameras, intrinsic)


def fit(
    rig,
    shot,
    actor,
    indices,
    observed,
    rotations,
    roots,
    cameras,
    intrinsic,
    width,
    height,
    fps,
):
    composed = _turning_crop(rig, shot, actor, indices, observed, rotations, roots, cameras,
                             intrinsic, width, height, fps)
    if composed is not None:
        return composed
    candidate = _candidate(observed, width, height, fps)
    if candidate is None:
        return roots
    valid, face, width_px, shoulders, shoulder_span = candidate
    valid = _without_other_faces(shot, actor, indices, fps, face, width_px, valid)
    good = np.flatnonzero(valid)
    if (
        len(good) < 0.70 * len(indices)
        or good[0] > 0.25 * fps
        or len(indices) - 1 - good[-1] > 0.25 * fps
        or np.max(np.diff(good)) > 0.50 * fps
    ):
        return roots
    local = previs_closeup.head_camera_points(rig, rotations, roots, cameras)
    if local is None or np.any(local[good, :, 2] >= -0.08):
        return roots
    projected = intrinsic[:, 0, 0, None] * local[:, :, 0] / (-local[:, :, 2])
    current_width = np.ptp(projected, axis=1)
    scale = width_px[good] / np.maximum(1.0, current_width[good])
    if np.percentile(scale, 20) < 1.52 or np.median(scale) > 6.0:
        return roots
    rest = (
        np.array([rig.data.bones[k].head_local[:] for k in base_bodies.NAMES])
        @ base_bodies.MODEL_TO_BODY
    )
    center = np.asarray(rig["octap_previs_head_center"]) @ base_bodies.MODEL_TO_BODY
    physical = float(rig["octap_previs_head_width"])
    world_shoulders = [_joint_offset(rotations, rest, j) + roots for j in (16, 17)]
    projected_shoulders = np.stack(
        [_pixels(p, cameras, intrinsic) for p in world_shoulders], axis=1
    )
    torso_width = np.linalg.norm(
        projected_shoulders[:, 0] - projected_shoulders[:, 1], axis=1
    )
    # Respect the actual model's proportions; use the shoulders as a bounded secondary cue.
    width_from_shoulders = shoulder_span * current_width / np.maximum(1.0, torso_width)
    goal_width = 0.76 * width_px + 0.24 * np.clip(
        width_from_shoulders, 0.85 * width_px, 1.45 * width_px
    )
    world_head = roots + previs_portrait_framing._head_offset(rotations, rest, center)
    gap = projected_shoulders.mean(1) - _pixels(world_head, cameras, intrinsic)
    head_from_shoulders = (
        shoulders - gap * (goal_width / np.maximum(1.0, current_width))[:, None]
    )
    target = face + 0.32 * np.clip(
        head_from_shoulders - face, -width_px[:, None] * 0.22, width_px[:, None] * 0.22
    )
    measured = np.column_stack((target, goal_width))
    ticks = np.arange(len(indices))
    measured = np.stack(
        [np.interp(ticks, good, col[good]) for col in measured.T], axis=1
    )
    radius = max(1, round(0.085 * fps))
    measured = previs_closeup._smooth(measured, radius)
    filt = np.hanning(2 * radius + 3)[1:-1]
    measured = np.column_stack(
        [
            np.convolve(
                np.pad(col, radius, mode="edge"), filt / filt.sum(), mode="valid"
            )
            for col in measured.T
        ]
    )
    rig["octap_cropped_face_scale_samples"] = len(good)
    return previs_portrait_framing.frame_roots(
        rotations, rest, center, physical, measured, cameras, intrinsic
    )
