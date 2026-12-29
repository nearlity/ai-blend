"""Remove short pose reversals that have no corresponding source motion."""

import numpy as np

from .previs_assembly_motion import lowpass
from .previs_temporal_review import reversals


_WITNESSES = {
    0: ('head', ('neck', 'head')),
    5: ('left_upper_arm', ('left_shoulder', 'upper_chest')),
    6: ('right_upper_arm', ('right_shoulder', 'upper_chest')),
    7: ('left_forearm', ('left_upper_arm',)),
    8: ('right_forearm', ('right_upper_arm',)),
    9: ('left_hand', ('left_forearm',)),
    10: ('right_hand', ('right_forearm',)),
    11: ('left_thigh', ('hips',)),
    12: ('right_thigh', ('hips',)),
    13: ('left_shin', ('left_thigh',)),
    14: ('right_shin', ('right_thigh',)),
    15: ('left_foot', ('left_shin',)),
    16: ('right_foot', ('right_shin',)),
}


def _sample(scene, camera, rig, frames, size, bones):
    from bpy_extras.object_utils import world_to_camera_view

    source = np.full((len(frames), 17, 2), np.nan)
    stances = {name: np.empty((len(frames), 4)) for name in bones}
    for i, frame in enumerate(frames):
        scene.frame_set(int(frame))
        for key, (joint, _) in _WITNESSES.items():
            if joint not in rig.pose.bones or rig.hide_render:
                continue
            uv = world_to_camera_view(scene, camera, rig.matrix_world @ rig.pose.bones[joint].head)
            if uv.z > .01:
                source[i, key] = (uv.x*size[0], (1.-uv.y)*size[1])
        for name in stances:
            stances[name][i] = rig.pose.bones[name].rotation_quaternion
    return source, stances


def _scores(source, screen, frames, fps, height):
    excursion = np.nan_to_num(reversals(source, screen-source, fps, frames))
    limit = max(1.5, .005*height)
    return excursion, limit


def _propose(frames, stances, excursion, limit, radius, baseline=None, owned=None):
    visible = np.ones_like(excursion, dtype=bool) if baseline is None else baseline.copy()
    adjacent = np.diff(frames) == 1
    writable = np.ones(len(frames), bool)
    if owned is not None:
        visible[owned] = False
        # The curve writer inserts guard keys at f-1 and f+1. Keep those
        # keys on the editable side of a contact or construction interval.
        writable[:-1] &= ~(adjacent & owned[1:])
        writable[1:] &= ~(adjacent & owned[:-1])
    flagged = (excursion > limit) & visible
    by_bone = {}
    for key, (_, parts) in _WITNESSES.items():
        if not flagged[:, key].any():
            continue
        for part in parts:
            if part in stances:
                by_bone.setdefault(part, []).append(key)
    edits = {}
    for bone, keys in by_bone.items():
        poses = stances[bone]
        # The chest and hips can have two witnesses. A handoff between
        # them is a boundary even if one of the two is always visible.
        support = visible[:, keys] & np.isfinite(poses).all(axis=1)[:, None]
        affected = (flagged[:, keys] & support).any(axis=1)
        continuous = adjacent & (support[1:] == support[:-1]).all(axis=1)
        for rows in np.split(np.arange(len(frames)), np.flatnonzero(~continuous)+1):
            if not affected[rows].any():
                continue
            q = poses[rows]
            signs = np.cumprod(np.r_[1., np.where((q[1:]*q[:-1]).sum(-1) < 0., -1., 1.)])
            q *= signs[:, None]
            target = lowpass(q, radius)
            target /= np.linalg.norm(target, axis=1, keepdims=True).clip(1.e-8)
            influence = lowpass(affected[rows].astype(float), 1)[:, None]
            corrected = q*(1.-influence)+target*influence
            corrected /= np.linalg.norm(corrected, axis=1, keepdims=True).clip(1.e-8)
            write = (influence[:, 0] > 0.) & writable[rows]
            for index, updated in zip(rows[write], corrected[write]):
                original = poses[index]
                updated = -updated if updated @ original < 0. else updated
                edits.setdefault(bone, {})[int(frames[index])] = (tuple(original), tuple(updated))
    return edits


def finish(context, cast, data):
    from .previs_pose_constraints import _restore, _save_curve_samples
    from .previs_source_joints import observations
    from .people_contact_groups import construction_mask

    scene = context.scene
    size = (data['width'], data['height'])
    fps = data['fps']
    saved = scene.frame_current, scene.frame_subframe
    report = []
    try:
        for camera, rig, shot, actor in cast:
            if (rig.get('octap_custom_character') or not rig.animation_data or not rig.animation_data.action
                    or actor.get('schematic') or actor.get('hand_supports') or actor.get('support')):
                continue
            bones = {part for _, names in _WITNESSES.values() for part in names
                     if part in rig.pose.bones and not rig.pose.bones[part].constraints
                     and rig.pose.bones[part].rotation_mode == 'QUATERNION'}
            if not bones:
                continue
            evidence = observations(shot, actor, size, fps)
            points = evidence[:, :, :2].copy()
            points[(evidence[..., 2] < .65) | (points < 0).any(-1) | (points >= size).any(-1)] = np.nan
            frames = np.arange(shot['first']+1, shot['end']+1)
            owned = construction_mask(shot,actor,frames-shot['first']-1)
            points[owned] = np.nan
            if len(frames) < 5 or np.isfinite(points).sum() < 20:
                continue
            screen, stances = _sample(scene, camera, rig, frames, size, bones)
            excursion, limit = _scores(points, screen, frames, fps, size[1])
            baseline = np.isfinite(screen).all(-1) & np.isfinite(points).all(-1)
            rejected, accepted = [], []
            before_flags = int(np.count_nonzero(excursion.max(1) > limit))
            for strength in (1, 2, 3):
                if not (excursion > limit).any():
                    break
                edits = _propose(frames, stances, excursion, limit, max(1, int(np.ceil(.125*fps))*strength),
                                 baseline=baseline, owned=owned)
                if not edits:
                    break
                original, candidate, slot = _save_curve_samples(rig, edits)
                revised, new_stances = _sample(scene, camera, rig, frames, size, bones)
                checked, _ = _scores(points, revised, frames, fps, size[1])
                prior_cost = np.maximum(excursion-limit, 0.).sum()
                new_cost = np.maximum(checked-limit, 0.).sum()
                prior_error = np.linalg.norm(screen-points, axis=-1)[baseline]
                new_error = np.linalg.norm(revised-points, axis=-1)[baseline]
                if (prior_error.size and np.isfinite(new_error).all()
                        and np.median(new_error) <= np.median(prior_error) + .01*size[1]
                        and new_cost < prior_cost and np.count_nonzero(checked > limit) <= np.count_nonzero(excursion > limit)):
                    excursion, screen, stances = checked, revised, new_stances
                    accepted.append(dict(strength=strength, corrected_frames=sorted({frame for rows in edits.values()
                                                                                    for frame in rows})))
                else:
                    _restore(rig, original, candidate, slot)
                    rejected.append(strength)
            if before_flags:
                report.append(dict(shot=str(shot['id']), actor=str(actor['id']), before=before_flags,
                                   remaining_frames=frames[excursion.max(1) > limit].tolist(),
                                   accepted=accepted, rollbacks=rejected))
    finally:
        scene.frame_set(saved[0], subframe=saved[1])
    return report
