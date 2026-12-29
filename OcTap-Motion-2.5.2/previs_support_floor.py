"""Place an editable floor using source-confirmed standing support."""
import numpy as np

from . import previs_floor_contact
from .blockout_spec import mesh_parts


def _standing_sole(entry, source, size, fps):
    created, actor, indices, rotations, roots = entry
    rig = created['armature']
    if (len(indices) < 3 or rig.get('octap_custom_character') or rig.name not in source
            or any(actor.get(k) for k in ('schematic', 'support', 'complete_partial', 'role_type'))):
        return np.empty((0, 3))
    skin, joints, groups = previs_floor_contact._contact_points(
        actor['kind'], rotations, roots, rig.get('octap_block_preset', 'CLASSIC'), with_joints=True)
    feet = []
    for owners in ((4, 7, 10), (5, 8, 11)):
        points = skin[:, np.isin(groups, owners)]
        bottom = points[:, :, 2].min(axis=1, keepdims=True)
        close = points[:, :, 2] <= bottom + .004
        feet.append((points * close[..., None]).sum(axis=1) / close.sum(axis=1)[:, None])
    feet = np.stack(feet, axis=1)
    frames = np.arange(len(indices))
    side = feet[:, :, 2].argmin(axis=1)
    sole = feet[frames, side]
    ankles = source[rig.name][indices, 15 + side]
    visible = previs_floor_contact.observed_points(ankles, *size, confidence=.65, margin=0.)
    velocity = np.linalg.norm(np.gradient(feet, indices, axis=0), axis=2)[frames, side] * fps
    upright = (joints[:, 15, 2] - joints[:, 0, 2] > .22) & (joints[:, 0, 2] - sole[:, 2] > .33)
    return sole[visible & upright & (velocity < .60) & np.isfinite(sole).all(axis=1)]


def _base_height(row):
    # Footprint-aligned props may rotate around vertical; that does not move the base.
    if any(abs(x) > 1e-6 for x in row.get('rotation', ())[:2]):
        return None
    return float(row['location'][2] + min(v[2] for _, vertices, _ in mesh_parts(row) for v in vertices))


def calibrate(entries, shot, blockout, size, fps, source):
    """Move the floor and attached scenery, retaining the camera and cast gauge."""
    objects = [row for row in blockout.get('objects', []) if str(row.get('shot_id')) == str(shot['id'])]
    floors = [row for row in objects if row['name']=='地面' and row['kind']=='BOX']
    if len(floors) != 1 or any(floors[0].get('rotation', ())):
        return None
    floor = floors[0]
    samples = [_standing_sole(entry, source, size, fps) for entry in entries]
    samples = [points for points in samples if len(points) >= max(12, round(.6 * fps))]
    if not samples:
        return None
    seed = float(np.median(max(samples, key=len)[:, 2]))
    heights = np.concatenate([points[:, 2] for points in samples if abs(np.median(points[:, 2]) - seed) <= .15])
    top = float(np.median(heights))
    old_top = float(floor['location'][2] + floor['size'][2] / 2)
    delta = top - old_top
    if not np.isfinite(delta) or abs(delta) > .65:
        return None
    followers = []
    for row in objects:
        if row is floor:
            continue
        bottom = _base_height(row)
        if bottom is not None and abs(bottom - old_top) <= .025:
            followers.append(row)
    # Shared parts are still consolidated by their asset ID. This updates only
    # the placement used by the current camera's coordinate system.
    for row in [floor, *followers]:
        row['location'] = [*row['location'][:2], row['location'][2] + delta]
    return dict(floor_id=floor['id'], old_top_m=old_top, top_m=top, moved_m=delta,
                support_samples=len(heights), camera_shift_m=0., followed=[row['id'] for row in followers])
