"""Use an actor's measured shoulders when a cropped, turned head cannot set scale."""
import numpy as np

from . import previs_source_joints
from .previs_close_face_scale import _joint_offset, _pixels


def eligible(shot, actor):
    if (shot.get('framing_actor_count', len(shot.get('actors', ()))) != 2
            or len(actor.get('source_person_ids', ())) != 1):
        return False
    if any(shot.get(k) for k in ('driving_interior', 'near_seats', 'cabin_partition',
                                  'pavement_support', 'paired_head_framing')):
        return False
    return not any(actor.get(k) for k in ('support', 'schematic', 'complete_partial',
        'deck_contact', 'seated_profile', 'hand_supports', 'role_type', 'interaction_heads',
        'foreground_pass', 'occluded_faces', 'countershot_source', 'layered_face_reference',
        'presence'))


def fit(box, pose, rotations, rest, roots, cameras, K, size, fps, source):
    """Solve root translation from shoulder midpoint and horizontal span, keeping pose."""
    w, h = size
    shoulders = pose[:, 5:7]
    xy = shoulders[:, :, :2]
    center = xy.mean(1)
    span = xy[:, 1, 0] - xy[:, 0, 0]
    side = center[:, 0] / w
    # COCO's left shoulder appears on image left when the person's back faces us.
    # Near-coincident eyes relative to both ears rule out a measurable frontal face.
    ear_span = abs(pose[:, 3, 0] - pose[:, 4, 0])
    turned = ((pose[:, 1:5, 2].min(1) >= .40) & (ear_span > .07*h)
              & (abs(pose[:, 1, 0] - pose[:, 2, 0]) < .18*ear_span))
    cropped = ((box[:, 1] < .035*h) & (box[:, 3] > .92*h)
               & ((box[:, 0] < .045*w) | (box[:, 2] > .955*w))
               & ((side < .36) | (side > .64)) & (span > .15*w))
    if (len(box) < max(9, .75*fps) or np.mean(cropped & turned) < .68
            or np.mean(pose[:, 15:17, 2].max(1) >= .55) > .15):
        return None
    shot, actor, indices = source
    owned = previs_source_joints.observations(shot, actor, size, fps)[indices, 5:7]
    # The full-frame source resolver masks shoulders shared with another identity.
    reliable = (cropped & (shoulders[:, :, 2].min(1) >= .50) & (owned[:, :, 2].min(1) >= .50)
                & (np.linalg.norm(xy-owned[:, :, :2], axis=2).max(1) <= .05*span))
    use = np.flatnonzero(reliable)
    if (len(use) < max(8, .72*len(box)) or use[0] > .20*fps or len(box)-1-use[-1] > .20*fps
            or np.diff(use).max() > max(1, .30*fps) or np.median(owned[use, :, 2].min(1)) < .65):
        return None
    offsets = np.stack([_joint_offset(rotations, rest, j) for j in (16, 17)], axis=1)
    baseline = np.stack([_pixels(roots+off, cameras, K) for off in offsets.transpose(1, 0, 2)], axis=1)
    before = baseline[:, 1, 0] - baseline[:, 0, 0]
    if np.median(before[use]/span[use]) >= .78:
        return None
    # Hold out every third measured exposure. Fill only short gaps in measured
    # screen coordinates, so the result follows the shot's pan and optical push.
    hold = use[1:-1:3]
    train = np.setdiff1d(use, hold)
    frames = np.arange(len(box))
    target = np.stack([np.interp(frames, train, v[train]) for v in xy.reshape(-1, 4).T], axis=1)
    radius = max(1, round(.08*fps))
    window = np.hanning(2*radius+3)[1:-1]
    padded = np.pad(target, ((radius,radius),(0,0)), mode='edge')
    target = (np.lib.stride_tricks.sliding_window_view(padded, len(window), axis=0)
              @ (window/window.sum())).reshape(-1, 2, 2)
    axes = np.array([1., -1., -1.])
    local = np.einsum('tnj,tji->tni', offsets, cameras[:, :3, :3]) * axes
    rays = (target - K[:, None, :2, 2]) / K[:, None, [0, 1], [0, 1]]
    dx = rays[:, 1, 0] - rays[:, 0, 0]
    if np.any(dx <= 1e-5):
        return None
    # Each shoulder implies root_x = ray_x * (root_z + shoulder_z) - shoulder_x.
    # Equalizing the two estimates fixes depth without using either arm or the head.
    bias = rays * local[:, :, 2:] - local[:, :, :2]
    z = (bias[:, 0, 0] - bias[:, 1, 0]) / dx
    if not np.isfinite(z).all() or np.min(z[:, None] + local[:, :, 2]) <= .15:
        return None
    translation = np.column_stack(((rays*z[:, None, None] + bias).mean(1), z))
    candidate = cameras[:, :3, 3] + np.einsum('tij,tj->ti', cameras[:, :3, :3], translation*axes)
    fitted = np.stack([_pixels(candidate+off, cameras, K) for off in offsets.transpose(1, 0, 2)], axis=1)
    mid_error = np.linalg.norm(fitted.mean(1) - center, axis=1)
    span_error = abs(fitted[:, 1, 0] - fitted[:, 0, 0] - span)
    if np.mean((mid_error[hold] < .12*span[hold]) & (span_error[hold] < .16*span[hold])) < .90:
        return None
    return candidate, len(use)
