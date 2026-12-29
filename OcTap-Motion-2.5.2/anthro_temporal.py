"""Temporal continuity of observations on a single biped character track."""
import numpy as np


def _spans(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(int)))
    return edges.reshape(-1, 2)


def _face_visible(kp, width):
    eyes = kp[:, [1, 2]]
    span = eyes[:, 0, 0] - eyes[:, 1, 0]
    centre = eyes[:, :, 0].mean(1)
    return ((eyes[:, :, 2].min(1) > .29) & (span > .025 * width)
            & (np.abs(kp[:, 0, 0] - centre) < .8 * span))


def sample(points, boxes, indices, fps):
    """Restore brief reversed body labels with two-sided facial evidence before interpolation."""
    points = points.copy()
    width = np.maximum(1., boxes[:, 2] - boxes[:, 0])
    shoulders = (points[:, 5, 0] - points[:, 6, 0]) / width
    face = _face_visible(points, width)
    for first, end in _spans(shoulders < .12):
        if first < 2 or end + 2 > len(points) or end-first > 16:
            continue
        edges = [first-2,first-1,end,end+1]
        if not (shoulders[edges] > .18).all() or face[max(0,first-3):end+3].mean() < .48:
            continue
        pair = points[first:end, 5:].reshape(-1, 6, 2, 3)
        reversed_sides = shoulders[first:end] < -.12
        pair[reversed_sides] = pair[reversed_sides, :, ::-1, :].copy()
        # A collapsed chain between two broad frontal poses is ambiguous.
        pair[~reversed_sides, :, :, 2] *= .25
    t = np.clip(np.asarray(indices) * (30. / fps), 0, len(points)-1)
    left = t.astype(int)
    right = np.minimum(left+1, len(points)-1)
    fraction = (t-left)[:, None]
    return (points[left] + (points[right]-points[left]) * fraction[:, :, None],
            boxes[left] + (boxes[right]-boxes[left]) * fraction)


def frontal_rotation(rotations, rest, kp, boxes, cameras, fps):
    """Repair a transient false yaw only when the shoulders stay broad and the face visible."""
    width = np.maximum(1., boxes[:, 2] - boxes[:, 0])
    face = _face_visible(kp, width)
    shoulder_span = np.abs(kp[:, 5, 0] - kp[:, 6, 0])
    bilateral = (shoulder_span > .22 * width) & (kp[:, [5,6], 2].min(1) > .24)
    span = rotations[:,9] @ (rest[16] - rest[17])
    in_camera = np.einsum('fi,fij->fj', span, cameras[:,:3,:3])
    yaw = np.arctan2(in_camera[:,2], in_camera[:,0])
    correction = np.zeros(len(kp))
    # An excursion is eligible only between two near-frontal estimates.
    # A real turn seen from the back, a cut or sustained turn stays intact.
    for first, end in _spans(np.abs(yaw) > np.deg2rad(27)):
        n = end - first
        if first == 0 or end == len(kp) or n > round(.78 * fps):
            continue
        pad = max(2, round(.10 * fps))
        edges = np.r_[np.arange(max(0, first-pad),first),np.arange(end,min(len(kp),end+pad))]
        if (face[edges] & bilateral[edges]).mean() < .55:
            continue
        if face[first:end].mean() < .48 or bilateral[first:end].mean() < .68:
            continue
        if np.max(np.abs(yaw[first:end])) < np.deg2rad(68):
            continue
        reference = np.linspace(yaw[first-1],yaw[end],n+2)[1:-1]
        correction[first:end] = yaw[first:end] - reference
    if not np.any(correction):
        return rotations
    c, s = np.cos(correction), np.sin(correction)
    turn = np.broadcast_to(np.eye(3), (len(kp),3,3)).copy()
    turn[:,0,0], turn[:,0,2] = c,s
    turn[:,2,0], turn[:,2,2] = -s,c
    world = cameras[:,:3,:3] @ turn @ cameras[:,:3,:3].transpose(0,2,1)
    return world[:,None] @ rotations


def smooth_rotations(rotations, fps):
    """A short symmetric average on SO(3) reduces frame chatter without phase delay."""
    if len(rotations) < 5:
        return rotations
    radius = max(1, min(3, round(fps*.035)))
    kernel = np.arange(1, radius+2, dtype=float)
    kernel = np.r_[kernel, kernel[-2::-1]]
    kernel /= kernel.sum()
    padded = np.pad(rotations, ((radius,radius),(0,0),(0,0),(0,0)), mode='edge')
    mean = sum(weight * padded[i:i+len(rotations)] for i,weight in enumerate(kernel))
    u, _, vh = np.linalg.svd(mean)
    u[:,:,:,-1] *= np.linalg.det(u @ vh)[:,:,None]
    return u @ vh
