"""Resolve floor penetration with fixed-length limbs and screen-space anchors."""

import numpy as np

from .base_bodies import MODEL_TO_BODY, NAMES
from .previs_block_motion import align
from .previs_deck_contact import _positions
from .previs_floor_contact import observed_points
from .previs_ground_camera import height_step_bounds
from .previs_step_guard import _project


def limit_root_z(roots, shift, cameras, intrinsics, allowance, *, fps=None, indices=None):
    """Clip a vertical translation by the exact perspective displacement."""
    shift = np.asarray(shift, float)
    base = _project(roots[:, None], cameras, intrinsics)[:, 0]

    def distance(weight):
        moved = roots.copy()
        moved[:, 2] += shift * weight
        uv = _project(moved[:, None], cameras, intrinsics)[:, 0]
        return np.linalg.norm(uv-base, axis=1)

    low = np.zeros(len(roots))
    high = np.ones(len(roots))
    full = distance(high)
    for _ in range(16):
        middle = (low+high)*.5
        fits = distance(middle) <= allowance
        low = np.where(fits, middle, low)
        high = np.where(fits, high, middle)
    weight = np.where(full <= allowance, 1., low)
    if fps is not None and len(roots)>1:
        actual = shift*weight
        for run in np.split(np.arange(len(roots)),np.flatnonzero(np.diff(indices)>1)+1):
            delta = actual[run]
            minimum, maximum = np.minimum(0.,delta),np.maximum(0.,delta)
            low_step,high_step = height_step_bounds(fps,[np.diff(roots[run],axis=0)],len(run))
            # Zero is always feasible. Work backwards to make upcoming
            # unsupported frames reachable, then choose the closest lift.
            for i in range(len(run)-2,-1,-1):
                minimum[i] = max(minimum[i],minimum[i+1]-high_step[i])
                maximum[i] = min(maximum[i],maximum[i+1]-low_step[i])
            delta[0] = np.clip(delta[0],minimum[0],maximum[0])
            for i in range(1,len(run)):
                delta[i] = np.clip(delta[i],max(minimum[i],delta[i-1]+low_step[i-1]),
                                   min(maximum[i],delta[i-1]+high_step[i-1]))
            actual[run] = delta
        weight = np.divide(actual,shift,out=np.zeros_like(actual),where=shift!=0)
    return shift*weight, np.where(weight > 0., distance(weight), 0.)


def floor_at(points, faces):
    floor = np.full(len(points), -np.inf)
    xy = points[:, :2]
    for polygon, normal in faces:
        edges = np.roll(polygon, -1, axis=0) - polygon
        delta = xy[:, None] - polygon[None, :, :2]
        inside = (edges[None, :, 0]*delta[..., 1] -
                  edges[None, :, 1]*delta[..., 0] >= -1e-7).all(1)
        z = polygon[0, 2] - (xy-polygon[0, :2]) @ normal[:2]/normal[2]
        floor = np.maximum(floor, np.where(inside, z, -np.inf))
    return floor


def floor_target(point, target_z, camera, visible):
    """Keep the model's existing image ray when a joint is observed."""
    goal = point.copy()
    origin = camera[:3, 3]
    if visible:
        ray = point-origin
        if abs(ray[2]) < 1e-8:
            return None
        scale = (target_z-origin[2])/ray[2]
        if scale <= 0:
            return None
        return origin + ray*scale
    goal[2] = target_z
    return goal


def solve_chain(start, middle, end, goal, bend, min_middle_z):
    """Solve the two-link triangle with a bend in the original half-plane."""
    upper, lower = (np.linalg.norm(middle-start), np.linalg.norm(end-middle))
    reach = goal-start
    length = np.linalg.norm(reach)
    if min(upper, lower, length) < 1e-6:
        return None
    axis = reach/length
    length = np.clip(length, abs(upper-lower)+1e-6, upper+lower-1e-6)
    final = start+axis*length
    along = (upper*upper-lower*lower+length*length)/(2*length)
    center = start+axis*along
    radius = np.sqrt(max(0., upper*upper-along*along))
    radial = bend-center
    radial -= axis*(radial @ axis)
    up = np.array([0., 0., 1.])-axis*axis[2]
    vertical = np.linalg.norm(up)
    if np.linalg.norm(radial) < 1e-6:
        radial = up if vertical > 1e-6 else np.cross(axis, [0., 1., 0.])
    radial /= np.linalg.norm(radial)
    if center[2]+radius*radial[2] < min_middle_z and vertical > 1e-6 and radius > 1e-6:
        up /= vertical
        rise = np.clip((min_middle_z-center[2])/(radius*vertical), -1., 1.)
        tangent = radial-up*(radial@up)
        if np.linalg.norm(tangent) < 1e-6:
            tangent = np.cross(axis, up)
        tangent /= np.linalg.norm(tangent)
        radial = rise*up + np.sqrt(max(0., 1-rise*rise))*tangent
    return center+radius*radial, final


def _rotation(matrix):
    u, _, vt = np.linalg.svd(matrix)
    u[:, -1] *= np.linalg.det(u @ vt)
    return u @ vt


def _angle(matrix):
    return float(np.arccos(np.clip((np.trace(matrix)-1)*.5, -1., 1.)))


def _filter(corrections, active, fps):
    result = np.repeat(np.eye(3)[None], len(active), axis=0)
    boundaries = np.flatnonzero(np.diff(np.r_[False, active, False]))
    fade = max(1, round(.2*fps))
    for first, last in boundaries.reshape(-1, 2):
        padded = np.pad(corrections[first:last], ((2,2),(0,0),(0,0)), mode='edge')
        for local, i in enumerate(range(first, last)):
            target = _rotation(np.tensordot([1,2,3,2,1], padded[local:local+5], axes=1))
            t = min(1., (i-first+1)/fade, (last-i)/fade)
            target = _rotation(np.eye(3)*(1-t*t*(3-2*t))+target*(t*t*(3-2*t)))
            prior = result[i-1] if i else np.eye(3)
            angle = _angle(target @ prior.T)
            if angle > np.deg2rad(15):
                weight = np.deg2rad(15)/angle
                target = _rotation(prior*(1-weight)+target*weight)
            result[i] = target
    return result


CHAINS = ((1,4,7,10,13,15), (2,5,8,11,14,16),
          (16,18,20,22,7,9), (17,19,21,23,8,10))


def solve(rig, rotations, roots, faces, source, cameras, intrinsics, size, fps, *, only_unseen=False):
    if not faces or not len(roots):
        return rotations, 0
    rest = np.asarray([rig.data.bones[name].head_local[:] for name in NAMES]) @ MODEL_TO_BODY
    points = _positions(rotations, roots, rest)
    seen = observed_points(source, *size, confidence=.65, margin=0.)
    projected = _project(points, cameras, intrinsics)
    in_frame = np.isfinite(projected).all(-1) & (projected>=0).all(-1) & (projected < size).all(-1)
    result = rotations.copy()
    solved = np.zeros(len(roots), bool)
    for upper, lower, end, distal, mid_coco, end_coco in CHAINS:
        path = points[:, [lower, end, distal]]
        z = np.column_stack([floor_at(path[:,i], faces) for i in range(3)])
        pads = np.asarray([.047, .05, .04])
        lifts = z+ pads-path[...,2]
        potential = (lifts > .022).any(1)
        joint_seen = seen[:, [mid_coco,end_coco]] & in_frame[:, [lower,end]]
        if only_unseen:
            potential &= ~joint_seen.any(1)
        corrections = np.repeat(np.eye(3)[None,None], len(roots), axis=0)
        corrections = np.repeat(corrections, 2, axis=1)
        active = np.zeros(len(roots), bool)
        for i in np.flatnonzero(potential):
            start = points[i,upper]
            middle, final, _ = path[i]
            mid_goal = (floor_target(middle, middle[2]+lifts[i,0], cameras[i], joint_seen[i,0])
                        if lifts[i,0] > .022 else middle)
            lift = max(0., lifts[i,1], lifts[i,2])
            goal = floor_target(final, final[2]+lift, cameras[i], joint_seen[i,1]) if lift else final
            if goal is None or mid_goal is None:
                continue
            pair = solve_chain(start, middle, final, goal, mid_goal, z[i,0]+pads[0])
            if pair is None:
                continue
            moved, endpoint = pair
            if max(np.linalg.norm(moved-middle), np.linalg.norm(endpoint-final)) > .52:
                continue
            corrections[i] = [align(middle-start,moved-start), align(final-middle, endpoint-moved)]
            if max(map(_angle, corrections[i])) > np.deg2rad(115):
                continue
            active[i] = True
        if not active.any():
            continue
        upper_pose = _filter(corrections[:,0], active, fps) @ rotations[:,upper]
        lower_pose = _filter(corrections[:,1], active, fps) @ rotations[:,lower]
        mid = points[:,upper]+np.einsum('tij,j->ti',upper_pose,rest[lower]-rest[upper])
        tip = mid+np.einsum('tij,j->ti',lower_pose,rest[end]-rest[lower])
        reprojection = _project(np.stack([mid,tip],axis=1), cameras, intrinsics)
        difference = np.linalg.norm(reprojection-projected[:,[lower,end]],axis=-1)
        accepted = active & (~joint_seen | (difference <= 2.)).all(1)
        old_gap = np.minimum(path[:,0,2]-z[:,0]-pads[0], path[:,1,2]-z[:,1]-pads[1])
        new_gap = np.minimum(mid[:,2]-floor_at(mid,faces)-pads[0],tip[:,2]-floor_at(tip,faces)-pads[1])
        accepted &= new_gap >= old_gap-1e-5
        result[accepted,upper] = upper_pose[accepted]
        result[accepted,lower] = lower_pose[accepted]
        solved |= accepted
    return result, int(solved.sum())
