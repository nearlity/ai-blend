"""Restore measured resting arms in the final view of a supported portrait."""
import numpy as np

from .previs_assembly_motion import lowpass
from .previs_floor_contact import observed_points


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1.e-9)


def _reach(start, original, camera, ray, normal, limit):
    """Pick one ray/sphere branch per take, then stay outside the torso plane."""
    delta = original - start
    length = np.linalg.norm(delta, axis=1, keepdims=True)
    if length.min() < 1.e-6:
        return
    offset = camera - start
    lateral = offset - ray * (offset * ray).sum(1, keepdims=True)
    depth = np.sqrt(np.maximum(0., length**2 - (lateral*lateral).sum(1, keepdims=True)))
    sign = 1. if np.median((delta * ray).sum(1)) > 0. else -1.
    aim = _unit(lateral + sign*ray*depth)
    along = (aim @ normal)[:, None]
    minimum = (np.asarray(limit).reshape(-1, 1) - (start @ normal)[:, None]) / length
    if minimum.max() >= 1.:
        return
    cos = np.maximum(along, minimum)
    tangent = _unit(aim - along*normal)
    direction = cos*normal + np.sqrt(np.maximum(0., 1.-cos**2))*tangent
    if not np.allclose(np.linalg.norm(direction, axis=1), 1.):
        return
    return start + length * direction


def _project(points, view, size):
    q = (points @ view[:, :, :3].transpose(0, 2, 1)) + view[:, None, :, 3]
    return (q[:, :, :2] / q[:, :, 2:] * [1., -1.] + 1.) * (.5*np.array(size))


def _plan(points, view, observed, size, fps, shape):
    """Solve in the rigid torso frame. Keep the complete lower block clear."""
    h = size[1]
    good = observed_points(observed, *size, confidence=.48, margin=0.).all(1)
    good &= observed[:, [0, 2], 2].min(1) >= .65
    if good.mean() < .85 or np.diff(np.r_[-1, np.flatnonzero(good), len(good)]).max() > .2*fps+1:
        return
    targets = observed[:, 1:, :2].copy().reshape(len(good), 4)
    for series in targets.T:
        series[~good] = np.interp(np.flatnonzero(~good), np.flatnonzero(good), series[good])
    targets = lowpass(targets.reshape(-1, 2, 2), max(1, round(.12*fps)))
    if np.ptp(targets, axis=0).max() > .18*h:
        return
    if (not np.isfinite(points).all() or not np.isfinite(view).all()
            or np.min(np.abs(np.linalg.det(view[:, :, :3]))) < 1.e-8
            or np.min((points*view[:, None, 2, :3]).sum(2) + view[:, None, 2, 3]) <= .01):
        return
    before = _project(points, view, size)
    error = np.linalg.norm(before[:, 1:] - targets, axis=2)
    if np.median(error[:, 1]) < .095*h:
        return
    shoulder, elbow, wrist = points.transpose(1, 0, 2)
    sign = np.sign(np.median(shoulder[:, 0]))
    fore = wrist - elbow
    side = np.array([sign, 0., 0.])
    corner, radius, reach = shape
    # Use the front corner's tangent for an arm returning across the chest,
    # and the side plane for an extended arm beside the torso.
    across = np.median(fore @ side) < -.25*np.median(np.linalg.norm(fore, axis=1))
    if across:
        if np.median(fore[:, 1]) >= 0.:
            return
        normal = _unit(side + np.array([0., -1., 0.]))
    else:
        if (np.median(observed[good, 1, 2]) < .65
                or np.median(np.linalg.norm(targets[:, 1]-targets[:, 0], axis=1)) < .28*h):
            return
        normal = side
    threshold = normal @ corner + radius * (.85 if across else 1.65)
    camera = np.linalg.solve(view[:, :, :3], -view[:, :, 3:])[:, :, 0]
    # The observed wrist is inside the native lower block. Leave room for
    # its cross section when a source wrist almost touches the lower crop.
    aim = targets.copy()
    if not across:
        projected = np.linalg.norm(view[:, 1, :3], axis=1)*radius*h*.5 / (
            (view[:, 2, :3]*elbow).sum(1) + view[:, 2, 3])
        aim[:, 1, 1] = np.minimum(aim[:, 1, 1], h - 1.25*projected)
    ndc = (aim / size * 2.-1.) * [1., -1.]
    rays = np.concatenate([ndc, np.ones_like(ndc[:, :, :1])], axis=2)
    rays = _unit(np.linalg.solve(view[:, :, :3], rays.transpose(0, 2, 1)).transpose(0, 2, 1))
    mid = _reach(shoulder, elbow, camera, rays[:, 0], normal, threshold)
    if mid is None:
        return
    # The forearm mesh extends past the wrist pivot. Bound its distal cap.
    floor = (mid @ normal)*(1.-1./reach) + threshold/reach
    end = _reach(mid, mid+fore, camera, rays[:, 1], normal, floor)
    if end is None:
        return
    result = np.stack((shoulder, mid, end), axis=1)
    after = _project(result, view, size)
    distance = np.linalg.norm(after[:, 1:] - targets, axis=2)
    if (not np.isfinite(after).all() or np.max(np.linalg.norm(np.diff(after, axis=0), axis=2)) > .10*h
            or np.median(distance[:, 1]) >= np.median(error[:, 1]) - .02*h
            or np.median(distance[:, 0]) > np.median(error[:, 0]) + .17*h):
        return
    return result


def _shape(surface, side, arm):
    from . import base_bodies
    (vertices, weights), _, _ = surface
    rest = vertices @ base_bodies.MODEL_TO_BODY.T
    torso = rest[weights[:, 0] > .9]
    block = rest[weights[:, 18+side] > .9]
    if not len(torso) or len(block) < 4:
        return
    corner = np.array([torso[:, 0].max() if not side else torso[:, 0].min(), torso[:, 1].min(), 0.])
    axis = np.array(arm.tail_local) - np.array(arm.head_local)
    along = (block-arm.head_local[:]) @ _unit(axis)
    cap = block[along < along.mean()]
    if len(cap) < 2:
        return
    radius = .5*np.linalg.norm(np.ptp(cap, axis=0))
    return corner, radius, max(1., along.max()/np.linalg.norm(axis))


def keys(context, camera, rig, sample, size, fps):
    from .previs_observed_arms import _surface
    from .previs_sole_guard import _local_quaternions
    from .previs_block_motion import align
    surface = _surface(rig)
    if not surface:
        return {}
    scene = context.scene
    graph = context.evaluated_depsgraph_get()
    hips = rig.pose.bones['hips']
    result = {}
    for side, label in enumerate(('left', 'right')):
        bones = [rig.pose.bones.get(label+'_'+part) for part in ('upper_arm', 'forearm', 'hand')]
        if not all(bones) or any(b.constraints or b.rotation_mode != 'QUATERNION' for b in bones):
            continue
        shape = _shape(surface, side, bones[1].bone)
        if not shape:
            continue
        points, views, rotations = [], [], []
        for frame in sample['frames']:
            scene.frame_set(int(frame))
            body = rig.matrix_world @ hips.matrix @ hips.bone.matrix_local.inverted()
            proj = camera.calc_matrix_camera(graph, x=size[0], y=size[1])
            views.append(np.array(proj @ camera.matrix_world.normalized().inverted() @ body)[[0, 1, 3]])
            local = body.inverted() @ rig.matrix_world
            points.append([local @ bone.head for bone in bones])
            rotations.append(np.array(body.to_3x3().normalized()))
        points = np.array(points)
        src = sample['source'][0][:, [5+side, 7+side, 9+side]]
        plan = _plan(points, np.array(views), src, size, fps, shape)
        if plan is None:
            continue
        result[label] = []
        for i, frame in enumerate(sample['frames']):
            scene.frame_set(int(frame))
            rot = rotations[i]
            changes = [rot @ align(a, b) @ rot.T for a, b in
                       zip(np.diff(points[i], axis=0), np.diff(plan[i], axis=0))]
            values = list(zip(bones[:2], _local_quaternions(rig, bones[:2], changes)))
            result[label].append((int(frame), None, values))
    return result


def clear_sides(context, rig, frames, sides):
    """Check evaluated triangles, including the cap beyond the wrist pivot."""
    from .previs_observed_arms import _surface, _arm_overlap_test
    surface = _surface(rig)
    if not surface:
        return set()
    tests = {label: _arm_overlap_test(surface, side) for side, label in enumerate(('left', 'right'))
             if label in sides}
    mesh = next(obj for obj in rig.children if obj.type == 'MESH' and obj.find_armature() == rig)
    graph = context.evaluated_depsgraph_get()
    coords = np.empty((len(surface[0][0]), 3), dtype=np.float32)
    for frame in frames:
        context.scene.frame_set(int(frame))
        vertices = mesh.evaluated_get(graph).data.vertices
        if len(vertices) != len(coords):
            return set()
        vertices.foreach_get('co', coords.ravel())
        tests = {label: test for label, test in tests.items() if test and not test(coords)}
        if not tests:
            break
    return set(tests)
