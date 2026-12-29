"""Continuous support for a single upright, measured rigid-block actor."""
import numpy as np

from . import previs_assembly_motion as motion
from .previs_finish_camera import _exp
from .previs_finish_ground_smoothing import _bounded_curve


def eligible(shot, actor):
    """Do not take over inserts, held-object work, paired or seated actors."""
    return (len(shot.get('actors', ())) == 1
            and not any(shot.get(k) for k in ('contact_groups', 'held_props', 'detail_view',
                                              'repeated_exposures', 'vehicle_view', 'verified_exit_framing'))
            and not any(actor.get(k) for k in ('schematic', 'support', 'complete_partial', 'role_type',
                                               'seated_profile', 'continuity_subject'))
            and len(actor.get('source_person_ids', ())) <= 1)


def _ordinary(sample, fps):
    if (len(sample['frames']) < max(8, round(.5*fps))
            or not sample['ground_editable'].all() or sample['contact_ground_owned']
            or sample['constructed'].any() or sample['posture_exempt'].any()
            or not sample['support'].any(1).all()
            or sample['seen'].any(1).mean() < .5 or sample['seen'].mean(0).min() < .30):
        return False
    legs, angle = sample['legs'], sample['angles']
    if not np.isfinite(legs).all() or not np.isfinite(angle).all():
        return False
    lengths = np.linalg.norm(np.diff(legs, axis=2), axis=-1)
    reach = np.median(lengths.sum(2))
    thigh_drop = legs[:, :, 0, 2]-legs[:, :, 1, 2]
    if (lengths.min() < .08 or np.any(thigh_drop < .60*lengths[:, :, 0])
            or np.any(angle.min(1) > 30.) or angle.max() > 90.):
        return False
    travel = np.linalg.norm(np.ptp(sample['joints'][:, 0, :2], axis=0))
    if travel < .18*reach:
        return angle.max() < 25. and sample['gait'].mean() < .1
    # A step needs a flexed moving leg and an observed support on the
    # opposite side. Require the two phases, not just a drifting pelvis.
    swing = (sample['gait'][:, None] & sample['seen'] & ~sample['support']
             & (angle > 25.) & (sample['source_bend'] > 16.))
    return (travel > .5*reach and sample['gait'].mean() > .4
            and swing.sum(0).min() >= max(2, round(.08*fps)))


def _unit(v):
    return v / np.maximum(1.e-8, np.linalg.norm(v, axis=-1, keepdims=True))


def _turn(v):
    return _exp(v.reshape(-1, 3)).reshape(v.shape[:-1]+(3, 3))


def _bend(sample, fps):
    """Remove only excess flexion in support. Share the angle by link length."""
    angle = sample['angles']
    upper, lower = np.diff(sample['legs'], axis=2).transpose(2, 0, 1, 3)
    normal = _unit(np.cross(upper, lower))
    # A nearly straight knee has no reliable instantaneous flexion plane.
    # Use its neighbours there, retaining the observed plane on a full swing.
    smooth = _unit(motion.lowpass(normal, max(1, round(fps*.1))))
    direction = _unit(smooth+(normal-smooth)*np.clip((angle[..., None]-16.)/18., 0., 1.))
    target = np.where(sample['gait'][:, None], 11., 7.)
    needed = np.where(sample['support'], np.maximum(angle-target, 0.), 0.)
    room = np.maximum(0., angle-4.)
    # A witnessed swing apex must survive an adjacent loss of ankle visibility.
    # Constrain peaks when the measured 2D bend corroborates the 3D estimate.
    peaks = ((angle > 35.) & sample['seen'] & ~sample['support'] & (sample['source_bend'] > angle-6.)
             & (angle >= np.maximum(np.roll(angle, 1, axis=0), np.roll(angle, -1, axis=0))))
    peaks[[0, -1]] = False
    room[peaks] = 4.
    # Near the picture edge a short witnessed step can precede a full
    # gait track. Retain visible flexion with room to return to support.
    partial = (~sample['gait'][:, None] & sample['seen'] & ~sample['support']
               & (sample['source_bend'] > 30.) & (angle > 30.))
    for side in range(2):
        visible = np.flatnonzero(partial[:, side])
        for run in motion.contiguous(visible):
            if len(run) < max(3, round(.1*fps)):
                continue
            middle = visible[run[len(run)//2]]
            # Budget 120 degrees/s over the shorter half of the step.
            minimum = min(30., 7.+60.*len(run)/fps)
            room[middle, side] = min(room[middle, side], angle[middle, side]-minimum)
    correction = np.column_stack([_bounded_curve(needed[:, side], room[:, side], 200.*(fps/30.)**4)
                                  for side in range(2)])
    bend = direction*np.deg2rad(correction)[..., None]
    first = np.linalg.norm(upper, axis=-1)
    second = np.linalg.norm(lower, axis=-1)
    share = second/(first+second)
    return _turn(bend*share[..., None]), _turn(bend*(share[..., None]-1.))


def _tilt(skin, hips, floor, sample, *, bounded=False):
    """Keep both shoes reachable at double support without changing flexion.

    Project the smoothest common rotation of each leg onto the allowable
    difference in sole heights. A point p relative to its hip has vertical
    derivatives (p.y, -p.x) under infinitesimal X/Y rotations.
    """
    support, gait = sample['support'], sample['gait'][:, None]
    swing = sample['angles'][:, ::-1] > 22.
    # Keep a clear swing above the planted side. Near handoff either sole
    # can be lower and forcing an exact order creates a one-frame reversal.
    limit = np.where(support, np.where(gait, np.where(swing, -.002, np.inf), .011), np.inf)
    shift = np.zeros_like(hips)

    def soles():
        world = skin @ _turn(shift).swapaxes(-1, -2)
        lowest = np.argmin(world[..., 2], axis=2)
        point = np.take_along_axis(world, lowest[..., None, None], axis=2)[:, :, 0, :]
        return point[..., 2]+hips[..., 2]-floor, point

    for _ in range(260):
        # Squared norm of the second-difference operator is at most 16.
        curvature = np.diff(shift, n=2, axis=0)
        gradient = .00065*shift
        gradient[:-2] += curvature
        gradient[1:-1] -= 2.*curvature
        gradient[2:] += curvature
        shift -= .060*gradient
        gaps, point = soles()
        excess = np.maximum(0., gaps-gaps[:, ::-1]-limit)
        if not excess.any() and np.max(np.abs(gradient)) < 1.e-7:
            break
        dz = np.stack((point[..., 1], -point[..., 0], np.zeros_like(gaps)), axis=-1)
        amount = (excess[:, 1]-excess[:, 0])/np.maximum(.004, (dz**2).sum((1, 2)))
        shift += np.clip(amount, -.25, .25)[:, None, None]*np.array([1., -1.])[None, :, None]*dz
        if bounded:
            # Project both horizontal rotation components together. The next
            # iteration can still distribute the remaining gap to the other leg.
            radius = np.linalg.norm(shift, axis=-1, keepdims=True)
            shift *= np.minimum(1., (.25-1.e-8)/np.maximum(radius, 1.e-8))
    return _turn(shift), soles()[0]


def _walk_window(sample):
    """Work only on one connected entrance or exit, never bridge an absence."""
    present = sample['present']
    if present.all():
        return sample
    active = np.flatnonzero(present)
    if (not len(active) or np.any(np.diff(active) != 1)
            or (active[0] > 0 and active[-1] < len(present)-1)
            or sample['gait'][active].mean() <= .4):
        return None
    span = slice(active[0], active[-1]+1)
    # Restrict only the arrays used in plan and key insertion. Verification
    # still evaluates the full original and trial actions on the whole shot.
    fields = ('frames', 'joints', 'legs', 'soles', 'shells', 'foot_gap', 'support', 'gait',
              'angles', 'source_bend', 'seen', 'visible_ankles', 'constructed', 'ground_editable',
              'posture_exempt', 'present')
    return {**sample, **{k: sample[k][span] for k in fields}}


def _support_lift(sample, low, high, fps):
    """Penalise world height curvature if the incoming root already bounces."""
    height = sample['joints'][:, 0, 2]
    velocity = np.diff(height)
    support = sample['support']
    steady = (support[:-2] & support[1:-1] & support[2:] & sample['seen'][1:-1]).any(1)
    reach = np.median(np.linalg.norm(np.diff(sample['legs'], axis=2), axis=-1).sum(2))
    reversal = ((velocity[:-1]*velocity[1:] < 0.)
                & (np.abs(np.diff(velocity)) > .02*reach*max(1., (30./fps)**2)))
    datum = 0.
    if np.count_nonzero(steady & reversal & sample['gait'][1:-1]) >= 2:
        # The same shift on both bounds leaves every foot clearance intact.
        datum = height-np.median(height)
    return _bounded_curve(low+datum, high+datum, 220.*(fps/30.)**4)-datum


def _passing_room(sample, shell, hip, tilt, shin, fps):
    """Open the swing a little when both measured steps catch the other shin."""
    support = sample['support']
    moving = (sample['gait'][:, None] & ~support & support[:, ::-1] & sample['seen'][:, ::-1]
              & (sample['angles'] > 30.) & (sample['source_bend'] > 32.)
              & sample.get('visible_ankles', sample['seen']))
    if not moving.any(0).all():
        return None
    points = shell @ tilt.swapaxes(-1, -2)+hip[:, :, None, :]
    near = (points.min(2) <= points.max(2)[:, ::-1]).all((1, 2))
    if not (moving & near[:, None]).any(0).all():
        return None
    across = hip[:, 1]-hip[:, 0]
    across[:, 2] = 0.
    across = _unit(across)
    lower = sample['legs'][:, :, 2]-sample['legs'][:, :, 1]
    direction = (tilt @ shin @ lower[..., None])[..., 0]
    # Check the actual block vertices along the hip line and its projection
    # onto each shin's transverse plane. Ignore one-sided near misses.
    normal = _unit(np.cross(direction, np.cross(across[:, None], direction)))
    axes = np.concatenate((across[:, None], normal), axis=1)
    projection = points @ axes[:, None].swapaxes(-1, -2)
    gap = (projection[:, 1].min(1)-projection[:, 0].max(1)).max(1)
    blocked = moving & (near & (gap < 0.))[:, None]
    if not blocked.any(0).all():
        return None
    # Use the middle of the shin as the lever arm. A common turn about the
    # hip leaves flexion alone. No correction on a planted foot.
    length = np.median(np.linalg.norm(direction, axis=-1))
    angle = np.minimum(.055, (.005*length-gap)/(1.35*length))
    offset = np.zeros_like(sample['angles'], dtype=float)
    radius = max(2, round(.16*fps))
    for i, side in np.argwhere(blocked):
        run = slice(max(0, i-radius), min(len(offset), i+radius+1))
        fade = .5+.5*np.cos(np.pi*(np.arange(run.start, run.stop)-i)/radius)
        offset[run, side] = np.maximum(offset[run, side], angle[i]*fade)
    offset[support] = 0.
    axis = np.cross([0., 0., -1.], across)
    return _turn((offset*np.array([-1., 1.]))[..., None]*axis[:, None])


def plan(sample, fps):
    """Return world rotation offsets and a vertical root path, or keep the old solver."""
    if not _ordinary(sample, fps):
        return None
    heights = sample['soles'][..., 2]-sample['foot_gap']
    if not np.isfinite(heights).all() or np.ptp(heights) > .001:
        return None
    # In this rigid preset the sole and mitten are integral to the lower
    # segment. A separate foot mesh requires the general solver.
    shells = sample['shells']
    if any(row is None or any(not len(shin) or len(foot) for shin, foot in row) for row in shells):
        return None
    if len({len(shin) for row in shells for shin, _ in row}) != 1:
        return None
    vertices = np.array([[shin for shin, _ in row] for row in shells])
    legs = sample['legs']
    hip, knee = legs[:, :, 0], legs[:, :, 1]
    thigh, shin = _bend(sample, fps)
    upper = (thigh @ (knee-hip)[..., None])[..., 0]
    shell = (vertices-knee[:, :, None, :]) @ shin.swapaxes(-1, -2)+upper[:, :, None, :]
    tilt, gaps = _tilt(shell, hip, np.median(heights), sample)
    outside = np.max(np.abs(motion._rotvec(tilt)), axis=(1, 2)) > .25
    if outside.any():
        # A cropped ankle must not force an excessive rotation. Only retry
        # when neither ankle can be seen and an actual walk was measured.
        if sample.get('visible_ankles', sample['seen'])[outside].any() or not sample['gait'].any():
            return None
        tilt, gaps = _tilt(shell, hip, np.median(heights), sample, bounded=True)
        if np.any((gaps-gaps.min(1)[:, None])[sample['support']] > .014):
            return None
    else:
        space = _passing_room(sample, shell, hip, tilt, shin, fps)
        if space is not None:
            # Refit height with the same limits after moving the swing leg.
            adjusted, heights_after = _tilt(shell @ space.swapaxes(-1, -2), hip, np.median(heights), sample)
            excess = heights_after-heights_after.min(1)[:, None]
            if (np.max(np.abs(motion._rotvec(adjusted))) <= .25
                    and np.all(excess[sample['support']] <= .014)):
                thigh, shin = space @ thigh, space @ shin
                tilt, gaps = adjusted, heights_after
    # One shared vertical path moves both legs. Keep measured clearance and
    # absorb only the residual within the available support interval.
    minimum = gaps.min(1)
    loaded = np.max(np.where(sample['support'], gaps, -np.inf), axis=1)
    low = .002-minimum
    high = np.minimum(.013-minimum, .016-loaded)
    lift = _support_lift(sample, low, np.maximum(low, high), fps)
    if (np.max(np.abs(lift)) > .4 or np.max(np.abs(motion._rotvec(tilt))) > .25
            or not np.isfinite(lift).all()):
        return None
    return np.stack((tilt@thigh, tilt@shin), axis=2), lift


def _keys(scene, rig, sample, rotations, lift, pelvis=None):
    from mathutils import Vector
    from .previs_sole_guard import _local_quaternions

    keys = []
    for i, frame in enumerate(sample['frames']):
        scene.frame_set(int(frame))
        delta = Vector((0., 0., lift[i]))
        if rig.parent:
            delta = (rig.parent.matrix_world @ rig.matrix_parent_inverse).to_3x3().inverted_safe() @ delta
        values = []
        if pelvis is not None:
            hip, spine = rig.pose.bones['hips'], rig.pose.bones['spine']
            values.extend(zip((hip, spine), _local_quaternions(rig, [hip, spine], [pelvis[i]])))
        for side in (0, 1):
            bones = sample['bones'][4+3*side:7+3*side]
            if pelvis is None:
                values.extend(zip(bones, _local_quaternions(rig, bones, rotations[i, side])))
            else:
                turns = [pelvis[i], *rotations[i, side]]
                values.extend(zip(bones, list(_local_quaternions(rig, [hip, *bones], turns))[1:]))
        keys.append((int(frame), rig.delta_location.copy()+delta, values))
    return keys


def _leg_clearance(points, triangles, hip, axis, overlap, limit=.095):
    """Minimum symmetric opening needed for an observed left/right mesh crossing."""
    def blocked(angle):
        rotation = _turn(axis[None]*np.array([[-angle], [angle]]))
        posed = (points-hip[:, None]) @ rotation.swapaxes(1, 2)+hip[:, None]
        return overlap(posed, triangles)

    if not blocked(0.) or blocked(limit):
        return 0.
    lower, upper = 0., limit
    for _ in range(8):
        mid = (lower+upper)/2.
        if blocked(mid):
            lower = mid
        else:
            upper = mid
    return min(limit, upper+.004)


def _opposite_legs(points, triangles):
    from mathutils.bvhtree import BVHTree
    a, b = (BVHTree.FromPolygons(p.tolist(), faces, all_triangles=True)
            for p, faces in zip(points, triangles))
    return bool(a.overlap(b))


def _opening(sample, scene, fps):
    """Resolve cropped side-view leg intersections in depth, preserving the knee hinge."""
    if (not sample['present'].all() or len(sample['meshes']) != 1
            or sample['gait'].mean() <= .4 or sample['seen'].all()):
        return None
    mesh = sample['meshes'][0][0]
    hips = sample['legs'][:, :, 0]
    across = hips[:, 1]-hips[:, 0]
    across[:, 2] = 0.
    across = _unit(across)
    view = _unit(sample['camera']-hips.mean(1))
    lateral = np.abs((across*view).sum(1)) > .75
    uncertain = ~sample['seen'].all(1) & lateral
    if not uncertain.any():
        return None
    # Use the evaluated triangles for both parts, including the integral foot.
    mesh.data.calc_loop_triangles()
    indices, faces = [], []
    for side in ('left', 'right'):
        groups = {g.index for g in mesh.vertex_groups if g.name in {side+'_thigh', side+'_shin'}}
        verts = [v.index for v in mesh.data.vertices if any(g.group in groups and g.weight > .99 for g in v.groups)]
        mapping = {idx: j for j, idx in enumerate(verts)}
        triangles = [[mapping[v] for v in t.vertices] for t in mesh.data.loop_triangles
                     if all(v in mapping for v in t.vertices)]
        if not triangles:
            return None
        indices.append(verts)
        faces.append(triangles)
    if len(indices[0]) != len(indices[1]):
        return None

    import bpy
    axes = np.cross([0., 0., -1.], across)
    required = np.zeros(len(hips))
    for i in np.flatnonzero(uncertain):
        scene.frame_set(int(sample['frames'][i]))
        obj = mesh.evaluated_get(bpy.context.evaluated_depsgraph_get())
        if len(obj.data.vertices) != len(mesh.data.vertices):
            return None
        points = np.array([[obj.matrix_world @ obj.data.vertices[j].co for j in row] for row in indices])
        required[i] = _leg_clearance(points, faces, hips[i], axes[i], _opposite_legs)
    if not required.any():
        return None

    # Fade only around actual crossings. A common turn on both segments of a
    # leg leaves the relative knee angle and the direction of flexion intact.
    radius = max(3, round(.26*fps))
    distance = np.abs(np.arange(len(hips))[:, None]-np.flatnonzero(required))
    fade = .5+.5*np.cos(np.pi*np.minimum(1., distance/radius))
    amount = (fade*required[required > 0.]).max(1)
    amount = _bounded_curve(amount, np.where(amount > 0., .095, 0.), 45.*(fps/30.)**4)
    rotation = _turn(axes[:, None]*amount[:, None, None]*np.array([-1., 1.])[None, :, None])
    skin = np.array([[shin for shin, _ in row] for row in sample['shells']])
    ground = np.median(sample['soles'][..., 2]-sample['foot_gap'])
    moved = (skin-hips[:, :, None]) @ rotation.swapaxes(-1, -2)+hips[:, :, None]
    active = amount > 0.
    gaps = moved[..., 2].min(2)-ground
    # Opening a leg around a tilted pelvis changes both sole heights. Spend
    # the existing hip height difference before moving the root vertically.
    baseline = hips[:, 1]-hips[:, 0]
    width = np.linalg.norm(baseline[:, :2], axis=1)
    if np.any(width < .06):
        return None
    lower = np.where(sample['support'][:, 0], (gaps[:, 0]-gaps[:, 1]-.012)/width, -.15)
    upper = np.where(sample['support'][:, 1], (gaps[:, 0]-gaps[:, 1]+.012)/width, .15)
    roll = _bounded_curve(np.where(active, lower, 0.), np.where(active, upper, 0.), 80.*(fps/30.)**4)
    if np.max(np.abs(roll)) > .15:
        return None
    pelvis = _turn(axes*roll[:, None])
    local = hips-sample['joints'][:, :1]
    gaps += (local @ pelvis.swapaxes(-1, -2)-local)[..., 2]
    minimum = gaps.min(1)
    loaded = np.where(sample['support'], gaps, -np.inf).max(1)
    if np.any((loaded-minimum)[active & ~sample['gait']] > .016):
        return None
    low = np.where(active, .002-minimum, 0.)
    high = np.where(active, np.minimum(.013-minimum, .017-loaded), 0.)
    lift = _bounded_curve(low, np.maximum(low, high), 80.*(fps/30.)**4)
    if np.max(np.abs(lift)) > .025:
        return None
    return np.stack((rotation, rotation), axis=2), lift, active, pelvis


def apply(context, camera, rig, shot, actor, data, blockout):
    from . import previs_finish_ground as ground
    from .previs_finish_ground_smoothing import _hinge_failures

    if (rig.get('octap_block_preset') != 'REFERENCE' or not eligible(shot, actor)
            or not rig.animation_data or not rig.animation_data.action
            or rig.get('octap_rigify_native') or (rig.parent and rig.parent_type != 'OBJECT')):
        return False
    scene = context.scene
    fps = data['fps']
    entry = camera, rig, shot, actor
    start = ground._collect(context, *entry, data, blockout)
    if (not start or start['floor'].source != 'evaluated_ground_mesh'
            or any(b.constraints or b.rotation_mode != 'QUATERNION' for b in start['bones'][4:])):
        return False
    window = _walk_window(start)
    if window is None:
        return False
    candidate = plan(window, fps)
    if candidate is None:
        return False
    metrics = ground._metrics(start)
    if not metrics['knee_failures'] and not metrics['ground_failures']:
        return False
    rapid = motion.source_rapid(np.arange(len(start['frames'])), start['source'][0],
                                (data['width'], data['height']), fps)[:, [1, 4, 7, 2, 5, 8]]
    prior = _hinge_failures(scene, entry, fps)
    hip, spine = rig.pose.bones.get('hips'), rig.pose.bones.get('spine')
    can_roll = (hip and spine and hip.parent and spine.parent == hip
                and set(c.name for c in hip.children) == {'left_thigh', 'right_thigh', 'spine'}
                and all(not b.constraints and b.rotation_mode == 'QUATERNION' for b in (hip, spine)))
    branches = [hip, spine] if can_roll else []
    with ground._GroundActionTrials(scene, rig, [*start['bones'][4:], *branches]) as actions:
        keys = _keys(scene, rig, window, *candidate)
        trial = actions.copy(actions.original)
        actions.bind(trial)
        ground._insert(rig, keys)
        actual = ground._collect(context, *entry, data, blockout, source=start['source'], floor=start['floor'])
        result = ground._metrics(actual)
        prior_px, final_px = metrics['source_median_px'], result['source_median_px']
        if (prior_px is None or final_px is None or final_px > prior_px+.02*data['height']
                or result['ground_failures'] or result['knee_failures']
                or not ground._preserves_ground_samples(start, start, actual)
                or np.any(ground._leg_shake(actual, rapid) > 1.5*ground._leg_shake(start, rapid)+.1)
                or not _hinge_failures(scene, entry, fps) <= prior
                or ground._contact_regression(context, [entry], data, shot, start, actions.original,
                                              trial, actions.bind).any()):
            return False
        opening = _opening(actual, scene, fps) if can_roll else None
        if opening is not None:
            rotations, lift, active, pelvis = opening
            keys2 = _keys(scene, rig, actual, rotations, lift, pelvis)
            opened = actions.copy(trial)
            actions.bind(opened)
            ground._insert(rig, [key for key, use in zip(keys2, active) if use])
            checked = ground._collect(context, *entry, data, blockout, source=start['source'], floor=start['floor'])
            after = ground._metrics(checked)
            if (not after['ground_failures'] and not after['knee_failures']
                    and after['source_median_px'] is not None
                    and after['source_median_px'] <= final_px+.005*data['height']
                    and ground._preserves_ground_samples(start, actual, checked)
                    and not np.any(ground._leg_shake(checked, rapid) > 1.5*ground._leg_shake(actual, rapid)+.1)
                    and _hinge_failures(scene, entry, fps) <= prior
                    and not ground._contact_regression(context, [entry], data, shot, actual, trial,
                                                       opened, actions.bind).any()):
                trial = opened
                rig['octap_walk_opening'] = int(active.sum())
        actions.commit(trial)
    rig['octap_walk_support'] = len(keys)
    if not actual['present'][-1]:
        from . import previs_walk_exit
        previs_walk_exit.finish(context, entry, data, blockout, actual)
    elif actual['present'].all() and not rig.get('octap_walk_opening'):
        from . import previs_walk_swing, previs_walk_camera
        previs_walk_swing.finish(context, entry, data, blockout)
        previs_walk_camera.finish(context, entry, data, blockout)
    return True


def clear_arm(scene, rig, side, shot, frames, fade):
    """Smoothly turn a walking actor's arm away from a measured self-contact."""
    from mathutils import Quaternion
    from .previs_finish_collision import _envelope, _runs
    from .previs_sole_guard import _local_quaternions

    bones = [rig.pose.bones.get(side+'_'+name) for name in ('upper_arm', 'forearm', 'hand')]
    opposite = rig.pose.bones.get(('right' if side == 'left' else 'left')+'_upper_arm')
    if not opposite or any(not b or not b.parent or b.constraints or b.rotation_mode != 'QUATERNION'
                           for b in bones):
        return {}
    samples = {bone.name: {} for bone in bones}
    first, last = shot['first'], shot['last']
    weights = np.maximum.reduce([_envelope(first, last, int(run[0]), int(run[-1]), fade)
                                 for run in _runs(frames, fade)])
    for i in np.flatnonzero(weights > 0):
        frame = int(first+i)
        scene.frame_set(frame)
        if rig.hide_render:
            return {}
        world = rig.matrix_world
        shoulder, elbow, wrist = (world @ b.head for b in bones)
        outside = (shoulder-world @ opposite.head).normalized()
        upper, lower = elbow-shoulder, wrist-elbow
        axis = upper.cross(outside)
        if axis.length < .01 or lower.length < .01:
            return {}
        # A single small turn avoids the abrupt pole change of an almost
        # extended elbow. Aim the forearm back at the existing wrist. In
        # deep flexion the wrist itself can be inside the torso.
        turn = Quaternion(axis.normalized(), .18*weights[i])
        flex = np.clip((upper.angle(lower)-np.pi/3)*3/np.pi, 0., 1.)
        offset = .04*weights[i]*flex*flex*(3.-2.*flex)
        goal = wrist+outside*offset-shoulder-turn@upper
        if goal.length < .01:
            return {}
        follow = lower.rotation_difference(goal)
        if (turn@upper+follow@lower-(wrist-shoulder)).length > .04:
            return {}
        turns = (np.array(turn.to_matrix()), np.array(follow.to_matrix()))
        for bone, quat in zip(bones, _local_quaternions(rig, bones, turns)):
            samples[bone.name][frame] = (tuple(bone.rotation_quaternion), tuple(quat))
    return samples
