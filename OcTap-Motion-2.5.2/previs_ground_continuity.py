"""Joint, temporal ground solution for standing legs with intermittent witnesses.

The per-exposure IK fit is still authoritative for steps, take-off, contact
work and non-planar sets. A switch in visibility is not evidence of a step.
"""
import numpy as np

from .previs_assembly_motion import lowpass


def _unit(x):
    return x / np.maximum(1.e-8, np.linalg.norm(x, axis=-1, keepdims=True))


def _speeds(legs):
    segments = _unit(np.diff(legs, axis=2))
    cos = (segments[:-1]*segments[1:]).sum(-1)
    return np.degrees(np.arccos(np.clip(cos, -1., 1.)))


def _planted(source, height):
    """Return stable ankle witnesses, or None for walking/ambiguous crops."""
    lower = source[:, 13:17]
    visible = np.isfinite(lower).all(-1) & (lower[..., 2] >= .5)
    ankles = visible[:, 2:]
    if not visible.any():
        return ankles
    if ankles.sum(0).max() < max(3, .45*len(source)):
        return None
    for side in (0, 1):
        xy = lower[ankles[:, side], 2+side, :2]
        if len(xy) < 2:
            continue
        # An ankle can briefly disappear. Check the two sides of that gap,
        # instead of padding a missing measurement with a vertical leg.
        radius = np.linalg.norm(xy - np.median(xy, axis=0), axis=1)
        if np.percentile(radius, 90) > .065*height:
            return None
    return ankles


def _rotate_shell(points, old, new):
    """Apply the shortest swing taking a downward shin to its target."""
    v = np.cross(old, new)[:, :, None, :]
    dot = np.sum(old*new, axis=-1)[..., None, None]
    cross = np.cross(v, points)
    return points + cross + np.cross(v, cross) / np.maximum(1.e-8, 1.+dot)


def _stance(legs, shins, ground, witnesses, fps, screen_target=None):
    """Solve both legs together, including the rotated block's lowest corner.

    A common pelvis height is estimated from the supported span. Once it
    is smooth, each shoe may widen its stance to maintain the same bend
    and clearance. No per-frame switch between an ankle target and a hip
    target. The two link lengths and the original hip separation are exact.
    """
    hip, knee, ankle = np.moveaxis(legs, 2, 0)
    thigh, shin = np.diff(legs, axis=2).transpose(2, 0, 1, 3)
    length = np.linalg.norm(thigh, axis=-1)
    calf = np.linalg.norm(shin, axis=-1)
    window = max(2, round(.18*fps))
    across = _unit(hip[:, 0] - hip[:, 1])
    outward = _unit(lowpass(across[:, :2], window))
    side = np.stack((outward, -outward), axis=1)
    forward = np.cross([0., 0., -1.], across)[:, None]
    offset = ankle[..., :2] - hip[..., :2]
    if witnesses.any():
        # Use a measured anchor on the observed side, robustly borrow the
        # settled direction on a missing side. Never mirror the two limbs.
        if screen_target is not None:
            offset = np.where(witnesses[..., None], screen_target-hip[..., :2], offset)
        anchor = np.stack([np.median(offset[witnesses[:, k], k], axis=0)
                           if witnesses[:, k].sum() >= 3 else np.median(offset[:, k], axis=0)
                           for k in (0, 1)])
        desired = .65*anchor[None] + .35*lowpass(offset, window)
    else:
        # No source legs in the shot. Follow the pelvis slowly in a natural
        # stance instead of projecting foreshortened, unobserved ankle noise.
        desired = side * (.13*(length+calf))[..., None]
    radius = np.linalg.norm(desired, axis=-1)
    direction = np.where((radius > .045)[..., None], _unit(desired), side)
    bend = np.deg2rad(7.5)
    reach = np.sqrt(length**2 + calf**2 + 2*length*calf*np.cos(bend))
    along = (length**2-calf**2+reach**2)/(2*reach)
    bulge = np.sqrt(np.maximum(0., length**2-along**2))
    relative = shins - knee[:, :, None]
    old_axis = _unit(shin)
    def evaluate(span):
        down = np.sqrt(np.maximum(0., reach**2 - span**2))
        end = np.concatenate((direction*span[..., None], -down[..., None]), axis=-1)
        axis = end/reach[..., None]
        pole = _unit(forward - (axis*forward).sum(-1, keepdims=True)*axis)
        middle = axis*along[..., None] + pole*bulge[..., None]
        shell = _rotate_shell(relative, old_axis, _unit(end-middle))
        min_z = np.min(shell[..., 2], axis=-1) + middle[..., 2]
        return min_z, middle, end

    weights = .25 + witnesses.mean(0)
    clearance = .004
    # Keep a little radial freedom even if both legs start nearly vertical.
    lo = .09*reach
    hi = .78*reach
    target = ground+clearance-hip[..., 2]
    nominal = target-evaluate(np.clip(radius, lo, hi))[0]
    correction = np.average(nominal, axis=1, weights=weights)
    z = hip[..., 2].mean(1) + correction
    dz = lowpass(z, window)-hip[..., 2].mean(1)
    dz = np.minimum(dz, (target-evaluate(lo)[0]).min(1))
    for _ in range(15):
        span = (lo+hi)*.5
        raised = evaluate(span)[0]+dz[:, None] > target
        hi = np.where(raised, span, hi)
        lo = np.where(raised, lo, span)
    _, middle, end = evaluate(hi)
    origin = hip.copy()
    origin[..., 2] += dz[:, None]
    return np.stack((origin, origin+middle, origin+end), axis=2), dz

def _screen_target(context, cam, data, source, frames, ankles):
    """Intersect the observed horizontal pixel plane with the ankle plane."""
    w, h = data['width'], data['height']
    rows = []
    for frame in frames:
        context.scene.frame_set(int(frame))
        perspective = cam.calc_matrix_camera(context.evaluated_depsgraph_get(), x=w, y=h)
        rows.append(np.asarray(perspective @ cam.matrix_world.inverted()))
    proj = np.asarray(rows)
    x = 2.*source[:, 15:17, 0]/w - 1.
    plane = proj[:, None, 0] - x[..., None]*proj[:, None, 3]
    axis = plane[..., :2]
    error = (plane[..., :3]*ankles).sum(-1) + plane[..., 3]
    denom = (axis**2).sum(-1)
    return ankles[..., :2] - axis*(error/np.maximum(denom, 1.e-8))[..., None]


def _eligible(shot, actor, rig, sample):
    # Respect independent contact solvers, retargeted rigs and non-planar
    # supports. Only the stock rigid shin has the shell geometry used here.
    if (rig.get('octap_block_preset') != 'REFERENCE' or rig.get('octap_walk_support')
            or rig.get('octap_custom_character') or rig.parent
            or any(shot.get(key) for key in ('contact_groups', 'detail_view', 'vehicle_view',
                   'mobile_support', 'fixed_support', 'foot_contact_mode', 'lane_release',
                   'stack_contact', 'hand_detail', 'held_props'))
            or any(actor.get(key) for key in ('support', 'seat_event', 'continuity_subject',
                   'seated_profile', 'hand_supports', 'complete_partial', 'schematic'))
            or sample['contact_ground_owned'] or sample['constructed'].any()
            or sample['floor'].source != 'evaluated_ground_mesh'
            or len(sample['meshes']) != 1
            or any(b.constraints for b in sample['bones'][4:])):
        return False
    _, probes = sample['meshes'][0]
    return all(len(shin) == len(probes[0][0]) and len(shin) and not foot for shin, foot in probes)


def _unsupported(before, current, rows, rapid, height, fps):
    """Detect corrections not backed by a real swing or body performance."""
    if (len(rows) < max(5, round(.24*fps)) or rapid[rows].any()
            or not before['ground_editable'][rows].all()
            or before['posture_exempt'][rows].any()
            or before['gait'][rows].mean() > .5):
        return None
    # Sustained bends belong to the performance; brief detector changes
    # cannot create a new swing if the observed foot remains planted.
    evidence = before['evidence_bend'][rows]
    if evidence.sum(0).max() >= max(3, round(.12*fps)):
        return None
    witness = _planted(before['source'][0][rows], height)
    if witness is None:
        return None
    old, new = before['legs'][rows], current['legs'][rows]
    if not np.isfinite(old).all() or not np.isfinite(new).all():
        return None
    speed = _speeds(new)
    impulse = speed > max(9., 150./fps)
    if witness.any():
        impulse &= speed > _speeds(old) + 6.
    if not impulse.any():
        return None
    return witness


def stabilize(context, cast, data, shot, actor, rig, before, action, current, actions, measure, details, rapid):
    """Try the full visible run on a private action, or keep the old one."""
    from . import previs_finish_ground as ground
    from .previs_finish_ground_smoothing import _hinge_failures

    if not _eligible(shot, actor, rig, before):
        return action, current
    rows = np.flatnonzero(before['present'])
    if len(rows)<2 or np.any(np.diff(rows)!=1):
        return action, current
    witness = _unsupported(before, current, rows, rapid, data['height'], data['fps'])
    if witness is None:
        return action, current
    legs = current['legs'][rows]
    heights = current['soles'][rows, :, 2] - current['foot_gap'][rows]
    if not np.isfinite(heights).all() or np.ptp(heights) > .001:
        return action, current
    mesh, probes = current['meshes'][0]
    shell = [current['shells'][i] for i in rows]
    if any(not parts or any(len(shin)!=len(probes[k][0]) or len(foot)
            for k,(shin,foot) in enumerate(parts)) for parts in shell):
        return action, current
    shins = np.array([[shin for shin,_ in parts] for parts in shell])
    camera = next(cam for cam, obj, _, _ in cast if obj==rig)
    entry = camera, rig, shot, actor
    scene = context.scene
    frames = current['frames'][rows]
    actions.bind(action)
    target = (_screen_target(context, camera, data, current['source'][0][rows], frames, legs[:, :, 2])
              if witness.any() else None)
    new, dz = _stance(legs, shins, heights, witness, data['fps'], target)
    if (not np.isfinite(new).all() or np.max(abs(dz))>.14
            or _speeds(new).max() >= .85*_speeds(legs).max()):
        return action, current
    keys = []
    for i, frame in enumerate(frames):
        scene.frame_set(int(frame))
        values = []
        for side in (0,1):
            shift = [ground.align(b-a, d-c) for (a,b,c,d) in
                     zip(legs[i,side], legs[i,side,1:], new[i,side], new[i,side,1:])]
            bones = current['bones'][4+3*side:7+3*side]
            values.extend(zip(bones, ground._local_quaternions(rig, bones, shift)))
        root = rig.delta_location.copy()
        root.z += float(dz[i])
        keys.append((int(frame),root,values))

    prior = _hinge_failures(scene,entry,data['fps'])
    trial = actions.copy(action)
    accepted = False
    try:
        actions.bind(trial)
        ground._insert(rig, keys)
        result = measure()
        # Verify the evaluated shell, anatomical hinge, performance,
        # overall source match and contacts rather than trusting the IK.
        previous = ground._leg_shake(current)
        updated = ground._leg_shake(result)
        observed = np.isfinite(current['errors'])
        old_error = current['errors'][observed]
        new_error = result['errors'][observed]
        if (not np.allclose(new, result['legs'][rows], atol=2.e-5, rtol=0.)
                or not np.isfinite(new_error).all()
                or (len(new_error) and np.median(new_error) > np.median(old_error)+.01*data['height'])
                or not np.isfinite(result['foot_gap'][rows]).all()
                or np.min(result['gaps'][rows]) < 0.
                or np.max(result['foot_gap'][rows]) > ground.FOOT_TOLERANCE
                or ground._regressed_support(before, current, result).any()
                or updated.sum() >= previous.sum()
                or not _hinge_failures(scene,entry,data['fps']) <= prior
                or ground._contact_regression(context,cast,data,shot,before,action,trial,actions.bind).any()):
            return action, current
        details['temporal_stance'] = dict(first=int(frames[0]),last=int(frames[-1]),
            visible_ankle_samples=int(witness.sum()),max_before_deg=float(_speeds(legs).max()),
            max_after_deg=float(_speeds(new).max()))
        accepted = True
        return trial, result
    finally:
        if not accepted:
            actions.bind(action)
            actions.remove(trial)



def _exchange_edges(source, visible):
    """Require the *two* hip and knee pairs to reverse labels together."""
    pairs = source[:, 11:15, :2]
    assigned = np.linalg.norm(pairs[1:]-pairs[:-1], axis=-1)
    crossed = np.linalg.norm(pairs[1:]-pairs[:-1, [1, 0, 3, 2]], axis=-1)
    valid = visible[:, 11:15].all(1)
    flip = (crossed+.5 < .45*assigned).all(1)
    return np.r_[False, valid[1:] & valid[:-1] & flip]


def _transitions(sample, data):
    """Find unsupported impulses, leaving measured fast steps alone."""
    from .previs_floor_contact import observed_points

    source = sample['source'][0]
    present = sample['present']
    fps = data['fps']
    visible = observed_points(source, data['width'], data['height'], confidence=.55, margin=0.)
    speed = _speeds(sample['legs'])
    wrong = _exchange_edges(source, visible) & sample['external'][0]
    pad = max(3, round(.15*fps))
    for i in np.flatnonzero(wrong):
        first, last = i-pad, i+pad
        if (first >= 0 and last < len(source) and present[first:last+1].all()
                and np.max(speed[i-1]) > 480./fps):
            # Only a label exchange permits re-timing the pelvis.
            yield first, last, [0, 4, 5, 6, 7, 8, 9]

    # A witnessed raised ankle disappears while its partner stays planted.
    # Do not infer an instant landing from the loss of the last valid chain.
    angles = sample['angles']
    gaps = sample['foot_gap']
    for side in (0, 1):
        other = 1-side
        drop = (angles[:-1, side] - angles[1:, side] > 32.) & ~sample['seen'][1:, side]
        for i in np.flatnonzero(drop):
            last = i+pad+1
            if i < 2 or last >= len(source) or not present[i-2:last+1].all():
                continue
            if (not sample['gait'][i] or sample['gait'][i+1] or not sample['seen'][i,other]
                    or not visible[i-2:i+1, 15:17].all() or sample['seen'][i+1:last, side].any()
                    or not (np.abs(gaps[i:last+1, other]) < .025).all()
                    or not (gaps[i, side] > .12 and gaps[i+1, side] < .04)):
                continue
            span = source[i, 15+other, 1]-source[i, 11+other, 1]
            height = source[i-2:i+1, 15+other, 1]-source[i-2:i+1, 15+side, 1]
            if span > 10. and height[-1] > .2*span and np.all(np.diff(height) > 0.):
                yield i, last, list(range(4+3*side, 7+3*side))


def bridge(context, cast, entry, data, sample, measure):
    """Blend only the unsupported interval between two real keyed poses."""
    from . import previs_finish_ground as ground
    from .previs_finish_ground_smoothing import _hinge_failures

    scene, rig = context.scene, entry[1]
    changes = []
    for first, last, indices in _transitions(sample, data):
        bones = [sample['bones'][j] for j in indices]
        frames = sample['frames'][first:last+1]
        if any(b.constraints or b.rotation_mode != 'QUATERNION' for b in bones):
            continue
        poses = []
        for frame in frames:
            scene.frame_set(int(frame))
            poses.append([bone.rotation_quaternion.copy() for bone in bones])
        keys = []
        for i, frame in enumerate(frames[1:-1], 1):
            t = i/(len(frames)-1)
            # A soft landing at the release end. Keep moving into a label
            # exchange; a full hold at both anchors would add two stops.
            if indices[0] != 0:
                t = t*t*(3.-2.*t)
            values = []
            for bone, a, b, old in zip(bones, poses[0], poses[-1], poses[i]):
                target = a.slerp(b, t)
                target.make_compatible(old)
                values.append((bone, target))
            keys.append((int(frame), None, values))
        window = slice(first, last+1)
        before = _speeds(sample['legs'][window]).max()
        prior = _hinge_failures(scene, entry, data['fps'])
        with ground._GroundActionTrials(scene, rig, bones) as actions:
            trial = actions.copy(actions.original)
            actions.bind(trial)
            ground._insert(rig, keys, write_root=False)
            result = measure()
            after = _speeds(result['legs'][window]).max()
            delta = result['errors'][window]-sample['errors'][window]
            valid = np.isfinite(sample['errors'][window])
            checked = dict(sample, present=np.isin(sample['frames'], frames))
            if (not after < .8*before or not np.isfinite(delta[valid]).all()
                    or delta[valid].max(initial=0.) > .035*data['height']
                    or not np.all(result['gaps'][window] >= np.minimum(0., sample['gaps'][window])-1.e-5)
                    or not _hinge_failures(scene, entry, data['fps']) <= prior
                    or ground._contact_regression(context, cast, data, entry[2], checked,
                                                 actions.original, trial, actions.bind).any()):
                continue
            actions.commit(trial)
            changes.append(dict(first=int(frames[0]), last=int(frames[-1]),
                                reason='side_exchange' if 0 in indices else 'lost_swing',
                                before_deg=float(before), after_deg=float(after)))
            sample = result
    return sample, changes
