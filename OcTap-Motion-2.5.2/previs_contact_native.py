"""Keep assembled contact limbs attached to the source-confirmed performer."""

from pathlib import Path

import numpy as np

from .base_bodies import MODEL_TO_BODY, NAMES
from .previs_assembly_motion import lowpass
from .previs_block_motion import align
from .previs_deck_contact import _positions
from . import previs_contact_shells as shells


_ARMS = ((16,18,20,22,7,9), (17,19,21,23,8,10))
_TORSO = [9, 12, 16, 17]
_LOCKED_PARTS = [0, 3, 6, 9, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23]
_CONSTRUCTED_PARTS = list(range(len(NAMES)))
_CONSTRUCTED_RANGES = ('construction_ranges', 'transition_ranges')


def _member_intervals(shot, actor, keys):
    ident = str(actor['id'])
    return [tuple(interval) for group in shot.get('contact_groups', ()) if ident in map(str, group['members'])
            for key in keys for interval in group.get(key, ())]


def protected_intervals(shot, actor, *, pose=True):
    keys = ('adopted_ranges', 'closeint_ranges') if pose else ('adopted_ranges',)
    return _member_intervals(shot, actor, (*keys, *_CONSTRUCTED_RANGES))


def preserve_reference(shot, actor, indices, rotations, roots, reference, *, fps, basis=None, origin=0.):
    intervals = protected_intervals(shot, actor)
    if reference is None or not intervals:
        return rotations, roots
    src_indices, src_rotations, src_roots = reference
    _, current, previous = np.intersect1d(indices, src_indices, assume_unique=True, return_indices=True)
    if not len(current):
        return rotations, roots
    exposure = indices[current]
    ramp = max(2, int(np.ceil(.25*fps)))

    def required_weight(ranges):
        weight = np.zeros(len(exposure))
        for first,end in ranges:
            parameter = np.minimum(exposure-first+1,end-exposure).clip(0,ramp)/ramp
            weight = np.maximum(weight,parameter*parameter*(3.-2.*parameter))
        return weight

    constructed = np.zeros(len(exposure), dtype=bool)
    for first, end in _member_intervals(shot, actor, _CONSTRUCTED_RANGES):
        constructed |= (exposure >= first) & (exposure < end)
    weight = required_weight(_member_intervals(shot, actor, ('adopted_ranges', 'closeint_ranges')))
    root_weight = required_weight(_member_intervals(shot, actor, ('adopted_ranges',)))
    active = (weight > 0.) & ~constructed
    if not active.any() and not constructed.any():
        return rotations, roots
    target = rotations.copy()
    positions = roots.copy()

    def reference_rows(mask, parts):
        source = src_rotations[np.ix_(previous[mask], parts)]
        locations = src_roots[previous[mask]].copy()
        if basis is not None:
            source = basis[:3, :3] @ source
            locations = locations @ basis[:3, :3].T + basis[:3, 3]
        locations[:, 2] -= origin
        return source, locations

    if active.any():
        src, locations = reference_rows(active, _LOCKED_PARTS)
        selection = np.ix_(current[active], _LOCKED_PARTS)
        blend = weight[active, None, None, None]
        mixed = (1. - blend) * rotations[selection] + blend * src
        left, _, right = np.linalg.svd(mixed)
        left[..., :, -1] *= np.linalg.det(left @ right)[..., None]
        target[selection] = left @ right
        positions[current[active]] += root_weight[active, None] * (locations - positions[current[active]])
    if constructed.any():
        src, locations = reference_rows(constructed, _CONSTRUCTED_PARTS)
        target[np.ix_(current[constructed], _CONSTRUCTED_PARTS)] = src
        positions[current[constructed]] = locations
    return target, positions


def _visibility(actor, count):
    path = actor.get('joint_visibility')
    if path:
        try:
            with np.load(path, allow_pickle=False) as archive:
                state = archive['joint_visibility']
            if state.shape == (count,17):
                return state
        except (OSError, ValueError, KeyError):
            pass
    return np.zeros((count,17), np.uint8)


def _sphere_contact(wrist, points, rotations, scale):
    lengths = np.linalg.norm(wrist-points,axis=-1)
    distance = np.abs(lengths-scale)
    f = int(np.argmin(distance))
    if distance[f] > .22 or lengths[f] < 1.e-6:
        return None
    offset = (wrist-points[f]) * (scale[f]/lengths[f])
    return f, rotations[f].T@offset


def _refresh_row(row, count):
    rig, actor, indices, rotations, roots = row[:5]
    rest = np.asarray([rig.data.bones[name].head_local for name in NAMES]) @ MODEL_TO_BODY
    state = _visibility(actor, count)
    return dict(rest=rest, states=state[indices], indices=indices, rotations=rotations,
                joints=_positions(rotations, roots, rest),
                shoulder_scale=np.linalg.norm(rest[16]-rest[17]))



def _native_shape(rig, rest):
    """Read the measuring surfaces and limb girths from the rig's bound mesh."""
    children = [obj for obj in getattr(rig, 'children', ()) if obj.type == 'MESH'
                and obj.find_armature() == rig]
    vertices, owners = [], []
    for mesh in children:
        group_map = {group.index: NAMES.index(group.name) for group in mesh.vertex_groups
                     if group.name in NAMES}
        for vertex in mesh.data.vertices:
            binding = max(((entry.weight, group_map[entry.group]) for entry in vertex.groups
                           if entry.group in group_map), default=(0., -1))
            if binding[1] >= 0:
                vertices.append(tuple(vertex.co))
                owners.append(binding[1])
    local = np.asarray(vertices, dtype=float).reshape(-1, 3) @ MODEL_TO_BODY
    owners = np.asarray(owners, dtype=int)
    width = np.linalg.norm(rest[16] - rest[17])
    # Model Y is vertical. Model X and Z are the lateral and depth axes.
    definitions = {
        'waist': (3, [0, 3], [.38, .25, .25]),
        'neck': (9, [6, 9, 12, 13, 14], [.42, .24, .23]),
        'head': (15, [15], [.20, .23, .23]),
    }
    bounds = {}
    for name, (bone, parts, fallback) in definitions.items():
        samples = local[np.isin(owners, parts)] - rest[bone]
        if len(samples) > 4 and np.all(np.ptp(samples, axis=0) > .005):
            lo, hi = samples.min(axis=0), samples.max(axis=0)
            bounds[name] = (bone, (lo + hi) * .5, (hi - lo) * .5)
        else:
            bounds[name] = (bone, np.array([0., width * .15, 0.]), width * np.array(fallback))
    girth = {}
    for shoulder, elbow, wrist, *_ in _ARMS:
        for joint, child, fallback in ((shoulder, elbow, .15), (elbow, wrist, .12), (wrist, wrist + 2, .14)):
            axis = rest[child] - rest[joint]
            norm = np.linalg.norm(axis)
            if norm < 1.e-5:
                girth[joint] = width * fallback
                continue
            axis /= norm
            samples = local[owners == joint] - rest[joint]
            length = samples @ axis
            transverse = np.linalg.norm(samples - length[:, None] * axis, axis=1)
            girth[joint] = (float(np.quantile(transverse, .95)) if len(samples) > 4 else width * fallback)
    return dict(bounds=bounds, girth=girth, from_mesh=bool(len(local)))


def _body_boxes(body, frame):
    boxes = {}
    for name, (bone, center, half) in body['shape']['bounds'].items():
        transform = body['rotations'][frame, bone]
        boxes[name] = (body['joints'][frame, bone] + transform @ center, half, transform)
    return boxes


def _box_clearance(points, boxes):
    low = np.full(len(points), np.inf)
    for center, half, transform in boxes:
        q = np.abs((points - center) @ transform) - half
        distance = np.linalg.norm(np.maximum(q, 0.), axis=1) + np.minimum(q.max(axis=1), 0.)
        low = np.minimum(low, distance)
    return low


def _surface_goals(box, shoulder, radius, region):
    center, half, transform = box
    towards = (shoulder - center) @ transform
    azimuth = np.arctan2(towards[2], towards[0])
    # Put the wrist on the outer side of the shoulder or lower torso, then
    # find a bent route around that shell. Trying the near and side surfaces
    # separately avoids pulling an arm through the peer to a far-side point.
    for step in (0., .55, -.55, 1.1, -1.1, 1.55, -1.55):
        axis = np.array([np.cos(azimuth + step), 0., np.sin(azimuth + step)])
        reach = np.max(np.abs(axis) / np.maximum(half, 1.e-6))
        surface = axis / reach
        normal = np.eye(3)[int(np.argmax(np.abs(axis) / np.maximum(half, 1.e-6)))] * np.sign(axis)
        heights = (.70, .35, .92) if region == 'neck' else (.50, -.30, .90)
        for level in heights:
            surface[1] = level * half[1]
            for clearance in (.01, .04, .075, .12):
                yield center + transform @ (surface + (radius + clearance) * normal)


def _arm_solutions(points, goal, outward):
    from .previs_limb_ground import solve_chain

    a, b, c = points
    upper = np.linalg.norm(b - a)
    up = np.array([0., 0., 1.])
    # Keep the bend on the lateral side of the torso with a small selection
    # of elevation angles. The rest-chain lengths are never rescaled.
    forward = np.cross(up, outward)
    for lift, depth in ((-.55, 0.), (.2, 0.), (-.95, -.85), (-.95, .85),
                        (.55, -.85), (.55, .85), (-1.5, 0.)):
        guide = a + upper * (outward + depth * forward + lift * up)
        solved = solve_chain(a, b, c, goal, guide, -np.inf)
        if solved is None:
            continue
        middle, end = solved
        if np.linalg.norm(end - goal) > .015:
            continue
        incoming, outgoing = middle - a, end - middle
        flexion = float(np.rad2deg(np.arccos(np.clip(
            (incoming @ outgoing) / (np.linalg.norm(incoming) * np.linalg.norm(outgoing)), -1., 1.))))
        if not 3. <= flexion <= 150.:
            continue
        yield middle, end


def _apply_arm_rotation(rotations, arm, points, solution):
    shoulder, elbow, wrist = arm[:3]
    a, b, c = points
    middle, endpoint = solution[:2]
    shoulder_turn = align(b - a, middle - a)
    elbow_turn = align(c - b, endpoint - middle)
    rotations[shoulder] = shoulder_turn @ rotations[shoulder]
    rotations[elbow] = elbow_turn @ rotations[elbow]
    rotations[wrist:wrist + 3:2] = elbow_turn @ rotations[wrist:wrist + 3:2]


def _skin_frame(body, frame, rotations=None):
    if rotations is None and frame in body['evaluated']:
        return body['evaluated'][frame]
    if rotations is None:
        result = _skin_frame(body, frame, body['work'][frame])
        body['evaluated'][frame] = result
        return result
    joints = _positions(rotations[None], body['roots'][frame:frame + 1], body['rest'])[0]
    return shells.skin(body['binding'], rotations, joints), joints


def _shell_check(body, peer, frame, other_frame, arm, rotations=None):
    pieces, joints = _skin_frame(body, frame, rotations)
    rival, _ = _skin_frame(peer, other_frame)
    side = int(arm[0] == 17)
    if not rival or not any(part['side'] == side and part['closed'] for part in pieces):
        return None
    # Limit the shoulder socket exception to the physical near-cap region.
    cap = body['shape']['girth'][arm[0]] * .60
    return shells.arm_depth(pieces, rival, side, joints[arm[0]], cap)


def _phases(indices, first, end, fade, release):
    elapsed = indices - first
    if release:
        elapsed = np.minimum(elapsed, end - 1 - indices)
    weight = np.clip(elapsed / fade, 0., 1.)
    return weight * weight * (3. - 2. * weight)


def _resting_samples(body, peer, arm, active, weight, spread, retreat):
    from .previs_limb_ground import solve_chain

    shoulder, elbow, wrist = arm[:3]
    result = []
    for frame, blend in zip(active, weight):
        points = body['joints'][frame, [shoulder, elbow, wrist]]
        a, b, c = points
        outward = a - body['joints'][frame, 9]
        outward[2] = 0.
        outward /= max(np.linalg.norm(outward), 1.e-7)
        tick = body['indices'][frame]
        other = int(np.searchsorted(peer['indices'], tick).clip(0, len(peer['indices']) - 1))
        away = body['joints'][frame, 9] - peer['joints'][other, 9]
        away[2] = 0.
        away /= max(np.linalg.norm(away), 1.e-7)
        down = np.array([0., 0., -1.])
        direction = .91 * down + spread * outward + retreat * away
        direction *= .96 / max(.96, np.linalg.norm(direction))
        goal = a + (np.linalg.norm(a - b) + np.linalg.norm(b - c)) * direction
        goal = c + blend * (goal - c)
        bend = a + np.linalg.norm(b - a) * (.9 * outward + .6 * away + .62 * down)
        solution = solve_chain(a, b, c, goal, bend, -np.inf)
        pose = body['rotations'][frame].copy()
        if solution is not None and blend > 0.:
            _apply_arm_rotation(pose, arm, points, solution)
        result.append(pose[list(arm[:3]) + [wrist + 2]])
    return np.asarray(result)


def _improve_rest(body, peer, arm, active, weight):
    """Choose the least penetrating fixed retraction for this arm in the cast."""
    if not len(active):
        return
    parts = list(arm[:3]) + [arm[2] + 2]
    sample_rows = np.unique(np.linspace(0, len(active) - 1, min(13, len(active)), dtype=int))
    ticks = body['indices'][active[sample_rows]]
    selectors = [(j, body['ticks'][tick], peer['ticks'][tick])
                 for j, tick in zip(sample_rows, ticks) if tick in peer['ticks']]
    if not selectors:
        return

    def cost(values):
        excess = []
        for row, i, k in selectors:
            pose = body['work'][i].copy()
            pose[parts] = values[row]
            checked = _shell_check(body, peer, i, k, arm, pose)
            excess.append(max(0., checked[0] - .02) if checked is not None else 1.)
        return max(excess) + np.mean(excess)

    original = body['work'][np.ix_(active, parts)].copy()
    best, chosen = cost(original), original
    if best <= 1.e-6:
        return
    branches = ((.10, .69), (.14, .85), (.28, .73), (.48, .56), (.65, .42),
                (.80, .10), (.55, -.14), (.42, -.52), (.22, -.68), (.06, .95))
    # The directional alternatives keep a constant bend and lane across the
    # complete interval. A frame-by-frame search would make the elbow flicker.
    for spread, retreat in branches:
        values = _resting_samples(body, peer, arm, active, weight, spread, retreat)
        score = cost(values)
        if score < best:
            best, chosen = score, values
            if best <= 1.e-6:
                break
    body['work'][np.ix_(active, parts)] = chosen
    body['evaluated'].clear()


def _safe_rests(plans, mapped, interval, fade, release):
    """Reserve a full standing pose for all arms before either reaches across."""
    first, end = interval
    shaped = []
    for i, k, _ in plans:
        body = mapped[i]
        active = np.flatnonzero((body['indices'] >= first) & (body['indices'] < end))
        weight = _phases(body['indices'][active], first, end, fade, release)
        shaped.append((body, mapped[k], active, weight))
    branches = ((.20, .28), (.34, .42), (.51, .26), (.44, .54),
                (.18, .55), (.64, .42), (.72, .22), (.30, -.25))
    winner = None
    best = np.inf
    for spread, retreat in branches:
        candidates = []
        for body, peer, active, weight in shaped:
            for arm in _ARMS:
                parts = list(arm[:3]) + [arm[2] + 2]
                poses = _resting_samples(body, peer, arm, active, weight, spread, retreat)
                body['work'][np.ix_(active, parts)] = poses
                candidates.append((body, active, parts, poses))
            body['evaluated'].clear()
        peak = 0.
        for i, k, _ in plans:
            body, peer = mapped[i], mapped[k]
            common = np.intersect1d(body['indices'], peer['indices'])
            inside = common[(common >= first) & (common < end)]
            # Deeper shell measurements are still run on every exposure before
            # a chosen arm or its retracted pose is declared safe.
            checks = np.unique(np.linspace(0, len(inside) - 1, min(11, len(inside)), dtype=int))
            for tick in inside[checks]:
                a, b = body['ticks'][tick], peer['ticks'][tick]
                for arm in _ARMS:
                    measured = _shell_check(body, peer, a, b, arm)
                    peak = max(peak, measured[0] if measured is not None else np.inf)
        if peak < best or winner is None:
            winner, best = candidates, peak
        if peak <= .020:
            break
    for body, active, parts, poses in winner or ():
        body['work'][np.ix_(active, parts)] = poses
        body['evaluated'].clear()
    for body, peer, active, weight in shaped:
        for arm in _ARMS:
            _improve_rest(body, peer, arm, active, weight)


def _construct_arm(own, peer, arm, interval, region, fade, *, release):
    shoulder, elbow, wrist = arm[:3]
    parts = [shoulder, elbow, wrist, wrist + 2]
    joints = [shoulder, elbow, wrist]
    first, end = interval
    ix = own['indices']
    active = np.flatnonzero((ix >= first) & (ix < end) & np.isin(ix, peer['indices']))
    if not len(active):
        return dict(frames=0, unresolved=0)
    # All other arms are already present, either retracted or taking contact.
    # Their complete bind mesh is checked in the exact stage below.
    radii = [own['shape']['girth'][joint] for joint in joints]
    probes = []
    for i in active:
        peer_frame = peer['ticks'][ix[i]]
        _, physical_joints = _skin_frame(own, i)
        points = physical_joints[joints]
        peer_boxes = _body_boxes(peer, peer_frame)
        side = points[0] - physical_joints[9]
        side[2] = 0.
        side /= max(np.linalg.norm(side), 1.e-7)
        goals = list(_surface_goals(peer_boxes[region], points[0], max(radii[1:]), region)) if region else []
        probes.append((i, peer_frame, points, side, goals))
    resting = [_shell_check(own, peer, i, peer['ticks'][ix[i]], arm) for i in active]
    resting_safe = np.asarray([item is not None and item[0] <= .02 for item in resting])
    safe_runs = np.flatnonzero(np.diff(np.r_[False, resting_safe, False])).reshape(-1, 2)
    runs = sorted(safe_runs, key=lambda limits: int(limits[1] - limits[0]), reverse=True)
    selected = None

    def trial(probe, choice, weight, phase):
        i, j, points, side, goals = probe
        pose = own['work'][i]
        if weight <= 0.:
            return pose[parts], 0.
        for solution in _arm_solutions(points, goals[choice], side):
            candidate = pose.copy()
            _apply_arm_rotation(candidate, arm, points, solution)
            if weight < 1.:
                # A wrist chord can cut through the torso. Turn the fixed
                # links along their rotational arc, with either joint leading.
                factors = np.array([weight ** phase, weight ** (1. / phase),
                                    weight ** (1. / phase), weight ** (1. / phase)])[:, None, None]
                mixed = (1. - factors) * pose[parts] + factors * candidate[parts]
                left, _, right = np.linalg.svd(mixed)
                left[..., :, -1] *= np.linalg.det(left @ right)[..., None]
                candidate[parts] = left @ right
            measured = _shell_check(own, peer, i, j, arm, candidate)
            if measured is not None and measured[0] <= .02:
                return candidate[parts], measured[0]
        return None

    for lo, hi in runs:
        if hi - lo <= max(fade, 2):
            continue
        local_ix = ix[active[lo:hi]]
        exit_fade = release or hi < len(active)
        weights = _phases(local_ix, local_ix[0], local_ix[-1] + 1, fade, exit_fade)
        check_frames = list(np.unique(np.linspace(0, hi - lo - 1, min(9, hi - lo), dtype=int)))
        if fade < len(weights) and fade not in check_frames:
            check_frames.append(fade)
        choices = [(choice, phase) for phase in (1., .65, 1.55)
                   for choice in range(len(probes[0][-1]))]
        for choice, phase in choices:
            if not all(trial(probes[lo + i], choice, weights[i], phase) is not None for i in check_frames):
                continue
            trials = []
            for probe, weight in zip(probes[lo:hi], weights):
                sample = trial(probe, choice, weight, phase)
                if sample is None:
                    break
                trials.append(sample)
            if len(trials) == hi - lo:
                selected = lo, hi, choice, trials, int((weights > .99).sum())
                break
        if selected is not None:
            break
    if selected is not None:
        lo, hi, choice, trials, held = selected
        own['work'][np.ix_(active[lo:hi], parts)] = np.stack([row[0] for row in trials])
        own['evaluated'].clear()
        failed = ix[active[~resting_safe]].tolist()
        old_peak = max((value[0] for value in resting if value is not None), default=0.)
        contact_peak = max(row[1] for row in trials)
        return dict(frames=len(active), unresolved=len(failed), mode='contact', branch=choice,
                    contact_range=[int(ix[active[lo]]), int(ix[active[hi-1]])+1], held_frames=held,
                    failing_exposures=failed,
                    maximum_contact_depth_m=round(float(contact_peak), 6),
                    maximum_closed_depth_m=round(float(max(old_peak, contact_peak)), 6))

    # No reaching route: retain the already constructed, retracted arm.
    # The true per-exposure diagnostic keeps any remaining blocked pose visible.
    peaks = resting
    failed = [int(ix[i]) for i, item in zip(active, peaks) if item is None or item[0] > .02]
    peak = max((value for value in peaks if value is not None), default=None)
    return dict(frames=len(active), unresolved=len(failed), mode='retracted',
                failing_exposures=failed,
                maximum_closed_depth_m=round(float(peak[0]), 6) if peak else None,
                deepest_parts=[NAMES[peak[2]], NAMES[peak[3]]] if peak and peak[2] >= 0 else [],
                collision_owner=peak[1] if peak else None)


def _contact_region(policy, own, peer, directive, provenance):
    if provenance == 'visible' and directive in ('neck', 'waist'):
        return directive
    first, end = policy['range']
    def stature(body):
        use = (body['indices'] >= first) & (body['indices'] < end)
        # Actual standing head-to-ankle height avoids guessing from image scale.
        joints = body['joints'][use]
        return float(np.median(joints[:, 15, 2] - np.mean(joints[:, [7, 8], 2], axis=1))) if len(joints) else 0.
    own_h = stature(own)
    peer_h = stature(peer)
    if abs(own_h - peer_h) > .025:
        return 'neck' if own_h < peer_h else 'waist'
    return directive if provenance == 'default' and directive in ('neck', 'waist') else 'waist'

def _partner_arm_gap(own, peer, side):
    probes = [part for part in own if part['bone'] == 18 + side]
    torso = [part for part in peer if part['bone'] in (0, 3, 6, 9, 12)]
    clearance = np.inf
    for source in probes:
        for target in torso:
            tree = shells._tree(target)
            for point in shells._samples(source):
                _, _, _, distance = tree.find_nearest(point.tolist())
                if distance is not None:
                    clearance = min(clearance, float(distance))
    return clearance



def _distal_forearm_center(pieces, joints, side):
    part = next((shell for shell in pieces if shell['bone'] == 18 + side), None)
    if part is None:
        return None
    wrist = joints[20 + side]
    axis = wrist - joints[18 + side]
    length = np.linalg.norm(axis)
    if length < 1.e-6:
        return None
    axial = (part['vertices'] - wrist) @ (axis / length)
    return np.mean(part['vertices'][axial >= np.quantile(axial, .72)], axis=0)

def _library_depth(own, peer, joints, shape):
    """Measure each arm against both complete bound characters by contact class."""
    hard, arm_peer = 0., 0.
    torso = {0, 3, 6, 9, 12, 13, 14}
    for arm in own:
        if arm['side'] is None:
            continue
        shoulder = 16 + arm['side']
        for part in peer:
            value = shells.deepest(arm, part)
            if part['side'] is not None:
                value = max(value,shells.block_arm_depth(arm,part))
            if part['side'] is not None or part['bone'] in torso:
                arm_peer = max(arm_peer, value)
            else:
                hard = max(hard, value)
        for part in own:
            if part['side'] == arm['side']:
                continue
            seam = (joints[shoulder], shape['girth'][shoulder] * .60) \
                if arm['bone'] == shoulder and part['bone'] in torso else None
            hard = max(hard, shells.deepest(arm, part, seam=seam))
    return hard, arm_peer


def _arm_turn(axis, degrees):
    axis = np.asarray(axis,float)
    length = np.linalg.norm(axis)
    if length < 1.e-8:
        return np.eye(3)
    x,y,z = axis/length
    cross = np.array([[0.,-z,y],[z,0.,-x],[-y,x,0.]])
    angle = np.deg2rad(degrees)
    return np.eye(3)+np.sin(angle)*cross+(1.-np.cos(angle))*(cross@cross)


def _layered_neck(candidate, bodies, lift):
    """Separate high and low arms in body space, once per hold.

    Free the waist-side elbow by swivelling around the shoulder-wrist
    line. This keeps the measured waist touch in place. An elbow already
    near shoulder height gets less lift than a downward upper arm.
    """
    pose = candidate['arm_rotations'].copy()
    for i,body in enumerate(bodies):
        rest = body['rest']
        contact = candidate['contact_arms'][i]
        for side,sign in enumerate((1,-1)):
            arm = pose[i,side::2]
            upper = arm[0]@(rest[18+side]-rest[16+side])
            if len(contact)==2:
                dropped = upper[1] < -.4*np.linalg.norm(upper)
                pitch = lift*(2. if dropped else 1.)
                spread = _arm_turn((0,1,0),sign*.25*pitch)
                arm[:] = _arm_turn((1,0,0),-pitch)@spread@arm
                curl = .75 if dropped else .5
                arm[1:] = _arm_turn((0,1,0),sign*curl*pitch)@arm[1:]
            else:
                line = upper+arm[1]@(rest[20+side]-rest[18+side])
                arm[:] = _arm_turn(line,-sign*2.*lift)@arm
                if side not in contact:
                    arm[0] = _arm_turn((1,0,0),-3.*lift)@arm[0]
    return dict(candidate,arm_rotations=pose,layer_lift_deg=lift)


def _library_pair(first, second, actors, policy, interval, fade, release, *, locked=(), low=False, lifted=None):
    from . import previs_contact_pose_library as library

    bodies = (first, second)
    both = np.intersect1d(first['indices'], second['indices'])
    both = both[(both >= interval[0]) & (both < interval[1])]
    if not len(both):
        return []
    positions = [np.array([body['ticks'][tick] for tick in both]) for body in bodies]
    base = [body['work'][selection].copy() for body, selection in zip(bodies, positions)]
    first_core, last_core = policy['range']
    core = (both >= first_core) & (both < last_core)
    core_frames = np.flatnonzero(core)
    if not len(core_frames):
        return []
    height = [float(body['rest'][15, 1] - np.mean(body['rest'][[7, 8], 1])) for body in bodies]
    ratio = height[1] / max(height[0], 1.e-7)
    gap = float(np.median(np.linalg.norm(first['roots'][positions[0]][core, :2] -
                                         second['roots'][positions[1]][core, :2], axis=1)))
    regions, seen = [], []
    for i, actor in enumerate(actors):
        preferred, measured = [], []
        for side in ('left', 'right'):
            location = policy.get('arms', {}).get(actor, {}).get(side)
            source = policy.get('arm_sources', {}).get(actor, {}).get(side)
            preferred.append(_contact_region(policy, bodies[i], bodies[1 - i], location, source))
            measured.append(source == 'visible')
        regions.append(preferred)
        seen.append(measured)

    def measure(local, rotations, candidate):
        scenes = [_skin_frame(body, selection[local], pose[local])
                  for body, selection, pose in zip(bodies, positions, rotations)]
        if not all(shapes and any(part['closed'] and part['side'] is not None for part in shapes)
                   for shapes, _ in scenes):
            return np.inf, np.inf, (np.inf, np.inf), True
        hard, arm_peer, gaps, high = 0., 0., [], False
        for i, ((own, joints), body) in enumerate(zip(scenes, bodies)):
            peer = scenes[1 - i][0]
            body_depth, peer_arm_depth = _library_depth(own, peer, joints, body['shape'])
            hard = max(hard, body_depth)
            arm_peer = max(arm_peer, peer_arm_depth)
            for side in (0, 1):
                shown = lifted is not None and bool(lifted[both[local], i, side])
                high |= not shown and joints[18 + side, 2] > joints[16 + side, 2] + .008
            sides = candidate.get('contact_arms', [[s] for s in candidate['contact_sides']])[i]
            distances = [_partner_arm_gap(own, peer, side) for side in sides]
            if candidate.get('variant') == 'double_neck' and len(sides) == 2:
                neck = scenes[1 - i][1][12]
                back = -rotations[1 - i][local, 0, :, 2]
                for side in sides:
                    tip = _distal_forearm_center(own, joints, side)
                    if tip is None or (tip - neck) @ back <= 0. or abs(tip[2] - neck[2]) > .18:
                        distances.append(np.inf)
            gaps.append(max(distances))
        return hard, arm_peer, tuple(gaps), bool(high)

    # Carry one actual pose through the interval. Approximate head assignment or
    # a source frame fluctuation must not toggle the shoulders mid-embrace.
    start = interval[0] if low else max(interval[0], first_core - fade)
    effective = _phases(both, start, interval[1], fade, release)
    onset = np.flatnonzero((effective > 0.) & (effective < 1.))
    probes = np.unique(np.r_[core_frames[np.linspace(0, len(core_frames) - 1,
                                                    min(9, len(core_frames)), dtype=int)],
                            onset[::max(1, len(onset) // 4)]])
    candidates = []
    for entry in library.ordered(ratio, gap, regions, seen, low=low):
        candidates.append(entry)
        if entry.get('variant')=='double_neck' and not locked:
            candidates.extend(_layered_neck(entry,bodies,degree) for degree in (8.,9.))
    shortlist = []
    delay = max(1, fade // 3)
    delayed = _phases(both, start + delay, interval[1] - (delay if release else 0), fade, release)
    paths = [(effective, effective)]
    if low:
        paths.extend(((effective, delayed), (delayed, effective)))
        first_side = np.column_stack((effective, delayed))
        second_side = first_side[:, ::-1]
        short_first = ratio >= 1.
        paths.extend((way, effective) if short_first else (effective, way) for way in (first_side, second_side))
    for order, candidate in enumerate(candidates):
        for timing, weights in enumerate(paths):
            rotations = [original if i in locked else library.realize(original, local, weights[i])
                         for i, (original, local) in enumerate(zip(base, candidate['arm_rotations']))]
            readings = [measure(frame, rotations, candidate) for frame in probes]
            failures = sum(hard > .02 or arms > .04 or high
                           for frame, (hard, arms, _, high) in zip(probes, readings) if core[frame])
            close = sum(all(value <= .045 for value in gaps)
                        for frame, (_, _, gaps, _) in zip(probes, readings) if core[frame])
            score = (failures, -close, order, timing)
            settled = core & np.logical_and.reduce([
                np.min(phase, axis=1) >= .99 if phase.ndim == 2 else phase >= .99 for phase in weights])
            shortlist.append((score, candidate, rotations, settled))

    shortlist.sort(key=lambda row: row[0])
    selected = shoulder = None
    preferred = [row for row in shortlist if row[1]['style'] != 'shoulder']
    fallback = [row for row in shortlist if row[1]['style'] == 'shoulder']
    for _, candidate, rotations, settled in (*preferred[:4], *fallback[:3]):
        readings = [measure(frame, rotations, candidate) for frame in range(len(both))]
        hard = np.asarray([item[0] for item in readings])
        arms = np.asarray([item[1] for item in readings])
        gaps = np.asarray([item[2] for item in readings])
        high = np.asarray([item[3] for item in readings])
        safe = (hard <= .02) & (arms <= .04) & ~high
        supported = (gaps <= .045) & safe[:, None]
        failures = int(np.count_nonzero(core & ~safe))
        expected_contact = settled if low and settled.any() else core
        coverage = float(np.mean(supported[expected_contact].all(axis=1)))
        grade = (failures, -coverage, float(np.max(np.maximum(hard[core], arms[core]))))
        result = grade, candidate, rotations, hard, arms, high, safe, supported
        if candidate['style'] == 'shoulder' and (shoulder is None or grade < shoulder[0]):
            shoulder = result
        if failures == 0 and coverage >= .95:
            selected = result
            break
    # Every C performer keeps a raised, partner-directed shoulder pose even
    # where the measured layout cannot reproduce touch within tolerance.
    selection = selected or (shoulder if not low else None)
    if selection is None:
        if not low:
            return []
        return [dict(actor=actors[i], partner=actors[1 - i], grade='C', range=[first_core, last_core],
                     mode='close_waist_rejected', scope='close_waist', library_ratio=candidates[0]['ratio'],
                     frames=0, reason='no_verified_low_pose_with_continuous_contact')
                for i in range(2) if i not in locked]
    _, chosen, rotations, hard, arms, high, safe, supported = selection
    depths = np.maximum(hard, arms)
    review = []
    for i, (body, selection_rows, result) in enumerate(zip(bodies, positions, rotations)):
        if i in locked:
            continue
        body['work'][selection_rows] = result
        body['evaluated'].clear()
        wrist = 20 + chosen['contact_sides'][i]
        review.append(dict(actor=actors[i], partner=actors[1 - i], wrist=NAMES[wrist], grade='C',
                           range=[first_core, last_core], tested_range=list(interval),
                           mode='pose_library', style=chosen['style'], region=chosen['regions'][i],
                           scope='close_waist' if low else 'base_hold', variant=chosen.get('variant'),
                           layer_lift_deg=chosen.get('layer_lift_deg',0.),
                           contact_arms=chosen.get('contact_arms', [[s] for s in chosen['contact_sides']])[i],
                           library_ratio=chosen['ratio'], measured_ratio=round(float(ratio), 5),
                           root_gap_m=round(float(gap), 5), fade_frames=fade, frames=len(both),
                           core_frames=int(core.sum()), supported_core_frames=int(supported[core, i].sum()),
                           unresolved=int(np.count_nonzero(core & ~safe)),
                           raised_elbow_without_source_frames=int(np.count_nonzero(core & high)),
                           peak_peer_arm_depth_m=round(float(np.max(arms[core])), 6) if np.isfinite(arms[core]).all() else None,
                           peer_arm_depth_step_m=round(float(np.max(np.abs(np.diff(arms[core])))), 6)
                           if core.sum()>1 and np.isfinite(arms[core]).all() else None,
                           peak_body_depth_m=round(float(np.max(hard[core])), 6) if np.isfinite(hard[core]).all() else None,
                           peak_core_depth_m=round(float(np.max(depths[core])), 6)
                           if np.isfinite(depths[core]).all() else None,
                           peak_transition_depth_m=round(float(np.max(depths[~core])), 6)
                           if (~core).any() and np.isfinite(depths[~core]).all() else None,
                           failing_core_exposures=both[core & ~safe].tolist()))
    return review


def _transfer_timing(points, peer, first, end, fps):
    """Find a sustained waist-to-face action and keep the lead-in on the source clock."""
    if end - first < 2 * fps:
        return None
    choices = []
    scale = peer[:, 2]
    floor = max(4, round(.32 * fps))
    for side in (0, 1):
        elbow, wrist = points[:, 7 + side], points[:, 9 + side]
        seen = (wrist[:, 2] >= .66) & (elbow[:, 2] >= .48) & (scale > 0)
        distance = np.linalg.norm(wrist[:, :2] - peer[:, :2], axis=1)
        near = seen & (distance < 1.90 * scale)
        low = seen & (wrist[:, 1] > peer[:, 1] + 2.25 * scale)
        spans = np.flatnonzero(np.diff(np.r_[False,near[first:end],False])).reshape(-1,2) + first
        for left, right in spans:
            if right-left < floor:
                continue
            prior = np.flatnonzero(low[first:left]) + first
            prior = prior[prior >= left - round(2.2 * fps)]
            if len(prior) < floor or left - prior[-1] < round(.56 * fps):
                continue
            start = max(int(prior[-1]), int(left-round(1.35*fps)))
            choices.append((int(left), side, start, int(right)))
            break
    return min(choices) if choices else None


def _support_release(points, support_head, side, start, end, fps):
    """A continuous downward silhouette near the raised partner can end neck support.

    Intertwined arms are not individually identifiable here. This cue only
    times the library transition and supplies no joint position to either rig.
    """
    elbow,wrist = points[:,7+side],points[:,9+side]
    scale = support_head[:,2]
    visible = (np.isfinite(support_head).all(1) & (scale > 0) &
               (elbow[:,2] >= .55) & (wrist[:,2] >= .55))
    close = np.linalg.norm(wrist[:,:2]-support_head[:,:2],axis=1) < 1.7*scale
    spans = np.flatnonzero(np.diff(np.r_[False,(visible & close)[start:end],False])).reshape(-1,2)
    for lo,hi in spans + start:
        if hi-lo < round(.65*fps):
            continue
        q=slice(lo,hi)
        y=(wrist[q,1]-support_head[q,1])/scale[q]
        bend=(elbow[q,1]-support_head[q,1])/scale[q]
        if (np.median(y[:3]) < 0. and np.median(y[-3:]) > .75 and
                np.median(bend[-3:])-np.median(bend[:3]) > .9 and
                np.mean(np.diff(y) >= -.065) >= .85):
            return int(lo),int(hi-1)
    return None


def _head_transfer(shot, receiver, performer, mapped, rows, first, end, fps):
    """Coordinate opposite arms, inferred only between two supported contact regions."""
    import json
    from .people_contact_groups import _heads
    from .previs_source_joints import observations
    from . import previs_contact_pose_library as library

    try:
        path = Path(shot['camera']).parent.parent / 'people.json'
        manifest = json.loads(path.read_text(encoding='utf8'))
        ticks = int(manifest['frames'])
        size = (int(manifest['width']),int(manifest['height']))
        clock = np.asarray(manifest.get('decoded_source_frames', ()),dtype=int)
        if clock.shape != (ticks,) or (np.diff(clock)<0).any():
            return None
        ids = list(map(str,rows[receiver][1].get('source_person_ids',())))
        track = next((q for q in manifest['tracks'] if str(q['id']) in ids and q.get('contact_pair_view')),None)
        if track is None:
            return None
        head = np.full((shot['end']-shot['first'],3),np.nan)
        valid = (clock>=0) & (clock<len(head))
        head[clock[valid]] = _heads(track,ticks)[valid]
        points = observations(shot,rows[performer][1],size,fps)
        timing = _transfer_timing(points,head,first,end,fps)
    except (KeyError, OSError, TypeError, ValueError):
        return None
    if timing is None:
        return None
    at, side, start, last = timing
    settle = None
    ids = list(map(str,rows[performer][1].get('source_person_ids',())))
    support = next((q for q in manifest['tracks'] if str(q['id']) in ids and q.get('contact_pair_view')),None)
    if support is not None:
        support_head = np.full_like(head,np.nan)
        support_head[clock[valid]] = _heads(support,ticks)[valid]
        settle = _support_release(points,support_head,side,last,end,fps)
    bodies = (mapped[receiver],mapped[performer])
    limits = [0.,0.]
    changes = []
    for tick in range(start+1,end):
        if not all(tick in b['ticks'] for b in bodies):
            return None
        frames = [b['ticks'][tick] for b in bodies]
        axis = bodies[0]['work'][frames[0],0][:,[2,0,1]].copy()
        axis[:,1] *= 1. if side else -1.
        t = min(1.,(tick-start)/(at-start))
        t = t*t*(3.-2.*t)
        if end < len(head):
            tail = min(1.,(end-1-tick)/max(1.,1.15*fps))
            t = min(t,tail*tail*(3.-2.*tail))
        skins, poses = [], []
        for role,(body,f) in enumerate(zip(bodies,frames)):
            arm = _ARMS[side if role else 1-side]
            chain = _skin_frame(body,f)[1][list(arm[:3])]
            directions = library.transfer_directions(np.diff(chain,axis=0),axis,role,t)
            if directions is None:
                return None
            pose = body['work'][f].copy()
            _apply_arm_rotation(pose,arm,chain,chain[0]+np.cumsum(directions,axis=0))
            if not role and settle and tick>settle[0]:
                remaining = _ARMS[side]
                q = _skin_frame(body,f)[1][list(remaining[:3])]
                u = min(1.,(tick-settle[0])/(settle[1]-settle[0]))
                away = axis.copy()
                away[:,1]*=-1
                relax = library.transfer_directions(np.diff(q,axis=0),away,False,u*u*(3.-2.*u),relax=True)
                if relax is None:
                    return None
                _apply_arm_rotation(pose,remaining,q,q[0]+np.cumsum(relax,axis=0))
            poses.append(pose)
            skins.append(_skin_frame(body,f,pose))
        for role,(pieces,joints) in enumerate(skins):
            other = skins[1-role][0]
            if not pieces or not other:
                return None
            hard,arms = _library_depth(pieces,other,joints,bodies[role]['shape'])
            if hard > .020 or arms > .040:
                return None
            limits[0] = max(limits[0], hard)
            limits[1] = max(limits[1], arms)
            if tick == at and role == 1:
                target = next((q for q in other if q['bone']==15 and q['closed']),None)
                arm = next((q for q in pieces if q['bone']==18+side and q['closed']),None)
                if target is None or arm is None:
                    return None
                tree = shells._tree(target)
                if min(tree.find_nearest(p.tolist())[-1] for p in shells._samples(arm)) > .045:
                    return None
        changes.append((frames,poses))
    for frames,poses in changes:
        for body,f,pose in zip(bodies,frames,poses):
            body['work'][f]=pose
            body['evaluated'].pop(f,None)
    return dict(mode='inferred_contact_transfer',actor=str(rows[performer][1]['id']),
                partner=str(rows[receiver][1]['id']),wrist=NAMES[20+side],range=[start,end],
                clock='shot_exposure_zero_based',witness=[at,last],release=settle,peak_body_m=limits[0],
                peak_arm_m=limits[1],evidence='source_wrist_waist_then_near_partner_head',
                inferred=True,visual_review='pending')


def _construct_groups(shot, rows, mapped, actors, output, fps):
    found = [group for group in shot.get('contact_groups', ()) if group.get('construction')]
    if not found:
        return []
    for i, body in enumerate(mapped):
        body['ticks'] = {tick: j for j, tick in enumerate(body['indices'])}
        body['shape'] = _native_shape(rows[i][0], body['rest'])
        body['roots'] = rows[i][4]
        body['work'] = output[i]
        body['binding'] = shells.bind(rows[i][0], body['rest'])
        body['evaluated'] = {}
    report = []
    for group in found:
        members = [i for i, actor in enumerate(actors) if actor in map(str, group['members'])]
        if len(members) < 2:
            continue
        for policy in group['construction']:
            first, end = policy['range']
            fade = max(int(np.ceil(.5 * fps)), int(policy.get('fade_frames', 0)))
            if end <= first or policy['grade'] not in ('C', 'D'):
                continue
            plans = []
            for i in members:
                own = mapped[i]
                before = np.searchsorted(own['indices'], first) - 1
                anchor = own['joints'][max(before, 0), 9]
                # Preserve the nearest established partner through the range.
                candidates = [k for k in members if k != i and first in mapped[k]['ticks']]
                if not candidates:
                    continue
                k = min(candidates, key=lambda j: np.linalg.norm(
                    mapped[j]['joints'][mapped[j]['ticks'][first], 9] - anchor))
                partner = mapped[k]['joints'][mapped[k]['ticks'][first], 9]
                source_joints = own['joints'][max(before, 0)]
                arms = sorted(zip(('left', 'right'), _ARMS),
                              key=lambda item: np.linalg.norm(source_joints[item[1][0]] - partner))
                plans.append((i, k, arms))
            owned_first, owned_end = first, end
            for near, far in group.get('transition_ranges', ()):
                if near <= end and far >= first:
                    owned_first = min(near, owned_first)
                    owned_end = max(far, owned_end)
            interval = (owned_first, owned_end)
            release = owned_end < shot['end'] - shot['first']
            if policy['grade'] == 'C':
                placed = set()
                for i, j, _ in plans:
                    if {i, j} <= placed:
                        continue
                    locked = tuple(n for n, member in enumerate((i, j)) if member in placed)
                    from . import previs_contact_pose_library as library

                    near, lifted = library.source_profile(shot, (rows[i][1], rows[j][1]), fps)
                    matched = _library_pair(mapped[i], mapped[j], (actors[i], actors[j]),
                                            policy, interval, fade, release, locked=locked, lifted=lifted)
                    report.extend(matched)
                    for lo, hi in library.low_ranges(near, lifted, first, end, fps):
                        phase = dict(policy, range=(lo, hi))
                        report.extend(_library_pair(mapped[i], mapped[j], (actors[i], actors[j]),
                                                    phase, (lo, hi), fade, hi < end,
                                                    locked=locked, low=True, lifted=lifted))
                    if not locked and len(members)==2 and matched and not release:
                        paired = {item['actor']: item for item in matched}
                        for receiver,performer in ((i,j),(j,i)):
                            arms = policy.get('arms',{})
                            if (actors[receiver] not in paired or actors[performer] not in paired
                                    or set(arms.get(actors[receiver],{}).values()) != {'neck'}
                                    or set(arms.get(actors[performer],{}).values()) != {'waist'}):
                                continue
                            revised = _head_transfer(shot,receiver,performer,mapped,rows,first,end,fps)
                            if revised:
                                report.append(revised)
                    placed.update(member for member in (i, j) if any(row['actor'] == actors[member]
                                                                      for row in matched))
                continue
            _safe_rests(plans, mapped, interval, fade, release)
            # Give each performer a route before assigning an extra arm to
            # the first performer. Two actions can otherwise want one space.
            for order in range(len(_ARMS)):
                for i, k, arms in plans:
                    side, arm = arms[order]
                    own = mapped[i]
                    directive = policy.get('arms', {}).get(actors[i], {}).get(side)
                    provenance = policy.get('arm_sources', {}).get(actors[i], {}).get(side)
                    region = (_contact_region(policy, own, mapped[k], directive, provenance)
                              if policy['grade'] == 'C' else None)
                    result = _construct_arm(own, mapped[k], arm, interval, region, fade, release=release)
                    report.append(dict(result, actor=actors[i], partner=actors[k], wrist=NAMES[arm[2]],
                                       grade=policy['grade'], range=[first, end], tested_range=list(interval), region=region,
                                       fade_frames=fade, from_bound_mesh=own['shape']['from_mesh']
                                       and mapped[k]['shape']['from_mesh']))
    return report


def _arm_trial(body, peer, pose, side, f, other, camera, k, constraint, weight):
    from .previs_contact_arm_evidence import solve

    shapes, joints = _skin_frame(body, f)
    rival, _ = _skin_frame(peer, other)
    if not rival or not any(part['closed'] and part['side']==side for part in shapes):
        return None, 'missing_bound_shell'
    before = _library_depth(shapes,rival,joints,body['shape'])
    original_gap = _partner_arm_gap(shapes,rival,side)
    shoulder, elbow, wrist, hand = _ARMS[side][:4]
    chain = joints[[shoulder,elbow,wrist]]
    reason = 'no_projection_improvement'
    for gain in (weight, weight*.5, weight*.25, weight*.125):
        solution = solve(chain,camera,k,constraint,gain)
        if solution is None:
            continue
        upper, lower, reading = solution
        proposed = pose.copy()
        proposed[shoulder] = upper @ pose[shoulder]
        proposed[[elbow,wrist,hand]] = lower @ pose[[elbow,wrist,hand]]
        pieces, new_joints = _skin_frame(body,f,proposed)
        hard, arms = _library_depth(pieces,rival,new_joints,body['shape'])
        if hard > .020 or arms > .040 or hard > before[0]+.001 or arms > before[1]+.001:
            reason = 'shell_penetration'
            continue
        if original_gap <= .045 and _partner_arm_gap(pieces,rival,side) > .045:
            reason = 'contact_lost'
            continue
        if (new_joints[elbow,2] > new_joints[shoulder,2]+.008 and
                constraint['shoulder_elbow_wrist'][1][1] > constraint['shoulder_elbow_wrist'][0][1]):
            reason = 'unsupported_elbow_lift'
            continue
        reading.update(gain=gain,arm_depth_m=arms,hard_depth_m=hard)
        return proposed, reading
    return None, reason


def _apply_pair_evidence(group, rows, mapped, actors, cameras, intrinsics, fps):
    """The pose library supplies missing limbs. Re-fit only visible arms against its final geometry."""
    constraints = group.get('arm_constraints',())
    if not constraints or cameras is None or intrinsics is None:
        return []
    members = list(map(str,group['members']))
    tracks = list(map(str,group.get('tracks',members)))
    if len(members)!=2 or len(tracks)!=2 or any(actors.count(m)!=1 for m in members):
        return []
    review = []
    for which,track in enumerate(tracks):
        i = actors.index(members[which])
        j = actors.index(members[1-which])
        body,peer = mapped[i], mapped[j]
        if not {'binding','work','ticks'} <= body.keys() or not peer.get('binding'):
            continue
        for side in (0,1):
            observations = {item['frame']:item for item in constraints
                            if item['track']==track and item['side']==side}
            if not observations:
                continue
            changed, skipped = [], []
            ramp = max(2,round(fps*.125))
            for tick, entry in sorted(observations.items()):
                if (tick not in body['ticks'] or tick not in peer['ticks'] or
                    not any(span['range'][0] <= tick < span['range'][1] and span['grade']=='C'
                            for span in group.get('construction',()))):
                    skipped.append([tick,'not_constructed'])
                    continue
                f,other = body['ticks'][tick], peer['ticks'][tick]
                weight = next((d/ramp for d in range(1,ramp)
                               if tick-d not in observations or tick+d not in observations),1.)
                camera = np.array(cameras[tick],copy=True)
                camera[2,3] -= rows[i][6]
                if rows[i][7] is not None:
                    camera[:3,:3] = camera[:3,:3] @ rows[i][7]
                pose = body['work'][f]
                trial, reason = _arm_trial(body,peer,pose,side,f,other,camera,
                                           intrinsics[tick],entry,weight)
                if trial is None:
                    skipped.append([tick,reason])
                    continue
                body['work'][f] = trial
                body['evaluated'].pop(f,None)
                changed.append(dict(frame=tick,source_px=entry['shoulder_elbow_wrist'],
                                    candidate_px=entry['closeint_uv'],**reason))
            review.append(dict(mode='observed_arm', actor=actors[i],partner=actors[j],track=track,
                               wrist=NAMES[20+side], evidence='vitpose_and_closeint_mask',
                               clock='shot_exposure_zero_based',stage='after_pose_library_before_bake',
                               trusted=len(observations),frames=len(changed),changed=changed,
                               skipped=skipped,visual_review='pending'))
    return review


def approach_cast(shot, rows, fps):
    """Keep room for reaching arms as an observed approach enters a constructed hold."""
    if len(rows) != 2 or fps <= 0:
        return rows
    members = {str(row[1]['id']) for row in rows}
    groups = [g for g in shot.get('contact_groups', ()) if set(map(str, g['members'])) == members]
    if len(members) != 2 or len(groups) != 1:
        return rows
    holds = groups[0].get('construction', ())
    if not holds or holds[0]['grade'] != 'C':
        return rows
    start, end = holds[0]['range']
    width = max(3, round(.55 * fps))
    if end - start < width or start < width:
        return rows
    times = np.arange(start - width, start + 1)
    slots = [np.searchsorted(row[2], times) for row in rows]
    if any(ix[-1] >= len(row[2]) or not np.array_equal(row[2][ix], times)
           for row, ix in zip(rows, slots)):
        return rows
    direction = rows[1][4][slots[1], :2] - rows[0][4][slots[0], :2]
    gap = np.linalg.norm(direction, axis=1)
    if (not np.isfinite(gap).all() or gap.min() < .1 or gap[0] - gap[-1] < .35
            or (direction @ direction[-1] <= 0).any()):
        return rows
    # Preserve the measured midpoint, height and arrival. Never reopen a stationary embrace.
    target = np.minimum(gap[0], gap[-1] + 1.32 * (start - times) / fps)
    extra = np.clip(target - gap, 0., .84)
    if not extra.any():
        return rows
    offset = direction * (.5 * extra / gap)[:, None]
    result = []
    for row, ix, sign in zip(rows, slots, (-1., 1.)):
        roots = row[4].copy()
        roots[ix, :2] += sign * offset
        result.append((*row[:4], roots, *row[5:]))
    return result


def hold_arms(shot, rows, fps, *, cameras=None, intrinsics=None):
    """Find the closest actual partner on the last visible wrist exposure."""
    from .previs_limb_ground import solve_chain

    output = [row[3].copy() for row in rows]
    size = shot['end']-shot['first']
    mapped = [_refresh_row(row,size) for row in rows]
    actors = [str(row[1]['id']) for row in rows]
    report = []
    for group in shot.get('contact_groups', ()):
        ranges = group.get('adopted_ranges', ())
        members = [i for i,actor in enumerate(actors) if actor in map(str,group['members'])]
        if len(members) < 2 or not ranges:
            continue
        for i in members:
            own = mapped[i]
            indices = own['indices']
            partners = {k:{int(f):j for j,f in enumerate(mapped[k]['indices'])} for k in members if k != i}
            active = np.zeros(len(indices), bool)
            for first,end in ranges:
                active |= (indices >= first) & (indices < end)
            for first,end in _member_intervals(shot, {'id': actors[i]}, _CONSTRUCTED_RANGES):
                active &= (indices < first) | (indices >= end)
            for shoulder, elbow, wrist, _, e, w in _ARMS:
                joint_state = own['states'][:, [e,w]]
                seen = (joint_state == 1).all(1)
                hidden = (joint_state == 2).any(1) & active
                edges = np.flatnonzero(np.diff(np.r_[False,hidden,False])).reshape(-1,2)
                for first, end in edges:
                    witnesses = np.flatnonzero(seen[:first] & (indices[:first] >= indices[first]-.75*fps))
                    if not len(witnesses):
                        continue
                    seed = int(witnesses[-1])
                    target_frame = int(indices[seed])
                    choices = []
                    compare = own['joints'][seed,wrist]
                    for partner, ticks in partners.items():
                        if target_frame not in ticks:
                            continue
                        j = ticks[target_frame]
                        other = mapped[partner]
                        centres = other['joints'][j,_TORSO]
                        basis = other['rotations'][j,_TORSO]
                        scale = other['shoulder_scale']*np.array([.36,.26,.28,.28])
                        contact = _sphere_contact(compare, centres, basis, scale)
                        if contact is not None:
                            part, offset = contact
                            near = np.linalg.norm(centres[part]+basis[part]@offset-compare)
                            choices.append((float(near), partner, part, offset))
                    if not choices:
                        continue
                    _, partner, part, offset = min(choices, key=lambda row:row[0])
                    radius = max(1, int(np.ceil(.125*fps)))
                    ramp = max(2, int(np.ceil(.25*fps)))
                    offsets = np.zeros((end-first,3))
                    live = np.zeros(end-first,bool)
                    for k in range(first,end):
                        exposure = int(indices[k])
                        if exposure not in partners[partner]:
                            continue
                        j = partners[partner][exposure]
                        b = _TORSO[part]
                        target = mapped[partner]['joints'][j,b] + mapped[partner]['rotations'][j,b]@offset
                        offsets[k-first] = target-own['joints'][k,wrist]
                        live[k-first] = np.linalg.norm(offsets[k-first]) <= .32
                    if not live.any():
                        continue
                    softened = lowpass(np.where(live[:,None],offsets,0.), radius)
                    applied = []
                    for k in np.flatnonzero(live):
                        weight = min(1., (k+1)/ramp, (len(live)-k)/ramp)
                        weight *= weight*(3.-2.*weight)
                        r = first+k
                        a, b, c = own['joints'][r,[shoulder,elbow,wrist]]
                        goal = c+softened[k]*weight
                        solution = solve_chain(a,b,c,goal,b,-np.inf)
                        if solution is None or np.linalg.norm(solution[1]-goal) > .01:
                            continue
                        middle, endpoint = solution
                        output[i][r,shoulder] = align(b-a,middle-a)@own['rotations'][r,shoulder]
                        output[i][r,elbow] = align(c-b,endpoint-middle)@own['rotations'][r,elbow]
                        applied.append(int(indices[r]))
                    if applied:
                        report.append(dict(actor=actors[i], partner=actors[partner], wrist=NAMES[wrist],
                                           first=applied[0], last=applied[-1], frames=len(applied)))
    report.extend(_construct_groups(shot, rows, mapped, actors, output, fps))
    for group in shot.get('contact_groups',()):
        if group.get('arm_constraints'):
            report.extend(_apply_pair_evidence(group,rows,mapped,actors,cameras,intrinsics,fps))
    return output, report
