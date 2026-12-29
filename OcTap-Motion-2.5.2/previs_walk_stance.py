"""Recover a witnessed stance if the ground solve newly interlocks both shins."""
import numpy as np


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1.e-8)


def _choices(reference, current, i, side, matrix, height):
    # Keep the hip, segment lengths and observed knee plane. The rigid shoe
    # belongs to the lower leg. Evaluate its actual vertices, not the ankle.
    hip, knee, ankle = current['legs'][i, side]
    raw = reference['legs'][i, side]
    upper, lower = np.linalg.norm(knee-hip), np.linalg.norm(ankle-knee)
    reach = upper+lower
    extent = np.linspace(-.18, .18, 33)*reach
    xs, ys = np.meshgrid(extent, extent)
    max_bend = current['angles'][i, side]
    if reference['gait'][i] and current['gait'][i]:
        max_bend = max(max_bend, 14.)
    bends = [7.5]
    if max_bend > 10.:
        bends += np.linspace(9.5, max_bend-.1, 6).tolist()
    angles = np.repeat(bends, xs.size)
    xy = raw[2, :2]+np.tile(np.column_stack((xs.ravel(), ys.ravel())), (len(bends), 1))
    length = np.sqrt(upper**2+lower**2+2.*upper*lower*np.cos(np.radians(angles)))
    along = (upper**2-lower**2+length**2)/(2.*length)
    radius = np.sqrt(np.maximum(0., upper**2-along**2))
    vertical = length**2-((xy-hip[:2])**2).sum(1)
    end = np.column_stack((xy, hip[2]-np.sqrt(np.maximum(0., vertical))))
    axis = _unit(end-hip)
    pole = raw[1]-.5*(raw[0]+raw[2])
    radial = _unit(pole-axis*(axis@pole)[:, None])
    mid = hip+along[:, None]*axis+radius[:, None]*radial
    # Rodrigues' rotation, only the row needed for world Z.
    a, b = _unit(ankle-knee), _unit(end-mid)
    cross = np.cross(a, b)
    up = np.array([0., 0., 1.])
    z = up + np.cross(up, cross) + np.cross(np.cross(up, cross), cross)/np.maximum(1.e-8, 1.+b@a)[:, None]
    shin = current['shells'][i][side][0]
    floor_z = current['soles'][i, side, 2]-current['foot_gap'][i, side]
    gap = ((shin-ankle)@z.T).min(0)+end[:, 2]-floor_z
    points = np.stack([mid, end], axis=1)
    proj = points@matrix[:, :3].T+matrix[:, 3]
    source = reference['source'][0][i, [13+side, 15+side], :2]
    err = np.linalg.norm(proj[:, :, :2]/proj[:, :, 2:3]-source, axis=-1)
    baseline = current['errors'][i, [5+3*side, 6+3*side]]
    move = np.linalg.norm(xy-raw[2, :2], axis=1)
    if not reference['support'][i, side]:
        delta = gap-current['foot_gap'][i, side]
        near = (abs(delta)<.0015) & (abs(angles-current['angles'][i, side])<10.)
        gap = np.where(near, delta+.004, np.inf)
    valid = (vertical>0.) & ((b@a)>.90) & (gap>=.0005) & (gap<=.010) & (move<.18*reach)
    valid &= (proj[:, :, 2]>.01).all(1) & (err <= baseline+.008*height).all(1)
    score = ((err/(height*.012))**2).sum(1)+(move/(reach*.1))**2+((gap-.004)/.006)**2
    choices = np.flatnonzero(valid & np.isfinite(score))
    top = choices[np.argsort(score[choices])[:100]]
    return points[top], score[top]


def _path(reference, current, run, side, matrices, height):
    points = current['legs'][:, side, 1:]
    witness = reference['legs'][:, side, 1:]
    norm = np.linalg.norm(np.diff(current['legs'][run[0], side], axis=0), axis=1).sum()

    # Minimize motion differences against the continuous ungrounded path.
    # Include the fixed samples at both joins in world and camera space.
    def residual(i, p):
        matrix = matrices[i]
        xy = p@matrix[:, :3].T+matrix[:, 3]
        return xy[:, :, :2]/xy[:, :, 2:3]-reference['source'][0][i, [13+side, 15+side], :2]

    previous = points[run[0]-1][None]
    screen = residual(run[0]-1, previous)
    loss = np.zeros(1)
    back = []
    for i in [*run, run[-1]+1]:
        if i==run[-1]+1:
            poses, cost = points[i][None], np.zeros(1)
        else:
            poses, cost = _choices(reference, current, i, side, matrices[i], height)
            if not len(poses):
                return None
        diff = poses[:, None]-previous-(witness[i]-witness[i-1])
        shin_step = diff[:, :, 1]-diff[:, :, 0]
        delta = loss[None]+((diff/(.035*norm))**2).sum((2, 3))+((shin_step/(.035*norm))**2).sum(2)
        next_screen = residual(i, poses)
        delta += (((next_screen[:, None]-screen)/(height*.004))**2).sum((2, 3))
        screen = next_screen
        loss = cost+delta.min(1)
        back.append((poses, delta.argmin(1)))
        previous = poses
    j = back.pop()[1][0]
    chain = []
    for poses, order in reversed(back):
        chain.append(poses[j])
        j = order[j]
    return np.array(chain[::-1])


def _stance_runs(reference, current, fps):
    """Short solver-induced collapses bracketed by witnessed, separate feet."""
    legs = reference['legs']
    hip = legs[:, :, 0]
    ankle = legs[:, :, 2]
    view = hip.mean(1)-reference['camera']
    right = _unit(np.cross(view, [0., 0., 1.]))
    def width(chain):
        return ((chain[:, 0]-chain[:, 1])*right[:, None]).sum(-1)

    old, new = width(legs), width(current['legs'])
    reach = np.linalg.norm(np.diff(legs, axis=2), axis=-1).sum(2).mean(1)
    src = reference['source'][0][:, 11:17]
    height = (src[:, 4:, 1]-src[:, :2, 1]).min(1)
    order = np.sign(old[:, 0])
    spread = (src[:, ::2, 0]-src[:, 1::2, 0])*order[:, None]
    reliable = (reference['seen'].all(1) & reference['ground_editable']
                & ~reference['constructed'] & ~reference['posture_exempt']
                & reference['support'].any(1) & (src[:, :, 2] > .75).all(1)
                & (reference['source_bend'] < 18.).all(1)
                & np.isfinite(src).all((1, 2)) & np.isfinite(current['legs']).all((1, 2, 3))
                & (height > 24.) & (spread[:, 0] > .13*height)
                & (spread[:, 1:] > .55*spread[:, :1]).all(1)
                & (reach > .35) & (abs(old[:, 0]) > .13*reach)
                & (old[:, 1:]*order[:, None] > .13*reach[:, None]).all(1)
                & (abs(reference['foot_gap']) < .020).all(1)
                & (abs(current['foot_gap']) < .020).all(1))
    offset = np.linalg.norm(current['legs'][:, :, 2, :2]-ankle[:, :, :2], axis=-1)
    displaced = (offset > .105*reach[:, None]).any(1)
    collapsed = new[:, 2]*order < .40*abs(old[:, 0])
    hits = np.flatnonzero(displaced)
    pad = max(1, round(.065*fps))
    for run in np.split(hits, np.flatnonzero(np.diff(hits)>1)+1):
        if (len(run) < 2 or len(run) > .42*fps or not collapsed[run].any()
                or not reference['support'][run].all(1).any()):
            continue
        a, b = run[0], run[-1]
        if a < pad+1 or b+2 >= len(legs):
            continue
        window = np.arange(a-pad-1, b+3)
        if (not reliable[window].all() or np.ptp(order[window]) or
                np.any(np.diff(reference['frames'][window]) != 1) or
                np.any(np.linalg.norm(np.diff(ankle[window], axis=0), axis=2)*fps > 1.8*reach[window[1:], None]) or
                np.any(np.linalg.norm(np.diff(src[window, :, :2], axis=0), axis=2)*fps > 2.7*height[window[1:], None])):
            continue
        frame = window[1:-1]
        # Only one isolated changeover per foot. Its measured clearance
        # is locked to the old height. Never edit a travelling swing.
        if (np.any((~reference['support'][frame]).sum(0) > 1)
                or np.any(reference['angles'][frame] > 70.)):
            continue
        yield run, frame


def _clear_legs(context, mesh, frames):
    """Reject any opposite thigh, shin or integral shoe overlap after solving."""
    from . import previs_contact_shells as shells, previs_finish_collision as collision
    from .agent_restore_animation import _ContactExposure

    cache = {}
    for frame in frames:
        context.scene.frame_set(int(frame))
        exposure = _ContactExposure(context)
        surface = exposure.evaluated_surface(mesh)
        if surface is None:
            return False
        parts = collision._closed_parts(mesh, surface, exposure.graph, cache)
        left, right = ([p for p in parts if p['part'] in (side+'_thigh', side+'_shin')]
                       for side in ('left', 'right'))
        if (len(left) != 2 or len(right) != 2
                or any(not p['closed'] for p in left+right)
                or any(shells.deepest(a, b)>1.e-6 for a, b in collision._shell_candidates(left, right))):
            return False
    return True


def _improved(current, result, rows, height, matrices, fps):
    """Measured reprojection and the actual steps, including both joins."""
    from .previs_temporal_review import reversals

    errors = result['errors'][rows, 4:]-current['errors'][rows, 4:]
    if not np.isfinite(errors).all() or errors.max() > .005*height or errors.mean() >= 0.:
        return False
    for run in np.split(rows, np.flatnonzero(np.diff(rows)>1)+1):
        cols = [5, 6, 8, 9]
        if np.mean(result['errors'][run][:, cols]) >= np.mean(current['errors'][run][:, cols]):
            return False

        # Reject a new reversal at the knee or ankle even if the average
        # screen error and full-clip angular jitter have both improved.
        window = np.arange(run[0]-1, run[-1]+2)
        source = current['source'][0][window, 13:17, :2]
        projection = np.stack([matrices[i] for i in window])

        def turns(s):
            xyz = s['legs'][window, :, 1:].transpose(0, 2, 1, 3).reshape(-1, 4, 3)
            xy = xyz@projection[:, :, :3].swapaxes(1, 2)+projection[:, None, :, 3]
            return reversals(source, xy[:, :, :2]/xy[:, :, 2:3]-source, fps)

        if np.any(turns(result) > np.maximum(turns(current), max(1.5, .005*height))):
            return False

        def steps(s):
            points = s['legs'][run[0]-1:run[-1]+2, :, 2]
            return np.linalg.norm(np.diff(points, axis=0), axis=2).max(0)
        if np.any(steps(result) > steps(current)+1.e-5):
            return False
    return True


def restore_stance(context, cast, data, shot, rig, before, action, current, actions, sample, details):
    """Try a bounded stance repair inside the existing ground action transaction."""
    from . import previs_finish_ground as ground
    from .previs_finish_ground_smoothing import _hinge_failures
    from .previs_walk_support import eligible, _opposite_legs
    from .previs_walk_swing import _faces

    entry = next((row for row in cast if row[1] == rig), None)
    if (not entry or not eligible(shot, entry[3]) or rig.get('octap_block_preset') != 'REFERENCE'
            or rig.get('octap_walk_support') or rig.get('octap_custom_character')
            or before['contact_ground_owned'] or not before['present'].all() or not current['present'].all()
            or before['stance_strength'] is not None
            or any(shot.get(k) for k in ('mobile_support', 'fixed_support', 'stack_contact', 'foot_contact_mode'))
            or before['floor'].source != 'evaluated_ground_mesh' or len(current['meshes']) != 1
            or any(b.constraints or b.rotation_mode != 'QUATERNION' for b in current['bones'][4:])):
        return action, current
    scene, fps = context.scene, data['fps']
    candidates = list(_stance_runs(before, current, fps))
    if not candidates:
        return action, current
    mesh, probes = current['meshes'][0]
    if any(row is None or any(len(shin) != len(probes[k][0]) or len(foot)
                              for k, (shin, foot) in enumerate(row))
           for s in (before, current) for row in s['shells']):
        return action, current
    faces = _faces(mesh, probes)
    if not faces or any(len(foot) or not len(shin) for shin, foot in probes):
        return action, current

    def hit(s, i):
        return _opposite_legs([shin for shin, _ in s['shells'][i]], faces)

    actions.bind(action)
    width, height = data['width'], data['height']
    camera = entry[0]
    release = shot.get('lane_release') or {}
    prop_samples = release.get('tail') or release.get('held') or ()
    keys = []
    active = np.zeros(len(before['frames']), bool)
    expected = current['legs'].copy()
    matrices = {}
    for run, rows in candidates:
        floor = current['soles'][rows, :, 2]-current['foot_gap'][rows]
        if prop_samples and rows[0] <= prop_samples[-1][0]:
            continue
        if (active[rows[0]-1:rows[-1]+2].any() or np.ptp(floor)>.001 or any(hit(before, i) for i in rows)
                or not any(hit(current, i) for i in run)):
            continue
        for i in range(rows[0]-1, rows[-1]+2):
            scene.frame_set(int(current['frames'][i]))
            matrix = np.asarray(camera.calc_matrix_camera(context.evaluated_depsgraph_get(), x=width, y=height)
                                @ camera.matrix_world.inverted())
            matrices[i] = np.array([(matrix[3]+matrix[0])*width*.5, (matrix[3]-matrix[1])*height*.5, matrix[3]])
        paths = [_path(before, current, rows, side, matrices, height) for side in (0, 1)]
        if any(p is None for p in paths):
            continue
        active[rows] = True
        expected[rows, :, 1:] = np.stack(paths, axis=1)
    rows = np.flatnonzero(active)
    if not len(rows):
        return action, current
    # Pin the two original joins. An unkeyed neighbour would otherwise
    # inherit the correction through curve interpolation.
    joins = np.unique(np.r_[rows-1, rows, rows+1])
    for i in joins:
        frame = int(current['frames'][i])
        scene.frame_set(frame)
        if not active[i]:
            values = [(b, b.rotation_quaternion.copy()) for b in current['bones'][4:]]
            keys.append((frame, None, values))
            continue
        values = []
        for k in (0, 1):
            bones = current['bones'][4+3*k:7+3*k]
            old, new = (np.diff(chain[i, k], axis=0) for chain in (current['legs'], expected))
            turns = [ground.align(x, y) for x, y in zip(old, new)]
            values.extend(zip(bones, ground._local_quaternions(rig, bones, turns)))
        keys.append((frame, None, values))
    prior = _hinge_failures(scene, entry, fps)
    trial = actions.copy(action)
    accepted = False
    try:
        actions.bind(trial)
        ground._insert(rig, keys, write_root=False)
        result = sample()
        if (not np.allclose(expected, result['legs'], rtol=0., atol=1.e-5)
                or not np.allclose(current['leg_rotations'][~active], result['leg_rotations'][~active],
                                   rtol=0., atol=1.e-5)
                or not _improved(current, result, rows, height, matrices, fps)
                or any(hit(result, i) for i in rows)
                or not _clear_legs(context, mesh, current['frames'][rows])
                or not ground._preserves_ground_samples(before, current, result)
                or not _hinge_failures(scene, entry, fps) <= prior
                or np.any(ground._leg_shake(result) > ground._leg_shake(current)+1.e-5)
                or ground._contact_regression(context, cast, data, shot, dict(current, present=active),
                                               action, trial, actions.bind).any()):
            return action, current
        details['stance_recovery'] = ground._runs(current['frames'], active)
        accepted = True
        return trial, result
    finally:
        if not accepted:
            actions.bind(action)
            actions.remove(trial)
