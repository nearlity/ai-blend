"""Reconsider an unresolved, unobserved depth order of two background people.

Only a single, disjoint raw appearance can move. Replace its accumulated cast
offset in the original budget, with no changes to any joint, peer or camera.
"""
from pathlib import Path

import numpy as np

from . import previs_observer_clearance as observer
from . import previs_stationary_clearance as st


def _role(shot, actor, segment):
    """An identity can return later. Require an exact disjoint segment match."""
    tracks = list(map(str, actor.get('source_person_ids') or ()))
    if (len(tracks) != 1 or actor.get('raw_segments') or actor.get('gap_frames')
            or not observer._background(shot, actor, edit=False)):
        return
    rows = [row for row in shot['stage_roles']['actors'] if str(row['actor']) == str(actor['id'])]
    matches = [row for row in rows if int(row['segment']) == segment]
    if len(matches) != 1 or list(map(str, matches[0]['tracks'])) != tracks:
        return
    row = matches[0]
    if row.get('support') not in (None, 'unknown', 'standing'):
        return
    if any(other is not row and (not (other['last'] < row['first'] or other['first'] > row['last'])
            or tracks[0] in map(str, other['tracks'])) for other in rows):
        return
    return row


def _pair(cast, report, cut, owned, locks, applied, fps):
    from . import previs_finish_collision as finish
    members = {item[1].name: item for item in cast if str(item[2]['id']) == cut}
    edges = {}
    for item in report['contacts']:
        if item['kind'] == 'pair':
            edges.setdefault(tuple(item['objects']), []).append(item)
    candidates = []
    for names, events in edges.items():
        if (len(names) != 2 or not .25*fps <= len(events) <= 3*fps
                or any(name not in members or owned.get(name) or locks.get(name) for name in names)
                or any(e['contact'] or e.get('source_front') != 0 for e in events)):
            continue
        left, right = (members[name] for name in names)
        if (left[0] != right[0] or str(left[3]['id']) == str(right[3]['id'])
                or any(not observer._background(sh, a, edit=False) or rig.get('octap_continuity_subject')
                       or rig.get('octap_block_preset') != 'REFERENCE'
                       for _, rig, sh, a in (left, right))):
            continue
        for subject, peer in ((left, right), (right, left)):
            _, rig, shot, actor = subject
            if ((cut, rig) not in applied or not finish._editable(rig)
                    or rig.get('octap_previs_actor_segments') or rig.get('octap_walk_support')
                    or not rig.animation_data or not rig.animation_data.action_slot
                    or any(rig.name in key and key != names for key in edges)
                    or any(r['kind'] not in ('pair','self') and rig.name in r['objects']
                           for r in report['contacts'])):
                continue
            role = _role(shot, actor, int(rig['octap_previs_actor_segment']))
            if not role or not fps <= role['last'] - role['first'] + 1 <= 6*fps:
                continue
            candidates.append(([subject, peer], role))
    return candidates[0] if len(candidates) == 1 else None


def _support(mesh, points, observed, level, fps):
    # A planted proxy with only the head and shoulders measured. Reject any
    # evidence of walking, jumping, seated legs or an unsupported middle.
    if (observed[:, 7:].any() or observed[:, 1:3].all(1).mean() < .65
            or observed[:, 5:7].any(1).mean() < .75 or observed[:, 3:5].any(1).mean() < .65):
        return
    low = mesh[:, :, 2].min(1)
    feet = points[:, 10:, 2] - low[:, None]
    hips = points[:, 6:8, 2].mean(1)
    gap = low - level
    edge = min(round(.35*fps), len(gap)//4)
    if (feet.min() < .015 or feet.max() > .13 or (hips-low).min() < .65
            or np.ptp(hips-low) > .09 or (points[:, :2, 2].mean(1)-hips).min() < .32
            or gap.min() < -.01 or gap.max() > .32 or (np.abs(gap) < .018).mean() < .8
            or np.max(np.abs(gap[edge:-edge])) > .02):
        return
    return .003-gap


def _paths(current, others, ray, fps):
    """Constant lateral separation, capped view depth with a gradual approach."""
    side = np.array([ray[1], -ray[0]])
    # Pairwise constraints against every co-visible applied displacement,
    # including the origin. Solve the along-ray intervals at fixed lateral x.
    across = np.arange(-8, 9)*.02
    radius = .598
    square = radius**2 - (across[:, None, None] - others @ side)**2
    span = np.sqrt(square.clip(min=0.))
    low = (others @ ray - span).max(1)
    high = (others @ ray + span).min(1)
    rate = .4/fps
    for bound in (low, high):
        for a in (bound, bound[:, ::-1]):
            for i in range(1, a.shape[1]):
                a[:, i] = (np.minimum(a[:, i], a[:, i-1] + rate) if bound is high else
                            np.maximum(a[:, i], a[:, i-1] - rate))
    ok = (square >= 0).all((1,2)) & (low <= high).all(1)
    if not ok.any():
        return
    depths = np.clip(np.linspace(-.6, .6, 9)[:, None, None], low[ok], high[ok])
    targets = depths[..., None]*ray + across[ok, None, None]*side
    offsets = targets.reshape(-1, len(current), 2)
    return offsets-current


def _separate_faces(two, visible, size, fps):
    # A consistent lateral order observed independently of the inferred
    # rear placement. Do not resolve an actual overtaking or an embrace.
    eyes = two[:, :, 1:3]
    valid = ((eyes[..., 2] >= .65) & (eyes[..., :2] >= 0.).all(-1)
             & (eyes[..., :2] < size).all(-1))
    good = visible & valid.all((1,2))
    if good.sum() < .4*fps:
        return False
    dx = np.diff(eyes[good,:,:,0].mean(2), axis=1).ravel()
    return np.min(dx) > .05*size[1] or np.max(dx) < -.05*size[1]


def _release(xy, ray, observed, origins, fps):
    # When a receding appearance loses shoulder evidence at an endpoint,
    # let the existing path gradually take over again. The whole path is
    # still subject to the same clearance, source and speed limits below.
    seen = np.flatnonzero(observed[:,5:7].any(1))
    span = .6*fps
    for step, edge, start in ((1, -1, seen[-1]), (-1, 0, seen[0])):
        missing = np.arange(len(observed))*step - start*step
        if missing[edge] < .25*fps or (origins[edge]-origins[start]) @ ray < .2:
            continue
        t = np.clip((missing+.25*span)/span, 0., 1.)
        weight = (t*t*(3.-2.*t))[None,:,None]
        depth = (xy @ ray)[...,None]
        xy -= weight*(xy - ray*(depth-np.clip(depth, -.3, .3)))


def _residual(projection, points, observed, src, head, shift):
    eye = observed[:, 1:3].all(1)
    good = np.column_stack([eye, observed[:, 5:7]])
    target = np.concatenate([src[:, 1:3, :2].mean(1, keepdims=True), src[:, 5:7, :2]], axis=1)
    world = np.concatenate([head[:, None], points[:, :2]], axis=1) + shift[:, None]
    p = world @ projection[:, :, :3].transpose(0,2,1) + projection[:, None, :, 3]
    if np.min(p[:, :, 2]) <= .01:
        raise ValueError('behind camera')
    distance = np.linalg.norm(p[:, :, :2]/p[:, :, 2:] - target, axis=2)
    return distance[good], distance[eye, 0], distance[:, 1:][good[:, 1:]]


def _plan(sample, ticks, current, others, level, size, fps, template):
    mesh, points, src = (sample[key][ticks, 0] for key in ('meshes','points','src'))
    cam, projection = (sample[key][ticks] for key in ('camera','projection'))
    if (np.linalg.norm(np.ptp(cam[:, :3, 3], axis=0)) > .015
            or np.max(np.linalg.norm(current, axis=1)) > .6
            or not all(np.isfinite(a[ticks]).all() for a in sample.values())
            or not np.isfinite(others).all()):
        return
    observed = (src[:, :, 2] >= .65) & (src[:, :, :2] >= 0.).all(2) & (src[:, :, :2] < size).all(2)
    dz = _support(mesh, points, observed, level, fps)
    if dz is None:
        return
    if not _separate_faces(sample['src'][ticks], sample['visible'][ticks,1], size, fps):
        return
    origins = sample['roots'][ticks, 0, :2]-current
    ray = np.median(origins-cam[:, :2, 3], axis=0)
    if np.linalg.norm(ray) < 3. or np.ptp(origins @ [ray[1], -ray[0]]) > .35*np.linalg.norm(ray):
        return
    ray /= np.linalg.norm(ray)
    xy = _paths(current, others, ray, fps)
    if xy is None:
        return
    _release(xy, ray, observed, origins, fps)
    shifted = xy + current
    speed = np.linalg.norm(np.diff(shifted, axis=1), axis=2).max(1)
    xy = xy[speed <= 1./fps]
    if not len(xy):
        return
    shifts = np.concatenate([xy, np.broadcast_to(dz[None,:,None], (*xy.shape[:2],1))], axis=-1)
    # Check all co-visible exposures, including the ends of the entrance.
    live = sample['visible'][ticks, 1]
    if not live.any():
        return
    peer = sample['meshes'][ticks[live], 1]
    c, r, e = st.gap._bounds(mesh[live], template)
    p, axes, half = st.gap._bounds(peer, template)
    choices = np.arange(len(shifts))
    for i, frame in enumerate(np.flatnonzero(live)):
        basis = np.broadcast_to(r[i], (len(choices), *r.shape[1:]))
        clearance = st._clearance(c[i]+shifts[choices,frame,None], basis, e, p[i], axes[i], half)
        choices = choices[clearance.min((1,2)) >= .004]
        if not len(choices):
            return
    labels = template['weights'].argmax(1)
    head = mesh[:, labels == 15].mean(1)
    def error(delta):
        return _residual(projection, points, observed, src, head, delta)
    old, eyes, shoulders = error(np.zeros_like(head))
    options = []
    for choice in choices:
        move = shifts[choice]
        distances, face, body = error(move)
        if (np.mean(distances**2) >= np.mean(old**2)
                or np.percentile(face,90) > np.percentile(eyes,90)
                or np.percentile(body,90) > np.percentile(shoulders,90)+.01*size[1]):
            continue
        options.append((np.mean(distances**2),choice))
    if options:
        return shifts[min(options)[1]]


def _floor(context, cut, mesh, frames, move=None):
    from mathutils import Vector
    from .previs_sole_guard import _ground_object
    tile = _ground_object(context.scene, cut)
    if (tile is None or tile.parent or tile.constraints or tile.modifiers or tile.data.shape_keys
            or len(tile.data.vertices) != 8):
        return
    transform = tile.matrix_world.copy()
    inverse = transform.inverted()
    top = max((transform @ v.co).z for v in tile.data.vertices)
    for i, frame in enumerate(frames):
        context.scene.frame_set(frame)
        surface = tile.evaluated_get(context.evaluated_depsgraph_get())
        if surface.hide_render or surface.matrix_world != transform:
            return
        point = mesh[i, np.argmin(mesh[i,:,2])]
        xy = point[:2] if move is None else point[:2]+move[i,:2]
        origin = inverse @ Vector((*xy, top+1.))
        hit, p, normal, _ = surface.ray_cast(origin, inverse.to_3x3() @ Vector((0,0,-1)))
        if (not hit or (transform.to_3x3() @ normal).normalized().z < .999
                or abs((transform @ p).z-top) > .0005):
            return
    return top


def _write(scene, rig, frames, moves):
    from mathutils import Vector
    from .compat import action_curves
    keys = {}
    for frame, move in zip(frames, moves):
        scene.frame_set(frame)
        keys[frame] = rig.delta_location + Vector(move)
    for frame in (frames[0]-1, frames[-1]+1):
        scene.frame_set(frame)
        keys[frame] = rig.delta_location.copy()
    for frame, value in sorted(keys.items()):
        rig.delta_location = value
        rig.keyframe_insert('delta_location', frame=frame, group='接触检查')
    anim = rig.animation_data
    for curve in action_curves(anim.action, anim.action_slot, require_slot=True):
        if curve.data_path == 'delta_location':
            for point in curve.keyframe_points:
                if point.co.x in keys:
                    point.interpolation = 'LINEAR'


def _commit(context, cast, data, cut, before, member, frames, moves, sample, peak):
    from . import previs_finish_collision as finish
    from .previs_pose_constraints import _restore, _save_curve_samples
    scene = context.scene
    _, rig, _, _ = member
    affected = {cut:set(frames)}
    windows = {(cut, rig.name):set(frames)}
    evidence = finish._source_errors(scene, [member], windows, data)
    if not evidence:
        return before, None
    first, last = before[cut]['first'], before[cut]['last']
    ticks = np.asarray(frames)-first
    entry = dict(shot=cut, method='background_depth_replan', objects=[rig.name],
                 first=frames[0], last=frames[-1], observations=len(evidence),
                 cumulative_peak_m=float(peak), floor_peak_m=float(np.abs(moves[:,2]).max()))
    original = rig.delta_location.copy()
    saved = _save_curve_samples(rig, {})
    success = False
    try:
        _write(scene, rig, frames, moves)
        checked = finish._source_errors(scene, [member], windows, data)
        if not finish._projection_passes(evidence, checked, data['height'], data['fps']):
            return before, dict(entry, rollback='source_projection_degraded')
        actual = st._samples(context, [member], data, first, last)
        expected = sample['meshes'][ticks,0] + moves[:,None]
        if (not np.array_equal(actual['visible'][:,0], sample['visible'][:,0])
                or not np.allclose(actual['meshes'][ticks,0], expected, atol=.0001, rtol=0.)
                or not np.allclose(actual['projection'][ticks], sample['projection'][ticks], atol=.0001, rtol=0.)):
            return before, dict(entry, rollback='unsupported_transform')
        after = finish.scan(context, cast, data, frames_by_shot=affected)
        if not st._cleared(after[cut], {rig.name}) or not finish._accept(before, after, affected):
            return before, dict(entry, rollback='contacts_unchanged_or_new')
        result = finish._replace_checked(before, after, affected)
        success = True
        return result, entry
    finally:
        if not success:
            _restore(rig, *saved)
            rig.delta_location = original


def attempt(context, cast, data, cut, before, owned, locks, applied):
    from . import previs_collision_group as grouping
    report = before[cut]
    first, last = report['first'], report['last']
    fps = float(data['fps'])
    if (data.get('block_model') != 'REFERENCE' or not 15 <= fps <= 60 or report.get('unmeasured')
            or not applied or not fps <= last-first+1 <= 900):
        return before, None
    scene = context.scene
    saved = scene.frame_current, scene.frame_subframe
    try:
        pick = _pair(cast, report, cut, owned, locks, applied, fps)
        if not pick:
            return before, None
        members, role = pick
        _, rig, shot, _ = members[0]
        frames = list(range(role['first'], role['last']+1))
        ticks = np.asarray(frames)-first
        sample = st._samples(context, members, data, first, last)
        if not np.array_equal(np.flatnonzero(sample['visible'][:,0]), ticks):
            return before, None
        actors = {r.name:a for _,r,_,a in members}
        boxes = grouping.source_boxes(shot, actors, fps)
        if (any(boxes.get(name) is None for name in actors)
                or any(grouping.source_front(*(boxes[name][i] for name in actors))
                       for i in ticks if sample['visible'][i,1])):
            return before, None
        mesh = sample['meshes'][ticks,0]
        level = _floor(context, cut, mesh, frames)
        if level is None:
            return before, None
        current = applied[cut, rig][ticks]
        peers = [(other, path[ticks].copy()) for (key, other), path in applied.items()
                 if key == cut and other != rig]
        for i, frame in enumerate(frames):
            scene.frame_set(frame)
            for other, offsets in peers:
                if other.hide_render or not other.visible_get():
                    offsets[i] = 0.
        others = np.stack([np.zeros_like(current)] + [x for _,x in peers])
        template = st.gap._resources(Path(st.gap.__file__).parent)[1]
        size = np.asarray([data['width'], data['height']])
        moves = _plan(sample, ticks, current, others, level, size, fps, template)
        if moves is None or _floor(context, cut, mesh, frames, moves) != level:
            return before, None
        target = current + moves[:,:2]
        peak = np.linalg.norm(others - target, axis=-1).max()
        if peak > .6 or np.max(np.linalg.norm(np.diff(target, axis=0), axis=1)) > 1./fps:
            return before, None
        return _commit(context, cast, data, cut, before, members[0], frames, moves, sample, peak)
    except (ValueError, KeyError, TypeError, IndexError, OSError, StopIteration, np.linalg.LinAlgError):
        return before, None
    finally:
        scene.frame_set(saved[0], subframe=saved[1])
