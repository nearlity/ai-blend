"""Conservative support inference and final checks on evaluated reference figures."""
import numpy as np

from .previs_floor_contact import observed_points


def _runs(mask):
    return np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)


def _confirmed(mask, fps):
    """Reject isolated detections. Never bridge a missing exposure."""
    out = np.zeros(len(mask), bool)
    for first, end in _runs(mask):
        if end-first >= max(3, round(.12*fps)):
            out[first:end] = True
    return out


def _suspended(source, visible, raw, seen, bend, present, fps):
    """An unsupported vertical move needs more than height above an inferred floor.

    Require a reach, folds confirmed in both fits, and either sustained two-hand
    hanging or travel along uneven footholds. An actual planted run takes priority.
    """
    shoulder, hand, hip, ankle = (source[:, i:i+2, 1] for i in (5, 9, 11, 15))
    torso = hip-shoulder
    body = visible[:, 5:7] & visible[:, 11:13] & (torso > 5.)
    up = body & visible[:, 9:11] & (shoulder-hand > .2*torso)
    fold = seen & (raw > 45.) & (bend > 45.)
    split = (visible[:, 15:17].all(1) & body.all(1)
             & (abs(ankle[:, 0]-ankle[:, 1]) > .5*torso.mean(1)))
    straight = seen & (raw < 32.) & (bend < 22.) & (ankle-hip > 1.1*torso)
    out = np.zeros(len(source), bool)
    for first, end in _runs(present):
        rows = slice(first, end)
        n = end-first
        minimum = max(round(.4*fps), round(.15*n), 4)
        if (n < .6*fps or up[rows].any(1).sum() < minimum
                or fold[rows].any(1).sum() < minimum
                or straight[rows].any(1).mean() > .18
                or any(b-a >= .35*fps for a, b in _runs(straight[rows].any(1)))):
            continue
        scale = np.median(torso[rows][body[rows]])
        travel = np.ptp(np.percentile(hip[rows][body[rows]], [10, 90]))
        if (up[rows].all(1).sum() >= .5*n and fold[rows].all(1).sum() >= minimum
                or travel > 1.5*scale and split[rows].sum() >= minimum):
            out[rows] = True
    return out


def _raised_by_partner(source, visible, other, observed, present, fps):
    """Require an elevated body and a nearby raised hand, not just box overlap."""
    def torso(points, valid):
        length = points[:, 11:13, 1] - points[:, 5:7, 1]
        ok = valid[:, 11:13] & valid[:, 5:7] & (length > 5.)
        return np.where(ok, length, 0.).sum(1)/ok.sum(1).clip(1)

    scale, base = torso(source, visible), torso(other, observed)
    compare = (base > 5.) & (scale > .6*base) & (scale < 1.55*base)
    shoulder = np.where(observed[:, 5:7], other[:, 5:7, 1], np.inf).min(1)
    knee = np.where(observed[:, 13:15], other[:, 13:15, 1], np.inf).min(1)
    high = np.where(visible[:, 11:13], source[:, 11:13, 1], -np.inf).max(1)
    low = source[:, 15:17, 1].max(1)
    raised = (compare & present & visible[:, 15:17].all(1) & np.isfinite(knee)
              & (high < shoulder) & (low < knee-.25*base))
    hand = other[:, 9:11, :2]
    reach = observed[:, 9:11] & (hand[..., 1] < (shoulder+.2*base)[:, None])
    dist = np.linalg.norm(hand[:, :, None]-source[:, None, [11, 12, 15, 16], :2], axis=-1)
    close = (dist < .52*base[:, None, None]) & reach[..., None] & visible[:, None, [11, 12, 15, 16]]
    return _confirmed(raised & close.any(axis=(1, 2)), fps)


def _independent(shot, actor, rig):
    """Do not compete with explicit contact, prop, seat or retargeting solvers."""
    return (rig.get('octap_block_preset') == 'REFERENCE' and not rig.parent
            and not any(rig.get(k) for k in ('octap_walk_support', 'octap_custom_character',
                'octap_rigify_native', 'octap_seated_contact_id', 'octap_office_seated_support',
                'octap_sitting_transition', 'octap_planted_approach', 'octap_driving_interior_role'))
            and not any(shot.get(k) for k in ('contact_groups', 'detail_view', 'vehicle_view',
                'foot_contact_mode', 'fixed_support', 'mobile_support', 'acro_support', 'stack_contact',
                'floor_motion', 'lane_release', 'step_seat', 'held_props', 'hand_detail', 'grasp_segments'))
            and not any(actor.get(k) for k in ('support', 'hand_supports', 'seat_event',
                'seated_profile', 'schematic', 'complete_partial', 'continuity_subject', 'foreground_pass')))


def evidence(shot, actor, rig, data, source, raw, seen, bend, present):
    from . import previs_source_joints
    suspended = np.zeros(len(source), bool)
    lifted = np.zeros_like(suspended)
    if (data.get('motion_profile') != 'SIMPLIFIED' or not _independent(shot, actor, rig)
            or not seen.any()):
        return suspended, lifted
    size, fps = (data['width'], data['height']), data['fps']
    visible = observed_points(source, *size, confidence=.55, margin=0.)
    gravity = shot.get('gravity_orientation') or {}
    if gravity.get('reason') == 'no_visible_planted_standing_actor' or not gravity:
        suspended = _suspended(source, visible, raw, seen, bend, present, fps)
    roles = {str(row['actor']): row for row in (shot.get('stage_roles') or {}).get('actors', ())}
    def bounds(person):
        box = roles.get(str(person['id']), {}).get('box')
        return box if box and len(box) == 4 else None
    own = bounds(actor)
    for person in shot.get('actors', ()):
        if str(person['id']) == str(actor['id']) or person.get('schematic'):
            continue
        partner = bounds(person)
        if own and partner and own[1] > partner[1]:
            # Median boxes alone cannot exclude a short lift. Require an actual
            # high hip in at least one exposure before loading the other track.
            if not (visible[:, 11:13] & (source[:, 11:13, 1] < partner[1]+.3*(partner[3]-partner[1]))).any():
                continue
        other = previs_source_joints.observations(shot, person, size, fps)
        observed = observed_points(other, *size, confidence=.55, margin=0.)
        lifted |= _raised_by_partner(source, visible, other, observed, present, fps)
    return suspended, lifted


def _clearance(sample, fps):
    """Positive-only clearance envelope, bounded at an existing good support."""
    gaps = sample['gaps']
    valid = sample['present'] & np.isfinite(gaps)
    result = np.zeros(len(gaps))
    radius = max(2, round(.15*fps))
    # Reject large corrections of ambiguous standing figures. Deep interpenetration
    # of an unanchored scene is resolved separately, in the common camera frame.
    for first, end in _runs(valid & (gaps > -.15)):
        gap = gaps[first:end]
        need = np.where(gap < -.0005, .001-gap, 0.)
        if not need.any():
            continue
        # Dilate by a smooth compact kernel. No downward pull and no change
        # to a positive clearance outside the neighbourhood of penetration.
        kernel = .5+.5*np.cos(np.arange(-radius, radius+1)*np.pi/radius)
        windows = np.lib.stride_tricks.sliding_window_view(np.pad(need, radius), len(kernel))
        lift = (windows*kernel).max(1)
        feet = sample['foot_gap'][first:end]
        held = sample['support'][first:end] & (feet <= .020)
        room = np.where(held, .0199-feet, np.inf).min(1)
        result[first:end] = np.minimum(lift, np.maximum(0., room))
    return result


def _offset(scene, obj, frames, offset):
    """Sample before inserting: the existing delta may itself be interpolated."""
    from .compat import action_curves

    values = []
    for frame, dz in zip(frames, offset):
        scene.frame_set(int(frame))
        values.append(obj.delta_location.z+float(dz))
    for frame, z in zip(frames, values):
        obj.delta_location.z = z
        obj.keyframe_insert('delta_location', index=2, frame=int(frame))
    anim = obj.animation_data
    for curve in action_curves(anim.action, anim.action_slot):
        if curve.data_path == 'delta_location' and curve.array_index == 2:
            for key in curve.keyframe_points:
                if frames[0] <= key.co.x <= frames[-1]:
                    key.interpolation = 'LINEAR'


def _anchor_free(camera, shot, sample):
    from .previs_ground_camera import unresolved_translation
    from .storage import read_json
    from pathlib import Path

    return (len(shot.get('actors', ())) == 1 and shot.get('quality')
            and sample['external'][0].all() and not camera.parent and not camera.constraints
            and not camera.get('octap_depth_support_plane') and camera.animation_data
            and camera.animation_data.action and not camera.animation_data.drivers
            and not camera.animation_data.nla_tracks
            and unresolved_translation(read_json(Path(shot['quality']), {})))


def _relieve(scene, rig, sample, shift, editable):
    """Use existing two-link IK when the other shoe or a contact limits root travel."""
    from . import previs_finish_ground as ground

    keys = []
    for i in np.flatnonzero(editable & (sample['gaps']+shift < -.0005)):
        frame = int(sample['frames'][i])
        scene.frame_set(frame)
        delta = np.array([0., 0., shift[i]])
        values = []
        for side in np.flatnonzero(sample['foot_gap'][i]+shift[i] < -.0005):
            chain = sample['legs'][i, side]
            hip, knee, ankle = chain+delta
            bones = sample['bones'][4+3*side:7+3*side]
            if any(b.constraints or b.rotation_mode != 'QUATERNION' for b in bones):
                continue
            gap = sample['foot_gap'][i, side]+shift[i]
            shell = sample['shells'][i][side]
            if sample['angles'][i, side] <= 10. and not len(shell[1]):
                # A tiny residual under a nearly straight shin can have an
                # ill-conditioned two-link solution. Try the smallest rigid
                # tilt of the whole leg, preserving its knee bend exactly.
                shin = shell[0]-chain[0]
                directions = np.arange(8)*np.pi/4.
                for tilt in (.01, .02, .03, .04, .05):
                    for phi in directions:
                        turn = ground.align(np.array([0., 0., -1.]),
                            np.array([np.cos(phi)*np.sin(tilt), np.sin(phi)*np.sin(tilt), -np.cos(tilt)]))
                        points = shin @ turn.T+hip
                        if np.all(points[:, 2]-sample['floor'].at(points) >= 0.):
                            values.extend(zip(bones, ground._local_quaternions(rig, bones, (turn, turn))))
                            break
                    else:
                        continue
                    break
                continue
            goal = ankle.copy()
            for _ in range(5):
                goal[2] += .0004-gap
                shape = ground.solve_chain(hip, knee, ankle, goal, knee, goal[2])
                if shape is None:
                    break
                gap = ground._shoe_gap(shape, chain, shell, sample['floor'])
                if not np.isfinite(gap):
                    break
                if gap >= 0.:
                    turn = [ground.align(knee-hip, shape[0]-hip), ground.align(ankle-knee, shape[1]-shape[0])]
                    values.extend(zip(bones, ground._local_quaternions(rig, bones, turn)))
                    break
        if values:
            keys.append((frame, None, values))
    if keys:
        ground._insert(rig, keys, write_root=False)
    return [frame for frame, _, _ in keys]


def _resolve(context, cast, entry, data, blockout):
    from contextlib import ExitStack
    from . import previs_finish_ground as ground, previs_ground_continuity as continuity

    scene = context.scene
    camera, rig, shot, actor = entry
    if (not _independent(shot, actor, rig) or not rig.animation_data or not rig.animation_data.action
            or rig.animation_data.drivers or rig.animation_data.nla_tracks or rig.constraints
            or rig.get('octap_previs_actor_segments') or camera.get('octap_walk_rate')):
        return None
    base = ground._collect(context, *entry, data, blockout)
    if (not base or base['floor'].source != 'evaluated_ground_mesh'
            or base['constructed'].any() or not base['present'].any()):
        return None

    def measure():
        return ground._collect(context, *entry, data, blockout, source=base['source'],
                               floor=base['floor'], external=base['external'])

    sample, changes = continuity.bridge(context, cast, entry, data, base, measure)
    gaps = sample['gaps']
    row = dict(shot=str(shot['id']), actor=str(actor['id']), transitions=changes)
    shared = _anchor_free(camera, shot, sample)

    def with_surface(current, record):
        if shared:
            from . import previs_vertical_support
            surface = previs_vertical_support.install(context, entry, data, current)
            if surface:
                return dict(record or row, vertical_support=surface)
        return record

    if not np.any(gaps < -.0005):
        return with_surface(sample, row if changes else None)
    if shared:
        # A constant change of origin preserves every camera-space position
        # and relative root velocity. Never apply it to a standing partner.
        dz = .002-float(np.nanmin(gaps))
        shift = np.full(len(gaps), dz) if dz <= ground.ROOT_LIMIT else np.zeros(len(gaps))
    else:
        shift = _clearance(sample, data['fps'])
    from .previs_finish_ground_smoothing import _hinge_failures

    editable = np.isfinite(gaps) & (gaps > -.15)
    if not shared and np.any(editable & (gaps+shift < -.0005)):
        prior = _hinge_failures(scene, entry, data['fps'])
    else:
        prior = None
    frames = sample['frames']
    if not shift.any() and (shared or prior is None):
        return row if changes else None
    for attempt in range(2):
        with ExitStack() as stack:
            actions = stack.enter_context(ground._GroundActionTrials(scene, rig, sample['bones'][4:]))
            trial = actions.copy(actions.original)
            actions.bind(trial)
            _offset(scene, rig, frames, shift)
            if shared:
                cam_actions = stack.enter_context(ground._GroundActionTrials(scene, camera, ()))
                cam_trial = cam_actions.copy(cam_actions.original)
                cam_actions.bind(cam_trial)
                _offset(scene, camera, frames, shift)
            ik = [] if shared else _relieve(scene, rig, sample, shift, editable)
            result = measure()
            valid = np.isfinite(gaps)
            changed = (shift > 1.e-6) | np.isin(frames, ik)
            old = sample['errors']
            delta = (result['errors']-old)[np.isfinite(old)]
            check = dict(sample, present=changed)
            if (not np.isfinite(result['gaps'][valid]).all()
                    or np.any(result['gaps'][valid] < np.minimum(0., gaps[valid])-1.e-5)
                    or not np.any((gaps < -.0005) & (result['gaps'] >= -.0005))
                    or not np.isfinite(delta).all()
                    or delta.max(initial=0.) > (.01 if shared else .02*data['height'])
                    or ground._added_root_spikes(sample, result).any()
                    or ground._regressed_support(sample, sample, result).any()
                    or ik and not _hinge_failures(scene, entry, data['fps']) <= prior):
                break
            conflict = ground._contact_regression(context, cast, data, shot, check,
                                                  actions.original, trial, actions.bind)
            if conflict.any():
                if shared or attempt:
                    break
                # The torso or arms already touch a partner. Keep those parts
                # at the original elevation and try a local leg correction.
                shift[conflict] = 0.
                if prior is None:
                    actions.bind(actions.original)
                    prior = _hinge_failures(scene, entry, data['fps'])
                continue
            if shared:
                cam_actions.commit(cam_trial)
            actions.commit(trial)
            report = dict(row, camera_coupled=bool(shared), peak_m=float(shift.max()), leg_frames=len(ik),
                          before_mm=float(1000*np.nanmin(gaps)), after_mm=float(1000*np.nanmin(result['gaps'])),
                          adjusted=ground._runs(frames, changed))
            return with_surface(result, report)
    return row if changes else None


def finish(context, measured_cast, data, blockout):
    """Recheck the actual visible mesh after late contact and framing passes."""
    from . import previs_acceptance

    scene = context.scene
    prior, subframe, camera = scene.frame_current, scene.frame_subframe, scene.camera
    rows = []
    try:
        # A merge may have removed or replaced some of the original rigs.
        current = previs_acceptance.current_cast(scene, data)
        live = {entry[1] for entry in current}
        for entry in measured_cast:
            if entry[1] not in live:
                continue
            cast = [other for other in current if other[2]['id'] == entry[2]['id']]
            row = _resolve(context, cast, entry, data, blockout)
            if row:
                rows.append(row)
        from . import previs_ground_reframe
        rows.extend(previs_ground_reframe.finish(context,current,data,blockout))
    finally:
        scene.frame_set(prior, subframe=subframe)
        scene.camera = camera
    return rows
