"""Repair native camera motion relative to its composed source-exposure camera."""

import numpy as np

from .previs_assembly_motion import _rotvec, lowpass


def source_clock_samples(baseline, focal, shot):
    """Evaluate the composed reference on the same verified source hold clock."""
    held = sorted({i for i in (shot.get('repeated_exposures') or ())
                   if type(i) is int and 0 < i < len(baseline)})
    if not held:
        return baseline, focal
    baseline, focal = baseline.copy(), focal.copy()
    for i in held:
        baseline[i], focal[i] = baseline[i-1], focal[i-1]
    return baseline, focal


def _exp(rotvec):
    x, y, z = rotvec.T
    zero = np.zeros_like(x)
    cross = np.stack((zero, -z, y, z, zero, -x, -y, x, zero), axis=1).reshape(-1, 3, 3)
    angle = np.linalg.norm(rotvec, axis=1)
    return (np.eye(3) + np.sinc(angle/np.pi)[:, None, None]*cross
            + (.5*np.sinc(angle/(2*np.pi))**2)[:, None, None]*(cross@cross))


def smoothed_camera(baseline, actual, base_focal, focal, flagged, radius, shot):
    """Keep the source trajectory and low-pass only the native correction in each failed channel."""
    gauge = actual[0, :3, :3] @ baseline[0, :3, :3].T
    rotations = gauge @ baseline[:, :3, :3]
    positions = baseline[:, :3, 3] @ gauge.T
    target, target_focal = actual.copy(), focal.copy()
    if 'rotation_deg' in flagged:
        change = actual[:, :3, :3] @ rotations.swapaxes(1, 2)
        target[:, :3, :3] = _exp(lowpass(_rotvec(change), radius)) @ rotations
    if 'translation_m' in flagged:
        target[:, :3, 3] = positions + lowpass(actual[:, :3, 3]-positions, radius)
    if 'focal_percent' in flagged:
        target_focal = base_focal * np.exp(lowpass(np.log(focal/base_focal), radius))
    return source_clock_samples(target, target_focal, shot)


def _baseline(shot, count, fps):
    with np.load(shot['camera'], allow_pickle=False) as source:
        camera = source['camera_to_world']
        stamps = source['timestamps_s']
        focal = (source['intrinsics_frames'][:, 0, 0] if 'intrinsics_frames' in source
                 else np.full(count, source['intrinsics'][0, 0]))
    if (camera.shape != (count,4,4) or focal.shape != (count,) or stamps.shape != (count,)
            or not np.isfinite(camera).all() or not np.isfinite(focal).all() or (focal <= 0).any()
            or not np.allclose(stamps-stamps[0], np.arange(count)/fps, rtol=0., atol=.25/fps)):
        raise ValueError('camera_exposures_unmatched')
    return source_clock_samples(camera, focal, shot)


def _capture(scene, camera, frames, cast=()):
    from .previs_finish_jitter import _WITNESSES

    world, focal, local, intrinsics = [], [], [], []
    points = np.full((len(cast),len(frames),17,3), np.nan)
    for i, frame in enumerate(frames):
        scene.frame_set(int(frame))
        if scene.camera != camera:
            raise ValueError('evaluated_active_camera_differs')
        transform = camera.matrix_world.to_quaternion().to_matrix().to_4x4()
        transform.translation = camera.matrix_world.translation
        world.append(np.asarray(transform))
        focal.append(camera.data.lens)
        local.append(tuple(camera.location))
        corners = np.asarray(camera.data.view_frame(scene=scene))
        xy = corners[:, :2]/-corners[:, 2, None]
        lo, hi = xy.min(0), xy.max(0)
        dx, dy = hi-lo
        intrinsics.append((1./dx, 1./dy, -lo[0]/dx, hi[1]/dy))
        for j, (_, rig, _, _) in enumerate(cast):
            if rig.hide_render:
                continue
            for key, (name, _) in _WITNESSES.items():
                bone = rig.pose.bones.get(name)
                if bone is not None:
                    points[j,i,key] = rig.matrix_world@bone.head
    return tuple(map(np.asarray, (world, focal, local, intrinsics))), points


def _source_windows(world_points, evidence, matrix, intrinsics, size, fps):
    """Match the assembly guard's confidence, four-joint and one-second rules."""
    target = np.asarray(evidence)
    old = _project(world_points, matrix, intrinsics, size)
    trusted = (np.isfinite(old).all(-1) & np.isfinite(target).all(-1) & (target[..., 2] >= .65)
               & (target[..., :2] >= 0).all(-1) & (target[..., :2] < size).all(-1))
    error = np.linalg.norm(old-target[..., :2], axis=-1)
    seconds = np.floor(np.arange(len(matrix))/fps).astype(int)
    for second in np.unique(seconds):
        start, end = np.searchsorted(seconds, (second, second+1))
        window = slice(start,end)
        for j, per_rig in enumerate(trusted):
            eligible = per_rig[window]
            if eligible.any(axis=0).sum() >= 4:
                yield j, int(second), window, eligible, float(np.median(error[j,window][eligible]))


def _project(points, matrix, intrinsics, size):
    relative = points-matrix[None, :, None, :3, 3]
    rays = np.einsum('tji,atpj->atpi', matrix[:, :3, :3], relative)
    z = np.where(rays[..., 2] < -.001, -rays[..., 2], np.nan)
    mapped = rays[..., :2]/z[..., None]*[1.,-1.]
    return (intrinsics[None, :, None, :2]*mapped + intrinsics[None, :, None, 2:])*size


def _projection_budget(windows, points, observed, output, intrinsics, size):
    screen = _project(points, output, intrinsics, size)
    errors = np.linalg.norm(screen-observed[..., :2], axis=-1)
    failures, maximum = [], 0.
    for actor, second, rows, eligible, previous in windows:
        revised = errors[actor,rows][eligible]
        excess = float(np.median(revised)-previous) if np.isfinite(revised).all() else None
        if excess is None or excess > .01*size[1]:
            failures.append(dict(actor=actor, second=second, deterioration_px=excess))
        if excess is not None:
            maximum = max(excess, maximum)
    return maximum, failures


def _reversal_budget(source, before, after, frames, fps, height):
    from .previs_temporal_review import reversals

    limit = max(1.5, .005*height)
    rejected = []
    for actor, (joints, prior, new) in enumerate(zip(source, before, after)):
        original = np.nan_to_num(reversals(joints, prior-joints, fps, frames))
        revised = np.nan_to_num(reversals(joints, new-joints, fps, frames))
        regressed = (revised > limit) & ((original <= limit) | (revised > original + .25))
        for row in np.flatnonzero(regressed.any(axis=1)):
            rejected.append(dict(actor=actor, frame=int(frames[row]), joints=np.flatnonzero(regressed[row]).tolist()))
    return rejected


def _candidate_curves(owner, proposals, frames):
    """Copy just the native Action. Reuse the original exposure key times and tangents."""
    from .compat import action_curves

    ad = owner.animation_data
    if not ad or not ad.action or not ad.action_slot or ad.drivers or any(not t.mute for t in ad.nla_tracks):
        raise ValueError('unsupported_camera_action')
    original, slot = ad.action, ad.action_slot
    slot_index = list(original.slots).index(slot)
    copy = original.copy()
    try:
        candidate = {}
        for curve in action_curves(copy, copy.slots[slot_index], require_slot=True):
            channel = curve.data_path, curve.array_index
            if channel not in proposals:
                continue
            if channel in candidate or curve.modifiers or curve.mute or curve.lock:
                raise ValueError('unsupported_camera_curve')
            candidate[channel] = curve
        if candidate.keys() != proposals.keys():
            raise ValueError('missing_native_camera_channels')
        for channel, curve in candidate.items():
            keys = {round(p.co.x): p for p in curve.keyframe_points if abs(p.co.x-round(p.co.x)) < .001}
            if any(f not in keys for f in frames):
                raise ValueError('native_camera_keys_do_not_match_source_exposures')
            for frame, value in zip(frames, proposals[channel]):
                key = keys[frame]
                shift = float(value)-key.co.y
                if abs(shift) <= 1.e-7:
                    continue
                key.co.y += shift
                key.handle_left.y += shift
                key.handle_right.y += shift
            curve.update()
        copy.update_tag()
        ad.action = copy
        ad.action_slot = copy.slots[slot_index]
    except BaseException:
        _restore(owner, original, copy, slot_index)
        raise
    return owner, original, copy, slot_index


def _restore(owner, original, candidate, slot_index):
    import bpy

    owner.animation_data.action = original
    owner.animation_data.action_slot = original.slots[slot_index]
    candidate.use_fake_user = False
    if not candidate.users:
        bpy.data.actions.remove(candidate)


def _apply_candidate(camera, frames, actual, position, target, lens, target_lens, flagged, transactions):
    from mathutils import Matrix

    proposed = {}
    if 'translation_m' in flagged:
        local = position + target[:, :3, 3]-actual[:, :3, 3]
        proposed.update({('location',k): local[:,k] for k in range(3)
                         if np.max(np.abs(local[:,k]-position[:,k])) > 1.e-6})
    if 'rotation_deg' in flagged:
        quaternions = []
        for rotation in target[:, :3, :3]:
            q = Matrix(rotation.tolist()).to_quaternion()
            if quaternions:
                q.make_compatible(quaternions[-1])
            quaternions.append(q)
        # Keep key signs on the original interpolation sheet at the cut start.
        first_key = np.asarray(camera.rotation_quaternion)
        q_array = np.asarray(quaternions)
        if q_array[0] @ first_key < 0:
            q_array = -q_array
        proposed.update({('rotation_quaternion',k): q_array[:,k] for k in range(4)})
    if proposed:
        transactions.append(_candidate_curves(camera, proposed, frames))
    if 'focal_percent' in flagged and np.max(np.abs(lens-target_lens)) > 1.e-6:
        transactions.append(_candidate_curves(camera.data, {('lens',0): target_lens}, frames))


def _shot(context, camera, cast, shot, data):
    from .previs_acceptance import _camera_comparison
    from .previs_source_joints import observations

    result = dict(shot=str(shot['id']))
    frames = np.arange(shot['first']+1, shot['end']+1)
    size = np.asarray([data['width'],data['height']])
    fps = data['fps']
    scene = context.scene
    if (len(frames) < 5 or not shot.get('camera') or camera.parent or camera.constraints
            or camera.rotation_mode != 'QUATERNION' or camera.data.type != 'PERSP'
            or camera.data.sensor_fit != 'HORIZONTAL' or camera.data.users != 1 or not np.isfinite(fps) or fps <= 0):
        return dict(result, state='not_applicable')
    try:
        baseline, base_focal = _baseline(shot,len(frames),fps)
        (actual,lens,location,intrinsics), _ = _capture(scene,camera,frames)
    except (OSError,ValueError,IndexError,KeyError) as error:
        return dict(result,state='unmeasurable',reason=str(error))
    factor = scene.render.resolution_x/camera.data.sensor_width
    focal = lens*factor
    if not np.isfinite(focal).all() or (focal <= 0).any():
        return dict(result,state='unmeasurable',reason='invalid_native_camera_focal')
    _, before = _camera_comparison(baseline, actual, base_focal, focal, int(frames[0]), size[1])
    if not before:
        return dict(result, state='clear', failures=[])
    result.update(before=before, failures=before, attempts=[])
    if not cast:
        return dict(result,state='unchanged',reason='missing_source_joint_evidence')
    evidence = np.asarray([observations(shot,actor,size,fps) for _,_,_,actor in cast])
    _, points = _capture(scene,camera,frames,cast)
    windows = list(_source_windows(points,evidence,actual,intrinsics,size,fps))
    if not windows:
        return dict(result,state='unchanged',reason='missing_source_joint_evidence')
    source = evidence[..., :2].copy()
    source[(evidence[..., 2] < .65) | (source < 0).any(-1) | (source >= size).any(-1)] = np.nan
    prior_screen = _project(points,actual,intrinsics,size)
    names = {entry['channel'] for entry in before}
    result['checked_actor_seconds'] = len(windows)
    for radius in sorted({max(1,round(seconds*fps)) for seconds in (.067,.12,.20,.33,.5)}):
        target,new_focal = smoothed_camera(baseline,actual,base_focal,focal,names,radius,shot)
        _, failures = _camera_comparison(baseline,target,base_focal,new_focal,int(frames[0]),size[1])
        attempt = dict(radius_exposures=radius, remaining=failures)
        result['attempts'].append(attempt)
        proposed_intrinsics = intrinsics.copy()
        proposed_intrinsics[:, :2] *= (new_focal/focal)[:,None]
        maximum, rejected = _projection_budget(windows,points,evidence,target,proposed_intrinsics,size)
        new_screen = _project(points,target,proposed_intrinsics,size)
        reversals = _reversal_budget(source,prior_screen,new_screen,frames,fps,size[1])
        attempt.update(max_projection_deterioration_px=maximum, projection_rollbacks=rejected,
                       new_screen_reversals=reversals)
        if failures or rejected or reversals:
            continue
        transactions = []
        adopted = False
        try:
            scene.frame_set(int(frames[0]))
            _apply_candidate(camera,frames,actual,location,target,lens,new_focal/factor,names,transactions)
            (native,new_lens,_,new_intrinsics), _ = _capture(scene,camera,frames)
            metrics,remaining = _camera_comparison(baseline,native,base_focal,new_lens*factor,int(frames[0]),size[1])
            maximum,rejected = _projection_budget(windows,points,evidence,native,new_intrinsics,size)
            new_screen = _project(points,native,new_intrinsics,size)
            reversals = _reversal_budget(source,prior_screen,new_screen,frames,fps,size[1])
            attempt.update(native_remaining=remaining, native_max_projection_deterioration_px=maximum,
                           native_projection_rollbacks=rejected, native_new_screen_reversals=reversals)
            center_preserved = np.allclose(intrinsics[:,2:], new_intrinsics[:,2:], rtol=0., atol=1.e-6)
            matches = (np.allclose(native, target, rtol=0., atol=1.e-5)
                       and np.allclose(new_lens*factor, new_focal, rtol=1.e-6, atol=1.e-6))
            if not remaining and not rejected and not reversals and transactions and center_preserved and matches:
                # Preserve the old native action as a rollback copy and retain the slot index.
                restore_actions = []
                for owner,original,_,index in transactions:
                    original.use_fake_user = True
                    restore_actions.append(dict(owner='camera' if owner==camera else 'lens',action=original.name,slot=index))
                adopted = True
                return dict(result,state='applied',failures=[],metrics=metrics,rollback_actions=restore_actions)
            if not center_preserved:
                attempt['reason'] = 'lens_center_changed'
            elif not matches:
                attempt['reason'] = 'native_motion_differs_from_camera_candidate'
        except (ValueError,RuntimeError) as error:
            attempt['reason'] = str(error)
        finally:
            if not adopted:
                for entry in reversed(transactions):
                    _restore(*entry)
    return dict(result,state='unchanged',reason='no_camera_candidate_passed')


def finish(context, cast, data):
    """Apply an exposure-preserving repair to eligible generated cameras, shot by shot."""
    scene = context.scene
    saved = scene.frame_current, scene.frame_subframe, scene.camera
    result = []
    cameras = {m.frame: m.camera for m in scene.timeline_markers if m.camera}
    try:
        for shot in data['shots']:
            if any(group.get('construction_ranges') for group in shot.get('contact_groups', ())):
                result.append(dict(shot=str(shot['id']), state='contact_camera_owned'))
                continue
            camera = cameras.get(int(shot['first'])+1)
            if camera is None:
                continue
            rows = [row for row in cast if row[0]==camera and str(row[2]['id'])==str(shot['id'])]
            if not rows:
                continue
            result.append(_shot(context,camera,rows,shot,data))
    finally:
        scene.frame_set(saved[0],subframe=saved[1])
        if scene.camera != saved[2]:
            scene.camera = saved[2]
    return result
