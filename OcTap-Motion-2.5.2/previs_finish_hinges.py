"""Validate and repair the flexion direction of generated FK limbs."""

import numpy as np

from .previs_assembly_motion import contiguous, jitter, lowpass, source_rapid

_CHAINS = (
    ('left_thigh', 'left_shin', 'left_foot', -1.),
    ('right_thigh', 'right_shin', 'right_foot', -1.),
    ('left_upper_arm', 'left_forearm', 'left_hand', 1.),
    ('right_upper_arm', 'right_forearm', 'right_hand', 1.),
)


def _unit(value):
    return value / np.maximum(np.linalg.norm(value, axis=-1, keepdims=True), 1.e-8)


def _normal_plane(value, axis):
    return value - (value * axis).sum(axis=-1, keepdims=True) * axis


def readings(points, forward, flex_sign, *, frames=None):
    """Use the upper segment's local forward axis as the anatomical witness."""
    upper, lower = (np.diff(points, axis=1)).transpose(1, 0, 2)
    axis, direction = _unit(upper), _unit(lower)
    forward = _unit(_normal_plane(forward, axis))
    angle = np.degrees(np.arccos((axis * direction).sum(-1).clip(-1., 1.)))
    swing = (direction * forward).sum(-1) * flex_sign
    lateral = (direction * np.cross(axis, forward)).sum(-1)
    measurable = (np.linalg.norm(upper, axis=1) > .01) & (np.linalg.norm(lower, axis=1) > .01)
    # Rest calibration and sampled bone roll have finite precision. Require
    # a 10-degree witnessed bend before classifying its plane.
    wrong = measurable & ((angle > 150.) | ((angle > 10.) & ((swing < -.03) |
                                                            (abs(lateral) > .86))))
    plane = _unit(_normal_plane(direction, axis))
    flips = ((plane[:-1] * plane[1:]).sum(-1) < -.5) & (angle[:-1] > 12.) & (angle[1:] > 12.)
    # Hidden samples are absent from both collection paths. Only compare
    # neighbouring exposures, but keep all per-pose tests on re-entry.
    if frames is not None:
        flips &= np.diff(frames) == 1
    wrong[1:] |= flips & (swing[1:] < .15)
    return angle, wrong


def _rest_direction(rig, bone, mapping):
    from mathutils import Vector
    bones = rig.data.bones
    side = bones[mapping['right_thigh']].head_local - bones[mapping['left_thigh']].head_local
    front = Vector((0., 0., 1.)).cross(side).normalized()
    return bone.bone.matrix_local.to_3x3().inverted() @ front


def _candidate(points, forward, flex_sign, bad, fps, *, default_only=False):
    """Borrow a bend plane from neighbouring good poses, retaining the endpoint."""
    from .previs_limb_ground import solve_chain
    from .previs_block_motion import align

    start, middle, end = points.transpose(1, 0, 2)
    axis = _unit(end - start)
    normal = _unit(_normal_plane(middle - start, axis))
    fallback = _unit(_normal_plane(-flex_sign * forward, axis))
    orthogonal = np.cross(axis, fallback)
    polar = np.arctan2((normal*orthogonal).sum(1), (normal*fallback).sum(1))
    trusted = np.flatnonzero(~bad & (np.linalg.norm(normal, axis=1) > .9))
    ticks = np.arange(len(points))
    radius = max(1, int(np.ceil(.125*fps)))
    held = np.zeros(len(points))
    if len(trusted) and not default_only:
        travel = np.min(np.abs(ticks[:, None]-trusted), axis=1)
        held = np.where(travel <= .25*fps, np.interp(ticks, trusted, polar[trusted]), 0.)
    held = lowpass(held.clip(-np.pi/3, np.pi/3), radius)
    influence = lowpass(bad.astype(float), radius)
    influence[bad] = 1.
    # Keep the real approach to the bend, including the limb endpoint.
    # Interpolate the pole around the limb axis rather than averaging two
    # opposite axes, which can vanish and flip on the next exposure.
    difference = (held-polar+np.pi) % (2*np.pi)-np.pi
    blended = polar+influence*difference
    corrected = fallback*np.cos(blended[:, None])+orthogonal*np.sin(blended[:, None])
    corrections = {}
    for i in np.flatnonzero(influence > .01):
        direction = corrected[i] if np.linalg.norm(corrected[i]) > .9 else fallback[i]
        if np.linalg.norm(direction) < .9:
            continue
        solution = solve_chain(start[i], middle[i], end[i], end[i], start[i] + direction, -np.inf)
        if solution is None:
            continue
        new_middle, new_end = solution
        # Do not reach outside the source endpoint to make a claim about pose quality.
        if np.linalg.norm(new_end - end[i]) > .002:
            continue
        corrections[i] = (align(middle[i]-start[i], new_middle-start[i]),
                          align(end[i]-middle[i], end[i]-new_middle))
    return corrections


def _collect(scene, rig, bones, mapping, a, b):
    forward = _rest_direction(rig, bones[0], mapping)
    frames, points, axes = [], [], []
    for frame in range(a, b + 1):
        scene.frame_set(frame)
        if rig.hide_render:
            continue
        world = rig.matrix_world
        frames.append(frame)
        points.append([tuple(world @ bone.head) for bone in bones])
        axes.append(tuple((world @ bones[0].matrix).to_3x3() @ forward))
    return np.asarray(frames, int), np.asarray(points), np.asarray(axes)


def _read_only_batch(scene, cast):
    """Sample pure generated FK once per exposure in the isolated background worker."""
    try:
        import bpy
    except ImportError:
        return
    if (not bpy.app.background or not isinstance(cast,(tuple,list)) or not cast
            or scene.rigidbody_world is not None):
        return
    # External callbacks can make a second frame_set observable. The worker's
    # own display callbacks only maintain UI state and never pose a bone.
    from . import previs_bone_display, previs_widgets, shot_timeline, target_sync
    allowed = (previs_bone_display._mode_changed, previs_widgets._sync_frame,
               previs_widgets._sync_updated, shot_timeline._show_active_shot_camera,
               target_sync._depsgraph_changed)
    for name in ('frame_change_pre','frame_change_post','depsgraph_update_pre','depsgraph_update_post'):
        if any(callback not in allowed for callback in getattr(bpy.app.handlers,name)):
            return
    mapping = {name:name for chain in _CHAINS for name in chain[:3]}
    spans = {}
    records = {}
    for index,(_,rig,shot,_) in enumerate(cast):
        animation = rig.animation_data
        if (rig.type!='ARMATURE' or rig.mode!='OBJECT' or rig.parent or rig.library or rig.constraints
                or rig.get('octap_block_preset')!='REFERENCE' or rig.get('octap_previs_character_family')!='BLOCK'
                or rig.get('octap_custom_character') or rig.get('octap_rigify_native')
                or rig.data.library or rig.data.animation_data or rig.rigid_body
                or not animation or not animation.action or animation.drivers or animation.nla_tracks
                or any(bone.constraints for bone in rig.pose.bones)
                or any(name not in rig.pose.bones for name in mapping)):
            return
        span = int(shot['first'])+1,int(shot['end'])
        limbs = []
        for *names,sign in _CHAINS:
            bones = [rig.pose.bones[name] for name in names]
            forward = _rest_direction(rig,bones[0],mapping)
            capture = ([],[],[])
            records[index,names[0]] = capture
            limbs.append((bones,forward,capture))
        spans.setdefault(span,[]).append((rig,limbs))
    for (first,last),actors in spans.items():
        for frame in range(first,last+1):
            scene.frame_set(frame)
            for rig,limbs in actors:
                if rig.hide_render:
                    continue
                world = rig.matrix_world
                for bones,forward,(frames,points,axes) in limbs:
                    frames.append(frame)
                    points.append([tuple(world @ bone.head) for bone in bones])
                    axes.append(tuple((world @ bones[0].matrix).to_3x3() @ forward))
    return records


def _runs(frames):
    return [[int(run[0]), int(run[-1])] for run in np.split(frames, np.flatnonzero(np.diff(frames) > 1)+1)
            if len(run)]



def _arm_shake(scene, rig, bones, frames, points, rapid):
    rotations = []
    for frame in frames:
        scene.frame_set(int(frame))
        rotations.append([(rig.matrix_world @ bone.matrix).to_quaternion().to_matrix() for bone in bones[:2]])
    return jitter(np.asarray(rotations), points[:, 0], frames, rapid)[0]


def _smooth_bend_offset(previous, corrected, forward, frames, radius):
    """Smooth the added elbow pole around the shoulder-wrist axis."""
    start, middle, end = corrected.transpose(1, 0, 2)
    axis = _unit(end - start)
    reference = _unit(_normal_plane(forward, axis))
    tangent = np.cross(axis, reference)
    centre = start + ((middle - start) * axis).sum(1)[:, None] * axis
    reach = np.linalg.norm(middle - centre, axis=1)

    def polar(vector):
        return np.arctan2((vector * tangent).sum(1), (vector * reference).sum(1))

    incoming = polar(previous[:, 1] - previous[:, 0])
    repaired = polar(middle - centre)
    correction = (repaired - incoming + np.pi) % (2 * np.pi) - np.pi
    target = repaired.copy()
    for rows in contiguous(frames):
        if len(rows) >= 3:
            delta = np.unwrap(correction[rows])
            target[rows] += lowpass(delta, radius) - delta
    stable = (np.linalg.norm(reference, axis=1) > .99) & (np.linalg.norm(axis, axis=1) > .99)
    direction = np.cos(target)[:, None] * reference + np.sin(target)[:, None] * tangent
    return np.where(stable[:, None], centre + reach[:, None] * direction, middle)


def _refine_arm(scene, data, cast, actor_row, bones, mapping, frames, previous, repaired, forward, bad, prior_shake, rapid):
    import bpy
    from . import previs_finish_collision as collision
    from .previs_block_motion import align
    from .previs_pose_constraints import _restore, _save_curve_samples
    from .previs_sole_guard import _local_quaternions

    _, rig, shot, _ = actor_row
    measured = _arm_shake(scene, rig, bones, frames, repaired, rapid)
    # A minor angular change is part of correcting the bend itself.
    if not np.any(measured > prior_shake + .1):
        return None
    first, last = int(shot['first']) + 1, int(shot['end'])
    cut = str(shot['id'])
    windows = {(cut, rig.name): set(map(int, frames))}
    errors = collision._source_errors(scene, (actor_row,), windows, data)
    if not errors:
        return None
    start, middle, end = repaired.transpose(1, 0, 2)
    radius = max(1, int(np.ceil(.125 * data['fps'])))
    affected = {cut: {int(frame) + offset for frame in frames for offset in (-1, 0, 1)
                      if first <= int(frame) + offset <= last}}
    original_contacts = None
    for width in (radius, radius + max(1, radius // 2)):
        target = _smooth_bend_offset(previous, repaired, forward, frames, width)
        edits = {bone.name: {} for bone in bones}
        for index in np.flatnonzero(np.linalg.norm(target - middle, axis=1) > 1.e-6):
            frame = int(frames[index])
            scene.frame_set(frame)
            transforms = (align(middle[index] - start[index], target[index] - start[index]),
                          align(end[index] - middle[index], end[index] - target[index]))
            for bone, quat in zip(bones, _local_quaternions(rig, bones, transforms)):
                edits[bone.name][frame] = (tuple(bone.rotation_quaternion), tuple(quat))
        if not any(edits.values()):
            continue
        original, candidate, slot = _save_curve_samples(rig, edits)
        accepted = False
        try:
            seen, revised, axis = _collect(scene, rig, bones, mapping, first, last)
            if not np.array_equal(seen, frames):
                continue
            angles, invalid = readings(revised, axis, 1., frames=seen)
            if np.any(invalid & ~bad) or np.linalg.norm(revised[:, -1] - end, axis=-1).max() >= .003:
                continue
            shake = _arm_shake(scene, rig, bones, frames, revised, rapid)
            if np.any(shake > measured + 1.e-5) or measured.sum() - shake.sum() <= .1:
                continue
            revised_errors = collision._source_errors(scene, (actor_row,), windows, data)
            if (not collision._projection_passes(errors, revised_errors, data['height'], data['fps'])
                    or any(revised_errors.get(key, np.inf) > value + .01 * data['height']
                           for key, value in errors.items())):
                continue
            if original_contacts is None:
                rig.animation_data.action = original
                rig.animation_data.action_slot = original.slots[slot]
                original_contacts = collision.scan(bpy.context, cast, data, frames_by_shot=affected)
                rig.animation_data.action = candidate
                rig.animation_data.action_slot = candidate.slots[slot]
            checked = collision.scan(bpy.context, cast, data, frames_by_shot=affected)
            prior = collision._contacts_at(original_contacts, affected)
            current = collision._contacts_at(checked, affected)
            if (not current.keys() <= prior.keys() or any(depth > prior[key] + .001 for key, depth in current.items())
                    or not collision._missing_at(checked, affected) <= collision._missing_at(original_contacts, affected)):
                continue
            accepted = True
            return revised, axis, angles, invalid, dict(window=width,
                                                       before_deg_per_frame=measured.tolist(),
                                                       after_deg_per_frame=shake.tolist())
        finally:
            if not accepted:
                _restore(rig, original, candidate, slot)
    return None



def _unfold_free_knee(chain, angle, opposite_ankle, *, target=147.):
    """Open a tightly compressed swing leg without changing its thigh or support."""
    from .previs_deck_contact import _rotate
    hip,knee,ankle=chain
    if angle<=150. or ankle[2]-opposite_ankle[2]<.16:
        return None
    if not np.isfinite(chain).all() or not np.isfinite(opposite_ankle).all():
        return None
    calf=ankle-knee
    turn=_rotate(calf,knee-hip,np.radians(angle-target))
    delta=turn@calf-calf
    # The endpoint constraint still holds for all planted feet. Only allow
    # a small swing correction and never move below the supporting ankle.
    if np.linalg.norm(delta)>.08 or ankle[2]+delta[2]-opposite_ankle[2]<.13:
        return None
    return (np.eye(3),turn),ankle+delta


def _free_knee_mask(before, grounded):
    """Only witnessed, unowned swing legs over a measured opposite support."""
    editable = (grounded['ground_editable'] & ~grounded['constructed']
                & ~grounded['posture_exempt'] & grounded['present'])
    return (editable[:, None] & (grounded['angles'] > 150.) & before['evidence_bend']
            & ~before['support'] & ~grounded['support'] & grounded['support'][:, ::-1]
            & np.isfinite(grounded['foot_gap']) & (grounded['foot_gap'] > .13))


def release_swing_knees(context, cast, data, shot, rig, before, action, grounded, actions, sample, details):
    """A pelvis correction under a held swing ankle can close an already valid knee."""
    from bpy_extras.object_utils import world_to_camera_view
    from mathutils import Vector
    from . import previs_finish_ground as ground
    from .previs_sole_guard import _local_quaternions

    if rig.get('octap_block_preset') != 'REFERENCE' or not np.any(grounded['angles'] > 150.):
        return action, grounded
    mask = _free_knee_mask(before, grounded)
    if not mask.any():
        return action, grounded

    scene = context.scene
    camera = next((cam for cam, obj, _, _ in cast if obj == rig), None)
    if camera is None:
        return action, grounded
    size = np.array((data['width'], data['height']))
    actions.bind(action)
    expected = grounded['legs'].copy()
    keys, edits = [], []
    for i, side in np.argwhere(mask):
        bones = grounded['bones'][4+3*side:7+3*side]
        if any(b.constraints or b.rotation_mode != 'QUATERNION' for b in bones):
            continue
        chain = grounded['legs'][i, side]
        frame = int(grounded['frames'][i])
        scene.frame_set(frame)
        # Back off the safety margin if the full opening would shift a witnessed
        # ankle too far on screen. Never cross the existing anatomical limit.
        witness = grounded['source'][0][i, 15+side, :2]
        limit = grounded['errors'][i, 6+3*side] + .01 * data['height']
        for margin in (3., 1.5, .75):
            target = _unfold_free_knee(chain, grounded['angles'][i, side],
                                       grounded['legs'][i, 1-side, 2], target=150.-margin)
            if target is not None:
                p = world_to_camera_view(scene, camera, Vector(target[1]))
                if p.z > 0. and np.linalg.norm(np.array((p.x, 1.-p.y))*size - witness) <= limit:
                    break
        else:
            continue
        pose, expected[i, side, 2] = target
        # Preserve the thigh curve exactly and counter-rotate the foot in local space.
        values = list(zip(bones, _local_quaternions(rig, bones, pose)))[1:]
        keys.append((frame, None, values))
        edits.append((i, side))
    if not edits:
        return action, grounded

    trial = actions.copy(action)
    accepted = False
    try:
        actions.bind(trial)
        ground._insert(rig, keys, write_root=False)
        result = sample()
        rows, sides = np.asarray(edits).T
        visible = grounded['present']
        columns = 6 + 3*sides
        old, new = grounded['errors'][rows, columns], result['errors'][rows, columns]
        if (not np.array_equal(visible, result['present'])
                or not np.allclose(result['legs'][visible], expected[visible], rtol=0., atol=1.e-5)
                or not np.all(np.isfinite(new) & (new <= old + .01 * data['height']))
                or not ground._preserves_ground_samples(before, grounded, result)
                or np.any(ground._leg_shake(result) > ground._leg_shake(grounded) + 1.e-5)):
            return action, grounded
        mapping = {name: name for names in _CHAINS[:2] for name in names[:3]}
        for side in np.unique(sides):
            upper = grounded['bones'][4+3*side]
            axis = np.asarray(_rest_direction(rig, upper, mapping))
            forward = grounded['leg_rotations'][visible, 3*side] @ axis
            frames = grounded['frames'][visible]
            _, prior = readings(grounded['legs'][visible, side], forward, -1., frames=frames)
            _, current = readings(result['legs'][visible, side], forward, -1., frames=frames)
            if np.any(current & ~prior) or current.sum() >= prior.sum():
                return action, grounded
        affected = np.zeros(len(visible), dtype=bool)
        affected[rows] = True
        if ground._contact_regression(context, cast, data, shot, dict(grounded, present=affected),
                                      action, trial, actions.bind).any():
            return action, grounded
        details['swing_knee_release'] = [
            dict(frame=int(grounded['frames'][i]), bone=grounded['bones'][5+3*side].name,
                 before_deg=float(grounded['angles'][i, side]), after_deg=float(result['angles'][i, side]),
                 ankle_delta_m=float(np.linalg.norm(result['legs'][i, side, 2]-grounded['legs'][i, side, 2])))
            for i, side in edits]
        accepted = True
        return trial, result
    finally:
        if not accepted:
            actions.bind(action)
            actions.remove(trial)


def check(scene, cast, fps, *, repair=False):
    """Run on regular generated FK before the native Rigify publish step."""
    from .previs_pose_constraints import _restore, _save_curve_samples
    from .previs_sole_guard import _local_quaternions
    from .previs_source_joints import observations
    from .people_contact_groups import construction_mask

    size = (scene.render.resolution_x, scene.render.resolution_y)
    data = dict(width=size[0], height=size[1], fps=fps)
    saved = scene.frame_current, scene.frame_subframe
    results = []
    try:
        batch = None if repair else _read_only_batch(scene,cast)
        for index_in_cast,actor_row in enumerate(cast):
            camera, rig, shot, actor = actor_row
            source = None
            shape = rig.pose.bones
            mapping = {name: name for names in _CHAINS for name in names[:3]}
            native = rig.get('octap_rigify_native')
            if native:
                from .previs_rigify import mapping as anatomical_mapping
                mapping = anatomical_mapping(rig)
            if (rig.get('octap_custom_character') or not rig.animation_data or not rig.animation_data.action
                    or any(mapping.get(name) not in shape for names in _CHAINS for name in names[:3])):
                results.append(dict(shot=str(shot['id']), actor=str(actor['id']), state='unmeasured'))
                continue
            first, last = int(shot['first']) + 1, int(shot['end'])
            for *names, sign in _CHAINS:
                bones = [shape[mapping[name]] for name in names]
                if batch is None:
                    frames, points, axes = _collect(scene, rig, bones, mapping, first, last)
                else:
                    ticks, samples, directions = batch[index_in_cast,names[0]]
                    frames, points, axes = np.asarray(ticks,int), np.asarray(samples), np.asarray(directions)
                if not len(frames):
                    continue
                angles, bad = readings(points, axes, sign, frames=frames)
                previous = _runs(frames[bad])
                applied, failures = [], []
                if repair and not native and previous and all(not b.constraints and b.rotation_mode == 'QUATERNION' for b in bones):
                    if sign<0 and rig.get('octap_block_preset')=='REFERENCE' and (angles>150.).any():
                        opposite=shape.get('right_foot' if names[0].startswith('left_') else 'left_foot')
                        owned=construction_mask(shot,actor,frames-first)
                        swing={}
                        expected=points[:,-1].copy()
                        changed=[]
                        for index in np.flatnonzero((angles>150.) & ~owned):
                            if opposite is None:continue
                            frame=int(frames[index])
                            scene.frame_set(frame)
                            other=np.asarray(rig.matrix_world@opposite.head)
                            target=_unfold_free_knee(points[index],angles[index],other)
                            if target is None:continue
                            pose,expected[index]=target
                            for bone, quat in zip(bones, _local_quaternions(rig, bones, pose)):
                                swing.setdefault(bone.name,{})[frame]=(tuple(bone.rotation_quaternion),tuple(quat))
                            changed.append(frame)
                        if swing:
                            original, proposed, slot=_save_curve_samples(rig,swing)
                            _,evaluated,new_axes=_collect(scene,rig,bones,mapping,first,last)
                            new_angles,new_bad=readings(evaluated,new_axes,sign,frames=frames)
                            if (new_bad.sum()<bad.sum() and not (new_bad & ~bad).any()
                                    and np.max(np.linalg.norm(evaluated[:,-1]-expected,axis=1))<.003):
                                applied.append(dict(frames=_runs(np.array(changed)),mode='unfold_free_knee',
                                    peak_swing_change_m=float(np.linalg.norm(expected-points[:,-1],axis=1).max())))
                                points, axes, angles, bad=evaluated,new_axes,new_angles,new_bad
                            else:
                                _restore(rig,original,proposed,slot)
                                failures.append('free_knee_recheck')
                    rapid = None
                    if sign > 0 and min(size) > 1:
                        if source is None:
                            source = observations(shot, actor, size, fps)
                        indices = frames - first
                        if len(source) == last - first + 1:
                            upper = 16 if names[0].startswith('left_') else 17
                            rapid = source_rapid(indices, source[indices], size, fps)[:, [upper, upper + 2]]
                    for default_only in ((False, True) if bad.any() else ()):
                        prior_shake = _arm_shake(scene, rig, bones, frames, points, rapid) if rapid is not None else None
                        edits = {}
                        owned = construction_mask(shot,actor,frames-first)
                        changed_frames = []
                        for run in np.split(np.arange(len(frames)), np.flatnonzero(np.diff(frames) > 1)+1):
                            candidate = _candidate(points[run], axes[run], sign, bad[run], fps,
                                                   default_only=default_only)
                            for local, pose in candidate.items():
                                index = run[local]
                                if owned[index]:
                                    continue
                                frame = int(frames[index])
                                scene.frame_set(frame)
                                for bone, quat in zip(bones, _local_quaternions(rig, bones, pose)):
                                    edits.setdefault(bone.name, {})[frame] = (tuple(bone.rotation_quaternion), tuple(quat))
                                changed_frames.append(frame)
                        if not edits:
                            continue
                        original, proposed, slot = _save_curve_samples(rig, edits)
                        _, evaluated, new_axes = _collect(scene, rig, bones, mapping, first, last)
                        new_angles, new_bad = readings(evaluated, new_axes, sign, frames=frames)
                        stable_endpoint = np.linalg.norm(evaluated[:, -1] - points[:, -1], axis=-1).max() < .003
                        if stable_endpoint and new_bad.sum() < bad.sum() and not np.any(new_bad & ~bad):
                            entry = dict(frames=_runs(np.array(sorted(changed_frames))), fallback=default_only)
                            if prior_shake is not None and not owned.any():
                                revised = _refine_arm(scene, data, cast, actor_row, bones, mapping, frames, points,
                                                      evaluated, new_axes, new_bad, prior_shake, rapid)
                                if revised is not None:
                                    evaluated, new_axes, new_angles, new_bad, entry['bend_offset_smoothing'] = revised
                            applied.append(entry)
                            points, axes, angles, bad = evaluated, new_axes, new_angles, new_bad
                            if not bad.any():
                                break
                        else:
                            _restore(rig, original, proposed, slot)
                            failures.append('anatomical_or_endpoint_check')
                results.append(dict(shot=str(shot['id']), actor=str(actor['id']), bone=names[1],
                                    state='measured', scanned=len(frames), before=previous,
                                    failed=_runs(frames[bad]), repaired=applied, rollbacks=failures,
                                    angle_max_deg=round(float(angles.max()), 3)))
    finally:
        scene.frame_set(saved[0], subframe=saved[1])
    return results
