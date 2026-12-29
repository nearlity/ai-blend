"""Borrow an observed pose prefix only for an independently confirmed face bridge."""

import numpy as np

_JOINTS = (0, 1, 2, 5, 6, 7, 8, 9, 10)


def _observed(folder, member):
    """Ignore propagated joints and match observations to the actual decoded exposure."""
    track, = member['tracks']
    if not str(track).isdecimal():
        return
    with np.load(folder / f'person-{track}-source-pose.npz', allow_pickle=False) as pose:
        decoded = pose['decoded_source_frames']
        direct = pose['kind_names'][pose['observation_kind']] == 'measured'
        measured = pose['measured_joints'][:, _JOINTS].all(axis=1)
        coords = pose['keypoints']
    body = member['joints']
    match = np.zeros(len(body), bool)
    keep = direct & measured & (decoded >= 0) & (decoded < len(body))
    f = decoded[keep]
    same = (coords[keep] == body[f]).all(axis=(1, 2))
    match[f[same]] = True
    return match


def _strong(joints, measured):
    confidence = joints[:, _JOINTS, 2]
    return (measured & np.isfinite(joints[:, :11]).all(axis=(1, 2))
            & (confidence > [.72, .62, .62, .50, .50, .40, .40, .60, .60]).all(axis=1))


def _anchors(a, b, direct_a, direct_b, start, split, fps):
    """Require two sustained observations of the same quiet, cropped torso."""
    old, new = _strong(a, direct_a), _strong(b, direct_b)
    if np.any(old & new):
        return
    end = start
    while end < split and old[end]:
        end += 1
    if end-start < max(4, round(.24*fps)) or split-end > .22*fps:
        return
    count = max(3, round(.16*fps))
    # Do not accept a single early hit on a spectator seen through the gap.
    anchor = next((t for t in range(split, min(len(b)-count+1, end+round(.9*fps)))
                   if new[t:t+count].all()), None)
    if anchor is None:
        return
    points = np.vstack((a[start:end], b[anchor:anchor+count]))[:, [0, 5, 6, 9, 10], :2]
    width = np.median(np.linalg.norm(points[:, 1]-points[:, 2], axis=1))
    if width < 1:
        return
    relative = (points-points[:, :1])/width
    # Bound variation in shoulder bearing and both wrist positions. A gesture,
    # a different body scale or a reversal across the gap is not a safe hold.
    deviation = np.linalg.norm(relative-np.median(relative, axis=0), axis=2)
    gap = np.linalg.norm(points[end-start-1, 0]-points[end-start, 0])/width
    if (gap > .42 or np.max(deviation[:, 1:3]) > .18 or np.max(deviation[:, 3:]) > .32
            or np.min(relative[:, 3:, 1]-relative[:, 1:3, 1]) < .23):
        return
    return end-1, anchor


def prepare(shot, members, folder, fps):
    """Add evidence to the existing bridge, leaving tracks and NPZ files untouched."""
    stage = shot['stage_roles']
    rows = stage['actors']
    if stage['view'] != 'boundary' or stage['status'] != 'ok':
        return
    leads = [r for r in rows if r['role'] == 'principal' and 'bridge' in r]
    if len(leads) != 1:
        return
    lead, = leads
    link = lead['bridge']
    source = rows[link['source']]
    if (link['reason'] != 'adjacent_face_fragment' or source.get('covered_by') != lead['segment']
            or source['first'] != lead['first'] or source['role'] != 'background'
            or len([r for r in rows if r.get('covered_by') == lead['segment']]) != 1
            or any(r['support'] != 'ground' or r['evidence'].get('witness') != 'crowd'
                   or r['evidence'].get('feet_ratio', 1.) > .04 or len(r['tracks']) != 1
                   or len(r['evidence']['face_frames']) < 2 or not r['evidence'].get('torso_bgr')
                   for r in (source, lead))):
        return
    old, new = [r['evidence'] for r in (source, lead)]
    if np.linalg.norm(np.subtract(old['torso_bgr'], new['torso_bgr'])) > 20.:
        return
    by_index = {m['segment']: m for m in members}
    a, b = (by_index[r['segment']] for r in (source, lead))
    if (a['tracks'] == b['tracks'] or not a['actor_data'].get('kind')
            or a['actor_data']['kind'] != b['actor_data'].get('kind')):
        return
    # An overlap in *time* may contain two different faces. Require the
    # identical detection on both tracks and no third competing crowd track.
    earlier = a.get('face_matches', {})
    later = b.get('face_matches', {})
    common = earlier.keys() & later.keys()
    if not common or any(earlier[f] != later[f] for f in common):
        return
    for other in members:
        if other is not a and other is not b and any(
                other.get('face_matches', {}).get(f) == earlier[f] for f in common):
            return
    split = int(np.flatnonzero(b['valid'])[0])
    start = a['first']
    if not start < split <= a['last'] or a['last']-split > .20*fps:
        return
    try:
        first, second = _observed(folder, a), _observed(folder, b)
        if first is None or second is None:
            return
        bounds = _anchors(a['joints'], b['joints'], first, second, start, split, fps)
    except (KeyError, IndexError, OSError, TypeError, ValueError):
        return
    if not bounds:
        return
    tail, anchor = bounds
    origin = shot['first']+1
    if not any(origin+anchor-.18*fps <= f <= origin+anchor+.24*fps for f in new['face_frames']):
        return
    for row, i in ((a, tail), (b, anchor)):
        x, y, size = row['curve'][i, :3]
        if np.linalg.norm(row['joints'][i, 0, :2]-[x, y]) > .45*size:
            return
    if any((set(group.get('members', ())) & {source['actor'], lead['actor']})
           and any(x <= anchor and y > start for x, y in group.get('contact_ranges', ()))
           for group in shot.get('contact_groups', ())):
        return
    link['pose'] = dict(last=origin+tail, anchor=origin+anchor, split=origin+split)


def _channels(rig, curves):
    return {(c.data_path, c.array_index): c for c in curves(rig) if c.keyframe_points}


def _sample(channel, path, frame):
    from mathutils import Quaternion
    q = Quaternion([channel[path, i].evaluate(frame) for i in range(4)])
    if not .8 < q.magnitude < 1.2:
        raise ValueError('Missing pose on bridge')
    return q.normalized()


def _prefix(actor, prior, info, first, curves):
    """Borrow rotations, leaving the final translation to the measured face placement."""
    donor, current = _channels(prior, curves), _channels(actor, curves)
    last, resume, split = (info[k] for k in ('last', 'anchor', 'split'))
    if not first < last < split < resume:
        return
    hidden = donor.get(('hide_render', 0))
    if not hidden or any(p.co.y < .5 for p in hidden.keyframe_points):
        return
    hips = actor.pose.bones['hips'].path_from_id('rotation_quaternion')
    settled = _sample(current, hips, resume)
    # Release to the original Action as soon as its pelvis has already
    # converged to the independently observed pose on the far side.
    while resume > split and abs(_sample(current, hips, resume-1).dot(settled)) > .996:
        resume -= 1
    pose = {}
    for bone in actor.pose.bones:
        if bone.name in ('motion_root', 'head'):
            continue
        previous = prior.pose.bones.get(bone.name)
        if (not previous or previous.rotation_mode != 'QUATERNION' or bone.rotation_mode != 'QUATERNION'
                or bone.constraints or previous.constraints or bone.bone.matrix_local != previous.bone.matrix_local):
            return
        path = bone.path_from_id('rotation_quaternion')
        if bone.name == 'hips' and abs(current[path, 0].keyframe_points[0].co.x-split) > .01:
            return
        restored = _sample(current, path, resume)
        source = _sample(donor, path, last)
        # A strong pose discontinuity in the unreliable leading sample is
        # required. Protect a real turn still present when the torso returns.
        if bone.name == 'hips':
            initial = _sample(current, path, split)
            if abs(initial.dot(source)) > .94 or abs(restored.dot(source)) < .97:
                return
        # Off-screen legs have no independent observations. Reuse the receiving
        # stance, without borrowing the other rig's translation or foot motion.
        lower = bone.name.endswith(('_thigh', '_shin', '_foot', '_toe'))
        seq = [restored]
        for frame in range(resume-1, first-1, -1):
            if lower:
                q = restored.copy()
            elif frame <= last:
                q = _sample(donor, path, frame)
            else:
                t = (frame-last)/(resume-last)
                q = source.slerp(restored, t*t*(3.-2.*t))
            q.make_compatible(seq[-1])
            if q.dot(seq[-1]) < .987:
                return
            seq.append(q)
        pose[path] = list(reversed(seq))
    return resume, pose


def _level(scene, rig, frames):
    """Balance a cropped stance on both soles, keeping the torso orientation intact."""
    import bpy
    from mathutils import Quaternion, Vector
    from .previs_finish_ground import _mesh_samples, _world_skin, Floor
    meshes = list(_mesh_samples(rig))
    hips, spine = rig.pose.bones['hips'], rig.pose.bones['spine']
    adjusted = {b.path_from_id('rotation_quaternion'): [] for b in (hips, spine)}
    for frame in frames:
        scene.frame_set(frame)
        soles = _world_skin(bpy.context, meshes, Floor(0.))[0]
        across = Vector(soles[1]-soles[0])
        if not .12 < across.length < 1.2:
            raise ValueError('No standing baseline')
        flat = Vector((across.x, across.y, 0.))
        roll = across.rotation_difference(flat)
        if roll.angle > .22:
            raise ValueError('Uncertain stance')
        weight = min(1., (frames.stop-1-frame)/max(3., (scene.render.fps/scene.render.fps_base)*.20))
        turn = Quaternion().slerp(roll, weight)
        axes = rig.matrix_world.to_quaternion()
        matrix = (axes.inverted() @ turn @ axes).to_matrix().to_4x4() @ hips.matrix
        matrix.translation = hips.head
        for bone, target, parent in ((hips, matrix, hips.parent.matrix), (spine, spine.matrix, matrix)):
            local = bone.bone.convert_local_to_pose(target, bone.bone.matrix_local, invert=True,
                parent_matrix=parent, parent_matrix_local=bone.parent.bone.matrix_local)
            q = local.to_quaternion()
            q.make_compatible(bone.rotation_quaternion)
            adjusted[bone.path_from_id('rotation_quaternion')].append(q)
    return adjusted


def _reference(scene, rig, body, frames):
    from .previs_stage_support import _sole
    out = []
    for f in frames:
        scene.frame_set(f)
        if rig.hide_render:
            raise ValueError('Missing visible bridge')
        out.append((_sole(body, rig), rig.pose.bones['head'].matrix.copy()))
    return out


def _restore_placement(scene, rig, body, frames, before):
    """Preserve the solved gaze, floor height and depth without moving the camera."""
    from .previs_stage_support import _sole
    head = rig.pose.bones['head']
    rotations, positions = [], []
    for f, (ground, matrix) in zip(frames, before):
        scene.frame_set(f)
        local = head.bone.convert_local_to_pose(matrix, head.bone.matrix_local, invert=True,
            parent_matrix=head.parent.matrix, parent_matrix_local=head.parent.bone.matrix_local)
        q = local.to_quaternion()
        q.make_compatible(rotations[-1] if rotations else head.rotation_quaternion)
        offset = rig.matrix_world.to_3x3() @ (matrix.translation-head.head)
        offset.z = ground-_sole(body, rig)
        positions.append(rig.location+offset)
        rotations.append(q)
    if rotations[-1].dot(head.rotation_quaternion) < 0.:
        for q in rotations:
            q.negate()
    return {head.path_from_id('rotation_quaternion'): rotations, 'location': positions}


def install(scene, lead, row, actors, held, curves):
    """Only modify a fresh, stock character, and restore its Action on a partial write."""
    link = row.get('bridge') or {}
    info = link.get('pose')
    if (not info or link.get('reason') != 'adjacent_face_fragment' or row['role'] != 'principal'
            or not any(c.data_path == 'location' for c in curves(lead))):
        return
    matches = [r for r, a in actors if a['segment'] == link['source'] and a.get('covered_by') == row['segment']]
    if len(matches) != 1 or any(p.get('segment') in (row['segment'], link['source']) for p in held):
        return
    prior, = matches
    for rig in (lead, prior):
        ad = rig.animation_data
        if (rig.get('octap_block_preset') != 'REFERENCE' or rig.get('octap_custom_character')
                or rig.get('octap_stage_locked') or rig.get('octap_stage_pose_bridge')
                or rig.get('octap_manual_lock') or rig.get('octap_agent_locked') or rig.get('octap_sparse_action')
                or rig.library or rig.override_library or not ad or not ad.action or ad.action.library
                or ad.nla_tracks or ad.drivers or rig.constraints or rig.parent):
            return
    import bpy
    anim = lead.animation_data
    old, slot = anim.action, anim.action_slot
    saved = scene.frame_current, scene.frame_subframe
    clone = None
    try:
        candidate = _prefix(lead, prior, info, row['first'], curves)
        if not candidate:
            return
        resume, pose = candidate
        frames = range(row['first'], resume+1)
        body = next(o for o in lead.children if o.type == 'MESH' and o.find_armature() == lead)
        before = _reference(scene, lead, body, frames)
        clone = old.copy()
        clone.use_fake_user = False
        anim.action = clone
        if slot:
            anim.action_slot = next(s for s in clone.slots if s.identifier == slot.identifier)
        target = _channels(lead, curves)
        def write(changes):
            for path, values in changes.items():
                for index in range(len(values[0])):
                    curve = target[path, index]
                    points = curve.keyframe_points
                    for j in reversed(range(len(points))):
                        if row['first']-.01 <= points[j].co.x <= resume+.01:
                            points.remove(points[j], fast=True)
                    for f, q in zip(frames, values):
                        key = points.insert(f, q[index], options={'FAST'})
                        key.interpolation = 'LINEAR'
                    curve.update()
        write(pose)
        write(_level(scene, lead, frames))
        write(_restore_placement(scene, lead, body, frames, before))
        lead['octap_stage_pose_bridge'] = [link['source'], row['first'], info['last'], resume]
        return True
    except (KeyError, StopIteration, AttributeError, TypeError, RuntimeError, ValueError, ArithmeticError, IndexError):
        if clone:
            anim.action = old
            if slot:
                anim.action_slot = slot
            bpy.data.actions.remove(clone)
        return
    finally:
        scene.frame_set(saved[0], subframe=saved[1])
