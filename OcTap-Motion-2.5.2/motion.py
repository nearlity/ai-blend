"""File import, calibrated FK retargeting and reversible Action previews."""
from __future__ import annotations

import json
import math
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

from . import characters, storage, motion_filters, compat

_PREVIEWS = {}


def capture_animation(obj):
    data = obj.animation_data
    return {
        'had_animation': data is not None,
        'action': data.action if data else None,
        'action_fake_user': bool(data.action and data.action.use_fake_user) if data else False,
        'slot': getattr(data, 'action_slot', None),
        'use_nla': data.use_nla if data else True,
        'blend': data.action_blend_type if data else 'REPLACE',
        'influence': data.action_influence if data else 1.0,
        'extrapolation': data.action_extrapolation if data else 'HOLD',
        'tracks': [(track, track.mute, track.is_solo) for track in data.nla_tracks] if data else [],
        'pose': {b.name: (b.rotation_mode, b.matrix_basis.copy()) for b in obj.pose.bones},
        'rigify_switches':{b.name:{p:b[p] for p in ('IK_FK','pole_vector') if p in b}
                           for b in obj.pose.bones if 'IK_FK' in b},
    }


def restore_animation(obj, state):
    data = obj.animation_data
    if state['had_animation']:
        data = obj.animation_data_create()
        data.action = state['action']
        if state['action']:
            state['action'].use_fake_user = state.get('action_fake_user', state['action'].use_fake_user)
        if state['slot'] and state['action']:
            data.action_slot = state['slot']
        data.use_nla = state['use_nla']
        data.action_blend_type = state['blend']
        data.action_influence = state['influence']
        data.action_extrapolation = state['extrapolation']
        for track, mute, solo in state['tracks']:
            try:
                track.mute, track.is_solo = mute, solo
            except ReferenceError:
                pass
    elif data:
        if len(data.nla_tracks) or len(data.drivers):
            # An editor may have added animation since the snapshot.
            data.action = None
            data.use_nla = state['use_nla']
        else:
            obj.animation_data_clear()
    for name, (mode, matrix) in state['pose'].items():
        if name in obj.pose.bones:
            obj.pose.bones[name].rotation_mode = mode
            obj.pose.bones[name].matrix_basis = matrix
    for name,props in state.get('rigify_switches',{}).items():
        b=obj.pose.bones.get(name)
        if b:
            for p,value in props.items():
                if p in b:b[p]=value
    obj.update_tag()


def _action_curves(action, armature=None, slot=None):
    """Read the object's selected layered Action channels."""
    if slot is None and armature is not None:
        from .motion_asset_blender import _resolve_slot
        slot = _resolve_slot(armature, action)
    yield from compat.action_curves(action, slot)


def action_has_motion(action, armature=None, slot=None):
    return any(len(fc.keyframe_points) > 1 and
               max(k.co.y for k in fc.keyframe_points) - min(k.co.y for k in fc.keyframe_points) > 1e-5
               for fc in _action_curves(action, armature, slot))


def import_character(context, filepath, *, image_search=True):
    path = Path(filepath).expanduser()
    if not path.is_file():
        raise ValueError("找不到角色或动作文件")
    suffix = path.suffix.lower()
    if suffix not in {'.fbx', '.bvh', '.glb', '.gltf'}:
        raise ValueError("支持 FBX、BVH、GLB 和 glTF")
    existing_objects = set(bpy.data.objects)
    existing_actions = set(bpy.data.actions)
    scene = context.scene
    old_scene = (scene.frame_start, scene.frame_end, scene.frame_current, scene.frame_subframe,
                 scene.render.fps, scene.render.fps_base)
    old_selection, old_active = list(context.selected_objects), context.view_layer.objects.active
    if context.object and context.object.mode != 'OBJECT':
        raise ValueError("请先切换到物体模式再导入")
    try:
        if suffix == '.fbx':
            compat.ensure_fbx_importer()
            result = bpy.ops.import_scene.fbx(filepath=str(path), use_anim=True,
                                              use_image_search=bool(image_search),
                                              automatic_bone_orientation=False)
        elif suffix == '.bvh':
            result = bpy.ops.import_anim.bvh(filepath=str(path), target='ARMATURE',
                                             update_scene_fps=True, update_scene_duration=False)
        else:
            result = bpy.ops.import_scene.gltf(filepath=str(path))
        if 'FINISHED' not in result:
            raise ValueError("导入没有完成")
        objects = sorted(set(bpy.data.objects) - existing_objects, key=lambda o: o.name)
        actions = sorted(set(bpy.data.actions) - existing_actions,
                         key=lambda a: (not action_has_motion(a), -float(a.frame_range.y - a.frame_range.x), a.name))
        rigs = [obj for obj in objects if obj.type == 'ARMATURE']
        armature = max(rigs, key=lambda obj: len(obj.data.bones), default=None)
        fps = scene.render.fps / scene.render.fps_base
        fingerprint = storage.file_hash(path)
        for action in actions:
            action.use_fake_user = True
            action['octap_source_path'] = str(path)
            action['octap_source_sha256'] = fingerprint
            action['octap_source_fps'] = fps
            action['octap_has_motion'] = action_has_motion(action)
            action['octap_imported_range'] = list(action.frame_range)
        if armature:
            armature['octap_source_path'] = str(path)
            armature['octap_source_sha256'] = fingerprint
            candidates = [a for a in actions if any('pose.bones[' in fc.data_path for fc in _action_curves(a))]
            if candidates:
                armature.animation_data_create().action = candidates[0]
        return {'armature': armature, 'objects': objects, 'actions': actions,
                'armatures': rigs, 'fps': fps, 'source_sha256': fingerprint}
    except Exception:
        for obj in set(bpy.data.objects) - existing_objects:
            bpy.data.objects.remove(obj, do_unlink=True)
        for action in set(bpy.data.actions) - existing_actions:
            bpy.data.actions.remove(action)
        characters._select(context, [o for o in old_selection if o.name in context.scene.objects], old_active)
        raise
    finally:
        scene.frame_start, scene.frame_end, frame, subframe, scene.render.fps, scene.render.fps_base = old_scene
        scene.frame_set(frame, subframe=subframe)


def assert_fk_target(armature, mapping):
    kind=characters.rig_kind(armature)
    if kind=='RIGIFY_META':
        raise ValueError('这是 Rigify 元骨架，请先 Generate Rig，再选择生成的控制骨架')
    if kind=='CONTROL_RIG':
        raise ValueError("此角色使用 Rigify/控制器；请使用专用适配或导出普通 FK 副本")
    if armature.library or armature.data.library:
        raise ValueError("链接角色请先创建本地副本，再接收动作")
    if kind=='RIGIFY':
        from .motion_asset_blender import _uniform_matrix
        _uniform_matrix(armature.matrix_world)
        return
    data = armature.animation_data
    if data and any(driver.data_path.startswith('pose.bones[') for driver in data.drivers):
        raise ValueError("骨架含骨骼驱动器，需要专用适配；请使用普通 FK 副本")
    constrained = [name for name in mapping.values()
                   if any(not c.mute and c.influence > 0 for c in armature.pose.bones[name].constraints)]
    if constrained:
        raise ValueError("目标骨骼受约束，不能直接写入 FK 动作：" + ', '.join(constrained[:3]))
    scale = armature.matrix_world.to_scale()
    if min(abs(v) for v in scale) < 1e-7 or max(scale) - min(scale) > 1e-4 or min(scale) <= 0:
        raise ValueError("骨架存在非均匀或负缩放；请先在副本上整理缩放")


def _rig_axes(armature, mapping):
    if armature.get('octap_base_body') in {'BASE_1', 'BASE_2'}:
        return armature.matrix_world.to_quaternion().normalized()
    reference = characters.reference_matrices(armature, mapping)
    rest = {key: armature.matrix_world @ matrix.translation for key, matrix in reference.items()}
    up = (rest['head'] - rest['hips']).normalized()
    left = rest['left_upper_arm'] - rest['right_upper_arm']
    left -= up * left.dot(up)
    if left.length < 1e-6 or up.length < .5:
        raise ValueError("骨骼方向不明确，请检查左右手臂与头部对应")
    left.normalize()
    back = up.cross(left).normalized()
    return Matrix((left, back, up)).transposed().to_quaternion()


def _height(armature, mapping):
    def world(key):
        return armature.matrix_world @ armature.data.bones[mapping[key]].head_local
    return max((world('head') - (world('left_foot') + world('right_foot')) * .5).length, .001)


def _compose(armature, desired_rotations, root_name, root_displacement):
    matrices = {}
    for bone in sorted(armature.data.bones, key=lambda b: len(b.parent_recursive)):
        parent = matrices.get(bone.parent.name) if bone.parent else None
        inherited = parent @ bone.parent.matrix_local.inverted() @ bone.matrix_local if parent else bone.matrix_local.copy()
        rotation = desired_rotations.get(bone.name, inherited.to_quaternion())
        position = inherited.translation.copy()
        if bone.name == root_name:
            position += root_displacement
        matrices[bone.name] = Matrix.LocRotScale(position, rotation, Vector((1, 1, 1)))
    return matrices


def _mirror_key(key):
    if key.startswith('left_'):
        return 'right_' + key[5:]
    if key.startswith('right_'):
        return 'left_' + key[6:]
    return key


def _reflect_rotation(q):
    reflect = Matrix.Diagonal((-1.0, 1.0, 1.0))
    return (reflect @ q.to_matrix() @ reflect).to_quaternion()


def _solve_leg(armature, mapping, rotations, displacement, side, goal):
    """Analytic two-bone FK correction; keeps original bone lengths and bend plane."""
    names = [mapping[f'{side}_{key}'] for key in ('thigh', 'shin', 'foot')]
    pose = _compose(armature, rotations, mapping['hips'], displacement)
    hip, knee, ankle = (pose[name].translation for name in names)
    a, b = (knee - hip).length, (ankle - knee).length
    direction = goal - hip
    length = direction.length
    if min(a, b, length) < 1e-7:
        return False
    axis = direction.normalized()
    reach = min(max(length, abs(a - b) + 1e-6), a + b - 1e-6)
    bend = knee - hip - axis * (knee - hip).dot(axis)
    if bend.length < 1e-6:
        bend = Vector((0, -1, 0)) - axis * axis.dot(Vector((0, -1, 0)))
    if bend.length < 1e-6:
        bend = Vector((1, 0, 0)) - axis * axis.x
    bend.normalize()
    distance = (a * a + reach * reach - b * b) / (2 * reach)
    new_knee = hip + axis * distance + bend * math.sqrt(max(0, a * a - distance * distance))
    reachable_goal = hip + axis * reach
    for name, before, after in ((names[0], knee - hip, new_knee - hip),
                                (names[1], ankle - knee, reachable_goal - new_knee)):
        rotations[name] = before.rotation_difference(after) @ pose[name].to_quaternion()
    return abs(length - reach) < .005 * (a + b)


def _foot_contacts(armature, mapping, frames, height, fps):
    """Conservative low/slow contact detection; airborne feet are never pinned."""
    contacts = {side: {} for side in ('left', 'right')}
    velocity = height * .14 / max(fps, 1)
    for side in contacts:
        name = mapping[f'{side}_foot']
        points = [_compose(armature, row['rotations'], mapping['hips'], row['root'])[name].translation
                  for row in frames]
        world_points = [armature.matrix_world @ p for p in points]
        floor = min(p.z for p in world_points)
        anchor, run = None, []
        for i, point in enumerate(points):
            world = world_points[i]
            before = (world - world_points[max(0, i - 1)]).length
            after = (world_points[min(len(points) - 1, i + 1)] - world).length
            low = world.z - floor < height * .025
            slow = max(before, after) < velocity
            if low and slow:
                if anchor is None:
                    anchor = point.copy()
                run.append(i)
            else:
                if len(run) >= max(2, round(fps * .06)):
                    for j in run:
                        contacts[side][j] = anchor.copy()
                anchor, run = None, []
        if len(run) >= max(2, round(fps * .06)):
            for j in run:
                contacts[side][j] = anchor.copy()
    return contacts


def _knee_angles(armature, mapping, frames):
    result = []
    for row in frames:
        pose = _compose(armature, row['rotations'], mapping['hips'], row['root'])
        angles = []
        for side in ('left', 'right'):
            hip, knee, ankle = (pose[mapping[side+'_'+part]].translation for part in ('thigh','shin','foot'))
            a, b = hip-knee, ankle-knee
            angles.append(math.degrees(a.angle(b, math.pi)))
        result.append(angles)
    return np.asarray(result)


def process_motion_frames(armature, mapping, frames, timestamps, settings, *,
                          contact_probabilities=None, diagnostics=None, scene=None):
    """Optional corrections shared by legacy and Motion v1 baking.

    Heel/forefoot markers are estimates from the bind skeleton, not recovered
    mesh contact labels. Preserve the original ground placement and airborne
    motion. Corrections are disabled in fidelity/identity tests.
    """
    quality = {'smoothing': 'off', 'foot_lock': 'off', 'contact_frames': 0,
               'reach_limited': 0, 'pelvis_lowering_max': 0.}
    if not frames:
        return quality
    from .motion_adjustments import apply as adjust_motion
    adjust_motion(armature,mapping,frames,settings)
    strength = float(settings.get('smooth', 0.))
    if strength:
        size = max(_height(armature, mapping) / armature.matrix_world.to_scale().x, .001)
        roots = motion_filters.one_euro(np.array([row['root'] for row in frames]) / size,
                                       timestamps, strength=strength) * size
        rotations = {name: motion_filters.one_euro(np.array([row['rotations'][name] for row in frames]),
                     timestamps, strength=strength, quaternion=True) for name in frames[0]['rotations']}
        for i, row in enumerate(frames):
            row['root'] = Vector(roots[i])
            row['rotations'] = {name: Quaternion(values[i]) for name, values in rotations.items()}
        quality['smoothing'] = 'one_euro_v1'
    from . import motion_ground
    scene = scene or bpy.context.scene
    unit = float(scene.unit_settings.scale_length)
    quality['grounding'] = {'enabled': False, 'status': 'disabled'}
    accepted_segments, locks, before_knees = [], {}, None
    def ground_after_lock():
        if settings.get('grounding', False):
            quality['grounding'], surface = motion_ground.apply_grounding(armature, mapping, frames,
                timestamps, contact_probabilities, floor=float(settings.get('ground',0.)), unit=unit, diagnostics=diagnostics, scene=scene)
            quality['grounding']['anchor_space'] = 'target lock precedes grounding; root-Z transports support toward the shared world floor without another IK solve'
            if surface is not None and settings.get('grounding_refine', True):
                quality['grounding']['refinement'] = motion_ground.refine_ground_contacts(
                    armature,mapping,frames,surface,locks,accepted_segments,before_knees,
                    floor=float(settings.get('ground',0.)),unit=unit,diagnostics=diagnostics)
                quality['grounding']['anchor_space'] = 'root-Z grounding then measured sole floor anchors, accepted only inside the original knee budget without penetration'
                quality['grounding']['rotations_unchanged'] = not bool(quality['grounding']['refinement']['accepted_frames'])
    if not settings.get('foot_lock') or len(frames) < 3:
        ground_after_lock()
        return quality
    world, inverse = armature.matrix_world.copy(), armature.matrix_world.inverted()
    height = _height(armature, mapping)
    times = np.asarray(timestamps, float)
    before_knees = _knee_angles(armature, mapping, frames)
    quality.update(foot_lock='target_heel_forefoot_v2', contact_segments=[], rejected_contact_segments=0,
        contact_evidence='model_probability_and_target_low_slow' if contact_probabilities is not None else 'target_low_slow_only',
        marker_policy='bind_skeleton_heel_forefoot_estimates',
        anchor_height_policy='pre_grounding target median; optional root-Z grounding follows the accepted lock',
        knee_budget={'p95_degrees':3.,'max_degrees':8.}, horizontal_pelvis_compensation=False)
    for side_index, side in enumerate(('left', 'right')):
        if side + '_toe' not in mapping:
            continue
        foot = armature.data.bones[mapping[side + '_foot']]
        toe = armature.data.bones[mapping[side + '_toe']]
        ankle_world, toe_world = world @ foot.head_local, world @ toe.head_local
        forward = toe_world - ankle_world
        forward.z = 0
        if forward.length < height * .005:
            continue
        heel_world = ankle_world - .25 * forward
        heel_world.z = toe_world.z
        foot_inverse = (world @ foot.matrix_local).inverted()
        markers = (foot_inverse @ heel_world, foot_inverse @ toe_world)
        points, local_markers = [], []
        for index, row in enumerate(frames):
            pose = _compose(armature, row['rotations'], mapping['hips'], row['root'])
            transform = world @ pose[foot.name]
            values = [tuple(transform @ marker) for marker in markers]
            points.append(values)
            local_markers.append([transform.inverted()@Vector(v) for v in values])
        points = np.asarray(points)
        step = np.linalg.norm(np.diff(points,axis=0),axis=2)/np.diff(times)[:,None]
        velocity = np.maximum(np.vstack((step[:1],step)),np.vstack((step,step[-1:])))
        floor = float(np.percentile(points[...,2],2))
        active = ((points[...,2]-floor)<height*.025)&(velocity<height*.14)
        if contact_probabilities is not None:
            active &= np.asarray(contact_probabilities)[:,side_index*2:side_index*2+2]>.5
        # One active material point is a pivot: retain the original foot roll.
        states = active[:,0].astype(np.int8)+2*active[:,1].astype(np.int8)
        for state in (1,2,3):
            selected = [i for i in range(2) if state&(1<<i)]
            for start,stop in motion_ground.runs(states==state):
                if stop-start<3 or times[stop-1]-times[start]<.06:
                    continue
                anchors = np.median(points[start:stop,selected],axis=0)
                fade = np.clip(np.minimum(times[start:stop]-times[start],times[stop-1]-times[start:stop])/.10,0,1)
                weights = fade*fade*(3.-2.*fade)
                for i,weight in zip(range(start,stop),weights):
                    if weight>0:
                        locks.setdefault(i,[]).append((side,[local_markers[i][j] for j in selected],[Vector(v) for v in anchors],float(weight),selected))
    # Connected overlapping contacts form one transaction. Rejecting one side
    # must not leave half of a simultaneous pelvis/leg correction applied.
    for start,stop in motion_ground.runs([i in locks for i in range(len(frames))]):
        original = [{'root':f['root'].copy(),'rotations':{k:v.copy() for k,v in f['rotations'].items()}} for f in frames[start:stop]]
        contact_count, limited_count, maximum_lowering, pivots = 0, 0, 0., 0
        for i in range(start,stop):
            row = frames[i]
            goals, lowering = [], 0.
            for side,markers,anchors,weight,_ in locks[i]:
                foot_name = mapping[side+'_foot']
                pose = _compose(armature,row['rotations'],mapping['hips'],row['root'])
                transform = world@pose[foot_name]
                before = [transform@point for point in markers]
                if len(markers)==2:
                    correction = (before[1]-before[0]).rotation_difference(anchors[1]-anchors[0])
                    corrected = world.to_quaternion().inverted()@correction@transform.to_quaternion()
                    row['rotations'][foot_name] = pose[foot_name].to_quaternion().slerp(corrected,weight)
                else:
                    pivots += 1
                rotation = world.to_quaternion()@row['rotations'][foot_name]
                offset = sum((rotation@(point*world.to_scale().x) for point in markers),Vector())/len(markers)
                goal_world = transform.translation.lerp(sum(anchors,Vector())/len(anchors)-offset,weight)
                hip = world@pose[mapping[side+'_thigh']].translation
                knee = world@pose[mapping[side+'_shin']].translation
                reach = (knee-hip).length+(transform.translation-knee).length
                horizontal = Vector((hip.x-goal_world.x,hip.y-goal_world.y,0.)).length
                if horizontal<reach*.999:
                    maximum_vertical = math.sqrt(max(0.,(reach*.999)**2-horizontal**2))
                    lowering = max(lowering,min(height*.08,max(0.,hip.z-goal_world.z-maximum_vertical)))
                goals.append((side,inverse@goal_world))
            if lowering:
                row['root'] += inverse.to_3x3()@Vector((0.,0.,-lowering))
                maximum_lowering = max(maximum_lowering,lowering)
            for side,goal in goals:
                limited_count += int(not _solve_leg(armature,mapping,row['rotations'],row['root'],side,goal))
                contact_count += 1
        after = _knee_angles(armature,mapping,frames[start:stop])
        budget = motion_ground.knee_budget(before_knees[start:stop],after)
        segment = dict(budget,start_frame=start+1,end_frame=stop,pivot_frames=pivots,contact_frames=contact_count)
        if not budget['accepted']:
            frames[start:stop] = original
            segment['reason'] = 'knee_angle_budget'
            quality['rejected_contact_segments'] += 1
        else:
            accepted_segments.append((start,stop))
            quality['contact_frames'] += contact_count
            quality['reach_limited'] += limited_count
            quality['pelvis_lowering_max'] = max(quality['pelvis_lowering_max'],maximum_lowering)
        quality['contact_segments'].append(segment)
    if diagnostics is not None:
        diagnostics['knee_before_lock_degrees'] = before_knees.tolist()
        diagnostics['knee_after_lock_degrees'] = _knee_angles(armature,mapping,frames).tolist()
    ground_after_lock()
    return quality


def legacy_retarget(context, source_armature, target_armature, source_action, settings=None):
    from . import previs_rigify
    if previs_rigify.generated(target_armature):
        return retarget(context,source_armature,target_armature,source_action,settings)
    settings = dict(settings or {})
    if not source_armature or not target_armature:
        raise ValueError("请选择来源骨架与目标角色")
    if not source_action or not any(True for _ in _action_curves(source_action, source_armature)):
        raise ValueError("来源动作没有可读取的关键帧")
    smap = characters.validate_mapping(source_armature, settings.get('source_mapping') or characters.auto_mapping(source_armature))
    tmap = characters.validate_mapping(target_armature, settings.get('target_mapping') or characters.auto_mapping(target_armature))
    assert_fk_target(target_armature, tmap)
    speed = float(settings.get('speed', 1.0))
    smooth = float(settings.get('smooth', 0.0))
    heading = float(settings.get('heading', 0.0))
    ground = float(settings.get('ground', 0.0))
    if not all(math.isfinite(x) for x in (speed, smooth, heading, ground)) or not .1 <= speed <= 4:
        raise ValueError("速度范围为 0.1–4，参数必须是有限数值")
    smooth = min(max(smooth, 0), 1)
    start = max(float(source_action.frame_range.x), float(settings.get('start_frame', source_action.frame_range.x)))
    end = min(float(source_action.frame_range.y), float(settings.get('end_frame', source_action.frame_range.y)))
    if end < start:
        raise ValueError("动作截取范围为空")
    scene = context.scene
    target_fps = scene.render.fps / scene.render.fps_base
    source_fps = float(source_action.get('octap_source_fps', target_fps))
    count = max(1, math.ceil((end - start) / source_fps * target_fps / speed) + 1)
    if count > 36000:
        raise ValueError("动作超过 36000 帧，请先截取片段")
    source_state, target_state = capture_animation(source_armature), capture_animation(target_armature)
    old_frame, old_subframe = scene.frame_current, scene.frame_subframe
    output = None
    try:
        source_armature.animation_data_create().action = source_action
        source_armature.animation_data.use_nla = False
        source_axes = _rig_axes(source_armature, smap)
        target_axes = _rig_axes(target_armature, tmap)
        srot = source_armature.matrix_world.to_quaternion()
        trot = target_armature.matrix_world.to_quaternion()
        heading_q = Quaternion((0, 0, 1), heading)
        proportion = _height(target_armature, tmap) / _height(source_armature, smap)
        proportion *= float(settings.get('scale', 1.0))
        source_reference = characters.reference_matrices(source_armature, smap)
        target_reference = characters.reference_matrices(target_armature, tmap)
        rest_source = {key: matrix.to_quaternion() for key, matrix in source_reference.items()}
        rest_target = {key: matrix.to_quaternion() for key, matrix in target_reference.items()}
        source_reference_root = source_armature.matrix_world @ source_reference['hips'].translation
        target_reference_offset = (target_reference['hips'].translation
                                   - target_armature.data.bones[tmap['hips']].head_local)
        frames = []
        first_root = None
        root_world_inverse = target_armature.matrix_world.to_3x3().inverted()
        for i in range(count):
            frame = min(end, start + i * source_fps / target_fps * speed)
            whole = math.floor(frame)
            scene.frame_set(whole, subframe=frame - whole)
            context.view_layer.update()
            root = source_armature.matrix_world @ source_armature.pose.bones[smap['hips']].matrix.translation
            if first_root is None:
                first_root = root.copy()
            relative_root = source_axes.inverted() @ (root - first_root)
            # Recenter the path horizontally, but preserve crouch/jump height at
            # the first sampled frame instead of forcing every clip to standing.
            relative_root.z = (source_axes.inverted() @ (root - source_reference_root)).z
            if settings.get('mirror'):
                relative_root.x *= -1
            if settings.get('in_place'):
                relative_root.x = relative_root.y = 0
            relative_root *= proportion
            relative_root = target_axes @ (heading_q @ relative_root)
            relative_root.z += ground
            rotations = {}
            for key, target_name in tmap.items():
                source_key = _mirror_key(key) if settings.get('mirror') else key
                if source_key not in smap:
                    continue
                pose_q = source_armature.pose.bones[smap[source_key]].matrix.to_quaternion()
                delta_world = srot @ pose_q @ rest_source[source_key].inverted() @ srot.inverted()
                canonical = source_axes.inverted() @ delta_world @ source_axes
                if settings.get('mirror'):
                    canonical = _reflect_rotation(canonical)
                delta_target = target_axes @ heading_q @ canonical @ target_axes.inverted()
                rotations[target_name] = trot.inverted() @ delta_target @ trot @ rest_target[key]
            frames.append({'root': root_world_inverse @ relative_root + target_reference_offset, 'rotations': rotations})
        quality = process_motion_frames(target_armature, tmap, frames,
                                        np.arange(len(frames)) / target_fps, settings)
        contact_count, limited_count = quality['contact_frames'], quality['reach_limited']
        output = bpy.data.actions.new('OcTap · ' + source_action.name)
        target_armature.animation_data_create().action = output
        target_armature.animation_data.use_nla = False
        bones = sorted(target_armature.data.bones, key=lambda b: len(b.parent_recursive))
        previous_q = {}
        channels = {bone.name: np.empty((len(frames), 10), dtype=np.float32) for bone in bones}
        for index, row in enumerate(frames):
            matrices = _compose(target_armature, row['rotations'], tmap['hips'], row['root'])
            for bone in bones:
                kwargs = {}
                if bone.parent:
                    kwargs = {'parent_matrix': matrices[bone.parent.name], 'parent_matrix_local': bone.parent.matrix_local}
                basis = bone.convert_local_to_pose(matrices[bone.name], bone.matrix_local, invert=True, **kwargs)
                location, rotation, scale = basis.decompose()
                if bone.name in previous_q and rotation.dot(previous_q[bone.name]) < 0:
                    rotation.negate()
                previous_q[bone.name] = rotation.copy()
                channels[bone.name][index] = (*location, *rotation, *scale)
        from .motion_asset_blender import write_action_samples
        write_action_samples(output, target_armature, np.arange(len(frames)) + 1., channels,
                             ground_travel=True)
        output.use_fake_user = True
        output['octap_target_fingerprint'] = characters.rest_fingerprint(target_armature)
        output['octap_source_action'] = source_action.name
        output['octap_source_fps'] = target_fps
        output['octap_source_range'] = [start, end]
        output['octap_rotation_modes'] = json.dumps({bone.name: 'QUATERNION' for bone in bones})
        output['octap_settings'] = json.dumps({k: v for k, v in settings.items() if k not in ('source_mapping', 'target_mapping')})
        output['octap_contact_frames'] = contact_count
        output['octap_contact_reach_limited'] = limited_count
        output['octap_processing'] = json.dumps(quality)
        output['octap_quality_note'] = 'FK 姿态重定向；脚锁仅处理检测到的低速接触，复杂穿插需人工修正'
        return output
    except Exception:
        if output:
            bpy.data.actions.remove(output)
        raise
    finally:
        restore_animation(source_armature, source_state)
        restore_animation(target_armature, target_state)
        scene.frame_set(old_frame, subframe=old_subframe)
        context.view_layer.update()


def retarget(context, source_armature, target_armature, source_action, settings=None):
    """Normalize imported animation to Motion v1 before applying it to a rig."""
    from . import motion_asset_blender
    settings = dict(settings or {})
    if source_action is None:
        raise ValueError('来源动作没有可读取的关键帧')
    fps = float(source_action.get('octap_source_fps', context.scene.render.fps / context.scene.render.fps_base))
    key_times = [float(point.co.x) for curve in _action_curves(source_action, source_armature)
                 for point in curve.keyframe_points]
    if not key_times:
        raise ValueError('来源动作槽没有可读取的关键帧')
    source_start, source_end = min(key_times), max(key_times)
    start = max(source_start, float(settings.get('start_frame', source_start)))
    end = min(source_end, float(settings.get('end_frame', source_end)))
    if not math.isfinite(fps) or fps <= 0 or not math.isfinite(start + end) or end < start:
        raise ValueError('动作时间范围或帧率无效')
    count = math.ceil(end-start)+1
    if count > 36000:
        raise ValueError('动作超过36000帧，请先截取片段')
    samples = np.minimum(start + np.arange(count, dtype=float), end)
    metadata, arrays = motion_asset_blender.export_action_asset(context, source_armature,
            source_action, mapping=settings.get('source_mapping'), frames=samples, fps=fps)
    action = motion_asset_blender.apply_asset(context, target_armature, metadata, arrays,
            mapping=settings.get('target_mapping'), name='OcTap · '+source_action.name,
            root_policy='RECENTER', settings=settings)
    action['octap_source_action'] = source_action.name
    action['octap_source_range'] = [start, end]
    return action


def _set_action(target, action):
    target.animation_data_create().action = action
    target.animation_data.action_blend_type = 'REPLACE'
    target.animation_data.action_influence = 1.0
    target.animation_data.use_nla = False
    modes = json.loads(action.get('octap_rotation_modes', '{}'))
    for name, mode in modes.items():
        if name in target.pose.bones:
            target.pose.bones[name].rotation_mode = mode


def pack_animation(animation):
    serial = {key: animation[key] for key in ('had_animation', 'use_nla', 'blend', 'influence', 'extrapolation', 'action_fake_user')}
    if animation.get('rigify_switches'):serial['rigify_switches']=animation['rigify_switches']
    serial['action'] = animation['action'].name if animation['action'] else None
    serial['slot'] = animation['slot'].identifier if animation['slot'] else None
    serial['slot_handle'] = animation['slot'].handle if animation['slot'] else None
    serial['tracks'] = [(track.name, mute, solo) for track, mute, solo in animation['tracks']]
    serial['pose'] = {name: [mode, [list(row) for row in matrix]] for name, (mode, matrix) in animation['pose'].items()}
    return serial


def unpack_animation(target, serial, old_action):
    if serial['action'] and old_action is None:
        raise ValueError('先前的动作已被删除')
    slots = getattr(old_action, 'slots', ())
    slot = next((s for s in slots if s.handle == serial.get('slot_handle')), None)
    if slot is None:
        slot = next((s for s in slots if s.identifier == serial['slot']), None)
    if serial['slot'] and slot is None:
        raise ValueError('先前的动作槽已被删除')
    tracks = target.animation_data.nla_tracks if target.animation_data else ()
    return dict(serial, action=old_action, slot=slot,
                tracks=[(t, mute, solo) for name, mute, solo in serial['tracks']
                        for t in tracks if t.name == name],
                pose={name: (mode, Matrix(matrix)) for name, (mode, matrix) in serial['pose'].items()})


def _save_preview_state(scene, state):
    animation = state['animation']
    serial = pack_animation(animation)
    state['target']['octap_preview_backup'] = json.dumps({
        'version': 1, 'scene': scene.name, 'action': state['action'].name,
        'animation': serial, 'frame': state['frame'], 'subframe': state['subframe'], 'range': state['range'],
        'from_rest':state.get('from_rest',False),
    })
    refs = {'scene':scene, 'preview':state['action']}
    if animation['action']:
        refs['previous'] = animation['action']
        animation['action'].use_fake_user = True
    state['target']['octap_preview_refs'] = refs


def _preview_state(context, remove=False):
    scene = context.scene
    key = scene.as_pointer()
    state = _PREVIEWS.get(key)
    if state is not None:
        try:
            if state['target'].name not in scene.objects or not state['target'].get('octap_preview_backup'):
                _PREVIEWS.pop(key, None)
                state = None
        except ReferenceError:
            _PREVIEWS.pop(key, None)
            state = None
    if state is None:
        for target in scene.objects:
            if target.type != 'ARMATURE' or not target.get('octap_preview_backup'):
                continue
            saved = json.loads(target['octap_preview_backup'])
            refs = target.get('octap_preview_refs')
            if (refs.get('scene') != scene if refs else saved.get('scene') != scene.name):
                continue
            animation = saved['animation']
            old_action = refs.get('previous') if refs else (bpy.data.actions.get(animation['action']) if animation['action'] else None)
            animation = unpack_animation(target, animation, old_action)
            current_action = target.animation_data.action if target.animation_data else None
            if current_action is None:
                raise ValueError('预览动作已移除，请恢复预览动作后取消')
            state = {'target': target, 'action': current_action, 'animation': animation,
                     'frame': saved['frame'], 'subframe': saved['subframe'], 'range': saved['range'],
                     'from_rest': saved.get('from_rest',False)}
            _PREVIEWS[key] = state
            break
    if remove and state:
        _PREVIEWS.pop(key, None)
        if 'octap_preview_backup' in state['target']:
            del state['target']['octap_preview_backup']
        if 'octap_preview_refs' in state['target']:
            del state['target']['octap_preview_refs']
    return state


def begin_preview(context, target, action):
    from . import people_preview, character_actions
    if people_preview.active(context.scene):
        raise ValueError('请先应用或取消多人预览')
    if not target or target.type != 'ARMATURE' or not action:
        raise ValueError("请先生成目标角色的动作")
    expected = action.get('octap_target_fingerprint')
    if expected and expected != characters.rest_fingerprint(target):
        raise ValueError("动作与当前角色骨架不一致，请重新适配")
    if preview_active(context):
        cancel_preview(context)
    from_rest = character_actions.resume_if_rest(context,target)
    scene = context.scene
    state = {'target': target, 'action': action, 'animation': capture_animation(target),
             'frame': scene.frame_current, 'subframe': scene.frame_subframe,
             'range': (scene.frame_start, scene.frame_end), 'from_rest':from_rest}
    try:
        _save_preview_state(scene, state)
        _set_action(target, action)
        scene.frame_start = math.floor(action.frame_range.x)
        scene.frame_end = max(scene.frame_start, math.ceil(action.frame_range.y))
        scene.frame_set(scene.frame_start)
        _PREVIEWS[scene.as_pointer()] = state
        return action
    except Exception:
        if 'octap_preview_backup' in target:
            del target['octap_preview_backup']
        if 'octap_preview_refs' in target:
            del target['octap_preview_refs']
        restore_animation(target, state['animation'])
        scene.frame_start, scene.frame_end = state['range']
        scene.frame_set(state['frame'], subframe=state['subframe'])
        if from_rest:
            character_actions.enter_rest(context,target)
        raise


def cancel_preview(context):
    state = _preview_state(context, remove=True)
    if state is None:
        return False
    try:
        restore_animation(state['target'], state['animation'])
    except ReferenceError:
        pass
    context.scene.frame_start, context.scene.frame_end = state['range']
    context.scene.frame_set(state['frame'], subframe=state['subframe'])
    context.view_layer.update()
    if state.get('from_rest'):
        from .character_actions import enter_rest
        enter_rest(context,state['target'])
    return True


def apply_preview(context, name=''):
    state = _preview_state(context, remove=True)
    if state is None:
        raise ValueError("没有待应用的预览动作")
    target, action, old = state['target'], state['action'], state['animation']
    if name.strip():
        action.name = name.strip()
    action.use_fake_user = True
    if old['action']:
        old['action'].use_fake_user = True
    # Full transform channels in generated Actions override existing NLA while active.
    # Restore the user's NLA flags; no tracks, strips or old keyframes are removed.
    target.animation_data.use_nla = old['use_nla']
    for track, mute, solo in old['tracks']:
        track.mute, track.is_solo = mute, solo
    action['octap_applied'] = True
    context.view_layer.update()
    return action


def preview_active(context):
    return _preview_state(context) is not None
