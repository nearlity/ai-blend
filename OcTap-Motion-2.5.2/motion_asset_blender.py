"""Blender FK adapters for Motion v1, without changing the user's active Action.

The source is evaluated by Blender; no FBX curve convention is guessed here.
The initial adapter supports static positive-uniform object/parent transforms,
rigid bone rotations and hips translation. Unsupported motion is diagnosed.
"""
from __future__ import annotations

from fractions import Fraction
import json
import math

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

from . import characters, motion, motion_asset, compat

ADAPTER_VERSION = '1.0.0'
# These are import numerical-noise tolerances, not the acceptance thresholds.
TRANSLATION_NOISE_M = 1e-6
SCALE_NOISE = 1e-5


class UnsupportedMotion(ValueError):
    """A source cannot be represented faithfully by the rigid v1 subset."""


def _frame_set(scene, frame):
    whole = math.floor(float(frame))
    scene.frame_set(whole, subframe=float(frame) - whole)


def _unit_scale(scene):
    value = float(scene.unit_settings.scale_length)
    if not math.isfinite(value) or value <= 0:
        raise UnsupportedMotion('Scene unit scale must be positive and finite')
    return value


def _uniform_matrix(matrix):
    values = np.asarray(matrix, dtype=np.float64)[:3, :3]
    lengths = np.linalg.norm(values, axis=0)
    if not np.isfinite(values).all() or np.linalg.det(values) <= 0 or min(lengths) < 1e-9:
        raise UnsupportedMotion('Negative, zero or nonfinite object scale is unsupported')
    normalized = values / lengths
    if np.max(np.abs(normalized.T @ normalized - np.eye(3))) > 1e-5:
        raise UnsupportedMotion('Object/parent shear is unsupported')
    if np.ptp(lengths) > max(lengths) * 1e-5:
        raise UnsupportedMotion('Non-uniform object/parent scale is unsupported')
    return float(np.mean(lengths))


def _assert_rigid_rig(armature, mapping):
    motion.assert_fk_target(armature, mapping)
    _uniform_matrix(armature.matrix_world)
    if armature.constraints and any(not c.mute and c.influence for c in armature.constraints):
        raise UnsupportedMotion('Armature object constraints require a dedicated adapter')
    for bone in armature.data.bones:
        if any(not c.mute and c.influence for c in armature.pose.bones[bone.name].constraints):
            raise UnsupportedMotion('Bone constraints require a dedicated adapter: ' + bone.name)
        if not bone.use_inherit_rotation or bone.inherit_scale != 'FULL':
            raise UnsupportedMotion('Nonstandard bone inheritance requires a dedicated adapter: ' + bone.name)


def _resolve_slot(armature, action, slot_identifier=None):
    slots = list(action.slots)
    if slot_identifier:
        matches = [slot for slot in slots if slot.identifier == slot_identifier]
        if not matches:
            raise ValueError('Requested Action slot does not exist')
        return matches[0]
    data = armature.animation_data
    if data and data.action == action and data.action_slot:
        return data.action_slot
    if len(slots) == 1:
        return slots[0]
    if len(slots) > 1:
        raise ValueError('Select the source object Action slot explicitly')
    return None


def action_curves(action, slot=None):
    """Read only the selected object's layered channel bag."""
    yield from compat.action_curves(action, slot, require_slot=True)


def ground_translation(master, hips, local_locations):
    """Factor hip translation into ground travel and vertical hip motion in rest axes."""
    hips_axes = np.asarray(hips.bone.matrix_local.to_3x3())
    master_axes = np.asarray(master.bone.matrix_local.to_3x3())
    horizontal = np.asarray(local_locations) @ hips_axes.T
    horizontal[:, 2] = 0.
    return horizontal @ master_axes, local_locations - horizontal @ hips_axes


def write_action_samples(action, armature, frames, channels, *, ground_travel=False, compact_static=False):
    """Bulk-write an empty layered Action through its object slot/channel bag.

    ``channels`` maps bone name to a float array [T, 10]: location xyz,
    quaternion wxyz, scale xyz. This function does not alter pose values.
    The caller owns/restores animation_data and deletes the Action on failure.
    """
    frames = np.asarray(frames, dtype=np.float64)
    if frames.ndim != 1 or not len(frames) or not np.isfinite(frames).all() or np.any(np.diff(frames) <= 0):
        raise ValueError('Bake frame coordinates must be finite and increasing')
    if ground_travel:
        from .previs_widgets import animated_master
        master = animated_master(armature)
        if (master and not armature.get('octap_custom_character') and len(master.children) == 1
                and np.allclose(channels[master.name], [0,0,0,1,0,0,0,1,1,1], rtol=0, atol=1.e-6)):
            hips = armature.pose.bones['hips']
            ground, residual = ground_translation(master, hips, channels['hips'][:, :3])
            channels = dict(channels)
            for name, locations in ((master.name, ground), (hips.name, residual)):
                channels[name] = channels[name].copy()
                channels[name][:, :3] = locations
            action['octap_ground_travel'] = True
    slot, bag = compat.new_action_channelbag(action, armature)
    curves, groups = bag.fcurves, bag.groups
    linear = bpy.types.Keyframe.bl_rna.properties['interpolation'].enum_items['LINEAR'].value
    interpolation = np.full(len(frames), linear, dtype=np.int32)
    coordinates = np.empty((len(frames), 2), dtype=np.float64)
    coordinates[:, 0] = frames
    for name, values in channels.items():
        values = np.asarray(values, dtype=np.float64)
        if values.shape != (len(frames), 10) or not np.isfinite(values).all():
            raise ValueError('Invalid baked channels for ' + name)
        group = groups.new(name)
        pose = armature.pose.bones[name]
        column = 0
        for prop, components in (('location', 3), ('rotation_quaternion', 4), ('scale', 3)):
            path = pose.path_from_id(prop)
            for component in range(components):
                curve = curves.new(path, index=component)
                curve.group = group
                coordinates[:, 1] = values[:, column]
                samples = coordinates
                if compact_static and len(frames) > 2 and np.all(values[:, column] == values[0, column]):
                    samples = coordinates[[0, -1]]
                curve.keyframe_points.add(len(samples))
                curve.keyframe_points.foreach_set('co', samples.ravel())
                curve.keyframe_points.foreach_set('interpolation', interpolation[:len(samples)])
                curve.update()
                column += 1
    return slot


def _reference(armature, mapping, unit):
    matrices = characters.reference_matrices(armature, mapping)
    # Axes are defined from the reference geometry, independently of bone roll.
    axes = motion._rig_axes(armature, mapping)
    q = axes.inverted()
    world = armature.matrix_world.copy()
    positions = {key: q @ ((world @ mat.translation) * unit) for key, mat in matrices.items()}
    rotations = {key: (q @ (world @ mat).to_quaternion()).normalized() for key, mat in matrices.items()}
    return matrices, q, positions, rotations


def _leg_length(positions, available):
    lengths = []
    for side in ('left', 'right'):
        keys = [f'{side}_{part}' for part in ('thigh', 'shin', 'foot')]
        if all(key in available for key in keys):
            points = [Vector(positions[motion_asset.JOINTS.index(key)]) for key in keys]
            lengths.append((points[1] - points[0]).length + (points[2] - points[1]).length)
    if len(lengths) != 2 or min(lengths) < 1e-8:
        raise UnsupportedMotion('Both hip/knee/ankle chains are required for root scale')
    return sum(lengths) / len(lengths)


def _continuous_quaternions(values, valid):
    for index in range(values.shape[1]):
        previous = None
        for frame in range(values.shape[0]):
            if not valid[frame, index]:
                continue
            q = values[frame, index].astype(np.float64)
            q /= np.linalg.norm(q)
            if previous is not None and np.dot(q, previous) < 0:
                q = -q
            values[frame, index] = q
            previous = q


def export_action_asset(context, armature, action=None, mapping=None, frames=None,
                        fps=None, source=None, *, slot_identifier=None):
    """Return validated ``(metadata, arrays)`` sampled from one Blender Action.

    The Action, slot, NLA flags, pose channels and scene frame are restored even
    after rejection. No .blend, preferences or source file is written.
    """
    mapping = characters.validate_mapping(armature, mapping or characters.auto_mapping(armature))
    from . import previs_rigify
    native=previs_rigify.generated(armature)
    if native:_uniform_matrix(armature.matrix_world)
    else:_assert_rigid_rig(armature, mapping)
    action = action or (armature.animation_data.action if armature.animation_data else None)
    if action is None:
        raise ValueError('Choose an animated source Action')
    slot = _resolve_slot(armature, action, slot_identifier)
    curves = list(action_curves(action, slot))
    if not curves:
        raise ValueError('The selected Action slot has no animation channels')
    scene = context.scene
    fps = float(fps or action.get('octap_source_fps', scene.render.fps / scene.render.fps_base))
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError('Source FPS must be positive and finite')
    if frames is None:
        key_times = [point.co.x for curve in curves for point in curve.keyframe_points]
        if not key_times:
            raise ValueError('The source has no sampled keyframe range')
        start, end = min(key_times), max(key_times)
        frames = start + np.arange(math.floor(end - start) + 1, dtype=np.float64)
        if end - frames[-1] > 1e-7:
            frames = np.append(frames, end)
    else:
        frames = np.asarray(frames, dtype=np.float64)
    if frames.ndim != 1 or not 1 <= len(frames) <= 36000 or not np.isfinite(frames).all():
        raise ValueError('Source sample frames must be finite, bounded and one-dimensional')
    if len(frames) > 1 and np.any(np.diff(frames) <= 0):
        raise ValueError('Source sample frames must be strictly increasing')
    count, joints = len(frames), len(motion_asset.JOINTS)
    arrays = {
        'timestamps_s': (frames - frames[0]) / fps,
        'delta_world_quat': np.zeros((count, joints, 4), dtype=np.float32),
        'rotation_valid': np.zeros((count, joints), dtype=np.bool_),
        'root_position_m': np.zeros((count, 3), dtype=np.float32),
        'root_valid': np.ones(count, dtype=np.bool_),
        'reference_positions_m': np.zeros((joints, 3), dtype=np.float32),
        'reference_world_quat': np.zeros((joints, 4), dtype=np.float32),
        'reference_valid': np.zeros(joints, dtype=np.bool_),
        'confidence': np.zeros((count, joints), dtype=np.float32),
        'confidence_valid': np.zeros((count, joints), dtype=np.bool_),
        'foot_contacts': np.full((count, 4), -1, dtype=np.int8),
        'foot_anchors_m': np.zeros((count, 4, 3), dtype=np.float32),
        'foot_anchor_valid': np.zeros((count, 4), dtype=np.bool_),
        'joints_world_m': np.zeros((count, joints, 3), dtype=np.float32),
    }
    arrays['delta_world_quat'][..., 0] = 1
    arrays['reference_world_quat'][..., 0] = 1
    saved = motion.capture_animation(armature)
    saved_object_basis = armature.matrix_basis.copy()
    old_frame = scene.frame_current, scene.frame_subframe
    max_translation, max_scale = 0., 0.
    try:
        data = armature.animation_data_create()
        data.action = action
        if slot:
            data.action_slot = slot
        data.use_nla = False
        data.action_blend_type, data.action_influence = 'REPLACE', 1.
        _frame_set(scene, frames[0])
        context.view_layer.update()
        unit = _unit_scale(scene)
        world = armature.matrix_world.copy()
        object_scale = _uniform_matrix(world)
        references, q, positions, rotations = _reference(armature, mapping, unit)
        mapped_names = set(mapping.values())
        bridge_bones = {bone.name for bone in armature.data.bones if bone.name not in mapped_names
                        and any(child.name in mapped_names for child in bone.children_recursive)}
        # The canonical root is sampled from evaluated hips in world space,
        # so it already includes the built-in ground control's rigid transform.
        from .previs_widgets import animated_master
        master = animated_master(armature) if mapping['hips'] == 'hips' and not armature.get('octap_custom_character') else None
        master_name = master.name if master and len(master.children) == 1 else None
        for key in mapping:
            index = motion_asset.JOINTS.index(key)
            arrays['reference_positions_m'][index] = positions[key]
            arrays['reference_world_quat'][index] = rotations[key]
            arrays['reference_valid'][index] = True
        for row, frame in enumerate(frames):
            _frame_set(scene, frame)
            context.view_layer.update()
            if np.max(np.abs(np.asarray(armature.matrix_world) - np.asarray(world))) > 1e-6:
                raise UnsupportedMotion('Animated object or parent transforms need a dedicated adapter')
            # A native control's translation is often an IK effector, not an
            # anatomical length change. Measure solved bones in that case.
            for bone in (() if native else armature.pose.bones):
                if bone.name in bridge_bones and bone.name != master_name:
                    local = bone.matrix_basis.to_quaternion().normalized()
                    if math.sqrt(local.x ** 2 + local.y ** 2 + local.z ** 2) > 1e-5:
                        raise UnsupportedMotion('Animated unmapped ancestor requires explicit mapping: ' + bone.name)
                location_m = bone.location.length * object_scale * unit
                scale_error = max(abs(v - 1.) for v in bone.scale)
                if bone.name not in (mapping['hips'], master_name):
                    max_translation = max(max_translation, location_m)
                    if location_m > TRANSLATION_NOISE_M:
                        raise UnsupportedMotion(f'Non-root bone translation is unsupported: {bone.name}, frame {frame:g}, {location_m:.8g} m')
                max_scale = max(max_scale, scale_error)
                if scale_error > SCALE_NOISE:
                    raise UnsupportedMotion(f'Animated bone scale is unsupported: {bone.name}, frame {frame:g}')
            for key, name in mapping.items():
                index = motion_asset.JOINTS.index(key)
                pose_world = world @ armature.pose.bones[name].matrix
                if native:
                    scale_error=max(abs(v-1.) for v in armature.pose.bones[name].matrix.to_scale())
                    max_scale=max(max_scale,scale_error)
                    if scale_error>.005:
                        raise UnsupportedMotion(f'Rigify 骨骼拉伸超出人体动作范围：{name}，第 {frame:g} 帧')
                current = q @ pose_world.to_quaternion()
                delta = (current @ rotations[key].inverted()).normalized()
                arrays['delta_world_quat'][row, index] = delta
                arrays['rotation_valid'][row, index] = True
                position = q @ (pose_world.translation * unit)
                arrays['joints_world_m'][row, index] = position
                if key == 'hips':
                    arrays['root_position_m'][row] = position
        _continuous_quaternions(arrays['delta_world_quat'], arrays['rotation_valid'])
        timing = {'sampling': 'single', 'fps_num': None, 'fps_den': None, 'source_start_s': float(frames[0] / fps),
                  'source_frames': frames.tolist(), 'source_fps': fps, 'source_pts_kind': 'action_sample_times'}
        if len(frames) > 1:
            steps = np.diff(arrays['timestamps_s'])
            if np.allclose(steps, steps[0], atol=1e-10, rtol=1e-7):
                rate = Fraction(float(1. / steps[0])).limit_denominator(1000000)
                timing.update(sampling='uniform', fps_num=rate.numerator, fps_den=rate.denominator)
            else:
                timing['sampling'] = 'variable'
        source_info = {'type': 'blender_action', 'sha256': str(action.get('octap_source_sha256', 'unknown')),
                       'take': action.name, 'importer': 'Blender ' + bpy.app.version_string,
                       'slot': slot.identifier if slot else 'legacy', 'frame_range': [float(frames[0]), float(frames[-1])],
                       **dict(source or {})}
        metadata = motion_asset.make_metadata(
            arrays, source=source_info, producer={'adapter': 'blender-fk', 'version': ADAPTER_VERSION},
            source_to_canonical={'origin_m': [0., 0., 0.], 'scale_to_m': unit, 'rotation_wxyz': list(q),
                                 'object_transform_baked': True, 'parent_transform_baked': True},
            timing=timing, processing={'smoothing': False, 'foot_lock': False, 'reference': 'VIRTUAL_CALIBRATED' if armature.get('octap_reference_pose') else 'BIND_REFERENCE',
                                      'rotation_source': 'evaluated_action', 'confidence_source': 'unknown', 'foot_contact_source': 'unknown'},
            coverage={'mapped_bones': mapping, 'omitted_bones': [b.name for b in armature.data.bones if b.name not in mapping.values()],
                      'joint_count': len(mapping), 'unsupported_features': [],
                      'numerical_noise': {'non_root_translation_max_m': max_translation, 'bone_scale_max': max_scale,
                                          'translation_tolerance_m': TRANSLATION_NOISE_M, 'scale_tolerance': SCALE_NOISE},
                      'source_rest_fingerprint': characters.rest_fingerprint(armature)})
        from .text_motion import carry_origin
        carry_origin(action, metadata)
        motion_asset.validate_asset(metadata, arrays)
        return metadata, arrays
    finally:
        motion.restore_animation(armature, saved)
        armature.matrix_basis = saved_object_basis
        scene.frame_set(old_frame[0], subframe=old_frame[1])
        context.view_layer.update()


def _mannequin_reference(armature, metadata, arrays, positions, rotations, valid_keys, mirror):
    """Align limbs once. A user calibration takes priority over automatic fitting."""
    if armature.get('octap_block_preset'):
        trunk = 'hips'
    elif armature.get('octap_weight_method') == 'Rigid segments':
        trunk = 'chest' if 'chest' in valid_keys else 'hips'
    elif armature.get('octap_adapted_arp'):
        trunk = None
    else:
        return {}
    if metadata.get('coverage', {}).get('source_rest_fingerprint') == characters.rest_fingerprint(armature):
        return {}

    if not armature.get('octap_reference_pose'):
        _align_limb_directions(arrays, positions, rotations, valid_keys, mirror)
    # Only a rigid chest shares a single torso rotation. An ARP copy keeps
    # the independently articulated spine and clavicles.
    if not trunk:
        return {}
    return dict.fromkeys(('spine', 'chest', 'upper_chest', 'neck', 'left_shoulder', 'right_shoulder'), trunk)


def _align_limb_directions(arrays, positions, rotations, valid_keys, mirror):
    source_rest = arrays['reference_positions_m']
    for side in ('left', 'right'):
        for parent, child in (('upper_arm', 'forearm'), ('forearm', 'hand'),
                              ('thigh', 'shin'), ('shin', 'foot')):
            key, end = f'{side}_{parent}', f'{side}_{child}'
            source_key, source_end = (motion._mirror_key(k) for k in (key, end)) if mirror else (key, end)
            if key not in positions or end not in positions or not {source_key, source_end} <= valid_keys:
                continue
            direction = Vector(source_rest[motion_asset.JOINTS.index(source_end)] -
                               source_rest[motion_asset.JOINTS.index(source_key)])
            if mirror:
                direction.x *= -1.
            target = positions[end] - positions[key]
            if min(direction.length, target.length) > 1e-7:
                rotations[key] = target.rotation_difference(direction) @ rotations[key]



def apply_asset(context, armature, metadata, arrays, mapping=None, *, name='OcTap · Motion v1',
                root_policy='PRESERVE', start_frame=1., target_fps=None, settings=None, diagnostics=None):
    """Bake a new FK Action and leave the original scene animation untouched.

    PRESERVE retains displacement relative to the reference pelvis, including
    the initial horizontal offset. RECENTER removes only that initial XY offset.
    The target reference placement remains authoritative when changing rigs.
    """
    motion_asset.validate_asset(metadata, arrays)
    action_name = name
    mapping = characters.validate_mapping(armature, mapping or characters.auto_mapping(armature))
    from . import previs_rigify
    if previs_rigify.generated(armature):
        motion.assert_fk_target(armature,mapping)
        with previs_rigify.fk_proxy(context,armature) as proxy:
            candidate=apply_asset(context,proxy,metadata,arrays,name=name,root_policy=root_policy,
                                  start_frame=start_frame,target_fps=target_fps,
                                  settings={**(settings or {}),'editable_motion':False},diagnostics=diagnostics)
            native=None
            try:
                motion._set_action(proxy,candidate)
                times=sorted({float(k.co.x) for c in action_curves(candidate,proxy.animation_data.action_slot)
                              for k in c.keyframe_points})
                native=previs_rigify.bake_from_actor(context,proxy,armature,times,name=name)
                for key in candidate.keys():
                    if key not in {'octap_target_fingerprint','octap_rotation_modes','octap_ground_travel'}:
                        native[key]=candidate[key]
                native.use_fake_user=True
                native['octap_settings']=json.dumps(settings or {})
                from .motion_curve_publish import publish_asset
                return publish_asset(context,armature,native,metadata,settings)
            except Exception:
                if native:bpy.data.actions.remove(native)
                raise
            finally:bpy.data.actions.remove(candidate)
    _assert_rigid_rig(armature, mapping)
    if root_policy not in {'PRESERVE', 'RECENTER'}:
        raise ValueError('Root policy must be PRESERVE or RECENTER')
    settings = dict(settings or {})
    speed, smooth = float(settings.get('speed', 1.)), float(settings.get('smooth', 0.))
    heading, ground = float(settings.get('heading', 0.)), float(settings.get('ground', 0.))
    manual_scale = float(settings.get('scale', 1.))
    if not all(math.isfinite(x) for x in (speed, smooth, heading, ground, manual_scale)):
        raise ValueError('Motion effects must be finite')
    if not .1 <= speed <= 4. or not 0. <= smooth <= 1. or manual_scale <= 0.:
        raise ValueError('Speed is 0.1–4, smoothing is 0–1 and scale must be positive')
    settings['smooth'] = smooth
    heading_q = Quaternion((0, 0, 1), heading)
    scene = context.scene
    fps = float(target_fps or scene.render.fps / scene.render.fps_base)
    if not math.isfinite(fps) or fps <= 0 or not math.isfinite(start_frame):
        raise ValueError('Target FPS and start frame must be finite; FPS must be positive')
    valid_keys = {key for i, key in enumerate(motion_asset.JOINTS) if arrays['reference_valid'][i]}
    if not all(key in valid_keys for key in characters.CORE):
        raise UnsupportedMotion('Motion v1 asset lacks core human channels')
    if not np.all(arrays['root_valid']):
        raise UnsupportedMotion('Missing root samples require an explicit completion policy')
    for key in mapping:
        source_key = motion._mirror_key(key) if settings.get('mirror') else key
        if source_key in valid_keys and not np.all(arrays['rotation_valid'][:, motion_asset.JOINTS.index(source_key)]):
            finger_completion = (source_key in motion_asset.JOINTS[22:] and
                metadata.get('processing', {}).get('finger_completion_policy') == 'short_gap_then_relaxed')
            if not finger_completion:
                raise UnsupportedMotion('Missing rotation samples require an explicit completion policy: ' + source_key)
    saved = motion.capture_animation(armature)
    old_frame = scene.frame_current, scene.frame_subframe
    output = None
    try:
        unit = _unit_scale(scene)
        world = armature.matrix_world.copy()
        references, q, positions, rotations = _reference(armature, mapping, unit)
        rigid_parents = _mannequin_reference(armature, metadata, arrays, positions, rotations,
                                             valid_keys, settings.get('mirror', False))
        target_positions = np.zeros((len(motion_asset.JOINTS), 3), dtype=np.float64)
        for key, value in positions.items():
            target_positions[motion_asset.JOINTS.index(key)] = value
        proportion = _leg_length(target_positions, set(mapping)) / _leg_length(arrays['reference_positions_m'], valid_keys) * manual_scale
        shared_origin = settings.get('shared_origin_world')
        if shared_origin is not None:
            if (armature.get('octap_base_body') not in {'BASE_1','BASE_2'} or
                    not metadata.get('processing',{}).get('shared_pair_origin')):
                raise ValueError('Shared placement requires a native body and shared-origin motion')
            shared_origin=Vector(shared_origin)
            if len(shared_origin)!=3 or not all(math.isfinite(v) for v in shared_origin):
                raise ValueError('Shared origin must be a finite world position')
            proportion=world.to_scale().x*unit*manual_scale
        target_root_world = world @ references['hips'].translation
        reference_root = Vector(arrays['reference_positions_m'][0])
        initial_offset = Vector(arrays['root_position_m'][0]) - reference_root
        initial_offset.z = 0
        object_rotation = world.to_quaternion()
        bones = sorted(armature.data.bones, key=lambda b: len(b.parent_recursive))
        pose_frames = []
        for row, timestamp in enumerate(arrays['timestamps_s']):
            canonical_offset = Vector(arrays['root_position_m'][row]) - reference_root
            if root_policy == 'RECENTER':
                canonical_offset -= initial_offset
            if settings.get('mirror'):
                canonical_offset.x *= -1
            if settings.get('in_place'):
                canonical_offset.x = canonical_offset.y = 0.
            root_world = target_root_world + (q.inverted() @ heading_q @ (canonical_offset * proportion)) / unit
            if shared_origin is not None:
                root_world=shared_origin+(q.inverted() @ heading_q @ (Vector(arrays['root_position_m'][row])*proportion))/unit
            root_world.z += ground
            root_local = world.inverted() @ root_world
            displacement = root_local - armature.data.bones[mapping['hips']].head_local
            desired = {}
            relaxed_fingers = []
            for key, name in mapping.items():
                source_key = motion._mirror_key(key) if settings.get('mirror') else key
                source_key = rigid_parents.get(key, source_key)
                index = motion_asset.JOINTS.index(source_key)
                if source_key not in valid_keys:
                    continue
                if not arrays['rotation_valid'][row, index]:
                    # Only explicitly allowed finger gaps reach this point.
                    # Rest is relative to the moving hand/parent, never world
                    # identity (which would freeze fingers while the hand turns).
                    relaxed_fingers.append(name)
                    continue
                delta = Quaternion(arrays['delta_world_quat'][row, index])
                if settings.get('mirror'):
                    delta = motion._reflect_rotation(delta)
                desired_world = q.inverted() @ heading_q @ delta @ rotations[key]
                desired[name] = object_rotation.inverted() @ desired_world
            if relaxed_fingers:
                inherited = motion._compose(armature, desired, mapping['hips'], displacement)
                for name in relaxed_fingers:
                    desired[name] = inherited[name].to_quaternion()
            pose_frames.append({'root': displacement, 'rotations': desired})
        timestamps = np.asarray(arrays['timestamps_s'], dtype=np.float64) / speed
        if len(timestamps) > 1:
            # Sample at the target display cadence; retain the exact final time,
            # never extrapolate or stretch a partial final frame. Matched source
            # grids pass through unchanged for lossless identity round trips.
            regular_count = int(math.floor((timestamps[-1] - timestamps[0]) * fps + 1e-8)) + 1
            sample_times = timestamps[0] + np.arange(regular_count, dtype=np.float64) / fps
            sample_times = sample_times[sample_times <= timestamps[-1] + 1e-9]
            if abs(sample_times[-1] - timestamps[-1]) < 1e-9:
                sample_times[-1] = timestamps[-1]
            elif sample_times[-1] < timestamps[-1]:
                sample_times = np.append(sample_times, timestamps[-1])
            same_grid = len(timestamps) == len(sample_times) and np.allclose(timestamps, sample_times, rtol=0, atol=1e-9)
            if not same_grid:
                roots = motion.motion_filters.cubic_resample(
                    np.asarray([pose['root'] for pose in pose_frames]), timestamps, sample_times)
                rotations_by_bone = {bone: motion.motion_filters.cubic_resample(
                    np.asarray([pose['rotations'][bone] for pose in pose_frames]),
                    timestamps, sample_times, quaternion=True) for bone in pose_frames[0]['rotations']}
                pose_frames = [{'root': Vector(roots[row]),
                    'rotations': {bone: Quaternion(values[row]) for bone, values in rotations_by_bone.items()}}
                    for row in range(len(sample_times))]
                timestamps = sample_times
        from . import motion_ground
        probabilities, evidence_note = motion_ground.contact_probabilities(metadata,timestamps,
            speed=speed,mirror=bool(settings.get('mirror')))
        quality = motion.process_motion_frames(armature, mapping, pose_frames, timestamps, settings,
            contact_probabilities=probabilities,diagnostics=diagnostics,scene=context.scene)
        quality['resampling'] = 'c1_hermite'
        quality['source_foot_lock'] = metadata.get('processing',{}).get('foot_lock',False)
        quality['target_foot_lock'] = quality['foot_lock']
        quality['source_contact_evidence'] = evidence_note
        if diagnostics is not None:
            diagnostics.update(timestamps_s=timestamps.tolist(),unit='metres',up_axis='world Z',
                floor_m=ground*unit,target_fingerprint=characters.rest_fingerprint(armature),processing=quality)
        output = bpy.data.actions.new(action_name)
        data = armature.animation_data_create()
        data.action, data.use_nla = output, False
        data.action_blend_type, data.action_influence = 'REPLACE', 1.
        previous = {}
        baked = {bone.name: np.empty((len(timestamps), 10), dtype=np.float32) for bone in bones}
        kimodo_root_only = metadata.get('producer', {}).get('adapter') == 'experimental_kimodo_soma30'
        path_fk = bool(metadata.get('processing', {}).get('motion_path'))
        for row, pose_frame in enumerate(pose_frames):
            matrices = motion._compose(armature, pose_frame['rotations'], mapping['hips'], pose_frame['root'])
            # Non-root local transforms are invariant to the common root
            # translation. Compute them near the reference origin, avoiding
            # float32 cancellation when a long clip travels across the scene.
            local_matrices = (motion._compose(armature, pose_frame['rotations'], mapping['hips'], Vector((0, 0, 0)))
                              if kimodo_root_only or path_fk else matrices)
            for bone in bones:
                sample = matrices if bone.name == mapping['hips'] else local_matrices
                kwargs = {'parent_matrix': sample[bone.parent.name], 'parent_matrix_local': bone.parent.matrix_local} if bone.parent else {}
                basis = bone.convert_local_to_pose(sample[bone.name], bone.matrix_local, invert=True, **kwargs)
                location, rotation, scale = basis.decompose()
                if path_fk:
                    # Path edits use rigid FK: _compose inherits each child
                    # head and constructs unit scale. Encode those invariants
                    # exactly, avoiding roundoff from large world placement.
                    # Source export still rejects authored translation/scale.
                    if bone.name != mapping['hips']:
                        location = Vector((0, 0, 0))
                    scale = Vector((1, 1, 1))
                if bone.name in previous and rotation.dot(previous[bone.name]) < 0:
                    rotation.negate()
                previous[bone.name] = rotation.copy()
                baked[bone.name][row] = (*location, *rotation, *scale)
        from .motion_adjustments import trim_indices
        trim_a,trim_b=trim_indices(len(timestamps),settings)
        baked={name:values[trim_a:trim_b] for name,values in baked.items()}
        output['octap_trim_offset_seconds']=float(timestamps[trim_a]-timestamps[0])*speed
        timestamps=timestamps[trim_a:trim_b]
        timestamps=timestamps-timestamps[0]
        frame_values = float(start_frame) + timestamps * fps
        write_action_samples(output, armature, frame_values, baked, ground_travel=True)
        output.use_fake_user = True
        output['octap_motion_schema'] = metadata['schema_version']
        output['octap_motion_reference_hash'] = metadata['reference_hash']
        output['octap_root_policy'] = root_policy
        output['octap_root_scale'] = proportion
        output['octap_settings'] = json.dumps(settings)
        output['octap_quality'] = json.dumps(quality)
        output['octap_contact_frames'] = quality['contact_frames']
        output['octap_contact_reach_limited'] = quality['reach_limited']
        output['octap_source_fps'] = fps
        output['octap_rotation_modes'] = json.dumps({bone.name: 'QUATERNION' for bone in bones})
        output['octap_target_fingerprint'] = characters.rest_fingerprint(armature)
    except Exception:
        if output is not None:
            bpy.data.actions.remove(output)
        raise
    finally:
        motion.restore_animation(armature, saved)
        scene.frame_set(old_frame[0], subframe=old_frame[1])
        context.view_layer.update()

    # The baking finally restored the original Action/slot before normalization.
    # This shared path is also used by background asset and thumbnail workers.
    try:
        from .text_motion import normalize_candidate
        normalize_candidate(context, armature, output, metadata)
        from .motion_curve_publish import publish_asset
        output = publish_asset(context, armature, output, metadata, settings)
    except Exception:
        bpy.data.actions.remove(output)
        raise
    return output
