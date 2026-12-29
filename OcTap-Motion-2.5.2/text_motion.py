"""Verified text origin and bounded normalization of newly created FK Actions."""
import hashlib
import json
import math

_TRANSLATION_LIMIT_M = 2e-6
_ADAPTER = 'experimental_kimodo_soma30'


def origin(metadata):
    producer = metadata.get('producer', {})
    if producer.get('adapter') == _ADAPTER:
        source = metadata.get('source', {})
        request = metadata.get('processing', {}).get('text_request', {})
        identity = hashlib.sha256(json.dumps([
            source.get('sha256', ''), source.get('root_stream_sha256', ''),
            source.get('take', ''), producer.get('seed', 42), request.get('job_id', '')
        ], ensure_ascii=False).encode('utf-8')).hexdigest()
        return {'result_id': identity, 'adapter': _ADAPTER,
                'prompt': source.get('take', ''), 'seed': producer.get('seed', 42),
                'requested_duration': request.get('duration', 0),
                'root_policy': metadata.get('processing', {}).get('kimodo_authoring', {}).get('root_policy', 'RECENTER'),
                'job_id': request.get('job_id', '')}
    info = metadata.get('processing', {}).get('text_generation', {})
    if (producer.get('adapter') == 'blender-fk' and isinstance(info, dict)
            and info.get('contract') == 'exported_root_only_v1'
            and info.get('adapter') == _ADAPTER and len(info.get('result_id', '')) == 64):
        return dict(info)
    return {}


def root_policy(metadata):
    return 'PRESERVE' if origin(metadata).get('root_policy') == 'PRESERVE' else 'RECENTER'


def action_origin(action):
    try:
        info = json.loads(action.get('octap_text_origin', '{}')) if action else {}
        return info if isinstance(info, dict) and info.get('adapter') == _ADAPTER and len(info.get('result_id', '')) == 64 else {}
    except (ValueError, TypeError):
        return {}


def carry_origin(action, metadata):
    # Called only AFTER strict export has verified the actual current animation.
    info = action_origin(action)
    if info:
        metadata.setdefault('processing', {})['text_generation'] = dict(info, contract='exported_root_only_v1')


def normalize_candidate(context, rig, action, metadata):
    """Remove bounded FK decomposition noise from a proven new Kimodo Action.

    Callers own the new candidate. All source, rig and channel checks complete
    before any curve is edited; the formal export tolerance remains unchanged.
    """
    info = origin(metadata)
    if not info:
        return
    from . import characters, motion_asset_blender as adapter, compat
    if action.get('octap_motion_reference_hash') != metadata['reference_hash']:
        raise ValueError('生成动作来源不一致，已保留原动作')
    if action.get('octap_target_fingerprint') != characters.rest_fingerprint(rig):
        raise ValueError('生成动作与目标骨架不一致，已保留原动作')
    if action.library is not None:
        raise ValueError('不能修改链接的动作')
    import bpy
    if any(getattr(getattr(obj, 'animation_data', None), 'action', None) == action
           for obj in bpy.data.objects):
        raise ValueError('候选动作已挂载，不能进行生成清理')
    mapping = characters.validate_mapping(rig, characters.auto_mapping(rig))
    meters = adapter._uniform_matrix(rig.matrix_world) * adapter._unit_scale(context.scene)
    slot = adapter._resolve_slot(rig, action)
    curves = list(compat.action_curves(action, slot, require_slot=True))
    edits = []
    maximum = 0.0
    for bone in rig.pose.bones:
        if bone.name == mapping['hips']:
            continue
        path = bone.path_from_id('location')
        channels = [curve for curve in curves if curve.data_path == path]
        if len(channels) != 3 or {curve.array_index for curve in channels} != {0, 1, 2}:
            raise ValueError('生成动作的位置通道不完整：' + bone.name)
        channels.sort(key=lambda curve: curve.array_index)
        counts = {len(curve.keyframe_points) for curve in channels}
        if len(counts) != 1 or not next(iter(counts)):
            raise ValueError('生成动作的位置采样不一致：' + bone.name)
        if any(curve.modifiers or any(point.interpolation != 'LINEAR'
                                     for point in curve.keyframe_points) for curve in channels):
            raise ValueError('生成动作的位置曲线已修改：' + bone.name)
        for index in range(len(channels[0].keyframe_points)):
            points = [curve.keyframe_points[index] for curve in channels]
            if len({float(point.co.x) for point in points}) != 1:
                raise ValueError('生成动作的位置采样未对齐：' + bone.name)
            for field in ('co', 'handle_left', 'handle_right'):
                values = [getattr(point, field) for point in points]
                if not all(math.isfinite(float(value)) for vector in values for value in vector):
                    raise ValueError('生成动作包含无效位置：' + bone.name)
                distance = math.sqrt(sum(float(vector.y) ** 2 for vector in values)) * meters
                maximum = max(maximum, distance)
                if distance > _TRANSLATION_LIMIT_M:
                    raise ValueError('生成动作含非根位移，超出浮点余量：' + bone.name)
            edits.extend(points)
    # Hips, rotation, scale and the user's existing Actions are never edited.
    for point in edits:
        point.co.y = 0.0
        point.handle_left.y = 0.0
        point.handle_right.y = 0.0
    for curve in curves:
        if curve.data_path.endswith('.location') and curve.data_path != rig.pose.bones[mapping['hips']].path_from_id('location'):
            curve.update()
    report = {'max_nonroot_translation_m': maximum, 'limit_m': _TRANSLATION_LIMIT_M,
              'result_id': info['result_id']}
    action['octap_text_translation_cleanup'] = json.dumps(report)
    action['octap_text_origin'] = json.dumps(info, ensure_ascii=False)
    return report

