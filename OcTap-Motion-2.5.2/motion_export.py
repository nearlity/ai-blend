"""Shared strict export with bounded roundoff for our managed baked Actions."""
import math


def export_action_asset(context, armature, action, **options):
    """Do not discard authored scale; tolerate measured managed-rig roundoff.

    FBX rest matrices can leave tiny scale channels when Blender decomposes our
    baked pose matrices. Both curve keys/handles and evaluated samples must stay
    within the existing 0.01% bound. Other unsupported motion still fails.
    """
    from . import motion_asset_blender as adapter
    from .compat import action_curves
    try:
        return adapter.export_action_asset(context, armature, action, **options)
    except adapter.UnsupportedMotion as exc:
        managed = armature.get('octap_library_character_id') and action.get('octap_motion_schema')
        if not managed or not str(exc).startswith('Animated bone scale is unsupported:'):
            raise
        slot = adapter._resolve_slot(armature, action, options.get('slot_identifier'))
        scales = [curve for curve in action_curves(action, slot, require_slot=True)
                  if curve.data_path.startswith('pose.bones[') and curve.data_path.endswith('.scale')]
        values = (float(value[1]) for curve in scales for point in curve.keyframe_points
                  for value in (point.co, point.handle_left, point.handle_right))
        if any(not math.isfinite(value) or abs(value - 1.) > 1e-4 for value in values):
            raise
        previous = adapter.SCALE_NOISE
        try:
            adapter.SCALE_NOISE = max(previous, 1e-4)
            metadata, arrays = adapter.export_action_asset(context, armature, action, **options)
        finally:
            adapter.SCALE_NOISE = previous
        metadata.setdefault('processing', {})['export_scale_roundoff'] = {
            'original_tolerance': previous, 'scale_tolerance': 1e-4,
            'reason': 'managed retarget matrix decomposition; scale keys and samples bounded'}
        return metadata, arrays


def retarget(context, source, target, action, settings=None):
    """Use the shared export guard before the unchanged canonical retargeter."""
    import numpy as np
    from . import motion, motion_asset_blender
    settings = dict(settings or {})
    if action is None:
        raise ValueError('来源动作没有可读取的关键帧')
    requested = action
    if action.get('octap_curve_version'):
        from .motion_curve_publish import enabled
        from .previs_keyframe_reduce import slot_signature
        settings.setdefault('editable_motion',enabled(context.scene))
        solved = action.get('octap_dense_action')
        if not solved and source.get('octap_sparse_action') == action:
            solved = source.get('octap_dense_action')
        # Only untouched paired takes can bypass an earlier approximation.
        if (solved and len(solved.slots)==len(action.slots)==1 and not action.get('octap_agent_source_action')
                and slot_signature(action, action.slots[0])==action.get('octap_sparse_signature')
                and slot_signature(solved, solved.slots[0])==action.get('octap_solved_signature')):
            action = solved
    fps = float(action.get('octap_source_fps', context.scene.render.fps / context.scene.render.fps_base))
    key_times = [float(point.co.x) for curve in motion._action_curves(action, source)
                 for point in curve.keyframe_points]
    if not key_times:
        raise ValueError('来源动作槽没有可读取的关键帧')
    source_start, source_end = min(key_times), max(key_times)
    start = max(source_start, float(settings.get('start_frame', source_start)))
    end = min(source_end, float(settings.get('end_frame', source_end)))
    if not math.isfinite(fps) or fps <= 0 or not math.isfinite(start + end) or end < start:
        raise ValueError('动作时间范围或帧率无效')
    count = math.ceil(end - start) + 1
    if count > 36000:
        raise ValueError('动作超过36000帧，请先截取片段')
    samples = np.minimum(start + np.arange(count, dtype=float), end)
    metadata, arrays = export_action_asset(context, source, action,
        mapping=settings.get('source_mapping'), frames=samples, fps=fps)
    output = motion_asset_blender.apply_asset(context, target, metadata, arrays,
        mapping=settings.get('target_mapping'), name='OcTap · ' + action.name,
        root_policy='RECENTER', settings=settings)
    output['octap_source_action'] = requested.name
    output['octap_retarget_sampled_action'] = action.name
    output['octap_source_range'] = [start, end]
    return output
