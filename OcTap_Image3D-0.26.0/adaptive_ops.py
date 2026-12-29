"""One drawing workflow: local alpha in Free, foreground/depth when selected.

Shape names describe geometry, not semantic classes. Foreground extraction and
geometry have separate undo steps; completed background work survives a failed
follow-up. The source file and any existing mesh are never replaced by a retry.
"""
import math

import bpy

from . import ai_jobs
from .geometry.cutout import encode_path, normalize_path


LOCAL_SHAPES = {'DEPTH_SOLID': 'SOLID', 'DEPTH_SYMMETRIC': 'BALLOON', 'SYMMETRIC': 'BALLOON'}
_pending = {}


def cancel_pending(*_args):
    for callback, job in list(_pending.items()):
        if bpy.app.timers.is_registered(callback):
            bpy.app.timers.unregister(callback)
        job['adaptive_local_pending'] = False
        job['adaptive_followup_error'] = '撤销、切换工程或停用插件；后续剪出已取消'
    _pending.clear()


def register():
    bpy.app.handlers.persistent(cancel_pending)
    for handlers in (bpy.app.handlers.load_pre, bpy.app.handlers.undo_pre):
        if cancel_pending not in handlers:
            handlers.append(cancel_pending)


def unregister():
    cancel_pending()
    for handlers in (bpy.app.handlers.load_pre, bpy.app.handlers.undo_pre):
        if cancel_pending in handlers:
            handlers.remove(cancel_pending)


def _settings(use_depth):
    from .terrain_ops import depth_settings_snapshot
    prefs = ai_jobs.preferences()
    if use_depth:
        return depth_settings_snapshot()
    return dict(quality=prefs.ai_depth_quality, runtime_root=prefs.runtime_root,
                gpu=prefs.ai_use_gpu)


def validate_settings(request):
    if request.get('adaptive_epoch') != ai_jobs._epoch:
        raise ValueError('已撤销或切换工程，剪出任务已过期')
    if request.get('adaptive_settings') != _settings(request.get('adaptive_use_depth', True)):
        raise ValueError('AI 档位或环境已改变，请重新剪出')


def _depth_available():
    from . import runtime_status
    from .ai_ops import effective_pro_root
    prefs = ai_jobs.preferences()
    if prefs.ai_depth_quality == 'FREE':
        return False
    if prefs.ai_depth_quality == 'PRO':
        state = runtime_status.get_pro_status(effective_pro_root(prefs))
        return bool(prefs.ai_use_gpu and state['depth']['installed'] and state['depth']['state'] not in {'invalid','unknown'})
    state = runtime_status.get_status(bpy.path.abspath(prefs.runtime_root))
    return bool(state['depth']['installed'] and state['depth']['state'] not in {'invalid','unknown'}
                and (prefs.ai_depth_quality != 'HIGH' or state.get('high_depth')))


def _local(context, reference, request):
    shape = LOCAL_SHAPES.get(request['shape'], request['shape'])
    result = bpy.ops.isb.create_shape('EXEC_DEFAULT', True, reference_name=reference.name,
        path_uv=encode_path(request['path_uv']), shape=shape,
        edge_length=request['edge_length'], alpha_threshold=request['alpha_threshold'],
        fine_outline=request['fine_outline'], thickness=request['thickness'],
        inflate=request.get('inflate', -1.), closure=bool(request.get('closure')))
    if result != {'FINISHED'}:
        raise ValueError('剪出未完成，请检查轮廓或调整网格边长')
    return context.active_object


def enqueue_depth(reference, request):
    """Capture this request anew, reusing only an identical verified AI asset."""
    from .adaptive_depth_cache import materialize_depth_result, reuse_depth_result
    job = ai_jobs.enqueue('depth', reference, auto_request=dict(request))
    cached = reuse_depth_result(job, getattr(ai_jobs, 'JOBS', ()))
    if cached is not None:
        try:
            result = materialize_depth_result(job, cached)
            ai_jobs.validate_result(job, result)
        except (OSError, ValueError, TypeError, KeyError):
            pass
        else:
            job['result'] = result
            job['cached_depth_job'] = cached['job_id']
            job['provider'] = cached.get('provider', job.get('provider', 'auto'))
            ai_jobs.change(job, 'READY_TO_IMPORT', '正在应用')
    return job


def enqueue(reference, request, *, use_depth=True):
    """Queue an immutable shape/body recipe using the terrain chain's safeguards."""
    from .licensing import require_active
    require_active()
    from .reference_ai import discard_speculative
    from .shape_ops import image_pixels, reference_frame
    from .terrain_ops import needs_background
    from .background_threshold import current_threshold
    reference_frame(reference)
    if ai_jobs.preferences().ai_depth_quality == 'FREE':
        raise ValueError('极快不调用 AI；请选择 Fast、Basic 或 Pro')
    if use_depth and not _depth_available():
        raise ValueError('所选深度模型未就绪；请检查模型设置，或显式选择极快按本地轮廓生成')
    alpha = image_pixels(reference.data)['alpha']
    background = needs_background(alpha, current_threshold(reference) is not None)
    request = dict(request, adaptive_chain=True, adaptive_use_depth=bool(use_depth),
                   adaptive_epoch=ai_jobs._epoch, adaptive_settings=_settings(use_depth))
    discard_speculative(reference)
    if not background and not use_depth:
        return _local(bpy.context, reference, request)
    if background:
        return ai_jobs.enqueue('background', reference, auto_request=request)
    return enqueue_depth(reference, request)


def start(context, reference, path_uv, *, shape='BALLOON', thickness=.06,
          edge_length=None, alpha_threshold=None, fine_outline=None, closure=False):
    from .licensing import require_active
    require_active()
    from .shape_ops import reference_frame, SHAPE_INFLATE
    reference_frame(reference)
    if shape not in {'FLAT', 'SOLID', 'BALLOON', 'SYMMETRIC', 'DEPTH_SOLID', 'DEPTH_SYMMETRIC'}:
        raise ValueError('剪出模式无效')
    thickness = float(thickness)
    if not math.isfinite(thickness) or not 0 <= thickness <= 100:
        raise ValueError('厚度超出范围')
    prefs = ai_jobs.preferences()
    strength = min(100., thickness / .06)
    local_shape = LOCAL_SHAPES.get(shape, shape)
    request = dict(path_uv=[list(p) for p in normalize_path(path_uv)], shape=shape,
        thickness=thickness, edge_length=prefs.edge_length if edge_length is None else edge_length,
        alpha_threshold=prefs.alpha_threshold if alpha_threshold is None else alpha_threshold,
        fine_outline=prefs.fine_outline if fine_outline is None else fine_outline,
        inflate=SHAPE_INFLATE.get(local_shape, .6) * strength if local_shape == 'BALLOON' else SHAPE_INFLATE.get(local_shape, 0.),
        depth_strength=strength, adaptive=True, closure=bool(closure),
        normal_only=shape in {'FLAT', 'SOLID'})
    from .runtime_actions import drawing_uses_depth
    if not drawing_uses_depth(prefs.ai_depth_quality, _depth_available()):
        return _local(context, reference, request)
    # Flat/solid use the selected model's normals without displacing geometry.
    return enqueue(reference, request)


def _defer_local(context, job, reference, request):
    """Leave the background UNDO operator before committing the local mesh."""
    from .body_ops import _captured_context
    override = _captured_context(context)
    scene = context.scene
    reference_uid, image_uid = reference.session_uid, reference.data.session_uid
    fingerprint = ai_jobs.image_fingerprint(reference.data)
    job['adaptive_local_pending'] = True
    def commit():
        try:
            validate_settings(request)
            if (job['status'] != 'SUCCEEDED' or reference.session_uid != reference_uid
                    or reference.data.session_uid != image_uid
                    or ai_jobs.image_fingerprint(reference.data) != fingerprint
                    or reference.name not in scene.objects):
                raise ValueError('参考图或任务已改变，剪出已取消')
            with bpy.context.temp_override(**override):
                if bpy.context.scene != scene or bpy.context.mode != 'OBJECT':
                    raise ValueError('场景或模式已改变，请重新剪出')
                result = _local(bpy.context, reference, request)
            job['adaptive_local_complete'] = result.name
            ai_jobs.change(job, 'SUCCEEDED', '去背景与剪出完成；可分别撤销')
        except Exception as exc:
            job['adaptive_followup_error'] = str(exc)
            ai_jobs.change(job, 'SUCCEEDED', '去背景已保留；剪出未继续：' + str(exc))
        finally:
            job['adaptive_local_pending'] = False
            _pending.pop(commit, None)
            ai_jobs.save_record(job)
        return None
    _pending[commit] = job
    bpy.app.timers.register(commit, first_interval=.01)


def continue_after_background(context, job, reference):
    request = job.get('auto_request', {})
    if job['operation'] != 'background' or not request.get('adaptive_chain'):
        return None
    if job.get('adaptive_followup_job'):
        return ai_jobs.find_job(job['adaptive_followup_job'])
    if job.get('adaptive_local_complete') or job.get('adaptive_local_pending'):
        return None
    validate_settings(request)
    if context.scene.session_uid != request['scene_session_uid']:
        raise ValueError('请切回发起任务的场景')
    if not request.get('adaptive_use_depth', True):
        _defer_local(context, job, reference, request)
        result = None
    else:
        result = enqueue_depth(reference, request)
        job['adaptive_followup_job'] = result['job_id']
    ai_jobs.save_record(job)
    return result
