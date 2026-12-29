"""Missing-depth continuation tied to one unchanged viewport request.

Existing jobs are observed, never repurposed or mutated. The user's P action
may request its missing depth once; the retry operator remains available for
an interrupted request. Pending state is session-only.
"""
import uuid
import bpy
from .geometry.cutout import encode_path, decode_path

_pending = {}
_generations = {}


def _key(context):
    window = getattr(context, 'window', None)
    return window.as_pointer() if window else 0


def generation(context):
    return _generations.setdefault(_key(context), 0)


def invalidate(context=None):
    """Called when a new stroke starts or the user cancels the current one."""
    from . import ai_jobs, body_progress
    keys = set(_pending) | set(_generations) if context is None else {_key(context)}
    for key in keys:
        _generations[key] = _generations.get(key, 0)+1
        entry = _pending.pop(key, None)
        body_progress.cancel(('perspective', key))
        if entry and entry.get('owned_job'):
            job = ai_jobs.find_job(entry['owned_job'])
            if job and job['status'] not in ai_jobs.TERMINAL:
                ai_jobs.cancel(job)


def remember(context, reference, path, *, thickness, edge_length, closure, explicit_corners=False):
    from . import ai_jobs
    from .body_ops import _captured_context, _guard_target
    key = _key(context)
    snapshot = dict(window=key, generation=generation(context), epoch=ai_jobs._epoch,
        scene=context.scene.session_uid, reference_uid=reference.session_uid,
        image_uid=reference.data.session_uid, image_size=list(reference.data.size),
        source_hash=ai_jobs.image_fingerprint(reference.data), path=encode_path(path),
        thickness=float(thickness), edge_length=float(edge_length), closure=bool(closure),
        explicit_corners=bool(explicit_corners))
    previous = _pending.get(key)
    if previous and {k: v for k, v in previous['snapshot'].items() if k != 'token'} == snapshot:
        return
    snapshot['token'] = uuid.uuid4().hex
    _pending[key] = dict(snapshot=snapshot, reference=reference,
                         guard=_guard_target(reference), override=_captured_context(context), busy=False)


def _validate(entry, context, *, final=False):
    from . import ai_jobs
    snapshot = entry['snapshot']
    if (_pending.get(snapshot['window']) is not entry
            or snapshot['generation'] != _generations.get(snapshot['window'], 0)
            or snapshot['epoch'] != ai_jobs._epoch
            or context.scene.session_uid != snapshot['scene']):
        raise ValueError('原透视选区已改变，请重新圈选')
    entry['guard'](final)
    reference = entry['reference']
    if reference.data.session_uid != snapshot['image_uid']:
        raise ValueError('原图已改变，请重新圈选')
    if final and ai_jobs.image_fingerprint(reference.data) != snapshot['source_hash']:
        raise ValueError('原图内容已改变，请重新圈选')
    return reference


def available(context):
    entry = _pending.get(_key(context))
    _refresh_owned(entry)
    if not entry or entry.get('busy') or getattr(context, 'mode', None) != 'OBJECT':
        return False
    try:
        reference = _validate(entry, context)
        return context.active_object == reference
    except (ReferenceError, ValueError, AttributeError):
        return False


def _refresh_owned(entry):
    """Worker failure may happen before cooperative geometry preparation starts."""
    if entry and entry.get('busy') and entry.get('owned_job'):
        from . import ai_jobs
        job = ai_jobs.find_job(entry['owned_job'])
        if job and job['status'] in {'FAILED','STALE','CANCELLED'}:
            entry['busy'] = False


def _queue_existing(context, entry, payload):
    from .perspective_ops import queue_face
    reference = _validate(entry, context, final=True)
    snapshot = entry['snapshot']
    entry['busy'] = True
    try:
        return queue_face(context, reference, decode_path(snapshot['path']), depth=payload,
            thickness=snapshot['thickness'], edge_length=snapshot['edge_length'], closure=snapshot['closure'],
            explicit_corners=snapshot['explicit_corners'],
            on_success=lambda: _finish(entry, success=True),
            on_error=lambda exc: _finish(entry), on_cancel=lambda: _finish(entry))
    except Exception:
        _finish(entry)
        raise


def _finish(entry, *, success=False):
    """A completed/failed geometry preparation cannot leave its button locked."""
    key = entry['snapshot']['window']
    if _pending.get(key) is entry:
        if success:
            _pending.pop(key)
        else:
            entry['busy'] = False


def _watch_existing(entry, job_id):
    """Observe another valid action without changing its receiver or identity."""
    from . import ai_jobs
    from .feedback import publish
    from .reference_ai import DepthSample
    def poll():
        try:
            with bpy.context.temp_override(**entry['override']):
                _validate(entry, bpy.context, final=False)
                job = ai_jobs.find_job(job_id)
                if not job or job['status'] in {'FAILED', 'STALE', 'CANCELLED'}:
                    raise ValueError('深度任务未完成；请重新圈选后重试')
                if job['status'] != 'SUCCEEDED':
                    return .1
                _queue_existing(bpy.context, entry, DepthSample(job))
        except (ValueError, ReferenceError, OSError, KeyError) as exc:
            entry['busy'] = False
            publish(str(exc), outcome='rejected')
        return None
    bpy.app.timers.register(poll, first_interval=.1)


def request(context, *, explicit=True):
    from .licensing import require_active
    require_active()
    from . import ai_jobs
    from .perspective_ops import cached_depth_payload, request_covers_path
    entry = _pending.get(_key(context))
    if not entry:
        raise ValueError('请先圈选需要校正的面')
    _refresh_owned(entry)
    if entry.get('busy'):
        return '正在处理原选区'
    reference = _validate(entry, context, final=True)
    snapshot = entry['snapshot']
    path = decode_path(snapshot['path'])
    payload = cached_depth_payload(reference, path)
    if payload is not None:
        _queue_existing(context, entry, payload)
        return '复用已有深度'
    for job in reversed(ai_jobs.JOBS):
        if (job.get('operation') == 'depth' and job['status'] not in ai_jobs.TERMINAL
                and job.get('image_fingerprint') == snapshot['source_hash']
                and ai_jobs.depth_settings_match(job)
                and request_covers_path(job.get('auto_request') or {}, path, snapshot['image_size'])):
            entry['busy'] = True
            _watch_existing(entry, job['job_id'])
            return '等待已有深度任务'
    request = dict(path_uv=decode_path(snapshot['path']), shape='FLAT', alpha_threshold=.1,
        fine_outline=True, edge_length=snapshot['edge_length'], closure=snapshot['closure'],
        perspective_retry=dict(snapshot))
    if explicit:
        job = ai_jobs.enqueue('depth', reference, auto_request=request, explicit=True)
    else:
        from .adaptive_ops import enqueue_depth
        job = enqueue_depth(reference,request)
    entry.update(busy=True, owned_job=job['job_id'])
    return '深度完成后重试原选区'


def resume_perspective_retry(context, job, prepared=None):
    """Receiver for this retry's own job, inside commit_reference_ai's Undo."""
    from .reference_ai import DepthSample
    from .perspective_ops import create_face
    snapshot = (job.get('auto_request') or {}).get('perspective_retry')
    if not snapshot or job.get('operation') != 'depth' or job.get('status') != 'READY_TO_IMPORT':
        raise ValueError('透视重试任务已失效')
    entry = _pending.get(snapshot['window'])
    if not entry or entry['snapshot'] != snapshot or entry.get('owned_job') != job['job_id']:
        raise ValueError('原透视选区已改变，请重新圈选')
    reference = _validate(entry, context, final=True)
    try:
        result = create_face(context, reference, decode_path(snapshot['path']), depth=DepthSample(job),
            thickness=snapshot['thickness'], edge_length=snapshot['edge_length'],
            closure=snapshot['closure'],explicit_corners=snapshot['explicit_corners'], prepared=prepared)
    except Exception:
        _finish(entry)
        raise
    _pending.pop(snapshot['window'], None)
    return result


def prepare_retry_apply(context, job):
    """Prepare a ready retry cooperatively, then use the existing AI Undo seam."""
    from . import ai_jobs, body_progress
    from .reference_ai import DepthSample, validate_target
    from .perspective_ops import prepare_face_steps
    if job.get('_perspective_task'):
        return job['_perspective_task']
    snapshot = job['auto_request']['perspective_retry']
    entry = _pending.get(snapshot['window'])
    if not entry or entry['snapshot'] != snapshot or entry.get('owned_job') != job['job_id']:
        raise ValueError('原透视选区已改变，请重新圈选')
    reference = _validate(entry, context, final=True)
    override = dict(entry['override'])
    def validate(final):
        _validate(entry, bpy.context, final=final)
        if job['status'] != 'READY_TO_IMPORT':
            raise ValueError('透视任务已取消或过期')
        if final:
            validate_target(job)
    def commit(token):
        with bpy.context.temp_override(**override):
            result = bpy.ops.isb.commit_reference_ai('EXEC_DEFAULT', True,
                job_id=job['job_id'], prepared_token=token)
            if result != {'FINISHED'}:
                raise ValueError('单面未生成，已保留原图')
        job.pop('_perspective_task', None)
    def error(exc):
        job.pop('_perspective_task', None)
        _finish(entry)
        if job['status'] not in ai_jobs.TERMINAL:
            ai_jobs.change(job, 'FAILED', str(exc))
        from .feedback import publish
        publish(str(exc), outcome='rejected')
    def cancel():
        job.pop('_perspective_task', None)
        _finish(entry)
    job['_perspective_task'] = body_progress.start(prepare_face_steps(context, reference,
        decode_path(snapshot['path']), depth=DepthSample(job), thickness=snapshot['thickness'],
        edge_length=snapshot['edge_length'], closure=snapshot['closure'],explicit_corners=snapshot['explicit_corners']),
        key=('perspective', snapshot['window']), name=reference.name, validate=validate,
        commit=commit, on_error=error, on_cancel=cancel, context=override)
    return job['_perspective_task']


class ISB_OT_retry_perspective_depth(bpy.types.Operator):
    bl_idname = 'isb.retry_perspective_depth'
    bl_label = '补算深度后重试'
    bl_description = '仅为原选区补算一次深度；已有结果或在途任务会复用'
    bl_options = {'INTERNAL'}

    @classmethod
    def poll(cls, context):
        return available(context)

    def execute(self, context):
        try:
            message = request(context)
            self.report({'INFO'}, message)
            return {'FINISHED'}
        except Exception as exc:
            from .error_reporting import report_error
            report_error(self, exc)
            return {'CANCELLED'}
