"""Serial native-asset jobs, independent of the user's foreground job id."""
from pathlib import Path
import os
import time

from . import asset_library, jobs
from .storage import atomic_json

_active = {}
_callbacks = {}
_paused = set()
_waiting = {}
WORKER_TIMEOUT_SECONDS = 600


def writer_binary(configured='', current=''):
    candidates = [configured,
                  'C:/Program Files/Blender Foundation/Blender 4.5/blender.exe', current]
    for path in candidates:
        if path and Path(path).is_file():
            return str(Path(path).resolve())
    raise ValueError('找不到资产写入用 Blender')


def start(root, writer_exe, on_done=None, *, resume=True):
    """Drain queued requests one worker at a time. Failed requests do not stall it."""
    base = asset_library.root(root)
    key = str(base)
    if resume:
        _paused.discard(key)
    if key in _paused:
        return None
    if on_done is not None:
        _callbacks[key] = on_done
    if key in _active:
        return _active[key]
    # Thumbnail rendering waits for managed foreground tasks to release the GPU.
    if any(task.get('lane') in ('library', 'foreground')
           for task in jobs._running.values()):
        import bpy
        if key not in _waiting:
            def later():
                _waiting.pop(key, None)
                start(base, writer_exe, resume=False)
                return None
            _waiting[key] = later
            bpy.app.timers.register(later, first_interval=1.)
        return None
    # An old Blender window must not claim a request it cannot submit. Recheck
    # again in new_job so an install racing this preflight is still rejected.
    from . import version_guard
    version_guard.stamp()
    request = asset_library.claim_next(base)
    if request is None:
        return None
    try:
        folder = jobs.new_job('asset_library', {'library_root': str(base), 'request': request})
        asset_library.update_request(request['id'], {'job_id': folder.name}, base)
    except Exception as exc:
        asset_library.update_request(request['id'], {'status':'failed', 'error':str(exc), 'owner_pid':0}, base)
        raise
    command = [writer_exe, '--background', '--factory-startup', '--disable-autoexec',
               '--python-exit-code', '1', '--python', str(Path(__file__).with_name('asset_worker.py')),
               '--', '--job', str(folder / 'job.json')]

    started = time.monotonic()
    timed_out = [False]

    def done(result, job_folder):
        _active.pop(key, None)
        if timed_out[0]:
            result = dict(result, ok=False, state='failed', message='入库超时，可重试')
            atomic_json(Path(job_folder) / 'result.json', result)
        status = ('cancelled' if result.get('state') == 'cancelled' else
                  'complete' if result.get('ok') else
                  'skipped' if result.get('state') == 'skipped' else
                  'cancelled' if result.get('state') == 'cancelled' else 'failed')
        changes = {'status': status, 'owner_pid': 0,
                   'assets': [item['id'] for item in result.get('assets', [])],
                   'error': '' if result.get('ok') else result.get('message', '入库未完成'),
                   'message': result.get('message', '')}
        asset_library.update_request(request['id'], changes, base)
        callback = _callbacks.get(key)
        try:
            if callback:
                callback(result, job_folder)
        except Exception as exc:
            atomic_json(Path(job_folder) / 'refresh_error.json', {'message': str(exc)})
        finally:
            start(base, writer_exe, resume=False)

    try:
        job_id = jobs.launch(folder, command, done, lane='library')
        _active[key] = job_id
        # A surviving child remains the owner if its parent Blender is interrupted.
        owner = jobs._running.get(job_id, {}).get('process')
        if owner:
            asset_library.update_request(request['id'], {'owner_pid': owner.pid}, base)
        import bpy
        def watchdog():
            if _active.get(key) != job_id:
                return None
            if time.monotonic() - started >= WORKER_TIMEOUT_SECONDS:
                timed_out[0] = True
                jobs.cancel(job_id)
                return None
            return 1.
        bpy.app.timers.register(watchdog, first_interval=1.)
        return job_id
    except Exception as exc:
        asset_library.update_request(request['id'], {'status': 'failed', 'error': str(exc), 'owner_pid': 0}, base)
        raise


def status(root):
    base = asset_library.root(root)
    items = asset_library.pending(base, statuses=('queued', 'running', 'complete', 'failed', 'skipped', 'cancelled'))
    counts = {name: sum(item.get('status') == name for item in items)
              for name in ('queued', 'running', 'complete', 'failed', 'skipped', 'cancelled')}
    return {'counts': counts, 'active_job': _active.get(str(base)), 'requests': items}


def cancel(root):
    key = str(asset_library.root(root))
    _paused.add(key)
    job_id = _active.get(key)
    if job_id:
        jobs.cancel(job_id)
    return job_id
