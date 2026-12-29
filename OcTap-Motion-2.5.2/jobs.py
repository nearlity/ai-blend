"""Owned external workers; never terminate unrelated Blender or GPU processes."""
import os
import json
from pathlib import Path
import re
import subprocess
import time
import traceback
import uuid
from .storage import data_root, atomic_json, read_json

_running={}
_callbacks={}


def _worker_status(path):
    """Malformed worker metadata must not stop Blender's shared polling timer."""
    data = read_json(path, {})
    if not isinstance(data, dict) or not isinstance(data.get('state', ''), str):
        return {}
    for field in ('message', 'stage'):
        if field in data and not isinstance(data[field], str):
            data.pop(field)
    return data


def _installer_pending(folder):
    # A damaged marker does not establish that Windows Setup has exited.
    path = folder / 'external-installer.json'
    if not path.is_file():
        return False
    marker = read_json(path, None)
    return not isinstance(marker, dict) or marker.get('active') is not False


def _final_status(data):
    state = data.get('state', '')
    if state in {'cancelled', 'canceled'}:
        return dict(data, ok=False, state='cancelled')
    if (('ok' in data and not isinstance(data['ok'], bool)) or
            (data.get('ok') is False and state in {'complete', 'completed', 'success'}) or
            (data.get('ok') is True and state in {'failed', 'error', 'interrupted'})):
        return dict(data, ok=False, state='failed', message='任务状态冲突，已保留任务文件')
    return data


def record_render_failure(folder, *, stage, error, settings=None, returncode=None, next_step=None):
    """Keep one render attempt identifiable even if Blender never wrote a result."""
    folder = Path(folder)
    result = read_json(folder / 'result.json', {}) or {}
    if not isinstance(result, dict):
        result = {}
    cause = str(error).strip() or type(error).__name__
    result.update(ok=False, state='failed', stage=stage, reason=cause, message=cause,
                  next_step=next_step or result.get('next_step') or '导出本次渲染日志。')
    if returncode is not None:
        result['returncode'] = returncode
    atomic_json(folder / 'result.json', result)
    if isinstance(error, BaseException):
        with (folder / 'error.txt').open('a', encoding='utf-8') as stream:
            traceback.print_exception(type(error), error, error.__traceback__, file=stream)
    if settings is not None:
        settings.job_id = folder.name
        settings.job_kind = 'render'
        settings.busy = False
        settings.job_state = 'failed'
        settings.status = cause
        settings.status_error = True
        settings.progress = 0
    return result


def _render_exit_failure(folder, result, progress, returncode):
    reason = ''
    if not result.get('ok'):
        reason = result.get('reason') or result.get('message')
    if not reason:
        log = folder / 'worker.log'
        if log.is_file():
            with log.open('rb') as stream:
                stream.seek(max(0, log.stat().st_size - 16384))
                lines = stream.read().decode('utf-8', errors='replace').splitlines()
            for line in reversed(lines):
                if re.search(r'\b(?:error|exception)\s*:\s*script failed\b', line, re.I):
                    continue
                match = re.search(r'(?:^|\|)\s*((?:\w*(?:Error|Exception)\s*:|ERROR\s+).+)', line, re.I)
                if match:
                    reason = match.group(1).strip()
                    break
    if not reason:
        reason = (f'后台 Blender 异常退出（退出码 {returncode}）' if returncode
                  else '后台 Blender 已结束，未返回渲染结果')
    return record_render_failure(folder, stage=result.get('stage') or progress.get('stage') or '启动渲染进程',
                                 error=reason, returncode=returncode, next_step=result.get('next_step'))


def release_closed_scene_jobs(scenes):
    """Retire our scene workers after File > New without touching other Blender sessions."""
    scene_ids = {scene.as_pointer() for scene in scenes}
    active_ids = {scene.octap_motion.job_id for scene in scenes if hasattr(scene, 'octap_motion')}
    for job_id, task in list(_running.items()):
        if task.get('kind') not in ('video', 'previs_open', 'text', 'bake') or task.get('lane') != 'foreground':
            continue
        if job_id in active_ids:
            continue
        owner = task.get('owner_scene')
        if owner is None:
            continue
        try:
            if owner.as_pointer() in scene_ids:
                continue
        except ReferenceError:
            pass
        if task['process'].poll() is None:
            if not (task['folder'] / 'result.json').is_file():
                cancel(job_id)
            _stop_owned(task)
        task['log'].close()
        _callbacks.pop(job_id, None)
        _running.pop(job_id, None)


def restore_saved_jobs(_unused=None):
    """Restore UI state from durable results; never adopt or kill unknown PIDs."""
    import bpy
    from . import preferences,library_actions
    release_closed_scene_jobs(bpy.data.scenes)
    if bpy.context.scene and hasattr(bpy.context.scene,'octap_motion'):
        preferences.migrate_scene(bpy.context.scene)
    for scene in bpy.data.scenes:
        settings=getattr(scene,'octap_motion',None)
        if settings and hasattr(scene, 'octap_motion_text'):
            from . import text_generation
            text_generation.restore_scene(scene)
        if settings and hasattr(scene,'octap_motion_people'):
            from . import video_people
            video_people.restore(scene)
        if settings and hasattr(scene,'octap_motion_shots'):
            from . import shot_timeline
            shot_timeline.restore(scene)
        if settings and hasattr(scene,'octap_motion_blockout'):
            from . import blockout_scene
            blockout_scene.restore(scene)
        if settings and getattr(settings,'runtime_info',None)=='尚未检查':
            from . import runtime
            settings.runtime_info=json.dumps(runtime.status(),ensure_ascii=False,default=str)
        if settings and getattr(settings,'watch_active',False) and getattr(settings,'watch_job_id','') not in _running:
            settings.watch_active=False
            settings.watch_status='下载监听已停止；需要时重新开启'
        if settings:
            with bpy.context.temp_override(scene=scene):
                library_actions.refresh(bpy.context)
        bake_id=getattr(settings,'bake_job_id','') if settings else ''
        if bake_id and bake_id not in _running and Path(bake_id).name==bake_id and '/' not in bake_id and '\\' not in bake_id:
            bake=_worker_status(data_root()/'jobs'/bake_id/'result.json')
            settings.bake_ready=bool(bake.get('ok') and bake.get('action_file'))
        if not settings or not settings.busy or settings.job_id in _running:continue
        job_id=settings.job_id
        settings.busy=False
        if not job_id or Path(job_id).name!=job_id or '/' in job_id or '\\' in job_id:
            settings.job_state='interrupted';settings.status='上次任务状态无效';settings.status_error=True;continue
        folder=data_root()/'jobs'/job_id
        result=_final_status(_worker_status(folder/'result.json'))
        if (folder/'cancel.request').is_file():
            result=dict(result,ok=False,state='cancelled',message='已取消')
        if result:
            settings.job_state=result.get('state','complete' if result.get('ok') else 'failed')
            settings.status=result.get('message') or '已恢复上次任务结果'
            settings.status_error=settings.job_state in ('failed','error','interrupted')
            if settings.job_state in ('complete','completed','success'):settings.progress=1
            from .operators import _motion_result_succeeded
            if _motion_result_succeeded(result) and getattr(settings,'video_job_id','')==job_id:
                from .operators import _video_done
                # Recover durable results without replacing the saved scene's action.
                try:
                    _video_done(result,data_root()/'jobs'/job_id,auto_preview=False)
                except Exception as exc:
                    settings.status='结果已保留，请重试预览'
                    settings.status_error=True
                    atomic_json(data_root()/'jobs'/job_id/'import_error.json',{'message':str(exc)})
        else:
            settings.job_state='detached';settings.status='上次后台任务未接管，请查看日志';settings.status_error=True
    if _running and not bpy.app.timers.is_registered(_poll):
        bpy.app.timers.register(_poll,first_interval=0.4)
    if bpy.context.scene and hasattr(bpy.context.scene,'octap_motion'):
        library_actions.start_queue()
        # The retired Mixamo page must not leave a hidden automatic receiver.
        # Explicit legacy import/binding operations remain usable.
    return None


def register():
    import bpy
    bpy.app.handlers.persistent(restore_saved_jobs)
    bpy.app.handlers.persistent(shutdown)
    if restore_saved_jobs not in bpy.app.handlers.load_post:bpy.app.handlers.load_post.append(restore_saved_jobs)
    bpy.app.timers.register(restore_saved_jobs,first_interval=0.1)
    for name in ('quit_pre',):
        handlers=getattr(bpy.app.handlers,name,None)
        if handlers is not None and shutdown not in handlers:handlers.append(shutdown)


def unregister():
    import bpy
    if restore_saved_jobs in bpy.app.handlers.load_post:bpy.app.handlers.load_post.remove(restore_saved_jobs)
    if bpy.app.timers.is_registered(restore_saved_jobs):bpy.app.timers.unregister(restore_saved_jobs)
    shutdown()
    for name in ('quit_pre',):
        handlers=getattr(bpy.app.handlers,name,None)
        if handlers is not None and shutdown in handlers:handlers.remove(shutdown)
    if bpy.app.timers.is_registered(_poll):bpy.app.timers.unregister(_poll)


def new_job(kind,payload=None):
    _authorize_job(kind)
    from .version_guard import stamp
    provenance=stamp()
    folder=data_root()/'jobs'/(time.strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:8])
    folder.mkdir(parents=True)
    doc=dict(payload or {},kind=kind,job_id=folder.name,created_at=time.time(),**provenance)
    if kind in {'setup','video'}:
        from . import compute_devices
        doc['video_gpu']=compute_devices.selected()
    atomic_json(folder/'job.json',doc)
    return folder


def launch(folder,command,on_done=None,visible=False,*,lane='foreground',on_event=None):
    import bpy
    if lane not in ('foreground','watch','library'):raise ValueError('Unknown task lane')
    folder=Path(folder)
    kind=read_json(folder/'job.json',{}).get('kind')
    _authorize_job(kind)
    if lane != 'watch' and any(t.get('lane') in ('foreground', 'library') for t in _running.values()):
        raise ValueError('已有任务正在运行，请等待或取消')
    log=open(folder/'worker.log','ab',buffering=0)
    flags=0 if visible or os.name!='nt' else subprocess.CREATE_NO_WINDOW
    try:
        environment=dict(os.environ,PYTHONUTF8='1',PYTHONIOENCODING='utf-8')
        if kind in {'setup','video'}:
            from . import compute_devices
            environment.update(compute_devices.environment(read_json(folder/'job.json',{}).get('video_gpu','AUTO')))
        if kind == 'text':
            for key in ('PYTHONHOME', 'PYTHONPATH', 'VIRTUAL_ENV'):
                environment.pop(key, None)
        directories = (('BLENDER_USER_CONFIG','blender-config'),('BLENDER_USER_SCRIPTS','blender-scripts'),
                       ('BLENDER_USER_DATAFILES','blender-data'),('BLENDER_USER_EXTENSIONS','blender-extensions'),
                       ('TEMP','temp'),('TMP','temp'))
        for key, relative in directories:
            directory=folder/relative;directory.mkdir(exist_ok=True)
            environment[key]=str(directory.resolve())
        cwd = folder
        if (kind == 'video' and len(command) >= 4 and command[-2] == '--job'
                and Path(command[-3]).name == 'previs_worker.py'):
            from .previs_path_check import verify_paths
            try:
                worker, job = verify_paths(command[0], command[-3], command[-1], env=environment)
            except ValueError as exc:
                result = dict(ok=False, state='failed', message=str(exc), stage='previs_path_check')
                log.write((str(exc) + '\n').encode('utf-8'))
                atomic_json(folder/'result.json', result)
                raise
            command = [*command[:-3], str(worker), '--job', str(job)]
            cwd = job.parent
            if cwd != folder.absolute():
                # Keep child tasks, configuration and temporary files in the same
                # installation while using the filesystem spelling the AI can see.
                environment['OCTAP_MOTION_HOME'] = str(cwd.parent.parent)
                for key, relative in directories:
                    environment[key] = str(cwd / relative)
        proc=subprocess.Popen([str(x) for x in command],cwd=str(cwd),stdout=log,stderr=subprocess.STDOUT,
                              creationflags=flags,env=environment)
    except Exception as exc:
        log.close()
        if kind == 'render':
            record_render_failure(folder, stage='启动渲染进程', error=exc,
                                  settings=getattr(bpy.context.scene, 'octap_motion', None))
        raise
    _running[folder.name]={'process':proc,'log':log,'folder':folder,'cancelled':False,'cancel_at':0,
                          'lane':lane,'on_event':on_event,'event_revision':0,
                          'kind':kind,'started':time.monotonic()}
    _callbacks[folder.name]=on_done
    atomic_json(folder/'owner.json',{'pid':proc.pid,'kind':read_json(folder/'job.json',{}).get('kind'),'lane':lane})
    if not bpy.app.timers.is_registered(_poll): bpy.app.timers.register(_poll,first_interval=0.4)
    return folder.name


def _authorize_job(kind):
    # Check before creating task files or starting a process, including retries.
    # Polling/cancelling an existing task and preserving its result stay available.
    if kind in {'video','text','bake','canonical_bake_input','mixamo_upload_copy'}:
        from .licensing import require_authorized
        require_authorized()


def cancel(job_id):
    task=_running.get(job_id)
    if task and not task['cancelled']:
        (task['folder']/'cancel').touch()
        (task['folder']/'cancel.request').touch()
        task['cancelled']=True
        task['cancel_at']=time.monotonic()
        return True
    return False


def cancel_watch(job_id):
    task=_running.get(job_id)
    if task and task.get('lane')=='watch':cancel(job_id)


def _stop_owned(task):
    """Terminate only a still-running Popen handle created by this module."""
    proc=task['process']
    if proc.poll() is not None:return
    if _installer_pending(task['folder']):
        # Windows setup must finish safely. The worker observes the cancel file
        # afterwards and exits without starting AI installation, even on shutdown.
        return
    if os.name=='nt':
        subprocess.run(['taskkill','/PID',str(proc.pid),'/T','/F'],capture_output=True,
                       creationflags=subprocess.CREATE_NO_WINDOW,timeout=10)
    else:proc.terminate()
    try:proc.wait(timeout=2)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=2)


def _deliver_event(task, folder):
    event=read_json(folder/'events.json',{}) or {}
    revision=event.get('revision',0)
    if not isinstance(revision,int) or revision<=task.get('event_revision',0):return
    callback=task.get('on_event')
    if callback:callback(event,folder)
    task['event_revision']=revision


def _poll():
    import bpy
    for job_id,task in list(_running.items()):
        proc=task['process'];folder=task['folder']
        progress=_worker_status(folder/'progress.json')
        watch=task.get('lane')=='watch'
        if task.get('kind') == 'text':
            try:
                owned = task.get('owner_scene')
                if owned is not None and not any(scene == owned for scene in bpy.data.scenes):
                    cancel(job_id)
            except ReferenceError:
                cancel(job_id)
        if watch:
            owners=[getattr(scene,'octap_motion',None) for scene in bpy.data.scenes]
            owners=[settings for settings in owners if settings and getattr(settings,'watch_job_id','')==job_id]
            if not owners:cancel(job_id)
            event_error=False
            try:_deliver_event(task,folder)
            except Exception as exc:
                event_error=True
                atomic_json(folder/'event_error.json',{'message':str(exc)})
                for settings in owners:settings.watch_status='文件已入库，列表刷新失败；可点搜索刷新'
            for settings in owners:
                if not task['cancelled'] and not event_error:settings.watch_status=progress.get('message') or '正在监听新下载'
                settings.watch_event_revision=task.get('event_revision',0)
        if task['cancelled'] and proc.poll() is None and time.monotonic()-task['cancel_at']>5:
            _stop_owned(task)
        for scene in bpy.data.scenes:
            settings=getattr(scene,'octap_motion',None)
            if not watch and settings and settings.job_id==job_id:
                settings.job_elapsed = int(time.monotonic() - task['started'])
                message = '正在取消…' if task['cancelled'] else progress.get('message') or progress.get('stage') or '处理中…'
                if task['cancelled'] and _installer_pending(folder):
                    message = '等待系统安装结束后取消'
                if settings.status != message: settings.status=message
                value=progress.get('progress',0)
                settings.job_progress_known=bool(progress.get('progress_known',isinstance(progress.get('progress'),(int,float))))
                if isinstance(value,(float,int)): settings.progress=max(0,min(1,value/100 if value>1 else value))
                if task.get('kind') == 'text':
                    text = scene.octap_motion_text
                    text.progress_known = bool(progress.get('progress_known', False))
                    text.elapsed = int(time.monotonic() - task['started'])
                    text.state = 'cancelling' if task['cancelled'] else 'running'
                    if text.message != message: text.message = message
        rc=proc.poll()
        if rc is None: continue
        task['log'].close()
        result=_worker_status(folder/'result.json')
        if not task['cancelled'] and task.get('kind') in {'video', 'text', 'previs_open'}:
            final = _final_status(result)
            if final != result and task['kind'] != 'text':
                atomic_json(folder/'result.json', final)
            result = final
        state=result.get('state','')
        if task['cancelled']:
            state='cancelled'
            result=dict(result,ok=False,state=state,message='已取消')
            # A worker may already have written success when the user cancels.
            # Preserve artifact paths but persist the same decision used by the UI.
            atomic_json(folder/'result.json',result)
        elif task.get('kind') == 'agent_delivery' and (rc != 0 or result.get('ok') is not True or state!='complete'):
            state='failed'
            reason = result.get('message') if result.get('ok') is False else None
            result=dict(result,ok=False,state=state,returncode=rc,
                        message=reason or '交付进程异常结束，请检查任务日志和已保留的文件')
            atomic_json(folder/'result.json',result)
        elif task.get('kind') == 'render' and state not in {'cancelled','canceled'} and (
                rc != 0 or result.get('ok') is not True or state in {'failed','error','interrupted'}):
            result = _render_exit_failure(folder, result, progress, rc)
            state = result['state']
        elif (rc != 0 and task.get('kind') in {'video', 'previs_open', 'text'}
                and (result.get('ok') or state in {'complete', 'completed', 'success'})):
            state='failed'
            result=dict(result,ok=False,state=state,message='后台进程异常退出，已保留任务文件')
            if task['kind'] != 'text':
                atomic_json(folder/'result.json',result)
        elif not state: state='complete' if rc==0 and result and result.get('ok',True) else 'failed'
        if task.get('kind') == 'text':
            if not result:
                result={'ok':False,'state':'failed','message':'结果状态缺失，请查看日志'}
            atomic_json(folder/'result.json',result)
        elif task.get('kind') == 'previs_open' and not result:
            result=dict(ok=False,state=state,message='已取消' if task['cancelled'] else '预演准备失败，原结果已保留')
            atomic_json(folder/'result.json',result)
        for scene in bpy.data.scenes:
            settings=getattr(scene,'octap_motion',None)
            if watch and settings and getattr(settings,'watch_job_id','')==job_id:
                settings.watch_active=False
                settings.watch_status=result.get('message') or '下载监听已停止'
            elif not watch and settings and settings.job_id==job_id:
                settings.busy=False;settings.job_state=state
                settings.status=result.get('message') or ('任务完成' if state in ('complete','completed','success') else '任务未完成，查看日志')
                settings.status_error=state in ('failed','error','interrupted')
                if state in ('complete','completed','success'): settings.progress=1
        callback=_callbacks.pop(job_id,None)
        _running.pop(job_id,None)
        worker_finished=time.monotonic()
        if callback:
            try: callback(result,folder)
            except Exception as exc:
                atomic_json(folder/'import_error.json',{'message':str(exc)})
                for scene in bpy.data.scenes:
                    settings=getattr(scene,'octap_motion',None)
                    if watch and settings and getattr(settings,'watch_job_id','')==job_id:
                        settings.watch_status='文件已保留；刷新失败：'+str(exc)
                    elif not watch and settings and settings.job_id==job_id:
                        settings.status='结果已保留；导入失败：'+str(exc)
                        settings.status_error=True
        if task.get('kind')=='video':
            finished=time.monotonic()
            try:
                atomic_json(folder/'diagnostic-job-clock.json',dict(
                    launch_to_worker_return_seconds=round(worker_finished-task['started'],4),
                    blender_callback_seconds=round(finished-worker_finished,4),
                    launch_to_callback_end_seconds=round(finished-task['started'],4),
                    callback_error=(folder/'import_error.json').is_file(), blender_version=bpy.app.version_string))
            except OSError:
                pass
    for wm in bpy.data.window_managers:
        for win in wm.windows:
            for area in win.screen.areas:
                if area.type in {'VIEW_3D', 'PREFERENCES'}:area.tag_redraw()
    return 0.5 if _running else None


def shutdown(_unused=None):
    for job_id,task in list(_running.items()):
        cancel(job_id)
        try:_stop_owned(task)
        except (OSError,subprocess.TimeoutExpired):pass
        task['log'].close()
        _running.pop(job_id,None)
        _callbacks.pop(job_id,None)
