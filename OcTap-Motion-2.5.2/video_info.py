"""Nonblocking local video metadata; no AI environment or model is required."""
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time

IMAGE_SUFFIXES = {'.png', '.jpg', '.jpeg', '.webp', '.bmp', '.tif', '.tiff', '.exr'}
TIMEOUT = 20.0
_pending = {}
_revisions = {}
_internal_edit = False
_enabled = False


def _positive(value):
    try:
        number = float(value)
        return number if math.isfinite(number) and number > 0 else None
    except (TypeError, ValueError):
        return None


def duration_from_probe(document):
    """Use the video stream, never a potentially longer audio/container duration."""
    streams = document.get('streams', [])
    stream = next((s for s in streams if s.get('codec_type') == 'video'
                   and not s.get('disposition', {}).get('attached_pic')), None)
    if stream is None:
        raise ValueError('No video stream')
    duration = _positive(stream.get('duration'))
    if duration is None:
        value = str(stream.get('tags', {}).get('DURATION', ''))
        parts = value.split(':')
        if len(parts) == 3:
            try: duration = _positive(float(parts[0])*3600+float(parts[1])*60+float(parts[2]))
            except ValueError: pass
    if duration is None:
        frames = _positive(stream.get('nb_frames'))
        ratio = str(stream.get('avg_frame_rate', '')).split('/')
        try:
            fps = float(ratio[0])/float(ratio[1]) if len(ratio) == 2 else float(ratio[0])
        except (ValueError, ZeroDivisionError):
            fps = 0
        if frames and _positive(fps): duration = frames/fps
    if duration is None:
        raise ValueError('No video duration')
    return duration


def ffprobe_executable():
    path = shutil.which('ffprobe')
    if not path:
        return None
    path = Path(path)
    # Resolve Scoop's shim so our Popen handle owns ffprobe itself, not a wrapper.
    shim = path.with_suffix('.shim')
    if os.name == 'nt' and shim.is_file():
        try:
            match = re.search(r'^path\s*=\s*"([^"]+)"', shim.read_text(encoding='utf-8-sig'), re.M)
            target = Path(match.group(1)) if match else None
            if target and target.is_file() and target.name.casefold() == 'ffprobe.exe':
                return str(target.resolve())
        except (OSError, ValueError):
            pass
    return str(path)


def fingerprint(path):
    stat = Path(path).stat()
    return stat.st_size, stat.st_mtime_ns


def _close(task):
    for handle in task.get('handles', ()):
        handle.close()


def _stop(task):
    process = task['process']
    if process.poll() is None:
        process.kill()  # Exact Popen handle created by this module only.
        try: process.wait(timeout=.5)
        except subprocess.TimeoutExpired: pass
    _close(task)


def _launch(path, folder, blender, *, force_blender=False):
    """Launch one bounded metadata reader; outputs go to files, never full pipes."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    result = folder/'result.json'
    probe = None if force_blender else ffprobe_executable()
    log = (folder/'probe.log').open('wb')
    handles = [log]
    if probe:
        output = result.open('wb'); handles.append(output)
        command = [probe, '-v', 'error', '-select_streams', 'V:0', '-show_entries',
                   'stream=codec_type,duration,nb_frames,avg_frame_rate:stream_tags=DURATION:stream_disposition=attached_pic',
                   '-of', 'json', str(path)]
        stdout, stderr = output, log
        env = None
    else:
        command = [str(blender), '--background', '--factory-startup', '--disable-autoexec', '--offline-mode',
                   '--python-exit-code', '1', '--python', str(Path(__file__).resolve()), '--', str(path), str(result)]
        stdout = stderr = log
        env = dict(os.environ, PYTHONUTF8='1', PYTHONIOENCODING='utf-8')
        for key, name in [('BLENDER_USER_CONFIG','config'), ('BLENDER_USER_SCRIPTS','scripts'),
                          ('BLENDER_USER_DATAFILES','datafiles'), ('BLENDER_USER_EXTENSIONS','extensions'),
                          ('TEMP','temp'), ('TMP','temp')]:
            target=folder/name; target.mkdir(exist_ok=True); env[key]=str(target)
    try:
        process = subprocess.Popen(command, cwd=folder, stdout=stdout, stderr=stderr, env=env,
                                   creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    except Exception:
        for handle in handles: handle.close()
        raise
    return {'process':process, 'handles':handles, 'result':result, 'started':time.monotonic(),
            'backend':'ffprobe' if probe else 'blender'}


def interval_changed(settings, context):
    if not _internal_edit:
        key=settings.id_data.as_pointer()
        _revisions[key]=_revisions.get(key,0)+1


def _redraw():
    import bpy
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type=='VIEW_3D':area.tag_redraw()


def request(settings, context=None, *, reset_range=True):
    """Called only on Blender's main thread by the path update or load handler."""
    import bpy
    from .storage import data_root
    global _internal_edit
    if not _enabled:
        return
    scene=settings.id_data
    key=scene.as_pointer()
    old=_pending.pop(key,None)
    if old: _stop(old)
    settings.video_duration=0
    settings.video_info_status=''
    raw=settings.video_path
    if not raw:
        _redraw()
        return
    if Path(raw).suffix.lower() in IMAGE_SUFFIXES:
        # Photos have no time interval; a disabled field must not retain an
        # invalid video trim that would prevent generating a still pose.
        _internal_edit=True
        try: settings.start_seconds=0; settings.end_seconds=0
        finally: _internal_edit=False
        _redraw()
        return
    try:
        path=Path(bpy.path.abspath(raw)).resolve()
        if not path.is_file():
            settings.video_info_status='文件不存在'
            return
        stamp=fingerprint(path)
        if reset_range:
            _internal_edit=True
            try: settings.start_seconds=0; settings.end_seconds=0
            finally: _internal_edit=False
        cache=data_root()/'cache/video-info';cache.mkdir(parents=True,exist_ok=True)
        folder=Path(tempfile.mkdtemp(prefix='probe-',dir=cache))
        task=_launch(path,folder,bpy.app.binary_path)
        task.update(scene=scene,raw=raw,path=path,stamp=stamp,
                    revision=_revisions.get(key,0),autofill=reset_range)
        _pending[key]=task
        settings.video_info_status='读取时长…'
        if not bpy.app.timers.is_registered(_poll):
            bpy.app.timers.register(_poll,first_interval=.1)
    except (OSError,RuntimeError,ValueError):
        settings.video_info_status='无法读取时长'
    finally:
        _redraw()


def _current(task):
    import bpy
    try:
        scene=task['scene']
        if not any(item == scene for item in bpy.data.scenes):return None
        settings=scene.octap_motion
        if settings.video_path != task['raw']:return None
        if Path(bpy.path.abspath(settings.video_path)).resolve() != task['path']:return None
        return settings
    except (ReferenceError,AttributeError,OSError,ValueError):
        return None


def _poll():
    global _internal_edit
    changed=False
    for key,task in list(_pending.items()):
        settings=_current(task)
        if settings is None:
            _pending.pop(key,None);_stop(task);continue
        timed_out=time.monotonic()-task['started']>TIMEOUT
        code=task['process'].poll()
        if code is None and not timed_out:continue
        changed=True
        _pending.pop(key,None)
        if timed_out:
            _stop(task);settings.video_info_status='读取超时，可手动填写';continue
        _close(task)
        try:
            if fingerprint(task['path']) != task['stamp']:
                settings.video_info_status='文件已变化，请重新选择';continue
            if code:raise ValueError('Metadata reader failed')
            doc=json.loads(task['result'].read_text(encoding='utf-8'))
            duration=duration_from_probe(doc) if task['backend']=='ffprobe' else _positive(doc.get('duration'))
            if duration is None:raise ValueError('Invalid duration')
            settings.video_duration=duration
            settings.video_info_status=''
            if task['autofill'] and _revisions.get(key,0)==task['revision']:
                _internal_edit=True
                try: settings.start_seconds=0;settings.end_seconds=duration
                finally: _internal_edit=False
        except (OSError,ValueError,TypeError):
            settings.video_info_status='无法读取时长'
    if changed:_redraw()
    return .1 if _pending else None


def shutdown(_unused=None):
    import bpy
    for task in list(_pending.values()):_stop(task)
    _pending.clear();_revisions.clear()
    if bpy.app.timers.is_registered(_poll):bpy.app.timers.unregister(_poll)


def refresh_loaded(_unused=None):
    import bpy
    if _enabled and bpy.context.scene and hasattr(bpy.context.scene,'octap_motion'):
        # Saved trims belong to the user; a reopen only refreshes metadata.
        if bpy.context.scene.as_pointer() not in _pending:
            request(bpy.context.scene.octap_motion,reset_range=False)


def register():
    import bpy
    global _enabled
    _enabled=True
    bpy.app.handlers.persistent(shutdown)
    bpy.app.handlers.persistent(refresh_loaded)
    for name,callback in [('load_pre',shutdown),('quit_pre',shutdown),('load_post',refresh_loaded)]:
        handlers=getattr(bpy.app.handlers,name,None)
        if handlers is not None and callback not in handlers:handlers.append(callback)
    if not bpy.app.timers.is_registered(refresh_loaded):
        bpy.app.timers.register(refresh_loaded,first_interval=.1)


def unregister():
    import bpy
    global _enabled
    _enabled=False
    shutdown()
    if bpy.app.timers.is_registered(refresh_loaded):bpy.app.timers.unregister(refresh_loaded)
    for name,callback in [('load_pre',shutdown),('quit_pre',shutdown),('load_post',refresh_loaded)]:
        handlers=getattr(bpy.app.handlers,name,None)
        if handlers is not None and callback in handlers:handlers.remove(callback)


def _blender_worker():
    """Fallback to Blender's own FFmpeg reader in a disposable process."""
    import bpy
    import sys
    path,output=sys.argv[sys.argv.index('--')+1:]
    clip=bpy.data.movieclips.load(path,check_existing=False)
    fps=_positive(clip.fps);frames=_positive(clip.frame_duration)
    if clip.source!='MOVIE' or not fps or not frames:raise ValueError('Video metadata unavailable')
    Path(output).write_text(json.dumps({'duration':frames/fps,'fps':fps,'frames':frames,
                                      'backend':'blender','estimate':True}),encoding='utf-8')


if __name__=='__main__':
    _blender_worker()
