"""Asynchronous signed-in export of an editable take and frame-aligned review media."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def launch(context, data):
    import bpy
    from . import blockout_scene, jobs, motion
    from .operators import _launch, _require_task_slot
    from .export import _reference_ffmpeg
    from .storage import data_root
    _require_task_slot(context)
    scene = context.scene
    if (any(scene.get(k) for k in ('octap_previs_transaction', 'octap_agent_camera_preview',
                                   'octap_agent_animation_preview', blockout_scene.TRANSACTION))
            or motion._preview_state(context)):
        raise ValueError('请先采用或取消当前预览')
    if not scene.camera or not Path(data['source']).is_file() or not data.get('source_sha256'):
        raise ValueError('交付前需要完整的原片和相机')
    fps = scene.render.fps / scene.render.fps_base
    if (scene.frame_start != 1 or scene.frame_end != int(data['shots'][-1]['end'])
            or abs(fps - float(data['fps'])) > .001):
        raise ValueError('原片与当前工程的时间线不一致，不能自动对照')
    original = Path(bpy.data.filepath).parent if bpy.data.filepath else Path.cwd()
    job = jobs.new_job('agent_delivery', dict(source=data['source'], digest=data['source_sha256'],
        original_dir=str(original), scene=scene.name, fps=fps, count=scene.frame_end,
        exposure_clock=data.get('exposure_clock'),
        destinations=str(data_root()/'deliveries'), ffmpeg=_reference_ffmpeg()))
    snapshot = job/'snapshot.blend'
    if 'FINISHED' not in bpy.ops.wm.save_as_mainfile(filepath=str(snapshot), copy=True,
                                                      relative_remap=True, check_existing=False):
        raise RuntimeError('工程快照保存失败')
    _launch(context, job, [bpy.app.binary_path, '--background', '--factory-startup', '--disable-autoexec',
        '--offline-mode', str(snapshot), '--python-exit-code', '7', '--python',
        str(Path(__file__).resolve()), '--', str(job/'job.json')])
    return dict(status='submitted', job_id=job.name, next='motion_job_status')


def cadence(job):
    """Match the first output tick at or after each exposure, like ffmpeg fps=round=up."""
    clock = job.get('exposure_clock')
    if not clock:
        return job['fps'], [1]*job['count']
    import math
    from fractions import Fraction
    from importlib import import_module
    module = (import_module(__package__+'.previs_exposure_clock') if __package__
              else import_module('previs_exposure_clock'))
    rate = module.playback_rate(clock)
    if rate > 240:
        raise ValueError('原片曝光间隔过短，无法无损对应审阅帧')
    scale = Fraction(*clock['time_base'])*rate
    ticks = [math.ceil(t*scale) for t in [*clock['pts_ticks'],clock['end_tick']]]
    counts = [end-start for start,end in zip(ticks,ticks[1:])]
    if len(counts)!=job['count'] or ticks[0] or min(counts)<1:
        raise ValueError('原片曝光表与工程不一致')
    return rate, counts


def render(scene, job, folder, source, progress):
    import bpy
    r = scene.render
    r.engine = 'BLENDER_WORKBENCH'
    r.resolution_percentage = 100
    r.use_stamp = r.use_sequencer = r.use_compositing = False
    r.use_border = r.use_crop_to_border = r.film_transparent = False
    r.image_settings.file_format = 'JPEG'
    r.image_settings.color_mode = 'RGB'
    r.image_settings.quality = 97
    scene.display.shading.light = 'STUDIO'
    scene.display.shading.color_type = 'MATERIAL'
    scene.display.render_aa = '5'
    w, h = r.resolution_x, r.resolution_y
    if max(w,h) > 1920:
        factor = 1920/max(w,h)
        w, h = round(w*factor), round(h*factor)
    w, h = max(4, w//2*2), max(4, h//2*2)
    r.resolution_x, r.resolution_y = w, h
    white, pair = folder/'02_白模预演.mp4', folder/'03_上下对照.mp4'
    base = [job['ffmpeg'], '-nostdin', '-v', 'error', '-xerror', '-n']
    encode = ['-an','-c:v','libx264','-crf','16','-pix_fmt','yuv420p','-movflags','+faststart']
    rate, counts = cadence(job)
    fps = str(rate)
    # Keep only one temporary image. Drive the scene at display cadence, including camera cuts.
    cmd = base + ['-f','image2pipe','-framerate',fps,'-vcodec','mjpeg','-i','pipe:0',*encode,str(white)]
    with tempfile.TemporaryDirectory(dir=folder) as td:
        jpeg = Path(td)/'frame.jpg'
        r.filepath = str(jpeg)
        with subprocess.Popen(cmd, stdin=subprocess.PIPE, creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0)) as proc:
            for i in range(1, job['count']+1):
                scene.frame_set(i)
                if 'FINISHED' not in bpy.ops.render.render(write_still=True):
                    raise RuntimeError(f'白模输出第 {i} 帧失败')
                image = jpeg.read_bytes()
                for _ in range(counts[i-1]):
                    proc.stdin.write(image)
                if i == 1 or i % 10 == 0:
                    progress(i)
        if proc.returncode:
            raise RuntimeError('白模视频编码失败')
    timing = f'setpts=PTS-STARTPTS,fps={fps}:start_time=0:round=up:eof_action=pass,' if job.get('exposure_clock') else ''
    filters = (f'[0:v]{timing}scale={w}:{h}:force_original_aspect_ratio=decrease,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,'
               f'setsar=1,setpts=N/({fps}*TB)[top];[1:v]setsar=1,setpts=N/({fps}*TB)[lower];'
               '[top][lower]vstack=inputs=2:shortest=1[v]')
    opts = dict(check=True,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    subprocess.run(base+['-i',str(source),'-i',str(white),'-filter_complex',filters,'-map','[v]',
                         '-fps_mode','passthrough',*encode,str(pair)], **opts)
    for path in (white,pair):
        info = subprocess.run(base+['-i',str(path),'-map','0:v:0','-progress','pipe:1',
                                    '-fps_mode','passthrough','-f','null','-'], stdout=subprocess.PIPE, **opts)
        observed = [int(row.split(b'=')[1]) for row in info.stdout.splitlines() if row.startswith(b'frame=')]
        if not observed or observed[-1] != sum(counts):
            raise ValueError('交付视频帧数不符')


def main():
    import bpy
    from importlib import import_module
    root = Path(__file__).resolve().parent
    sys.path.insert(0, str(root))
    from storage import atomic_json, file_hash
    from version_guard import validate
    path = Path(sys.argv[sys.argv.index('--')+1])
    result = path.with_name('result.json')
    try:
        job = json.loads(path.read_text('utf-8'))
        validate(job)
        sys.path.insert(0, str(root.parent))
        import_module(root.name+'.properties').register()
        api = import_module(root.name+'.previs_blend_export')
        scene = bpy.data.scenes[job['scene']]
        bpy.context.window.scene = scene
        source = Path(job['source'])
        dest = Path(job['destinations'])/job['job_id']
        dest.parent.mkdir(exist_ok=True,parents=True)
        if dest.exists():
            raise FileExistsError('交付目录已存在')
        with tempfile.TemporaryDirectory(dir=dest.parent, prefix='.motion-') as td:
            folder = Path(td)
            copy = folder/('01_原片'+source.suffix)
            shutil.copyfile(source,copy)
            if file_hash(copy)!=job['digest']:
                raise ValueError('原片在生成后发生变化')
            project = folder/'04_可编辑工程.blend'
            exported = api.export_project(project,job['original_dir'],adjacent_media=(source,copy))
            def progress(i):
                atomic_json(path.with_name('progress.json'),dict(progress=.9*i/job['count'],message=f'白模输出 {i}/{job["count"]}'))
            # export_project clears the worker's Main to release movie handles on Windows.
            # Render the saved project itself so a broken reopen cannot be reported as a delivery.
            if 'FINISHED' not in bpy.ops.wm.open_mainfile(filepath=str(project), load_ui=False, use_scripts=False):
                raise RuntimeError('交付工程无法重新打开')
            scene = bpy.data.scenes[job['scene']]
            bpy.context.window.scene = scene
            entry = json.loads(scene.get('octap_previs_project','{}'))
            if entry.get('source_sha256') != job['digest'] or Path(bpy.path.abspath(entry['source'])).resolve()!=copy.resolve():
                raise RuntimeError('工程中的原片关联未能随副本恢复')
            try:
                render(scene, job, folder, copy, progress)
            finally:
                bpy.ops.wm.read_factory_settings(use_empty=True)
            names = sorted(p.name for p in folder.iterdir())
            folder.rename(dest)
        atomic_json(result, dict(ok=True,state='complete',message='审阅副本已另存',directory=str(dest),
                                 files=names,warnings=exported['warnings'],visual_review_required=True))
    except Exception as exc:
        atomic_json(result,dict(ok=False,state='failed',message=str(exc)))
        raise


if __name__=='__main__':
    main()
