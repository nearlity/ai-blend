"""Read-only, same-frame source and camera review for the local Motion bridge."""
from contextlib import contextmanager
from functools import lru_cache
from fractions import Fraction
from pathlib import Path
import json
import os
import re
import tempfile
import subprocess
import sys
import uuid

import numpy as np


_VIDEO = {'.mp4', '.mov', '.mkv', '.avi', '.webm', '.m4v'}
_DIGITS = ('111101101101111', '010110010010111', '111001111100111',
           '111001111001111', '101101111001001', '111100111001111',
           '111100111101111', '111001010010010', '111101111101111',
           '111101111001111', '111100110100100')


def _run(command, *, input_bytes=None, timeout=30):
    result = subprocess.run([str(v) for v in command], input=input_bytes, capture_output=True,
                            timeout=timeout, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    if result.returncode:
        raise ValueError('视频解码或审片图生成失败：' + result.stderr.decode('utf8', 'replace')[-340:])
    return result


def _select(data, current, frames, shot_id):
    shots = data['shots']
    if shot_id is not None:
        shots = [s for s in shots if str(s['id']) == str(shot_id)]
        if not shots:
            raise ValueError('找不到所选镜头')
    if frames is None:
        shot = shots[0] if shot_id is not None else next((s for s in shots if s['first'] < current <= s['end']), None)
        if not shot:
            raise ValueError('当前帧不在预演范围，请指定镜头或帧号')
        a, b = int(shot['first']) + 1, int(shot['end'])
        frames = list(dict.fromkeys((a, (a + b) // 2, b)))
    if (not isinstance(frames, list) or not 1 <= len(frames) <= 6 or
            any(type(f) is not int for f in frames) or len(set(frames)) != len(frames)):
        raise ValueError('请选择 1 至 6 个不重复的整数帧号')
    rows = []
    for frame in frames:
        shot = next((s for s in shots if s['first'] < frame <= s['end']), None)
        if not shot:
            raise ValueError(f'第 {frame} 帧不属于所选镜头或原片')
        rows.append((frame, str(shot['id'])))
    return rows


def _timeline(path, ffmpeg, probe):
    p = Path(path)
    st = p.stat()
    return _read_timeline(str(p.resolve()), st.st_mtime_ns, st.st_size, ffmpeg, probe)


@lru_cache(maxsize=8)
def _read_timeline(path, modified, size, ffmpeg, probe):
    if probe:
        fields = ('stream=width,height,sample_aspect_ratio,time_base,avg_frame_rate:stream_side_data=rotation:'
                  'frame=best_effort_timestamp,duration,pkt_duration')
        raw = _run([probe, '-v', 'error', '-threads', '2', '-select_streams', 'v:0', '-show_entries',
                    fields, '-of', 'json', path]).stdout
        meta = json.loads(raw)
        if not meta.get('streams') or not meta.get('frames'):
            raise ValueError('参考核对所需的视频画面不可读取')
        stream = meta['streams'][0]
        w, h = stream['width'], stream['height']
        sar = Fraction((stream.get('sample_aspect_ratio') or '1:1').replace(':', '/')
                       if stream.get('sample_aspect_ratio') not in (None, 'N/A', '0:1') else '1')
        aspect = Fraction(w, h) * sar
        turn = next((a['rotation'] for a in stream.get('side_data_list', []) if 'rotation' in a), 0)
        if round(turn / 90) % 2:
            aspect = 1 / aspect
        tick = Fraction(stream['time_base'])
        rows = meta['frames']
        if any('best_effort_timestamp' not in row for row in rows):
            raise ValueError('无法核对参考视频的显示时间戳')
        times = [int(row['best_effort_timestamp']) * float(tick) for row in rows]
        raw_duration = rows[-1].get('duration', rows[-1].get('pkt_duration'))
        last_duration = int(raw_duration)*float(tick) if raw_duration not in (None, 'N/A') else 0.
        rate = stream.get('avg_frame_rate','0/1')
    else:
        # Offline distributions can contain FFmpeg alone. Its decoded frame timestamps also cover VFR.
        cmd = [ffmpeg, '-nostdin', '-hide_banner', '-nostats', '-loglevel', 'info', '-threads', '2',
               '-i', path, '-map', '0:v:0', '-an', '-sn', '-vf', 'showinfo=checksum=0,scale=2:2',
               '-vsync', '0', '-f', 'null', '-']
        log = _run(cmd).stderr.decode('utf8', 'replace')
        times = []
        aspect = None
        last_duration = 0.
        frame_rate = re.search(r'config in time_base:.*?frame_rate:\s*(\d+/\d+)',log)
        rate = frame_rate[1] if frame_rate else '0/1'
        time_base = re.search(r'config in time_base:\s*(\d+)/(\d+)', log)
        if not time_base:
            raise ValueError('无法核对参考视频的帧时基')
        tick = Fraction(int(time_base[1]), int(time_base[2]))
        for line in log.splitlines():
            pts = re.search(r'\bn:\s*\d+\s+pts:\s*(-?\d+)\s+pts_time:', line)
            if not pts:
                continue
            times.append(int(pts[1]) * float(tick))
            duration = re.search(r'\bduration:\s*(\d+)',line)
            last_duration = int(duration[1])*float(tick) if duration else 0.
            if aspect is None:
                info = re.search(r'\bsar:(\d+)/(\d+)\s+s:(\d+)x(\d+)', line)
                if info:
                    num, den, w, h = map(int, info.groups())
                    aspect = Fraction(w, h) * (Fraction(num, den) if num and den else 1)
    if not times or not aspect or any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError('无法验证参考视频的逐帧时间或画幅')
    if last_duration <= 0:
        try:
            last_duration = float(1/Fraction(rate))
        except (ZeroDivisionError, ValueError):
            if len(times) < 2:
                raise ValueError('无法核对参考视频的末帧时长')
            last_duration = times[-1]-times[-2]
    return aspect, np.asarray(times)-times[0], last_duration


def _match_reference(source, supplied, data, ffmpeg, probe):
    if not isinstance(supplied, str) or not Path(supplied).is_absolute():
        raise ValueError('参考白模视频需要本机可访问的绝对路径')
    reference = Path(supplied).resolve()
    if reference.suffix.lower() not in _VIDEO or not reference.is_file():
        raise ValueError('参考白模视频不可读取')
    a, source_times, source_last = _timeline(source, ffmpeg, probe)
    b, times, last = _timeline(reference, ffmpeg, probe)
    if a != b or len(times) != len(source_times) or len(times) != int(data['frames']):
        raise ValueError('参考视频必须与原片幅面、帧数一致，请选用单层同步参考视频')
    # Muxers often round timestamps to milliseconds on the same decoded frame sequence.
    step = min(float(np.min(np.diff(source_times))),source_last) if len(source_times)>1 else source_last
    tolerance = min(.00105,step*.2)
    if abs(source_last-last)>tolerance or not np.allclose(source_times,times,rtol=0,atol=tolerance):
        raise ValueError('参考视频与原片的逐帧时间不一致')
    return reference, times


def _rgb(ffmpeg, path, width, height, seek=None):
    filters = [f'scale={width}:{height}:force_original_aspect_ratio=decrease',
                f'pad={width}:{height}:(ow-iw)/2:(oh-ih)/2', 'setsar=1']
    cmd = [ffmpeg, '-nostdin', '-v', 'error', '-threads', '2']
    if seek is not None:
        cmd += ['-ss', f'{seek:.9f}']
    cmd += ['-i', path, '-map', '0:v:0',
           '-an', '-sn', '-vf', ','.join(filters), '-frames:v', '1', '-vsync', '0',
           '-threads', '1', '-pix_fmt', 'rgb24', '-f', 'rawvideo', '-']
    image = _run(cmd).stdout
    if len(image) != width * height * 3:
        raise ValueError('视频中找不到指定帧')
    return np.frombuffer(image, dtype=np.uint8).reshape(height, width, 3)


def _grid(ffmpeg, dest, frames, rows):
    h, w = rows[0][0].shape[:2]
    gap, header = 3, 20
    column = max(w, max(len('F'+str(f))*8+4 for f in frames))
    canvas = np.full((len(rows)*(h+gap)+header-gap, len(frames)*(column+gap)-gap, 3), 29, np.uint8)
    panels = []
    for col, frame in enumerate(frames):
        x = col*(column+gap)
        rects = []
        for digit in 'F'+str(frame):
            mask = np.array(list(_DIGITS[10 if digit == 'F' else int(digit)])) == '1'
            mask = mask.reshape(5, 3).repeat(2, axis=0).repeat(2, axis=1)
            canvas[5:15, x+3:x+9][mask] = 235
            x += 8
        for row, cells in enumerate(rows):
            y = header+row*(h+gap)
            x = col*(column+gap)+(column-w)//2
            canvas[y:y+h, x:x+w] = cells[col]
            rects.append([x,y,w,h])
        panels.append(dict(frame=frame,row_rects_xywh=rects))
    height, width = canvas.shape[:2]
    _run([ffmpeg, '-nostdin', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
          '-s', f'{width}x{height}', '-i', '-', '-frames:v', '1', '-threads', '1',
          '-q:v', '2', dest], input_bytes=canvas.tobytes())
    return dict(size=[width,height],columns=panels)


def _projection(context, frame):
    from mathutils import Vector
    scene = context.scene
    camera = scene.camera
    if camera is None:
        raise ValueError('当前帧没有活动相机')
    # A freshly loaded scene library can keep an identity matrix on the original
    # object until the first render. The evaluated camera already drives that render.
    camera = camera.evaluated_get(context.evaluated_depsgraph_get())
    kind = camera.data.type
    if kind not in {'PERSP', 'ORTHO'}:
        raise ValueError('审片投影需要透视或正交相机')
    # Blender's camera projection discards object scale, including scale inherited
    # from a parent. A ray at unit camera depth must use the same basis as the pixels.
    matrix = camera.matrix_world.normalized()
    corners = camera.data.view_frame(scene=scene)
    xy = [(v.x / -v.z, v.y / -v.z) if kind == 'PERSP' else (v.x, v.y) for v in corners]
    xs, ys = zip(*xy)
    left, right, top, bottom = min(xs), max(xs), max(ys), min(ys)
    offsets = [(left,top),(right,top),(right,bottom),(left,bottom)]
    basis = matrix.to_3x3()
    axis = list(-basis.col[2])
    result = dict(type=kind,camera=camera.name,frame=frame,origin=list(matrix.translation),
                  depth_axis=axis,corner_order=['top_left','top_right','bottom_right','bottom_left'],
                  units='Blender scene units along camera depth')
    if kind == 'PERSP':
        return dict(result,lens_mm=camera.data.lens,corner_rays=[list(basis@Vector((x,y,-1))) for x,y in offsets])
    return dict(result,ortho_scale=camera.data.ortho_scale,corner_rays=[axis]*4,
                corner_origins=[list(matrix@Vector((x,y,0))) for x,y in offsets])


def _source_gate(sw, sh, render):
    # Letterbox coordinates for an edited output gate in the original frame.
    aspect = render.resolution_x / render.resolution_y
    source = sw / sh
    x, y = min(1.,aspect/source), min(1.,source/aspect)
    return ((1-x)/2,(1-y)/2,x,y)


def _drawn_actors(context, owners, gate):
    from .agent_motion_measure import actor_source
    from .previs_characters import PALETTE
    from bpy_extras.object_utils import world_to_camera_view
    from mathutils import Vector
    from .base_bodies import NAMES
    from .agent_rig import joints as joint_mapping
    scene = context.scene
    graph = context.evaluated_depsgraph_get()
    cam = scene.camera.evaluated_get(graph)
    rows = []
    gx, gy, gw, gh = gate
    # An object linked more than once can still render through any included
    # branch. A visible leaf in a hidden parent collection cannot render.
    collections = set()
    stack = [context.view_layer.layer_collection]
    while stack:
        layer = stack.pop()
        if not layer.exclude and not layer.collection.hide_render and not layer.holdout:
            collections.add(layer.collection)
            stack.extend(layer.children)
    for rig, meshes in owners.items():
        active = {m for m in meshes if not m.hide_render and collections.intersection(m.users_collection)}
        if not active:
            continue
        evaluated = rig.evaluated_get(graph)
        joints = {}
        points = []
        probes = []
        for mesh in active:
            obj = mesh.evaluated_get(graph)
            corners = [obj.matrix_world @ Vector(v) for v in obj.bound_box]
            for p in corners:
                q = world_to_camera_view(scene, cam, p)
                if cam.data.clip_start <= q.z <= cam.data.clip_end:
                    points.append((q.x, 1-q.y))
            probes.append(sum(corners,Vector())/8)
        for canonical, raw in joint_mapping(rig).items():
            if canonical not in NAMES:
                continue
            bone=evaluated.pose.bones[raw]
            p = evaluated.matrix_world @ bone.head
            q = world_to_camera_view(scene, cam, p)
            if cam.data.clip_start <= q.z <= cam.data.clip_end:
                joints[canonical] = [round(gx+gw*q.x,5), round(gy+gh*(1-q.y),5), round(q.z,5)]
                probes.append(p)
        if not points:
            continue
        x0,y0 = np.min(points,axis=0)
        x1,y1 = np.max(points,axis=0)
        if x1 < 0 or x0 > 1 or y1 < 0 or y0 > 1:
            continue
        visible_hits = 0
        eye = cam.matrix_world.translation
        depth_axis = -cam.matrix_world.to_3x3().normalized().col[2]
        for p in probes:
            q = world_to_camera_view(scene,cam,p)
            if not (cam.data.clip_start <= q.z <= cam.data.clip_end and 0 <= q.x <= 1 and 0 <= q.y <= 1):
                continue
            origin = p-depth_axis*q.z if cam.data.type=='ORTHO' else eye
            ray = p-origin
            if ray.length < 1e-6:
                continue
            hit, _, _, _, obj, _ = scene.ray_cast(graph, origin, ray.normalized(), distance=ray.length+.001)
            if hit and obj.original in active:
                visible_hits += 1
        # A display-colour edit may override the actor's original identity/slot.
        # Match actual material slots only on generated block rigs, never infer identity from RGB.
        palette_ids = set()
        if rig.get('octap_previs_character_family') == 'BLOCK':
            for obj in active:
                mat = obj.material_slots[0].material if obj.material_slots else None
                if mat:
                    rgb = tuple(round(float(v),4) for v in mat.diffuse_color[:3])
                    palette_ids.update(i for i,colour in enumerate(PALETTE,1) if rgb == colour[:3])
        rows.append(dict(actor=rig.name, actor_id=str(rig.get('octap_previs_actor')),
                         identity=rig.get('octap_previs_identity'), material_palette_ids=sorted(palette_ids),
                         source=actor_source(rig,meshes),
                         visibility='sample_visible' if visible_hits else 'in_frame_unconfirmed',
                         visible_probes=visible_hits, projected_bounds=[round(float(v),5) for v in (gx+gw*x0,gy+gh*y0,gx+gw*x1,gy+gh*y1)],
                         joints=joints))
    return rows


def _owners(scene):
    rigs = {o:[] for o in scene.objects if o.type == 'ARMATURE' and 'octap_previs_actor' in o}
    for mesh in scene.objects:
        if mesh.type != 'MESH':
            continue
        rig = mesh.find_armature()
        if rig in rigs:
            rigs[rig].append(mesh)
    return rigs


def _capture(context, data, rows, reference_video, guide_seeks, ffmpeg, lift_shadows, folder, compact=False,
             progress=lambda stage: None):
    from . import agent_api, agent_previs_review
    from .agent_motion_measure import screen_geometry
    scene = context.scene
    reference = Path(reference_video) if reference_video else None
    sw, sh = int(data['width']), int(data['height'])
    scale = min(1., (560 if len(rows)<3 else 384) / max(sw, sh))
    width, height = max(8,round(sw*scale)), max(8,round(sh*scale))
    report, originals, previews, guides = [], [], [], []
    made, scratch = [], []
    render = scene.render
    gate = _source_gate(sw,sh,render)
    owners = {} if compact else _owners(scene)
    folder = Path(folder)
    folder.mkdir(parents=True,exist_ok=True)
    numbers = [f for f,_ in rows]
    try:
        render.use_sequencer = render.use_compositing = False
        progress('解码原片曝光')
        sources=agent_previs_review.decode_reference_frames(data['source'],numbers,ffmpeg,folder)
        scratch.extend(sources.values())
        for frame, sid in rows:
            progress(f'更新第 {frame} 帧的机位和姿态')
            scene.frame_set(frame)
            context.view_layer.update()
            projection = _projection(context,frame)
            source = sources[frame]
            progress(f'渲染第 {frame} 帧的摄影机画面')
            preview = Path(agent_api._image(scene)['images'][0])
            scratch.append(preview)
            progress(f'读取第 {frame} 帧的画面和投影')
            originals.append(_rgb(ffmpeg,source,width,height))
            previews.append(_rgb(ffmpeg,preview,width,height))
            if reference:
                guides.append(_rgb(ffmpeg,reference,width,height,guide_seeks[str(frame)]))
            record=dict(frame=frame,shot_id=sid,camera=projection['camera'])
            if not compact:
                record.update(projection=projection,screen_geometry=screen_geometry(scene,sid),actors=_drawn_actors(context,owners,gate))
            report.append(record)
        order = ['source','reference','preview'] if reference else ['source','preview']
        progress('生成同帧对照图')
        dest = folder/(uuid.uuid4().hex+'.jpg')
        made.append(dest)
        primary = _grid(ffmpeg,dest,numbers,[originals,guides,previews] if reference else [originals,previews])
        sheets = [dict(image=str(dest),row_order=order,**primary)]
        dark = [float(np.mean(image @ np.array([.2126,.7152,.0722]))) < 52 for image in originals]
        if lift_shadows and any(dark):
            curve = np.rint(255*(np.arange(256)/255)**.48).astype(np.uint8)
            dest = folder/(uuid.uuid4().hex+'.jpg')
            made.append(dest)
            lifted = _grid(ffmpeg,dest,numbers,[[curve[im] if flag else im for im,flag in zip(originals,dark)]])
            sheets.append(dict(image=str(dest),row_order=['source_shadow_lift'],**lifted))
        return dict(images=[str(p) for p in made],sheets=sheets,row_order=order,frames=report,source_size=[sw,sh],
                    tile_size=[width,height],preview_gate_xywh=list(gate),shadow_lift_frames=[f for f,flag in zip(numbers,dark) if flag and lift_shadows],
                    coordinates='top-left normalized XY, joint third component is camera depth; bounds may extend outside frame',
                    visibility_basis='sample_visible = camera ray hit actor geometry; in_frame_unconfirmed = projected bounds only')
    except Exception:
        for p in made:
            p.unlink(missing_ok=True)
        raise
    finally:
        for p in scratch:
            p.unlink(missing_ok=True)


_REVIEW_MUTEX = r'Local\OcTapMotionFrameReview'


def _review_backend(argv, platform, workbench):
    """Only Blender's own arguments select a backend. Arguments after -- belong to the script."""
    args=argv[:argv.index('--')] if '--' in argv else argv
    for i in range(len(args)-1,-1,-1):
        token=args[i]
        if token=='--gpu-backend' and i+1<len(args) and not args[i+1].startswith('-'):
            return args[i+1]
        if token.startswith('--gpu-backend=') and token.partition('=')[2]:
            return token.partition('=')[2]
    return 'opengl' if platform=='nt' and workbench else None


class PreparedComparison:
    """All Blender data has been captured before this object reaches a worker thread."""

    def __init__(self, temporary, command, environment, output, count):
        self.temporary = temporary
        self.command = command
        self.environment = environment
        self.output = output
        self.count = count

    def render(self, cancelled):
        from .agent_client import review_timeout
        import time
        work = Path(self.temporary.name)
        placed = []
        try:
            if cancelled.is_set():
                raise InterruptedError('同帧审片已停止')
            with _render_slot(self.output.parent), subprocess.Popen(
                    self.command, env=self.environment, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    start_new_session=os.name!='nt', creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0)) as process:
                deadline = time.monotonic() + review_timeout(self.count)
                try:
                    while process.poll() is None:
                        if cancelled.wait(.20):
                            raise InterruptedError('同帧审片已停止')
                        if time.monotonic() >= deadline:
                            raise TimeoutError('隔离审片渲染超时，请减少帧数或降低场景复杂度')
                finally:
                    if process.poll() is None:
                        _stop_renderer(process)
                if cancelled.is_set():
                    raise InterruptedError('同帧审片已停止')
                report = work/'result.json'
                if process.returncode or not report.is_file():
                    error = work/'error.txt'
                    marker=work/'stage.txt'
                    stage=marker.read_text('utf8').strip() if marker.is_file() else '启动 Blender 或载入场景'
                    reason=error.read_text('utf8').strip() if error.is_file() else '子进程未写出审片结果'
                    code=process.returncode
                    status=f'{code} (0x{code & 0xffffffff:08X})' if os.name=='nt' else str(code)
                    backend=_review_backend(self.command,'',False) or '默认'
                    raise ValueError(f'{reason}。当前阶段为{stage}，图形后端 {backend}，本地退出码 {status}')
            value = json.loads(report.read_text('utf8'))
            for index, filename in enumerate(value['images']):
                src = Path(filename)
                dest = self.output/src.name
                src.replace(dest)
                placed.append(dest)
                value['images'][index] = str(dest)
                value['sheets'][index]['image'] = str(dest)
            if cancelled.is_set():
                raise InterruptedError('同帧审片已停止')
            return value
        except BaseException:
            for path in placed:
                path.unlink(missing_ok=True)
            raise
        finally:
            self.temporary.cleanup()


@contextmanager
def _render_slot(agent_folder):
    """Do not start a second review renderer on the same Windows desktop."""
    if os.name!='nt':
        from .runtime import exclusive_runtime
        with exclusive_runtime('review',root=agent_folder/'review-render'):
            yield
        return
    import ctypes
    from ctypes import wintypes
    kernel = ctypes.WinDLL('kernel32',use_last_error=True)
    kernel.CreateMutexW.argtypes = [wintypes.LPVOID,wintypes.BOOL,wintypes.LPCWSTR]
    kernel.CreateMutexW.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    # The named handle is an existence lease. Windows releases it on process exit.
    ctypes.set_last_error(0)
    handle = kernel.CreateMutexW(None,False,_REVIEW_MUTEX)
    error = ctypes.get_last_error()
    if not handle:
        raise ctypes.WinError(error)
    try:
        if error==183:  # ERROR_ALREADY_EXISTS
            raise ValueError('已有同帧审片正在渲染，请等待完成')
        yield
    finally:
        kernel.CloseHandle(handle)


def _stop_renderer(process):
    if os.name=='nt':
        try:
            subprocess.run(['taskkill','/PID',str(process.pid),'/T','/F'],capture_output=True,timeout=5,
                           creationflags=subprocess.CREATE_NO_WINDOW)
        except (OSError,subprocess.TimeoutExpired):
            pass
    else:
        import signal
        try:os.killpg(process.pid,signal.SIGKILL)
        except ProcessLookupError:pass
    if process.poll() is None:
        process.kill()
    process.wait()


def _review_source(data):
    source = Path(data['source'])
    if not source.is_file():
        raise ValueError('原视频不可访问')
    return source


def prepare(context, data, frames=None, shot_id=None, reference_video=None, lift_shadows=True, *, compact=False):
    import bpy
    from . import previs_reference_view, runtime, video_info
    from .storage import data_root

    scene = context.scene
    if type(lift_shadows) is not bool:
        raise ValueError('低照辅助图开关无效')
    rows = _select(data,scene.frame_current,frames,shot_id)
    if any(not scene.frame_start <= f <= scene.frame_end for f,_ in rows):
        raise ValueError('所选帧超出当前场景时间轴')
    _review_source(data)
    ffmpeg = previs_reference_view._ffmpeg(runtime.runtime_python())
    if not ffmpeg:
        raise ValueError('未找到原片解码器')
    output = data_root()/'agent'/'images'
    output.mkdir(parents=True,exist_ok=True)
    temporary = tempfile.TemporaryDirectory(prefix='review-',dir=output.parent)
    try:
        work = Path(temporary.name)
        blend = work/'scene.blend'
        bpy.data.libraries.write(str(blend),{scene},path_remap='ABSOLUTE')
        env = dict(os.environ, OCTAP_MOTION_HOME=str(work/'home'), PYTHONDONTWRITEBYTECODE='1')
        for key,name in [('BLENDER_USER_CONFIG','config'),('BLENDER_USER_SCRIPTS','scripts'),
                         ('BLENDER_USER_EXTENSIONS','extensions'),('BLENDER_USER_DATAFILES','datafiles'),
                         ('TEMP','temp'),('TMP','temp')]:
            directory = work/name
            directory.mkdir(exist_ok=True)
            env[key] = str(directory)
        home = work/'home'
        home.mkdir()
        (home/'runtime-config.json').write_text(json.dumps({'root':str(runtime.runtime_root())}),'utf8')
        payload = dict(scene=scene.name,data=data,rows=rows,reference_video=reference_video,compact=compact,
                       probe=video_info.ffprobe_executable() if reference_video is not None else None,
                       ffmpeg=ffmpeg,lift_shadows=lift_shadows,folder=str(work/'sheets'))
        request = work/'request.json'
        request.write_text(json.dumps(payload,ensure_ascii=False),'utf8')
        studio=scene.world and scene.world.get('octap_output_template')=='TENNIS_STUDIO' and scene.get('octap_previs_result')
        backend=_review_backend(sys.argv,os.name,not studio or scene.render.engine=='BLENDER_WORKBENCH')
        cmd = [bpy.app.binary_path,'-b',*(['--gpu-backend',backend] if backend else []),
               '--factory-startup','--disable-autoexec','--offline-mode','-t','2',
               str(blend),'--python-exit-code','1','--python',str(Path(__file__).resolve()),'--',str(request)]
        return PreparedComparison(temporary,cmd,env,output,len(rows))
    except BaseException:
        temporary.cleanup()
        raise


def compare(context, data, frames=None, shot_id=None, reference_video=None, lift_shadows=True, *, compact=False):
    import threading
    return prepare(context,data,frames,shot_id,reference_video,lift_shadows,compact=compact).render(threading.Event())


if __name__ == '__main__':
    import bpy
    import importlib
    request = Path(sys.argv[sys.argv.index('--')+1])
    def progress(stage):
        request.with_name('stage.txt').write_text(stage,'utf8')
    try:
        progress('载入审片模块和原片信息')
        # Load the same installed add-on files without registering UI or running user startup code.
        folder = Path(__file__).resolve().parent
        sys.path.insert(0,str(folder.parent))
        module = importlib.import_module(folder.name+'.agent_frame_review')
        payload = json.loads(request.read_text('utf8'))
        bpy.context.window.scene = bpy.data.scenes[payload.pop('scene')]
        probe = payload.pop('probe')
        data = payload['data']
        source = module._review_source(data)
        if data.get('source_sha256'):
            from importlib import import_module
            if import_module(folder.name+'.storage').file_hash(source)!=data['source_sha256']:
                raise ValueError('视频内容已更换，请先生成新预演')
        seeks = {}
        if payload['reference_video'] is not None:
            progress('核对参考视频的画幅和时间轴')
            ref,times = module._match_reference(source,payload['reference_video'],data,payload['ffmpeg'],probe)
            payload['reference_video'] = str(ref)
            seeks = {str(f):float(.5*(times[f-2]+times[f-1])) if f>1 else 0. for f,_ in payload['rows']}
        value = module._capture(bpy.context,guide_seeks=seeks,progress=progress,**payload)
        progress('保存审片结果')
        request.with_name('result.json').write_text(json.dumps(value,ensure_ascii=False),'utf8')
    except Exception as exc:
        request.with_name('error.txt').write_text(str(exc),'utf8')
        raise
