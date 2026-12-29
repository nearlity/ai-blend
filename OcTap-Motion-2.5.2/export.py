"""Export copies and render a saved snapshot in an independent Blender process."""
from pathlib import Path, PureWindowsPath
import re
import math
import shutil
import subprocess
import os
import tempfile
import bpy
from . import jobs
from .storage import atomic_json, data_root


def export_mesh(context,path):
    meshes=[obj for obj in context.selected_objects if obj.type=='MESH']
    if not meshes:raise ValueError('请选择要上传的角色网格')
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    active=context.view_layer.objects.active
    mode=active.mode if active else 'OBJECT'
    try:
        if mode!='OBJECT':bpy.ops.object.mode_set(mode='OBJECT')
        bpy.ops.export_scene.fbx(filepath=str(path),use_selection=True,add_leaf_bones=False,
                               bake_anim=False,path_mode='COPY',embed_textures=True,object_types={'MESH'})
    finally:
        if active and mode!='OBJECT':bpy.ops.object.mode_set(mode=mode)
    if not path.is_file() or not path.stat().st_size:raise RuntimeError('模型导出失败')
    return str(path)


def export_character(context,armature,path,animation=True):
    if armature is None or armature.type!='ARMATURE':raise ValueError('请先选择目标角色')
    selected=list(context.selected_objects);active=context.view_layer.objects.active
    mode=active.mode if active else 'OBJECT'
    objects=[armature]+[obj for obj in context.scene.objects if obj.type=='MESH' and
            (obj.parent==armature or any(m.type=='ARMATURE' and m.object==armature for m in obj.modifiers))]
    root = armature.parent
    if root and root.get('octap_previs_root'):
        objects.append(root)
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    try:
        if mode!='OBJECT':bpy.ops.object.mode_set(mode='OBJECT')
        bpy.ops.object.select_all(action='DESELECT')
        for obj in objects:obj.select_set(True)
        context.view_layer.objects.active=armature
        if path.suffix.lower()=='.fbx':
            bpy.ops.export_scene.fbx(filepath=str(path),use_selection=True,add_leaf_bones=False,
                bake_anim=animation,bake_anim_use_all_actions=False,bake_anim_use_nla_strips=False,
                bake_anim_step=1,bake_anim_simplify_factor=0,
                path_mode='COPY',embed_textures=True,object_types={'ARMATURE','MESH','EMPTY'})
        else:
            animation_data=armature.animation_data
            scene_animation=bool(animation_data and animation_data.use_nla and not animation_data.action
                                 and any(not track.mute and track.strips for track in animation_data.nla_tracks))
            bpy.ops.export_scene.gltf(filepath=str(path),export_format='GLB',use_selection=True,
                export_animations=animation,export_animation_mode='SCENE' if scene_animation else 'ACTIVE_ACTIONS')
    finally:
        bpy.ops.object.select_all(action='DESELECT')
        for obj in selected:
            if obj.name in context.view_layer.objects:obj.select_set(True)
        if active and active.name in context.view_layer.objects:
            context.view_layer.objects.active=active
            if mode!='OBJECT':bpy.ops.object.mode_set(mode=mode)
    if not path.is_file() or not path.stat().st_size:raise RuntimeError('导出文件为空')
    return str(path)


def prepare_export_ik(context, rigs):
    """Convert supported FK actors inside the export snapshot only."""
    from types import SimpleNamespace
    from . import previs_action_ik as ik
    from .previs_pose_session import PoseSession, controls
    from .compat import action_curves
    scene=context.scene
    previous=scene.frame_current,scene.frame_subframe
    result=dict(converted=[],existing=[],preserved=[])
    try:
        for rig in rigs:
            ad=rig.animation_data
            if rig.library or not ad or not ad.action:
                result['preserved'].append(rig.name)
                continue
            bound=SimpleNamespace(rig=rig,edit=ad.action,names=controls(rig))
            existing=any(c.type in {'IK','SPLINE_IK'} and not c.mute and c.name!=ik.PREFIX+'定位'
                         for b in rig.pose.bones for c in b.constraints)
            if ik.active(bound) or existing:
                result['existing'].append(rig.name)
                continue
            if (not ik.supported(bound) or ad.use_tweak_mode
                    or (ad.use_nla and any(not t.mute and t.strips for t in ad.nla_tracks))):
                result['preserved'].append(rig.name)
                continue
            if rig.hide_viewport:
                visible={math.ceil(k.co.x) for c in action_curves(ad.action,ad.action_slot)
                         if c.data_path=='hide_viewport' for k in c.keyframe_points if k.co.y<.5}
                for frame in sorted(visible):
                    scene.frame_set(frame)
                    if not rig.hide_viewport:break
            if rig.name not in context.view_layer.objects or not rig.visible_get():
                result['preserved'].append(rig.name)
                continue
            session=PoseSession(context,rig)
            try:ik.convert(context,session)
            except Exception as exc:
                session.finish(context,False)
                raise ValueError(f'{rig.name} 转换 IK 失败：{exc}') from exc
            session.finish(context,True)
            result['converted'].append(rig.name)
    finally:scene.frame_set(previous[0],subframe=previous[1])
    return result


def render_directory(settings):
    path=Path(bpy.path.abspath(settings.output_path)) if settings.output_path else data_root()/'renders'
    return path.expanduser().resolve()


def render_destination(settings):
    name=re.sub(r'[<>:"/\\|?*\x00-\x1f]+','_',settings.output_name).rstrip(' .') or 'octap_motion'
    if PureWindowsPath(name).is_reserved():
        name='_'+name
    suffix={'VIDEO':'.mp4','IMAGE':'.png','SEQUENCE':''}[settings.render_mode]
    if suffix and name.casefold()==suffix:
        name='octap_motion'
    if suffix and not name.casefold().endswith(suffix):
        name+=suffix
    return render_directory(settings)/name


def start_previs_export(context,output=None,*,character=None,game=None):
    from .previs_project import is_project
    scene=context.scene
    if character is None and not is_project(scene):
        raise ValueError('请先打开要导出的镜头预演')
    path=render_destination(scene.octap_motion)
    output=Path(output) if output else path.with_name(path.stem+'-预演.fbx')
    output.parent.mkdir(parents=True,exist_ok=True)
    if output.exists():
        raise ValueError('输出名称已存在，请换一个名称')
    settings=scene.octap_motion
    skeleton=settings.export_fbx_skeleton if output.suffix.lower()=='.fbx' else 'FULL'
    if game is not None:
        if character is None or output.suffix.lower() != '.fbx':
            raise ValueError('游戏导出需要单个角色和 FBX 文件名')
        skeleton='GAME'
    folder=jobs.new_job('export_previs_fbx',dict(game=game,scene=scene.name,output=str(output),
                        skeleton=skeleton,density=settings.export_fbx_density,
                        convert_ik=skeleton=='FULL' and settings.export_convert_ik,
                        character=character.name if character else ''))
    snapshot=folder/'snapshot.blend'
    bpy.data.libraries.write(str(snapshot),{scene},path_remap='ABSOLUTE')
    script=Path(__file__).with_name('previs_fbx.py')
    return folder,[bpy.app.binary_path,'--background','--factory-startup','--disable-autoexec',
                   str(snapshot),'--python-exit-code','7','--python',str(script),'--',str(folder/'job.json')]


def start_render(context):
    scene=context.scene;s=scene.octap_motion
    payload={'mode':s.render_mode,'scene':scene.name,'frame':scene.frame_current,
             'start':scene.frame_start,'end':scene.frame_end,'render_template':s.render_template,
             'render_appearance':s.render_appearance,
             'requested_layout':s.reference_layout if s.reference_compare else None}
    folder=jobs.new_job('render',payload)
    job_path=folder/'job.json'
    job=jobs.read_json(job_path,{})
    stage='检查渲染设置'
    try:
        from .ui_state import ensure_current_preview
        ensure_current_preview(context)
        _prepare_render(context,job)
        atomic_json(job_path,job)
        stage='保存渲染快照'
        snapshot=folder/'snapshot.blend'
        saved=bpy.ops.wm.save_as_mainfile(filepath=str(snapshot),copy=True,check_existing=False)
        if 'FINISHED' not in saved or not snapshot.is_file():
            raise OSError('无法保存渲染快照，请检查任务目录的剩余空间和写入权限')
    except Exception as exc:
        atomic_json(job_path,job)
        jobs.record_render_failure(folder,stage=stage,error=exc,settings=s,
            next_step='请按上方提示调整后重新渲染。')
        raise
    script=Path(__file__).with_name('render_worker.py')
    command=[bpy.app.binary_path,'--background','--factory-startup','--disable-autoexec',str(snapshot),
             '--python-exit-code','7','--python',str(script),'--',str(job_path)]
    return folder,command


def _prepare_render(context,payload):
    scene=context.scene;s=scene.octap_motion
    template=s.render_template
    target_mapping=None
    full_scene = bool(scene.get('octap_previs_result') or s.target is None)
    if template=='SCENE' or (template=='TENNIS_STUDIO' and full_scene):
        if not scene.camera:raise ValueError('请先设置场景摄像机')
    elif template=='TENNIS_STUDIO':
        from .render_template import validate_target,camera_mapping
        validate_target(scene,s.target,context.view_layer)
        target_mapping=camera_mapping(s.target,{row.canonical:row.bone for row in s.mappings if row.bone})
    else:raise ValueError('未知场景模板')
    if scene.frame_end<scene.frame_start:raise ValueError('帧范围无效')
    destination=render_destination(s)
    payload['output']=str(destination)
    try:
        destination.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryFile(dir=destination.parent):
            pass
    except OSError as exc:
        raise ValueError(f'保存目录不可写，请重新选择保存目录（{destination.parent}）') from exc
    if destination.exists():raise ValueError('输出名称已存在，请换一个名称')
    payload.update(target=s.target.name if s.target else None,
                   target_mapping=target_mapping,preserve_shot_cameras=full_scene)
    source={}
    review=False
    if s.render_mode=='VIDEO' and (s.preserve_audio or s.reference_compare or s.review_video):
        from .render_reference import resolve,review_available
        source=resolve(s)
        # Older projects can retain the ordinary-action diagnostics checkbox.
        # A multi-shot preview need only request media it can actually export.
        review=s.review_video and review_available(source)
    if s.render_mode=='VIDEO' and (s.preserve_audio or s.reference_compare or review):
        if not source:raise ValueError('请先成功识别视频，以使用视频对照和音轨')
        reference=Path(bpy.path.abspath(source['path']))
        if not reference.is_file():
            raise ValueError(f'找不到原片 {reference.name}，请在「输出」中重新选择原片')
        ffmpeg = _reference_ffmpeg()
        fps=scene.render.fps/scene.render.fps_base
        start=source['start_seconds']+(scene.frame_start-source['start_frame'])/fps*source['speed']
        if start<0:raise ValueError('渲染起点早于参考动作起点，请调整帧范围')
        payload['reference']={'path':str(reference),'start_seconds':start,'speed':source['speed'],
                'compare':s.reference_compare,'layout':s.reference_layout,
                'audio':s.preserve_audio,'ffmpeg':ffmpeg}
        if review:
            payload['reference'].update(review=True,review_directory=bpy.path.abspath(source['review_directory']),
                review_start_seconds=(scene.frame_start-source['start_frame'])/fps*source['speed'])


def _reference_ffmpeg():
    from .previs_reference_view import _ffmpeg
    from .runtime import runtime_python
    system = shutil.which('ffmpeg')
    if system:
        return system
    python = runtime_python()
    bundled = _ffmpeg(python)
    if bundled:
        return bundled
    if python.is_file():
        try:
            script = 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())'
            output = subprocess.check_output([str(python), '-X', 'utf8', '-c', script],
                timeout=20, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            resolved = output.decode('utf-8').strip() if output else ''
            if resolved and (Path(resolved).is_file() or shutil.which(resolved)):
                return resolved
        except (OSError, UnicodeError, subprocess.SubprocessError):
            pass
    raise ValueError('找不到可用的 FFmpeg。请在设置中校验视频资源，或关闭原片对照、保留原片声音及四格审阅后输出白模。')
