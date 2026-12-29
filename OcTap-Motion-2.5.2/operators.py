import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import bpy
from bpy.props import StringProperty, BoolProperty, EnumProperty
from bpy_extras.io_utils import ImportHelper, ExportHelper
from .storage import data_root, atomic_json, read_json
from . import jobs


def _settings(context):return context.scene.octap_motion


def _network(context):
    from .runtime import require_network
    return require_network()


def _runtime_status(context):
    from . import runtime
    result=runtime.status()
    _settings(context).runtime_info=json.dumps(result,ensure_ascii=False,default=str)
    return result


def _target(context):
    from .target_sync import resolve_target, require_target
    s=_settings(context)
    arm=resolve_target(context)
    if arm is None and s.source_mode in {'VIDEO','LIBRARY'}:
        from . import my_characters
        if my_characters.pending(context.scene.octap_motion_shots):
            arm=my_characters.load(context)
    if s.source_mode == 'LIBRARY':
        from .binding_tools import binding_subject, library_binding_issue
        subject = binding_subject(context)
        if subject:
            issue = library_binding_issue(context, subject)
            if issue:
                raise ValueError(issue + '，请到绑定页检查角色')
    arm=require_target(context,arm)
    if s.target!=arm:s.target=arm
    return arm


def _best_action(actions):
    from .motion import action_has_motion
    actions=[a for a in actions if a]
    moving=[a for a in actions if action_has_motion(a)]
    if moving:actions=moving
    if not actions:raise ValueError('文件中没有可用动画')
    # FBX global time span may describe a different take. Use each Action's keys.
    return max(actions,key=lambda a:float(a.frame_range[1]-a.frame_range[0]))


def refresh_library(context):
    from .library_actions import refresh
    return refresh(context)


def refresh_mapping(context, fill_missing=False):
    from .characters import auto_mapping,ALIASES
    s=_settings(context)
    target=_target(context)
    found=auto_mapping(target,fill_missing=fill_missing)
    s.mappings.clear()
    for key in ALIASES:
        item=s.mappings.add();item.canonical=key;item.bone=found.get(key,'')


def retarget_settings(context):
    s=_settings(context)
    result={k:getattr(s,k) for k in ('in_place','mirror','speed','smooth','foot_lock','ground','heading','grounding','arm_space','head_turn','body_lean','trim_start','trim_end')}
    if s.mappings:result['target_mapping']={row.canonical:row.bone for row in s.mappings if row.bone}
    return result


def _bump_preview_revision(context):
    scene=context.scene
    scene['_octap_preview_revision']=int(scene.get('_octap_preview_revision',0))+1


def _preview_guard(context,target):
    """Capture ownership of the current animation without saving the user scene.

    Pointers intentionally make a loaded/replaced scene a different owner. The
    durable completed result can still be imported, but never auto-previewed in
    a new session just because the rig has the same name and bind skeleton.
    """
    import numpy as np
    from . import motion,characters
    data=target.animation_data
    action=data.action if data else None
    slot=getattr(data,'action_slot',None) if data else None
    digest=hashlib.sha256()
    if action:
        for curve in motion._action_curves(action,target,slot):
            digest.update((curve.data_path+':'+str(curve.array_index)).encode())
            points=np.empty(len(curve.keyframe_points)*2,dtype=np.float64)
            curve.keyframe_points.foreach_get('co',points)
            digest.update(points.tobytes())
            digest.update('|'.join(point.interpolation for point in curve.keyframe_points).encode())
            digest.update(str((curve.mute,curve.extrapolation,len(curve.modifiers))).encode())
    return {'scene':int(context.scene.as_pointer()),'target':int(target.as_pointer()),
            'target_name':target.name,'rest_fingerprint':characters.rest_fingerprint(target),
            'action':int(action.as_pointer()) if action else 0,'action_name':action.name if action else '',
            'slot':slot.handle if slot else None,'action_content':digest.hexdigest(),
            'revision':int(context.scene.get('_octap_preview_revision',0)),
            'settings':retarget_settings(context)}


def _preview_guard_matches(context,target,expected):
    if not expected or not target:return False
    try:return _preview_guard(context,target)==expected
    except (ReferenceError,ValueError,RuntimeError):return False


def _motion_result_succeeded(result):
    """Accept historical completed workers; cancellation always wins over ok."""
    state=result.get('state','')
    if state in {'failed','error','cancelled','interrupted'} or result.get('ok') is False:return False
    return bool(result.get('motion_asset') and (result.get('ok') is True or state in {'complete','completed','success'}))


def _library_item(context):
    s=_settings(context)
    if not s.library or not 0<=s.library_index<len(s.library):raise ValueError('先在列表中选择一个动作')
    return s.library[s.library_index]


def _remove_imported(objects,keep=None):
    for obj in objects:
        if obj!=keep and obj.name in bpy.data.objects:bpy.data.objects.remove(obj,do_unlink=True)


def _remember_video_reference(armature,filepath):
    from .characters import rig_kind
    from .storage import file_hash
    if rig_kind(armature)=='MIXAMO' and Path(filepath).suffix.lower()=='.fbx':
        digest=file_hash(filepath)
        destination=data_root()/'references'/(digest+'.fbx')
        destination.parent.mkdir(parents=True,exist_ok=True)
        if not destination.exists():shutil.copy2(filepath,destination)
        atomic_json(data_root()/'video-reference.json',{'path':str(destination),'sha256':digest})


def _video_reference(context,folder):
    from .characters import rig_kind
    from .export import export_character
    from .asset_library import legacy_records
    s=_settings(context)
    if s.video_reference:
        path=Path(bpy.path.abspath(s.video_reference))
        if not path.is_file() or path.suffix.lower()!='.fbx':raise ValueError('请选择 Mixamo FBX 参考角色')
        return str(path)
    arm=_target(context)
    if rig_kind(arm)=='MIXAMO':return export_character(context,arm,folder/'reference.fbx',False)
    reference=read_json(data_root()/'video-reference.json',{})
    if reference.get('path') and Path(reference['path']).is_file():return reference['path']
    for entry in legacy_records():
        if entry.get('id')==reference.get('asset_id') and Path(entry.get('cache_path','')).is_file():return entry['cache_path']
    raise ValueError('请在设置中选择兼容 GLB 的 Mixamo 参考')


def _video_reference_fingerprint(context, path):
    """Stable identity for the actual reference, independent of FBX timestamps."""
    from . import characters
    from .storage import file_hash
    s=_settings(context)
    target=_target(context)
    if s.video_reference or characters.rig_kind(target)!='MIXAMO':
        return {'rig_fingerprint':file_hash(path), 'rig_mapping':{}}
    from .reference_fingerprint import fingerprint
    return {'rig_fingerprint':characters.rest_fingerprint(target),
            'rig_mapping':characters.auto_mapping(target),
            'rig_geometry_fingerprint':fingerprint(context,target)}


def preview_asset(context):
    from .library_actions import preview
    return preview(context)


def _reference_from_asset(context,asset):
    s=_settings(context)
    if not s.preview_reference_json:
        s.preview_reference_json=json.dumps({key:getattr(s,key) for key in _REFERENCE_FIELDS})
    metadata=asset.get('metadata',{})
    s.reference_video_path=str(metadata.get('reference_video_path') or '')
    action=getattr(getattr(s.target,'animation_data',None),'action',None)
    s.reference_start_seconds=float(metadata.get('reference_start_seconds',0))+(float(action.get('octap_trim_offset_seconds',0)) if action else 0.)
    s.reference_speed=s.speed
    s.reference_start_frame=1
    s.review_data_path=str(metadata.get('review_data_path') or '')


_REFERENCE_FIELDS=('reference_video_path','reference_start_seconds','reference_speed','reference_start_frame','review_data_path')


def restore_preview_reference(context):
    s=_settings(context)
    if not s.preview_reference_json:return
    try:
        previous=json.loads(s.preview_reference_json)
        for key in _REFERENCE_FIELDS:
            if key in previous:setattr(s,key,previous[key])
    finally:s.preview_reference_json=''


def _long_action(action):
    return math.ceil(float(action.frame_range[1])-float(action.frame_range[0]))+1>1800


def _start_bake(context,target,settings,*,source=None,source_action=None,motion_path=None,
                motion_fingerprint=None,cache=None,asset=None,preview_motion_path=''):
    from .licensing import require_authorized
    require_authorized()
    from .bake_worker import target_signature
    s=_settings(context)
    if s.busy:raise ValueError('已有后台任务，请完成或取消后再预览长动作')
    payload={'scene':context.scene.name,'target':target.name,'settings':settings,
             'target_signature':target_signature(context,target,settings),
             'asset_metadata':(asset or {}).get('metadata',{}),
             'asset_id':(asset or {}).get('id',''),
             'preview_motion_path':str(preview_motion_path),
             'cache':str(cache) if cache else None}
    if motion_path:
        payload.update(motion_asset=str(motion_path),motion_fingerprint=motion_fingerprint)
    else:
        payload.update(source=source.name,source_action=source_action.name,
                       source_action_slot=getattr(source.animation_data.action_slot,'identifier',''))
    folder=jobs.new_job('bake',payload)
    # Keep an unassigned scene Action in the copy without changing its ownership
    # in the interactive scene. The user's original .blend is never saved here.
    previous_fake=source_action.use_fake_user if source_action else None
    try:
        if source_action:source_action.use_fake_user=True
        bpy.ops.wm.save_as_mainfile(filepath=str(folder/'snapshot.blend'),copy=True,check_existing=False)
    finally:
        if source_action:source_action.use_fake_user=previous_fake
    scene_name=context.scene.name
    def done(result,job_folder):
        scene=bpy.data.scenes.get(scene_name)
        if scene and scene.octap_motion.bake_job_id==job_folder.name:
            scene.octap_motion.bake_ready=bool(result.get('ok'))
    command=[bpy.app.binary_path,'--background','--factory-startup','--disable-autoexec',
             folder/'snapshot.blend','--python',Path(__file__).with_name('bake_worker.py'),
             '--','--job',folder/'job.json']
    _launch(context,folder,command,done)
    s.bake_job_id=folder.name;s.bake_ready=False
    s.status='后台烘焙中，完成后导入预览'


def _import_bake(context):
    from .licensing import require_authorized
    require_authorized()
    from . import motion,characters
    from .bake_worker import target_signature
    from .storage import file_hash
    s=_settings(context)
    if not s.bake_job_id or Path(s.bake_job_id).name!=s.bake_job_id or '\\' in s.bake_job_id or '/' in s.bake_job_id:
        raise ValueError('没有可导入的烘焙任务')
    folder=data_root()/'jobs'/s.bake_job_id
    job=read_json(folder/'job.json',{}) or {}
    result=read_json(folder/'result.json',{}) or {}
    if job.get('kind')!='bake' or not result.get('ok'):raise ValueError('烘焙尚未完成或已经取消')
    target=_target(context)
    signature=target_signature(context,target,retarget_settings(context))
    if signature!=job.get('target_signature') or signature!=result.get('target_signature'):
        raise ValueError('目标骨架、映射、参考姿态或修正参数已改变，请重新预览长动作')
    path=folder/'action.blend'
    if not path.is_file() or file_hash(path)!=result.get('sha256'):raise ValueError('烘焙文件缺失或损坏，请重新预览')
    motion.assert_fk_target(target,retarget_settings(context).get('target_mapping') or characters.auto_mapping(target))
    with bpy.data.libraries.load(str(path),link=False) as (src,dst):
        if result.get('action_name') not in src.actions:raise ValueError('烘焙结果缺少动作')
        dst.actions=[result['action_name']]
    action=dst.actions[0]
    if not action:raise ValueError('烘焙动作读取失败')
    if motion.preview_active(context):
        motion.cancel_preview(context);restore_preview_reference(context)
    motion.begin_preview(context,target,action)
    _bump_preview_revision(context)
    _reference_from_asset(context,{'metadata':job.get('asset_metadata',{})})
    s.action_name=job.get('asset_metadata',{}).get('title') or action.name
    s.preview_active=True;s.bake_ready=False;s.bake_job_id='';s.status='烘焙预览中，确认后保存动作'
    from .ui_state import capture_preview
    capture_preview(context,asset_id=job.get('asset_id',''),
                    source=job.get('source',''),source_action=job.get('source_action',''),
                    source_action_slot=job.get('source_action_slot',''),
                    motion_path=(job.get('preview_motion_path') or job.get('motion_asset','')) if not job.get('asset_id') else '',
                    metadata=job.get('asset_metadata',{}))
    if job.get('cache'):
        cache=Path(job['cache']).resolve()
        allowed=(data_root()/'cache/retarget').resolve()
        if cache.parent==allowed:
            cache.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(path,cache)


def _require_task_slot(context):
    jobs.release_closed_scene_jobs(bpy.data.scenes)
    s=_settings(context)
    if s.busy:raise ValueError('已有任务正在运行')
    if any(task.get('lane')=='library' for task in jobs._running.values()):
        raise ValueError('请先暂停批量入库或缩略图任务，并等待当前项完成')
    if any(task.get('lane')=='foreground' for task in jobs._running.values()):
        raise ValueError('另一个场景有任务正在运行')


def _launch(context,folder,command,callback=None):
    _require_task_slot(context)
    s=_settings(context)
    try:
        job_id=jobs.launch(folder,command,callback)
    except ValueError:
        result=read_json(folder/'result.json',{}) or {}
        if result.get('stage') == 'previs_path_check':
            s.job_id=folder.name;s.busy=False;s.job_state='failed';s.job_kind='video'
            s.status=result['message'];s.status_error=True;s.progress=0
        raise
    jobs._running[job_id]['owner_scene']=context.scene
    s.job_id=job_id;s.busy=True;s.job_state='running';s.progress=0;s.status='任务已启动'
    s.job_kind=(read_json(folder/'job.json',{}) or {}).get('kind','')


def _start_runtime_task(context,action):
    from . import runtime,hand_runtime
    # Check before creating a job so repeated clicks do not leave unused jobs.
    _require_task_slot(context)
    folder=jobs.new_job('setup',{'action':action,'network_allowed':runtime.network_allowed(),
                              'check_hands':hand_runtime.python_path().is_file()})
    scene_name=context.scene.name
    def ready(result,job_folder):
        scene=bpy.data.scenes.get(scene_name)
        if scene and scene.octap_motion.job_id==Path(job_folder).name:
            with bpy.context.temp_override(scene=scene):_runtime_status(bpy.context)
    _launch(context,folder,runtime.setup_command(folder),ready)
    _settings(context).status='正在检查本机环境…' if action=='check' else '正在检查现有环境…'


def _video_done(result, folder, auto_preview=True):
    if not _motion_result_succeeded(result):
        return
    from . import library_actions,asset_library
    from .motion_asset import read_asset
    canonical,_arrays=read_asset(result['motion_asset'])
    job=read_json(Path(folder)/'job.json',{})
    source=job.get('input') or result.get('source','')
    timing=canonical.get('timing',{})
    photo=(bool(result.get('is_photo')) or timing.get('sampling')=='single'
           or Path(source).suffix.lower() in {'.png','.jpg','.jpeg','.webp','.bmp'})
    for scene in bpy.data.scenes:
        state=getattr(scene,'octap_motion',None)
        if not state or state.video_job_id!=Path(folder).name:continue
        media=result.get('metadata',{}).get('media',{}) or {}
        start=float(job.get('start_seconds',media.get('start_seconds',0)))
        end=job.get('end_seconds') or media.get('end_seconds')
        if photo:
            # A single pose has no frame rate or video duration; null fps is valid.
            end=start
        elif not end:
            step=float(timing.get('fps_den',1))/max(1,float(timing.get('fps_num',30)))
            end=start+float(_arrays['timestamps_s'][-1]-_arrays['timestamps_s'][0])+step
        has_fingers=bool(job.get('detect_hands',canonical.get('processing',{}).get('fingers',{})))
        provenance=canonical.get('producer',{}).get('inference_provenance',{}) or {}
        source_sha=(job.get('input_sha256') or result.get('metadata',{}).get('source_sha256')
                    or provenance.get('input_sha256') or '')
        title=asset_library.generated_title(source,start_seconds=start,end_seconds=end,
            has_fingers=has_fingers,is_photo=photo,identity=canonical.get('npz_sha256',''),
            root=library_actions.root(bpy.context))
        metadata={'source':'pose' if photo else 'video','title':title,
                  'start_seconds':start,'end_seconds':end,'has_fingers':has_fingers,
                  'input_sha256':source_sha,
                  'job_id':Path(folder).name,'preview_target':job.get('preview_target'),
                  'auto_preview':auto_preview,
                  'preview_guard':job.get('preview_guard'),
                  'preview_fingerprint':job.get('preview_fingerprint'),
                  'reference_video_path':'' if photo else source,
                  'reference_start_seconds':float(job.get('start_seconds',0)),
                  'review_data_path':result.get('review_data_path','')}
        # Generation owns a durable result, not an asset-library entry. The user
        # decides whether to keep the preview in the scene and/or in the library.
        from .render_reference import remember_generated
        remember_generated(state,metadata)
        state.generated_motion_path=str(result['motion_asset'])
        state.generated_metadata_json=json.dumps(metadata,ensure_ascii=False)
        state.last_generated_asset=''
        with bpy.context.temp_override(scene=scene):
            from .licensing import is_authorized
            if not is_authorized():
                state.status=('姿势' if photo else '动作')+'已生成，激活后可应用'
            elif auto_preview and _preview_guard_matches(bpy.context,state.target,job.get('preview_guard')):
                _preview_generated(bpy.context)
            else:
                state.status=('姿势' if photo else '动作')+'已生成，点击预览生成结果'


def _preview_generated(context):
    from .licensing import require_authorized
    require_authorized()
    from . import library_actions
    s=_settings(context)
    if s.busy:raise ValueError('任务处理中，请稍后预览')
    if not s.generated_motion_path:raise ValueError('没有待预览的生成结果')
    metadata=json.loads(s.generated_metadata_json or '{}')
    library_actions.preview_motion(context,s.generated_motion_path,metadata)


def _generate(context):
    from .licensing import require_authorized
    require_authorized()
    from . import runtime,characters,preferences
    s=_settings(context)
    if s.busy:raise ValueError('已有任务正在运行')
    info=_runtime_status(context)
    readiness=runtime.generation_readiness(info,s.detect_hands)
    if readiness['state']=='install':
        raise ValueError(readiness['label']+'；请点击“安装 / 连接资源”')
    source=Path(bpy.path.abspath(s.video_path))
    if not source.is_file():raise ValueError('请选择视频或照片')
    if s.end_seconds and s.end_seconds<=s.start_seconds:raise ValueError('结束时间必须大于起始时间')
    target=_target(context)
    preview_guard=_preview_guard(context,target)
    compatibility_glb=bool(preferences.settings(context).compatibility_glb)
    from .storage import file_hash
    payload={'input':str(source),'input_sha256':file_hash(source),
        'check_runtime':readiness['state']=='check',
        'start_seconds':s.start_seconds,'end_seconds':s.end_seconds,'detect_hands':s.detect_hands,
        'compatibility_glb':compatibility_glb,'depth_stabilize':s.depth_stabilize,'static_camera':True,
        'arms_stabilize':s.arms_stabilize,'leg_source':s.leg_source,'leg_smoothing':s.leg_smoothing,
        'classic_pelvis':s.classic_pelvis,'classic_pelvis_mode':s.classic_pelvis_mode,
        'classic_pelvis_smoothing':s.classic_pelvis_smoothing,
        'device':'cuda','network_allowed':runtime.network_allowed(),
        'preview_target':target.name,'preview_fingerprint':characters.rest_fingerprint(target),
        'preview_guard':preview_guard}
    folder=jobs.new_job('video',payload)
    if compatibility_glb:
        rig=_video_reference(context,folder)
        payload=read_json(folder/'job.json',{})
        payload.update(rig_path=rig,**_video_reference_fingerprint(context,rig))
        atomic_json(folder/'job.json',payload)
    _launch(context,folder,runtime.video_command(folder),_video_done)
    s.video_job_id=folder.name


def _start_watch(context):
    """Download monitoring has its own job slot and never occupies AI/render busy."""
    from . import runtime,preferences,library_actions
    s=_settings(context)
    if s.watch_active:raise ValueError('下载监听已开启；更换目录前请先停止')
    selected=preferences.settings(context).download_folder
    folder=Path(bpy.path.abspath(selected)) if selected else None
    if not folder or not folder.is_dir():raise ValueError('请选择浏览器实际下载目录')
    payload={'folder':str(folder),'library_root':str(library_actions.root(context)),'continuous':True,'include_existing':False,
             'stable_seconds':3,'stop_after_first':False,'network_allowed':False,'parent_pid':os.getpid()}
    job=jobs.new_job('mixamo_watch',payload)
    choice=preferences.settings(context).thumbnail_character
    payload=read_json(job/'job.json',{})
    payload['thumbnail_character']=choice
    if choice=='CURRENT' and s.target:
        from .character_thumbnail import capture_model
        payload['character_thumbnail']=capture_model(context,s.target,job/'model')
    atomic_json(job/'job.json',payload)
    def changed(event,job_folder):
        library_actions.start_queue(context)
        for scene in bpy.data.scenes:
            state=getattr(scene,'octap_motion',None)
            if state and state.watch_job_id==job_folder.name:
                with bpy.context.temp_override(scene=scene):refresh_library(bpy.context)
    command=[runtime.bootstrap_python(),Path(__file__).with_name('mixamo_worker.py'),
             '--command','watch','--job',job/'job.json']
    job_id=jobs.launch(job,command,lane='watch',on_event=changed)
    s.watch_job_id=job_id;s.watch_active=True;s.watch_event_revision=0
    s.watch_status='正在收取新下载'


class OM_OT_File(bpy.types.Operator,ImportHelper):
    bl_idname='octap_motion.file';bl_label='选择文件';bl_options={'REGISTER','UNDO'}
    purpose:StringProperty(default='CHARACTER')
    filter_glob:StringProperty(default='*.fbx;*.bvh;*.glb;*.gltf;*.npz;*.pkl;*.zip',options={'HIDDEN'})

    def execute(self,context):
        s=_settings(context)
        try:
            if self.purpose=='CHARACTER':
                from .motion import import_character
                result=import_character(context,self.filepath);s.target=result['armature'];refresh_mapping(context)
                _remember_video_reference(s.target,self.filepath)
                s.status='角色已导入'
            elif self.purpose=='LIBRARY':
                from .library_actions import enqueue
                enqueue(context,self.filepath,{'source':'file'})
            elif self.purpose=='MODEL':
                from . import runtime
                source=Path(self.filepath)
                if source.suffix.lower()=='.zip':runtime.import_models_archive(source)
                else:runtime.import_model(source)
                _runtime_status(context)
                s.status='模型已导入，运行前会检查格式'
            elif self.purpose=='OFFLINE':
                from . import runtime
                if not hasattr(runtime,'import_offline'):raise ValueError('离线导入暂不接受此文件，请选择已准备的运行环境')
                runtime.import_offline(Path(self.filepath));_runtime_status(context)
                s.status='模型已导入，请检查环境'
            return {'FINISHED'}
        except Exception as exc:
            from .ui_state import set_status
            set_status(context,str(exc),error=True)
            self.report({'ERROR'},str(exc));return {'CANCELLED'}


_save_catalog_items = []


def _save_catalog_choices(self, context):
    return _save_catalog_items or [('Custom', '自定义', 'Custom')]


class OM_OT_SaveAsset(bpy.types.Operator):
    bl_idname = 'octap_motion.save_asset'
    bl_label = '存入动作库'
    bl_description = '选择资产库分类保存当前角色动作；默认存入自定义'
    title: StringProperty(name='名称')
    tags: StringProperty(name='标签', description='用逗号分隔，便于查找')
    catalog_path: EnumProperty(name='保存到', items=_save_catalog_choices)
    subfolder: StringProperty(name='新建子分类', description='可留空；多级分类用 / 分隔')

    def invoke(self, context, event):
        global _save_catalog_items
        from . import asset_library, library_actions
        s = _settings(context)
        action = library_actions.action_for_saving(s.target, context.scene.frame_current_final)
        if action is None:
            self.report({'WARNING'}, '请先选择有动作的角色')
            return {'CANCELLED'}
        _save_catalog_items = [(row['path'], '自定义' if row['path'] == 'Custom' else row['path'], row['path'])
                               for row in asset_library.save_catalogs(library_actions.root(context))]
        self.catalog_path = 'Custom'
        self.subfolder = ''
        from .motion import preview_active
        self.title = (s.action_name if preview_active(context) else '') or action.name
        self.tags = s.asset_tags
        return context.window_manager.invoke_props_dialog(self, width=400)

    def draw(self, context):
        self.layout.prop(self, 'title')
        self.layout.prop(self, 'catalog_path')
        self.layout.prop(self, 'subfolder')
        self.layout.prop(self, 'tags')

    def execute(self, context):
        from . import asset_library, library_actions
        from .ui_state import set_status
        try:
            category = self.catalog_path or 'Custom'
            if self.subfolder.strip():
                category += '/' + self.subfolder.strip()
            title = asset_library.clean_title(self.title)
            library_actions.save_current(context, catalog_path=category, title=title, tags=self.tags)
            _settings(context).action_name = title
            _settings(context).asset_tags = self.tags
            return {'FINISHED'}
        except Exception as exc:
            set_status(context, str(exc), error=True)
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}


class OM_OT_Action(bpy.types.Operator):
    bl_idname='octap_motion.action';bl_label='OcTap Motion';bl_options={'REGISTER','UNDO'}
    action:StringProperty()
    replace_stale:BoolProperty(name='使用新参数覆盖当前预览',default=False)

    def invoke(self,context,event):
        if self.action=='TRASH_ASSET':
            return context.window_manager.invoke_confirm(self,event,title='移入回收站',message='将选中的动作移入回收站？',confirm_text='移入回收站')
        if self.action=='SAVE_ASSET':
            return bpy.ops.octap_motion.save_asset('INVOKE_DEFAULT')
        if self.action=='APPLY':
            from .ui_state import preview_stale
            if preview_stale(context):return context.window_manager.invoke_props_dialog(self,width=420)
        return self.execute(context)

    def draw(self,context):
        self.layout.label(text='参数已变化；更新会覆盖当前预览的手工修改',icon='ERROR')
        self.layout.prop(self,'replace_stale')

    @classmethod
    def description(cls,context,properties):
        return {'GUIDES':'为选中网格建立可移动的对称关节点','BUILD':'复制源网格并生成骨架与蒙皮','PREVIEW':'预览所选动作，不覆盖旧动作',
                'APPLY':'应用为角色的当前可编辑动作','CONNECT':'用默认浏览器打开 Mixamo，沿用正常浏览器登录',
                'WATCH':'持续收取新下载的完整动作；不占用视频或渲染任务，随时可停止',
                'STOP_WATCH':'只停止下载目录监听，保留已入库动作和其他任务',
                'CHECK_RUNTIME':'在后台检查本机 AI 环境，不下载或重装组件',
                'SETUP':'先检查并复用现有环境，仅在缺少组件时联网补齐',
                'CALIBRATE':'将当前 A/T 姿态作为适配参考，不修改原始绑定',
                'GENERATE':'在本机计算动作并预览到当前角色；需要时再存入动作库',
                'PREVIEW_GENERATED':'将最近生成的结果预览到当前目标角色',
                'REPREVIEW':'用当前调整参数更新角色预览，不重新识别视频',
                'SAVE_ASSET':'存入动作库；使用当前帧的角色模型作为缩略图'}.get(properties.action,'执行所选操作')

    def execute(self,context):
        s=_settings(context)
        try:
            if self.action in {'GENERATE','PREVIEW','PREVIEW_GENERATED','REPREVIEW','PREVIEW_SCENE',
                               'APPLY','IMPORT_BAKE','IMPORT_RESULT','BUILD','UPGRADE_RIGIFY','TEST_POSE','PREPARE_UPLOAD'}:
                from .licensing import require_authorized
                require_authorized()
            from .maintenance import execute as maintenance
            if maintenance(self.action,context):return {'FINISHED'}
            if self.action in {'CONNECT','SMPLX_URL'}:_network(context)
            if self.action=='TARGET':s.target=None;_target(context);refresh_mapping(context);s.status='已设置目标角色'
            elif self.action=='OPEN_BINDING':s.source_mode='BINDING'
            elif self.action in {'LOAD_X_BOT','LOAD_Y_BOT','LOAD_BASE_1','LOAD_BASE_2','LOAD_REFERENCE','LOAD_CLASSIC','LOAD_RIGIFY'}:
                from .default_characters import load_or_reuse
                result=load_or_reuse(context,self.action.removeprefix('LOAD_'))
                target=result['armature']
                if s.target!=target:s.target=target
                if context.object and context.object.mode!='OBJECT':bpy.ops.object.mode_set(mode='OBJECT')
                for obj in context.selected_objects:obj.select_set(False)
                target.hide_set(False);target.select_set(True);context.view_layer.objects.active=target
                s.status=('已选择 ' if result['reused'] else '已加载 ')+result['character']['title']
            elif self.action=='RESET_ADJUSTMENTS':
                from .motion_adjustments import DEFAULTS
                for key,value in DEFAULTS.items():setattr(s,key,value)
                s.status='调整已重置，请更新预览'
            elif self.action=='MAPPING':refresh_mapping(context,fill_missing=True);s.status='已识别骨骼，可手动校正'
            elif self.action=='SAVE_PROFILE':
                from .characters import save_profile
                save_profile(_target(context),{r.canonical:r.bone for r in s.mappings if r.bone});s.status='角色配置已保存'
            elif self.action in ('CALIBRATE','RESET_REFERENCE'):
                from .characters import save_profile
                save_profile(_target(context),{r.canonical:r.bone for r in s.mappings if r.bone},
                             use_current_pose=self.action=='CALIBRATE',clear_reference=self.action=='RESET_REFERENCE')
                s.status='已将当前姿态记为动作映射参考' if self.action=='CALIBRATE' else '动作映射已使用骨架初始姿态'
            elif self.action=='GUIDES':
                from .characters import create_guides
                from .binding_tools import focus_subject
                focus_subject(context,create_guides(context));s.status='移动关节点对齐身体，再生成绑定'
            elif self.action=='MIRROR_GUIDES':
                from .characters import mirror_guides,find_guides
                mirror_guides(find_guides(context),side='LEFT');s.status='已从左侧同步标记'
            elif self.action=='BUILD':
                from .binding_tools import build_and_test
                build_and_test(context)
            elif self.action in {'UPGRADE_RIGIFY','EDIT_RIGIFY'}:
                from . import binding_rigify_fit
                from .binding_tools import binding_subject,focus_subject
                if s.preview_active:
                    raise ValueError('请先应用或取消当前动作预览')
                target=binding_subject(context)
                if self.action=='UPGRADE_RIGIFY':
                    target=binding_rigify_fit.upgrade(context,target)
                else:
                    binding_rigify_fit.edit_controls(context,target)
                s.target=target
                focus_subject(context,target)
                s.status='Rigify IK 已就绪 · 可移动手脚控制器'
            elif self.action=='TEST_POSE':
                from .characters import test_pose
                from .motion import begin_preview
                action=test_pose(context,_target(context));begin_preview(context,s.target,action);s.preview_active=True;s.status='测试动作预览'
                _bump_preview_revision(context)
                _reference_from_asset(context,{})
            elif self.action=='SHOW_SOURCES':
                from .binding_tools import binding_subject
                from .characters import switch_binding_display
                rig=binding_subject(context)
                if not rig or not rig.get('octap_source_visibility'):
                    raise ValueError('请选择已生成绑定副本的角色')
                showing=switch_binding_display(context,rig)
                if s.target!=rig:s.target=rig
                s.status='当前显示源模型' if showing else '当前显示绑定结果'
            elif self.action=='HIDE_BINDING_GUIDES':
                from .binding_tools import binding_subject
                from .characters import binding_guides,visible_binding_markers
                subject=binding_subject(context)
                group=subject if subject and subject.type=='EMPTY' and subject.get('octap_guides') else (
                    binding_guides(context,subject) if subject and subject.type=='ARMATURE' else None)
                if not group:raise ValueError('请先从大纲中选中要收起的定位标记组')
                for marker in visible_binding_markers(context.view_layer,group):
                    marker.hide_set(True,view_layer=context.view_layer)
                s.status='定位标记已收起'
            elif self.action=='REFRESH':
                from .library_index import invalidate
                from .library_actions import root
                from .asset_library import migrate_trash_previews
                migrate_trash_previews(root=root(context))
                invalidate(root(context));refresh_library(context);s.status=f'本地动作：{s.library_total}'
            elif self.action in {'PAGE_NEXT','PAGE_PREVIOUS'}:
                s.library_selected_asset='';s.library_index=-1
                s.library_page=max(0,min(s.library_pages-1,s.library_page+(1 if self.action=='PAGE_NEXT' else -1)))
                refresh_library(context)
            elif self.action=='SCAN':
                from . import preferences,library_actions
                folder=Path(bpy.path.abspath(preferences.settings(context).download_folder))
                if not folder.is_dir():raise ValueError('请选择下载目录')
                from .asset_library import enqueue
                count=0
                for path in sorted(folder.iterdir()):
                    if path.is_file() and path.suffix.lower()=='.fbx':
                        try:
                            enqueue(path,{'source':'mixamo','require_mixamo':True},root=library_actions.root(context));count+=1
                        except (OSError,ValueError):pass
                library_actions.start_queue(context);s.library_status=f'已排队 {count} 个文件'
            elif self.action=='FAVORITE':
                from .asset_library import set_favorite
                from .library_actions import root,_selected
                item=_selected(context);set_favorite(item['id'],not item.get('favorite',False),root=root(context));refresh_library(context)
            elif self.action=='SET_TAGS':
                from .asset_library import set_tags
                from .library_actions import root
                item=_library_item(context);set_tags(item.asset_id,[tag.strip() for tag in item.tags.replace('，',',').split(',') if tag.strip()],root=root(context));s.status='标签已保存'
            elif self.action=='PREVIEW':preview_asset(context)
            elif self.action=='PREVIEW_GENERATED':_preview_generated(context)
            elif self.action=='REPREVIEW':
                from .ui_state import refresh_preview
                refresh_preview(context)
            elif self.action=='PREVIEW_SCENE':
                from .scene_actions import preview
                preview(context,replace_stale=self.replace_stale)
            elif self.action=='APPLY':
                from .character_actions import commit_preview
                commit_preview(context,s.action_name,replace_stale=self.replace_stale)
            elif self.action=='IMPORT_BAKE':_import_bake(context)
            elif self.action=='CANCEL_PREVIEW':
                from .motion import cancel_preview
                cancel_preview(context);restore_preview_reference(context);s.preview_active=False;s.status='已恢复预览前的动作'
                _bump_preview_revision(context)
                from .ui_state import clear_preview
                clear_preview(context)
            elif self.action=='WATCH':_start_watch(context)
            elif self.action=='STOP_WATCH':
                jobs.cancel_watch(s.watch_job_id);s.watch_status='正在停止下载监听…'
            elif self.action=='CONNECT':
                from .mixamo_worker import open_official_site
                result=open_official_site();s.status=result['message']
                if not result.get('ok'):raise ValueError(result['message'])
            elif self.action=='PREPARE_UPLOAD':
                from .export import export_character,export_mesh
                folder=jobs.new_job('mixamo_upload_copy',{})
                active=context.view_layer.objects.active
                path=folder/'character.fbx'
                if active and active.type=='MESH':export_mesh(context,path)
                else:export_character(context,_target(context),path,False)
                from . import rig_assistant
                rig_assistant.begin(context,folder,path)
                if not s.watch_active:
                    try:_start_watch(context)
                    except (OSError,ValueError,RuntimeError):
                        os.startfile(str(folder));s.status='副本已导出，请先设置接收目录'
                        return {'FINISHED'}
                os.startfile(str(folder));s.status='副本已导出，网页绑定后自动接收'
            elif self.action=='CHECK_RUNTIME':
                _start_runtime_task(context,'check')
            elif self.action=='SETUP':
                from . import runtime
                current=_runtime_status(context)
                if current.get('runtime_ready') and current.get('weights_ready') and current.get('hands',{}).get('ready'):
                    s.status='环境就绪，无需重复准备' if current.get('ready') else '请导入 SMPL-X'
                    return {'FINISHED'}
                _start_runtime_task(context,'install')
            elif self.action=='GENERATE':
                _generate(context)
            elif self.action=='IMPORT_RESULT':
                # Compatibility for a saved old button; never read an unrelated render/setup job.
                if not s.video_job_id:raise ValueError('没有待恢复的视频任务')
                folder=data_root()/'jobs'/s.video_job_id
                result=read_json(folder/'result.json',{})
                if not _motion_result_succeeded(result):raise ValueError('此视频任务尚无可预览的成功结果')
                _video_done(result,folder,auto_preview=False)
                _preview_generated(context)
            elif self.action=='CANCEL_JOB':
                if not s.busy or not jobs.cancel(s.job_id):return {'CANCELLED'}
                s.job_state='cancelling';s.status='正在取消…'
            elif self.action=='OPEN_DATA':os.startfile(str(data_root()))
            elif self.action=='SMPLX_URL':
                import webbrowser
                webbrowser.open('https://smpl-x.is.tue.mpg.de/')
            elif self.action=='OPEN_LOG':
                folder=data_root()/'jobs'/s.job_id
                if not folder.is_dir():raise ValueError('尚无任务日志')
                os.startfile(str(folder))
            elif self.action=='RENDER':
                _require_task_slot(context)
                from .export import start_render
                folder,command=start_render(context);_launch(context,folder,command)
            elif self.action=='EXPORT_PREVIS_FBX':
                from .export import start_previs_export
                _require_task_slot(context)
                folder,command=start_previs_export(context)
                _launch(context,folder,command)
            elif self.action=='EXPORT':
                from .ui_state import ensure_current_preview
                ensure_current_preview(context)
                from .export import export_character
                folder=Path(bpy.path.abspath(s.output_path)) if s.output_path else data_root()/'exports'
                path=folder/(s.output_name+('.fbx' if s.export_format=='FBX' else '.glb'))
                if path.exists():raise ValueError('输出名称已存在，请换一个名称')
                armature=_target(context)
                if s.export_format=='FBX' or s.export_convert_ik:
                    from .export import start_previs_export
                    _require_task_slot(context)
                    folder,command=start_previs_export(context,path,character=armature)
                    _launch(context,folder,command)
                else:
                    export_character(context,armature,path);s.status='角色动画已导出'
            elif self.action=='CAMERA':
                if context.scene.camera:raise ValueError('场景已有摄像机，请直接调整现有镜头')
                from mathutils import Vector
                arm=_target(context);center=arm.matrix_world.translation+Vector((0,0,1))
                data=bpy.data.cameras.new('OcTap Preview');cam=bpy.data.objects.new('OcTap Preview',data);context.collection.objects.link(cam)
                cam.location=center+Vector((3,-5,2));cam.rotation_euler=(center-cam.location).to_track_quat('-Z','Y').to_euler();context.scene.camera=cam
                s.status='已创建预览摄像机，可自行调整'
            else:raise ValueError('未知操作：'+self.action)
            return {'FINISHED'}
        except Exception as exc:
            from .ui_state import set_status
            set_status(context,str(exc),error=True)
            self.report({'ERROR'},str(exc));return {'CANCELLED'}


class OM_OT_ExportJobLog(bpy.types.Operator, ExportHelper):
    bl_idname = 'octap_motion.export_job_log'
    bl_label = '导出诊断日志'
    bl_description = '导出当前素材的人物、镜头耗时、缓存、设备和近期失败记录'
    filename_ext = '.zip'
    filter_glob: StringProperty(default='*.zip', options={'HIDDEN'})
    job_id: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})

    def _records(self, context):
        from .job_diagnostics import select_jobs
        scene = context.scene
        settings = _settings(context)
        source = bpy.path.abspath(settings.video_path) if settings.video_path else ''
        shots = scene.octap_motion_shots
        visible = scene.get('octap_previs_result') or shots.previs_result
        project = Path(bpy.path.abspath(visible)).parent.name if visible else shots.previs_job_id
        folder, related, selection = select_jobs(data_root()/'jobs', current=settings.job_id, source=source,
                                                  project=project, requested=self.job_id)
        people = scene.octap_motion_people
        selection['scene_at_export'] = dict(busy=settings.busy, job_state=settings.job_state, job_kind=settings.job_kind,
            shot_recognition=shots.recognize_shots, auto_execute=shots.auto_execute, shot_manifest=bool(shots.manifest),
            has_previs=bool(visible), people_mode=people.mode, people_list_count=len(people.people))
        return folder, related, selection

    def invoke(self, context, event):
        try:
            folder, _, _ = self._records(context)
        except (OSError, ValueError) as error:
            self.report({'WARNING'}, str(error))
            return {'CANCELLED'}
        from time import strftime
        self.job_id = folder.name if folder else ''
        label = self.job_id or strftime('环境-%Y%m%d_%H%M%S')
        self.filepath = str(Path.home() / f'OcTap-Motion-诊断-{label}.zip')
        return ExportHelper.invoke(self, context, event)

    def execute(self, context):
        from . import __version__, job_diagnostics
        try:
            folder, related, selection = self._records(context)
            path = bpy.path.ensure_ext(bpy.path.abspath(self.filepath), self.filename_ext)
            job_diagnostics.export(folder, path, addon_version=__version__, blender_version=bpy.app.version_string,
                                   related=related, selection=selection)
        except (OSError, ValueError) as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}
        self.report({'INFO'}, '已导出诊断日志')
        return {'FINISHED'}


class OM_OT_ExportPrevisFBX(bpy.types.Operator,ExportHelper):
    bl_idname='octap_motion.export_previs_fbx'
    bl_label='导出整段预演 FBX'
    filename_ext='.fbx'
    filter_glob:StringProperty(default='*.fbx',options={'HIDDEN'})

    def draw(self,context):
        from .ui import draw_fbx_options
        draw_fbx_options(self.layout,context.scene.octap_motion)

    @classmethod
    def poll(cls,context):
        from .previs_project import is_project
        return context.scene is not None and is_project(context.scene) and not context.scene.octap_motion.busy

    def execute(self,context):
        from .export import start_previs_export
        try:
            _require_task_slot(context)
            path=bpy.path.ensure_ext(bpy.path.abspath(self.filepath),'.fbx')
            folder,command=start_previs_export(context,path)
            _launch(context,folder,command)
        except (RuntimeError,ValueError,OSError) as exc:
            self.report({'ERROR'},str(exc));return {'CANCELLED'}
        return {'FINISHED'}


class OM_OT_ImportPrevisFBX(bpy.types.Operator,ImportHelper):
    bl_idname='octap_motion.import_previs_fbx'
    bl_label='导入整段预演 FBX'
    filename_ext='.fbx'
    filter_glob:StringProperty(default='*.fbx',options={'HIDDEN'})

    def execute(self,context):
        from .previs_fbx import import_scene
        try:import_scene(context,bpy.path.abspath(self.filepath))
        except (RuntimeError,ValueError,OSError) as exc:
            self.report({'ERROR'},str(exc));return {'CANCELLED'}
        return {'FINISHED'}


def _export_previs_menu(menu,context):
    menu.layout.operator('octap_motion.export_previs_fbx',text='OcTap 整段预演 (.fbx)')
    menu.layout.operator('octap_motion.export_previs_blend',text='OcTap Blender 工程 (.blend)',icon='FILE_BLEND')


def _import_previs_menu(menu,context):
    menu.layout.operator('octap_motion.import_previs_fbx',text='OcTap 整段预演 (.fbx)')


_CLASSES=(OM_OT_File,OM_OT_SaveAsset,OM_OT_Action,OM_OT_ExportJobLog,OM_OT_ExportPrevisFBX,OM_OT_ImportPrevisFBX)
def register():
    from .previs_blend_export import OCTAP_OT_export_previs_blend
    bpy.utils.register_class(OCTAP_OT_export_previs_blend)
    for cls in _CLASSES:bpy.utils.register_class(cls)
    bpy.types.TOPBAR_MT_file_export.append(_export_previs_menu)
    bpy.types.TOPBAR_MT_file_import.append(_import_previs_menu)
def unregister():
    from .previs_blend_export import OCTAP_OT_export_previs_blend
    bpy.types.TOPBAR_MT_file_import.remove(_import_previs_menu)
    bpy.types.TOPBAR_MT_file_export.remove(_export_previs_menu)
    for cls in reversed(_CLASSES):bpy.utils.unregister_class(cls)
    bpy.utils.unregister_class(OCTAP_OT_export_previs_blend)
