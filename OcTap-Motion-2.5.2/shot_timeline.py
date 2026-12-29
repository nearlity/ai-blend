"""Editable source shots, timeline markers and independent camera/body previs."""
import json,os,uuid
from functools import lru_cache
from pathlib import Path
import bpy
from bpy.app.handlers import persistent
from bpy.props import StringProperty,BoolProperty,FloatVectorProperty,IntProperty,PointerProperty,EnumProperty
from .storage import read_json,atomic_json,data_root,file_hash
from . import shot_detection, previs_cast, previs_worker_repair, previs_project
from bpy.props import CollectionProperty

_marker_keymaps = []
_cast_swatches = None
_worker_repair_needed = False


def require_previs_worker(source=None):
    global _worker_repair_needed
    try:
        path = previs_worker_repair.require_worker(Path(__file__).parent, source)
    except (OSError, ValueError):
        _worker_repair_needed = True
        raise
    _worker_repair_needed = False
    return path


def _view_handlers():
    from . import agent_api,previs_scene
    handlers = bpy.app.handlers
    return [(handlers.undo_pre,previs_scene.remember_undo_views),
            (handlers.redo_pre,previs_scene.remember_undo_views),
            (handlers.undo_post,previs_scene.restore_undo_views),
            (handlers.redo_post,previs_scene.restore_undo_views),
            (handlers.undo_post,agent_api.forget_undone_requests),
            (handlers.redo_post,agent_api.forget_undone_requests),
            (handlers.load_pre,agent_api.reset_document),
            (handlers.load_pre,previs_scene.reset_undo_views)]


def _mode_get(settings):
    return 0 if settings.character_family=='BLOCK' else 1


def _mode_set(settings,value):
    settings.character_family='BLOCK' if value==0 else ('BASE' if settings.standard_model.startswith('BASE') else 'BOTS')


def _model_changed(settings,context):
    if settings.character_family!='BLOCK':settings.character_family='BASE' if settings.standard_model.startswith('BASE') else 'BOTS'


@persistent
def _restore_legacy_focus(_):
    # Earlier versions did not write the default enum into a saved source scene.
    for scene in bpy.data.scenes:
        settings=scene.octap_motion_shots
        if scene.library or settings.is_property_set('people_focus'):continue
        result=settings.previs_result or scene.get('octap_previs_result')
        record=_metadata(result,'previs') if result else None
        video=scene.octap_motion.video_path
        if record and (not video or record[0]==Path(bpy.path.abspath(video)).resolve()):
            settings.people_focus=record[2][2]
        elif settings.input_key and settings.input_key==input_key(scene):
            settings.people_focus='KEY'


def _recognition_changed(settings,context):
    if settings.recognize_shots and not settings.is_property_set('character_family'):
        settings.motion_mode='SIMPLIFIED'


def _resume_recognition(settings):
    # Existing jobs and files already have a cast. Enabling their panel restores it.
    fields=('character_family','cast_source','block_model')
    saved={key:getattr(settings,key) for key in fields if settings.is_property_set(key)}
    settings.recognize_shots=True
    for key in fields:
        if key in saved:setattr(settings,key,saved[key])
        else:settings.property_unset(key)


def _refresh_reference(settings,context):
    from .previs_reference_view import refresh
    refresh(settings,context)


def _reveal_active_shot_cameras():
    for window in bpy.context.window_manager.windows:
        scene, layer = window.scene, window.view_layer
        camera = scene.camera
        if (scene.get('octap_previs_result') and camera and camera.name in layer.objects
                and camera.hide_get(view_layer=layer)
                and any(marker.camera == camera for marker in scene.timeline_markers)):
            camera.hide_set(False, view_layer=layer)


@persistent
def _show_active_shot_camera(scene, _depsgraph=None):
    # Blender switches the marker camera after frame_change_post. Wait until
    # the next UI tick to read it and edit the view layer outside evaluation.
    if (scene.get('octap_previs_result') and not bpy.app.background
            and not bpy.app.timers.is_registered(_reveal_active_shot_cameras)):
        bpy.app.timers.register(_reveal_active_shot_cameras)


@persistent
def _restore_shot_camera_visibility(_):
    if bpy.context.scene:
        _show_active_shot_camera(bpy.context.scene)


DEFAULT_PREVIS = dict(fast_mode=False, people_focus='ALL', block_model='REFERENCE',
                      character_family='BLOCK', standard_model='Y_BOT', include_blockout=True,
                      enhanced_blockout=True, height_scaling=True)


class OM_Shots(bpy.types.PropertyGroup):
    keyframe_spacing:IntProperty(name='控制器目标间隔',description='所有人物的有键姿态控制器分别精简。0 为自适应；动作转折或接触处会按需加密',min=0,max=30,default=0)
    color_reference:PointerProperty(name='参考角色',type=bpy.types.Object)
    color_only_shot:BoolProperty(name='只改本镜头',default=False)
    show_quality:BoolProperty(name='初稿质量',description='查看当前镜头需要核对的原片帧',default=False)
    show_reference:BoolProperty(name='原片同步显示',description='在预演视口左上角显示时间轴当前帧对应的原片画面',default=False,update=_refresh_reference)
    expanded:BoolProperty(name='镜头',default=False)
    recognize_shots:BoolProperty(name='白模预演',description='按镜头生成人物与相机，可选场景白模。关闭时只生成动作',default=False,update=_recognition_changed)
    auto_execute:BoolProperty(name='自动执行',description='解析素材后自动生成并打开预演',default=False)
    fast_mode:BoolProperty(name='快速模式',description='减少额外分析，更快生成预演初稿',default=DEFAULT_PREVIS['fast_mode'])
    manifest:StringProperty(options={'HIDDEN'})
    input_key:StringProperty(options={'HIDDEN'})
    job_id:StringProperty(options={'HIDDEN'})
    selected:IntProperty(default=0,min=0,options={'HIDDEN'})
    preview:StringProperty(options={'HIDDEN'})
    previs_result:StringProperty(options={'HIDDEN'})
    previs_key:StringProperty(options={'HIDDEN'})
    previs_job_id:StringProperty(options={'HIDDEN'})
    retake_job_id:StringProperty(options={'HIDDEN'})
    original_scene:PointerProperty(type=bpy.types.Scene,options={'HIDDEN'})
    applied_scene:PointerProperty(type=bpy.types.Scene,options={'HIDDEN'})
    character_family:EnumProperty(name='预演角色',items=[('BASE','基础人模',''),('BOTS','X / Y Bot',''),('BLOCK','方块人','FK 副本，按人物区分颜色')],default=DEFAULT_PREVIS['character_family'])
    motion_mode:EnumProperty(name='动作版本',items=[('SIMPLIFIED','简化白模','方块人动作趋势预演',0),('STANDARD','标准角色','保留标准骨骼动作，支持换角',1)],get=_mode_get,set=_mode_set)
    height_scaling:BoolProperty(name='按原片区分身高',description='有可靠对照时，按原片身高差等比缩放内置白模',default=DEFAULT_PREVIS['height_scaling'])
    cast_source:EnumProperty(name='角色来源',items=[('BUILTIN','内置',''),('SCENE','自定义','')],default='BUILTIN')
    cast_lead_only:BoolProperty(name='仅用于主角',default=False,description='其余人物沿用内置角色，逐人指定优先')
    lead_identity:StringProperty(options={'HIDDEN'})
    cast_target:PointerProperty(name='场景角色',type=bpy.types.Object,poll=previs_cast._poll)
    cast_overrides:CollectionProperty(type=previs_cast.OM_CastSlot)
    block_model:EnumProperty(name='白模角色',items=[('REFERENCE','参考小人','按样本保存姿态制作'),('CLASSIC','经典小人','原版白模'),
        ('RIGIFY','Rigify 白模角色','参考小人网格，使用原生 Rigify 手脚 IK')],default=DEFAULT_PREVIS['block_model'])
    standard_model:EnumProperty(name='角色',items=[('BASE_1','基础 1',''),('BASE_2','基础 2',''),('X_BOT','X Bot',''),('Y_BOT','Y Bot','')],default=DEFAULT_PREVIS['standard_model'],update=_model_changed)
    enhanced_blockout:BoolProperty(name='轮廓增强',description='按原片多帧轮廓与深度拟合布景和可见道具',default=DEFAULT_PREVIS['enhanced_blockout'])
    include_blockout:BoolProperty(name='生成场景白模',default=DEFAULT_PREVIS['include_blockout'])
    held_prop_mode:EnumProperty(name='手持道具',items=[
        ('AUTO','自动','识别并生成有握持证据的可编辑道具'),
        ('OBSERVE','仅识别','记录物件、持有人和握持区间，保留原动作'),
        ('OFF','关闭','跳过手持道具识别与装配')],default='AUTO')
    people_focus:EnumProperty(name='人物范围',items=[
        ('KEY','主要人物','优先生成镜头主体，自动略过能可靠区分的背景观众',0),
        ('ALL','全部人物','生成所有已识别的人物，包括远处观众',1)],default=DEFAULT_PREVIS['people_focus'])


def input_key(scene):
    path=Path(bpy.path.abspath(scene.octap_motion.video_path)).resolve()
    try:stat=path.stat();stamp=(stat.st_size,stat.st_mtime_ns)
    except OSError:stamp=None
    return json.dumps([str(path),stamp])


def load(scene):
    from . import previs_project
    embedded=previs_project.load(scene)
    if embedded:return embedded
    value=scene.octap_motion_shots
    if _current_manifest(scene,input_key(scene)):
        return shot_detection.validate(read_json(bpy.path.abspath(value.manifest),{}))
    from . import previs_resume
    take=previs_resume.saved_take(scene)
    if take:return previs_project.load(take)
    raise ValueError('请先解析当前视频镜头')


@lru_cache(maxsize=32)
def _shot_metadata(path,stamp,size,kind):
    # The panel redraws on mouse movement. Keep only the small comparison
    # fields in memory, and refresh them when the file changes.
    data=read_json(path,{})
    if kind=='manifest':
        shot_detection.validate(data)
    elif data.get('schema')!='octap-previs-1':
        return None
    cuts=tuple((s['first'],s['end']) for s in data['shots'])
    if not cuts:return None
    from . import previs_resume
    return Path(data['source']).resolve(),cuts,previs_resume.result_options(data)


def _metadata(path,kind):
    if not path:return None
    if path.startswith('//'):path=bpy.path.abspath(path)
    try:
        info=Path(path).stat()
        return _shot_metadata(path,info.st_mtime_ns,info.st_size,kind)
    except (OSError,ValueError,KeyError,TypeError,AttributeError):
        return None


def _current_manifest(scene,key):
    value=scene.octap_motion_shots
    if value.input_key!=key:return None
    data=_metadata(value.manifest,'manifest')
    if data and data[0]==Path(bpy.path.abspath(scene.octap_motion.video_path)).resolve():
        return data
    return None


def primary_action(scene):
    key=input_key(scene)
    value=scene.octap_motion_shots
    from . import previs_resume
    manifest=_current_manifest(scene,key)
    if manifest and value.previs_key==key:
        result=_metadata(value.previs_result,'previs')
        if result and result[:2]==manifest[:2] and result[2]==previs_resume.owner_options(scene):
            return '打开预演','PREVIS_PREVIEW'
    if previs_resume.saved_take(scene,manifest):
        return '打开预演','PREVIS_PREVIEW'
    return ('生成预演','GENERATE_AND_SHOW') if manifest else ('解析素材','MATERIAL_ANALYZE')


def result_matches(scene):
    return primary_action(scene)[1]=='PREVIS_PREVIEW'


def accept(scene,folder):
    value=scene.octap_motion_shots;job=read_json(Path(folder)/'job.json',{});result=read_json(Path(folder)/'result.json',{})
    if (Path(folder)/'cancel.request').exists():return
    if not result.get('ok') or job.get('shot_input_key')!=input_key(scene):return
    plate=read_json(Path(folder)/'source-plate.json',{})
    if plate and plate.get('original')==job.get('input') and Path(plate['effective']).is_file():
        from .plate_picker import _select
        _select(scene,Path(plate['original']),Path(plate['effective']))
    key=input_key(scene)
    if result.get('shot_manifest') and (job.get('analyze_shots') or not result.get('previs_result') or not value.manifest):
        value.manifest=result['shot_manifest'];value.input_key=key;value.selected=0
        if not result.get('previs_result'):
            value.previs_result='';value.previs_key='';value.previs_job_id=''
    if result.get('previs_result'):
        value.previs_result=result['previs_result'];value.previs_key=key
        from . import previs_result_cache
        previs_result_cache.remember(folder)
        if not value.is_property_set('people_focus'):
            record=_metadata(value.previs_result,'previs')
            value.people_focus=job.get('people_focus',record[2][2] if record else 'KEY')
    if value.manifest and not value.is_property_set('recognize_shots'):
        _resume_recognition(value)


def restore(scene):
    from . import previs_project,previs_resume
    if scene.get(previs_project.KEY):
        previs_resume.reconnect(scene)
    previs_project.restore(scene)
    value=scene.octap_motion_shots
    settings=scene.octap_motion
    # A scene saved mid-job may still point at the preceding completed result.
    if (settings.busy and settings.job_id and settings.job_id in (value.job_id,value.previs_job_id)
            and Path(settings.job_id).name==settings.job_id):
        accept(scene,data_root()/'jobs'/settings.job_id)
    if value.previs_job_id and Path(value.previs_job_id).name==value.previs_job_id and not value.previs_result:
        accept(scene,data_root()/'jobs'/value.previs_job_id)
    if value.job_id and Path(value.job_id).name==value.job_id:
        folder=data_root()/'jobs'/value.job_id
        # Do not overwrite a manually edited derived manifest on reopen.
        if not value.manifest:accept(scene,folder)
    if not value.is_property_set('recognize_shots') and (value.preview or (value.manifest and value.input_key==input_key(scene))):
        _resume_recognition(value)


def begin(scene):
    value=scene.octap_motion_shots;manifest=load(scene)
    if value.preview:raise ValueError('请先应用或取消镜头标记')
    fps=scene.render.fps/scene.render.fps_base;origin=scene.frame_start
    saved=dict(start=origin,end=scene.frame_end,current=scene.frame_current,markers=[])
    value.preview=json.dumps(saved)
    try:
        for row in manifest['shots']:
            name='OcTap 镜头 '+row['id'];used={m.name for m in scene.timeline_markers};suffix=1;base=name
            while name in used:name=f'{base} ({suffix})';suffix+=1
            frame=origin+round(row['start_seconds']*fps)
            marker=scene.timeline_markers.new(name,frame=frame)
            saved['markers'].append(dict(name=marker.name,frame=marker.frame));value.preview=json.dumps(saved)
        scene.frame_end=max(origin,origin+round(manifest['duration']*fps)-1)
        scene.frame_set(origin)
    except Exception:
        finish(scene,False);raise


def finish(scene,keep=False):
    value=scene.octap_motion_shots
    if not value.preview:return
    saved=json.loads(value.preview)
    if not keep:
        for row in saved['markers']:
            marker=next((m for m in scene.timeline_markers if m.name==row['name'] and m.frame==row['frame'] and m.camera is None),None)
            if marker:scene.timeline_markers.remove(marker)
        scene.frame_start=saved['start'];scene.frame_end=saved['end'];scene.frame_set(saved['current'])
    value.preview=''


def _job_finished(owner, preview_window, result, folder, open_revision=None):
    if not result.get('ok') or (folder/'cancel.request').exists():
        return
    try:
        if owner not in bpy.data.scenes[:] or owner.octap_motion.job_id != folder.name:
            return
    except ReferenceError:
        return
    accept(owner,folder)
    if preview_window is None or not result.get('previs_result'):
        return
    value=owner.octap_motion_shots
    if (value.previs_job_id!=folder.name or value.previs_result!=result['previs_result']
            or not result_matches(owner)):
        return
    # The initiating window may have been closed, or the user may now be
    # working in a different scene. Keep the result available in its source.
    try:
        if preview_window.scene!=owner or preview_window not in bpy.context.window_manager.windows[:]:
            return
    except ReferenceError:
        return
    if open_revision is not None:
        from .agent_api import revision
        if revision(owner) != open_revision:
            return
    from . import previs_open
    with bpy.context.temp_override(window=preview_window):
        previs_open.request(bpy.context,value.previs_result,automatic=True)


class OM_OT_RepairPrevisWorker(bpy.types.Operator):
    bl_idname = 'octap_motion.repair_previs_worker'
    bl_label = '检测并修复'
    bl_description = '检查预演脚本和已装资源，自动修复可恢复的问题'
    bl_options = {'INTERNAL'}
    filepath: StringProperty(name='完整插件安装包', subtype='FILE_PATH', options={'SKIP_SAVE'})
    filter_glob: StringProperty(default='*.zip', options={'HIDDEN', 'SKIP_SAVE'})
    check_resources: BoolProperty(options={'HIDDEN', 'SKIP_SAVE'})

    def invoke(self, context, event):
        return self.repair(context, offer_zip=True)

    def execute(self, context):
        return self.repair(context)

    def repair(self, context, *, offer_zip=False):
        from . import operators
        try:
            operators._require_task_slot(context)
            source = bpy.path.abspath(self.filepath) if self.filepath else None
            require_previs_worker(source)
            if self.check_resources:
                from .offline_ui import start_repair
                start_repair(context)
        except previs_worker_repair.BundledBackupUnavailable as exc:
            if offer_zip and context.window and not bpy.app.background:
                self.report({'WARNING'}, str(exc))
                context.window_manager.fileselect_add(self)
                return {'RUNNING_MODAL'}
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}
        except (OSError, ValueError, RuntimeError) as exc:
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}
        message = '预演脚本已就绪，正在检测资源。' if self.check_resources else '预演脚本已就绪，可以重新点击生成。'
        self.report({'INFO'}, message)
        return {'FINISHED'}


class OM_OT_Shots(bpy.types.Operator):
    bl_idname='octap_motion.shots'
    bl_label='镜头'
    bl_description='解析镜头、生成独立相机与人物预演，或选择单镜头范围'
    action:StringProperty()
    index:IntProperty(default=0)
    people_focus:StringProperty(options={'HIDDEN','SKIP_SAVE'})
    color_token:StringProperty(options={'HIDDEN','SKIP_SAVE'})
    palette_id:IntProperty(min=0,max=10,options={'HIDDEN','SKIP_SAVE'})

    @classmethod
    def description(cls,context,properties):
        if properties.action == 'CAST_COLOR_PICK' and properties.palette_id:
            from .agent_cast_color import PALETTE_NAMES
            return PALETTE_NAMES[properties.palette_id-1]+' · 允许同色'
        return {
            'CAST_COLOR_JOIN':'保留参考角色，用两段现有动作接成一套可打关键帧的骨架，仅限同镜头短暂遮挡',
            'USE':'将所选镜头的起止秒数填入动作生成范围',
            'RETAKE':'重新识别这一镜的人物、动作、相机和场景白模，可在完整预演中比较并采用',
            'RETAKE_OPEN':'打开已完成的单镜重算候选版本',
            'RETAKE_DISCARD':'放弃当前候选，继续使用已应用的预演',
            'SELECT':'选中本镜摄影机并定位到首帧，可在时间线编辑关键帧',
            'SPLIT':'按当前时间轴帧，把所选镜头拆为两段',
            'MERGE':'去掉与下一镜之间的切点，合成一段',
            'PREVIEW':'在 Blender 时间轴预览切镜标记；取消可恢复原范围和标记',
            'ANALYZE':'重新检测整段素材的切点',
            'PREVIS_REGENERATE':'按当前设置重新生成整段预演',
            'QUALITY_FRAME':'跳到生成质量记录中的原片帧',
        }.get(properties.action,cls.bl_description)

    def execute(self,context):
        from .compat import scene_undo
        scene=context.scene;value=scene.octap_motion_shots
        try:
            action=self.action
            if action.startswith('CAST_COLOR_'):
                from . import agent_cast_color as colors, previs_person
                edits = {'CAST_COLOR_PICK','CAST_COLOR_SWAP','CAST_COLOR_MATCH','CAST_COLOR_RESTORE','CAST_COLOR_ORIGINAL','CAST_COLOR_JOIN'}
                if action in edits or action == 'CAST_COLOR_APPLY':
                    from . import licensing
                    licensing.require_authorized()
                if action in edits:
                    pending=('octap_previs_transaction','octap_previs_replacement','octap_blockout_transaction',
                        'octap_agent_camera_preview','octap_agent_animation_preview','octap_agent_seat_preview',
                        'octap_agent_scene_restore','octap_agent_recovered_person_preview','octap_agent_screen_parts_preview',
                        'octap_agent_actor_range_preview','octap_agent_prop_preview',colors.TRANSACTION)
                    if scene.octap_motion.busy or value.preview or any(scene.get(key) for key in pending):
                        raise ValueError('请先完成当前任务或编辑预览')
                if action == 'CAST_COLOR_REFERENCE':
                    rig = previs_person.character(context.active_object)
                    if not colors.generated(rig):raise ValueError('请先选中生成的简化白模')
                    value.color_reference = rig
                elif action == 'CAST_COLOR_JOIN':
                    from .previs_actor_join import join
                    ref = value.color_reference
                    others = [rig for rig in _selected_color_rigs(context) if rig != ref]
                    if not ref or len(others) != 1 or context.mode not in {'OBJECT', 'POSE'}:
                        raise ValueError('请先设参考角色，再选另一段白模')
                    if context.mode == 'POSE':
                        bpy.ops.object.mode_set(mode='OBJECT')
                    gap = join(scene, ref, others[0])
                    value.color_reference = None
                    context.view_layer.update()
                    if ref.visible_get(view_layer=context.view_layer):
                        ref.select_set(True)
                        context.view_layer.objects.active = ref
                        if bpy.ops.octap_motion.select_person.poll():
                            bpy.ops.octap_motion.select_person()
                    self.report({'INFO'},f'已接续同一角色，过渡 {gap} 帧')
                    scene_undo(context,'接为同一人')
                    if context.area:context.area.tag_redraw()
                    return {'FINISHED'}
                elif action in {'CAST_COLOR_PICK','CAST_COLOR_SWAP','CAST_COLOR_MATCH'}:
                    rigs = _selected_color_rigs(context)
                    names = [rig.name for rig in rigs]
                    if not names:raise ValueError('请先选中生成的简化白模')
                    if action == 'CAST_COLOR_PICK':
                        colors.preview(scene,names,self.palette_id,only_shot=value.color_only_shot)
                    elif action == 'CAST_COLOR_SWAP':
                        if len(names) != 2:raise ValueError('请选择两个人物互换配色')
                        colors.swap(scene,*names,only_shot=value.color_only_shot)
                    else:
                        ref = value.color_reference
                        if not ref or scene.objects.get(ref.name) != ref:raise ValueError('请先设置参考角色')
                        colors.match(scene,names,ref.name,only_shot=value.color_only_shot)
                elif action == 'CAST_COLOR_RESTORE':
                    colors.restore(scene,self.color_token)
                elif action == 'CAST_COLOR_ORIGINAL':
                    colors.restore_original(scene)
                elif action in {'CAST_COLOR_APPLY','CAST_COLOR_CANCEL'}:
                    colors.finish(scene,action == 'CAST_COLOR_APPLY',self.color_token)
                else:return {'CANCELLED'}
                if action != 'CAST_COLOR_REFERENCE':
                    scene_undo(context,'角色配色')
                if context.area:context.area.tag_redraw()
                return {'FINISHED'}
            if action=='QUALITY_FRAME':
                from . import previs_project
                if not previs_project.is_project(scene):return {'CANCELLED'}
                frame = scene.frame_start+self.index-1
                if not scene.frame_start<=frame<=scene.frame_end:return {'CANCELLED'}
                scene.frame_set(frame)
                return {'FINISHED'}
            if action in {'RETAKE','RETAKE_OPEN','RETAKE_DISCARD'}:
                from . import previs_retake
                if action=='RETAKE':previs_retake.submit(context,self.index)
                elif action=='RETAKE_DISCARD':
                    if scene.octap_motion.busy or not previs_retake.available(scene):return {'CANCELLED'}
                    value.retake_job_id=''
                else:previs_retake.present(context)
                return {'FINISHED'}
            if action in {'PREVIS_RETURN','PREVIS_REVISIT'}:
                from . import previs_scene
                if action=='PREVIS_RETURN':
                    previs_scene.return_to_source(context)
                else:
                    previs_scene.revisit(context,previs_scene.applied_for(scene))
                return {'FINISHED'}
            if action in {'MATERIAL_ANALYZE','GENERATE_AND_SHOW','PREVIS_REGENERATE','PREVIS_PREVIEW'}:
                if scene.octap_motion.busy or scene.get('octap_previs_transaction'):return {'CANCELLED'}
                if action=='MATERIAL_ANALYZE':
                    if primary_action(scene)[1]!='MATERIAL_ANALYZE':return {'CANCELLED'}
                    action='GENERATE_AND_SHOW' if value.auto_execute else 'ANALYZE'
                elif action=='GENERATE_AND_SHOW' and result_matches(scene):
                    action='PREVIS_PREVIEW'
                if action=='GENERATE_AND_SHOW':
                    from . import previs_resume
                    if previs_resume.adopt(scene,previs_resume.absolute(scene.octap_motion.video_path)):
                        action='PREVIS_PREVIEW'
                elif action=='PREVIS_REGENERATE':
                    action='GENERATE_AND_SHOW'
            if action in {'PREVIS_APPLY','PREVIS_CANCEL','PREVIS_PREVIEW'}:
                from . import previs_scene
                if action=='PREVIS_PREVIEW':
                    if not result_matches(scene):raise ValueError('请先按当前设置生成预演')
                    from . import previs_resume
                    applied=previs_resume.saved_take(scene,_current_manifest(scene,input_key(scene)))
                    if applied is None:
                        applied=previs_scene.applied_for(scene,value.previs_result)
                    if applied is None:
                        from . import previs_open
                        previs_open.request(context,value.previs_result)
                    else:
                        current=previs_resume.absolute(scene.octap_motion.video_path)
                        if current.is_file() and current!=previs_resume.absolute(applied.octap_motion.video_path):
                            previs_resume.reconnect(applied,current)
                        previs_scene.revisit(context,applied)
                else:
                    if not scene.get('octap_previs_transaction'):return {'CANCELLED'}
                    previs_scene.finish(context,action=='PREVIS_APPLY')
                    scene_undo(context,'应用预演' if action=='PREVIS_APPLY' else '取消预演')
                return {'FINISHED'}
            if action in {'APPLY','CANCEL'}:
                if not value.preview:return {'CANCELLED'}
                finish(scene,action=='APPLY')
                scene_undo(context,'应用镜头标记' if action=='APPLY' else '取消镜头标记')
                return {'FINISHED'}
            if scene.octap_motion.busy:raise ValueError('请等待当前任务完成')
            if action in {'ANALYZE','PREVIS_GENERATE','GENERATE_AND_SHOW'}:
                if value.preview:raise ValueError('请先应用或取消镜头标记')
                from . import jobs,runtime,operators
                operators._require_task_slot(context)
                source=Path(bpy.path.abspath(scene.octap_motion.video_path))
                if not source.is_file():raise ValueError('请先选择视频')
                generate=action!='ANALYZE'
                worker=require_previs_worker() if generate else Path(__file__).with_name('shot_worker.py')
                if not runtime.runtime_python().is_file():raise ValueError('请先连接视频 AI 资源')
                payload=dict(input=str(source),shot_input_key=input_key(scene),
                             auto_source_plate=str(source.resolve())!=scene.get('octap_plate_video'),
                             fast_mode=value.fast_mode,pose_sampling=getattr(scene.octap_motion,'pose_sampling','DEDUP'))
                panel_focus=value.people_focus
                if generate:
                    from . import previs_model, my_characters
                    my_characters.ensure_cast(context)
                    if _current_manifest(scene,payload['shot_input_key']):
                        payload.update(shot_manifest=value.manifest,shot_manifest_sha256=file_hash(value.manifest))
                    elif value.recognize_shots:
                        payload['analyze_shots']=True
                    else:
                        raise ValueError('请先解析当前视频镜头')
                    if previs_model.locate() is None:raise ValueError('请先连接相机资源')
                    focus=self.people_focus or panel_focus
                    if focus not in {'KEY','ALL'}:raise ValueError('无效的人物范围')
                    payload.update(include_blockout=value.include_blockout,held_prop_mode=value.held_prop_mode,
                                   motion_profile=value.motion_mode,character_model=value.standard_model,block_model=value.block_model,
                                   people_focus=focus,cast_signature=previs_cast.signature(value),enhanced_blockout=value.enhanced_blockout,
                                   height_scaling=value.height_scaling)
                folder=jobs.new_job('video',payload)
                preview_window=context.window if action=='GENERATE_AND_SHOW' else None
                if preview_window:
                    from .agent_api import revision
                    open_revision=revision(scene)
                else:
                    open_revision=None
                def done(result,path):
                    _job_finished(scene,preview_window,result,path,open_revision)
                command=[str(runtime.runtime_python()),'-X','utf8','-E','-s','-B',str(worker),'--job',str(folder/'job.json')]
                operators._launch(context,folder,command,done)
                # Save the panel's choice even for analysis-only and per-job API overrides.
                if not value.is_property_set('people_focus'):
                    value.people_focus=panel_focus
                if generate:value.previs_job_id=folder.name
                else:value.job_id=folder.name
            elif self.action=='PREVIEW':
                begin(scene)
                scene_undo(context,'预览镜头标记')
            else:
                data=load(scene)
                if self.action=='SELECT':
                    from . import previs_project
                    if previs_project.is_project(scene):
                        from .agent_camera import _range, select
                        first, _, marker = _range(scene, data['shots'][self.index])
                        scene.frame_set(first)
                        if not select(context, marker.camera):
                            raise ValueError('摄影机所在集合不可选，请检查大纲中的可见性与选择限制')
                    value.selected=self.index
                elif self.action=='USE':
                    row=data['shots'][value.selected]
                    scene.octap_motion.start_seconds=row['start_seconds'];scene.octap_motion.end_seconds=row['end_seconds']
                elif self.action in {'SPLIT','MERGE'}:
                    if value.preview:raise ValueError('请先应用或取消镜头标记')
                    seconds=(scene.frame_current-scene.frame_start)/(scene.render.fps/scene.render.fps_base)
                    import numpy as np
                    frame=int(np.searchsorted(data['timestamps_s'],seconds))
                    result=shot_detection.edit(data,self.action,value.selected,frame)
                    result['derived_from']=value.manifest
                    folder=data_root()/'shots'/uuid.uuid4().hex;folder.mkdir(parents=True)
                    atomic_json(folder/'shots.json',result);value.manifest=str(folder/'shots.json')
                    value.previs_result='';value.previs_key='';value.previs_job_id=''
                    scene_undo(context,'拆分镜头' if self.action=='SPLIT' else '合并镜头')
                else:raise ValueError('未知镜头操作')
            return {'FINISHED'}
        except Exception as exc:
            self.report({'ERROR'},str(exc));return {'CANCELLED'}


class OM_OT_ShotCamera(bpy.types.Operator):
    bl_idname = 'octap_motion.edit_shot_camera'
    bl_label = '编辑镜头摄像机'
    bl_options = {'REGISTER', 'UNDO'}
    mode:EnumProperty(items=[('OFFSET','整体调整这一镜机位',''),
                             ('CLEAR','清除这一镜摄像机动画','')])
    location:FloatVectorProperty(name='世界位移', size=3, subtype='TRANSLATION', unit='LENGTH')
    rotation:FloatVectorProperty(name='世界旋转', size=3, subtype='EULER', unit='ROTATION')

    @classmethod
    def poll(cls, context):
        return (context.mode == 'OBJECT' and context.scene is not None
                and bool(context.scene.get('octap_previs_result')) and context.scene.camera is not None)

    def invoke(self, context, event):
        if self.mode == 'CLEAR':
            return context.window_manager.invoke_confirm(self,event)
        return context.window_manager.invoke_props_dialog(self)

    def draw(self, context):
        if self.mode == 'OFFSET':
            self.layout.prop(self,'location')
            self.layout.prop(self,'rotation')

    def execute(self, context):
        from .agent_camera import edit_shot
        scene = context.scene
        source_frame = scene.frame_current-scene.frame_start+1
        try:
            shot = next((s for s in load(scene)['shots'] if s['first'] < source_frame <= s['end']),None)
            if shot is None:
                raise ValueError('当前曝光不在预演镜头内')
            return {'FINISHED'} if edit_shot(context,shot,self.mode,self.location,self.rotation) else {'CANCELLED'}
        except (ValueError, RuntimeError, OSError) as error:
            self.report({'WARNING'},str(error))
            return {'CANCELLED'}


class OM_OT_SelectShotMarker(bpy.types.Operator):
    bl_idname = 'octap_motion.select_shot_marker'
    bl_label = '选择镜头标记与摄像机'
    bl_options = {'INTERNAL'}
    extend:BoolProperty(default=False)

    @classmethod
    def poll(cls, context):
        return (context.mode == 'OBJECT' and context.scene is not None
                and bool(context.scene.get('octap_previs_result')) and bpy.ops.marker.select.poll())

    def invoke(self, context, event):
        # The Markers keymap is shared with the keyframe editors. Only a click
        # on their marker strip belongs to this shortcut.
        if (not getattr(context.space_data, 'show_markers', True)
                or event.mouse_region_y > 30 * context.preferences.system.ui_scale):
            return {'PASS_THROUGH'}
        result = bpy.ops.marker.select('INVOKE_DEFAULT', extend=self.extend, camera=True)
        camera = context.view_layer.objects.active
        if ('FINISHED' in result and camera and camera.type == 'CAMERA'
                and any(marker.select and marker.camera == camera for marker in context.scene.timeline_markers)
                and camera.hide_get(view_layer=context.view_layer)):
            camera.hide_set(False, view_layer=context.view_layer)
            if not camera.hide_select:
                camera.select_set(True, view_layer=context.view_layer)
        return result


def _selected_color_rigs(context):
    from . import agent_cast_color as colors, previs_person
    rigs = {previs_person.character(obj) for obj in context.selected_objects}
    if context.mode == 'POSE':
        rigs.add(previs_person.character(context.active_object))
    return sorted((rig for rig in rigs if colors.generated(rig)), key=lambda rig:rig.name)


def _swatch_icons():
    global _cast_swatches
    if _cast_swatches is None:
        from bpy.utils import previews
        from .agent_cast_color import PALETTE

        # Managed previews survive file loads. In Blender 4.5, releasing
        # a raw triangle icon after a file load can crash Blender on disable.
        swatches = previews.new()
        try:
            for index, color in enumerate(PALETTE):
                preview = swatches.new(str(index))
                rgba = _swatch_rgba(color)
                pixels = [v for y in range(16) for x in range(16)
                          for v in (rgba if 1 <= x < 15 and 1 <= y < 15 else (0.,) * 4)]
                preview.icon_size = 16, 16
                preview.icon_pixels_float = pixels
                preview.image_size = 16, 16
                preview.image_pixels_float = pixels
        except Exception:
            previews.remove(swatches)
            raise
        _cast_swatches = swatches
    return tuple(preview.icon_id for preview in _cast_swatches.values())


def _swatch_rgba(color):
    return (*(12.92*c if c <= .0031308 else 1.055*c**(1/2.4)-.055 for c in color[:3]), 1.)


def draw_cast_color(layout,context):
    from . import agent_cast_color as colors, previs_person
    from .sidebar_layout import Layout
    scene = context.scene
    settings = scene.octap_motion_shots
    reference = settings.color_reference
    rigs = _selected_color_rigs(context)
    active = colors.generated(previs_person.character(context.active_object))
    transaction = json.loads(scene.get(colors.TRANSACTION,'{}'))
    history = json.loads(scene.get(colors.HISTORY,'{}'))
    if not (rigs or active or reference or transaction or history or scene.get(colors.OVERRIDES)):return

    def button(row,text,action,token=''):
        op = row.operator('octap_motion.shots',text=text)
        op.action = 'CAST_COLOR_'+action
        op.color_token = token

    if transaction:
        if transaction.get('notice'):layout.label(text=transaction['notice'])
        row = layout.row(align=True)
        button(row,'采用配色','APPLY',transaction['id'])
        button(row,'取消配色','CANCEL',transaction['id'])
        return
    if rigs:
        selected = {colors.current_color(rig) for rig in rigs}
        palette = layout.row(align=True)
        palette.scale_x = .72
        sidebar = isinstance(layout, Layout)
        icons = () if sidebar else _swatch_icons()
        for i, color in enumerate(colors.PALETTE, 1):
            style = (dict(swatch=_swatch_rgba(color), tooltip=colors.PALETTE_NAMES[i-1]+' · 允许同色') if sidebar
                     else dict(icon_value=icons[i-1]))
            op = palette.operator('octap_motion.shots', text='', depress=selected == {i}, **style)
            op.action = 'CAST_COLOR_PICK'
            op.palette_id = i
        row = layout.row(align=True)
        row.prop(settings,'color_only_shot')
        swap = row.row(align=True);swap.enabled = len(rigs) == 2
        button(swap,'互换颜色','SWAP')
    if reference:layout.label(text='参考角色 · '+reference.name)
    row = layout.row(align=True)
    pick = row.row(align=True);pick.enabled = active
    button(pick,'设为参考角色','REFERENCE')
    match = row.row(align=True);match.enabled = bool(rigs and reference)
    button(match,'匹配角色颜色','MATCH')
    if reference and len([rig for rig in rigs if rig != reference]) == 1:
        button(layout.row(align=True),'接为同一人','JOIN')
    row = layout.row(align=True)
    if history:button(row,'恢复上次配色','RESTORE',next(reversed(history)))
    button(row,'恢复原始配色','ORIGINAL')


@lru_cache(maxsize=1)
def _video_files_ready(raw):
    try:
        status=json.loads(raw)
    except (ValueError,TypeError):
        return None
    return status.get('files_ready') if isinstance(status,dict) else None


def _resource_hint(state):
    # Use only existing snapshots. Scene metadata may predate this computer's
    # installation, so this hint must never prevent a fresh attempt.
    from . import offline_ui
    cached=offline_ui._cache[1]
    video=cached.get('runtime',{}).get('files_ready')
    if video is None:
        video=_video_files_ready(getattr(state,'runtime_info',''))
    camera=cached.get('paths',{}).get('camera')
    if video is False:
        return '设置中安装视频资源' if camera else '设置中检查视频资源和 09 镜头预演'
    if 'paths' in cached and not camera:
        return '设置中安装 09 镜头预演'
    return ''


def draw_generation(layout,context,*,authorized=None):
    from .ui import draw_primary
    scene=context.scene;value=scene.octap_motion_shots;s=scene.octap_motion
    idle=not s.busy and not value.preview
    source_ready=bool(s.video_path) and Path(bpy.path.abspath(s.video_path)).is_file()
    if idle and not source_ready:
        layout.label(text='找不到原片，请重新选择视频' if s.video_path else '请在上方添加视频',icon='INFO')
    elif s.video_duration>0:layout.label(text=f'整段视频 · {s.video_duration:.2f} 秒')
    options=layout.column(align=True);options.enabled=idle
    options.prop(value,'motion_mode',expand=True)
    previs_cast.draw(options,context)
    if value.motion_mode=='SIMPLIFIED' and value.cast_source!='SCENE':
        options.prop(value,'height_scaling')
    options.prop(value,'fast_mode')
    label,action=primary_action(scene)
    if action=='MATERIAL_ANALYZE':label,action='生成预演','GENERATE_AND_SHOW'
    # Match ensure_cast without loading a default character during redraw.
    needs_cast=(action=='GENERATE_AND_SHOW' and value.cast_source=='SCENE'
                and not value.cast_target and not any(slot.target for slot in value.cast_overrides))
    from . import previs_resume
    enabled=idle and (source_ready or action=='PREVIS_PREVIEW' and bool(previs_resume.saved_take(scene))) and not needs_cast
    hint=''
    if idle and source_ready and needs_cast:
        hint='请选择已绑定的人形，或切回内置'
    elif enabled and action=='GENERATE_AND_SHOW':
        if authorized is None:
            from . import licensing
            authorized=licensing.is_authorized()
        hint=_resource_hint(s)
        if not authorized:
            hint='点上方「激活」，在设置检查资源' if hint else '点上方「激活」查看授权'
    if hint:layout.label(text=hint,icon='INFO')
    draw_primary(layout,context,label,action,shots=True,enabled=enabled,emphasize=not hint or not enabled)
    if idle and _worker_repair_needed:
        row = layout.row()
        row.operator_context = 'INVOKE_DEFAULT'
        row.operator('octap_motion.repair_previs_worker', icon='TOOL_SETTINGS').check_resources = True
    options=layout.column(align=True);options.enabled=idle
    options.prop(value,'people_focus')
    options.prop(value,'held_prop_mode')
    options.prop(value,'include_blockout',text='场景白模')
    if value.include_blockout:options.prop(value,'enhanced_blockout')
    return action


def draw_pending(layout,context):
    from . import agent_animation,blockout_scene
    agent_animation.draw(layout,context)
    blockout_scene.draw(layout,context)


def draw_retake(layout,scene,index):
    from . import previs_retake
    row=layout.row(align=True);row.enabled=not scene.octap_motion.busy
    result=previs_retake.available(scene)
    if result:
        op=row.operator('octap_motion.shots',text=f"查看镜头 {result['retake_shot']} 重算结果")
        op.action='RETAKE_OPEN'
        row.operator('octap_motion.shots',text='放弃结果').action='RETAKE_DISCARD'
    else:
        path=scene.get('octap_previs_result')
        if not path or not Path(bpy.path.abspath(path)).is_file():
            return
        op=row.operator('octap_motion.shots',text='重新识别本镜头',icon='FILE_REFRESH')
        op.action='RETAKE';op.index=index


def draw(layout,context,*,main_action=None):
    scene=context.scene;value=scene.octap_motion_shots
    draw_pending(layout,context)
    if scene.get('octap_previs_transaction'):
        if 'octap_retake_index' not in scene and not scene.octap_motion.busy:
            layout.label(text='应用后按 Ctrl+S 保存工程',icon='INFO')
        row=layout.row(align=True);row.enabled=not scene.octap_motion.busy
        row.operator('octap_motion.shots',text='采用单镜重算' if 'octap_retake_index' in scene else '应用预演').action='PREVIS_APPLY'
        row.operator('octap_motion.shots',text='取消').action='PREVIS_CANCEL'
        if 'octap_retake_index' in scene:return
    if value.preview:
        row=layout.row(align=True)
        row.operator('octap_motion.shots',text='应用标记').action='APPLY'
        row.operator('octap_motion.shots',text='取消').action='CANCEL'
    layout.prop(value,'expanded',icon='TRIA_DOWN' if value.expanded else 'TRIA_RIGHT',emboss=False)
    if not value.expanded:return
    box=layout.column(align=True)
    try:data=load(scene)
    except (OSError,ValueError,KeyError):data=None
    from . import previs_project
    if previs_project.is_project(scene) and data:
        from . import previs_sparse
        if not scene.octap_motion.busy:
            state = previs_sparse.state(scene)
            # Drive the switch from the active Actions, not the original generation
            # preference. This also tracks undo, failed fits and reopening a file.
            active = bool(state['editable'])
            row = box.row(align=True)
            row.operator_context='INVOKE_DEFAULT'
            toggle = row.operator('octap_motion.sparse_action',text='精简关键帧',depress=active)
            toggle.action = 'SCENE_RAW' if active else 'SCENE_EDIT'
            if not active:
                box.prop(value,'keyframe_spacing',text='控制器目标间隔（帧）')
            feedback=scene.get('octap_sparse_feedback')
            if state['editable']:
                bone=getattr(context,'active_pose_bone',None)
                if bone and bone.id_data.get(previs_sparse.EDIT):
                    rig=bone.id_data
                    if rig.animation_data and rig.animation_data.action==rig[previs_sparse.EDIT]:
                        from .previs_keyframe_reduce import _keyed_times
                        counts=_keyed_times(rig,rig[previs_sparse.RAW],rig[previs_sparse.EDIT],rig['octap_sparse_slot'],[bone.name])[bone.name]
                        count=scene.get('octap_sparse_actor_count')
                        detail=f"{bone.name}  {counts.get('raw',0)} → {counts.get('editable',0)} 键"
                        feedback=f'{count} 位人物 · {detail}' if count else detail
            if feedback:box.label(text=feedback)
        current=0
        for i,shot in enumerate(data['shots']):
            active=shot['first']<=scene.frame_current-scene.frame_start<shot['end']
            if active:current=i
            op=box.operator('octap_motion.shots',text=f"镜头 {i+1}   {shot['start_seconds']:.2f}–{shot['end_seconds']:.2f} s",depress=active)
            op.action='SELECT';op.index=i
            if active and shot.get('limb_detail_pending'):
                label={'head':'头眼特写待校正','hand':'手臂特写待校正','foot':'脚腿特写待校正','unknown':'人体待校正'}
                box.label(text=label.get(shot.get('detail_kind'),'手脚特写待校正'),icon='INFO')
        if scene.octap_motion.busy:
            from .ui import draw_primary
            draw_primary(box,context,'重新识别本镜头','RETAKE',shots=True)
        else:draw_retake(box,scene,current)
        return
    if not data:return
    if main_action in {'GENERATE_AND_SHOW','PREVIS_PREVIEW'} and not scene.octap_motion.busy and not value.preview:
        row=box.row(align=True)
        row.operator('octap_motion.shots',text='重新解析素材').action='ANALYZE'
        if main_action=='PREVIS_PREVIEW':
            row.operator('octap_motion.shots',text='重新生成预演').action='PREVIS_REGENERATE'
    for i,shot in enumerate(data['shots']):
        op=box.operator('octap_motion.shots',text=f"镜头 {i+1}   {shot['start_seconds']:.2f}–{shot['end_seconds']:.2f} s",depress=i==value.selected)
        op.action='SELECT';op.index=i
    if value.selected>=len(data['shots']):return
    from .preview_images import draw as thumbnail
    thumbnail(box,data['shots'][value.selected].get('thumbnail',''),scale=4)
    row=box.row();row.enabled=not scene.octap_motion.busy
    row.operator('octap_motion.shots',text='设为动作生成范围').action='USE'
    if main_action=='PREVIS_PREVIEW':draw_retake(box,scene,value.selected)
    row=box.row(align=True);row.enabled=not scene.octap_motion.busy and not value.preview
    row.operator('octap_motion.shots',text='当前帧拆分').action='SPLIT'
    merge=row.row(align=True);merge.enabled=value.selected+1<len(data['shots'])
    merge.operator('octap_motion.shots',text='合并下一镜').action='MERGE'
    if not value.preview:
        row=box.row();row.enabled=not scene.octap_motion.busy
        row.operator('octap_motion.shots',text='预览时间轴标记').action='PREVIEW'


def register():
    from .previs_person import OM_OT_SelectPerson
    bpy.utils.register_class(OM_OT_SelectPerson)
    from .previs_overview import OM_OT_ShotOverview
    from .previs_overview_ui import OM_OT_OverviewControls
    bpy.utils.register_class(OM_OT_OverviewControls)
    bpy.utils.register_class(OM_OT_ShotOverview)
    from .previs_sparse import OM_OT_SparseAction
    bpy.utils.register_class(OM_OT_SparseAction)
    from .previs_pose_board import OM_OT_PoseBoard, OM_OT_RepairBlockShoulders
    bpy.utils.register_class(OM_OT_PoseBoard)
    bpy.utils.register_class(OM_OT_RepairBlockShoulders)
    bpy.utils.register_class(previs_cast.OM_CastSlot)
    bpy.utils.register_class(previs_cast.OM_OT_Cast)
    bpy.utils.register_class(OM_Shots);bpy.utils.register_class(OM_OT_Shots)
    bpy.utils.register_class(OM_OT_RepairPrevisWorker)
    bpy.utils.register_class(OM_OT_ShotCamera)
    bpy.utils.register_class(OM_OT_SelectShotMarker)
    bpy.types.Scene.octap_motion_shots=PointerProperty(type=OM_Shots)
    bpy.app.handlers.load_post.append(_restore_legacy_focus)
    if getattr(bpy.data,'filepath',''):_restore_legacy_focus(None)
    bpy.app.handlers.load_post.append(previs_cast.repair_legacy_slots)
    bpy.app.handlers.load_post.append(_restore_shot_camera_visibility)
    bpy.app.handlers.frame_change_post.append(_show_active_shot_camera)
    for handlers, callback in _view_handlers():
        handlers.append(persistent(callback))
    wm = bpy.context.window_manager
    if wm and wm.keyconfigs.addon:
        keymap = wm.keyconfigs.addon.keymaps.new(name='Markers', space_type='EMPTY', region_type='WINDOW')
        for extend in (False, True):
            item = keymap.keymap_items.new(OM_OT_SelectShotMarker.bl_idname, 'LEFTMOUSE', 'PRESS', shift=extend)
            item.properties.extend = extend
            _marker_keymaps.append((keymap, item))
    from . import previs_widgets, previs_bone_display
    previs_widgets.register()
    previs_bone_display.register()


def unregister():
    global _cast_swatches
    if _cast_swatches is not None:
        from bpy.utils import previews
        previews.remove(_cast_swatches)
        _cast_swatches = None
    for keymap, item in _marker_keymaps:
        keymap.keymap_items.remove(item)
    _marker_keymaps.clear()
    from . import previs_widgets, previs_bone_display
    previs_bone_display.unregister()
    previs_widgets.unregister()
    from .previs_person import OM_OT_SelectPerson
    from .previs_overview import OM_OT_ShotOverview
    from .previs_sparse import OM_OT_SparseAction
    from .previs_pose_board import OM_OT_PoseBoard, OM_OT_RepairBlockShoulders
    bpy.utils.unregister_class(OM_OT_RepairBlockShoulders)
    bpy.utils.unregister_class(OM_OT_PoseBoard)
    bpy.utils.unregister_class(OM_OT_SparseAction)
    bpy.utils.unregister_class(OM_OT_ShotOverview)
    from .previs_overview_ui import OM_OT_OverviewControls
    bpy.utils.unregister_class(OM_OT_OverviewControls)
    bpy.utils.unregister_class(OM_OT_SelectPerson)
    bpy.app.handlers.load_post.remove(previs_cast.repair_legacy_slots)
    bpy.app.handlers.load_post.remove(_restore_shot_camera_visibility)
    bpy.app.handlers.frame_change_post.remove(_show_active_shot_camera)
    for handlers, callback in _view_handlers():
        handlers.remove(callback)
    if bpy.app.timers.is_registered(_reveal_active_shot_cameras):
        bpy.app.timers.unregister(_reveal_active_shot_cameras)
    bpy.app.handlers.load_post.remove(_restore_legacy_focus)
    del bpy.types.Scene.octap_motion_shots
    bpy.utils.unregister_class(OM_OT_SelectShotMarker)
    bpy.utils.unregister_class(OM_OT_ShotCamera)
    bpy.utils.unregister_class(OM_OT_RepairPrevisWorker)
    bpy.utils.unregister_class(OM_OT_Shots);bpy.utils.unregister_class(OM_Shots)
    bpy.utils.unregister_class(previs_cast.OM_OT_Cast)
    bpy.utils.unregister_class(previs_cast.OM_CastSlot)
