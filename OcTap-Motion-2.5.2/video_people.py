"""People selection, durable results and character mapping in the Motion sidebar."""
import json
import math
import os
from pathlib import Path
import bpy
from bpy.props import BoolProperty, StringProperty, IntProperty, FloatProperty, EnumProperty, PointerProperty, CollectionProperty
from .storage import read_json, file_hash, data_root


def _target_poll(self,obj):
    from .people_characters import target_allowed
    return target_allowed(self,obj)


def _target_changed(self,context):
    from .people_characters import target_changed
    target_changed(self,context)


class OM_Person(bpy.types.PropertyGroup):
    identity:StringProperty()
    selected:BoolProperty(name='生成',default=True)
    title:StringProperty(name='名称')
    first:IntProperty()
    end:IntProperty()
    parts:IntProperty()
    thumbnail:StringProperty()
    owner_id:StringProperty(options={'HIDDEN'})
    character_kind:EnumProperty(items=[('Y_BOT','Y Bot','',0),('X_BOT','X Bot','',1),
        ('BASE_1','基础 1','',2),('BASE_2','基础 2','',3),('REFERENCE','参考小人','',4),('CLASSIC','经典小人','',5),('RIGIFY','Rigify 白模角色','',6)],default='BASE_1',options={'HIDDEN'})
    bound_target:PointerProperty(type=bpy.types.Object,options={'HIDDEN'})
    target:PointerProperty(type=bpy.types.Object,name='对应角色',poll=_target_poll,update=_target_changed,
                          description='选择场景中的角色替换；已生成结果保留，重新预览即可应用到新角色')


class OM_People(bpy.types.PropertyGroup):
    mode:EnumProperty(items=[('SINGLE','单人',''),('PEOPLE','多人','分析并选择视频中的人物')],default='SINGLE')
    backend:EnumProperty(items=[('STANDARD','普通多人','分别恢复每个人物'),
                               ('INTERACTION','双人互动','共同恢复两个人物的接触动作')],default='STANDARD',options={'HIDDEN'})
    analyzed_backend:StringProperty(default='STANDARD',options={'HIDDEN'})
    analyzed_fps:FloatProperty(default=30,min=0.01,options={'HIDDEN'})
    people:CollectionProperty(type=OM_Person)
    manifest:StringProperty()
    input_key:StringProperty()
    analyzed_duration:FloatProperty(options={'HIDDEN'},default=0,min=0)
    result:StringProperty()
    original_result:StringProperty(options={'HIDDEN'})
    completion_result:StringProperty(options={'HIDDEN'})
    show_original:BoolProperty(default=False,options={'HIDDEN'})
    job_id:StringProperty()
    previewed_job:StringProperty(options={'HIDDEN'})
    status:StringProperty()


def input_key(context):
    s=context.scene.octap_motion
    path=Path(bpy.path.abspath(s.video_path))
    try:stat=path.stat();stamp=(stat.st_size,stat.st_mtime_ns)
    except OSError:stamp=None
    mode=getattr(s,'pose_sampling','DEDUP')
    if mode!='DEDUP':stamp=[stamp,mode]
    return json.dumps([str(path),stamp,s.start_seconds,s.end_seconds])


def compare_input_keys(saved, current, duration=0):
    """Compare saved analysis inputs, tolerating RNA rounding and full-clip autofill."""
    try:
        old=json.loads(saved);new=json.loads(current)
        if not isinstance(old,list) or not isinstance(new,list) or len(old)!=4 or len(new)!=4:
            return 'UNANALYZED'
        starts=[float(old[2]),float(new[2])];ends=[float(old[3]),float(new[3])]
        if not all(math.isfinite(v) and v>=0 for v in starts+ends):return 'UNANALYZED'
        paths=[os.path.normcase(os.path.abspath(v[0])) for v in (old,new)]
        if paths[0]!=paths[1] or old[1]!=new[1]:return 'SOURCE_CHANGED'
        # 0 means EOF. Metadata may populate the duration after analysis starts.
        if duration>0:
            ends=[duration if v==0 else v for v in ends]
        same=lambda a,b:math.isclose(a,b,rel_tol=1e-7,abs_tol=1e-5)
        return 'READY' if same(*starts) and same(*ends) else 'RANGE_CHANGED'
    except (TypeError,ValueError,KeyError):
        return 'UNANALYZED'


def analysis_state(context):
    from .video_info import IMAGE_SUFFIXES
    s=context.scene.octap_motion;value=context.scene.octap_motion_people
    if not s.video_path.strip():return 'NO_VIDEO'
    path=Path(bpy.path.abspath(s.video_path))
    if not path.is_file():return 'MISSING_VIDEO'
    if path.suffix.lower() in IMAGE_SUFFIXES:return 'PHOTO'
    if not value.manifest or not Path(value.manifest).is_file():return 'UNANALYZED'
    return compare_input_keys(value.input_key,input_key(context),s.video_duration or value.analyzed_duration)


ANALYSIS_LABELS={
    'NO_VIDEO':'选择视频后解析', 'MISSING_VIDEO':'视频文件不存在',
    'PHOTO':'多人模式需使用视频', 'UNANALYZED':'解析视频人物',
    'SOURCE_CHANGED':'视频已换 · 重新分析', 'RANGE_CHANGED':'范围已改 · 重新分析',
    'READY':'重新分析',
}
ANALYSIS_ERRORS={
    'NO_VIDEO':'请先选择视频', 'MISSING_VIDEO':'视频文件不存在，请重新选择',
    'PHOTO':'多人识别请选择视频', 'UNANALYZED':'请先解析视频人物',
    'SOURCE_CHANGED':'视频已变化，请重新分析人物',
    'RANGE_CHANGED':'时间范围已变更，请重新分析人物',
}


def accept(scene, folder):
    value=scene.octap_motion_people
    folder=Path(folder)
    manifest_path=folder/'people.json'
    if manifest_path.is_file():
        manifest=read_json(manifest_path,{})
        if value.manifest!=str(manifest_path):
            job=read_json(folder/'job.json',{})
            previous={p.identity:(p.target,p.owner_id,p.character_kind,p.selected) for p in value.people} if job.get('people_operation')=='merge' else {}
            suggested=manifest.get('focus',{}).get('selected_ids')
            selected_ids=set(suggested) if suggested is not None else None
            value.people.clear()
            for person in manifest['tracks']:
                row=value.people.add();row.identity=person['id'];row.title='人物 '+person['id']
                row.character_kind='BASE_1' if len(value.people)%2 else 'BASE_2'
                row.first=person['first'];row.end=person['end'];row.parts=len(person['runs'])
                row.thumbnail=person.get('thumbnail','')
                if selected_ids is not None:row.selected=row.identity in selected_ids
                if row.identity in previous:
                    target,owner,kind,selected=previous[row.identity]
                    row.owner_id=owner;row.character_kind=kind;row.selected=selected
                    row.bound_target=target;row.target=target
            value.manifest=str(manifest_path)
            value.analyzed_backend='INTERACTION' if manifest.get('tracking',{}).get('policy')=='closeint-0904267' else 'STANDARD'
            value.analyzed_fps=float(manifest.get('fps',30))
            value.input_key=job.get('people_input_key','')
            value.analyzed_duration=job.get('people_duration',0)
            # A fast click can start analysis before the duration probe finishes.
            with bpy.context.temp_override(scene=scene):
                if compare_input_keys(value.input_key,input_key(bpy.context),scene.octap_motion.video_duration)=='READY':
                    value.analyzed_duration=scene.octap_motion.video_duration or value.analyzed_duration
            value.result=''
            value.original_result='';value.completion_result='';value.show_original=False
    result=folder/'people-result.json'
    if result.is_file():
        completion=read_json(result,{}).get('completion',{})
        if completion.get('original_result'):
            if value.completion_result!=str(result):value.show_original=False
            value.original_result=completion['original_result'];value.completion_result=str(result)
            value.result=value.original_result if value.show_original else str(result)
        else:
            value.result=str(result);value.original_result='';value.completion_result='';value.show_original=False
    value.status=read_json(folder/'result.json',{}).get('message','')


def done(result, folder):
    for scene in bpy.data.scenes:
        value=getattr(scene,'octap_motion_people',None)
        if value and value.job_id==Path(folder).name:
            accept(scene,folder)
            if result.get('people_result') and value.previewed_job!=Path(folder).name and read_json(value.result,{}).get('results'):
                window=next((w for w in bpy.context.window_manager.windows if w.scene==scene),None)
                if window is not None:
                    with bpy.context.temp_override(window=window,scene=scene,view_layer=window.view_layer):
                        if analysis_state(bpy.context)=='READY':
                            preview_result(bpy.context)
                            value.previewed_job=Path(folder).name
                            scene.octap_motion.status=result.get('message') or scene.octap_motion.status


def restore(scene):
    value=scene.octap_motion_people
    if value.job_id and Path(value.job_id).name==value.job_id:
        accept(scene,data_root()/'jobs'/value.job_id)


def launch(context, operation):
    from . import jobs,runtime,operators,licensing,people_preview
    licensing.require_authorized();operators._require_task_slot(context)
    s=context.scene.octap_motion;value=context.scene.octap_motion_people
    state=analysis_state(context)
    if state in {'NO_VIDEO','MISSING_VIDEO','PHOTO'} or (operation=='recover' and state!='READY'):
        raise ValueError(ANALYSIS_ERRORS[state])
    readiness=runtime.generation_readiness(runtime.status(),False)
    if readiness['state']=='missing':raise ValueError(readiness['label']+'；请在设置中连接视频 AI 资源')
    source=Path(bpy.path.abspath(s.video_path))
    if not source.is_file():raise ValueError('请先选择视频')
    if people_preview.active(context.scene):
        if operation=='analyze':
            # Keep the previous group's visible motion when starting another analysis.
            people_preview.finish(context,keep=True)
        else:raise ValueError('请先应用或取消多人预览')
    payload=dict(input=str(source),start_seconds=s.start_seconds,end_seconds=s.end_seconds,
                 device='cuda',check_runtime=readiness['state']=='check',network_allowed=runtime.network_allowed(),
                 detect_hands=False,pose_sampling=getattr(s,"pose_sampling","DEDUP"),people_operation=operation,people_input_key=input_key(context),
                 people_duration=s.video_duration,people_backend='AUTO',
                 arms_stabilize=s.arms_stabilize,leg_source=s.leg_source,leg_smoothing=s.leg_smoothing,
                 classic_pelvis=s.classic_pelvis,classic_pelvis_mode=s.classic_pelvis_mode,
                 classic_pelvis_smoothing=s.classic_pelvis_smoothing,static_camera=True)
    if operation=='recover':
        ids=[p.identity for p in value.people if p.selected]
        if not ids:raise ValueError('请至少勾选一个人物')
        payload.update(people_ids=ids,people_manifest=value.manifest,
                       people_manifest_sha256=file_hash(value.manifest))
    folder=jobs.new_job('video',payload)
    operators._launch(context,folder,runtime.video_command(folder),done)
    value.job_id=folder.name


def preview_result(context):
    """A completed result can enter the scene even when no rigs were assigned."""
    from . import people_characters,people_preview
    value=context.scene.octap_motion_people
    summary=read_json(value.result,{})
    ids={r['person_id'] for r in summary.get('results',[])}
    if not ids:raise ValueError('没有可预览的动作结果')
    if people_preview.active(context.scene):raise ValueError('请先应用或取消多人预览')
    created=people_characters.ensure(context,ids)
    people_preview.begin(context,summary,{p.identity:p.target for p in value.people})
    if created:people_characters.frame_group(context)
    context.scene.octap_motion.status='动作已就绪，可播放预览'


def launch_completion(context):
    from . import jobs,runtime,operators,licensing,people_preview
    licensing.require_authorized();operators._require_task_slot(context)
    value=context.scene.octap_motion_people
    if analysis_state(context)!='READY':raise ValueError('请先分析当前视频并生成动作')
    source=value.original_result or value.result
    summary=read_json(source,{})
    if not summary.get('results') or summary.get('manifest')!=value.manifest:
        raise ValueError('请先生成当前人物的动作')
    payload=dict(completion_source=source,completion_sha256=file_hash(source),
        manifest_sha256=file_hash(value.manifest),completion_mode='BRIDGE',runtime_root=str(runtime.runtime_root()))
    folder=jobs.new_job('video',payload)
    command=runtime.video_command(folder)
    command[4]=str(Path(__file__).with_name('completion_worker.py'))
    scene_name=context.scene.name
    def completed(result,path):
        if not result.get('ok'):return
        scene=bpy.data.scenes.get(scene_name)
        if scene is None:return
        window=next((w for w in bpy.context.window_manager.windows if w.scene==scene),None)
        if window:
            with bpy.context.temp_override(window=window,scene=scene,view_layer=window.view_layer):
                if analysis_state(bpy.context)!='READY':return
                if people_preview.active(scene):people_preview.finish(bpy.context,keep=False)
                scene.octap_motion_people.show_original=False
                done(result,path)
                scene.octap_motion.status=result.get('message','空档已衔接，可播放预览')
    operators._launch(context,folder,command,completed)
    value.job_id=folder.name


def merge_choices(self,context):
    if not context or not getattr(context.scene,'octap_motion_people',None):return []
    from .person_tracking import merge_tracks
    manifest=read_json(context.scene.octap_motion_people.manifest,{})
    choices=[]
    for person in manifest.get('tracks',[]):
        try:merge_tracks(manifest,self.source_id,person['id'])
        except (ValueError,KeyError,TypeError):continue
        choices.append((person['id'],'并入人物 '+person['id'],'合并同一人的不同片段；原有角色和动作保留'))
    # Blender retains pointers to dynamic enum strings while the menu is open.
    global _merge_choices
    _merge_choices=choices
    return _merge_choices


_merge_choices=[]


class OM_OT_PeopleMerge(bpy.types.Operator):
    bl_idname='octap_motion.people_merge';bl_label='合并人物编号'
    bl_description='将同一人的不同时间段合并；不能合并同时出现的编号，原有角色和动作保留'
    bl_property='target_id'
    source_id:StringProperty(options={'HIDDEN'})
    target_id:EnumProperty(items=merge_choices)

    def invoke(self,context,event):
        if not merge_choices(self,context):
            self.report({'INFO'},'没有可合并的错开时段编号');return {'CANCELLED'}
        context.window_manager.invoke_search_popup(self);return {'RUNNING_MODAL'}

    def execute(self,context):
        from . import operators,jobs,runtime,people_preview,licensing
        from .person_tracking import merge_tracks
        try:
            licensing.require_authorized();operators._require_task_slot(context)
            if analysis_state(context)!='READY':raise ValueError('请先重新分析当前视频')
            value=context.scene.octap_motion_people
            merge_tracks(read_json(value.manifest,{}),self.source_id,self.target_id)
            payload=dict(input=bpy.path.abspath(context.scene.octap_motion.video_path),people_operation='merge',
                         people_manifest=value.manifest,people_manifest_sha256=file_hash(value.manifest),
                         merge_source=self.source_id,merge_target=self.target_id,
                         people_input_key=value.input_key,people_duration=value.analyzed_duration,network_allowed=False)
            folder=jobs.new_job('video',payload)
            scene_name=context.scene.name
            # A failed merge must leave the original analysis and preview alone.
            def merged(result,path):
                if not result.get('ok'):return
                scene=bpy.data.scenes.get(scene_name)
                if scene is None:return
                window=next((w for w in bpy.context.window_manager.windows if w.scene==scene),None)
                if window and people_preview.active(scene):
                    with bpy.context.temp_override(window=window,scene=scene,view_layer=window.view_layer):
                        people_preview.finish(bpy.context,keep=True)
                done(result,path)
            operators._launch(context,folder,runtime.video_command(folder),merged)
            value.job_id=folder.name
            return {'FINISHED'}
        except Exception as exc:
            self.report({'ERROR'},str(exc));return {'CANCELLED'}


class OM_OT_People(bpy.types.Operator):
    bl_idname='octap_motion.people'
    bl_label='多人动作'
    bl_options={'UNDO'}
    action:StringProperty()
    identity:StringProperty()

    def execute(self,context):
        from . import people_preview
        value=context.scene.octap_motion_people
        try:
            if self.action in {'ANALYZE','GENERATE'}:
                launch(context,'analyze' if self.action=='ANALYZE' else 'recover')
            elif self.action=='REVIEW':
                path=read_json(value.manifest,{}).get('review','')
                if not Path(path).is_file():raise ValueError('人物预览不存在，请重新分析')
                os.startfile(path)
            elif self.action=='THUMB':
                row=next(p for p in value.people if p.identity==self.identity)
                if not Path(row.thumbnail).is_file():raise ValueError('预览图不存在，请重新分析')
                os.startfile(row.thumbnail)
            elif self.action=='ASSIGN':
                from .people_characters import assign_current
                row=next(p for p in value.people if p.identity==self.identity)
                assign_current(context,row)
            elif self.action in {'CREATE_X','CREATE_Y','CREATE_BASE_1','CREATE_BASE_2','CREATE_REFERENCE','CREATE_CLASSIC','CREATE_RIGIFY'}:
                from .people_characters import create
                row=next(p for p in value.people if p.identity==self.identity)
                kind={'CREATE_X':'X_BOT','CREATE_Y':'Y_BOT','CREATE_REFERENCE':'REFERENCE','CREATE_CLASSIC':'CLASSIC','CREATE_RIGIFY':'RIGIFY','CREATE_BASE_1':'BASE_1','CREATE_BASE_2':'BASE_2'}[self.action]
                create(context,row,kind)
            elif self.action=='PREVIEW':
                from .licensing import require_authorized
                require_authorized()
                if context.scene.octap_motion.busy:raise ValueError('任务处理中，请稍后预览')
                preview_result(context)
            elif self.action=='COMPLETE':
                launch_completion(context)
            elif self.action in {'COMPARE','ORIGINAL','COMPLETED'}:
                from .licensing import require_authorized
                require_authorized()
                if context.scene.octap_motion.busy:raise ValueError('任务处理中，请稍后预览')
                original=not value.show_original if self.action=='COMPARE' else self.action=='ORIGINAL'
                path=value.original_result if original else value.completion_result
                if not Path(path).is_file():raise ValueError('动作结果不存在')
                if people_preview.active(context.scene):people_preview.finish(context,keep=False)
                value.show_original=original;value.result=path
                preview_result(context)
            elif self.action in {'APPLY','CANCEL'}:
                people_preview.finish(context,keep=self.action=='APPLY')
            return {'FINISHED'}
        except Exception as exc:
            self.report({'ERROR'},str(exc));return {'CANCELLED'}


def button(layout,action,text,identity=''):
    op=layout.operator('octap_motion.people',text=text);op.action=action;op.identity=identity


def draw_inputs(layout,context):
    from . import ui
    s=context.scene.octap_motion;value=context.scene.octap_motion_people
    state=analysis_state(context)
    if s.video_duration>0:layout.label(text=f'时长约 {s.video_duration:.2f} 秒')
    if s.busy:ui.draw_primary(layout,context,'生成动作','GENERATE')
    else:
        if value.people:
            row=layout.row();row.scale_y=1.5
            from . import people_preview
            row.enabled=state=='READY' and any(p.selected for p in value.people) and not people_preview.active(context.scene)
            button(row,'GENERATE','生成动作')
        row=layout.row();row.scale_y=1. if value.people else 1.5
        row.enabled=state not in {'NO_VIDEO','MISSING_VIDEO','PHOTO'}
        button(row,'ANALYZE',ANALYSIS_LABELS[state])
    row=layout.column(align=True);row.enabled=not s.busy
    row.prop(s,'start_seconds');row.prop(s,'end_seconds')
    if value.people:
        row=layout.row();row.enabled=state=='READY'
        button(row,'REVIEW','查看带编号的视频')
    if value.completion_result:
        row=layout.row();row.enabled=not s.busy and state=='READY'
        button(row,'COMPARE',('返回优化' if value.analyzed_backend=='INTERACTION' else '返回补全') if value.show_original else '查看原始')


def draw(layout,context):
    from . import people_preview
    from .people_characters import BOT,OWNER
    s=context.scene.octap_motion;value=context.scene.octap_motion_people
    editable=not s.busy and not people_preview.active(context.scene)
    if value.result:
        if people_preview.active(context.scene):
            row=layout.row(align=True);button(row,'APPLY','应用');button(row,'CANCEL','取消预览')
        else:
            row=layout.row();row.enabled=not s.busy
            button(row,'PREVIEW','同步预览所有人物')
    if value.people:
        merge_enabled=editable and value.analyzed_backend!='INTERACTION' and analysis_state(context)=='READY'
        for row in value.people:
            card=layout.box();line=card.row(align=True);line.enabled=not s.busy
            from .preview_images import draw as draw_thumbnail
            draw_thumbnail(line,row.thumbnail,scale=4)
            line=line.column(align=True)
            line.prop(row,'selected',text=row.title)
            actions=line.row(align=True);button(actions,'THUMB','看人物',row.identity)
            action=actions.row(align=True);action.enabled=merge_enabled
            action.operator('octap_motion.people_merge',text='合并').source_id=row.identity
            card.label(text=f'{row.first/value.analyzed_fps:g}–{row.end/value.analyzed_fps:g} 秒 · {row.parts} 段')
            for choices in ((('CREATE_REFERENCE','参考小人','REFERENCE'),('CREATE_CLASSIC','经典小人','CLASSIC')),
                            (('CREATE_RIGIFY','Rigify 白模角色','RIGIFY'),),
                            (('CREATE_BASE_1','基础 1','BASE_1'),('CREATE_BASE_2','基础 2','BASE_2')),
                            (('CREATE_X','X Bot','X_BOT'),('CREATE_Y','Y Bot','Y_BOT'))):
                line=card.row(align=True);line.enabled=editable
                for action,title,kind in choices:
                    chosen=bool(row.target and row.target.get(OWNER)==row.owner_id and row.target.get(BOT)==kind)
                    op=line.operator('octap_motion.people',text=title,depress=chosen);op.action=action;op.identity=row.identity
            line=card.row(align=True);line.enabled=editable;line.prop(row,'target',text='角色')
            button(line,'ASSIGN','用当前',row.identity)
    if value.result:
        result=read_json(value.result,{})
        layout.label(text=f"已完成 {len(result.get('results',[]))} 段")
        if result.get('failures'):layout.label(text='部分片段失败；重试会复用已完成结果',icon='INFO')


CLASSES=(OM_Person,OM_People,OM_OT_PeopleMerge,OM_OT_People)


def register():
    for cls in CLASSES:bpy.utils.register_class(cls)
    bpy.types.Scene.octap_motion_people=PointerProperty(type=OM_People)
    from .people_characters import register as register_badges
    register_badges()


def unregister():
    from .people_characters import unregister as unregister_badges
    unregister_badges()
    from .preview_images import clear
    clear()
    del bpy.types.Scene.octap_motion_people
    for cls in reversed(CLASSES):bpy.utils.unregister_class(cls)
