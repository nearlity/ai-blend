"""Daily controls; global maintenance lives in extension preferences."""
import json
from pathlib import Path
import bpy
import bpy.utils.previews
from .video_info import IMAGE_SUFFIXES

_icons = None
_icon_stamps = {}


def prune_thumbnails():
    if _icons is None:return
    visible={row.thumbnail for scene in bpy.data.scenes for row in getattr(getattr(scene,'octap_motion',None),'library',())}
    for path in list(_icons.keys()):
        if path not in visible:
            del _icons[path];_icon_stamps.pop(path,None)

def button(layout,label,action,icon='NONE'):
    op=layout.operator('octap_motion.action',text=label,icon=icon);op.action=action
    return op

def file_button(layout,label,purpose,icon='FILE_FOLDER'):
    op=layout.operator('octap_motion.file',text=label,icon=icon);op.purpose=purpose
    return op

def thumbnail(path):
    if not path or _icons is None:return 0
    try:
        stat=Path(path).stat();stamp=(stat.st_size,stat.st_mtime_ns)
        if path in _icons and _icon_stamps.get(path)!=stamp:del _icons[path]
        if path not in _icons:_icons.load(path,path,'IMAGE')
        _icon_stamps[path]=stamp
        return _icons[path].icon_id
    except (OSError,RuntimeError,KeyError):return 0

class OM_UL_Library(bpy.types.UIList):
    def draw_item(self,context,layout,data,item,icon,active_data,active_propname,index):
        split=layout.split(factor=.6,align=True)
        row=split.row(align=True);value=thumbnail(item.thumbnail)
        if value:row.label(text=item.title,icon_value=value)
        else:row.label(text=item.title,icon='ACTION' if item.available else 'ERROR')
        if item.favorite:row.label(text='',icon='SOLO_ON')
        source={'mixamo':'Mix','video':'视','pose':'姿','custom':'自','text':'文','file':'导'}.get(item.source_kind.lower(),'?')
        fingers={'YES':'指','NO':'无指'}.get(item.finger_state,'?指')
        duration=f'{item.duration_seconds:.1f}'.rstrip('0').rstrip('.')
        split.label(text=f'姿势 {fingers}' if getattr(item,'asset_kind','motion').lower()=='pose' else f'{source} {duration}s {fingers}')

class OM_UL_Mapping(bpy.types.UIList):
    def draw_item(self,context,layout,data,item,icon,active_data,active_propname,index):
        row=layout.row();row.label(text=item.canonical)
        target=context.scene.octap_motion.target
        if target:row.prop_search(item,'bone',target.data,'bones',text='')

class OM_AS_Actions(bpy.types.AssetShelf):
    bl_idname='VIEW3D_AST_octap_motion'
    bl_label='OcTap 资产'
    bl_space_type='VIEW_3D'
    bl_options={'DEFAULT_VISIBLE','STORE_ENABLED_CATALOGS_IN_PREFERENCES','NO_ASSET_DRAG'}
    bl_activate_operator='octap_motion.asset_apply'
    bl_default_preview_size=64
    @classmethod
    def get_active_asset(cls):
        # Applying is repeatable, including the same tile on another character.
        # A native persistent active tile suppresses subsequent clicks in 4.5.
        return None
    @classmethod
    def poll(cls,context):
        return context.mode in {'OBJECT','POSE'} and bool(getattr(context.scene,'octap_motion',None))
    @classmethod
    def asset_poll(cls,asset):
        required={'ACTION':'OcTap Motion','COLLECTION':'OcTap Character'}.get(asset.id_type)
        if not required:return False
        metadata=getattr(asset,'metadata',None)
        if not metadata:return False
        tagged = any(tag.name == required for tag in metadata.tags)
        # full_library_path checks the filesystem for every asset on every redraw.
        # full_path only joins in-memory strings. Remove the data-block name, which
        # can contain slashes, before checking filesystem directory components.
        path=getattr(asset,'full_path','').replace('\\','/')
        name=getattr(asset,'name','').replace('\\','/')
        if name and path.endswith('/'+name):path=path[:-(len(name)+1)]
        if '/_trash/' in path or '/.octap/' in path:return False
        if tagged:return True
        if asset.id_type != 'ACTION' or not path.endswith('/Action'):return False
        from . import library_external
        return bool(library_external.owner(getattr(bpy, 'context', None), path[:-7]))
    @classmethod
    def draw_context_menu(cls,context,asset,layout):
        from .library_actions import record_from_asset
        try:record=record_from_asset(context,asset)
        except (ValueError,KeyError,OSError):return
        if record.get('asset_kind')=='character':
            layout.operator('octap_motion.asset_apply',text='载入角色',icon='ARMATURE_DATA').character_id=record['character_id']
            return
        layout.operator('octap_motion.asset_apply',text='应用',icon='CHECKMARK').asset_id=record['id']
        layout.operator('octap_motion.asset_activate',text='预览',icon='PLAY').asset_id=record['id']

def fold(layout,s,field):
    layout.prop(s,field,icon='TRIA_DOWN' if getattr(s,field) else 'TRIA_RIGHT',emboss=False)
    return getattr(s,field)


def draw_primary(layout,context,label,action,*,text=False,shots=False,enabled=True,emphasize=True):
    """Stable operation slot: cancellation never pushes the input or button away."""
    state=context.scene.octap_motion
    if state.busy:
        value=context.scene.octap_motion_text
        stage=state.status if shots else ''
        if (value.progress_known if state.job_kind=='text' else state.job_progress_known):
            bar=layout.row();bar.scale_y=1.8
            percent=f'{round(state.progress*100)}%'
            if state.progress>=1. and state.job_state=='running':percent+=' · 等待任务收尾'
            bar.progress(factor=state.progress,type='BAR',text=f'{stage} · {percent}' if stage else percent)
        elif stage:
            layout.label(text=stage)
        elapsed=layout.row();elapsed.alignment='CENTER';elapsed.label(text=f'已用时 {state.job_elapsed} 秒')
        cancel=layout.row();cancel.enabled=state.job_state!='cancelling'
        button(cancel,'正在取消…' if not cancel.enabled else '取消任务','CANCEL_JOB','CANCEL')
    else:
        row=layout.row();row.scale_y=1.5 if emphasize else 1.0
        row.enabled=enabled
        if text:
            from .text_generation import button as text_button
            text_button(row,label,action,'PLAY')
        elif shots:
            row.operator('octap_motion.shots',text=label,icon='PLAY').action=action
        else:button(row,label,action,'PLAY')
        if state.job_id and state.job_state in {'failed','error','interrupted'}:
            from .compute_devices import runtime_issue
            issue=runtime_issue(state.status)
            if issue:
                for line in issue['message'].rstrip('。').split('，'):
                    layout.label(text=line,icon='ERROR')
            layout.operator('octap_motion.export_job_log', text='导出诊断日志', icon='EXPORT').job_id=state.job_id

def draw_output(layout,context):
    from .export import render_destination
    s=context.scene.octap_motion
    layout.prop(s,'render_template')
    if s.render_template=='TENNIS_STUDIO':
        layout.prop(s,'render_appearance',expand=True)
    if s.render_template=='SCENE' or context.scene.get('octap_previs_result') or s.target is None:
        layout.prop(context.scene,'camera',text='摄像机')
        if not context.scene.camera:button(layout,'创建预览摄像机','CAMERA','OUTLINER_OB_CAMERA')
    layout.prop(context.scene,'frame_start',text='开始');layout.prop(context.scene,'frame_end',text='结束')
    layout.prop(s,'render_mode',text='格式')
    layout.label(text='保存目录')
    layout.prop(s,'render_output_path',text='')
    name_label='序列目录名 · frame_####.png' if s.render_mode=='SEQUENCE' else '文件名 · '+render_destination(s).suffix
    layout.label(text=name_label)
    layout.prop(s,'output_name',text='')
    if s.render_mode=='VIDEO':
        from .render_reference import resolve,review_available
        reference=resolve(s)
        source=Path(bpy.path.abspath(reference['path'])) if reference else None
        has_source=source is not None and source.is_file()
        has_review=has_source and review_available(reference)
        row=layout.row(align=True)
        audio=row.row();audio.enabled=has_source or s.preserve_audio;audio.prop(s,'preserve_audio')
        if not (has_review and s.review_video):
            compare=row.row();compare.enabled=has_source or s.reference_compare;compare.prop(s,'reference_compare')
            if s.reference_compare:
                layout.prop(s,'reference_layout',expand=True)
        if has_review:layout.prop(s,'review_video')
        if source and not has_source:layout.label(text='原片缺失：'+source.name,icon='ERROR')
        elif reference.get('fallback'):layout.label(text='原片：'+source.name,icon='FILE_MOVIE')
        if (source and not has_source) or s.render_reference_override:
            layout.prop(s,'render_reference_override')
    row=layout.row();row.enabled=not s.busy;button(row,'渲染输出','RENDER','RENDER_ANIMATION')
    if s.job_kind == 'render' and s.job_id and s.job_state in {'failed','error','interrupted','detached'}:
        from textwrap import wrap
        from .job_diagnostics import find_job, render_details
        from .storage import data_root
        try:
            job = find_job(data_root() / 'jobs', s.job_id, exact=True)
        except (OSError, ValueError):
            layout.label(text=s.status or '渲染任务记录已移除', icon='ERROR')
            return
        detail = render_details(job)
        box = layout.box()
        box.label(text=detail['stage'], icon='ERROR')
        width = max(14, min(48, (context.region.width - 52) // 14)) if context.region else 25
        reason = detail['reason'] or s.status or '后台未返回渲染结果'
        for line in wrap(' '.join(reason.split()), width=width, max_lines=6, placeholder='…'):
            box.label(text=line)
        if detail['next_step'] and detail['next_step'] != '导出本次渲染日志。':
            for line in wrap(detail['next_step'], width=width):
                box.label(text=line)
        box.operator('octap_motion.export_job_log', text='导出本次渲染日志', icon='EXPORT').job_id = s.job_id


def draw_fbx_options(layout,settings,*,show_ik=True):
    layout.prop(settings,'export_fbx_skeleton')
    layout.prop(settings,'export_fbx_density')
    if show_ik:
        row=layout.row()
        row.enabled=settings.export_fbx_skeleton=='FULL'
        row.prop(settings,'export_convert_ik')
    detail='蒙皮骨与根' if settings.export_fbx_skeleton=='EXCHANGE' else '完整骨骼层级'
    keys='逐帧保真' if settings.export_fbx_density=='FRAMES' else '回导自检后精简'
    layout.label(text=f'{detail} · {keys}')


def draw_exports(layout,context):
    s=context.scene.octap_motion
    if s.source_mode!='BINDING' and fold(layout,s,'output_expanded'):draw_output(layout.column(),context)
    if not fold(layout,s,'export_expanded'):return
    layout=layout.column()
    layout.prop(s,'output_path',text='保存目录')
    layout.prop(s,'output_name',text='文件名')
    from . import previs_project
    is_previs=previs_project.is_project(context.scene)
    if s.export_format=='FBX' or is_previs:
        draw_fbx_options(layout,s,show_ik=s.export_format=='FBX')
    if s.export_format=='GLB':
        layout.prop(s,'export_convert_ik')
    row=layout.row(align=True);row.prop(s,'export_format',text='');button(row,'导出角色动作','EXPORT','EXPORT')
    from . import game_export
    game_export.draw(layout,context)
    if is_previs:
        row=layout.row();row.enabled=not s.busy
        button(row,'导出整段预演 FBX','EXPORT_PREVIS_FBX','EXPORT')
    row=layout.row();row.enabled=not s.busy
    row.operator('octap_motion.export_previs_blend',text='导出 Blender 工程',icon='FILE_BLEND')
    if s.job_kind=='export_previs_blend' and s.job_id and not s.busy:
        _draw_project_result(layout,s)
    row=layout.row(align=True)
    row.menu('TOPBAR_MT_file_import',text='原生导入',icon='IMPORT')
    row.menu('TOPBAR_MT_file_export',text='原生导出',icon='EXPORT')


def _draw_project_result(layout, settings):
    from .job_diagnostics import find_job
    from .storage import data_root, read_json
    if settings.job_state in {'failed','error','interrupted','detached'}:
        from textwrap import wrap
        for line in wrap(settings.status or '工程导出失败', width=22, max_lines=6, placeholder='…'):
            layout.label(text=line, icon='ERROR')
        return
    if settings.job_state not in {'complete','completed','success'}:
        return
    try:
        job=find_job(data_root()/'jobs',settings.job_id,exact=True)
    except (OSError, ValueError):
        return
    result=read_json(job/'result.json',{})
    if not isinstance(result,dict) or not result.get('ok') or not result.get('output'):
        return
    label='交付副本已保存' if result.get('project_type')=='CLEAN' else '完整工程已导出'
    layout.label(text=label,icon='CHECKMARK')
    if result.get('assets'):
        layout.label(text='请连同同名资源目录一起交付')
    layout.operator('wm.path_open',text='打开目录',icon='FILE_FOLDER').filepath=str(Path(result['output']).parent)


def draw_binding(layout,context):
    from . import rigify_binding
    rigify_binding.draw(layout,context)
    from .binding_tools import binding_subject, draw_group_buttons
    from .characters import CORE, binding_copies, source_for_copy
    s=context.scene.octap_motion
    subject=binding_subject(context)
    missing_sources=[]
    if subject and subject.type=='ARMATURE' and subject.get('octap_source_visibility'):
        missing_sources=[obj for obj in binding_copies(context.scene,subject) if not source_for_copy(context.scene,obj)]
        if missing_sources:
            layout.label(text='切换显示前，请确认原始网格',icon='INFO')
            for obj in missing_sources:
                op=layout.operator('octap_motion.link_binding_source',text='指定源网格 · '+obj['octap_source'])
                op.copy_name=obj.name
    if subject is None:
        layout.label(text='请点选角色网格或骨架',icon='INFO')
    elif subject.get('octap_guides'):
        layout.prop(s,'binding_rig_mode',expand=True)
        layout.operator('octap_motion.mark_joints',text='调整关节位置',icon='PIVOT_CURSOR')
        button(layout,'左侧同步到右侧','MIRROR_GUIDES')
        button(layout,'生成绑定','BUILD','ARMATURE_DATA')
        button(layout,'收起这组定位标记','HIDE_BINDING_GUIDES','HIDE_ON')
    elif subject.type=='MESH':
        layout.prop(s,'binding_rig_mode',expand=True)
        layout.label(text='待绑定网格 · 先定位关节',icon='MESH_DATA')
        layout.operator('octap_motion.mark_joints',text='五点定位与骨架预览',icon='PIVOT_CURSOR')
        button(layout,'自动放置关节点','GUIDES','EMPTY_AXIS')
        button(layout,'Mixamo 绑定助手','RIG_ASSISTANT','URL')
    elif subject.get('octap_viewing_source'):
        layout.label(text='当前显示源网格',icon='MESH_DATA')
        if not missing_sources:button(layout,'切回绑定结果','SHOW_SOURCES','ARMATURE_DATA')
    else:
        from . import previs_rigify
        if previs_rigify.generated(subject):
            button(layout,'编辑 IK 控制器','EDIT_RIGIFY','POSE_HLT')
        elif not previs_rigify.metarig(subject):
            button(layout,'创建 Rigify IK 副本','UPGRADE_RIGIFY','ARMATURE_DATA')
        if subject!=s.target:
            button(layout,'使用选中骨架','TARGET','ARMATURE_DATA')
            return
        complete=sum(row.canonical in CORE and row.bone in subject.data.bones for row in s.mappings)
        layout.label(text=f'身体骨骼 {complete}/{len(CORE)} · 手指可选',icon='ARMATURE_DATA')
        row=layout.row(align=True);button(row,'识别骨骼','MAPPING');button(row,'保存配置','SAVE_PROFILE','FILE_TICK')
        draw_group_buttons(layout,context)
        custom_reference=bool(subject.get('octap_reference_pose'))
        layout.label(text='映射参考 · 已记录的 A/T 姿态' if custom_reference else '映射参考 · 骨架初始姿态')
        row=layout.row(align=True);button(row,'记录 A/T 参考','CALIBRATE')
        if custom_reference:button(row,'清除自定义参考','RESET_REFERENCE')
        button(layout,'测试变形','TEST_POSE','PLAY')
        if s.target.get('octap_source_visibility'):
            from .characters import binding_guides, visible_binding_markers
            if not missing_sources:button(layout,'查看源模型','SHOW_SOURCES','HIDE_OFF')
            if visible_binding_markers(context.view_layer,binding_guides(context,s.target)):
                button(layout,'收起定位标记','HIDE_BINDING_GUIDES','HIDE_ON')


def draw_preview_adjustments(layout,context):
    from . import ui_state
    s=context.scene.octap_motion
    box=layout.column(align=True)
    box.label(text='动作调整')
    box.prop(s,'speed');box.prop(s,'mirror')
    box.prop(s,'trim_start');box.prop(s,'trim_end')
    box.prop(s,'arm_space',slider=True)
    box.prop(s,'head_turn');box.prop(s,'body_lean')
    if fold(box,s,'advanced'):
        row=box.row(align=True);row.prop(s,'in_place');row.prop(s,'heading')
        box.prop(s,'smooth',slider=True);box.prop(s,'foot_lock')
        box.prop(s,'grounding',text='接地修正（实验）');box.prop(s,'ground')
    row=box.row(align=True)
    button(row,'重置参数','RESET_ADJUSTMENTS','LOOP_BACK')
    update=row.row();update.enabled=ui_state.preview_stale(context) and not s.busy
    button(update,'更新预览','REPREVIEW','FILE_REFRESH')


def selected_unbound_mesh(context):
    return any(obj.type=='MESH' and obj.find_armature() is None for obj in context.selected_objects)


def draw_library_search(layout,context):
    s=context.scene.octap_motion
    row=layout.row(align=True);row.prop(s,'query',text='',icon='VIEWZOOM');button(row,'','REFRESH','FILE_REFRESH')
    row=layout.row(align=True);row.prop(s,'library_asset_kind',text='');row.prop(s,'library_sort',text='')
    if fold(layout,s,'library_filter_expanded'):
        box=layout.column(align=True);box.prop(s,'library_category',text='');box.prop(s,'library_genre',text='');box.prop(s,'library_motion_category',text='')
        row=box.row(align=True);row.prop(s,'library_movement',text='');row.prop(s,'library_loop',text='')
        row=box.row(align=True);row.prop(s,'library_duration_min');row.prop(s,'library_duration_max')
        box.prop(s,'favorites_only',text='仅收藏')
    layout.template_list('OM_UL_Library','',s,'library',s,'library_index',rows=s.library_rows)
    row=layout.row(align=True)
    left=row.row();left.enabled=s.library_page>0;button(left,'上一页','PAGE_PREVIOUS','TRIA_LEFT')
    row.label(text=f'{s.library_page+1}/{s.library_pages} · {s.library_total}')
    right=row.row();right.enabled=s.library_page+1<s.library_pages;button(right,'下一页','PAGE_NEXT','TRIA_RIGHT')
    row=layout.row(align=True);row.prop(s,'library_auto_preview');row.prop(s,'library_rows',text='行数')


def selected_library_record(context):
    from . import library_actions, library_sidebar
    identity=context.scene.octap_motion.library_selected_asset
    if identity:
        try:
            record = library_actions._selected(context, asset_id=identity)
            source = library_sidebar.current_source(context)
            if record.get('asset_kind') == 'blender_action' and source not in {'', 'ALL', record['library']}:
                return None
            return record
        except (KeyError,ValueError,OSError):pass
    return None


class OM_MT_CharacterAdd(bpy.types.Menu):
    bl_label='添加角色'
    def draw(self,context):
        file_button(self.layout,'手动导入…','CHARACTER','IMPORT')
        button(self.layout,'将所选设为目标','TARGET','ARMATURE_DATA')
        self.layout.separator()
        button(self.layout,'X Bot','LOAD_X_BOT','ARMATURE_DATA')
        button(self.layout,'Y Bot','LOAD_Y_BOT','ARMATURE_DATA')


class OM_MT_AssetManage(bpy.types.Menu):
    bl_label='管理选中动作'
    def draw(self,context):
        record=selected_library_record(context)
        layout=self.layout;layout.enabled=bool(record and record.get('asset_kind') != 'blender_action')
        button(layout,'取消收藏' if record and record.get('favorite') else '收藏','FAVORITE','SOLO_ON')
        layout.operator('octap_motion.asset_rename',text='重命名…',icon='GREASEPENCIL')
        op=layout.operator('octap_motion.apply_result',text='多角色应用',icon='OUTLINER_OB_ARMATURE')
        op.kind='ASSET';op.multi=True;op.asset_id=record['id'] if record else ''
        layout.separator()
        layout.operator_context='INVOKE_DEFAULT'
        button(layout,'移入回收站','TRASH_ASSET','TRASH')


class OM_MT_LibrarySources(bpy.types.Menu):
    bl_label = 'Blender 资产库'

    def draw(self, context):
        from . import library_external, library_sidebar
        active = library_sidebar.current_source(context)
        for entry in library_external.libraries(context):
            op = self.layout.operator('octap_motion.library_source', text=entry.name,
                                      icon='CHECKMARK' if entry.name == active else 'ASSET_MANAGER')
            op.library_name = entry.name
            op.directory = entry.path


def draw_library(layout,context,*,ready=True):
    s=context.scene.octap_motion
    from . import library_sidebar, character_actions, motion
    opened=library_sidebar.is_open(context)
    row=layout.row(align=True)
    row.operator('octap_motion.library_window',text='资产库',
                 icon='TRIA_LEFT' if opened else 'TRIA_RIGHT',depress=opened)
    from . import library_external
    current = library_sidebar.current_source(context)
    entry = next((item for item in library_external.libraries(context) if item.name == current), None)
    row.menu('OM_MT_LibrarySources', text=entry.name if entry else '选择库', icon='DOWNARROW_HLT')
    if entry:
        op = row.operator('octap_motion.library_source', text='', icon='FILE_REFRESH')
        op.library_name = entry.name
        op.directory = entry.path
        op.refresh = True
    if motion.preview_active(context):
        row=layout.row(align=True);row.enabled=not s.busy
        button(row,'应用预览','APPLY','CHECKMARK')
        button(row,'退出预览','CANCEL_PREVIEW','LOOP_BACK')
    elif s.target and not ready and character_actions.has_previous(s.target):
        row=layout.row(align=True);row.enabled=not s.busy
        row.operator('octap_motion.character_action',text='恢复应用前',icon='LOOP_BACK').action='PREVIOUS'
    elif s.target and ready:
        row=layout.row(align=True);row.enabled=not s.busy
        if character_actions.REST in s.target:
            row.operator('octap_motion.character_action',text='恢复动作',icon='PLAY').action='RESUME'
        else:
            row.operator('octap_motion.character_action',text='回到绑定姿态',icon='ARMATURE_DATA').action='REST'
            if character_actions.has_previous(s.target):
                row.operator('octap_motion.character_action',text='恢复应用前',icon='LOOP_BACK').action='PREVIOUS'
    record=selected_library_record(context)
    if record and record.get('asset_kind') == 'blender_action':
        box=layout.box()
        box.label(text=record['library'] + ' · ' + record['title'], icon='ACTION')
        row=box.row(align=True);row.enabled=bool(s.target) and not s.busy
        row.operator('octap_motion.asset_activate',text='预览',icon='PLAY').asset_id=record['id']
        row.operator('octap_motion.asset_apply',text='应用',icon='CHECKMARK').asset_id=record['id']
    elif record:
        box=layout.box()
        from .asset_library import asset_details
        detail=asset_details(record)
        pose=str(record.get('asset_kind') or record.get('metadata',{}).get('asset_kind','')).lower()=='pose'
        box.label(text='姿势' if pose else f"{detail['duration_seconds']:.2f} 秒 · {detail['frame_count']} 帧")
        row=box.row(align=True);row.enabled=ready and bool(s.target) and not s.busy
        row.operator('octap_motion.asset_activate',text='预览',icon='PLAY').asset_id=record['id']
        row.operator('octap_motion.asset_apply',text='应用',icon='CHECKMARK').asset_id=record['id']
        op=row.operator('octap_motion.apply_result',text='多角色',icon='OUTLINER_OB_ARMATURE')
        op.kind='ASSET';op.multi=True;op.asset_id=record['id']
        row=box.row(align=True);row.enabled=not s.busy
        button(row,'已收藏' if record.get('favorite') else '收藏','FAVORITE','SOLO_ON' if record.get('favorite') else 'SOLO_OFF')
        row.operator('octap_motion.asset_rename',text='重命名',icon='GREASEPENCIL')
    if ready:draw_character_actions(layout,context)
    if fold(layout,s,'recent_actions_expanded'):
        from .storage import read_json,data_root
        from .library_index import snapshot
        from .library_actions import root
        usage=(read_json(data_root()/'recent-assets.json',{}) or {}).get('assets',{})
        rows=snapshot(root(context))['rows']
        recent=[identity for identity in sorted(usage,key=usage.get,reverse=True) if identity in rows][:5]
        if not recent:layout.label(text='尚无使用记录')
        items=layout.column(align=True);items.enabled=ready and bool(s.target)
        for identity in recent:
            items.operator('octap_motion.asset_apply',text=rows[identity]['record']['title'],icon='ACTION').asset_id=identity
    if fold(layout,s,'library_search_expanded'):
        draw_library_search(layout.column(),context)
    if fold(layout,s,'scene_action_expanded'):
        box=layout.column(align=True)
        from .scene_actions import draw
        draw(box,context)


def draw_character_actions(layout,context):
    from .character_actions import applied_actions
    s=context.scene.octap_motion
    if not s.target or not fold(layout,s,'character_actions_expanded'):return
    actions=applied_actions(s.target)
    if not actions:layout.label(text='尚无已应用动作');return
    current=getattr(getattr(s.target,'animation_data',None),'action',None)
    for action in actions:
        row=layout.row(align=True)
        op=row.operator('octap_motion.character_action',text=action.name,icon='CHECKMARK' if current==action else 'ACTION')
        op.action='SWITCH';op.action_name=action.name
        for kind,label,icon in [('RENAME','','GREASEPENCIL'),('NLA','','NLA'),('REMOVE','','X')]:
            op=row.operator('octap_motion.character_action',text=label,icon=icon);op.action=kind;op.action_name=action.name
    row=layout.row(align=True);button(row,'导出当前','EXPORT','EXPORT');button(row,'存入动作库','SAVE_ASSET','ASSET_MANAGER')

def draw_main_content(l,context):
    from .characters import rig_kind
    from .motion import preview_active
    from . import ui_state,version_guard,library_actions
    s=context.scene.octap_motion
    from . import previs_overview
    if context.scene.get(previs_overview.TOKEN):
        previs_overview.draw(l,context)
        return
    if s.source_mode=='SETTINGS' or s.sidebar_settings:
        from . import preferences
        preferences.draw_settings(l,context,preferences.settings(context))
        return
    from . import license_ui, licensing
    authorized=licensing.is_authorized()
    if not authorized:
        license_ui.draw_activation(l, context)
    if version_guard.restart_required():
        row=l.row();row.alert=True;row.label(text='插件已更新，请保存并重开 Blender',icon='ERROR')
    from . import previs_project, previs_person
    if s.source_mode in {'VIDEO','BINDING','LIBRARY'} and previs_person.OM_OT_SelectPerson.poll(context):
        from .previs_pose_session import edit_issue
        issue=edit_issue(previs_person.character(context.active_object) or s.target)
        if issue:l.label(text=issue,icon='INFO')
        row=l.row(align=True);row.enabled=not issue and not s.busy
        row.operator('octap_motion.select_person',icon='OUTLINER_OB_ARMATURE')
        row.operator('octap_motion.pose_board',icon='POSE_HLT')
        from .previs_characters import simplified_block, stable_shoulders
        from .previs_pose_board import _SHOULDER_BACKUP
        rig=previs_person.character(context.active_object) or s.target
        if rig and simplified_block(rig):
            if rig.get(_SHOULDER_BACKUP):
                l.operator('octap_motion.repair_block_shoulders',text='恢复原肩部动作')
            elif not stable_shoulders(rig):
                l.operator('octap_motion.repair_block_shoulders')
    if s.source_mode=='VIDEO' and previs_project.is_project(context.scene):
        from . import shot_timeline
        shot_timeline.draw_cast_color(l,context)
        previs_project.draw(l,context)
        draw_exports(l,context)
        return
    if s.source_mode=='VIDEO':
        if s.generation_mode=='TEXT':
            from .text_generation import draw_prompt
            draw_prompt(l,context)
        else:
            from .media_input import draw_input
            if draw_input(l,context):return
        row=l.row(align=True);row.prop(s,'generation_mode',expand=True)
        if s.generation_mode=='TEXT':
            previs_project.draw_revisit(l,context.scene)
            from .text_generation import draw_action_inputs
            draw_action_inputs(l,context)
        else:
            if Path(s.video_path).suffix.lower() not in IMAGE_SUFFIXES:
                from . import shot_timeline
                shots=context.scene.octap_motion_shots
                options=l.column(align=True)
                options.enabled=not s.busy and not shots.preview
                options.prop(shots,'recognize_shots')
                options.prop(s,'editable_motion')
                if options.enabled and not shots.recognize_shots and not s.target:
                    l.label(text='打开白模预演可自动生成人物和镜头',icon='INFO')
                if shots.recognize_shots or context.scene.octap_motion_people.mode=='PEOPLE':
                    l.prop(s,'pose_sampling')
                if shots.recognize_shots or shots.preview:
                    main_action=shot_timeline.draw_generation(l,context,authorized=authorized)
                    previs_project.draw_revisit(l,context.scene,main_action)
                    shot_timeline.draw(l,context,main_action=main_action)
                    draw_exports(l,context)
                    return
            previs_project.draw_revisit(l,context.scene)
            l.prop(context.scene.octap_motion_people,'mode',expand=True)
            if context.scene.octap_motion_people.mode=='PEOPLE':
                from .video_people import draw_inputs
                draw_inputs(l,context)
            else:
                if s.video_info_status:l.label(text=s.video_info_status,icon='INFO')
                elif s.video_duration>0:l.label(text=f'时长约 {s.video_duration:.2f} 秒')
                draw_primary(l,context,'生成姿势' if Path(s.video_path).suffix.lower() in IMAGE_SUFFIXES else '生成动作',
                             'GENERATE',enabled=bool(s.video_path))
                interval=l.column(align=True)
                interval.enabled=not s.busy and Path(s.video_path).suffix.lower() not in IMAGE_SUFFIXES
                interval.prop(s,'start_seconds');interval.prop(s,'end_seconds')
    row=l.row(align=True)
    if s.source_mode in {'BINDING','LIBRARY'}:
        from .binding_tools import binding_subject, library_binding_issue
        subject=binding_subject(context)
        row.operator('octap_motion.choose_binding_subject',text='角色  '+subject.name if subject else '选择场景角色',icon='DOWNARROW_HLT')
    else:
        row.prop(s,'target',text='角色')
    row=l.row(align=True);row.enabled=not s.busy
    button(row,'参考小人','LOAD_REFERENCE','ARMATURE_DATA')
    button(row,'经典小人','LOAD_CLASSIC','ARMATURE_DATA')
    row=l.row(align=True);row.enabled=not s.busy
    button(row,'Rigify 白模角色','LOAD_RIGIFY','ARMATURE_DATA')
    row=l.row(align=True);row.enabled=not s.busy
    button(row,'基础 1','LOAD_BASE_1','ARMATURE_DATA')
    button(row,'基础 2','LOAD_BASE_2','ARMATURE_DATA')
    row=l.row(align=True);row.enabled=not s.busy
    from . import my_characters
    my_characters.button(row,'IMPORT','导入角色','IMPORT')
    my_characters.button(row,'SELECT','使用选中角色','RESTRICT_SELECT_OFF')
    row.menu('OM_MT_CharacterAdd',text='更多',icon='DOWNARROW_HLT')
    my_characters.draw(l,context,show_import=False)
    kind=rig_kind(s.target) if s.target else ''
    if s.target and s.source_mode=='VIDEO':
        ready=kind not in {'CONTROL_RIG','RIGIFY_META'} and all(any(item.canonical==key and item.bone for item in s.mappings)
              for key in ('hips','head','left_upper_arm','right_upper_arm','left_thigh','right_thigh','left_foot','right_foot'))
        if kind=='RIGIFY_META':l.label(text='先 Generate Rig，再选择生成的控制骨架',icon='INFO')
        elif not ready:l.label(text='请在“绑定”检查骨骼对应',icon='INFO')
    unbound_mesh=selected_unbound_mesh(context)
    if not s.target and not unbound_mesh and s.source_mode=='VIDEO':l.label(text='可用参考小人或导入角色',icon='INFO')
    elif not s.target and s.source_mode=='VIDEO':l.label(text='选择“绑定”设置角色',icon='INFO')
    text_mode = s.source_mode == 'VIDEO' and s.generation_mode == 'TEXT'
    if s.source_mode=='LIBRARY':
        issue=library_binding_issue(context,subject) if subject else ''
        external = s.library_selected_asset.startswith(library_actions.library_external.PREFIX)
        try:
            use_default=not s.target and my_characters.pending(context.scene.octap_motion_shots)
        except (ValueError,OSError):
            use_default=False
        if issue and not use_default and not (external and subject.type == 'ARMATURE'):
            l.label(text=issue,icon='INFO')
            button(l,'前往绑定','OPEN_BINDING','ARMATURE_DATA')
        draw_library(l,context,ready=(bool(subject) and not issue) or use_default)
    elif s.source_mode=='BINDING':
        draw_binding(l,context)
    elif text_mode:
        from . import text_generation
        text_generation.draw(l, context)
    elif context.scene.octap_motion_people.mode=='PEOPLE':
        from . import video_people
        video_people.draw(l,context)
    else:
        row=l.row(align=True);row.prop(s,'detect_hands')
        arm_row=row.row();arm_row.enabled=Path(s.video_path).suffix.lower() not in IMAGE_SUFFIXES
        arm_row.prop(s,'arms_stabilize')
        row=l.row();row.enabled=Path(s.video_path).suffix.lower() not in IMAGE_SUFFIXES
        row.prop(s,'leg_style')
        row=l.row();row.enabled=Path(s.video_path).suffix.lower() not in IMAGE_SUFFIXES
        row.prop(s,'depth_stabilize')
        if fold(l,s,'video_advanced'):
            leg=l.box();leg.enabled=Path(s.video_path).suffix.lower() not in IMAGE_SUFFIXES
            leg.label(text='下次生成生效',icon='INFO')
            leg.prop(s,'leg_source');leg.prop(s,'leg_smoothing')
            pelvis=leg.column(align=True);pelvis.enabled=s.leg_source=='classic'
            pelvis.prop(s,'classic_pelvis')
            if s.classic_pelvis=='on':
                pelvis.prop(s,'classic_pelvis_mode');pelvis.prop(s,'classic_pelvis_smoothing')
        recipe=ui_state._recipe(context)
        current_generated=(preview_active(context) and recipe.get('kind')=='GENERATED'
                           and recipe.get('motion_path')==s.generated_motion_path)
        if s.generated_motion_path and not current_generated and not s.busy:
            row=l.row(align=True);button(row,'预览生成结果','PREVIEW_GENERATED','PLAY')
            op=row.operator('octap_motion.apply_result',text='应用');op.kind='GENERATED'
            op=row.operator('octap_motion.apply_result',text='多角色');op.kind='GENERATED';op.multi=True
        from . import runtime
        readiness=runtime.generation_readiness(runtime.status(),s.detect_hands)
        if readiness['state']!='ready' and not s.busy:
            row=l.row(align=True);row.label(text=readiness['label'],icon='INFO')

        from . import motion_path
        motion_path.draw(l, context)
    if s.bake_ready:button(l,'导入烘焙结果','IMPORT_BAKE','IMPORT')
    if preview_active(context):
        box=l.box();box.label(text='角色预览',icon='PLAY')
        action=getattr(getattr(s.target,'animation_data',None),'action',None)
        try:ground_report=json.loads(action.get('octap_quality','{}')).get('grounding',{}) if action else {}
        except (TypeError,ValueError):ground_report={}
        if s.grounding and ground_report.get('status')=='bypassed':
            reason=ground_report.get('reason','')
            hint='接地未应用：需重新生成视频' if reason=='missing_contact_evidence' else '接地未应用：支撑不足或角色不支持'
            box.label(text=hint,icon='INFO')
        if ui_state.preview_stale(context) and not s.advanced:
            row=box.row();row.enabled=not s.busy;button(row,'参数已改 · 更新预览','REPREVIEW','FILE_REFRESH')
        if ui_state._recipe(context).get('kind') not in ('PATH',None):
            draw_preview_adjustments(box,context)
        if s.source_mode!='LIBRARY':
            row=box.row(align=True);button(row,'应用','APPLY','CHECKMARK');button(row,'取消','CANCEL_PREVIEW','LOOP_BACK')
        if not text_mode and fold(box,s,'action_save_expanded'):
            box.operator('octap_motion.save_asset',text='存入动作库…',icon='ASSET_MANAGER')
    elif s.source_mode!='BINDING' and library_actions.action_for_saving(s.target,context.scene.frame_current_final):
        if not text_mode and fold(l,s,'action_save_expanded'):
            l.operator('octap_motion.save_asset',text='存入动作库…',icon='ASSET_MANAGER')
    if s.source_mode=='VIDEO' and s.generation_mode!='TEXT' and Path(s.video_path).suffix.lower() not in IMAGE_SUFFIXES:
        from . import shot_timeline
        shot_timeline.draw_pending(l,context)
    draw_exports(l,context)
    if s.busy and s.source_mode!='VIDEO':
        box=l.box()
        known=context.scene.octap_motion_text.progress_known if s.job_kind=='text' else s.job_progress_known
        if known:
            bar=box.row();bar.scale_y=1.8
            percent=f'{round(s.progress*100)}%'
            if s.progress>=1. and s.job_state=='running':percent+=' · 等待任务收尾'
            bar.progress(factor=s.progress,type='BAR',text=percent)
        box.label(text=f'已用时 {s.job_elapsed} 秒')
        cancel=box.row();cancel.enabled=s.job_state!='cancelling'
        button(cancel,'正在取消…' if not cancel.enabled else '取消任务','CANCEL_JOB','CANCEL')

class OM_PT_Main(bpy.types.Panel):
    bl_label='OcTap Motion';bl_idname='OM_PT_main';bl_space_type='VIEW_3D';bl_region_type='UI';bl_category='OcTap Motion'
    bl_options={'HIDE_HEADER'}
    def draw(self,context):
        from . import sidebar_style
        if sidebar_style.reserve(self.layout,context):return
        l=self.layout;s=context.scene.octap_motion
        l.label(text='OcTap Motion')
        l.prop(s,'source_mode',expand=True)
        draw_main_content(l,context)


def draw_library_sidebar_header(self, context):
    from . import library_sidebar
    owned=library_sidebar.is_library_area(context)
    if getattr(context.area,'ui_type','')!='ASSETS':return
    from .library_actions import native_record
    try:record=native_record(context)
    except (ValueError,KeyError,OSError):record=None
    if not record and not owned:return
    row=self.layout.row(align=True);row.enabled=record is not None
    if record and record.get('asset_kind')=='character':
        row.operator('octap_motion.asset_apply',text='载入角色',icon='ARMATURE_DATA').character_id=record['character_id']
    else:
        identity=record['id'] if record else ''
        row.operator('octap_motion.asset_activate',text='预览',icon='PLAY').asset_id=identity
        row.operator('octap_motion.asset_apply',text='应用',icon='CHECKMARK').asset_id=identity
    if owned:self.layout.operator('octap_motion.library_window',text='',icon='X')
    self.layout.separator()


_CLASSES=(OM_UL_Library,OM_UL_Mapping,OM_AS_Actions,OM_MT_LibrarySources,OM_MT_CharacterAdd,OM_MT_AssetManage,OM_PT_Main)


def generation_startup(_unused=None):
    """Open media input without changing the saved prompt or source file."""
    scenes=getattr(bpy.data,'scenes',None)
    # Blender restricts scene access while enabling an extension. Retry once
    # the event loop restores normal data access, rather than failing register.
    if scenes is None:return .1
    for scene in scenes:
        s=getattr(scene,'octap_motion',None)
        if s is not None:
            s.source_mode='VIDEO';s.generation_mode='MEDIA';s.sidebar_settings=False
def register():
    global _icons
    from . import ui_state, viewport_notice
    ui_state.register()
    viewport_notice.register()
    from . import sidebar_style
    for cls in sidebar_style.CLASSES:bpy.utils.register_class(cls)
    for handlers in (bpy.app.handlers.undo_post,bpy.app.handlers.redo_post,bpy.app.handlers.load_pre):
        handlers.append(sidebar_style.reset_widgets)
    _icons=bpy.utils.previews.new()
    for cls in _CLASSES:bpy.utils.register_class(cls)
    from . import media_input
    media_input.register()
    bpy.app.handlers.persistent(generation_startup)
    if generation_startup not in bpy.app.handlers.load_post:bpy.app.handlers.load_post.append(generation_startup)
    if generation_startup() is not None and not bpy.app.timers.is_registered(generation_startup):
        bpy.app.timers.register(generation_startup,first_interval=.1)
    bpy.types.FILEBROWSER_HT_header.prepend(draw_library_sidebar_header)
def unregister():
    global _icons
    if bpy.app.timers.is_registered(generation_startup):bpy.app.timers.unregister(generation_startup)
    if generation_startup in bpy.app.handlers.load_post:bpy.app.handlers.load_post.remove(generation_startup)
    from . import ui_state, viewport_notice
    viewport_notice.unregister()
    ui_state.unregister()
    from . import sidebar_style
    from . import media_input
    media_input.unregister()
    for handlers in (bpy.app.handlers.undo_post,bpy.app.handlers.redo_post,bpy.app.handlers.load_pre):
        handlers.remove(sidebar_style.reset_widgets)
    sidebar_style.close()
    for cls in reversed(sidebar_style.CLASSES):bpy.utils.unregister_class(cls)
    bpy.types.FILEBROWSER_HT_header.remove(draw_library_sidebar_header)
    for cls in reversed(_CLASSES):bpy.utils.unregister_class(cls)
    if _icons is not None:bpy.utils.previews.remove(_icons)
    _icons=None
