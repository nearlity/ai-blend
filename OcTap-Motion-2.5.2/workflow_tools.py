"""Explicit library batch controls and a reversible native asset sidebar."""
import json
from pathlib import Path
import time
import uuid
import bpy
from bpy.props import StringProperty, EnumProperty
from . import jobs, library_actions, preferences
from .storage import data_root, read_json, atomic_json

_active = {}


def latest(kind):
    return read_json(data_root()/f'{kind}-latest.json',{}).get('state','')


def start_worker(context, kind, state):
    if kind in _active and _active[kind] in jobs._running:return _active[kind]
    _active.pop(kind,None)
    if any(t.get('lane') in {'foreground','library'} for t in jobs._running.values()):
        raise ValueError('请等待当前任务完成')
    folder=jobs.new_job(kind,{'state':str(state)})
    script=Path(__file__).with_name('bulk_import.py' if kind=='bulk' else 'thumbnail_rebuild.py')
    command=[preferences.writer_binary(context),'--background','--factory-startup','--disable-autoexec',
        '--offline-mode','--python-exit-code','1','--python',script,'--','--state',state,'--max-items','20','--result',folder/'result.json']
    scene_name=context.scene.name
    def done(result,job_folder):
        _active.pop(kind,None)
        scene=bpy.data.scenes.get(scene_name)
        if scene:
            with bpy.context.temp_override(scene=scene):
                library_actions.refresh(bpy.context)
                scene.octap_motion.status=result.get('message','批次状态已更新')
        doc=read_json(state,{})
        control_doc=read_json(Path(state).with_suffix('.control.json'),{})
        control=control_doc.get('command',control_doc.get('operation','resume'))
        if kind=='bulk' and doc.get('status')=='queued' and control not in {'pause','cancel'} and scene:
            with bpy.context.temp_override(scene=scene):start_worker(bpy.context,kind,state)
        elif kind=='thumbnail' and doc.get('status') in {'queued','paused'} and control not in {'pause','cancel'} and scene:
            # The rebuild module owns progress and distinguishes an intentional pause.
            if any(item.get('status') in {'pending','queued'} for item in doc.get('items',{}).values()):
                with bpy.context.temp_override(scene=scene):start_worker(bpy.context,kind,state)
    job=jobs.launch(folder,command,done,lane='library');_active[kind]=job
    return job


class OM_OT_BulkFolder(bpy.types.Operator):
    bl_idname='octap_motion.bulk_folder';bl_label='批量导入文件夹'
    directory:StringProperty(subtype='DIR_PATH')
    source:EnumProperty(name='素材来源',items=[('auto','自动识别','读取目录和素材分类清单'),
        ('mixamo','Mixamo','官方骨架和分类'),('file','其他动作库','可映射的普通FK动作')],default='auto')
    def draw(self,context):
        self.layout.prop(self,'source')
    def invoke(self,context,event):
        context.window_manager.fileselect_add(self);return {'RUNNING_MODAL'}
    def execute(self,context):
        try:
            from . import bulk_import,default_characters
            state=data_root()/'bulk'/(time.strftime('%Y%m%d_%H%M%S')+'-'+uuid.uuid4().hex[:8])/'state.json'
            choice=preferences.settings(context).thumbnail_character
            snapshot=None
            if choice=='CURRENT' and context.scene.octap_motion.target:
                from .character_thumbnail import capture_model
                snapshot=capture_model(context,context.scene.octap_motion.target,state.parent/'model')
            bulk_import.create_job(self.directory,library_actions.root(context),state,
                thumbnail_character=choice,character_snapshot=snapshot,registry_path=default_characters.config_path(),source=self.source)
            atomic_json(data_root()/'bulk-latest.json',{'state':str(state)})
            start_worker(context,'bulk',str(state));context.scene.octap_motion.status='批量导入已开始'
            return {'FINISHED'}
        except Exception as exc:self.report({'ERROR'},str(exc));return {'CANCELLED'}


class OM_OT_BatchControl(bpy.types.Operator):
    bl_idname='octap_motion.batch_control';bl_label='批次控制'
    kind:StringProperty(default='bulk');command:StringProperty(default='pause')
    def execute(self,context):
        try:
            state=latest(self.kind)
            if not state:raise ValueError('没有可恢复的批次')
            if self.kind=='bulk':from . import bulk_import as worker
            else:from . import thumbnail_rebuild as worker
            worker.set_control(state,self.command)
            if self.command=='resume':start_worker(context,self.kind,state)
            context.scene.octap_motion.status={'pause':'当前项完成后暂停','resume':'批次已恢复','cancel':'批次已取消'}[self.command]
            return {'FINISHED'}
        except Exception as exc:self.report({'ERROR'},str(exc));return {'CANCELLED'}


class OM_OT_RebuildThumbnails(bpy.types.Operator):
    bl_idname='octap_motion.rebuild_previews';bl_label='备份并重建缩略图'
    def invoke(self,context,event):return context.window_manager.invoke_confirm(self,event)
    def execute(self,context):
        try:
            from . import thumbnail_rebuild,default_characters
            folder=data_root()/'thumbnail-jobs'/(time.strftime('%Y%m%d_%H%M%S')+'-'+uuid.uuid4().hex[:8])
            state=folder/'state.json'
            thumbnail_rebuild.create_job(library_actions.root(context),folder/'backup',state,
                character=preferences.settings(context).thumbnail_character,
                registry_path=default_characters.config_path())
            atomic_json(data_root()/'thumbnail-latest.json',{'state':str(state)})
            start_worker(context,'thumbnail',str(state));return {'FINISHED'}
        except Exception as exc:self.report({'ERROR'},str(exc));return {'CANCELLED'}


class OM_OT_LibraryWindow(bpy.types.Operator):
    bl_idname='octap_motion.library_window';bl_label='资产库'
    bl_description='在当前窗口左侧展开资产库，再次点击收起'
    def execute(self,context):
        try:
            from . import library_sidebar
            result=library_sidebar.toggle(context)
            context.scene.octap_motion.status='资产库已展开' if result['open'] else '资产库已收起'
            return {'FINISHED'}
        except (AttributeError,ReferenceError,RuntimeError,TypeError,ValueError) as exc:
            context.scene.octap_motion.status=str(exc)
            self.report({'ERROR'},str(exc))
            return {'CANCELLED'}


def draw_batch(layout,context,kind='bulk'):
    state=latest(kind)
    if not state:return
    if kind=='bulk':
        from .bulk_import import summary
        info=summary(state)
        layout.label(text=f"{info['done']}/{info['total']} · {info['status']}")
        if info['eta_seconds'] is not None:layout.label(text=f"预计剩余 {info['eta_seconds']/60:.1f} 分钟")
        if info['sample_count']:
            layout.label(text=f"2500项约 {info['estimated_2500_seconds']/3600:.1f}小时 / {(info['estimated_2500_bytes'] or 0)/1024**3:.2f}GB")
        if info['failures']:layout.label(text=f"失败 {len(info['failures'])} 项 · 见批次记录",icon='ERROR')
        if info.get('conversion_required'):layout.label(text=f"待转换 {len(info['conversion_required'])} 项",icon='INFO')
        if info.get('fallback_reasons'):layout.label(text=('缩略图回退：'+info['fallback_reasons'][0])[:45],icon='INFO')
    row=layout.row(align=True)
    for command,label in [('pause','暂停'),('resume','恢复'),('cancel','取消')]:
        op=row.operator('octap_motion.batch_control',text=label);op.kind=kind;op.command=command


_CLASSES=(OM_OT_BulkFolder,OM_OT_BatchControl,OM_OT_RebuildThumbnails,OM_OT_LibraryWindow)
def register():
    for cls in _CLASSES:bpy.utils.register_class(cls)
    from . import library_sidebar
    library_sidebar.register()
def unregister():
    _active.clear()
    from . import library_sidebar
    library_sidebar.unregister()
    for cls in reversed(_CLASSES):bpy.utils.unregister_class(cls)
