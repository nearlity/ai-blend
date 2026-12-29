"""Explicit task-data migration with a persistent result and bounded UI ticks."""
import time
from pathlib import Path

import bpy

from .runtime import data_paths, data_migration

STATE={}
_steps=None
_cancel=False


def tick():
    global _steps
    if _steps is None:return None
    try:
        deadline=time.monotonic()+.025
        while time.monotonic()<deadline:
            STATE.update(next(_steps))
    except StopIteration:
        _steps=None;data_paths.MIGRATING=False
        STATE.update(status='COMPLETE',detail='迁移完成，旧目录已保留')
        from . import ai_jobs,log
        log.close()
        ai_jobs.JOBS.clear();ai_jobs.load_history()
    except (OSError,ValueError,InterruptedError) as exc:
        _steps=None;data_paths.MIGRATING=False
        STATE.update(status='FAILED',detail=str(exc))
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:area.tag_redraw()
    return .1 if _steps is not None else None


class ISB_OT_migrate_task_data(bpy.types.Operator):
    bl_idname='isb.migrate_task_data'
    bl_label='迁移任务数据'
    bl_description='复制并核对任务与历史，成功后切换目录；旧目录保留'
    directory:bpy.props.StringProperty(name='新任务目录',subtype='DIR_PATH')
    filter_folder:bpy.props.BoolProperty(default=True,options={'HIDDEN'})

    def invoke(self,context,event):
        context.window_manager.fileselect_add(self);return {'RUNNING_MODAL'}

    def execute(self,context):
        global _steps,_cancel
        from . import ai_jobs
        try:
            data_paths.require_available()
            if any(job['status'] not in ai_jobs.TERMINAL for job in ai_jobs.JOBS):
                raise ValueError('请先完成或取消当前任务')
            target=Path(bpy.path.abspath(self.directory)).absolute()
            source=data_paths.data_root()
            if target==source:raise ValueError('请选择新的空目录')
            _cancel=False;data_paths.MIGRATING=True
            STATE.clear();STATE.update(status='RUNNING',detail='检查任务文件',destination=str(target))
            _steps=data_migration.steps(source,target,cancel=lambda:_cancel)
            bpy.app.timers.register(tick,first_interval=.1)
        except (OSError,ValueError) as exc:
            self.report({'ERROR'},str(exc));return {'CANCELLED'}
        return {'FINISHED'}


class ISB_OT_cancel_data_migration(bpy.types.Operator):
    bl_idname='isb.cancel_data_migration'
    bl_label='取消迁移'
    def execute(self,context):
        global _cancel
        _cancel=True;return {'FINISHED'}


def draw(layout):
    box=layout.box();box.label(text='任务数据')
    try:box.label(text=str(data_paths.data_root()))
    except (OSError,ValueError) as exc:box.label(text=str(exc),icon='ERROR')
    if data_paths.MIGRATING:
        total=STATE.get('total',0)
        if total:box.progress(factor=min(1,STATE.get('completed',0)/total),text=STATE.get('detail','迁移中'))
        else:box.label(text=STATE.get('detail','迁移中'))
        box.operator('isb.cancel_data_migration',icon='CANCEL')
    else:
        box.operator('isb.migrate_task_data',icon='FILE_FOLDER')
        if STATE.get('detail'):box.label(text=STATE['detail'])


def unregister():
    global _steps,_cancel
    _cancel=True
    if _steps is not None:
        _steps.close();_steps=None
    data_paths.MIGRATING=False
    if bpy.app.timers.is_registered(tick):bpy.app.timers.unregister(tick)


CLASSES=(ISB_OT_migrate_task_data,ISB_OT_cancel_data_migration)
