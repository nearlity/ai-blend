"""Contextual image actions; ordinary mesh context menus remain untouched."""
import bpy
from .clipboard_ops import image_reference
from .image_ops import _active


def ai_actions_enabled():
    # Explicit actions are independent of the next-stroke drawing preset.
    from .licensing import is_active
    return is_active()


class ISB_MT_object_menu(bpy.types.Menu):
    bl_idname = "ISB_MT_object_menu"
    bl_label = "OcTap Image3D"

    def draw(self, context):
        draw_object_actions(self.layout, context, warm=True)


class ISB_MT_image_pie(bpy.types.Menu):
    bl_label = 'OcTap Image3D'

    def draw(self, context):
        draw_object_actions(self.layout.menu_pie(), context)


def draw_object_actions(layout, context, *, warm=False):
    """Share existing image operations; opening a pie never starts AI work."""
    reference=image_reference(context)
    if reference:
        enabled = ai_actions_enabled()
        if not enabled:
            layout.operator('isb.open_settings', text='激活', icon='KEYINGSET')
            if reference.get('isb_original_image'):
                layout.operator('isb.restore_reference', icon='LOOP_BACK')
            return
        layout.operator("isb.start_cutout", text="剪出", icon="SCULPTMODE_HLT")
        layout.operator("isb.use_reference", text="转换为平面", icon="MESH_PLANE").hide_reference = False
        ai_layout = layout
        op = ai_layout.operator('isb.reference_ai', text='深度平面', icon='MOD_DISPLACE')
        op.operation='depth'; op.shape='FLAT'
        op.reference_name=reference.name; op.path_uv='[]'
        op = ai_layout.operator('isb.reference_ai', text='去背景', icon='IMAGE_ALPHA')
        op.operation='background'; op.reference_name=reference.name; op.path_uv='[]'
        from . import ai_jobs
        for scale in (2, 4):
            row = layout.row()
            row.enabled = ai_jobs.preferences().ai_depth_quality != 'FREE'
            op = row.operator('isb.reference_ai', text=f'高清 {scale}×', icon='IMAGE_DATA')
            op.operation = 'upscale'
            op.upscale_scale = scale
            op.reference_name = reference.name
            op.path_uv = '[]'
        if context.active_object.get('isb_original_image'):
            layout.operator('isb.restore_reference', icon='LOOP_BACK')
            job = ai_jobs.find_job(context.active_object.get('isb_background_job', ''))
            if job and job.get('result'):
                layout.operator('isb.preview_background', text='对照预览', icon='IMAGE_DATA').job_id=job['job_id']
    elif _active(context):
        if context.active_object.isb.geometry_type in {'SHAPE','BODY'}:
            row = layout.row()
            row.enabled = ai_actions_enabled()
            row.operator('isb.reference_ai', text='重新取深度', icon='MOD_DISPLACE').operation='depth'
            if context.active_object.isb.geometry_type=='SHAPE' and context.active_object.get('isb_has_depth'):
                layout.operator('isb.align_ground',icon='ORIENTATION_GLOBAL')
        layout.operator("isb.extract_reference", text="提取图片参考", icon="IMAGE_REFERENCE")
        layout.operator("isb.bake", text="固化为普通网格", icon="OUTLINER_OB_MESH")
        if context.active_object.isb.geometry_type not in {'SHAPE','BODY','GENERATED'}:
            layout.separator()
            layout.menu("ISB_MT_legacy", text="高级 / 旧版工具")


class ISB_MT_legacy(bpy.types.Menu):
    bl_idname = "ISB_MT_legacy"
    bl_label = "高级 / 旧版工具"

    def draw(self, context):
        layout = self.layout
        geometry_type = context.active_object.isb.geometry_type
        action = layout.row()
        action.enabled = ai_actions_enabled() or geometry_type in {'DEPTH', 'CONTOUR'}
        action.operator("isb.import_depth", text="导入外部深度")
        action = layout.row()
        action.enabled = ai_actions_enabled() or geometry_type == 'CONTOUR'
        action.operator("isb.edit_contour", text="逐点编辑旧轮廓")
        ai_layout = layout.column()
        ai_layout.enabled = ai_actions_enabled()
        ai_layout.operator("isb.run_depth", text="生成深度（旧版手动应用）")
        ai_layout.operator("isb.run_background", text="去背景（旧版手动应用）")
        layout.operator("isb.restore_original", text="恢复去背景前原图")


CLASSES = (ISB_MT_legacy, ISB_MT_object_menu, ISB_MT_image_pie)
