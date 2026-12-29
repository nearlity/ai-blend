"""Small appearance tools and optional manual channel selection."""
from copy import deepcopy
from pathlib import Path
import uuid

import bpy

from . import appearance_jobs, ai_jobs
from .runtime import mesh_asset


class ISB_OT_manual_channel(bpy.types.Operator):
    bl_idname = 'isb.manual_channel'
    bl_label = '添加贴图'
    bl_options = {'REGISTER', 'UNDO'}
    filepath: bpy.props.StringProperty(subtype='FILE_PATH')
    filter_glob: bpy.props.StringProperty(default='*.png', options={'HIDDEN'})
    channel: bpy.props.EnumProperty(name='通道', items=[('base_color','颜色',''),('roughness','粗糙度',''),
        ('metallic','金属度',''),('normal','法线','')])
    uv_set: bpy.props.StringProperty(name='UV', default='ISBWorkUV')
    convention: bpy.props.EnumProperty(name='法线格式', items=[('OpenGL','OpenGL',''),('DirectX','DirectX','')])

    def invoke(self, context, event):
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def draw(self, context):
        self.layout.prop(self, 'channel'); self.layout.prop(self, 'uv_set')
        if self.channel == 'normal': self.layout.prop(self, 'convention')

    def execute(self, context):
        try:
            obj = context.active_object
            if not obj or obj.get('isb_generated_version') != 2: raise ValueError('请选择完整生成资产')
            old = mesh_asset.no_links(obj['isb_asset_manifest']); info = mesh_asset.read_asset(old)
            texture = mesh_asset.no_links(bpy.path.abspath(self.filepath))
            mesh_asset.png_dimensions(texture)
            if self.uv_set not in info['working']['uv_sets']: raise ValueError('UV 层不存在')
            slot = dict(resource='manual_'+self.channel, uv_set=self.uv_set,
                color_space='sRGB' if self.channel == 'base_color' else 'Non-Color')
            if self.channel == 'normal': slot.update(space='TANGENT',basis='MikkTSpace',convention=self.convention)
            descriptions=deepcopy(info['materials'])
            for description in descriptions: description.setdefault('textures', {})[self.channel]=slot
            resources={key:old.parent/entry['file'] for key,entry in info['resources'].items()}
            resources[slot['resource']]=texture
            root=ai_jobs.jobs_root().parent/'assets'/info['asset_id']/str(uuid.uuid4())
            manifest=mesh_asset.write_asset(root, source=info['source'],working=info['working'],
                materials=descriptions,source_materials=info.get('source_materials'),resources=resources,
                provenance=dict(info['provenance'],manual_channel=self.channel),coordinates=info['coordinates'],
                asset_id=info['asset_id'],parent_revision_id=info['revision_id'])
            appearance_jobs.apply_revision(obj,manifest,[self.channel],label='手动贴图')
        except (ValueError, OSError, KeyError, TypeError) as exc:
            self.report({'ERROR'},str(exc)); return {'CANCELLED'}
        return {'FINISHED'}


def draw(layout, obj):
    from . import structure_jobs
    structure_jobs.draw(layout,obj)
    row=layout.row(align=True)
    row.operator('isb.asset_appearance',text='只重做颜色',icon='IMAGE_DATA').mode='COLOR'
    row.operator('isb.asset_appearance',text='Paint',icon='BRUSH_DATA').mode='PAINT'
    header, panel=layout.panel('isb_appearance_advanced',default_closed=True)
    header.label(text='贴图 / 高级')
    if panel:
        if obj.get('isb_normal_stale'): panel.label(text='网格已改变，原法线已停用')
        panel.operator('isb.asset_appearance',text='高低模烘焙',icon='RENDER_STILL').mode='BAKE'
        row=panel.row(align=True)
        for key,label in [('base_color','颜色'),('roughness','粗糙度'),('metallic','金属度'),('normal','法线')]:
            row.operator('isb.manual_channel',text=label).channel=key


class ISB_OT_generated_display(bpy.types.Operator):
    bl_idname='isb.generated_display'
    bl_label='显示模型'
    mode:bpy.props.EnumProperty(items=[('MATERIAL','材质预览',''),('SOLID','白模','')])

    @classmethod
    def poll(cls,context):
        return bool(context.area and context.area.type=='VIEW_3D')

    def execute(self,context):
        shading=context.space_data.shading
        shading.type=self.mode
        if self.mode=='SOLID':
            shading.color_type='SINGLE';shading.single_color=(.8,.8,.8)
        return {'FINISHED'}


class ISB_PT_generated_material(bpy.types.Panel):
    bl_label='MATERIAL'
    bl_space_type='VIEW_3D'
    bl_region_type='UI'
    bl_category='OcTap Image3D'
    bl_order=1

    @classmethod
    def poll(cls,context):
        obj=context.active_object
        return bool(obj and obj.type=='MESH' and obj.isb.managed and obj.isb.geometry_type=='GENERATED')

    def draw(self,context):
        draw_generated(self.layout,context)


def draw_generated(layout,context):
    from .generation_draft import ACTIVE
    draft=context.scene.isb_generation
    col=layout.column();col.enabled=not ACTIVE
    col.label(text='ENHANCE',translate=False)
    row=col.row(align=True)
    row.prop_enum(draft,'paint_engine','HUNYUAN20',text='快速');row.prop_enum(draft,'paint_engine','HUNYUAN21',text='高')
    col.operator_context='EXEC_DEFAULT'
    col.operator('isb.generate_texture',text='增强贴图')
    col.label(text='模型 · Hi3D 细节（保持形状）')
    col.row(align=True).prop(draft,'refine_quality',expand=True)
    col.operator('isb.refine_detail',text='增强模型')
    layout.operator('isb.sidebar_details',text='材质设置').section='material'


CLASSES=(ISB_OT_manual_channel,ISB_OT_generated_display)
