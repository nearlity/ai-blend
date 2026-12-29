"""Persistent M1 object state. SPDX-License-Identifier: GPL-3.0-or-later."""

import bpy
from bpy.props import BoolProperty, EnumProperty, FloatProperty, FloatVectorProperty, IntProperty, PointerProperty, StringProperty


SHADER_ITEMS = (
    ("UNLIT", "保留图片颜色", "图片颜色不受场景灯光影响，保留连续透明度"),
    ("LIT", "受场景灯光影响", "使用 Principled BSDF 与连续透明度"),
)


def _get_preserve(state):
    from .adapters.materials import shape_material_value
    return shape_material_value(state.id_data, 'preserve')


def _set_preserve(state, value):
    from .adapters.materials import set_shape_material_value
    set_shape_material_value(state.id_data, 'preserve', value)


def _get_normal(state):
    from .adapters.materials import shape_material_value
    return shape_material_value(state.id_data, 'normal')


def _set_normal(state, value):
    from .adapters.materials import set_shape_material_value
    set_shape_material_value(state.id_data, 'normal', value)


def _get_tint(state):
    from .adapters.materials import shape_material_value
    return shape_material_value(state.id_data, 'tint')


def _set_tint(state, value):
    from .adapters.materials import set_shape_material_value
    set_shape_material_value(state.id_data, 'tint', value)


def _get_roughness(state):
    from .adapters.materials import shape_material_value
    return shape_material_value(state.id_data, 'roughness')


def _set_roughness(state, value):
    from .adapters.materials import set_shape_material_value
    set_shape_material_value(state.id_data, 'roughness', value)


def _get_metallic(state):
    from .adapters.materials import shape_material_value
    return shape_material_value(state.id_data, 'metallic')


def _set_metallic(state, value):
    from .adapters.materials import set_shape_material_value
    set_shape_material_value(state.id_data, 'metallic', value)


def _get_shape_depth_limit(state):
    from . import nodes_builder
    modifiers = nodes_builder.shape_modifiers(state.id_data)
    if len(modifiers) == 1 and nodes_builder.modifier_schema(modifiers[0]) in (3, 4, 5, 6, 7, 8, 9, 10):
        return nodes_builder.get_shape_input(modifiers[0], 'depth_limit')
    return 0.


def _set_shape_depth_limit(state, value):
    from . import nodes_builder
    nodes_builder.set_shape_depth_limit(state.id_data, value)


class ISB_PG_object(bpy.types.PropertyGroup):
    managed: BoolProperty(default=False, options={"HIDDEN"})
    schema_version: IntProperty(default=1, options={"HIDDEN"})
    object_uuid: StringProperty(options={"HIDDEN"})
    source_revision: IntProperty(default=0, min=0, options={"HIDDEN"})
    source_hash: StringProperty(options={"HIDDEN"})
    source_path: StringProperty(subtype="FILE_PATH", options={"HIDDEN"})
    image_width: IntProperty(default=0, min=0, options={"HIDDEN"})
    image_height: IntProperty(default=0, min=0, options={"HIDDEN"})
    source_orientation: IntProperty(default=1, min=1, max=8, options={"HIDDEN"})
    source_image: PointerProperty(type=bpy.types.Image)
    original_image: PointerProperty(type=bpy.types.Image)
    original_hash: StringProperty(options={"HIDDEN"})
    original_path: StringProperty(options={"HIDDEN"})
    original_orientation: IntProperty(default=1, min=1, max=8, options={"HIDDEN"})
    background_manifest: StringProperty(subtype="FILE_PATH", options={"HIDDEN"})
    geometry_type: StringProperty(default="PLANE", options={"HIDDEN"})
    height: FloatProperty(name="高度", description="局部平面高度；宽度按图片比例计算", default=2.0,
                          min=0.001, max=100000.0, unit="LENGTH")
    shader_mode: EnumProperty(name="材质", items=SHADER_ITEMS, default="UNLIT")
    applied_height: FloatProperty(default=2.0, options={"HIDDEN"})
    applied_shader_mode: EnumProperty(items=SHADER_ITEMS, default="UNLIT", options={"HIDDEN"})
    shape_preserve_color: FloatProperty(name="保留原色", description="0 受光，1 保留图片颜色；材质预览生效",
        min=0., max=1., precision=3, get=_get_preserve, set=_set_preserve)
    shape_normal_strength: FloatProperty(name="法线", description="AI 法线影响，仅受光部分生效",
        min=0., max=1., precision=3, get=_get_normal, set=_set_normal)
    shape_color_tint: FloatVectorProperty(name="颜色", description="与照片颜色相乘；白色保留原图，透明度保持",
        subtype='COLOR', size=3, min=0., max=1., default=(1., 1., 1.), get=_get_tint, set=_set_tint)
    shape_roughness: FloatProperty(name="粗糙度", description="当前物体受控材质的粗糙度，仅受光部分生效",
        min=0., max=1., precision=3, get=_get_roughness, set=_set_roughness)
    shape_metallic: FloatProperty(name="金属度", description="当前物体受控材质的金属度，仅受光部分生效",
        min=0., max=1., precision=3, get=_get_metallic, set=_set_metallic)
    shape_depth_limit: FloatProperty(name="深度限制", description="深度与鼓起的局部高度上限；0 关闭，随对象缩放",
        min=0., max=100000., unit="LENGTH", precision=3, get=_get_shape_depth_limit, set=_set_shape_depth_limit)
    mesh_signature: StringProperty(options={"HIDDEN"})
    has_depth: BoolProperty(default=False, options={"HIDDEN"})
    depth_manifest: StringProperty(subtype="FILE_PATH")
    depth_strength: FloatProperty(name="深度强度", default=1.0, min=0.0, max=100000.0)
    depth_offset: FloatProperty(name="深度偏移", default=0.0, min=-100000.0, max=100000.0)
    depth_invert: BoolProperty(name="反转深度", default=False)
    depth_resolution: EnumProperty(name="长边采样", items=[(str(n),str(n),"") for n in (64,128,256)], default="64")
    depth_aspect_policy: EnumProperty(name="比例处理", items=[("REJECT","要求相同比例",""),("CENTER_CROP","居中裁切深度","")], default="REJECT")
    depth_jump_threshold: FloatProperty(name="断面阈值", description="相邻深度像素的差值超过阈值时不连接网格", default=0.25, min=0.0, max=1.0)
    applied_depth_parameters: StringProperty(options={"HIDDEN"})
    contour_points: StringProperty(options={"HIDDEN"})
    contour_thickness: FloatProperty(name="背板最低间隔", description="背板位于最低前表面减去此距离；0 为开放表面", default=0, min=0, max=100000, unit="LENGTH")
    contour_resolution: EnumProperty(name="轮廓采样密度", items=[(str(n),str(n),"") for n in (64,128,256)], default="64")
    applied_contour_parameters: StringProperty(options={"HIDDEN"})


STATE_FIELDS = (
    "managed", "schema_version", "object_uuid", "source_revision", "source_hash", "source_path",
    "image_width", "image_height", "source_orientation", "source_image", "geometry_type",
    "original_image", "original_hash", "original_path", "original_orientation", "background_manifest",
    "height", "shader_mode", "applied_height", "applied_shader_mode", "mesh_signature",
    "has_depth", "depth_manifest", "depth_strength", "depth_offset", "depth_invert", "depth_resolution",
    "depth_aspect_policy", "depth_jump_threshold", "applied_depth_parameters",
    "contour_points", "contour_thickness", "contour_resolution", "applied_contour_parameters",
)
CLASSES = (ISB_PG_object,)


def register_properties():
    if not hasattr(bpy.types.Object, "isb"):
        bpy.types.Object.isb = PointerProperty(type=ISB_PG_object)


def unregister_properties():
    if hasattr(bpy.types.Object, "isb"):
        del bpy.types.Object.isb


def has_pending_changes(obj):
    state = obj.isb
    return abs(state.height - state.applied_height) > 1e-6 or state.shader_mode != state.applied_shader_mode
