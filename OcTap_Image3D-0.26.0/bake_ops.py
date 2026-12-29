"""Bake owned shape nodes into independent packed assets; retain user modifiers.

SPDX-License-Identifier: GPL-3.0-or-later
"""
import bpy
from .error_reporting import report_error as _report_error
from bpy.props import BoolProperty

from . import log
from .adapters.images import copy_pixels
from .image_ops import _active


def _strip_recipe(block):
    # Blender 5 stores registered Python properties separately from ID tags.
    # Clear only our registered recipes on the copy, never the source object.
    if isinstance(block, bpy.types.Object):
        for name in ("isb", "isb_body"):
            if name in block.bl_rna.properties:
                block.property_unset(name)
    # Remove only this add-on's namespace. User custom properties remain intact.
    for key in list(block.keys()):
        if key == "isb" or key.startswith("isb_"):
            del block[key]


class _Copies:
    """Own only this transaction's IDs, including unpublished nested groups."""
    def __init__(self):
        self.mesh = self.obj = None
        self.materials = {}
        self.images = {}
        self.groups = {}

    def image(self, source):
        if source in self.images:
            return self.images[source]
        if source.source not in {"FILE", "GENERATED"}:
            raise ValueError(f"图片 {source.name} 为 {source.source}；请先转为静态图片再固化")
        if not source.size[0] or not source.size[1] or not len(source.pixels):
            raise ValueError(f"图片不可读取，无法固化：{source.name}")
        copied = source.copy()
        self.images[source] = copied
        # Image.copy can reload an original file instead of copying dirty pixels.
        # Preserve the visible buffer before packing a user-painted image.
        if source.is_dirty:
            copy_pixels(source, copied)
            copied.update()
        copied.pack()
        if copied.packed_file is None or not copied.packed_file.size:
            raise ValueError(f"图片无法打包：{source.name}")
        _strip_recipe(copied)
        return copied

    def tree(self, tree):
        _strip_recipe(tree)
        for node in tree.nodes:
            if node.type in {"TEX_IMAGE", "TEX_ENVIRONMENT"} and node.image:
                node.image = self.image(node.image)
            if node.type == "GROUP" and node.node_tree:
                source = node.node_tree
                if source not in self.groups:
                    copied = source.copy()
                    self.groups[source] = copied
                    # Cache before recursion; Blender normally forbids cycles.
                    self.tree(copied)
                node.node_tree = self.groups[source]

    def material(self, source):
        if source is None:
            return None
        if source not in self.materials:
            copied = source.copy()
            self.materials[source] = copied
            _strip_recipe(copied)
            if copied.use_nodes:
                self.tree(copied.node_tree)
        return self.materials[source]

    def rollback(self):
        if self.obj is not None:
            bpy.data.objects.remove(self.obj, do_unlink=True)
        if self.mesh is not None and self.mesh.users == 0:
            bpy.data.meshes.remove(self.mesh)
        for copied in self.materials.values():
            if copied.users == 0:
                bpy.data.materials.remove(copied)
        # Parent groups can hold child groups; remove parents before children.
        pending = list(self.groups.values())
        while pending:
            unused = [group for group in pending if group.users == 0]
            if not unused:
                break
            for group in unused:
                pending.remove(group)
                bpy.data.node_groups.remove(group)
        for copied in self.images.values():
            if copied.users == 0:
                bpy.data.images.remove(copied)


def bake_object(context, source, hide_source=True):
    """Copy current base geometry and retain unknown modifiers as Blender data.

    No task/depth/source files are written or changed. Material images are packed
    into newly created IDs before any source visibility or selection is changed.
    """
    if source is None or source.type != "MESH" or not source.isb.managed:
        raise ValueError("请选择 OcTap Image3D 对象")
    if source.library or source.data.library or source.override_library:
        raise ValueError("请先把链接或库覆盖对象及网格转为本地数据")
    if not source.data.vertices or not source.data.polygons:
        raise ValueError("对象没有可固化的网格表面")
    previous_active = context.view_layer.objects.active
    previous_selected = list(context.selected_objects)
    previous_hidden = source.hide_get(view_layer=context.view_layer)
    previous_render = source.hide_render
    copies = _Copies()
    try:
        copies.mesh = source.data.copy()
        _strip_recipe(copies.mesh)
        copies.obj = source.copy()
        copies.obj.data = copies.mesh
        copies.obj.name = source.name + " 固化"
        _strip_recipe(copies.obj)
        if "isb" in copies.obj:
            raise ValueError("固化对象的重建关联未能清除")
        # Assign in place: clearing material slots resets polygon indices.
        for index, source_slot in enumerate(source.material_slots):
            copies.mesh.materials[index] = copies.material(source_slot.material)
            copies.obj.material_slots[index].link = "DATA"
        for collection in source.users_collection:
            collection.objects.link(copies.obj)
        if not copies.obj.users_collection:
            context.collection.objects.link(copies.obj)
        copies.obj.hide_viewport = False
        copies.obj.hide_render = False
        copies.obj.hide_set(False, view_layer=context.view_layer)
        for obj in previous_selected:
            obj.select_set(False)
        copies.obj.select_set(True)
        context.view_layer.objects.active = copies.obj
        if source.isb.geometry_type == 'SHAPE':
            from .nodes_builder import shape_modifiers
            owned = shape_modifiers(copies.obj)
            if len(owned) != 1:
                raise ValueError('形状修改器缺失或重复，无法固化')
            # Apply only our geometry. Unknown user modifiers remain unchanged,
            # even when the user moved them above the shape modifier.
            others = [(m, m.show_viewport, m.show_render) for m in copies.obj.modifiers if m != owned[0]]
            try:
                for m, _, _ in others:
                    m.show_viewport = m.show_render = False
                with context.temp_override(object=copies.obj, active_object=copies.obj,
                                           selected_objects=[copies.obj], selected_editable_objects=[copies.obj]):
                    if bpy.ops.object.modifier_apply(modifier=owned[0].name) != {'FINISHED'}:
                        raise ValueError('形状修改器应用失败')
                copies.mesh = copies.obj.data
            finally:
                for m, visible, render in others:
                    m.show_viewport, m.show_render = visible, render
            # RNA collection wrappers shift after removal; freeze names, not
            # attribute wrappers, so no owned field is skipped.
            for name in [a.name for a in copies.mesh.attributes if a.name.startswith('isb_')]:
                copies.mesh.attributes.remove(copies.mesh.attributes[name])
            _strip_recipe(copies.mesh)
        if hide_source:
            source.hide_set(True, view_layer=context.view_layer)
            source.hide_render = True
        return copies.obj
    except Exception:
        copies.rollback()
        source.hide_set(previous_hidden, view_layer=context.view_layer)
        source.hide_render = previous_render
        for obj in previous_selected:
            obj.select_set(True)
        context.view_layer.objects.active = previous_active
        raise


class ISB_OT_bake(bpy.types.Operator):
    bl_idname = "isb.bake"
    bl_label = "固化为普通模型"
    bl_description = "转为普通网格，保留用户修改器"
    bl_options = {"REGISTER", "UNDO"}

    hide_source: BoolProperty(name="固化后隐藏源对象", default=True,
                             description="保留原对象，同时在当前视图层和渲染中隐藏，撤销可恢复")

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT" and _active(context) is not None

    def invoke(self, context, event):
        source = _active(context)
        if source.data.users > 1 or any(slot.material and slot.material.users > 1 for slot in source.material_slots):
            return context.window_manager.invoke_props_dialog(self)
        return self.execute(context)

    def draw(self, context):
        self.layout.prop(self, "hide_source")
        self.layout.label(text="新对象保留用户修改器，图片打包进工程")

    def execute(self, context):
        try:
            baked = bake_object(context, _active(context), self.hide_source)
        except Exception as exc:
            log.logger().exception("Asset bake failed")
            _report_error(self, exc)
            return {"CANCELLED"}
        message = "普通模型已创建，图片已打包；请保存工程"
        if baked.modifiers:
            message += "；用户修改器已保留"
        self.report({"INFO"}, message)
        return {"FINISHED"}


CLASSES = (ISB_OT_bake,)
