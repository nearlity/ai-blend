"""Transactional M1 operators. SPDX-License-Identifier: GPL-3.0-or-later."""

from pathlib import Path
import uuid

import bpy
from .error_reporting import report_error as _report_error
from bpy.props import BoolProperty, EnumProperty, FloatProperty, StringProperty
from bpy_extras.io_utils import ImportHelper

from . import log
from .adapters.images import copy_pixels, load_source_image
from .adapters.materials import create_material
from .adapters.meshes import create_plane_mesh, mesh_signature
from .properties import SHADER_ITEMS, STATE_FIELDS


def _active(context):
    obj = context.active_object
    return obj if obj and obj.type == "MESH" and obj.isb.managed else None


def _uuid_for(obj):
    current = obj.isb.object_uuid
    if not current or any(other != obj and other.isb.managed and other.isb.object_uuid == current
                          for other in bpy.data.objects):
        return str(uuid.uuid4())
    return current


def _snapshot(obj):
    return {name: getattr(obj.isb, name) for name in STATE_FIELDS}


def _set_state(obj, values):
    for name, value in values.items():
        setattr(obj.isb, name, value)


def _remove_unused(meshes=(), materials=(), images=()):
    # Only explicit IDs from this operation are considered; never purge globally.
    for datablocks, candidates, ownership in (
        (bpy.data.meshes, meshes, "isb_owned_mesh"),
        (bpy.data.materials, materials, "isb_owned_material"),
        (bpy.data.images, images, "isb_owned_image"),
    ):
        for block in dict.fromkeys(candidates):
            if block is not None and block.users == 0 and block.get(ownership, False):
                datablocks.remove(block)


def _old_resources(obj):
    materials = [slot.material for slot in obj.material_slots if slot.material is not None]
    images = [obj.isb.source_image] if obj.isb.source_image else []
    if obj.isb.original_image:
        images.append(obj.isb.original_image)
    for material in materials:
        if material.use_nodes:
            images.extend(node.image for node in material.node_tree.nodes
                          if node.type == "TEX_IMAGE" and node.image is not None)
    return materials, images


def _check_rebuild(obj, discard_edits=False):
    if obj.library or obj.data.library:
        raise ValueError("请先把链接对象及网格转为本地数据")
    if obj.isb.geometry_type != "PLANE":
        raise ValueError("当前操作仅适用于图片平面")
    if obj.modifiers or obj.data.shape_keys:
        raise ValueError("对象含修改器或形态键；请先保留副本并明确处理后再重建")
    if not discard_edits and mesh_signature(obj.data) != obj.isb.mesh_signature:
        raise ValueError("网格或 UV 已手动编辑；保留副本，或明确勾选放弃网格编辑后重建")


def _commit_mesh(obj, mesh, state):
    old_mesh = obj.data
    old_state = _snapshot(obj)
    old_materials, old_images = _old_resources(obj)
    old_slots = [(slot.link, slot.material) for slot in obj.material_slots]
    try:
        obj.data = mesh
        for slot in obj.material_slots:
            slot.link = "DATA"
        _set_state(obj, state)
    except Exception:
        obj.data = old_mesh
        for slot, (link, material) in zip(obj.material_slots, old_slots):
            slot.link = link
            if link == "OBJECT":
                slot.material = material
        _set_state(obj, old_state)
        raise
    _remove_unused([old_mesh], old_materials, old_images)


def _rebuild_state(obj, mesh, **overrides):
    state = {
        "object_uuid": _uuid_for(obj), "mesh_signature": mesh_signature(mesh),
        "applied_height": obj.isb.height, "applied_shader_mode": obj.isb.shader_mode,
    }
    state.update(overrides)
    return state


class _ImageFileOptions:
    filename_ext = ""


def create_image_object(context, image, source, *, name, height=2.0,
                        shader_mode="UNLIT", matrix_world=None, hide_source=None):
    """Consume an isolated image and commit one managed object, or release it."""
    material = mesh = obj = None
    previous_active = context.view_layer.objects.active
    previous_selected = list(context.selected_objects)
    previous_hidden = hide_source.hide_get() if hide_source is not None else None
    try:
        from .licensing import require_active
        require_active()
        material = create_material(image, shader_mode, source["source_orientation"])
        mesh = create_plane_mesh("ISB Image Plane", source["image_width"], source["image_height"],
                                 height, material)
        obj = bpy.data.objects.new(name, mesh)
        _set_state(obj, {
            **source, "managed": True, "schema_version": 1, "geometry_type": "PLANE",
            "object_uuid": str(uuid.uuid4()), "source_revision": 1, "source_image": image,
            "height": height, "applied_height": height, "shader_mode": shader_mode,
            "applied_shader_mode": shader_mode, "mesh_signature": mesh_signature(mesh),
        })
        if matrix_world is None:
            obj.location = context.scene.cursor.location.copy()
        else:
            obj.matrix_world = matrix_world
        context.collection.objects.link(obj)
        for selected in previous_selected:
            selected.select_set(False)
        obj.select_set(True)
        context.view_layer.objects.active = obj
        if hide_source is not None:
            hide_source.hide_set(True)
        return obj
    except Exception:
        if obj is not None:
            bpy.data.objects.remove(obj, do_unlink=True)
        _remove_unused([mesh], [material], [image])
        if hide_source is not None:
            hide_source.hide_set(previous_hidden)
        for selected in previous_selected:
            selected.select_set(True)
        context.view_layer.objects.active = previous_active
        raise


def import_image_plane(context, filepath, *, pack=True, height=2.0, shader_mode="UNLIT", name=None):
    from .licensing import require_active
    require_active()
    image, source = load_source_image(filepath, pack)
    return create_image_object(context, image, source, name=name or f"ISB {Path(filepath).stem}",
                               height=height, shader_mode=shader_mode)


class ISB_OT_import_image(bpy.types.Operator, ImportHelper, _ImageFileOptions):
    bl_idname = "isb.import_image"
    bl_label = "导入图片"
    bl_description = "把本地 PNG/JPEG 创建为具有正确比例和透明度的图片平面"
    bl_options = {"REGISTER", "UNDO"}

    filename_ext = ""
    filter_glob: StringProperty(default="*.png;*.jpg;*.jpeg", options={"HIDDEN"})
    height: FloatProperty(name="高度", default=2.0, min=0.001, max=100000.0, unit="LENGTH")
    shader_mode: EnumProperty(name="材质", items=SHADER_ITEMS, default="UNLIT")
    pack_image: BoolProperty(name="打包图片到工程", default=True)

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT" and context.collection is not None

    def execute(self, context):
        try:
            import_image_plane(context, self.filepath, pack=self.pack_image,
                               height=self.height, shader_mode=self.shader_mode)
        except Exception as exc:
            log.logger().exception("Image import failed")
            _report_error(self, exc)
            return {"CANCELLED"}
        self.report({"INFO"}, "图片平面已创建")
        return {"FINISHED"}


class ISB_OT_replace_image(bpy.types.Operator, ImportHelper, _ImageFileOptions):
    bl_idname = "isb.replace_image"
    bl_label = "替换图片"
    bl_description = "使用新图片与独立材质重建当前平面，保留对象位置和变换"
    bl_options = {"REGISTER", "UNDO"}

    filename_ext = ""
    filter_glob: StringProperty(default="*.png;*.jpg;*.jpeg", options={"HIDDEN"})
    pack_image: BoolProperty(name="打包图片到工程", default=True)
    discard_edits: BoolProperty(name="放弃网格和 UV 编辑", default=False)

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT" and _active(context) is not None

    def execute(self, context):
        obj = _active(context)
        image = material = mesh = None
        try:
            _check_rebuild(obj, self.discard_edits)
            image, source = load_source_image(self.filepath, self.pack_image)
            material = create_material(image, obj.isb.shader_mode, source["source_orientation"])
            mesh = create_plane_mesh(obj.data.name, source["image_width"], source["image_height"],
                                     obj.isb.height, material)
            state = _rebuild_state(obj, mesh, **source, source_image=image,
                                   source_revision=obj.isb.source_revision + 1,
                                   original_image=None, original_hash="", original_path="",
                                   original_orientation=1, background_manifest="")
            _commit_mesh(obj, mesh, state)
        except Exception as exc:
            _remove_unused([mesh], [material], [image])
            log.logger().exception("Image replacement failed")
            _report_error(self, exc)
            return {"CANCELLED"}
        self.report({"INFO"}, "图片已替换")
        return {"FINISHED"}


class ISB_OT_update_plane(bpy.types.Operator):
    bl_idname = "isb.update_plane"
    bl_label = "应用尺寸和材质"
    bl_description = "按当前编辑参数重建图片平面；失败时保留上一次有效结果"
    bl_options = {"REGISTER", "UNDO"}

    discard_edits: BoolProperty(name="放弃网格和 UV 编辑", default=False)

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT" and _active(context) is not None

    def execute(self, context):
        obj = _active(context)
        material = mesh = None
        try:
            _check_rebuild(obj, self.discard_edits)
            image = obj.isb.source_image
            # Packed images may release their decoded buffer; pixels requests
            # it again instead of mistaking lazy loading for a missing asset.
            if image is None or len(image.pixels) == 0:
                raise ValueError("当前源图片不可用，请重新选择图片")
            material = create_material(image, obj.isb.shader_mode, obj.isb.source_orientation)
            mesh = create_plane_mesh(obj.data.name, obj.isb.image_width, obj.isb.image_height,
                                     obj.isb.height, material)
            _commit_mesh(obj, mesh, _rebuild_state(obj, mesh))
        except Exception as exc:
            _remove_unused([mesh], [material])
            log.logger().exception("Plane rebuild failed")
            _report_error(self, exc)
            return {"CANCELLED"}
        self.report({"INFO"}, "尺寸和材质已应用")
        return {"FINISHED"}


class ISB_OT_pack_images(bpy.types.Operator):
    bl_idname = "isb.pack_images"
    bl_label = "打包图片"
    bl_description = "为当前对象创建独立的打包图片和材质，保护其他共享对象"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT" and _active(context) is not None

    def execute(self, context):
        obj = _active(context)
        mesh = None
        copied_images = []
        copied_materials = []
        try:
            if obj.library or obj.data.library:
                raise ValueError("请先把链接对象及网格转为本地数据")
            materials, images = _old_resources(obj)
            if obj.isb.source_image is None:
                raise ValueError("当前对象缺少源图片")
            mapping = {}
            for image in dict.fromkeys(images):
                copied = image.copy()
                copied["isb_owned_image"] = True
                copied_images.append(copied)
                if image.is_dirty:
                    copy_pixels(image, copied)
                    copied.update()
                copied.pack()
                if copied.packed_file is None:
                    raise ValueError(f"图片无法打包: {image.name}")
                mapping[image] = copied
            mesh = obj.data.copy()
            mesh["isb_owned_mesh"] = True
            material_indices = [polygon.material_index for polygon in mesh.polygons]
            mesh.materials.clear()
            for slot in obj.material_slots:
                if slot.material is None:
                    mesh.materials.append(None)
                    continue
                copied = slot.material.copy()
                copied["isb_owned_material"] = True
                copied_materials.append(copied)
                if copied.use_nodes:
                    for node in copied.node_tree.nodes:
                        if node.type == "TEX_IMAGE" and node.image in mapping:
                            node.image = mapping[node.image]
                mesh.materials.append(copied)
            # Clearing Blender material slots resets polygon assignments. Copy
            # the slots first, then restore front/side/back face assignments.
            for polygon, index in zip(mesh.polygons, material_indices):
                polygon.material_index = index
            # Resource packing preserves edited geometry and pending parameter
            # values; it does not declare that the edited mesh was rebuilt.
            _commit_mesh(obj, mesh, {"object_uuid": _uuid_for(obj),
                                    "source_image": mapping[obj.isb.source_image],
                                    "original_image": mapping.get(obj.isb.original_image)})
        except Exception as exc:
            _remove_unused([mesh], copied_materials, copied_images)
            log.logger().exception("Image packing failed")
            _report_error(self, exc)
            return {"CANCELLED"}
        self.report({"INFO"}, "图片已独立打包；请保存工程")
        return {"FINISHED"}


CLASSES = (ISB_OT_import_image, ISB_OT_replace_image, ISB_OT_update_plane, ISB_OT_pack_images)
