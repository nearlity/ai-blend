"""Explicit, transactional depth mesh construction. SPDX-License-Identifier: GPL-3.0-or-later."""
import json
from pathlib import Path

import bpy
from .error_reporting import report_error as _report_error
from bpy.props import BoolProperty, EnumProperty, FloatProperty, StringProperty
from bpy_extras.io_utils import ImportHelper

from . import log
from .adapters.depth import load_depth, read_depth_asset, read_raw_depth_asset, write_depth_asset
from .adapters.materials import create_material
from .adapters.meshes import mesh_signature
from .geometry.depth import build_depth_surface
from .image_ops import _active, _commit_mesh, _rebuild_state, _remove_unused


def depth_parameters(p):
    return json.dumps({name: getattr(p, name) for name in (
        "height", "shader_mode", "depth_strength", "depth_offset", "depth_invert",
        "depth_resolution", "depth_aspect_policy", "depth_jump_threshold")}, sort_keys=True)


def check_geometry(obj, discard_edits=False):
    if obj.library or obj.data.library:
        raise ValueError("请先把链接对象及网格转为本地数据")
    if obj.modifiers or obj.data.shape_keys:
        raise ValueError("对象含修改器或形态键；请先保留副本并明确处理后再重建")
    if not discard_edits and mesh_signature(obj.data) != obj.isb.mesh_signature:
        raise ValueError("网格或 UV 已手动编辑；请保留副本，或明确勾选放弃网格编辑")


def create_surface_mesh(obj, field, aspect_policy=None):
    p = obj.isb
    if p.geometry_type != 'DEPTH':
        from .licensing import require_active
        require_active()
    image = p.source_image
    if image is None or len(image.pixels) == 0:
        raise ValueError("源图片不可用，请重新导入")
    vertices, faces, uvs, stats = build_depth_surface(
        field, p.image_width, p.image_height, height=p.height, strength=p.depth_strength,
        offset=p.depth_offset, invert=p.depth_invert, resolution=int(p.depth_resolution),
        aspect_policy=aspect_policy or p.depth_aspect_policy, jump_threshold=p.depth_jump_threshold)
    if not faces:
        raise ValueError("深度没有可连接的有效面；请检查有效区域与断面阈值")
    material = mesh = None
    try:
        material = create_material(image, p.shader_mode, p.source_orientation)
        mesh = bpy.data.meshes.new("ISB Depth Surface")
        mesh["isb_owned_mesh"] = True
        mesh.from_pydata(vertices, [], faces)
        layer = mesh.uv_layers.new(name="UVMap")
        for loop in mesh.loops:
            layer.data[loop.index].uv = uvs[loop.vertex_index]
        mesh.materials.append(material)
        mesh.update()
        mesh["isb_depth_stats"] = json.dumps(stats)
        return mesh, material
    except Exception:
        _remove_unused([mesh], [material])
        raise


def _asset_directory(explicit):
    if explicit.strip():
        return Path(bpy.path.abspath(explicit)).resolve()
    if bpy.data.filepath:
        blend = Path(bpy.data.filepath)
        return blend.parent / (blend.stem + "_isb_assets") / "depth"
    raise ValueError("工程尚未保存，请在导入选项中指定深度资产目录，或先保存 .blend")


class ISB_OT_import_depth(bpy.types.Operator, ImportHelper):
    bl_idname = "isb.import_depth"
    bl_label = "导入外部深度"
    bl_description = "从灰度 PNG、浮点 EXR 或深度 manifest 创建浮雕；深度另存为工程资产"
    bl_options = {"REGISTER", "UNDO"}
    filename_ext = ""
    filter_glob: StringProperty(default="*.png;*.exr;*.json", options={"HIDDEN"})
    asset_directory: StringProperty(name="深度资产目录", subtype="DIR_PATH")
    aspect_policy: EnumProperty(name="比例处理", items=[("REJECT","要求相同比例",""),("CENTER_CROP","居中裁切深度","")], default="REJECT")
    exr_min: FloatProperty(name="EXR 最小值", default=0.0)
    exr_max: FloatProperty(name="EXR 最大值", default=1.0)
    discard_edits: BoolProperty(name="放弃网格和 UV 编辑", default=False)

    @classmethod
    def poll(cls, context):
        obj = _active(context)
        return context.mode == "OBJECT" and obj is not None and obj.isb.geometry_type in {"PLANE", "DEPTH", "CONTOUR"}

    def execute(self, context):
        obj = _active(context)
        mesh = material = None
        materials = []
        try:
            check_geometry(obj, self.discard_edits)
            directory = _asset_directory(self.asset_directory)
            field, metadata = load_depth(self.filepath, exr_min=self.exr_min, exr_max=self.exr_max)
            if obj.isb.geometry_type == "CONTOUR":
                from .contour_ops import create_contour_mesh
                mesh, materials = create_contour_mesh(obj, json.loads(obj.isb.contour_points),
                                                     obj.isb.contour_thickness, field, self.aspect_policy)
            else:
                mesh, material = create_surface_mesh(obj, field, self.aspect_policy)
                materials = [material]
            raw = read_raw_depth_asset(self.filepath, metadata)
            manifest = write_depth_asset(field, directory, metadata, raw_depth=raw)
            state = _rebuild_state(obj, mesh, geometry_type="CONTOUR" if obj.isb.geometry_type == "CONTOUR" else "DEPTH", has_depth=True,
                                   depth_manifest=str(manifest), depth_aspect_policy=self.aspect_policy)
            parameters = json.loads(depth_parameters(obj.isb))
            parameters["depth_aspect_policy"] = self.aspect_policy
            state["applied_depth_parameters"] = json.dumps(parameters, sort_keys=True)
            if obj.isb.geometry_type == "CONTOUR":
                from .contour_ops import contour_parameters
                contour = json.loads(contour_parameters(obj.isb))
                contour["depth"] = parameters
                state["applied_contour_parameters"] = json.dumps(contour, sort_keys=True)
            _commit_mesh(obj, mesh, state)
        except Exception as exc:
            _remove_unused([mesh], materials)
            log.logger().exception("Depth import failed")
            _report_error(self, exc)
            return {"CANCELLED"}
        self.report({"INFO"}, "深度浮雕已创建；深度资产已单独保存，请保存工程")
        return {"FINISHED"}


class ISB_OT_rebuild_depth(bpy.types.Operator):
    bl_idname = "isb.rebuild_depth"
    bl_label = "重建深度浮雕"
    bl_options = {"REGISTER", "UNDO"}
    discard_edits: BoolProperty(name="放弃网格和 UV 编辑", default=False)

    @classmethod
    def poll(cls, context):
        obj = _active(context)
        return context.mode == "OBJECT" and obj is not None and obj.isb.has_depth and obj.isb.geometry_type == "DEPTH"

    def execute(self, context):
        obj = _active(context)
        mesh = material = None
        try:
            check_geometry(obj, self.discard_edits)
            field, _ = read_depth_asset(bpy.path.abspath(obj.isb.depth_manifest))
            mesh, material = create_surface_mesh(obj, field)
            _commit_mesh(obj, mesh, _rebuild_state(obj, mesh, applied_depth_parameters=depth_parameters(obj.isb)))
        except Exception as exc:
            _remove_unused([mesh], [material])
            log.logger().exception("Depth rebuild failed")
            _report_error(self, exc)
            return {"CANCELLED"}
        self.report({"INFO"}, "深度浮雕已重建")
        return {"FINISHED"}


CLASSES = (ISB_OT_import_depth, ISB_OT_rebuild_depth)
