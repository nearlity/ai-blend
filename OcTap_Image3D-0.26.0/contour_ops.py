"""One rebuild path for flat, depth and solid contour surfaces."""
import json
import bpy
from .error_reporting import report_error as _report_error
from bpy.props import BoolProperty, FloatProperty, StringProperty

from . import log
from .adapters.depth import read_depth_asset
from .adapters.materials import create_material
from .depth_ops import check_geometry, depth_parameters
from .geometry.contour import build_contour_surface, validate_contour
from .image_ops import _active, _commit_mesh, _rebuild_state, _remove_unused


def contour_parameters(p):
    return json.dumps({"depth": json.loads(depth_parameters(p)), "points": p.contour_points,
                       "thickness": p.contour_thickness, "resolution": p.contour_resolution}, sort_keys=True)


def create_contour_mesh(obj, points, thickness, field=None, aspect_policy=None):
    p = obj.isb
    if p.geometry_type != 'CONTOUR':
        from .licensing import require_active
        require_active()
    if p.source_image is None or not len(p.source_image.pixels):
        raise ValueError("源图片不可用")
    vertices, faces, uvs, indices, stats = build_contour_surface(
        points, p.image_width, p.image_height, height=p.height, field=field,
        strength=p.depth_strength, offset=p.depth_offset, invert=p.depth_invert,
        resolution=int(p.contour_resolution), aspect_policy=aspect_policy or p.depth_aspect_policy,
        jump_threshold=p.depth_jump_threshold, thickness=thickness)
    mesh = None
    materials = []
    try:
        materials.append(create_material(p.source_image, p.shader_mode, p.source_orientation))
        if thickness > 0:
            side = bpy.data.materials.new("ISB Side and Back")
            side["isb_owned_material"] = True
            materials.append(side)
            side.diffuse_color = (.18, .18, .18, 1)
            side.use_nodes = True
            shader = next(n for n in side.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
            shader.inputs["Base Color"].default_value = (.18, .18, .18, 1)
            shader.inputs["Roughness"].default_value = .7
        mesh = bpy.data.meshes.new("ISB Contour")
        mesh["isb_owned_mesh"] = True
        mesh.from_pydata(vertices, [], faces)
        layer = mesh.uv_layers.new(name="UVMap")
        for loop in mesh.loops:
            layer.data[loop.index].uv = uvs[loop.vertex_index]
        for material in materials:
            mesh.materials.append(material)
        for polygon, index in zip(mesh.polygons, indices):
            polygon.material_index = index
        mesh.update()
        mesh["isb_contour_stats"] = json.dumps(stats)
        return mesh, materials
    except Exception:
        _remove_unused([mesh], materials)
        raise


def apply_contour(obj, points, thickness, discard_edits=False):
    check_geometry(obj, discard_edits)
    points = validate_contour(points)
    field = read_depth_asset(bpy.path.abspath(obj.isb.depth_manifest))[0] if obj.isb.has_depth else None
    mesh = None
    materials = []
    try:
        mesh, materials = create_contour_mesh(obj, points, thickness, field)
        encoded = json.dumps(points)
        parameters = json.loads(contour_parameters(obj.isb))
        parameters.update(points=encoded, thickness=thickness)
        _commit_mesh(obj, mesh, _rebuild_state(obj, mesh, geometry_type="CONTOUR",
            contour_points=encoded, contour_thickness=thickness,
            applied_contour_parameters=json.dumps(parameters, sort_keys=True),
            applied_depth_parameters=depth_parameters(obj.isb)))
    except Exception:
        _remove_unused([mesh], materials)
        raise


class ISB_OT_apply_contour(bpy.types.Operator):
    bl_idname = "isb.apply_contour"
    bl_label = "应用轮廓"
    bl_options = {"REGISTER", "UNDO"}
    points_json: StringProperty(name="UV 点", default="[]")
    thickness: FloatProperty(name="背板最低间隔", default=0, min=0, max=100000)
    discard_edits: BoolProperty(name="放弃网格和 UV 编辑", default=False)

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT" and _active(context) is not None

    def execute(self, context):
        try:
            if len(self.points_json) > 32768:
                raise ValueError("轮廓数据超过预算")
            apply_contour(_active(context), json.loads(self.points_json), self.thickness, self.discard_edits)
        except Exception as exc:
            log.logger().exception("Contour build failed")
            _report_error(self, exc)
            return {"CANCELLED"}
        self.report({"INFO"}, "轮廓已应用")
        return {"FINISHED"}


class ISB_OT_rebuild_contour(bpy.types.Operator):
    bl_idname = "isb.rebuild_contour"
    bl_label = "重建轮廓与厚度"
    bl_options = {"REGISTER", "UNDO"}
    discard_edits: BoolProperty(name="放弃网格和 UV 编辑", default=False)

    @classmethod
    def poll(cls, context):
        obj = _active(context)
        return context.mode == "OBJECT" and obj is not None and obj.isb.geometry_type == "CONTOUR"

    def execute(self, context):
        obj = _active(context)
        try:
            apply_contour(obj, json.loads(obj.isb.contour_points), obj.isb.contour_thickness, self.discard_edits)
        except Exception as exc:
            log.logger().exception("Contour rebuild failed")
            _report_error(self, exc)
            return {"CANCELLED"}
        return {"FINISHED"}


CLASSES = (ISB_OT_apply_contour, ISB_OT_rebuild_contour)
