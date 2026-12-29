"""Build our own portable geometry-node shape modifier from a fixed mesh schema.

Schema 1 (0.10–0.13) keeps absolute thickness/inflate and is still recognized
for existing files. Schema 2 (0.14+) is size-relative: thickness scales with
the cutout's longest side, inflation with each island's radius, AI relief is
stored in object units, and adds depth split, depth floor, mirror direction
and smooth shading. Node schema 3 uses the same mesh attributes, adding an
optional object-space cap on front relief plus inflation. Schemas 4/5 retain
their saved signed-detail/observed-center behavior. New symmetric shapes use
schema 6: a fixed mirror plane, positive bounded detail and tighter seam welds.
Schema 7 adds bounded signed detail on a fixed mirror plane; schema 8 retains
the prototype surface shell. Schema 9 keeps editable surface-trend correction
with the released filled back, so L completion does not create a thin shell.
Old groups are never replaced until a user explicitly edits a new control.
"""
import hashlib
import json
import math

import bpy

SCHEMA_VERSION = 3
GROUP_NAMES = {1: "ISB Shape v1", 2: "ISB Shape v2", 3: "ISB Shape v3", 4: "ISB Shape v4", 5: "ISB Shape v5", 6: "ISB Shape v6", 7: "ISB Shape v7", 8: "ISB Shape v8", 9: "ISB Shape v9", 10: "ISB Shape v10"}
GROUP_NAME = GROUP_NAMES[SCHEMA_VERSION]
MODIFIER_NAME = "ISB Shape"
OWNER = "image-scene-builder-shape"
MODES = {"FLAT": 0, "SOLID": 1, "SYMMETRIC": 2}
INPUTS_V1 = {
    "mode": ("Mode", "NodeSocketInt", 1, 0, 2),
    "thickness": ("Thickness", "NodeSocketFloat", .1, 0., 100000.),
    "inflate": ("Inflate", "NodeSocketFloat", 0., 0., 100000.),
    "depth_strength": ("Depth Strength", "NodeSocketFloat", 0., 0., 100000.),
    "depth_offset": ("Depth Offset", "NodeSocketFloat", 0., -100000., 100000.),
}
INPUTS_V2 = {
    "mode": ("Mode", "NodeSocketInt", 1, 0, 2),
    "thickness": ("Thickness", "NodeSocketFloat", .06, 0., 100.),
    "inflate": ("Inflate", "NodeSocketFloat", 0., 0., 100.),
    "depth_strength": ("Depth Strength", "NodeSocketFloat", 0., 0., 100.),
    "depth_split": ("Depth Split", "NodeSocketFloat", .1, 0., 100.),
    "depth_floor": ("Depth Floor", "NodeSocketFloat", 0., 0., 1.),
    "mirror_direction": ("Mirror Direction", "NodeSocketVector", (0., 0., 1.), -1., 1.),
    "mirror_offset": ("Mirror Offset", "NodeSocketFloat", 0., -10., 10.),
    "smooth": ("Smooth", "NodeSocketBool", True, None, None),
}
INPUTS_V3 = dict(INPUTS_V2, depth_limit=("Depth Limit", "NodeSocketFloat", 0., 0., 100000.))
INPUTS_SURFACE = dict(INPUTS_V3, surface_tilt=("Surface Tilt", "NodeSocketFloat", .35, 0., 1.))
INPUTS_BY_SCHEMA = {1: INPUTS_V1, 2: INPUTS_V2, 3: INPUTS_V3, 4: INPUTS_V3, 5: INPUTS_V3, 6: INPUTS_V3, 7: INPUTS_V3, 8: INPUTS_SURFACE, 9: INPUTS_SURFACE, 10: INPUTS_SURFACE}
INPUTS = INPUTS_V1  # Backwards-compatible name used by older probes.
ATTRIBUTES_V1 = {
    "isb_part": ("INT", "POINT"), "isb_boundary": ("BOOLEAN", "POINT"),
    "isb_balloon": ("FLOAT", "POINT"), "isb_depth": ("FLOAT", "POINT"),
    "isb_surface": ("INT", "FACE"),
}
ATTRIBUTES_V2 = dict(ATTRIBUTES_V1, isb_depth_base=("FLOAT", "POINT"), isb_depth_ratio=("FLOAT", "POINT"))
ATTRIBUTES_BY_SCHEMA = {1: ATTRIBUTES_V1, 2: ATTRIBUTES_V2}
ATTRIBUTES = ATTRIBUTES_V1
DESCRIPTIONS_V2 = {
    "Mode": "0 平面 / 1 加厚 / 2 对称",
    "Thickness": "相对形状尺寸",
    "Inflate": "1 = 半圆截面",
    "Depth Strength": "1 = 估计的真实比例",
    "Surface Tilt": "表面倾斜校正；0保留原深度，1去除可信主趋势；不放大局部起伏",
    "Depth Split": "在深度断层处断开，0 关闭",
    "Depth Floor": "压平远处深度，0 关闭",
    "Mirror Direction": "对称镜像方向",
    "Mirror Offset": "镜像面偏移",
    "Smooth": "平滑着色",
    "Depth Limit": "深度与鼓起的局部高度上限；0 关闭，随对象缩放",
}


def _signature(group):
    """Detect functional edits without treating user node layout as corruption."""
    nodes = []
    for node in sorted(group.nodes, key=lambda item: item.name):
        data = [node.name, node.bl_idname]
        # 5.2 converted the Merge node's enum into an unlinked menu socket.
        # Canonicalize only that exact conversion so 4.5 saved signatures stay
        # valid, while changed modes or user links still invalidate ownership.
        merge_mode = (node.inputs.get("Mode") if node.bl_idname == "GeometryNodeMergeByDistance"
                      and not hasattr(node, "mode") else None)
        migrated_merge = merge_mode is not None and not merge_mode.is_linked
        for field in ("operation", "data_type", "input_type", "domain", "mode", "mute", "use_clamp"):
            if hasattr(node, field):
                data.append((field, getattr(node, field)))
            elif field == "mode" and migrated_merge:
                data.append((field, str(merge_mode.default_value).upper()))
        values = []
        sockets = [socket for socket in node.inputs if not (migrated_merge and socket == merge_mode)]
        for index, socket in enumerate(sockets):
            if hasattr(socket, "default_value") and not socket.is_linked:
                value = socket.default_value
                if not isinstance(value, (str, bool, int, float)):
                    try:
                        value = list(value)
                    except TypeError:
                        value = str(value)
                values.append((index, value))
        nodes.append((data, values))
    links = sorted((link.from_node.name, link.from_socket.identifier,
                    link.to_node.name, link.to_socket.identifier) for link in group.links)
    interface = [(item.name, item.in_out, item.socket_type, item.identifier)
                 for item in group.interface.items_tree if item.item_type == "SOCKET"]
    return hashlib.sha256(json.dumps([nodes, links, interface], sort_keys=True,
                                    allow_nan=False).encode()).hexdigest()


def group_schema(group):
    """Return the schema for an unmodified owned group, otherwise None."""
    if group is None or group.bl_idname != "GeometryNodeTree":
        return None
    schema = group.get("isb_schema")
    if group.get("isb_owner") != OWNER or schema not in INPUTS_BY_SCHEMA:
        return None
    try:
        return schema if group.get("isb_signature") == _signature(group) else None
    except (TypeError, ValueError, ReferenceError):
        return None


def is_shape_group(group):
    return group_schema(group) is not None


def _set_merge_all(node):
    if hasattr(node, "mode"):
        node.mode = "ALL"
    else:
        node.inputs["Mode"].default_value = "All"


class _Builder:
    def __init__(self, group):
        self.nodes, self.links = group.nodes, group.links

    def new(self, kind, name):
        node = self.nodes.new(kind)
        node.name = name
        node.label = name
        return node

    def link(self, source, target):
        self.links.new(source, target)

    def _set(self, socket, value):
        if isinstance(value, (int, float)):
            socket.default_value = value
        else:
            self.link(value, socket)

    def math(self, name, operation, a, b=None):
        node = self.new("ShaderNodeMath", name)
        node.operation = operation
        for index, value in enumerate((a, b)):
            if value is not None:
                self._set(node.inputs[index], value)
        return node.outputs[0]

    def switch(self, name, condition, false, true, kind="FLOAT"):
        node = self.new("GeometryNodeSwitch", name)
        node.input_type = kind
        self.link(condition, node.inputs["Switch"])
        for socket, value in (("False", false), ("True", true)):
            if isinstance(value, (int, float)):
                node.inputs[socket].default_value = value
            elif isinstance(value, tuple):
                node.inputs[socket].default_value = value
            else:
                self.link(value, node.inputs[socket])
        return node.outputs["Output"]

    def vector(self, name, operation, a, b=None, scale=None):
        node = self.new("ShaderNodeVectorMath", name)
        node.operation = operation
        self.link(a, node.inputs[0])
        if b is not None:
            self.link(b, node.inputs[1])
        if scale is not None:
            self._set(node.inputs["Scale"], scale)
        return node.outputs["Value" if operation in {"DOT_PRODUCT", "DISTANCE", "LENGTH"} else "Vector"]


def _build_group_v1():
    group = bpy.data.node_groups.new(GROUP_NAMES[1], "GeometryNodeTree")
    try:
        group.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
        group.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
        for name, kind, default, minimum, maximum in INPUTS_V1.values():
            socket = group.interface.new_socket(name=name, in_out="INPUT", socket_type=kind)
            socket.default_value, socket.min_value, socket.max_value = default, minimum, maximum
            if name == "Thickness":
                socket.subtype = "DISTANCE"
            socket.description = {"Mode": "0 平面 / 1 加厚 / 2 对称", "Thickness": "背板与最低前表面的间隔",
                "Inflate": "每个区域独立归一的鼓起高度", "Depth Strength": "相对深度强度",
                "Depth Offset": "在乘以深度强度前减去的相对深度"}[name]
        nodes, links = group.nodes, group.links
        def new(kind, name):
            node = nodes.new(kind)
            node.name = name
            node.label = name
            return node
        def link(source, target):
            links.new(source, target)
        def math_node(name, operation, a, b=None):
            node = new("ShaderNodeMath", name)
            node.operation = operation
            for index, value in enumerate((a, b)):
                if value is None:
                    continue
                if isinstance(value, (int, float)):
                    node.inputs[index].default_value = value
                else:
                    link(value, node.inputs[index])
            return node.outputs[0]
        def switch(name, condition, false, true):
            node = new("GeometryNodeSwitch", name)
            node.input_type = "FLOAT"
            link(condition, node.inputs["Switch"])
            for socket, value in (("False", false), ("True", true)):
                if isinstance(value, (int, float)):
                    node.inputs[socket].default_value = value
                else:
                    link(value, node.inputs[socket])
            return node.outputs["Output"]
        input_node = new("NodeGroupInput", "Shape Inputs")
        output_node = new("NodeGroupOutput", "Shape Output")
        attributes = {}
        for name, (kind, _) in ATTRIBUTES_V1.items():
            node = new("GeometryNodeInputNamedAttribute", name)
            node.data_type = kind
            node.inputs["Name"].default_value = name
            attributes[name] = node.outputs["Attribute"]
        inputs = input_node.outputs
        is_back = math_node("Back Points", "GREATER_THAN", attributes["isb_part"], .5)
        is_front = math_node("Front Points", "LESS_THAN", attributes["isb_part"], .5)
        flat = math_node("Flat Mode", "LESS_THAN", inputs["Mode"], .5)
        symmetric = math_node("Symmetric Mode", "GREATER_THAN", inputs["Mode"], 1.5)
        depth = math_node("Depth Offset", "SUBTRACT", attributes["isb_depth"], inputs["Depth Offset"])
        depth = math_node("Depth Strength", "MULTIPLY", depth, inputs["Depth Strength"])
        balloon = math_node("Balloon Inflate", "MULTIPLY", attributes["isb_balloon"], inputs["Inflate"])
        front_z = math_node("Front Height", "ADD", depth, balloon)
        statistics = new("GeometryNodeAttributeStatistic", "Minimum Front Height")
        statistics.data_type, statistics.domain = "FLOAT", "POINT"
        link(inputs["Geometry"], statistics.inputs["Geometry"])
        link(is_front, statistics.inputs["Selection"])
        link(front_z, statistics.inputs["Attribute"])
        back_z = math_node("Back Thickness", "SUBTRACT", statistics.outputs["Min"], inputs["Thickness"])
        solid_z = switch("Solid Front Back", is_back, front_z, back_z)
        mirrored_z = switch("Mirror Front Back", is_back, front_z, math_node("Mirrored Height", "MULTIPLY", front_z, -1))
        # Every symmetric boundary pair shares exactly z=0, including AI depth
        # with non-zero edge samples. Their x/y are identical in the base mesh.
        mirrored_z = switch("Pin Symmetric Boundary", attributes["isb_boundary"], mirrored_z, 0.)
        z = switch("Solid Or Symmetric", symmetric, solid_z, mirrored_z)
        position = new("GeometryNodeInputPosition", "Input Position")
        separate = new("ShaderNodeSeparateXYZ", "Separate Position")
        combine = new("ShaderNodeCombineXYZ", "Shape Position")
        link(position.outputs["Position"], separate.inputs[0])
        link(separate.outputs["X"], combine.inputs["X"])
        link(separate.outputs["Y"], combine.inputs["Y"])
        link(z, combine.inputs["Z"])
        set_position = new("GeometryNodeSetPosition", "Place Shape Points")
        link(inputs["Geometry"], set_position.inputs["Geometry"])
        link(combine.outputs["Vector"], set_position.inputs["Position"])
        not_front = math_node("Back Or Side Faces", "GREATER_THAN", attributes["isb_surface"], .5)
        side = math_node("Side Faces", "GREATER_THAN", attributes["isb_surface"], 1.5)
        remove_flat = math_node("Remove Flat Back And Side", "MULTIPLY", flat, not_front)
        remove_symmetric = math_node("Remove Symmetric Side", "MULTIPLY", symmetric, side)
        remove = math_node("Faces To Remove", "MAXIMUM", remove_flat, remove_symmetric)
        delete = new("GeometryNodeDeleteGeometry", "Remove Unused Faces")
        delete.domain, delete.mode = "FACE", "ALL"
        link(set_position.outputs["Geometry"], delete.inputs["Geometry"])
        link(remove, delete.inputs["Selection"])
        merge = new("GeometryNodeMergeByDistance", "Join Symmetric Boundary")
        _set_merge_all(merge)
        # Blender's float-space merge search misses coincident pairs when the
        # radius is far below coordinate precision. Scale the tolerance with
        # the base XY extent so tiny and large objects behave alike.
        bounds = new("GeometryNodeBoundBox", "Base Bounds")
        link(inputs["Geometry"], bounds.inputs["Geometry"])
        diagonal = new("ShaderNodeVectorMath", "Base Diagonal")
        diagonal.operation = "DISTANCE"
        link(bounds.outputs["Min"], diagonal.inputs[0])
        link(bounds.outputs["Max"], diagonal.inputs[1])
        link(math_node("Relative Merge Tolerance", "MULTIPLY", diagonal.outputs["Value"], 1e-6), merge.inputs["Distance"])
        link(delete.outputs["Geometry"], merge.inputs["Geometry"])
        link(math_node("Boundary Merge Selection", "MULTIPLY", symmetric, attributes["isb_boundary"]), merge.inputs["Selection"])
        link(merge.outputs["Geometry"], output_node.inputs["Geometry"])
        for index, node in enumerate(nodes):
            node.location = ((index % 7) * 200, -(index // 7) * 180)
        group["isb_owner"], group["isb_schema"] = OWNER, 1
        group["isb_signature"] = _signature(group)
        return group
    except Exception:
        bpy.data.node_groups.remove(group)
        raise


def _build_group_v2(schema=2):
    group = bpy.data.node_groups.new(GROUP_NAMES[schema], "GeometryNodeTree")
    try:
        group.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
        group.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
        for name, kind, default, minimum, maximum in INPUTS_BY_SCHEMA[schema].values():
            socket = group.interface.new_socket(name=name, in_out="INPUT", socket_type=kind)
            socket.default_value = default
            if minimum is not None:
                socket.min_value, socket.max_value = minimum, maximum
            if name == "Mirror Direction":
                socket.subtype = "DIRECTION"
            elif name == "Depth Floor":
                socket.subtype = "FACTOR"
            elif name == "Depth Limit":
                socket.subtype = "DISTANCE"
            socket.description = DESCRIPTIONS_V2[name]
        b = _Builder(group)
        input_node = b.new("NodeGroupInput", "Shape Inputs")
        output_node = b.new("NodeGroupOutput", "Shape Output")
        attributes = {}
        for name, (kind, _) in ATTRIBUTES_V2.items():
            node = b.new("GeometryNodeInputNamedAttribute", name)
            node.data_type = kind
            node.inputs["Name"].default_value = name
            attributes[name] = node.outputs["Attribute"]
        inputs = input_node.outputs
        geometry = inputs["Geometry"]
        if schema in (8, 9, 10):
            trend = b.new("GeometryNodeInputNamedAttribute", "isb_surface_trend")
            trend.data_type = "FLOAT"
            trend.inputs["Name"].default_value = "isb_surface_trend"
            attributes["isb_depth"] = b.math("Correct Surface Tilt", "SUBTRACT", attributes["isb_depth"],
                b.math("Surface Trend Amount", "MULTIPLY", trend.outputs["Attribute"], inputs["Surface Tilt"]))
        is_back = b.math("Back Points", "GREATER_THAN", attributes["isb_part"], .5)
        is_front = b.math("Front Points", "LESS_THAN", attributes["isb_part"], .5)
        flat = b.math("Flat Mode", "LESS_THAN", inputs["Mode"], .5)
        symmetric = b.math("Symmetric Mode", "GREATER_THAN", inputs["Mode"], 1.5)
        # Characteristic size: the longest XY side of the flat base cutout.
        bounds = b.new("GeometryNodeBoundBox", "Base Bounds")
        b.link(geometry, bounds.inputs["Geometry"])
        extent = b.vector("Base Extent", "SUBTRACT", bounds.outputs["Max"], bounds.outputs["Min"])
        extent_xyz = b.new("ShaderNodeSeparateXYZ", "Separate Extent")
        b.link(extent, extent_xyz.inputs[0])
        size = b.math("Shape Size", "MAXIMUM", extent_xyz.outputs["X"], extent_xyz.outputs["Y"])
        # Relief is stored in object units; the floor flattens the far part.
        maximum = b.new("GeometryNodeAttributeStatistic", "Maximum Relief")
        maximum.data_type, maximum.domain = "FLOAT", "POINT"
        b.link(geometry, maximum.inputs["Geometry"])
        b.link(is_front, maximum.inputs["Selection"])
        b.link(attributes["isb_depth"], maximum.inputs["Attribute"])
        floor = b.math("Relief Floor", "MULTIPLY", maximum.outputs["Max"], inputs["Depth Floor"])
        relief = b.math("Floored Relief", "MAXIMUM", attributes["isb_depth"], floor)
        base = b.math("Floored Seam Relief", "MAXIMUM", attributes["isb_depth_base"], floor)
        solid_depth = b.math("Solid Depth", "MULTIPLY", relief, inputs["Depth Strength"])
        residual = b.math("Relief Minus Seam", "SUBTRACT", relief, base)
        # Preserve saved 4/5 semantics. New adaptive shapes use signed local
        # detail; schema 6 and other legacy shapes keep positive-only detail.
        seam_relative = residual if schema in (4, 5, 7) else b.math("Relief Above Seam", "MAXIMUM", residual, 0.)
        if schema == 7:
            # Signed local detail must not be clipped by the absolute zero
            # floor. Preserve that floor only when deliberately enabled.
            direct = b.math("Signed Local Relief", "SUBTRACT", attributes["isb_depth"], attributes["isb_depth_base"])
            seam_relative = b.switch("Optional Detail Floor", b.math("Floor Enabled", "GREATER_THAN", inputs["Depth Floor"], 0.), direct, residual)
        symmetric_depth = b.math("Symmetric Depth", "MULTIPLY", seam_relative, inputs["Depth Strength"])
        balloon = b.math("Balloon Inflate", "MULTIPLY", attributes["isb_balloon"], inputs["Inflate"])
        front_solid = b.math("Solid Front Height", "ADD", solid_depth, balloon)
        combined = b.math("Symmetric Front Height", "ADD", symmetric_depth, balloon)
        if schema >= 4:
            # Retain a small local core under extreme depth/F edits.
            minimum = b.math("Local Minimum Core", "MULTIPLY", balloon, .1)
            combined = b.math("Keep Local Core", "MAXIMUM", combined, minimum)
        front_symmetric = b.switch("Pin Symmetric Boundary", attributes["isb_boundary"], combined, 0.)
        if schema >= 3:
            enabled = b.math("Depth Limit Enabled", "GREATER_THAN", inputs["Depth Limit"], 0.)
            front_solid = b.switch("Limit Solid Relief", enabled, front_solid,
                                  b.math("Capped Solid Relief", "MINIMUM", front_solid, inputs["Depth Limit"]))
            front_symmetric = b.switch("Limit Symmetric Relief", enabled, front_symmetric,
                                      b.math("Capped Symmetric Relief", "MINIMUM", front_symmetric, inputs["Depth Limit"]))
        statistics = b.new("GeometryNodeAttributeStatistic", "Minimum Front Height")
        statistics.data_type, statistics.domain = "FLOAT", "POINT"
        b.link(geometry, statistics.inputs["Geometry"])
        b.link(is_front, statistics.inputs["Selection"])
        b.link(front_solid, statistics.inputs["Attribute"])
        back_solid = b.math("Back Thickness", "SUBTRACT", statistics.outputs["Min"],
                            b.math("Relative Thickness", "MULTIPLY", inputs["Thickness"], size))
        if schema == 8:
            # A height field thickens locally into a shell. Using its global
            # minimum for every back vertex creates tall stretched curtains.
            back_solid = b.math("Surface Shell Back", "SUBTRACT", front_solid,
                b.math("Surface Shell Thickness", "MULTIPLY", inputs["Thickness"], size))
        elif schema == 10:
            # Retain a solid rock mass while carrying a restrained portion
            # of the measured relief into the back. Front points do not move.
            rise = b.math("Surface Rise", "SUBTRACT", front_solid, statistics.outputs["Min"])
            back_solid = b.math("Terrain Back Relief", "ADD", back_solid,
                b.math("Terrain Relief Fraction", "MULTIPLY", rise, .22))
        solid_z = b.switch("Solid Front Back", is_back, front_solid, back_solid)
        position = b.new("GeometryNodeInputPosition", "Input Position")
        separate = b.new("ShaderNodeSeparateXYZ", "Separate Position")
        b.link(position.outputs["Position"], separate.inputs[0])
        solid_position = b.new("ShaderNodeCombineXYZ", "Solid Position")
        symmetric_front = b.new("ShaderNodeCombineXYZ", "Symmetric Front Position")
        for combine, z in ((solid_position, solid_z), (symmetric_front, front_symmetric)):
            b.link(separate.outputs["X"], combine.inputs["X"])
            b.link(separate.outputs["Y"], combine.inputs["Y"])
            b.link(z, combine.inputs["Z"])
        # Reflect back points across the plane n·p = offset*size.
        direction = b.vector("Mirror Normal", "NORMALIZE", inputs["Mirror Direction"])
        distance = b.math("Mirror Plane Distance", "SUBTRACT",
                          b.vector("Mirror Dot", "DOT_PRODUCT", symmetric_front.outputs["Vector"], direction),
                          b.math("Mirror Plane Offset", "MULTIPLY", inputs["Mirror Offset"], size))
        reflected = b.vector("Reflected Back Position", "SUBTRACT", symmetric_front.outputs["Vector"],
                             b.vector("Mirror Displacement", "SCALE", direction,
                                      scale=b.math("Double Plane Distance", "MULTIPLY", distance, 2.)))
        symmetric_position = b.switch("Symmetric Front Back", is_back, symmetric_front.outputs["Vector"],
                                      reflected, "VECTOR")
        if schema == 5:
            # Saved schema-5 geometry keeps its observed low-frequency depth.
            # Both layers move by the same center, so the local shell radius
            # and shared boundary survive. Schema 1-4 keeps its saved plane.
            center = b.new("ShaderNodeCombineXYZ", "Local Depth Center")
            b.link(b.math("Center Depth Strength", "MULTIPLY", base, inputs["Depth Strength"]),
                   center.inputs["Z"])
            symmetric_position = b.vector("Offset Local Center", "ADD", symmetric_position,
                                          center.outputs["Vector"])
        target = b.switch("Solid Or Symmetric", symmetric, solid_position.outputs["Vector"],
                          symmetric_position, "VECTOR")
        set_position = b.new("GeometryNodeSetPosition", "Place Shape Points")
        b.link(geometry, set_position.inputs["Geometry"])
        b.link(target, set_position.inputs["Position"])
        normal_xyz = b.new("ShaderNodeSeparateXYZ", "Separate Mirror Normal")
        b.link(direction, normal_xyz.inputs[0])
        view_mirror = b.math("View Axis Mirror", "MULTIPLY",
                             b.math("Mirror Along View", "GREATER_THAN", normal_xyz.outputs["Z"], .9999),
                             b.math("Mirror Plane Centered", "LESS_THAN",
                                    b.math("Mirror Offset Size", "ABSOLUTE", inputs["Mirror Offset"]), 1e-6))
        # Depth split: an edge is torn when its relative camera-distance jump
        # exceeds the threshold; faces touching a torn edge are removed.
        edge = b.new("GeometryNodeInputMeshEdgeVertices", "Edge Vertices")
        samples = []
        for index, output in ((1, "Vertex Index 1"), (2, "Vertex Index 2")):
            node = b.new("GeometryNodeFieldAtIndex", "Edge Ratio " + str(index))
            node.domain, node.data_type = "POINT", "FLOAT"
            b.link(edge.outputs[output], node.inputs["Index"])
            b.link(attributes["isb_depth_ratio"], node.inputs["Value"])
            samples.append(node.outputs["Value"])
        jump = b.math("Relative Depth Jump", "DIVIDE",
                      b.math("Depth Ratio Difference", "ABSOLUTE", b.math("Depth Ratio Delta", "SUBTRACT", *samples)),
                      b.math("Nearer Ratio", "MAXIMUM", b.math("Nearer Edge Ratio", "MINIMUM", *samples), 1e-6))
        torn = b.math("Torn Edge", "MULTIPLY", b.math("Jump Above Split", "GREATER_THAN", jump, inputs["Depth Split"]),
                      b.math("Split Enabled", "GREATER_THAN", inputs["Depth Split"], 0.))
        on_edges = b.new("GeometryNodeFieldOnDomain", "Torn Edges On Faces")
        on_edges.domain, on_edges.data_type = "EDGE", "FLOAT"
        b.link(torn, on_edges.inputs["Value"])
        cap_faces = b.math("Front Or Back Faces", "LESS_THAN", attributes["isb_surface"], 1.5)
        # Faces on the outline are never torn: tearing there only frays the edge.
        on_outline = b.new("GeometryNodeFieldOnDomain", "Outline Points On Faces")
        on_outline.domain, on_outline.data_type = "POINT", "FLOAT"
        b.link(attributes["isb_boundary"], on_outline.inputs["Value"])
        interior_faces = b.math("Interior Faces", "LESS_THAN", on_outline.outputs["Value"], 1e-4)
        torn_faces = b.math("Torn Faces", "MULTIPLY", b.math("Touches Torn Edge", "GREATER_THAN",
                                                             on_edges.outputs["Value"], 1e-4),
                            b.math("Tearable Faces", "MULTIPLY", cap_faces, interior_faces))
        not_front = b.math("Back Or Side Faces", "GREATER_THAN", attributes["isb_surface"], .5)
        side = b.math("Side Faces", "GREATER_THAN", attributes["isb_surface"], 1.5)
        remove_flat = b.math("Remove Flat Back And Side", "MULTIPLY", flat, not_front)
        remove_symmetric = b.math("Remove Symmetric Side", "MULTIPLY", b.math("Symmetric Side", "MULTIPLY", symmetric, side), view_mirror)
        remove = b.math("Faces To Remove", "MAXIMUM", b.math("Mode Faces To Remove", "MAXIMUM", remove_flat, remove_symmetric), torn_faces)
        delete = b.new("GeometryNodeDeleteGeometry", "Remove Unused Faces")
        delete.domain, delete.mode = "FACE", "ALL"
        b.link(set_position.outputs["Geometry"], delete.inputs["Geometry"])
        b.link(remove, delete.inputs["Selection"])
        merge = b.new("GeometryNodeMergeByDistance", "Join Symmetric Boundary")
        _set_merge_all(merge)
        diagonal = b.vector("Base Diagonal", "DISTANCE", bounds.outputs["Min"], bounds.outputs["Max"])
        # Front/back seams already share exact XY coordinates. New symmetric
        # meshes must not weld nearby feather/leg contours across a real gap.
        b.link(b.math("Relative Merge Tolerance", "MULTIPLY", diagonal, 1e-7 if schema >= 6 else 1e-6), merge.inputs["Distance"])
        b.link(delete.outputs["Geometry"], merge.inputs["Geometry"])
        b.link(b.math("Boundary Merge Selection", "MULTIPLY", b.math("Symmetric Boundary", "MULTIPLY", symmetric,
                                                                      attributes["isb_boundary"]), view_mirror),
               merge.inputs["Selection"])
        smooth = b.new("GeometryNodeSetShadeSmooth", "Smooth Front And Back")
        smooth.domain = "FACE"
        b.link(merge.outputs["Geometry"], smooth.inputs["Geometry"])
        if schema == 7:
            # Weld paired front/back seam vertices through their existing side
            # edges, before deleting the collapsed walls. Unrelated face fans
            # that happen to share coordinates must remain independent.
            if hasattr(merge, "mode"):
                merge.mode = "CONNECTED"
            else:
                merge.inputs["Mode"].default_value = "Connected"
            b.link(set_position.outputs["Geometry"], merge.inputs["Geometry"])
            b.link(merge.outputs["Geometry"], delete.inputs["Geometry"])
            b.link(delete.outputs["Geometry"], smooth.inputs["Geometry"])
        b.link(cap_faces, smooth.inputs["Selection"])
        b.link(inputs["Smooth"], smooth.inputs["Shade Smooth"])
        b.link(smooth.outputs["Geometry"], output_node.inputs["Geometry"])
        for index, node in enumerate(group.nodes):
            node.location = ((index % 9) * 200, -(index // 9) * 180)
        group["isb_owner"], group["isb_schema"] = OWNER, schema
        group["isb_signature"] = _signature(group)
        return group
    except Exception:
        bpy.data.node_groups.remove(group)
        raise


def ensure_shape_group(schema=SCHEMA_VERSION):
    """Reuse unchanged owned groups; preserve user edits and all existing users."""
    if schema not in INPUTS_BY_SCHEMA:
        raise ValueError("未知形状节点版本")
    for group in bpy.data.node_groups:
        if group_schema(group) == schema:
            return group
    return _build_group_v2(schema) if schema >= 2 else _build_group_v1()


def shape_modifiers(obj):
    # Blender rebuilds Geometry Nodes modifier ID properties from interface
    # sockets during Undo/Redo and file load. Extra modifier tags can disappear;
    # the owned node group's identity, schema and functional signature persist.
    # Never identify an arbitrary user modifier by its display name alone.
    return [modifier for modifier in obj.modifiers if modifier.type == "NODES"
            and is_shape_group(modifier.node_group)]


def modifier_schema(modifier):
    return group_schema(modifier.node_group) if modifier is not None else None


def input_identifiers(modifier):
    schema = modifier_schema(modifier)
    if schema is None:
        return {}
    sockets = {item.name: item.identifier for item in modifier.node_group.interface.items_tree
               if item.item_type == "SOCKET" and item.in_out == "INPUT"}
    return {key: sockets[spec[0]] for key, spec in INPUTS_BY_SCHEMA[schema].items() if spec[0] in sockets}


def _rna_input_value(modifier, identifier):
    """Resolve Blender 5.2's input value without falling back on stale ID data."""
    inputs = getattr(getattr(modifier, "properties", None), "inputs", None)
    if inputs is None:
        return None
    value = getattr(inputs, identifier, None)
    if value is None or not hasattr(value, "value"):
        raise ValueError("形状节点输入缺失；请重新生成形状")
    return value


def shape_input_binding(modifier, key):
    """Return the RNA owner/property pair used by the shape parameter panel."""
    identifiers = input_identifiers(modifier)
    if key not in identifiers:
        raise ValueError("未知形状参数：" + key)
    identifier = identifiers[key]
    value = _rna_input_value(modifier, identifier)
    return (value, "value") if value is not None else (modifier, f'[{json.dumps(identifier)}]')


def _normalize(key, spec, value):
    name, kind, _, minimum, maximum = spec
    if key == "mode":
        value = MODES.get(value, value) if isinstance(value, str) else value
        if type(value) is not int or value not in MODES.values():
            raise ValueError("形状模式必须为 FLAT、SOLID 或 SYMMETRIC")
        return value
    if kind == "NodeSocketBool":
        if not isinstance(value, (bool, int)):
            raise ValueError("形状开关参数必须是布尔值")
        return bool(value)
    if kind == "NodeSocketVector":
        try:
            vector = [float(component) for component in value]
        except (TypeError, ValueError) as exc:
            raise ValueError("镜像方向必须是三维向量") from exc
        if len(vector) != 3 or not all(math.isfinite(component) for component in vector):
            raise ValueError("镜像方向必须是有限三维向量")
        length = math.sqrt(sum(component * component for component in vector))
        if length < 1e-6:
            raise ValueError("镜像方向不能为零向量")
        return [component / length for component in vector]
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
        raise ValueError("形状参数必须是有限数字")
    value = float(value)
    if not minimum <= value <= maximum:
        raise ValueError("形状参数超出范围：" + key)
    return value


def set_shape_inputs(modifier, **values):
    group = modifier.node_group
    schema = group_schema(group)
    if schema is None:
        raise ValueError("形状节点组已被修改或版本不匹配；请重新生成形状")
    table = INPUTS_BY_SCHEMA[schema]
    sockets = {item.name: item for item in group.interface.items_tree
               if item.item_type == "SOCKET" and item.in_out == "INPUT"}
    normalized = {}
    for key, value in values.items():
        if key not in table:
            raise ValueError("未知形状参数：" + key)
        normalized[sockets[table[key][0]].identifier] = _normalize(key, table[key], value)
    # Resolve every target before mutating, including the RNA-only 5.2 inputs.
    targets = [(identifier, _rna_input_value(modifier, identifier), value)
               for identifier, value in normalized.items()]
    for identifier, target, value in targets:
        if target is None:
            modifier[identifier] = value
        else:
            target.value = value
    modifier.id_data.update_tag(refresh={"OBJECT", "DATA", "TIME"})


def get_shape_input(modifier, key):
    identifiers = input_identifiers(modifier)
    if key not in identifiers:
        raise ValueError("未知形状参数：" + key)
    identifier = identifiers[key]
    target = _rna_input_value(modifier, identifier)
    value = modifier[identifier] if target is None else target.value
    return list(value) if key == "mirror_direction" else value


def mesh_schema(mesh):
    for schema in (2, 1):
        if all((attribute := mesh.attributes.get(name)) is not None and attribute.data_type == kind
               and attribute.domain == domain for name, (kind, domain) in ATTRIBUTES_BY_SCHEMA[schema].items()):
            return schema
    return None


def attach_shape_modifier(obj, mode="SOLID", *, node_schema=None, **values):
    """Attach or update the owned modifier; the mesh attributes choose the schema.

    Schema 1 meshes (older files and fixtures) keep absolute v1 semantics with
    the v1 defaults; schema 2 meshes use size-relative v2 inputs unless new
    creation explicitly selects a node schema (7 for signed cutouts, 10 for terrain).
    Reattaching an existing owned modifier preserves its saved schema.
    """
    if obj is None or obj.type != "MESH":
        raise ValueError("形状节点需要网格对象")
    schema = mesh_schema(obj.data)
    if schema is None:
        for name, (kind, domain) in ATTRIBUTES_V1.items():
            attribute = obj.data.attributes.get(name)
            if attribute is None or attribute.data_type != kind or attribute.domain != domain:
                raise ValueError("形状网格属性缺失或不匹配：" + name)
    modifiers = shape_modifiers(obj)
    if len(modifiers) > 1:
        raise ValueError("对象存在多个形状修改器，请先保留需要的一个")
    if node_schema is None and modifiers and modifier_schema(modifiers[0]) in (3, 4, 5, 6, 7, 8, 9, 10) and schema == 2:
        node_schema = modifier_schema(modifiers[0])
    if node_schema is not None:
        if node_schema not in INPUTS_BY_SCHEMA or (node_schema >= 3 and schema != 2) or (node_schema < 3 and node_schema != schema):
            raise ValueError("形状网格与节点版本不兼容")
        schema = node_schema
    table = INPUTS_BY_SCHEMA[schema]
    unknown = set(values) - set(table)
    if unknown:
        raise ValueError("未知形状参数：" + ", ".join(sorted(unknown)))
    settings = {key: spec[2] for key, spec in table.items() if key != "mode"}
    if schema == 1:
        settings.update(thickness=.1, inflate=0., depth_strength=0., depth_offset=0.)
    settings.update(values)
    new_modifier = not modifiers
    modifier = modifiers[0] if modifiers else obj.modifiers.new(MODIFIER_NAME, "NODES")
    previous_group = modifier.node_group
    try:
        modifier.node_group = ensure_shape_group(schema)
        # These legacy tags are informational; group identity recognizes us.
        # RNA-only modifiers no longer accept arbitrary custom properties.
        if getattr(getattr(modifier, "properties", None), "inputs", None) is None:
            modifier["isb_owner"], modifier["isb_schema"] = OWNER, schema
        set_shape_inputs(modifier, mode=mode, **settings)
        return modifier
    except Exception:
        if new_modifier:
            obj.modifiers.remove(modifier)
        else:
            modifier.node_group = previous_group
        raise


def set_shape_depth_limit(obj, value):
    """Explicitly enable the new input for one v2 object, retaining all inputs.

    No mesh edits or shared node-group mutations occur. Undo can therefore
    restore the previous group and its exact parameters as a single UI edit.
    """
    if obj is None or obj.library or obj.override_library:
        raise ValueError("请选本地剪出形状")
    modifiers = shape_modifiers(obj)
    if len(modifiers) != 1 or modifier_schema(modifiers[0]) not in (2, 3, 4, 5, 6, 7, 8, 9, 10):
        raise ValueError("此形状不支持深度限制，请重新剪出")
    value = _normalize("depth_limit", INPUTS_V3["depth_limit"], value)
    modifier = modifiers[0]
    if modifier_schema(modifier) in (3, 4, 5, 6, 7, 8, 9, 10):
        set_shape_inputs(modifier, depth_limit=value)
        return
    previous_group = modifier.node_group
    previous_values = {key: get_shape_input(modifier, key) for key in INPUTS_V2}
    try:
        modifier.node_group = ensure_shape_group(3)
        set_shape_inputs(modifier, **previous_values, depth_limit=value)
    except Exception:
        modifier.node_group = previous_group
        set_shape_inputs(modifier, **previous_values)
        raise
