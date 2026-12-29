"""Read-only identity of the geometry/appearance in an automatic reference FBX.

The caller separately includes rest-skeleton and mapping identities. This small
adapter supports ordinary meshes with one Armature modifier and common material
nodes. Shape keys, other modifiers, shader groups, dynamic images and unsupported
data return a fresh ``uncacheable:...`` identity. Their compatibility GLB still
exports, but is deliberately never reused. No evaluated meshes or source writes
are needed, and this is not an FBX serializer.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import uuid

import numpy as np


VERSION = 'reference-appearance-1'
_NODES = {
    'ShaderNodeBsdfPrincipled', 'ShaderNodeOutputMaterial', 'ShaderNodeTexImage',
    'ShaderNodeNormalMap', 'ShaderNodeUVMap', 'ShaderNodeMapping',
    'ShaderNodeTexCoord', 'ShaderNodeSeparateColor', 'ShaderNodeCombineColor',
    'ShaderNodeSeparateXYZ', 'ShaderNodeCombineXYZ', 'ShaderNodeMix',
    'ShaderNodeMixRGB', 'ShaderNodeMath', 'ShaderNodeVectorMath',
    'ShaderNodeMapRange', 'ShaderNodeHueSaturation', 'ShaderNodeGamma',
    'ShaderNodeRGB', 'ShaderNodeValue', 'ShaderNodeInvert',
    'ShaderNodeBrightContrast', 'NodeReroute',
}
_LAYOUT = {'name', 'label', 'location', 'dimensions', 'width', 'width_hidden',
           'height', 'select', 'show_options', 'show_preview', 'show_texture',
           'hide', 'color', 'use_custom_color', 'warning_propagation'}
_ATTRIBUTES = {
    'FLOAT': ('value', 1, '<f8'), 'INT': ('value', 1, '<i8'),
    'BOOLEAN': ('value', 1, 'u1'), 'FLOAT_VECTOR': ('vector', 3, '<f8'),
    'FLOAT2': ('vector', 2, '<f8'), 'FLOAT_COLOR': ('color', 4, '<f8'),
    'BYTE_COLOR': ('color', 4, '<f8'), 'INT8': ('value', 1, 'i1'),
    'INT32_2D': ('value', 2, '<i4'),
    'INT16_2D': ('value', 2, '<i4'),
}


class _Unsupported(ValueError):
    pass


def _plain(value):
    if isinstance(value, (str, bool, int, float)) or value is None:
        return value
    if isinstance(value, set):
        return sorted(value)
    return [_plain(item) for item in value]


def _scalars(value, skip=()):
    """Serialize writable scalar RNA settings; IDs are handled explicitly."""
    return {prop.identifier: _plain(getattr(value, prop.identifier))
            for prop in value.bl_rna.properties
            if not prop.is_readonly and prop.identifier not in skip
            and prop.type in {'BOOLEAN', 'INT', 'FLOAT', 'STRING', 'ENUM'}}


class _Digest:
    def __init__(self):
        self.hash = hashlib.sha256()

    def add(self, value):
        raw = json.dumps(value, sort_keys=True, ensure_ascii=False,
                         separators=(',', ':'), allow_nan=False).encode('utf-8')
        self.hash.update(len(raw).to_bytes(8, 'little'))
        self.hash.update(raw)

    def array(self, collection, field, width, dtype='<f8'):
        values = np.empty(len(collection)*width, dtype=dtype)
        collection.foreach_get(field, values)
        raw = values.tobytes()
        self.add([field, len(collection), width, dtype, hashlib.sha256(raw).hexdigest()])

    def image(self, image):
        import bpy
        if image is None:
            self.add(None)
            return
        if image.source != 'FILE' or image.is_dirty or getattr(image, 'animation_data', None):
            raise _Unsupported('dynamic-image')
        self.add([image.name, image.filepath, image.source, image.alpha_mode,
                  image.colorspace_settings.name])
        packed = list(image.packed_files)
        if packed:
            self.add([hashlib.sha256(item.packed_file.data).hexdigest() for item in packed])
        elif image.packed_file:
            self.add(hashlib.sha256(image.packed_file.data).hexdigest())
        else:
            path = Path(bpy.path.abspath(image.filepath, library=image.library))
            if not path.is_file():
                raise _Unsupported('missing-image')
            with path.open('rb') as stream:
                self.add(hashlib.file_digest(stream, 'sha256').hexdigest())

    def material(self, material):
        if material is None:
            self.add(None)
            return
        if material.animation_data:
            raise _Unsupported('animated-material')
        self.add([material.name, _scalars(material)])
        tree = material.node_tree if material.use_nodes else None
        if tree is None:
            return
        if tree.animation_data:
            raise _Unsupported('animated-shader')
        for node in sorted(tree.nodes, key=lambda node: node.name):
            if node.bl_idname not in _NODES:
                raise _Unsupported('shader-node')
            if getattr(node, 'object', None) is not None:
                raise _Unsupported('shader-object')
            self.add([node.name, node.bl_idname, _scalars(node, _LAYOUT)])
            for sockets in (node.inputs, node.outputs):
                self.add([[socket.identifier, _plain(socket.default_value)
                           if hasattr(socket, 'default_value') else None]
                          for socket in sockets])
            if node.bl_idname == 'ShaderNodeTexImage':
                self.image(node.image)
                self.add(_scalars(node.image_user))
        self.add(sorted((link.from_node.name, link.from_socket.identifier,
                         link.to_node.name, link.to_socket.identifier, link.is_muted)
                        for link in tree.links))

    def mesh(self, obj, armature):
        mesh = obj.data
        if obj.mode != 'OBJECT' or mesh.shape_keys or obj.animation_data or mesh.animation_data:
            raise _Unsupported('dynamic-mesh')
        modifiers = list(obj.modifiers)
        if (len(modifiers) > 1 or any(mod.type != 'ARMATURE' or mod.object != armature
                                      for mod in modifiers) or obj.constraints):
            raise _Unsupported('modifier-or-constraint')
        self.add([obj.name, mesh.name, _plain(obj.matrix_world), _plain(obj.matrix_parent_inverse),
                  obj.parent_type, obj.parent_bone, _scalars(mesh),
                  [_scalars(mod) for mod in modifiers]])
        self.array(mesh.vertices, 'co', 3)
        self.array(mesh.edges, 'vertices', 2, '<i4')
        self.array(mesh.loops, 'vertex_index', 1, '<i4')
        for field in ('loop_start', 'loop_total', 'material_index', 'use_smooth'):
            self.array(mesh.polygons, field, 1, '<i4')
        self.add([(group.name, group.index) for group in obj.vertex_groups])
        self.add([[(group.group, group.weight) for group in vertex.groups]
                  for vertex in mesh.vertices])
        for attribute in sorted(mesh.attributes, key=lambda item: item.name):
            spec = _ATTRIBUTES.get(attribute.data_type)
            if spec is None:
                raise _Unsupported('mesh-attribute-'+attribute.data_type)
            self.add([attribute.name, attribute.domain, attribute.data_type])
            self.array(attribute.data, *spec)
        self.add([mesh.uv_layers.active_index,
                  [(layer.name, layer.active_render) for layer in mesh.uv_layers],
                  mesh.color_attributes.active_color_name,
                  mesh.color_attributes.default_color_name,
                  mesh.has_custom_normals])
        if mesh.has_custom_normals:
            self.array(mesh.corner_normals, 'vector', 3)
        for slot in obj.material_slots:
            self.add(slot.link)
            self.material(slot.material)


def fingerprint(context, armature):
    """Stable SHA-256 for supported references; fresh identity otherwise.

    A nonce is a correctness fallback, not a failure to export. Blender/exporter
    version and scene units are included so caches cannot cross changed export
    semantics. The caller may display/record the ``uncacheable`` prefix.
    """
    import bpy
    try:
        if armature.type != 'ARMATURE' or armature.mode == 'EDIT' or armature.constraints:
            raise _Unsupported('armature-state')
        digest = _Digest()
        digest.add([VERSION, bpy.app.version, _scalars(context.scene.unit_settings),
                    _plain(armature.matrix_world),
                    [(bone.name, bone.use_deform) for bone in armature.data.bones]])
        for obj in sorted(context.scene.objects, key=lambda obj: obj.name):
            if obj.type == 'MESH' and (obj.parent == armature or any(
                    mod.type == 'ARMATURE' and mod.object == armature for mod in obj.modifiers)):
                digest.mesh(obj, armature)
        return digest.hash.hexdigest()
    except (AttributeError, TypeError, ValueError, OSError, RuntimeError) as exc:
        reason = str(exc) if isinstance(exc, _Unsupported) else 'unsupported-data'
        return f'uncacheable:{reason}:{uuid.uuid4().hex}'
