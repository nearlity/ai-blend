"""Creation and edit detection for plugin-owned image planes."""

import hashlib
import struct

import bpy

from ..geometry.plane import plane_geometry


def mesh_signature(mesh):
    """Batch RNA reads while retaining the exact pre-0.22 byte stream.

    Existing saved signatures remain comparable; mixed triangles, n-gons,
    material indices, UV layer order/names and float32 rounding are unchanged.
    The scalar path also supports lightweight adapters without foreach_get.
    """
    if not all(hasattr(items, 'foreach_get') for items in
               (mesh.vertices, mesh.edges, mesh.polygons, getattr(mesh, 'loops', ()))):
        return _legacy_mesh_signature(mesh)
    import numpy as np

    digest = hashlib.sha256()
    counts = (len(mesh.vertices), len(mesh.edges), len(mesh.polygons))
    digest.update(struct.pack('<III', *counts))
    vertices = np.empty(counts[0] * 3, dtype='<f4')
    mesh.vertices.foreach_get('co', vertices)
    digest.update(vertices)
    edges = np.empty(counts[1] * 2, dtype='<i4')
    mesh.edges.foreach_get('vertices', edges)
    digest.update(edges)
    totals = np.empty(counts[2], dtype=np.int32)
    starts = np.empty(counts[2], dtype=np.int32)
    materials = np.empty(counts[2], dtype=np.int32)
    mesh.polygons.foreach_get('loop_total', totals)
    mesh.polygons.foreach_get('loop_start', starts)
    mesh.polygons.foreach_get('material_index', materials)
    if (int(totals.sum()) != len(mesh.loops)
            or not np.array_equal(starts, np.cumsum(totals, dtype=np.int64) - totals)):
        return _legacy_mesh_signature(mesh)
    loops = np.empty(len(mesh.loops), dtype='<i4')
    mesh.loops.foreach_get('vertex_index', loops)
    stream = np.empty(len(loops) + counts[2] * 2, dtype='<u4')
    headers = np.cumsum(totals + 2, dtype=np.int64) - totals - 2
    stream[headers] = totals
    stream[headers + 1] = materials
    stream[np.arange(len(loops)) + np.repeat(np.arange(counts[2]) * 2 + 2, totals)] = loops
    digest.update(stream)
    digest.update(struct.pack('<I', len(mesh.uv_layers)))
    for layer in mesh.uv_layers:
        digest.update(layer.name.encode('utf-8') + b'\x00')
        uv = np.empty(len(layer.data) * 2, dtype='<f4')
        layer.data.foreach_get('uv', uv)
        digest.update(uv)
    return digest.hexdigest()


def _legacy_mesh_signature(mesh):
    digest = hashlib.sha256()
    digest.update(struct.pack("<III", len(mesh.vertices), len(mesh.edges), len(mesh.polygons)))
    for vertex in mesh.vertices:
        digest.update(struct.pack("<3f", *vertex.co))
    for edge in mesh.edges:
        digest.update(struct.pack("<2I", *edge.vertices))
    for polygon in mesh.polygons:
        digest.update(struct.pack("<II", len(polygon.vertices), polygon.material_index))
        digest.update(struct.pack(f"<{len(polygon.vertices)}I", *polygon.vertices))
    digest.update(struct.pack("<I", len(mesh.uv_layers)))
    for layer in mesh.uv_layers:
        digest.update(layer.name.encode("utf-8") + b"\x00")
        for loop in layer.data:
            digest.update(struct.pack("<2f", *loop.uv))
    return digest.hexdigest()


def create_plane_mesh(name, width, height, world_height, material):
    vertices, faces, uv = plane_geometry(width, height, world_height)
    mesh = bpy.data.meshes.new(name)
    try:
        mesh["isb_owned_mesh"] = True
        mesh.from_pydata(vertices, [], faces)
        layer = mesh.uv_layers.new(name="UVMap")
        for loop in mesh.loops:
            layer.data[loop.index].uv = uv[loop.vertex_index]
        mesh.materials.append(material)
        mesh.update()
        return mesh
    except Exception:
        if mesh.users == 0:
            bpy.data.meshes.remove(mesh)
        raise
