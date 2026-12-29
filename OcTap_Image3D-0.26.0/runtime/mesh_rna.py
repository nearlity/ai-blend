"""Batch numeric transfer into a new, empty Blender triangle mesh."""
import numpy as np


def fill_triangles(mesh, vertices, faces):
    vertices = np.asarray(vertices, np.float32)
    faces = np.asarray(faces, np.int32)
    if len(mesh.vertices) or vertices.ndim != 2 or vertices.shape[1] != 3 or faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError('批量导入需要空网格和三角面')
    count = len(faces)
    mesh.vertices.add(len(vertices)); mesh.loops.add(count*3); mesh.polygons.add(count)
    mesh.vertices.foreach_set('co', vertices.ravel())
    mesh.loops.foreach_set('vertex_index', faces.ravel())
    mesh.polygons.foreach_set('loop_start', np.arange(count, dtype=np.int32)*3)
    mesh.polygons.foreach_set('loop_total', np.full(count,3,np.int32))
    mesh.update(calc_edges=True)
