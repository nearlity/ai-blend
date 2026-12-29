"""Invalidate owned baked tangent normals when their local basis changes."""
import hashlib
import json

import bpy
from bpy.app.handlers import persistent
import numpy as np

from .adapters import materials
from .adapters.meshes import mesh_signature

_pending = set()


def basis(obj):
    graph = bpy.context.evaluated_depsgraph_get()
    evaluated = obj.evaluated_get(graph)
    mesh = evaluated.to_mesh(preserve_all_data_layers=True, depsgraph=graph)
    try:
        normals = np.empty(len(mesh.corner_normals)*3, np.float32)
        mesh.corner_normals.foreach_get('vector', normals)
        return hashlib.sha256((mesh_signature(mesh)+hashlib.sha256(normals.tobytes()).hexdigest()).encode()).hexdigest()
    finally:
        evaluated.to_mesh_clear()


def track(obj):
    tangent = any(slot.material and slot.material.get('isb_asset_material') == 2
        and (node := slot.material.node_tree.nodes.get(materials.NORMAL_NODE)) is not None and node.space == 'TANGENT'
        for slot in obj.material_slots)
    if tangent:
        obj['isb_normal_binding'] = basis(obj)
        obj['isb_normal_stale'] = False


def check(obj):
    expected = obj.get('isb_normal_binding')
    if not expected or obj.get('isb_normal_stale') or obj.mode != 'OBJECT': return
    if basis(obj) != expected:
        # The existing control writer detaches shared data and preserves user wiring.
        materials.set_shape_material_value(obj, 'normal', 0.)
        obj['isb_normal_stale'] = True


def flush():
    pending = set(_pending); _pending.clear()
    for obj in list(bpy.context.scene.objects):
        if obj.session_uid in pending and obj.get('isb_normal_binding'):
            try: check(obj)
            except (ValueError, ReferenceError): pass
    return None


@persistent
def changed(scene, depsgraph):
    updated = {update.id.original.session_uid for update in depsgraph.updates
               if isinstance(update.id, (bpy.types.Mesh, bpy.types.Object)) and update.is_updated_geometry}
    if not updated: return
    for obj in scene.objects:
        if obj.type == 'MESH' and obj.get('isb_normal_binding') and (obj.session_uid in updated or obj.data.session_uid in updated):
            _pending.add(obj.session_uid)
    if _pending and not bpy.app.timers.is_registered(flush): bpy.app.timers.register(flush, first_interval=.3)


@persistent
def before_save(*args):
    for obj in list(bpy.context.scene.objects):
        if obj.get('isb_normal_binding'):
            try: check(obj)
            except (ValueError, ReferenceError): pass


def register():
    if changed not in bpy.app.handlers.depsgraph_update_post: bpy.app.handlers.depsgraph_update_post.append(changed)
    if before_save not in bpy.app.handlers.save_pre: bpy.app.handlers.save_pre.append(before_save)


def unregister():
    if changed in bpy.app.handlers.depsgraph_update_post: bpy.app.handlers.depsgraph_update_post.remove(changed)
    if before_save in bpy.app.handlers.save_pre: bpy.app.handlers.save_pre.remove(before_save)
    if bpy.app.timers.is_registered(flush): bpy.app.timers.unregister(flush)
    _pending.clear()
