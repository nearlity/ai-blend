"""Saved, owned mesh/material snapshots for explicit appearance rollback."""
import json
import uuid

import bpy

from .adapters.meshes import mesh_signature

KEY = 'isb_texture_versions'
PROPS = ('isb_body_applied_parameters', 'isb_asset_manifest', 'isb_asset_digests', 'isb_import_receipt', 'isb_normal_binding', 'isb_normal_stale')


def checkpoint(obj):
    return dict(keys=set(obj.get(KEY, {}).keys()), current=obj.get('isb_texture_current'),
        properties={key: obj.get(key) for key in PROPS}, signature=obj.isb.mesh_signature,
        slots=[(slot.link, slot.material) for slot in obj.material_slots])


def rollback(obj, state):
    for identity in list(obj.get(KEY, {}).keys()):
        if identity in state['keys']: continue
        mesh = obj[KEY][identity]['mesh']; materials = list(mesh.materials)
        del obj[KEY][identity]
        if not mesh.users: bpy.data.meshes.remove(mesh)
        for material in materials:
            if material and not material.users: bpy.data.materials.remove(material)
    for key, value in dict(state['properties'], isb_texture_current=state['current']).items():
        if value is None:
            if key in obj: del obj[key]
        else: obj[key] = value
    for slot, (link, material) in zip(obj.material_slots, state['slots']):
        slot.link = link
        if link == 'OBJECT': slot.material = material
    obj.isb.mesh_signature = state['signature']


def capture(obj, label):
    if obj.type != 'MESH' or obj.library or obj.override_library:
        raise ValueError('请选择本地网格')
    versions = obj.get(KEY, {})
    if len(versions) >= 64:
        raise ValueError('贴图版本已达 64 个，请另存工程后整理')
    mesh = obj.data.copy()
    copied = []
    try:
        # Slot overrides belong to the object, so resolve them into the snapshot.
        mesh.materials.clear()
        indices = [p.material_index for p in obj.data.polygons]
        for slot in obj.material_slots:
            material = slot.material.copy() if slot.material else None
            if material:
                material['isb_texture_snapshot'] = True
                copied.append(material)
            mesh.materials.append(material)
        for polygon, index in zip(mesh.polygons, indices): polygon.material_index = index
        identity = str(uuid.uuid4())
        mesh['isb_texture_snapshot'] = True
        record = dict(mesh=mesh, label=label, signature=mesh_signature(mesh),
                      properties=json.dumps({key: obj[key] for key in PROPS if key in obj}))
        if KEY not in obj: obj[KEY] = {}
        obj[KEY][identity] = record
        obj['isb_texture_current'] = identity
        return identity
    except Exception:
        bpy.data.meshes.remove(mesh)
        for material in copied:
            if not material.users: bpy.data.materials.remove(material)
        raise


def restore(obj, identity):
    if obj.mode != 'OBJECT' or obj.library or obj.override_library:
        raise ValueError('请在物体模式选择本地网格')
    record = obj.get(KEY, {}).get(identity)
    if record is None or not isinstance(record.get('mesh'), bpy.types.Mesh):
        raise ValueError('贴图版本不存在')
    snapshot = record['mesh']
    if mesh_signature(snapshot) != record['signature']:
        raise ValueError('历史网格已改变，不能恢复')
    current = obj.get(KEY, {}).get(obj.get('isb_texture_current', ''))
    if current and mesh_signature(obj.data) != current['signature']:
        raise ValueError('网格或 UV 已编辑，请保留当前结果')
    mesh = snapshot.copy()
    indices = [p.material_index for p in mesh.polygons]
    materials = [mat.copy() if mat else None for mat in mesh.materials]
    mesh.materials.clear()
    for material in materials: mesh.materials.append(material)
    for polygon, index in zip(mesh.polygons, indices): polygon.material_index = index
    obj.data = mesh
    for slot in obj.material_slots: slot.link = 'DATA'
    values = json.loads(record['properties'])
    # A duplicate can inherit snapshots from before it received an independent
    # object id. Restoring appearance must not restore the other object's id.
    if 'isb_import_receipt' in values:
        receipt = json.loads(values['isb_import_receipt'])
        current_receipt = json.loads(obj.get('isb_import_receipt', '{}'))
        receipt['object_uuid'] = obj.isb.object_uuid
        if current_receipt.get('import_intent'):
            receipt['import_intent'] = current_receipt['import_intent']
        values['isb_import_receipt'] = json.dumps(receipt, sort_keys=True)
    for key in PROPS:
        if key in values: obj[key] = values[key]
        elif key in obj: del obj[key]
    obj.isb.mesh_signature = mesh_signature(mesh)
    obj['isb_texture_current'] = identity
    if obj.isb.geometry_type == 'BODY' and 'isb_body_applied_parameters' in values:
        from . import body_ops
        body_ops._write_parameters(obj, json.loads(values['isb_body_applied_parameters']))
    return obj


class ISB_OT_restore_texture(bpy.types.Operator):
    bl_idname = 'isb.restore_texture'
    bl_label = '恢复贴图版本'
    bl_options = {'REGISTER', 'UNDO'}
    revision: bpy.props.StringProperty(options={'SKIP_SAVE'})

    def execute(self, context):
        try:
            restore(context.active_object, self.revision)
        except (ValueError, KeyError, TypeError) as exc:
            self.report({'ERROR'}, str(exc)); return {'CANCELLED'}
        return {'FINISHED'}


def draw(layout, obj):
    if not obj.get(KEY): return
    header, panel = layout.panel('isb_texture_history', default_closed=True)
    header.label(text='贴图版本')
    if panel:
        for identity, record in obj[KEY].items():
            row = panel.row(align=True)
            row.label(text=record['label'])
            row.operator('isb.restore_texture', text='恢复', icon='LOOP_BACK',
                         depress=identity == obj.get('isb_texture_current')).revision = identity


CLASSES = (ISB_OT_restore_texture,)
