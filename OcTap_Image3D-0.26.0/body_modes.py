"""Packed, reversible body-mode snapshots. Never rebuild an object on file load.

Snapshots hold real Blender Mesh/Material IDs so saving, Undo and add-on-free
reopening retain the exact geometry, UVs and material state of each mode.
"""
import hashlib
import json

import bpy

META = ('isb_body_resolved_kind', 'isb_body_scores', 'isb_body_warnings',
        'isb_body_face_regions', 'isb_body_parts',
        'isb_body_depth_fit', 'isb_body_texture_rect', 'isb_body_layout_version', 'isb_body_input_stamp',
        'isb_auto_strategy', 'isb_auto_reason', 'isb_auto_features', 'isb_auto_selector_version', 'isb_auto_confidence')
PREFIX = 'isb_body_mode_'
VERSION = 1


def input_stamp(obj):
    from .ai_jobs import image_fingerprint
    image = obj.isb.source_image
    depth = obj.get('isb_depth_asset')
    depth_hash = hashlib.sha256(depth.as_string().encode()).hexdigest() if depth else ''
    raw = [VERSION, image_fingerprint(image), list(image.size), image.colorspace_settings.name,
           image.alpha_mode, obj.get('isb_path_uv'), obj.get('isb_body_recipe'), depth_hash]
    return hashlib.sha256(json.dumps(raw, sort_keys=True).encode()).hexdigest()


def _prefix(corrected):
    return PREFIX + ('corrected_' if corrected else 'original_')


def capture(obj, params):
    meta = {}
    for key in META:
        value = obj.get(key)
        if value is not None:
            meta[key] = list(value) if hasattr(value, 'to_list') else value
    return dict(mesh=obj.data, parameters=dict(params), meta=meta,
                signature=obj.isb.mesh_signature, stamp=obj.get('isb_body_input_stamp') or input_stamp(obj),
                links=[slot.link for slot in obj.material_slots],
                materials=[slot.material for slot in obj.material_slots])


def saved(obj, corrected):
    prefix = _prefix(corrected)
    mesh = obj.get(prefix + 'mesh')
    record = obj.get(prefix + 'record')
    if not isinstance(mesh, bpy.types.Mesh) or not record:
        return None
    data = json.loads(record)
    data['mesh'] = mesh
    data['materials'] = [obj.get(prefix + 'material_' + str(i))
                         for i in range(len(data['links']))]
    return data


def save(obj, corrected, snapshot):
    prefix = _prefix(corrected)
    old = saved(obj, corrected)
    for key in list(obj.keys()):
        if key.startswith(prefix):
            del obj[key]
    obj[prefix + 'mesh'] = snapshot['mesh']
    obj[prefix + 'record'] = json.dumps({key:value for key,value in snapshot.items()
        if key not in {'mesh', 'materials'}}, ensure_ascii=False)
    for index, material in enumerate(snapshot['materials']):
        if material is not None:
            obj[prefix + 'material_' + str(index)] = material
    return old


def restore(obj, snapshot, write_parameters):
    obj.data = snapshot['mesh']
    for slot, link, material in zip(obj.material_slots, snapshot['links'], snapshot['materials']):
        slot.link = link
        if link == 'OBJECT':
            slot.material = material
    write_parameters(obj, snapshot['parameters'])
    obj.isb.mesh_signature = snapshot['signature']
    for key in META:
        if key in snapshot['meta']:
            obj[key] = snapshot['meta'][key]
        elif key in obj:
            del obj[key]


def retire(meshes=(), materials=(), images=()):
    """Reclaim only detached IDs belonging to this body's completed transaction."""
    mats, pics = list(materials), list(images)
    for mesh in set(meshes):
        if mesh is not None and mesh.users == 0 and mesh.get('isb_owned_mesh'):
            mats.extend(material for material in mesh.materials if material is not None)
            bpy.data.meshes.remove(mesh)
    for material in set(mats):
        if material is not None and material.users == 0 and material.get('isb_owned_material'):
            if material.use_nodes:
                pics.extend(node.image for node in material.node_tree.nodes
                            if node.type == 'TEX_IMAGE' and node.image is not None)
            bpy.data.materials.remove(material)
    for image in set(pics):
        if image is not None and image.users == 0 and (image.get('isb_owned_image')
                or image.get('isb_body_texture') or image.get('isb_body_atlas')):
            bpy.data.images.remove(image)


def rebuild(obj, values, depth, build, read_parameters, write_parameters):
    """Switch cached modes exactly; input changes invalidate the opposite cache.

    Explicit depth refresh is a new input revision. In that case the other
    mode's parameters survive, but its stale mesh is rebuilt on next switch.
    """
    current = read_parameters(obj)
    old_mode, new_mode = current['model_correction'], values['model_correction']
    before = capture(obj, current)
    current_input = input_stamp(obj)
    old_depth = {key:obj.get(key) for key in ('isb_depth_asset','isb_has_depth','isb_depth_model')}
    old_manifest = obj.isb.depth_manifest
    previous_saved = saved(obj, old_mode)
    cache_before = {key: obj[key] for key in obj.keys() if key.startswith(PREFIX)}
    # Hold the old mesh before the atomic builder can reclaim unused IDs.
    save(obj, old_mode, before)
    target = saved(obj, new_mode) if old_mode != new_mode else None
    retired = []
    try:
        changed = {k:v for k,v in values.items() if k != 'model_correction' and current[k] != v}
        if target is not None and old_mode != new_mode:
            desired = dict(target['parameters'], model_correction=new_mode, **changed)
        else:
            desired = dict(values)
        from .adapters.meshes import mesh_signature
        valid = (target is not None and depth is None and target['stamp'] == current_input
                 and target['signature'] == mesh_signature(target['mesh']))
        if valid and not changed:
            restore(obj, target, write_parameters)
        else:
            build(obj, desired, depth)
        replaced = save(obj, new_mode, capture(obj, read_parameters(obj)))
        if replaced is not None:
            retired.append(replaced['mesh'])
    except Exception:
        failed_mesh = obj.data
        restore(obj, before, write_parameters)
        obj.isb.depth_manifest = old_manifest
        for key, value in old_depth.items():
            if value is not None: obj[key] = value
            elif key in obj: del obj[key]
        for key in list(obj.keys()):
            if key.startswith(PREFIX):
                del obj[key]
        for key, value in cache_before.items():
            obj[key] = value
        if failed_mesh != before['mesh']:
            retire([failed_mesh])
        raise
    if previous_saved is not None:
        retired.append(previous_saved['mesh'])
    retire(retired)
    return obj
