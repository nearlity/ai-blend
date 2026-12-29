"""Explicit full-resolution body textures, without rebuilding geometry or AI."""
import json

import numpy as np


def mesh_input(mesh, obj):
    vertices = np.empty(len(mesh.vertices) * 3, np.float32)
    mesh.vertices.foreach_get('co', vertices)
    indices = np.empty(len(mesh.loops), np.int32)
    mesh.loops.foreach_get('vertex_index', indices)
    layer = mesh.uv_layers.get('UVMap')
    if layer is None:
        raise ValueError('原图UV已丢失，请保留当前材质')
    loop_uv = np.empty(len(mesh.loops) * 2, np.float32)
    layer.data.foreach_get('uv', loop_uv)
    loop_uv = loop_uv.reshape(-1, 2)
    uv = np.zeros((len(mesh.vertices), 2), np.float32)
    uv[indices] = loop_uv
    if not np.allclose(uv[indices], loop_uv, rtol=0, atol=1e-6):
        raise ValueError('原图UV已按面编辑；保留当前贴图')
    surface = np.zeros(len(mesh.polygons), np.int32)
    tag = mesh.attributes.get('isb_surface')
    if tag is None:
        raise ValueError('体块表面标记已丢失')
    tag.data.foreach_get('value', surface)
    smooth = np.empty(len(mesh.polygons), bool)
    mesh.polygons.foreach_get('use_smooth', smooth)
    result = dict(vertices=vertices.reshape(-1, 3), faces=[tuple(p.vertices) for p in mesh.polygons],
                  uv=uv, surface=surface, face_smooth=smooth,
                  stats={'kind': obj.get('isb_body_resolved_kind', 'ROUND')})
    regions = json.loads(obj.get('isb_body_face_regions', '[]'))
    if len(regions) == len(mesh.polygons):
        result['face_regions'] = regions
    return result


def refine_body_texture(host, obj):
    from . import ai_jobs, body_progress
    from .adapters.materials import update_body_atlas_material
    from .body_textures import prepare_body_atlas
    from .geometry.cutout import area_downsample, rasterize_path
    from .shape_ops import image_pixels

    host['_editable'](obj)
    progress = body_progress.snapshot()
    if (host['edit_pending'](obj.session_uid) or (progress and progress.get('active'))
            or any(job['status'] not in ai_jobs.TERMINAL for job in ai_jobs.JOBS)):
        raise ValueError('请等待当前任务或参数调整完成，再精细化贴图')
    if not host['_same_inputs'](obj):
        raise ValueError('原图或配方已改变，请先完成普通重建')
    old_material = obj.material_slots[0].material if obj.material_slots else None
    if (old_material is None or not old_material.get('isb_owned_material')
            or old_material.get('isb_shape_material') != 2 or not old_material.get('isb_body_material')):
        raise ValueError('请保留用户材质；精细贴图只支持插件体块材质')
    bpy = host['bpy']
    from . import texture_history
    if len(obj.get(texture_history.KEY, {})) > 60:
        raise ValueError('贴图版本数量已满')
    transaction = texture_history.checkpoint(obj)
    previous = obj.data
    old_signature = obj.isb.mesh_signature
    old_values = host['parameters'](obj)
    values = dict(old_values, texture_full=True)
    image = obj.isb.source_image
    fingerprint = ai_jobs.image_fingerprint(image, refresh=True)
    recipe = json.loads(obj['isb_body_recipe'])
    alpha = area_downsample(image_pixels(image, fingerprint)['alpha'].astype(np.float32) / 255., 1024)
    path = host['decode_path'](obj['isb_path_uv'])
    mask = rasterize_path(path, alpha.shape[1], alpha.shape[0]) & (alpha > recipe['alpha_threshold'])
    result = mesh_input(previous, obj)
    analysis = dict(mask=mask, resolved_kind=result['stats']['kind'])
    fit = json.loads(obj.get('isb_body_depth_fit', '{}'))
    payload = None
    if obj.get('isb_depth_asset'):
        from .body_depth_assets import load_payload
        payload = load_payload(obj)
    object_material = obj.material_slots[0].link == 'OBJECT'
    before_images = {item.as_pointer() for item in bpy.data.images}
    mesh = material = texture = None
    old_parameters_json = obj.get('isb_body_applied_parameters')
    try:
        texture, layout = prepare_body_atlas(image, analysis, result,
            width=recipe['width'], height=recipe['height'], fit=fit, payload=payload, parameters=values)
        # A copy preserves vertices, original UV, other attributes and slots.
        mesh = previous.copy()
        mesh['isb_owned_mesh'] = True
        color = mesh.uv_layers.get('ISBColorUV') or mesh.uv_layers.new(name='ISBColorUV')
        color.data.foreach_set('uv', np.asarray(layout['color_loop_uv'], np.float32).ravel())
        normal = mesh.attributes.get('isb_normal_valid')
        if normal is not None:
            normal.data.foreach_set('value', np.asarray(layout['normal_valid'], np.float32))
        material = old_material.copy()
        update_body_atlas_material(material, texture, color_uv='ISBColorUV',
            normal_transform=layout['normal_transform'], normal_valid_attribute='isb_normal_valid')
        if not object_material:
            mesh.materials[0] = material
        mesh.update()
        if (ai_jobs.image_fingerprint(image, refresh=True) != fingerprint
                or host['mesh_signature'](previous) != old_signature):
            raise ValueError('准备精细贴图期间输入发生改变，请重试')
        signature = host['mesh_signature'](mesh)
        texture_history.capture(obj, '精细化前')
        obj.data = mesh
        if object_material:
            obj.material_slots[0].material = material
        host['_write_parameters'](obj, values)
        obj.isb.mesh_signature = signature
        texture_history.capture(obj, '精细贴图')
    except Exception:
        obj.data = previous
        texture_history.rollback(obj, transaction)
        if object_material:
            obj.material_slots[0].material = old_material
        host['_write_parameters'](obj, old_values)
        if old_parameters_json is not None:
            obj['isb_body_applied_parameters'] = old_parameters_json
        obj.isb.mesh_signature = old_signature
        from .body_modes import retire
        retire([mesh], [material], [item for item in (texture,)
            if item is not None and item.as_pointer() not in before_images])
        raise
    from .body_modes import retire
    retire([previous], [old_material])
    return obj
