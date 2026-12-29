"""Experimental whole-object jobs; background stays private until one mesh commit."""
import json
import math
from pathlib import Path
import time
import uuid

import bpy
import numpy as np

from . import ai_jobs


def access():
    if full_object_ready():
        return '完整成形已就绪', 'READY'
    from .runtime.gen_feature import ENABLED
    if not ENABLED:
        return '生成组件未开放', 'INSTALL'
    from .ai_ops import effective_gen_root
    from .runtime_status import get_gen_status
    prefs = ai_jobs.preferences()
    from .runtime_actions import generation_access
    return generation_access(prefs.ai_use_gpu, getattr(prefs, 'ai_depth_quality', 'AUTO'),
                             get_gen_status(effective_gen_root(prefs)))


def ready():
    return access()[1] == 'READY'


def full_object_ready():
    """The automatic Cutout path uses the installed full-shape engine."""
    prefs=ai_jobs.preferences()
    if not prefs.ai_use_gpu or getattr(prefs,'ai_depth_quality','AUTO')=='FREE':return False
    try:
        backend,root=ai_jobs.runtime_route(prefs,'generate',trellis2=True)
        return bool(ai_jobs._runtime_state(root,backend)['depth']['installed'])
    except (ValueError,OSError,KeyError):return False


def snapshot():
    backend, root = ai_jobs.runtime_route(ai_jobs.preferences(), 'generate',trellis2=full_object_ready())
    return {'backend':backend, 'root':str(root),
            'model':ai_jobs._model_snapshot(root, backend, 'generate', {})}


def validate_settings(request):
    if getattr(ai_jobs.preferences(), 'ai_depth_quality', 'AUTO') == 'FREE':
        raise ValueError('极快不调用 AI；请选择 Fast、Basic 或 Pro')
    if request.get('gen_epoch') != ai_jobs._epoch:
        raise ValueError('已撤销或切换工程，生成任务已过期')
    if request.get('gen_settings') != snapshot():
        raise ValueError('生成环境已改变，请重新生成')


def start_generation(reference, path, *, depth_ratio=1.):
    from .licensing import require_active
    require_active()
    from .background_threshold import current_threshold
    from .reference_ai import discard_speculative
    from .shape_ops import image_pixels, reference_frame
    from .terrain_ops import needs_background
    depth_ratio=float(depth_ratio)
    if not math.isfinite(depth_ratio) or not .05 <= depth_ratio <= 10.:
        raise ValueError('生成厚度超出范围')
    if getattr(ai_jobs.preferences(), 'ai_depth_quality', 'AUTO') == 'FREE':
        raise ValueError('极快不调用 AI；请选择 Fast、Basic 或 Pro')
    if not ready():
        raise ValueError('请先准备生成环境并开启 GPU')
    width, height, matrix = reference_frame(reference)
    prefs = ai_jobs.preferences()
    request = {'path_uv':path, 'gen_chain':True, 'gen_epoch':ai_jobs._epoch,
               'gen_settings':snapshot(), 'alpha_threshold':prefs.alpha_threshold,
               'depth_ratio':depth_ratio,
               'reference_frame': {'width': width, 'height': height, 'matrix': [list(row) for row in matrix]}}
    operation = 'background' if needs_background(image_pixels(reference.data)['alpha'],
        current_threshold(reference) is not None) else 'generate'
    discard_speculative(reference)
    request['cutout_complete']=request['gen_settings']['backend']=='trellis2'
    if request['cutout_complete']:
        from .feedback import publish
        publish('正在完整成形和生成贴图，通常需要 1–3 分钟；Esc 可取消')
    return ai_jobs.enqueue(operation, reference, auto_request=request,
        trellis2=operation=='generate' and request['cutout_complete'])


def continue_generation(job):
    """No scene mutation and no Undo step for the private background result."""
    if job.get('gen_followup_job'):
        return ai_jobs.find_job(job['gen_followup_job'])
    reference = ai_jobs.validate_target(job)
    ai_jobs.validate_result(job, job['result'])
    request = dict(job['auto_request'], gen_background_job=job['job_id'])
    followup = ai_jobs.enqueue('generate', reference, auto_request=request, _chain_parent=job,
        trellis2=bool(request.get('cutout_complete')))
    job['gen_followup_job'] = followup['job_id']
    ai_jobs.change(job, 'SUCCEEDED', '前景已准备；正在生成')
    return followup


def foreground_image(image, request):
    """Caller owns only the returned temporary image, never the original."""
    previous_id = request.get('gen_background_job')
    if not previous_id:
        return image, False
    previous = ai_jobs.find_job(previous_id)
    if (previous is None or previous['operation'] != 'background'
            or previous['status'] not in {'READY_TO_IMPORT', 'SUCCEEDED'}
            or not previous.get('auto_request', {}).get('gen_chain')):
        raise ValueError('生成前景已失效，请重新圈选')
    ai_jobs.validate_result(previous, previous['result'])
    path = Path(previous['result']['manifest_absolute_path']).parent / 'rgba.png'
    from .adapters.images import load_source_image
    return load_source_image(str(path), pack=True)[0], True


def input_pixels(image, request):
    from .geometry.cutout import rasterize_path
    source, temporary = foreground_image(image, request)
    try:
        width, height = source.size
        pixels = np.empty(width * height * 4, np.float32)
        source.pixels.foreach_get(pixels)
        pixels = pixels.reshape(height, width, 4)
        mask = rasterize_path(request['path_uv'], width, height)
        pixels[:, :, 3] *= mask
        return pixels
    finally:
        if temporary and source.users == 0:
            bpy.data.images.remove(source)


def _back_material():
    from .adapters.materials import create_vertex_material
    return create_vertex_material('ISB Generated Color')


def create_generated(context, reference, job):
    from .licensing import require_active
    require_active()
    from .adapters.generated import read_generated_asset
    from .adapters.materials import create_body_material, copy_surface_controls
    from .adapters.meshes import mesh_signature
    from .body_textures import prepare_body_texture
    from .geometry.cutout import encode_path, rasterize_path
    from .image_ops import _remove_unused
    from .shape_ops import reference_frame, shared_reference_image, image_pixels
    started = time.perf_counter()
    request = job['auto_request']
    info = read_generated_asset(job['result']['manifest_absolute_path'])
    width, height, matrix = reference_frame(reference)
    iw, ih = request['image_size'];x0, y0, x1, y1 = request['crop_pixels']
    rect = np.array((x0 / iw, y0 / ih, (x1-x0) / iw, (y1-y0) / ih))
    scale = max(rect[2] * width, rect[3] * height)
    vertices = info['vertices'].astype(np.float64) * scale
    vertices[:, 0] += (rect[0]+rect[2]/2-.5)*width
    vertices[:, 1] += (rect[1]+rect[3]/2-.5)*height
    uv = info['uv']*rect[2:]+rect[:2]
    image = texture = mesh = obj = foreground = None
    materials = []
    existing_images = {item.as_pointer() for item in bpy.data.images}
    selected, active = list(context.selected_objects), context.view_layer.objects.active
    try:
        image, source = shared_reference_image(reference.data)
        foreground, temporary = foreground_image(image, request)
        # Generation keeps every selected foreground island, including small
        # detached details. Body fitting intentionally keeps only the largest.
        alpha = image_pixels(foreground)['alpha'].astype(np.float32)/255.
        mask = rasterize_path(request['path_uv'], alpha.shape[1], alpha.shape[0])
        analysis = {'crop_pixels': request['crop_pixels'],
                    'mask': mask & (alpha > request['alpha_threshold'])}
        texture, texture_rect = prepare_body_texture(foreground, analysis)
        materials.append(create_body_material(texture, texture_rect,
            preserve=1. if ai_jobs.preferences().preserve_image_colors else 0.))
        materials.append(_back_material())
        copy_surface_controls(materials[0], materials[1])
        mesh = bpy.data.meshes.new('ISB Generated');mesh['isb_owned_mesh'] = True
        mesh.from_pydata(vertices.tolist(), [], info['faces'].tolist())
        for material in materials:mesh.materials.append(material)
        indices = np.empty(len(mesh.loops), np.int32);mesh.loops.foreach_get('vertex_index', indices)
        layer = mesh.uv_layers.new(name='UVMap');layer.data.foreach_set('uv', uv[indices].ravel())
        colors = info['colors']
        if colors.shape[1] == 3:colors = np.column_stack((colors, np.ones(len(colors), np.float32)))
        color_layer = mesh.color_attributes.new(name='ISB Generated Color',type='FLOAT_COLOR',domain='POINT')
        # Network colors are sRGB, while float attributes store scene-linear RGB.
        linear = colors.copy();rgb = linear[:, :3]
        linear[:, :3] = np.where(rgb <= .04045, rgb/12.92, ((rgb+.055)/1.055)**2.4)
        color_layer.data.foreach_set('color', linear.ravel())
        mesh.polygons.foreach_set('material_index', 1-info['front'].astype(np.int32))
        mesh.polygons.foreach_set('use_smooth', np.ones(len(info['faces']), bool));mesh.update()
        obj = bpy.data.objects.new('ISB 生成', mesh);obj.matrix_world = matrix
        obj.scale.z *= float(request.get('depth_ratio', 1.))
        state = obj.isb;state.managed = True;state.geometry_type = 'GENERATED';state.schema_version = 2
        state.object_uuid = str(uuid.uuid4());state.source_image = image;state.source_revision = 1
        state.source_hash, state.source_path = source['source_hash'], source['source_path']
        state.image_width, state.image_height = image.size
        state.height = state.applied_height = height;state.mesh_signature = mesh_signature(mesh)
        obj['isb_generated_version'] = 1;obj['isb_path_uv'] = encode_path(request['path_uv'])
        obj['isb_source_reference'] = reference.name;obj['isb_source_reference_object'] = reference
        obj['isb_generation_metadata'] = json.dumps(info['metadata'],ensure_ascii=False)
        context.collection.objects.link(obj)
        for other in selected:other.select_set(False)
        obj.select_set(True);context.view_layer.objects.active = obj
        if temporary and foreground.users == 0:bpy.data.images.remove(foreground)
        obj['isb_creation_seconds'] = time.perf_counter()-started
        return obj
    except Exception:
        if obj is not None:bpy.data.objects.remove(obj, do_unlink=True)
        _remove_unused([mesh],materials,[item for item in (image,texture,foreground)
            if item is not None and item.as_pointer() not in existing_images])
        for other in selected:other.select_set(True)
        context.view_layer.objects.active = active
        raise
