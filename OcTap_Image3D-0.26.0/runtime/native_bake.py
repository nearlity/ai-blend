"""CPU selected-to-active baking on the isolated stage's owned objects."""
from copy import deepcopy
import json
import math
from pathlib import Path
import shutil
import time
import uuid

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

try:
    from . import mesh_asset, native_mesh, native_progress
except ImportError:
    import mesh_asset, native_mesh, native_progress


def ray_diagnostics(source, working, *, cage=None, extrusion, distance, samples=4096):
    """Deterministic centroid samples estimate coverage, not Cycles ray truth."""
    tree = BVHTree.FromPolygons(source['vertices'].tolist(), source['faces'].tolist(), all_triangles=True)
    faces = working['faces']; vertices = working['vertices']
    indices = np.unique(np.linspace(0, len(faces)-1, min(samples, len(faces))).astype(np.int64))
    misses = opposite = multiple = degenerate = 0
    for index in indices:
        triangle = vertices[faces[index]].astype(np.float64)
        center = Vector(triangle.mean(axis=0))
        normal = Vector(np.cross(triangle[1]-triangle[0], triangle[2]-triangle[0]))
        if normal.length < 1e-12:
            degenerate += 1; continue
        normal.normalize()
        origin = Vector(cage['vertices'][faces[index]].mean(axis=0)) if cage is not None else center + normal * extrusion
        if (origin-center).length < 1e-7: origin += normal * 1e-6
        direction = (center-origin).normalized()
        limit = distance + (origin-center).length
        hit, hit_normal, face, travelled = tree.ray_cast(origin, direction, limit)
        if hit is None:
            misses += 1; continue
        if hit_normal.dot(normal) < 0: opposite += 1
        epsilon = max(1e-6, limit * 1e-5)
        remaining = limit-travelled-epsilon
        if remaining > 0 and tree.ray_cast(hit+direction*epsilon, direction, remaining)[0] is not None:
            multiple += 1
    return dict(method='deterministic face centroid sampling; estimate only', sampled_faces=len(indices),
        total_faces=len(faces), coverage=len(indices)/len(faces), misses=misses,
        suspected_penetrations=opposite, suspected_multiple_hits=multiple, degenerate_samples=degenerate,
        unsampled_faces='UNKNOWN' if len(indices) < len(faces) else 0,
        per_texel_misses='UNKNOWN', sample_indices_sha256=mesh_asset.array_digest({'indices': indices}))


def _report(destination, value):
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.parent/('bake-report.'+uuid.uuid4().hex+'.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    temporary.replace(destination.parent/'bake-report.json')


def _source_materials(obj, descriptions, resources, root):
    indices = np.empty(len(obj.data.polygons), np.int32)
    obj.data.polygons.foreach_get('material_index', indices)
    color = obj.data.color_attributes.get('ISB Stage Color')
    if color is not None:
        values = np.empty(len(color.data)*4, np.float32); color.data.foreach_get('color', values)
        values = values.reshape(-1,4); rgb = values[:,:3]
        values[:,:3] = np.where(rgb <= .04045, rgb/12.92, ((rgb+.055)/1.055)**2.4)
        color.data.foreach_set('color', values.ravel())
    obj.data.materials.clear()
    for description in descriptions:
        material = bpy.data.materials.new('ISB Bake Source'); material.use_nodes = True
        nodes, links = material.node_tree.nodes, material.node_tree.links
        shader = nodes.get('Principled BSDF')
        shader.inputs['Base Color'].default_value = description.get('base_color', (1,1,1,1))
        # This owned transfer shader isolates base color from metallic lighting.
        shader.inputs['Metallic'].default_value = 0.
        slot = description.get('textures', {}).get('base_color')
        if slot:
            image = bpy.data.images.load(str(root/resources[slot['resource']]['file']), check_existing=False)
            image.colorspace_settings.name = 'sRGB'; image.pack()
            texture = nodes.new('ShaderNodeTexImage'); texture.image = image
            uv = nodes.new('ShaderNodeUVMap'); uv.uv_map = slot['uv_set']
            links.new(uv.outputs['UV'], texture.inputs['Vector'])
            links.new(texture.outputs['Color'], shader.inputs['Base Color'])
        elif description.get('vertex_color'):
            vertex = nodes.new('ShaderNodeVertexColor'); vertex.layer_name = 'ISB Stage Color'
            links.new(vertex.outputs['Color'], shader.inputs['Base Color'])
        obj.data.materials.append(material)
    obj.data.polygons.foreach_set('material_index', indices)


def _guard_detail(baked, reference_path, resolution, *, keep_degrees=25., reject_degrees=45.):
    """Blend a detail-source normal bake with the existing tangent normal.

    Agreement keeps the new surface detail; strong disagreement (a moved or
    added structure, inverted or missed rays) falls back to the existing normal
    so the visible shape of eyes and silhouettes cannot change.
    """
    image = bpy.data.images.load(str(reference_path), check_existing=False)
    try:
        image.colorspace_settings.name = 'Non-Color'
        if tuple(image.size) != (resolution, resolution): image.scale(resolution, resolution)
        pixels = np.empty(resolution*resolution*4, np.float32); image.pixels.foreach_get(pixels)
    finally:
        bpy.data.images.remove(image)
    reference = pixels.reshape(resolution, resolution, 4)[:, :, :3]*2-1
    detail = baked*2-1
    length = np.linalg.norm(detail, axis=2); base = np.linalg.norm(reference, axis=2)
    valid = (length > .5) & (length < 1.5) & (detail[:, :, 2] > 0)
    detail = detail/np.maximum(length, 1e-6)[:, :, None]
    reference = reference/np.maximum(base, 1e-6)[:, :, None]
    agreement = np.sum(detail*reference, axis=2)
    low, high = math.cos(math.radians(reject_degrees)), math.cos(math.radians(keep_degrees))
    weight = np.clip((agreement-low)/(high-low), 0, 1)*valid
    blended = reference*(1-weight[:, :, None])+detail*weight[:, :, None]
    blended /= np.maximum(np.linalg.norm(blended, axis=2), 1e-6)[:, :, None]
    covered = base > .5
    report = dict(method='Hi3D detail normal guarded by existing normal agreement',
                  keep_degrees=keep_degrees, reject_degrees=reject_degrees,
                  detail_fraction=float(np.mean(weight[covered] > .5)) if covered.any() else 0.,
                  invalid_fraction=float(np.mean(~valid[covered])) if covered.any() else 0.)
    return (blended*.5+.5).astype(np.float32), report


def bake_asset(manifest, destination, *, resolution=1024, uv_set='ISBWorkUV',
               channels=None, cage_manifest=None, cage_extrusion=None, ray_distance=None, margin=8,
               multiview=None, normal_reference=None, photo_overlay=False):
    manifest, destination = mesh_asset.no_links(manifest), mesh_asset.no_links(destination)
    if destination.exists(): raise ValueError('烘焙必须输出新版本')
    if type(resolution) is not int or not 32 <= resolution <= 4096: raise ValueError('烘焙分辨率无效')
    if type(margin) is not int or not 0 <= margin <= 64: raise ValueError('烘焙边距无效')
    channels = ['base_color', 'normal'] if channels is None else channels
    if not isinstance(channels, list) or not channels or len(set(channels)) != len(channels) or set(channels)-{'base_color','normal'}:
        raise ValueError('烘焙通道无效')
    info = mesh_asset.read_asset(manifest)
    if multiview is None: multiview = info['provenance'].get('backend') == 'hunyuan'
    if photo_overlay:multiview=True
    if type(multiview) is not bool: raise ValueError('多视图贴图参数无效')
    same_surface = all(np.array_equal(info['source'].get(key), info['working'].get(key))
                       for key in ('vertices','faces','normals'))
    needs_rays = ('normal' in channels and not same_surface) or ('base_color' in channels and not multiview)
    if uv_set not in info['working']['uv_sets']: raise ValueError('烘焙目标 UV 不存在')
    uv = info['working']['uv_sets'][uv_set]
    a, b = uv[:,1]-uv[:,0], uv[:,2]-uv[:,0]
    signed_area = a[:,0]*b[:,1]-a[:,1]*b[:,0]
    # Native PBR export can contain sub-pixel/zero-area UV triangles. Overlay
    # does not rebake those faces: retain their existing atlas and skip sampling.
    # Ray baking still requires every UV triangle to be usable.
    degenerate=np.abs(signed_area)<1e-12
    if np.all(degenerate) or (not photo_overlay and np.any(degenerate)):
        _report(destination, dict(status='FAILED', stage='uv', reason='目标 UV 退化', ray_diagnostics='NOT RUN'))
        raise ValueError('目标 UV 包含退化三角形')
    diagonal = max(float(np.linalg.norm(np.ptp(info['working']['vertices'], axis=0))), 1e-5)
    extrusion = diagonal*.04 if cage_extrusion is None else cage_extrusion
    distance = diagonal*.1 if ray_distance is None else ray_distance
    if any(type(v) not in (float,int) or not math.isfinite(v) for v in (extrusion,distance)) or not 0 <= extrusion <= 100 or not 0 < distance <= 100:
        raise ValueError('烘焙射线距离无效')
    cage = None
    if cage_manifest:
        cage_info = mesh_asset.read_asset(cage_manifest); cage = cage_info['working']
        if not np.array_equal(cage['faces'], info['working']['faces']) or cage['vertices'].shape != info['working']['vertices'].shape:
            _report(destination, dict(status='FAILED', stage='cage', reason='Cage 拓扑不匹配', ray_diagnostics='NOT RUN'))
            raise ValueError('Cage 必须与工作网格有相同拓扑')
    diagnostics = (ray_diagnostics(info['source'], info['working'], cage=cage, extrusion=extrusion, distance=distance)
                   if needs_rays else dict(method='not required',sampled_faces=0))
    if needs_rays and diagnostics['misses'] + diagnostics['degenerate_samples'] >= diagnostics['sampled_faces']:
        _report(destination, dict(status='FAILED', stage='rays', reason='全部未命中', ray_diagnostics=diagnostics))
        raise ValueError('烘焙射线采样全部未命中，请调整 cage 或距离')
    scratch = destination.with_name('.' + destination.name + '-bake-' + uuid.uuid4().hex)
    scratch.mkdir(parents=True)
    started = time.perf_counter()
    try:
        source_materials = info.get('source_materials', info['materials'])
        source = native_mesh.object_from_mesh(info['source'], len(source_materials))
        source.name = 'ISB Bake High'
        _source_materials(source, source_materials, info['resources'], manifest.parent)
        target = native_mesh.object_from_mesh(info['working'], len(info['materials']))
        target.name = 'ISB Bake Low'
        target.data.uv_layers.active = target.data.uv_layers[uv_set]
        target.data.uv_layers[uv_set].active_render = True
        for obj in bpy.context.selected_objects: obj.select_set(False)
        source.select_set(True); target.select_set(True); bpy.context.view_layer.objects.active = target
        cage_object = None
        if cage is not None:
            cage_object = native_mesh.object_from_mesh(cage, 1); cage_object.name = 'ISB Bake Cage'
            cage_object.hide_render = True
        scene = bpy.context.scene
        scene.render.engine = 'CYCLES'; scene.cycles.device = 'CPU'; scene.cycles.samples = 1
        scene.render.threads_mode = 'FIXED'; scene.render.threads = 8
        scene.render.bake.use_selected_to_active = True
        scene.render.bake.use_pass_direct = False; scene.render.bake.use_pass_indirect = False
        scene.render.bake.use_pass_color = True
        materials = []
        for old in info['materials']:
            material = bpy.data.materials.new('ISB Bake Target'); material.use_nodes = True
            texture = material.node_tree.nodes.new('ShaderNodeTexImage')
            material.node_tree.nodes.active = texture
            materials.append((material, texture))
        target.data.materials.clear()
        for material, texture in materials: target.data.materials.append(material)
        target.data.polygons.foreach_set('material_index', info['working']['material_indices'])
        resources = {key: manifest.parent/entry['file'] for key, entry in info['resources'].items()}
        descriptions = deepcopy(info['materials'])
        projection_report = None
        normal_quality_report = None
        for channel in channels:
            if channel == 'base_color' and multiview:
                try:
                    from . import native_view_texture
                except ImportError:
                    import native_view_texture
                transfer = native_view_texture.overlay_generated if photo_overlay else native_view_texture.transfer
                color, coverage, projection_report = transfer(info, manifest.parent, source,
                    scratch, resolution=resolution, uv_set=uv_set, margin=margin)
                resources['baked_base_color'] = color; resources['color_coverage'] = coverage
                for description in descriptions:
                    description.setdefault('textures', {})['base_color'] = dict(resource='baked_base_color',uv_set=uv_set,color_space='sRGB')
                    description.update(vertex_color=False,base_color=[1.,1.,1.,1.])
                continue
            native_progress.report('烘焙：切线法线' if channel == 'normal' else '烘焙：颜色')
            image = bpy.data.images.new('ISB Bake ' + channel, width=resolution, height=resolution, alpha=True)
            image.colorspace_settings.name = 'Non-Color' if channel == 'normal' else 'sRGB'
            for material, texture in materials:
                texture.image = image; material.node_tree.nodes.active = texture
            kwargs = dict(type='NORMAL' if channel == 'normal' else 'DIFFUSE',
                use_selected_to_active=True, use_clear=True, margin=margin,
                max_ray_distance=float(distance), use_cage=True, cage_extrusion=float(extrusion),
                normal_space='TANGENT', normal_r='POS_X', normal_g='POS_Y', normal_b='POS_Z')
            if cage_object is not None: kwargs['cage_object'] = cage_object.name
            if channel == 'base_color': kwargs['pass_filter'] = {'COLOR'}
            if channel == 'normal' and same_surface:
                flat = np.tile(np.array((.5,.5,1.,1.),np.float32),resolution*resolution)
                image.pixels.foreach_set(flat);image.update()
            else:
                # Camera fitting uses an owned proxy and may change selection.
                for obj in bpy.context.selected_objects: obj.select_set(False)
                source.select_set(True); target.select_set(True); bpy.context.view_layer.objects.active=target
                bpy.ops.object.bake(**kwargs)
            if channel=='normal' and not same_surface and normal_reference:
                pixels=np.empty(resolution*resolution*4,np.float32);image.pixels.foreach_get(pixels)
                pixels=pixels.reshape(resolution,resolution,4)
                pixels[:,:,:3],normal_quality_report=_guard_detail(pixels[:,:,:3],
                    manifest.parent/info['resources'][normal_reference]['file'],resolution)
                image.pixels.foreach_set(pixels.ravel());image.update()
            elif channel=='normal' and not same_surface:
                try:
                    from . import normal_quality
                except ImportError:
                    import normal_quality
                if normal_quality.generated_surface(info):
                    pixels=np.empty(resolution*resolution*4,np.float32);image.pixels.foreach_get(pixels)
                    pixels=pixels.reshape(resolution,resolution,4)
                    pixels[:,:,:3],normal_quality_report=normal_quality.repair_generated_normals(pixels[:,:,:3])
                    image.pixels.foreach_set(pixels.ravel());image.update()
            image.file_format='PNG'; image.filepath_raw=str(scratch/(channel+'.png')); image.save(); image.pack()
            resource = 'baked_' + channel; resources[resource] = Path(image.filepath_raw)
            for description in descriptions:
                slot = dict(resource=resource, uv_set=uv_set, color_space='Non-Color' if channel=='normal' else 'sRGB')
                if channel == 'normal': slot.update(space='TANGENT', basis='MikkTSpace', convention='OpenGL')
                description.setdefault('textures', {})[channel] = slot
                if channel == 'base_color': description.update(vertex_color=False, base_color=[1.,1.,1.,1.])
        report = dict(status='PASS', device='CPU', blender=bpy.app.version_string, channels=channels, resolution=resolution,
            uv_set=uv_set, margin=margin, color_passes=['COLOR'] if 'base_color' in channels else [],
            source_sha256=info['source_mesh']['sha256'], target_sha256=info['working_mesh']['sha256'],
            cage_sha256=mesh_asset.sha256(cage_manifest) if cage_manifest else None,
            ray_distance=distance, cage_extrusion=extrusion, coordinate_units=info['coordinates'].get('units','unknown'),
            ray_diagnostics=diagnostics, seconds=time.perf_counter()-started,
            projection=projection_report, normal_bake='SKIPPED_IDENTICAL_SURFACE' if same_surface and 'normal' in channels else 'RUN' if 'normal' in channels else 'NOT_REQUESTED',
            normal_quality=normal_quality_report,
            binding=dict({key: info['digests'][key] for key in ('topology','geometry','uv')},
                corner_normals=mesh_asset.array_digest({'normals': info['working']['normals']}) if 'normals' in info['working'] else 'smooth-derived',
                basis='MikkTSpace', uv_set=uv_set, triangulation='stored triangles'))
        provenance = dict(info['provenance'], bake_report=report)
        native_progress.report('贴图：保存新版本')
        result = mesh_asset.write_asset(destination, source=info['source'], working=info['working'],
            materials=descriptions, source_materials=source_materials, resources=resources,
            provenance=provenance, coordinates=info['coordinates'], asset_id=info['asset_id'],
            parent_revision_id=info['revision_id'])
        _report(destination, report)
        bpy.ops.wm.save_as_mainfile(filepath=str(destination.parent/'stage.blend'))
        return result
    except BaseException as exc:
        _report(destination, dict(status='FAILED', stage='bake', reason=str(exc), ray_diagnostics=diagnostics))
        raise
    finally:
        mesh_asset.no_links(scratch)
        shutil.rmtree(scratch)
