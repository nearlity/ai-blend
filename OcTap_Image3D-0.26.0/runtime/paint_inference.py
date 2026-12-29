"""Local Paint inference in an owned external Python process.

Uses the official diffusion implementation and weights. Our CPU renderer supplies
the six normal/position controls and projects generated images into existing UVs.
No CUDA rasterizer build, UV unwrap or geometry mutation is performed.
"""
import argparse
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image

try:
    from . import mesh_asset, view_projection as projection
except ImportError:
    import mesh_asset
    import view_projection as projection

VIEWS = [(0, 0), (0, 90), (0, 180), (0, 270), (90, 0), (-90, 180)]
# Hunyuan's bake priors per (elevation, azimuth); front handled by the anchor.
VIEW_PRIOR = {(0, 0): 1., (0, 90): .1, (0, 180): .5, (0, 270): .1, (90, 0): .05, (-90, 180): .05}
TRANSFORM = np.array([[-1, 0, 0], [0, 0, 1], [0, -1, 0]], np.float32)


def controls(mesh, directory, size=512):
    vertices, faces = mesh['vertices'], mesh['faces']
    q = vertices @ TRANSFORM.T
    center = (q.max(0)+q.min(0))*.5
    scale = 1.15/(2*np.linalg.norm(q-center, axis=1).max())
    normalized = (q-center)*scale
    triangles = normalized[faces]
    face_normals = np.cross(triangles[:, 1]-triangles[:, 0], triangles[:, 2]-triangles[:, 0])
    face_normals /= np.maximum(np.linalg.norm(face_normals, axis=1)[:, None], 1e-12)
    normals = np.zeros_like(vertices)
    for side in range(3):
        np.add.at(normals, faces[:, side], face_normals)
    normals /= np.maximum(np.linalg.norm(normals, axis=1)[:, None], 1e-12)
    records = []
    for index, (elev, azim) in enumerate(VIEWS):
        e, a = math.radians(-elev), math.radians(azim+90)
        forward = np.array([math.cos(e)*math.cos(a), math.cos(e)*math.sin(a), math.sin(e)])
        right = np.cross(-forward, [0, 0, 1.])
        right /= np.linalg.norm(right)
        up = np.cross(right, -forward)
        axes = np.stack([right, up, forward])
        image_scale = float(scale/1.2*(size-1)/size)
        camera = dict(basis=(axes @ TRANSFORM).tolist(), scale=[image_scale]*2,
                      offset=(.5-(axes @ center)[:2]/1.2*scale*(size-1)/size).tolist())
        uv, z = projection.project(vertices, camera)
        depth = projection.depth_buffer(vertices, faces, camera, (size, size)).ravel()
        normal = np.ones((size*size, 3), np.float32)
        position = np.ones_like(normal)
        for pixels, ids, weights in projection.raster_batches(uv, faces, (size, size)):
            values = np.einsum('ij,ij->i', weights, z[faces[ids]])
            visible = values <= depth[pixels]+1e-7
            pixels, ids, weights = pixels[visible], ids[visible], weights[visible]
            normal[pixels] = (np.einsum('ij,ijk->ik', weights, normals[faces[ids]])+1)*.5
            position[pixels] = .5-np.einsum('ij,ijk->ik', weights, normalized[faces[ids]])/1.15
        for name, data in [('normal', normal), ('position', position)]:
            Image.fromarray(np.uint8(np.clip(data.reshape(size, size, 3), 0, 1)*255)).save(directory/f'{name}-{index}.png')
        np.save(directory/f'depth-{index}.npy', depth.reshape(size, size), allow_pickle=False)
        camera_id = (((azim//30)+9)%12)//{-90: 3, 0: 1, 90: 3}[elev]+{-90: 36, 0: 12, 90: 40}[elev]
        records.append(dict(index=index, elevation=elev, azimuth=azim, camera_id=camera_id, camera=camera))
    (directory/'controls.json').write_text(json.dumps(records, indent=2), encoding='utf8')
    return records


def load_pipeline(runtime, *, model_directory=None, turbo=True):
    import torch
    from accelerate import init_empty_weights
    from diffusers import AutoencoderKL, UNet2DConditionModel, LCMScheduler, EulerAncestralDiscreteScheduler
    from safetensors.torch import load_file
    from transformers import CLIPTextModel, CLIPTokenizer, CLIPImageProcessor
    sys.path.insert(0, str(runtime/'source'))
    from hy3dgen.texgen.hunyuanpaint.pipeline import HunyuanPaintPipeline
    from hy3dgen.texgen.hunyuanpaint.unet.modules import UNet2p5DConditionModel
    # The public/default path remains the verified Turbo resource. The optional
    # explicit directory is used by isolated standard-Paint quality evaluation.
    model = Path(model_directory) if model_directory is not None else runtime/'models/hunyuan3d-paint-v2-0-turbo'
    scheduler_type = LCMScheduler if turbo else EulerAncestralDiscreteScheduler
    torch.set_num_threads(6)
    print('PAINT_LOAD_ARCHITECTURE',flush=True)
    with init_empty_weights():
        unet = UNet2p5DConditionModel(UNet2DConditionModel.from_config(str(model/'unet/config.json')))
    # Official custom loader assumes the redundant 7.3 GB .bin. Load the
    # official half-precision safetensors strictly, preserving its architecture.
    state = load_file(str(model/'unet/diffusion_pytorch_model.safetensors'))
    # This official safetensors export retains unused IP-Adapter tensors. The
    # pinned official pipeline uses learned text embeddings plus the reference
    # latent stream; its UNet has no image-projection/IP attention branch.
    # Only those exact surplus keys may be removed. Missing, renamed or other
    # unexpected parameters still fail strict loading.
    surplus = sorted(set(state)-set(unet.state_dict()))
    for key in surplus:
        projection_key = key in {'unet.image_proj_model.'+name for name in ('norm.bias','norm.weight','proj.bias','proj.weight')}
        attention_key = key.startswith('unet.') and '.transformer.attn2.' in key and key.endswith(('.to_k_ip.weight','.to_v_ip.weight'))
        if not (projection_key or attention_key):raise ValueError('Unexpected Paint checkpoint parameter: '+key)
        del state[key]
    unet.load_state_dict(state, strict=True, assign=True)
    del state
    print('PAINT_WEIGHTS_LOADED',len(surplus),'unused IP-Adapter tensors omitted',flush=True)
    unet = unet.to(dtype=torch.float16).eval()
    local = dict(local_files_only=True, torch_dtype=torch.float16)
    pipe = HunyuanPaintPipeline(
        vae=AutoencoderKL.from_pretrained(str(model/'vae'), **local),
        text_encoder=CLIPTextModel.from_pretrained(str(model/'text_encoder'), **local),
        tokenizer=CLIPTokenizer.from_pretrained(str(model/'tokenizer'), local_files_only=True),
        unet=unet,
        scheduler=scheduler_type.from_pretrained(str(model/'scheduler'), local_files_only=True, timestep_spacing='trailing'),
        feature_extractor=CLIPImageProcessor.from_pretrained(str(model/'feature_extractor'), local_files_only=True))
    pipe.set_turbo(turbo)
    if not turbo:
        # In the pinned upstream standard path, learned positive/zero negative
        # embeddings start on CPU with model offload. encode_prompt is called
        # with CFG=False and only moves the positive tensor; denoise then cats
        # both on CUDA. Match devices/dtypes without changing values or guidance.
        encode_prompt = pipe.encode_prompt
        def aligned_encode_prompt(*args, **kwargs):
            positive, negative = encode_prompt(*args, **kwargs)
            if negative is not None:
                negative = negative.to(device=positive.device, dtype=positive.dtype)
            return positive, negative
        pipe.encode_prompt = aligned_encode_prompt
    pipe.vae.enable_slicing()
    pipe.enable_model_cpu_offload()
    pipe.isb_weight_loading = dict(strict_core=True,unused_ip_adapter_keys=surplus)
    print('PAINT_PIPELINE_READY',flush=True)
    return pipe


def infer(runtime, reference, directory, records, seed, *, delight=False,preserve_reference_detail=True,
          reference_strength=1.3):
    if isinstance(reference_strength,bool) or not isinstance(reference_strength,(int,float)) or not 0.5<=reference_strength<=1.5:
        raise ValueError('Paint reference strength is outside its validated range')
    import_started = time.monotonic()
    import torch
    timings = {'torch_import': time.monotonic()-import_started}
    if not torch.cuda.is_available():
        raise RuntimeError('Paint evaluation requires CUDA')
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    rgba = Image.open(reference).convert('RGBA')
    bbox = rgba.getchannel('A').getbbox()
    if not bbox:
        raise ValueError('Empty reference foreground')
    rgba = rgba.crop(bbox)
    rgba.thumbnail((460, 460), Image.Resampling.LANCZOS)
    canvas = Image.new('RGBA', (512, 512), (255, 255, 255, 0))
    canvas.alpha_composite(rgba, ((512-rgba.width)//2, (512-rgba.height)//2))
    delight_report = dict(status='NOT_RUN')
    if delight:
        import gc
        from types import SimpleNamespace
        sys.path.insert(0,str(runtime/'source'))
        from hy3dgen.texgen.utils.dehighlight_utils import Light_Shadow_Remover
        canvas.save(directory/'reference-before-delight.png')
        print('DELIGHT_BEGIN',flush=True)
        torch.cuda.reset_peak_memory_stats();start=time.monotonic()
        remover=Light_Shadow_Remover(SimpleNamespace(device='cpu',light_remover_ckpt_path=str(runtime/'models/hunyuan3d-delight-v2-0')))
        remover.pipeline.enable_model_cpu_offload()
        remover.pipeline.vae.enable_slicing()
        original_canvas=canvas.copy()
        canvas=remover(canvas)
        delight_report=dict(status='PASS',seconds=time.monotonic()-start,torch_peak_allocated_bytes=torch.cuda.max_memory_allocated())
        if preserve_reference_detail:
            try:
                from . import paint_lighting
            except ImportError:
                import paint_lighting
            canvas.save(directory/'reference-delight-raw.png')
            canvas,detail_report=paint_lighting.preserve_reference_detail(original_canvas,canvas)
            delight_report['detail_preservation']=detail_report
        remover.pipeline.maybe_free_model_hooks()
        del remover
        gc.collect();torch.cuda.empty_cache()
        torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
        print('DELIGHT_COMPLETE',flush=True)
    canvas.convert('RGB').save(directory/'reference.png')
    load_started = time.monotonic()
    pipe = load_pipeline(runtime)
    timings['paint_model_load'] = time.monotonic()-load_started
    num_steps=30
    def progress(_pipe, step, _t, callback_kwargs):
        # Turbo chooses its own shorter schedule; report the steps actually run.
        print('PAINT_STEP',step+1,_pipe.num_timesteps,flush=True)
        return callback_kwargs
    started = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        result = pipe([canvas.convert('RGB')], num_inference_steps=num_steps, width=512, height=512,
                      ref_scale=float(reference_strength),
                      num_in_batch=6, camera_info_gen=[[r['camera_id'] for r in records]],
                      camera_info_ref=[[0]], normal_imgs=[[Image.open(directory/f'normal-{i}.png') for i in range(6)]],
                      position_imgs=[[Image.open(directory/f'position-{i}.png') for i in range(6)]],
                      generator=torch.Generator('cuda').manual_seed(seed), callback_on_step_end=progress).images
    if len(result) != 6:
        raise ValueError('Paint did not return six views')
    for index, image in enumerate(result):
        image.save(directory/f'paint-{index}.png')
    report = dict(seconds=time.monotonic()-started, seed=seed,
                  model='Hunyuan3D-Paint-v2-0-Turbo' if pipe.is_turbo else 'Hunyuan3D-Paint-v2-0',
                  actual_steps=int(pipe.num_timesteps), generated_view_resolution=512,
                  reference_strength=float(reference_strength),
                  effective_reference_scale=float(reference_strength) if pipe.is_turbo else 1.0,
                  torch_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                  reference_delighting=delight_report, renderer='project CPU adapter; official control conventions',
                  inference='official HunyuanPaintPipeline; local weights; CPU model offload',
                  weight_loading=pipe.isb_weight_loading)
    timings['diffusion'] = report['seconds']
    timings['delight'] = delight_report.get('seconds', 0.)
    report['stage_seconds'] = timings
    pipe.maybe_free_model_hooks()
    del pipe
    torch.cuda.empty_cache()
    return report


def bake_views(info, manifest, directory, records, report, resolution=2048, preserve_front=0., *,preserve_views=True,
               extra_textures=None):
    """Bake generated views; production Paint uses no photographic detail overlay."""
    from scipy.ndimage import distance_transform_edt
    mesh = info['working']
    vertices, faces = mesh['vertices'], mesh['faces']
    corner = mesh.get('normals')
    vertex_normals = np.zeros_like(vertices)
    if corner is None:
        triangles = vertices[faces]
        n = np.cross(triangles[:, 1]-triangles[:, 0], triangles[:, 2]-triangles[:, 0])
        n /= np.maximum(np.linalg.norm(n, axis=1)[:, None], 1e-12)
        corner = np.repeat(n[:, None], 3, axis=1)
    np.add.at(vertex_normals, faces.ravel(), corner.reshape(-1, 3))
    vertex_normals /= np.maximum(np.linalg.norm(vertex_normals, axis=1)[:, None], 1e-12)
    try:
        from . import paint_fusion
    except ImportError:
        import paint_fusion
    prepared,fusion_report,legacy_atlas=paint_fusion.prepare(info,manifest,directory,records,preserve_front,preserve_views=preserve_views)
    low_images=[paint_fusion.low_color(projection.linear_rgb(rgba[:,:,:3]),rgba[:,:,3],rgba.shape[0]/256)
                for rgba,_,_ in prepared]
    tolerance = float(np.linalg.norm(np.ptp(vertices, axis=0)))*.003
    # Intact-detail transfer retains the parent's thin/two-sided sheets. Blender
    # displays both sides; visibility still comes from this exact surface depth.
    two_sided = info['provenance'].get('detail_transfer',{}).get('body_connectivity_preserved',False)
    def colors(points, normals):
        values, strengths, lows = [], [], []
        for (rgba, camera, depth),low in zip(prepared,low_images):
            value, weight = projection.project_samples(points, normals, rgba, camera, depth, tolerance,
                                                       feather_depth=True,two_sided=two_sided)
            values.append(value); strengths.append(weight)
            lows.append(projection.sample_low(points,camera,low,weight))
        # Match the front prior used when balancing the generated views. Only
        # visible samples participate; hidden surfaces still come from Paint.
        strength = np.asarray(strengths)
        for index in fusion_report.get('anchored_views',[0]):strength[index]*=4
        # Official Hunyuan view priors (front 1, back .5, sides .1, top/bottom
        # .05), scaled so the front keeps its anchor weight of 4. Equal side and
        # top weights averaged the back view's pattern away on slanted backs.
        for index,record in enumerate(records):
            if index not in fusion_report.get('anchored_views',[0]):
                strength[index]*=4*VIEW_PRIOR.get((record['elevation'],record['azimuth']),.1)
        color,total=projection.blend_multiband(values,strength,lows,continuous=True)
        return color,total,strength[0]
    color, weight, _ = colors(vertices, vertex_normals)
    fill_report = {}
    seed, reachable = projection.propagate_surface(vertices, faces, color, weight > 1e-6, report=fill_report)
    rgb = np.zeros((resolution*resolution, 3), np.float32)
    occupied = np.zeros(len(rgb), bool)
    covered = np.zeros(len(rgb), bool)
    # Preserve previous pixels only for components that no generated view sees.
    slot = info['materials'][0].get('textures', {}).get('base_color')
    fallback = None
    fallback_path = None
    front_binding = {key:info['digests'][key] for key in ('geometry','uv')}
    if slot and slot['uv_set'] == 'ISBWorkUV':
        path = manifest.parent/info['resources'][slot['resource']]['file']
        if info['provenance'].get('paint_front_binding')==front_binding and 'paint_front_source' in info['resources']:
            path=manifest.parent/info['resources']['paint_front_source']['file']
        fallback_path=path
        fallback = projection.linear_rgb(np.asarray(Image.open(path).convert('RGB').resize((resolution, resolution)), np.float32)[::-1]/255)
    observed_front = None
    coverage_entry = info['resources'].get('color_coverage')
    if coverage_entry:
        # Inferred chart fill is not photographed detail. Keeping it at full
        # strength pins projection speckles on collars and cavity edges even
        # when Paint supplied a clean visible surface there.
        observed_front = np.asarray(Image.open(manifest.parent/coverage_entry['file']).convert('L').resize(
            (resolution,resolution),Image.Resampling.NEAREST))[::-1].reshape(-1)>.5*255
    preserved=0
    try:
        from . import paint_lighting
    except ImportError:
        import paint_lighting
    lighting, lighting_report = paint_lighting.prepare(info,manifest,directory)
    for pixels, ids, bary in projection.raster_batches(mesh['uv_sets']['ISBWorkUV'], None, (resolution, resolution)):
        points = np.einsum('ij,ijk->ik', bary, vertices[faces[ids]])
        normals = np.einsum('ij,ijk->ik', bary, corner[ids])
        normals /= np.maximum(np.linalg.norm(normals, axis=1)[:, None], 1e-12)
        value, strength, front_visible = colors(points, normals)
        seen = strength > 1e-6
        inferred = np.einsum('ij,ijk->ik', bary, seed[faces[ids]])
        valid = reachable[faces[ids]].all(axis=1)
        if fallback is not None:
            inferred[~valid] = fallback.reshape(-1, 3)[pixels[~valid]]
        output_value=np.where(seen[:, None], value, inferred)
        if legacy_atlas and preserve_front>0 and fallback is not None:
            # Retain source detail only where the exact mesh front is visible.
            # Fade to generated sides smoothly, never copy a face onto the back.
            rgba,camera,depth=prepared[0]
            facing=np.clip(normals@np.asarray(camera['basis'])[2],0.,1.)
            ramp=np.clip((facing-.35)/.35,0.,1.)
            amount=preserve_front*(ramp*ramp*(3-2*ramp))*(front_visible>0)
            if observed_front is not None:amount*=observed_front[pixels]
            original=fallback.reshape(-1,3)[pixels]
            if lighting is not None:original=original*paint_lighting.sample(lighting,points)
            output_value=output_value*(1-amount[:,None])+original*amount[:,None]
            preserved+=int(np.count_nonzero(amount>.001))
        rgb[pixels] = output_value
        occupied[pixels] = True
        covered[pixels] = seen
    if not covered.any():
        raise ValueError('Generated views did not cover the target mesh')
    rgb = rgb.reshape(resolution, resolution, 3)
    mask = occupied.reshape(resolution, resolution)
    distance, nearest = distance_transform_edt(~mask, return_indices=True)
    gutter = (~mask) & (distance <= 8)
    rgb[gutter] = rgb[nearest[0][gutter], nearest[1][gutter]]
    color_path = directory/'base_color.png'
    Image.fromarray(np.uint8(np.clip(projection.srgb(rgb[::-1]), 0, 1)*255)).save(color_path)
    coverage_path = directory/'paint_coverage.png'
    Image.fromarray(np.uint8(covered.reshape(resolution, resolution)[::-1])*255).convert('RGB').save(coverage_path)
    materials = deepcopy(info['materials'])
    for material in materials:
        material.setdefault('textures', {})['base_color'] = dict(resource='paint_base_color', uv_set='ISBWorkUV', color_space='sRGB')
        material.update(vertex_color=False, base_color=[1., 1., 1., 1.])
    resources = {k: manifest.parent/v['file'] for k, v in info['resources'].items()}
    resources.update(paint_base_color=color_path, paint_coverage=coverage_path)
    for channel, path in (extra_textures or {}).items():
        # Generated PBR data maps (e.g. Paint 2.1 metallic/roughness); the
        # constant becomes the user gain over the map.
        if channel not in ('roughness', 'metallic'):raise ValueError('Unsupported generated texture channel')
        resources['paint_'+channel] = Path(path)
        for material in materials:
            material['textures'][channel] = dict(resource='paint_'+channel, uv_set='ISBWorkUV', color_space='Non-Color')
            material[channel] = 1.
    try:
        from . import normal_quality
    except ImportError:
        import normal_quality
    repaired_normal,normal_report=normal_quality.repair_asset(info,manifest,directory)
    if repaired_normal is not None:resources['baked_normal']=repaired_normal
    if normal_report is not None:report['normal_quality']=normal_report
    if fallback_path is not None:resources['paint_front_source']=fallback_path
    report.update(generated_view_coverage=float(covered.sum()/occupied.sum()), surface_fill=fill_report,
                  two_sided_depth_tested=bool(two_sided),
                  blend='linear RGB multiband; continuous concentrated fine weights; feathered depth; visible front prior 4',
                  photographed_coverage='Not measured; all Paint pixels are generated', geometry_transform='none',
                  uv_set='ISBWorkUV', resolution=resolution, channels=['base_color'])
    if repaired_normal is not None:report['channels'].append('normal')
    report['channels'].extend(sorted(extra_textures or {}))
    report.update(preserve_front=float(preserve_front),front_mixed_texels=preserved)
    report['front_observation_mask_used']=observed_front is not None
    report['front_lighting']=lighting_report if preserved else dict(applied=False,reason='front preservation disabled')
    report['view_fusion']=fusion_report
    if fusion_report['registration'].get('applied'):
        report['front_lighting']=dict(applied=True,method='bounded scalar illumination after photo registration')
        report['photographed_coverage']='Registered original front only; generated sides; no measured photo coverage claim'
    elif fusion_report['registration'].get('observed_surface_fallback',{}).get('applied'):
        report['front_lighting']=dict(applied=True,method='bounded scalar illumination on depth-tested photo fallback')
        report['photographed_coverage']='Source-camera visible reference; generated unknown surfaces; no measured photo coverage claim'
    if preserved:report['photographed_coverage']='Existing front atlas mixed by surface visibility; not a measured photo coverage'
    if fusion_report.get('additional_references'):
        report['photographed_coverage']='Depth-tested supplied reference views; unknown surfaces remain generated; no measured coverage claim'
    provenance = dict(info['provenance'], paint_report=report,paint_front_binding=front_binding)
    if provenance.get('refinement',{}).get('texture_state')=='awaiting_explicit_repaint':
        provenance['refinement']=dict(provenance['refinement'],texture_state='repainted')
    result = mesh_asset.write_asset(directory/'asset', source=info['source'], working=mesh,
                                   materials=materials, source_materials=info.get('source_materials', info['materials']),
                                   resources=resources, provenance=provenance, coordinates=info['coordinates'],
                                   asset_id=info['asset_id'], parent_revision_id=info['revision_id'])
    checked = mesh_asset.read_asset(result)
    for key in ('topology', 'geometry', 'uv'):
        if checked['digests'][key] != info['digests'][key]:
            raise ValueError('Paint changed '+key)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--runtime', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--bake-only', action='store_true', help='Resume views from a completed inference in this directory')
    parser.add_argument('--seed', type=int, default=12345)
    parser.add_argument('--delight', action='store_true', help='Run the official light/shadow remover before Paint')
    parser.add_argument('--resolution',type=int,choices=(512,1024,2048,4096),default=2048)
    parser.add_argument('--preserve-front',type=float,default=0.)
    args = parser.parse_args()
    if not 0<=args.preserve_front<=1:raise ValueError('Front preservation must be between zero and one')
    output = args.output.resolve()
    if output.exists() and not args.bake_only:raise FileExistsError(output)
    output.mkdir(parents=True, exist_ok=args.bake_only)
    for name in ('HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE'):
        os.environ[name] = '1'
    started = time.monotonic()
    info = mesh_asset.read_asset(args.manifest)
    read_seconds = time.monotonic()-started
    before = mesh_asset.sha256(args.manifest)
    controls_started = time.monotonic()
    records = (json.loads((output/'controls.json').read_text()) if args.bake_only
               else controls(info['working'], output))
    report = dict(status='CONTROLS_READY', manifest=str(args.manifest.resolve()), input_sha256=before,
                  digests=info['digests'], geometry_unchanged=True, uv_unchanged=True, inference='NOT_RUN')
    stage_seconds = dict(read_asset=read_seconds, controls=time.monotonic()-controls_started)
    if args.bake_only:
        report = json.loads((output/'result.json').read_text())
        if report['input_sha256'] != before or report.get('inference') != 'RUN':
            raise ValueError('Resume requires successful inference on this exact source')
    else:
        (output/'result.json').write_text(json.dumps(report, indent=2), encoding='utf8')
    if not args.prepare_only:
        ref = info['provenance']['views']['front']['resource']
        reference = args.manifest.parent/info['resources'][ref]['file']
        try:
            if not args.bake_only:
                report.update(infer(args.runtime.resolve(), reference, output, records, args.seed,delight=args.delight))
                report.update(status='VIEWS_GENERATED', inference='RUN')
                (output/'result.json').write_text(json.dumps(report, indent=2), encoding='utf8')
            bake_started = time.monotonic()
            print('PAINT_BAKE_BEGIN', flush=True)
            result = bake_views(info, args.manifest, output, records, report,resolution=args.resolution,preserve_front=args.preserve_front)
            report.setdefault('stage_seconds', {}).update(stage_seconds, bake=time.monotonic()-bake_started)
            report.update(status='PASS', output_manifest=str(result), seconds_total=time.monotonic()-started)
        except Exception as exc:
            report.update(status='FAILED', error=str(exc))
            raise
        finally:
            report['source_unchanged'] = mesh_asset.sha256(args.manifest) == before
            (output/'result.json').write_text(json.dumps(report, indent=2), encoding='utf8')
    print(report['status'], output, flush=True)


if __name__ == '__main__':
    main()
