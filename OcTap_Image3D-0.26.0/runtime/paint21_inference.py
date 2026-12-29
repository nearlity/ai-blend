"""Optional Hunyuan3D-2.1 PBR Paint in an owned external Python process.

The official 2.1 multiview PBR diffusion (dual-stream UNet2.5D + DINOv2) produces
albedo and metallic/roughness views. Control maps, view fusion and UV baking reuse
the project's CPU renderer (same six cameras/normal/position conventions as 2.0),
so no CUDA rasterizer build, UV unwrap or geometry change is required.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time
import types

import numpy as np
from PIL import Image

try:
    from . import mesh_asset, paint_inference, view_projection as projection
except ImportError:
    import mesh_asset
    import paint_inference
    import view_projection as projection

MODEL = 'models/hunyuan3d-2.1/hunyuan3d-paintpbr-v2-1'
DINO = 'models/dinov2-giant'


def _stub_training_imports():
    """The package __init__ imports its Lightning training wrapper; inference does not use it."""
    if 'pytorch_lightning' in sys.modules:
        return
    import torch
    module = types.ModuleType('pytorch_lightning')
    module.LightningModule = torch.nn.Module
    module.isb_inference_stub = True
    sys.modules['pytorch_lightning'] = module


def load_pipeline(runtime):
    import torch
    from diffusers import AutoencoderKL, UniPCMultistepScheduler
    from transformers import CLIPImageProcessor, CLIPTextModel, CLIPTokenizer
    _stub_training_imports()
    sys.path.insert(0, str(runtime/'source/hy3dpaint'))
    from hunyuanpaintpbr.pipeline import HunyuanPaintPipeline
    from hunyuanpaintpbr.unet.modules import Dino_v2, UNet2p5DConditionModel
    model = runtime/MODEL
    torch.set_num_threads(6)
    print('PAINT21_LOAD_UNET', flush=True)
    started = time.monotonic()
    safe = model/'unet/diffusion_pytorch_model.safetensors'
    if safe.is_file():
        # Identical official state tensors, serialized without pickle. The
        # upstream helper hard-codes .bin, so construct its 12-channel wrapper.
        from diffusers import UNet2DConditionModel
        from safetensors.torch import load_file
        base = UNet2DConditionModel(**json.loads((model/'unet/config.json').read_text('utf8')))
        unet = UNet2p5DConditionModel(base)
        conv = base.conv_in
        unet.unet.conv_in = torch.nn.Conv2d(12, conv.out_channels, conv.kernel_size,
            conv.stride, conv.padding, conv.dilation, conv.groups, conv.bias is not None)
        unet.load_state_dict(load_file(str(safe)), strict=True)
        unet = unet.to(torch.float16).eval()
    else:
        unet = UNet2p5DConditionModel.from_pretrained(str(model/'unet'), torch_dtype=torch.float16).eval()
    local = dict(local_files_only=True, torch_dtype=torch.float16)
    pipe = HunyuanPaintPipeline(
        vae=AutoencoderKL.from_pretrained(str(model/'vae'), **local),
        text_encoder=CLIPTextModel.from_pretrained(str(model/'text_encoder'), **local),
        tokenizer=CLIPTokenizer.from_pretrained(str(model/'tokenizer'), local_files_only=True),
        unet=unet,
        scheduler=UniPCMultistepScheduler.from_pretrained(str(model/'scheduler'), local_files_only=True,
                                                          timestep_spacing='trailing'),
        feature_extractor=CLIPImageProcessor.from_pretrained(str(model/'feature_extractor'), local_files_only=True))
    pipe.set_progress_bar_config(disable=True)
    pipe.eval()
    pipe.vae.enable_slicing()
    # The 2.1 pipeline encodes references/controls by calling vae.encode directly
    # and hard-codes CUDA control tensors; model CPU offload hooks only wrap
    # forward(), so keep the (~4.6 GB fp16) diffusion stack resident instead.
    pipe.to('cuda')
    print('PAINT21_LOAD_DINO', flush=True)
    dino = Dino_v2(str(runtime/DINO)).to(torch.float16)
    print('PAINT21_PIPELINE_READY', round(time.monotonic()-started, 3), flush=True)
    return pipe, dino


def reference_image(reference, directory, size=512):
    """Same subject framing as the 2.0 path so registration/fusion stay comparable."""
    rgba = Image.open(reference).convert('RGBA')
    bbox = rgba.getchannel('A').getbbox()
    if not bbox:
        raise ValueError('Empty reference foreground')
    rgba = rgba.crop(bbox)
    rgba.thumbnail((460, 460), Image.Resampling.LANCZOS)
    canvas = Image.new('RGBA', (512, 512), (255, 255, 255, 0))
    canvas.alpha_composite(rgba, ((512-rgba.width)//2, (512-rgba.height)//2))
    white = Image.new('RGB', canvas.size, (255, 255, 255))
    white.paste(canvas, mask=canvas.getchannel('A'))
    if size != 512:
        white = white.resize((size, size), Image.Resampling.LANCZOS)
    white.save(directory/'reference.png')
    return white


def infer(runtime, reference, directory, records, seed, *, view_size=512, steps=15, guidance=3.0,
          view_guidance=False):
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('Paint 2.1 requires CUDA')
    timings = {}
    image = reference_image(reference, directory, view_size)
    load_started = time.monotonic()
    pipe, dino = load_pipeline(runtime)
    timings['model_load'] = time.monotonic()-load_started
    normals = [Image.open(directory/f'normal-{r["index"]}.png').convert('RGB') for r in records]
    positions = [Image.open(directory/f'position-{r["index"]}.png').convert('RGB') for r in records]
    if view_size != normals[0].width:
        normals = [n.resize((view_size, view_size), Image.Resampling.BILINEAR) for n in normals]
        positions = [p.resize((view_size, view_size), Image.Resampling.BILINEAR) for p in positions]
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    dino.to('cuda')
    with torch.inference_mode():
        hidden = dino(image)
    dino.to('cpu')
    torch.cuda.empty_cache()
    timings['dino'] = time.monotonic()-started
    kwargs = dict(num_in_batch=len(records), images_normal=[normals], images_position=[positions],
                  dino_hidden_states=hidden)
    if view_guidance:
        # Official pipeline exposes azimuth-dependent guidance; default call passes all zeros.
        kwargs['camera_azims'] = [int(r['azimuth']) % 360 for r in records]

    def progress(_pipe, step, _t, callback_kwargs):
        print('PAINT_STEP', step+1, steps, flush=True)
        return callback_kwargs
    started = time.monotonic()
    with torch.inference_mode():
        result = pipe([image], prompt='high quality', num_inference_steps=steps, guidance_scale=guidance,
                      width=view_size, height=view_size, generator=torch.Generator('cuda').manual_seed(seed),
                      callback_on_step_end=progress, **kwargs).images
    timings['diffusion'] = time.monotonic()-started
    count = len(records)
    if len(result) != 2*count:
        raise ValueError('Paint 2.1 did not return albedo and MR for every view')
    for index, (albedo, mr) in enumerate(zip(result[:count], result[count:])):
        albedo.save(directory/f'paint-{index}.png')
        mr.save(directory/f'mr-{index}.png')
    report = dict(seed=seed, model='Hunyuan3D-2.1-Paint-PBR', scheduler='UniPCMultistep trailing', actual_steps=steps,
                  guidance_scale=guidance, view_guidance=bool(view_guidance), generated_view_resolution=view_size,
                  views=len(records), channels_generated=['albedo', 'metallic', 'roughness'],
                  torch_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                  torch_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                  reference_delighting=dict(status='NOT_RUN', reason='2.1 predicts albedo directly'),
                  renderer='project CPU adapter; official control conventions',
                  inference='official HunyuanPaintPipeline 2.1; local weights; resident CUDA diffusion, DINO on demand',
                  stage_seconds=timings)
    pipe.maybe_free_model_hooks()
    pipe.to('cpu')
    del pipe, dino
    torch.cuda.empty_cache()
    return report


def bake_material_maps(info, directory, records, resolution):
    """Back-project generated metallic/roughness views into the existing UVs."""
    mesh = info['working']
    vertices, faces = mesh['vertices'], mesh['faces']
    corner = mesh.get('normals')
    if corner is None:
        tri = vertices[faces]
        n = np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0])
        n /= np.maximum(np.linalg.norm(n, axis=1)[:, None], 1e-12)
        corner = np.repeat(n[:, None], 3, axis=1)
    vertex_normals = np.zeros_like(vertices)
    np.add.at(vertex_normals, faces.ravel(), corner.reshape(-1, 3))
    vertex_normals /= np.maximum(np.linalg.norm(vertex_normals, axis=1)[:, None], 1e-12)
    views = []
    for record in records:
        path=directory/f'super-mr-{record["index"]}.png'
        if not path.is_file():path=directory/f'mr-{record["index"]}.png'
        mr = np.asarray(Image.open(path).convert('RGB'), np.float32)/255
        depth = np.load(directory/f'depth-{record["index"]}.npy', allow_pickle=False)
        mask = np.asarray(Image.fromarray(np.isfinite(depth)).resize((mr.shape[1], mr.shape[0]), Image.Resampling.NEAREST))
        views.append((np.dstack((mr, mask.astype(np.float32))), record['camera'], depth))
    prior = [1., .1, .5, .1, .05, .05]
    tolerance = float(np.linalg.norm(np.ptp(vertices, axis=0)))*.003
    two_sided = info['provenance'].get('detail_transfer',{}).get('body_connectivity_preserved',False)

    def values(points, normals):
        total = np.zeros((len(points), 2), np.float32)
        weight = np.zeros(len(points), np.float32)
        for index, (rgba, camera, depth) in enumerate(views):
            # project_samples decodes sRGB; MR images are data, so sample raw.
            uv, distance = projection.project(points, camera)
            h, w = depth.shape
            xy = np.clip((uv*(w, h)).astype(np.int64), (0, 0), (w-1, h-1))
            front = depth[xy[:, 1], xy[:, 0]]
            facing = normals @ np.asarray(camera['basis'])[2]
            if two_sided:facing = np.abs(facing)
            facing = np.clip(facing, 0., 1.)
            ok = np.all((uv >= 0) & (uv <= 1), axis=1) & np.isfinite(front) & (distance <= front+tolerance)
            ok &= facing > np.cos(np.radians(75))
            selected = np.flatnonzero(ok)
            if not len(selected):
                continue
            sample = projection.sample(rgba, uv[selected])
            good = sample[:, 3] > .8
            selected, sample = selected[good], sample[good]
            w8 = prior[index % len(prior)]*facing[selected]**4
            total[selected] += sample[:, :2]*w8[:, None]
            weight[selected] += w8
        out = total/np.maximum(weight[:, None], 1e-8)
        return out, weight
    vertex_value, vertex_weight = values(vertices, vertex_normals)
    # Surface propagation is written for RGB; carry M/R in the first two channels.
    seed, _ = projection.propagate_surface(vertices, faces, np.concatenate((vertex_value, vertex_value[:, :1]), 1),
                                           vertex_weight > 1e-6)
    result = np.zeros((resolution*resolution, 2), np.float32)
    occupied = np.zeros(len(result), bool)
    for pixels, ids, bary in projection.raster_batches(mesh['uv_sets']['ISBWorkUV'], None, (resolution, resolution)):
        points = np.einsum('ij,ijk->ik', bary, vertices[faces[ids]])
        normals = np.einsum('ij,ijk->ik', bary, corner[ids])
        normals /= np.maximum(np.linalg.norm(normals, axis=1)[:, None], 1e-12)
        value, weight = values(points, normals)
        inferred = np.einsum('ij,ijk->ik', bary, seed[faces[ids]])[:, :2]
        result[pixels] = np.where((weight > 1e-6)[:, None], value, inferred)
        occupied[pixels] = True
    from scipy.ndimage import distance_transform_edt
    result = result.reshape(resolution, resolution, 2)
    mask = occupied.reshape(resolution, resolution)
    distance, nearest = distance_transform_edt(~mask, return_indices=True)
    gutter = (~mask) & (distance <= 8)
    result[gutter] = result[nearest[0][gutter], nearest[1][gutter]]
    paths = {}
    for channel, index in (('metallic', 0), ('roughness', 1)):
        path = directory/f'{channel}.png'
        Image.fromarray(np.uint8(np.clip(result[::-1, :, index], 0, 1)*255), 'L').save(path)
        paths[channel] = path
    stats = dict(metallic_mean=float(result[mask][:, 0].mean()), roughness_mean=float(result[mask][:, 1].mean()),
                 method='cos^4 official view priors, 75 degree cutoff, surface propagation')
    return paths, stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--runtime', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=12345)
    parser.add_argument('--resolution', type=int, choices=(1024, 2048, 4096), default=2048)
    parser.add_argument('--preserve-front', type=float, default=0.)
    parser.add_argument('--view-size', type=int, choices=(512, 768), default=512)
    parser.add_argument('--steps', type=int, default=15)
    parser.add_argument('--view-guidance', action='store_true')
    parser.add_argument('--bake-only', action='store_true')
    parser.add_argument('--no-pbr', action='store_true', help='Bake albedo only')
    args = parser.parse_args()
    if not 0 <= args.preserve_front <= 1 or not 5 <= args.steps <= 50:
        raise ValueError('Invalid Paint 2.1 arguments')
    output = args.output.resolve()
    if output.exists() and not args.bake_only:
        raise FileExistsError(output)
    output.mkdir(parents=True, exist_ok=args.bake_only)
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    started = time.monotonic()
    info = mesh_asset.read_asset(args.manifest)
    before = mesh_asset.sha256(args.manifest)
    if args.bake_only:
        records = json.loads((output/'controls.json').read_text())
        report = json.loads((output/'result.json').read_text())
        if report['input_sha256'] != before or report.get('inference') != 'RUN':
            raise ValueError('Resume requires successful inference on this exact source')
    else:
        records = paint_inference.controls(info['working'], output)
        report = dict(status='CONTROLS_READY', engine='HUNYUAN21', manifest=str(args.manifest.resolve()),
                      input_sha256=before, digests=info['digests'], inference='NOT_RUN')
        (output/'result.json').write_text(json.dumps(report, indent=2), encoding='utf8')
    try:
        if not args.bake_only:
            ref = info['provenance']['views']['front']['resource']
            reference = args.manifest.parent/info['resources'][ref]['file']
            report.update(infer(args.runtime.resolve(), reference, output, records, args.seed, view_size=args.view_size,
                                steps=args.steps, view_guidance=args.view_guidance))
            report.update(status='VIEWS_GENERATED', inference='RUN')
            (output/'result.json').write_text(json.dumps(report, indent=2), encoding='utf8')
        import paint_super
        report['super_resolution']=paint_super.views(args.runtime.resolve(),output,records)
        print('PAINT_BAKE_BEGIN', flush=True)
        bake_started = time.monotonic()
        extra = None
        if not args.no_pbr:
            extra, stats = bake_material_maps(info, output, records, args.resolution)
            report['material_maps'] = stats
        result = paint_inference.bake_views(info, args.manifest, output, records, report, resolution=args.resolution,
                                            preserve_front=args.preserve_front, extra_textures=extra)
        report.setdefault('stage_seconds', {})['bake'] = time.monotonic()-bake_started
        report.update(status='PASS', output_manifest=str(result), seconds_total=time.monotonic()-started)
    except Exception as exc:
        report.update(status='FAILED', error=str(exc))
        raise
    finally:
        report['source_unchanged'] = mesh_asset.sha256(args.manifest) == before
        (output/'result.json').write_text(json.dumps(report, indent=2, default=str), encoding='utf8')
    print(report['status'], output, flush=True)


if __name__ == '__main__':
    main()
