"""Optional Pixal3D / TRELLIS.2 texture generation for an existing project mesh.

"Paint With Pixal3D": the mesh is encoded with the TRELLIS.2 shape VAE that
Pixal3D shares, then Pixal3D's pixel-aligned texture flow (DINOv3 projected onto
the voxel grid through a known front camera) generates native PBR voxels
(base colour, metallic, roughness) that are sampled directly at the mesh UV
texels. No view fusion is involved, so the front stays aligned to the photo.
"TRELLIS2" mode uses the official TRELLIS.2 global-image texturing flow instead.
Geometry and UVs are never changed.
"""
import argparse
from copy import deepcopy
import gc
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image

try:
    from . import mesh_asset, palette_transfer, view_projection as projection
except ImportError:
    import mesh_asset, palette_transfer
    import view_projection as projection

FOV_DEGREES = 20.
GRID = 1024
FILL = .94


def _front_camera(info):
    camera = ((info['provenance'].get('bake_report') or {}).get('projection') or {}).get('views', {}).get('front')
    ref = info['provenance'].get('views', {}).get('front', {}).get('resource')
    if not camera or not camera.get('used') or not ref:
        raise ValueError('Pixal texturing needs the fitted front photo camera of this asset')
    if camera.get('input_sha256') != info['resources'][ref]['sha256']:
        raise ValueError('Front camera is not bound to the current front photo')
    return camera, ref


def placement(vertices, camera, mode):
    """Rigid+uniform map from object space to the engine voxel frame [-.5,.5]^3."""
    basis = np.asarray(camera['basis'], np.float64)
    local = vertices @ basis.T            # right, up, toward the photo camera
    low, high = local.min(0), local.max(0)
    center = (low+high)*.5
    scale = FILL/float((high-low).max())
    frame = (local-center)*scale          # Pixal voxel frame: x right, y up, z toward camera
    if mode == 'TRELLIS2':                # TRELLIS.2 voxel frame is Z-up, +Y away from viewer
        frame = np.stack((frame[:, 0], -frame[:, 2], frame[:, 1]), 1)
    return frame.astype(np.float32), dict(basis=basis.tolist(), center=center.tolist(), scale=scale, mode=mode)


def condition_image(info, manifest, camera, ref, voxel, size=1024):
    """Re-render the photo through the engine's perspective front camera.

    Every condition pixel takes the photo colour of the frontmost mesh point under
    that pixel, so Pixal's projected features land exactly on the encoded surface.
    """
    mesh = info['working']
    vertices, faces = mesh['vertices'], mesh['faces']
    d = .5/math.tan(math.radians(FOV_DEGREES)/2)
    denom = d-voxel[:, 2]
    uv = np.stack((.5+d*voxel[:, 0]/denom, .5-d*voxel[:, 1]/denom), 1)
    depth = np.full(size*size, np.inf, np.float32)
    owner = np.full(size*size, -1, np.int64)
    bary_all = np.zeros((size*size, 3), np.float32)
    for pixels, ids, bary in projection.raster_batches(uv, faces, (size, size)):
        z = np.einsum('ij,ij->i', bary, denom[faces[ids]])
        order = np.argsort(-z)            # write far first so the nearest wins
        pixels, ids, bary, z = pixels[order], ids[order], bary[order], z[order]
        closer = z < depth[pixels]
        pixels, ids, bary, z = pixels[closer], ids[closer], bary[closer], z[closer]
        depth[pixels] = z; owner[pixels] = ids; bary_all[pixels] = bary
    covered = owner >= 0
    points = np.einsum('ij,ijk->ik', bary_all[covered], vertices[faces[owner[covered]]])
    photo = np.asarray(Image.open(manifest.parent/info['resources'][ref]['file']).convert('RGBA'), np.float32)[::-1]/255
    photo_uv, photo_z = projection.project(points, camera)
    photo_depth = projection.depth_buffer(vertices, faces, camera, (768, 768))
    xy = np.clip((photo_uv*768).astype(np.int64), 0, 767)
    tolerance = float(np.linalg.norm(np.ptp(vertices, axis=0)))*.004
    seen = photo_z <= photo_depth[xy[:, 1], xy[:, 0]]+tolerance
    color = projection.sample(photo, photo_uv)
    seen &= color[:, 3] > .5
    rgb = np.zeros((size*size, 3), np.float32)
    known = np.zeros(size*size, bool)
    index = np.flatnonzero(covered)
    rgb[index[seen]] = color[seen, :3]
    known[index[seen]] = True
    import cv2
    image = np.uint8(np.clip(rgb.reshape(size, size, 3), 0, 1)*255)
    hole = (covered & ~known).reshape(size, size).astype(np.uint8)
    if hole.any():
        image = cv2.inpaint(image, hole, 5, cv2.INPAINT_TELEA)
    image[~covered.reshape(size, size)] = 0     # premultiplied black, as upstream preprocess
    report = dict(fov_degrees=FOV_DEGREES, distance=d, size=size, covered_fraction=float(covered.mean()),
                  photo_visible_fraction=float(seen.mean()) if len(seen) else 0.)
    return Image.fromarray(image), report


def _load(path, models):
    import torch
    from accelerate import init_empty_weights
    from safetensors.torch import load
    config = json.loads(Path(str(path)+'.json').read_text())
    with init_empty_weights(include_buffers=False):
        model = getattr(models, config['name'])(**config['args'])
    expected = model.state_dict()
    weights = load(Path(str(path)+'.safetensors').read_bytes())
    weights = {k: v.to(dtype=expected[k].dtype) if k in expected else v for k, v in weights.items()}
    model.load_state_dict(weights, strict=True, assign=True)
    if any(t.is_meta for t in list(model.parameters())+list(model.buffers())):
        raise ValueError('Unmaterialized tensor after strict load: '+str(path))
    return model.eval()


def _subdivision_guides(decoder, slat):
    """Run the shape decoder only far enough to obtain its subdivision masks.

    The texture decoder needs the shape decoder's per-level subdivisions
    (guide_subs). The final 1024^3 feature level and mesh extraction are not
    needed, which is where the decoder's memory peak lies.
    """
    h = decoder.from_latent(slat).type(decoder.dtype)
    subs = []
    last = len(decoder.blocks)-2
    for i, stage in enumerate(decoder.blocks):
        for j, block in enumerate(stage):
            if i < len(decoder.blocks)-1 and j == len(stage)-1:
                if i == last:
                    subs.append(block.to_subdiv(h))
                    return subs
                h, sub = block(h)
                subs.append(sub)
            else:
                h = block(h)
    return subs


def _stage(name):
    print('PIXAL_TEXTURE_STAGE', name, flush=True)


def _pixal_environment(pixal_root):
    """Must run before any pixal3d import: backends are chosen at import time."""
    if str(pixal_root/'source') not in sys.path:
        sys.path.insert(0, str(pixal_root/'source'))
    os.environ.setdefault('ATTN_BACKEND', 'sdpa')
    os.environ.setdefault('TRITON_CACHE_DIR', str(pixal_root/'triton-cache'))
    os.environ.setdefault('FLEX_GEMM_AUTOTUNE_CACHE_PATH', str(pixal_root/'source/autotune_cache.json'))


def generate(pixal_root, trellis_root, image, voxel, faces, mode, seed, steps):
    import torch
    _pixal_environment(pixal_root)
    import o_voxel
    from pixal3d import models
    from pixal3d.modules.sparse import SparseTensor
    from pixal3d.pipelines import samplers
    device = torch.device('cuda')
    timings = {}
    config = json.loads((pixal_root/'models/pixal3d/pipeline.json').read_text())['args']
    tick = time.monotonic()
    _stage('dual_grid')
    v = torch.from_numpy(voxel).float()
    f = torch.from_numpy(np.ascontiguousarray(faces)).long()
    voxel_indices, dual_vertices, intersected = o_voxel.convert.mesh_to_flexible_dual_grid(
        v, f, grid_size=GRID, aabb=[[-.5, -.5, -.5], [.5, .5, .5]], face_weight=1.0, boundary_weight=0.2,
        regularization_weight=1e-2, timing=False)
    x = SparseTensor(feats=dual_vertices*GRID-voxel_indices,
                     coords=torch.cat([torch.zeros_like(voxel_indices[:, :1]), voxel_indices], -1)).to(device)
    inter = x.replace(intersected).to(device)
    timings['dual_grid'] = time.monotonic()-tick
    tick = time.monotonic()
    _stage('shape_encode')
    encoder = _load(trellis_root/'models/trellis2-4b/ckpts/shape_enc_next_dc_f16c32_fp16', models).to(device)
    with torch.inference_mode():
        shape_slat = encoder(x, inter)
    del encoder, x, inter; gc.collect(); torch.cuda.empty_cache()
    timings['shape_encode'] = time.monotonic()-tick
    print('PIXAL_TEXTURE_TOKENS', int(shape_slat.coords.shape[0]), flush=True)
    tick = time.monotonic()
    _stage('shape_guides')
    decoder = _load(pixal_root/'models/pixal3d/ckpts/shape_dec_next_dc_f16c32_fp16', models).to(device)
    decoder.set_resolution(GRID)
    with torch.inference_mode():
        subs = _subdivision_guides(decoder, shape_slat)
    del decoder; gc.collect(); torch.cuda.empty_cache()
    timings['shape_guides'] = time.monotonic()-tick
    tick = time.monotonic()
    _stage('condition')
    if mode == 'PIXAL':
        from pixal3d.trainers.flow_matching.mixins.image_conditioned_proj import DinoV3ProjFeatureExtractor

        class OfflineCondition(DinoV3ProjFeatureExtractor):
            def _load_naf(self):
                if self.naf_model is None:
                    self.naf_model = torch.hub.load(str(pixal_root/'naf-source'), 'naf', source='local',
                                                    pretrained=False, device='cpu')
                    weights = torch.load(pixal_root/'models/naf_release.pth', map_location='cpu', weights_only=True)
                    self.naf_model.load_state_dict(weights, strict=True)
                    self.naf_model.eval().requires_grad_(False).to(next(self.model.parameters()).device)
        cond_model = OfflineCondition(model_name=str(pixal_root/'models/dinov3'), image_size=1024, grid_resolution=64,
                                      use_naf_upsample=True, naf_target_size=1024)
        cond_model.to(device)
        # Project only the occupied latent cells (same ProjGrid math and order);
        # the dense 64^3 grid doubled the condition stage's memory and spilled
        # past 12 GB into shared memory.
        c = shape_slat.coords.long()
        dense = cond_model.proj_grid.grid_points.reshape(64, 64, 64, 3)
        cond_model.proj_grid.grid_points = dense[c[:, 1], c[:, 2], c[:, 3]].contiguous()
        d = .5/math.tan(math.radians(FOV_DEGREES)/2)
        with torch.inference_mode():
            z_global, z_proj = cond_model([image], camera_angle_x=torch.tensor([math.radians(FOV_DEGREES)], device=device),
                                          distance=torch.tensor([d], device=device),
                                          mesh_scale=torch.tensor([1.], device=device))
            sparse = z_proj[0]
        cond = {'cond': {'global': z_global, 'proj': SparseTensor(feats=sparse, coords=shape_slat.coords)},
                'neg_cond': {'global': torch.zeros_like(z_global),
                             'proj': SparseTensor(feats=torch.zeros_like(sparse), coords=shape_slat.coords)}}
        flow_path = pixal_root/'models/pixal3d'/config['models']['tex_slat_flow_model_1024']
        sampler_desc = config['tex_slat_sampler']
    else:
        from pixal3d.modules.image_feature_extractor import DinoV3FeatureExtractor
        t2 = json.loads((trellis_root/'models/trellis2-4b/texturing_pipeline.json').read_text())['args']
        cond_model = DinoV3FeatureExtractor(str(pixal_root/'models/dinov3'), image_size=1024)
        cond_model.to(device)
        with torch.inference_mode():
            feature = cond_model([image])
        cond = {'cond': feature, 'neg_cond': torch.zeros_like(feature)}
        flow_path = trellis_root/'models/trellis2-4b'/t2['models']['tex_slat_flow_model_1024']
        sampler_desc = t2['tex_slat_sampler']
    cond_model.cpu() if hasattr(cond_model, 'cpu') else None
    del cond_model; gc.collect(); torch.cuda.empty_cache()
    timings['condition'] = time.monotonic()-tick
    tick = time.monotonic()
    _stage('texture_flow')
    flow = _load(flow_path, models).to(device)
    timings['flow_load'] = time.monotonic()-tick
    tick = time.monotonic()
    norm_s, norm_t = config['shape_slat_normalization'], config['tex_slat_normalization']
    s_mean = torch.tensor(norm_s['mean'])[None].to(device); s_std = torch.tensor(norm_s['std'])[None].to(device)
    concat = (shape_slat-s_mean)/s_std
    torch.manual_seed(seed)
    noise = concat.replace(feats=torch.randn(concat.coords.shape[0], flow.in_channels-concat.feats.shape[1]).to(device))
    sampler = getattr(samplers, sampler_desc['name'])(**sampler_desc['args'])
    params = dict(sampler_desc['params'], steps=steps)
    with torch.inference_mode():
        slat = sampler.sample(flow, noise, concat_cond=concat, **cond, **params, verbose=False).samples
    del flow; gc.collect(); torch.cuda.empty_cache()
    t_mean = torch.tensor(norm_t['mean'])[None].to(device); t_std = torch.tensor(norm_t['std'])[None].to(device)
    slat = slat*t_std+t_mean
    timings['texture_flow'] = time.monotonic()-tick
    tick = time.monotonic()
    _stage('texture_decode')
    tex_decoder = _load(pixal_root/'models/pixal3d/ckpts/tex_dec_next_dc_f16c32_fp16', models).to(device)
    with torch.inference_mode():
        pbr = tex_decoder(slat, guide_subs=subs)*.5+.5
    del tex_decoder, subs, slat; gc.collect(); torch.cuda.empty_cache()
    timings['texture_decode'] = time.monotonic()-tick
    return pbr, timings, int(shape_slat.coords.shape[0])


def sample_pbr(pbr, points):
    """Trilinear PBR voxel lookup; empty neighbours are renormalized via alpha."""
    import torch
    import flex_gemm
    result = []
    shape = torch.Size([1, pbr.feats.shape[1], GRID, GRID, GRID])
    for start in range(0, len(points), 2_000_000):
        grid = torch.from_numpy((points[start:start+2_000_000]+.5)*GRID).float().cuda().reshape(1, -1, 3)
        with torch.inference_mode():
            value = flex_gemm.ops.grid_sample.grid_sample_3d(pbr.feats, pbr.coords, shape=shape, grid=grid,
                                                             mode='trilinear')
        result.append(value.reshape(-1, value.shape[-1]).float().cpu().numpy())
    value = np.concatenate(result)
    alpha = value[:, 5:6]
    good = alpha[:, 0] > .2
    value[good, :5] /= alpha[good]
    return np.clip(value[:, :5], 0, 1), good


def bake(info, voxel_of, pbr, resolution, photo=None):
    mesh = info['working']
    vertices, faces = mesh['vertices'], mesh['faces']
    vertex_value, vertex_good = sample_pbr(pbr, voxel_of(vertices))
    seed, reachable = projection.propagate_surface(vertices, faces, vertex_value[:, :3], vertex_good)
    seed_mr, _ = projection.propagate_surface(vertices, faces, np.concatenate((vertex_value[:, 3:5],
                                                                            vertex_value[:, 3:4]), 1), vertex_good)
    rgb = np.zeros((resolution*resolution, 5), np.float32)
    occupied = np.zeros(len(rgb), bool)
    pixels_all, points_all, fill_all = [], [], []
    for pixels, ids, bary in projection.raster_batches(mesh['uv_sets']['ISBWorkUV'], None, (resolution, resolution)):
        pixels_all.append(pixels)
        points_all.append(np.einsum('ij,ijk->ik', bary, vertices[faces[ids]]).astype(np.float32))
        fill_all.append(np.concatenate((np.einsum('ij,ijk->ik', bary, seed[faces[ids]]),
                                        np.einsum('ij,ijk->ik', bary, seed_mr[faces[ids]])[:, :2]), 1))
    pixels = np.concatenate(pixels_all); points = np.concatenate(points_all); fill = np.concatenate(fill_all)
    value, good = sample_pbr(pbr, voxel_of(points))
    texel = np.where(good[:, None], value, fill)
    calibration = dict(applied=False)
    if photo is not None:
        texel[:, :3], calibration = calibrate_color(texel[:, :3], points, info, photo)
    rgb[pixels] = texel
    occupied[pixels] = True
    from scipy.ndimage import distance_transform_edt
    rgb = rgb.reshape(resolution, resolution, 5)
    mask = occupied.reshape(resolution, resolution)
    distance, nearest = distance_transform_edt(~mask, return_indices=True)
    gutter = (~mask) & (distance <= 8)
    rgb[gutter] = rgb[nearest[0][gutter], nearest[1][gutter]]
    return rgb, dict(texel_voxel_hit=float(good.mean()), vertex_voxel_hit=float(vertex_good.mean()),
                     metallic_mean=float(rgb[mask][:, 3].mean()), roughness_mean=float(rgb[mask][:, 4].mean()),
                     color_calibration=calibration)


def calibrate_color(color, points, info, photo):
    """Transfer the photo palette by generated-colour clusters, including the back."""
    camera, rgba = photo
    mesh = info['working']
    vertices, faces = mesh['vertices'], mesh['faces']
    tolerance = float(np.linalg.norm(np.ptp(vertices, axis=0)))*.003
    depth = projection.depth_buffer(vertices, faces, camera, (768, 768))
    uv, z = projection.project(points, camera)
    xy = np.clip((uv*768).astype(np.int64), 0, 767)
    seen = np.all((uv >= 0) & (uv <= 1), 1) & (z <= depth[xy[:, 1], xy[:, 0]]+tolerance)
    index = np.flatnonzero(seen)
    if len(index) < 2048:
        return color, dict(applied=False, reason='too few photographed texels')
    sample = projection.sample(rgba, uv[index])
    keep = sample[:, 3] > .98
    index, sample = index[keep], sample[keep]
    # Skip near-black/near-white photo pixels: shadows and highlights are lighting.
    photo_linear = projection.linear_rgb(np.clip(sample[:, :3], 0, 1))
    luma = photo_linear@np.array([.2126, .7152, .0722], np.float32)
    keep = (luma > .004) & (luma < .8)
    index, photo_linear = index[keep], photo_linear[keep]
    if len(index) < 2048:
        return color, dict(applied=False, reason='too few reliable photographed texels')
    if len(index) > 400000:
        index_sel = np.random.default_rng(0).choice(len(index), 400000, replace=False)
        index, photo_linear = index[index_sel], photo_linear[index_sel]
    generated = projection.linear_rgb(np.clip(color[index], 0, 1))
    # Per-material palette transfer: one global matrix cannot fix slate skin and
    # correct copper at once, and per-texel errors are dominated by detail noise.
    model = palette_transfer.fit(generated, photo_linear)
    if model is None:
        return color, dict(applied=False, reason='too few reliable photographed texels')
    result = np.clip(projection.srgb(palette_transfer.apply(model, projection.linear_rgb(np.clip(color, 0, 1)))), 0, 1)
    return result.astype(np.float32), dict(applied=True, **model['report'])


def write(info, manifest, directory, rgb, report):
    color = directory/'base_color.png'
    Image.fromarray(np.uint8(np.clip(rgb[::-1, :, :3], 0, 1)*255)).save(color)
    paths = dict(paint_base_color=color)
    for channel, index in (('metallic', 3), ('roughness', 4)):
        path = directory/f'{channel}.png'
        Image.fromarray(np.uint8(np.clip(rgb[::-1, :, index], 0, 1)*255), 'L').save(path)
        paths['paint_'+channel] = path
    materials = deepcopy(info['materials'])
    for material in materials:
        textures = material.setdefault('textures', {})
        textures['base_color'] = dict(resource='paint_base_color', uv_set='ISBWorkUV', color_space='sRGB')
        for channel in ('metallic', 'roughness'):
            textures[channel] = dict(resource='paint_'+channel, uv_set='ISBWorkUV', color_space='Non-Color')
            material[channel] = 1.
        material.update(vertex_color=False, base_color=[1., 1., 1., 1.])
    resources = {k: manifest.parent/v['file'] for k, v in info['resources'].items()}
    resources.update(paths)
    try:
        from . import normal_quality
    except ImportError:
        import normal_quality
    repaired, normal_report = normal_quality.repair_asset(info, manifest, directory)
    if repaired is not None:
        resources['baked_normal'] = repaired
    if normal_report is not None:
        report['normal_quality'] = normal_report
    report.update(channels=['base_color', 'metallic', 'roughness'], uv_set='ISBWorkUV', geometry_transform='none')
    provenance = dict(info['provenance'], paint_report=report)
    if provenance.get('refinement',{}).get('texture_state')=='awaiting_explicit_repaint':
        provenance['refinement']=dict(provenance['refinement'],texture_state='repainted')
    result = mesh_asset.write_asset(directory/'asset', source=info['source'], working=info['working'],
                                    materials=materials, source_materials=info.get('source_materials', info['materials']),
                                    resources=resources, provenance=provenance, coordinates=info['coordinates'],
                                    asset_id=info['asset_id'], parent_revision_id=info['revision_id'])
    checked = mesh_asset.read_asset(result)
    for key in ('topology', 'geometry', 'uv'):
        if checked['digests'][key] != info['digests'][key]:
            raise ValueError('Texturing changed '+key)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pixal-runtime', type=Path, required=True)
    parser.add_argument('--trellis-runtime', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--mode', choices=('PIXAL', 'TRELLIS2'), default='PIXAL')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--steps', type=int, default=12)
    parser.add_argument('--resolution', type=int, choices=(1024, 2048, 4096), default=2048)
    parser.add_argument('--no-calibrate', action='store_true', help='Keep the raw generated albedo palette')
    parser.add_argument('--resume-pbr', type=Path, help='Reuse pbr-voxels.npz of an identical earlier run')
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    started = time.monotonic()
    info = mesh_asset.read_asset(args.manifest)
    before = mesh_asset.sha256(args.manifest)
    report = dict(status='RUNNING', engine='PIXAL3D' if args.mode == 'PIXAL' else 'TRELLIS2',
                  manifest=str(args.manifest.resolve()), input_sha256=before, digests=info['digests'], seed=args.seed,
                  steps=args.steps, resolution=args.resolution, calibrate=not args.no_calibrate)
    save = lambda: (output/'result.json').write_text(json.dumps(report, indent=2, default=str), encoding='utf8')
    save()
    try:
        camera, ref = _front_camera(info)
        voxel, frame = placement(info['working']['vertices'], camera, args.mode)
        report['placement'] = frame
        tick = time.monotonic()
        image, cond_report = condition_image(info, args.manifest, camera, ref,
                                             voxel if args.mode == 'PIXAL' else placement(info['working']['vertices'], camera, 'PIXAL')[0])
        image.save(output/'condition.png')
        report['condition'] = dict(cond_report, seconds=time.monotonic()-tick)
        import torch
        _pixal_environment(args.pixal_runtime.resolve())
        from pixal3d.modules.sparse import SparseTensor
        identity = dict(input_sha256=before, mode=args.mode, seed=args.seed, steps=args.steps,
                        condition_sha256=mesh_asset.sha256(output/'condition.png'))
        if args.resume_pbr:
            cached = np.load(args.resume_pbr, allow_pickle=False)
            if json.loads(str(cached['identity'])) != identity:
                raise ValueError('Cached PBR voxels belong to a different input or setting')
            pbr = SparseTensor(feats=torch.from_numpy(cached['feats'].astype(np.float32)).cuda(),
                               coords=torch.from_numpy(cached['coords']).int().cuda())
            report.update(inference='CACHED_PBR', resumed_from=str(args.resume_pbr))
        else:
            torch.cuda.reset_peak_memory_stats()
            pbr, timings, tokens = generate(args.pixal_runtime.resolve(), args.trellis_runtime.resolve(), image, voxel,
                                            info['working']['faces'], args.mode, args.seed, args.steps)
            report.update(inference='RUN', stage_seconds=timings, latent_tokens=tokens,
                          torch_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                          torch_peak_reserved_bytes=torch.cuda.max_memory_reserved())
            np.savez(output/'pbr-voxels.npz', feats=pbr.feats.half().cpu().numpy(), coords=pbr.coords.cpu().numpy(),
                     identity=json.dumps(identity))
        basis = np.asarray(frame['basis']); center = np.asarray(frame['center']); scale = frame['scale']

        def voxel_of(points):
            local = (points @ basis.T-center)*scale
            if args.mode == 'TRELLIS2':
                local = np.stack((local[:, 0], -local[:, 2], local[:, 1]), 1)
            return local.astype(np.float32)
        tick = time.monotonic()
        photo = None
        if not args.no_calibrate:
            rgba = np.asarray(Image.open(args.manifest.parent/info['resources'][ref]['file']).convert('RGBA'),
                              np.float32)[::-1]/255
            photo = (camera, rgba)
        rgb, bake_report = bake(info, voxel_of, pbr, args.resolution, photo)
        report['bake'] = dict(bake_report, seconds=time.monotonic()-tick)
        result = write(info, args.manifest, output, rgb, report)
        report.update(status='PASS', output_manifest=str(result), seconds_total=time.monotonic()-started)
    except Exception as exc:
        report.update(status='FAILED', error=repr(exc))
        raise
    finally:
        report['source_unchanged'] = mesh_asset.sha256(args.manifest) == before
        save()
    print(report['status'], output, flush=True)


if __name__ == '__main__':
    main()
