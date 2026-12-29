"""Pixal3D image-to-3D generation (shape + native PBR) in its own CUDA worker.

Upstream Pixal3D pipeline (pixel-aligned projection conditioning) with official
sampling settings, MoGe-2 camera estimation when available, remeshed export at
the requested face budget and native PBR baked at the requested texture size.
The exported mesh keeps its own UV atlas as ISBWorkUV, so no Blender Smart UV
or re-projection runs afterwards.
"""
import gc
import json
import math
import os
from pathlib import Path
import sys
import threading
import time
import uuid

try:
    from . import pixal_prepare, multiview_inputs, mesh_asset, generation_stages, palette_transfer, view_projection as projection
except ImportError:
    import pixal_prepare, multiview_inputs, mesh_asset, generation_stages, palette_transfer
    import view_projection as projection

PROVIDER = 'PyTorchCUDA'
LAST_PROVIDER = None
LAST_MODEL = None
_LOCK = threading.Lock()
# quality -> (pipeline type, sampling steps for every stage)
QUALITY = {'FAST': ('1024_cascade', 8), 'HIGH': ('1024_cascade', 8), 'ULTRA': ('1536_cascade', 8)}
MANUAL_FOV = 20.


def parameters(values=None):
    defaults = dict(quality='HIGH', max_faces=500000, accelerator='auto', intra_op_threads=8, seed=42,
                    source_orientation=1, view_policy='ALL')
    if not isinstance(values or {}, dict) or set(values or {})-set(defaults):
        raise ValueError('未知 Pixal3D 参数')
    result = dict(defaults, **(values or {}))
    if result['quality'] not in QUALITY:
        raise ValueError('未知质量档')
    if result['view_policy'] not in ('ALL', 'FRONT'):
        raise ValueError('未知建模输入方式')
    for key, low, high in [('max_faces', 1000, mesh_asset.WORK_FACES), ('intra_op_threads', 1, 32), ('seed', 0, 2**31-1)]:
        if type(result[key]) is not int or not low <= result[key] <= high:
            raise ValueError('Pixal3D 参数超出范围：'+key)
    if result['accelerator'] != 'auto':
        raise ValueError('Pixal3D 需要 NVIDIA CUDA')
    return result


def preload_dependencies():
    import numpy  # noqa: F401
    import torch  # noqa: F401
    import scipy.sparse.linalg  # noqa: F401
    import scipy.spatial  # noqa: F401


def _environment(root):
    for path in (root/'source', root/'moge-source'):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    os.environ.setdefault('ATTN_BACKEND', 'sdpa')
    os.environ.setdefault('TRITON_CACHE_DIR', str(root/'triton-cache'))
    os.environ.setdefault('FLEX_GEMM_AUTOTUNE_CACHE_PATH', str(root/'source/autotune_cache.json'))


def _pipeline(root, multiview, pipeline_type, stage):
    """Upstream pipeline with one model resident at a time (low-VRAM path)."""
    import torch
    from accelerate import init_empty_weights
    from safetensors.torch import load
    from pixal3d import models
    from pixal3d.pipelines import Pixal3DImageTo3DPipeline, Pixal3DMVImageTo3DPipeline, samplers
    from pixal3d.trainers.flow_matching.mixins.image_conditioned_proj import (
        DinoV3ProjFeatureExtractor, DinoV3ProjMultiViewFeatureExtractor)

    class LazyModel(torch.nn.Module):
        def __init__(self, name, factory, constants=None):
            super().__init__()
            for key, value in dict(_name=name, _factory=factory, _model=None, _constants=constants or {}, _settings={}).items():
                object.__setattr__(self, key, value)

        def _load(self):
            if self._model is None:
                stage(self._name)
                with torch.random.fork_rng(devices=[0]):
                    model = self._factory().eval()
                for name, value in self._settings.items():
                    model.set_resolution(value) if name == '_resolution' else setattr(model, name, value)
                object.__setattr__(self, '_model', model)
            return self._model

        def __getattr__(self, name):
            if name in self._settings:
                return self._settings[name]
            if name in self._constants:
                return self._constants[name]
            return getattr(self._load(), name)

        def __setattr__(self, name, value):
            self._settings[name] = value
            if self._model is not None:
                setattr(self._model, name, value)

        def eval(self):
            return self

        def parameters(self, recurse=True):
            return self._load().parameters(recurse=recurse)

        def named_parameters(self, prefix='', recurse=True, remove_duplicate=True):
            return self._load().named_parameters(prefix=prefix, recurse=recurse, remove_duplicate=remove_duplicate)

        def to(self, device):
            self._load().to(device)
            return self

        def cpu(self):
            object.__setattr__(self, '_model', None)
            gc.collect()
            torch.cuda.empty_cache()
            return self

        def set_resolution(self, value):
            self._settings['_resolution'] = value
            if self._model is not None:
                self._model.set_resolution(value)

        def __call__(self, *values, **options):
            return self._load()(*values, **options)

    base = DinoV3ProjMultiViewFeatureExtractor if multiview else DinoV3ProjFeatureExtractor

    class OfflineCondition(base):
        def _load_naf(self):
            if self.naf_model is None:
                self.naf_model = torch.hub.load(str(root/'naf-source'), 'naf', source='local', pretrained=False, device='cpu')
                self.naf_model.load_state_dict(torch.load(root/'models/naf_release.pth', map_location='cpu', weights_only=True),
                                               strict=True)
                self.naf_model.eval().requires_grad_(False).to(next(self.model.parameters()).device)

    def load_model(path):
        config = json.loads(Path(str(path)+'.json').read_text())
        with init_empty_weights(include_buffers=False):
            model = getattr(models, config['name'])(**config['args'])
        expected = model.state_dict()
        weights = load(Path(str(path)+'.safetensors').read_bytes())
        weights = {k: v.to(dtype=expected[k].dtype) if k in expected else v for k, v in weights.items()}
        model.load_state_dict(weights, strict=True, assign=True)
        if any(t.is_meta for t in list(model.parameters())+list(model.buffers())):
            raise ValueError('Pixal3D 权重未完整加载')
        return model

    config = json.loads((root/'models/pixal3d'/('pipeline_mv.json' if multiview else 'pipeline.json')).read_text())['args']
    loaded = {}
    for name, relative in config['models'].items():
        path = root/'models/pixal3d'/relative
        constants = {k: v for k, v in json.loads(Path(str(path)+'.json').read_text())['args'].items()
                     if k in ('resolution', 'in_channels')}
        loaded[name] = LazyModel(name, lambda p=path: load_model(p), constants)
    conditions = {}
    for name, size, grid, naf in [('ss', 512, 16, 0), ('shape_512', 512, 32, 512), ('shape_1024', 1024, 64, 512),
                                  ('tex_1024', 1024, 64, 1024)]:
        options = dict(model_name=str(root/'models/dinov3'), image_size=size, grid_resolution=grid,
                       use_naf_upsample=bool(naf), naf_target_size=naf or None)
        if multiview:
            options['multiview_fusion'] = 'average'
        conditions['image_cond_model_'+name] = LazyModel('condition_'+name, lambda kw=options: OfflineCondition(**kw),
                                                         dict(image_size=size, grid_resolution=grid))
    kwargs = {}
    for name in ('sparse_structure_sampler', 'shape_slat_sampler', 'tex_slat_sampler'):
        kwargs[name] = getattr(samplers, config[name]['name'])(**config[name]['args'])
        kwargs[name+'_params'] = config[name]['params']
    for name in ('shape_slat_normalization', 'tex_slat_normalization'):
        kwargs[name] = config[name]
    cls = Pixal3DMVImageTo3DPipeline if multiview else Pixal3DImageTo3DPipeline
    pipe = cls(models=loaded, **kwargs, **conditions, rembg_model=None, low_vram=True, default_pipeline_type=pipeline_type)
    pipe.to(torch.device('cuda'))
    return pipe


def _preprocess(image):
    """Upstream single-view crop (1.1x square around alpha>0.8), black background; also return the crop box."""
    import numpy as np
    from PIL import Image
    rgba = image.convert('RGBA')
    scale = min(1., 1024/max(rgba.size))
    if scale < 1:
        rgba = rgba.resize((int(rgba.width*scale), int(rgba.height*scale)), Image.Resampling.LANCZOS)
    alpha = np.asarray(rgba)[:, :, 3]
    ys, xs = np.nonzero(alpha > .8*255)
    if not len(xs):
        raise ValueError('主图没有可用前景')
    cx, cy = (xs.min()+xs.max())/2, (ys.min()+ys.max())/2
    size = int(max(xs.max()-xs.min(), ys.max()-ys.min())*1.1)
    box = (cx-size//2, cy-size//2, cx+size//2, cy+size//2)
    crop = rgba.crop(box)
    data = np.asarray(crop).astype(np.float32)/255
    rgb = data[:, :, :3]*data[:, :, 3:4]
    return Image.fromarray(np.uint8(np.clip(rgb, 0, 1)*255)), crop, dict(box=[float(v) for v in box], input_scale=scale)


def _full_crop(image, report):
    """The same square crop as _preprocess, taken from the full-resolution input."""
    scale = report['input_scale']
    return image.convert('RGBA').crop(tuple(int(round(v/scale)) for v in report['box']))


def _square(image):
    from PIL import Image
    side=max(image.size)
    square=Image.new('RGBA',(side,side),(0,0,0,0))
    square.alpha_composite(image.convert('RGBA'),((side-image.width)//2,(side-image.height)//2))
    return square


def _camera(root, image, report):
    """MoGe-2 field of view as upstream; fall back to a fixed 20 degrees."""
    import numpy as np
    import torch
    try:
        from moge.model.v2 import MoGeModel
        model = MoGeModel.from_pretrained(str(root/'models/moge/model.pt')).to('cuda').eval()
        try:
            tensor = torch.from_numpy(np.asarray(image.convert('RGB'), np.float32)/255).permute(2, 0, 1).cuda()
            with torch.no_grad():
                intrinsics = model.infer(tensor)['intrinsics'].squeeze().cpu().numpy()
            fov = 2*math.atan(1/(2*float(intrinsics[0, 0])))
            if not math.radians(5) <= fov <= math.radians(90):
                raise ValueError('MoGe field of view out of range')
            report.update(camera='moge-2', fov_degrees=math.degrees(fov))
        finally:
            del model
            torch.cuda.empty_cache()
    except Exception as exc:  # camera estimation is an improvement, never a hard requirement
        fov = math.radians(MANUAL_FOV)
        report.update(camera='manual', fov_degrees=MANUAL_FOV, camera_fallback=str(exc)[:300])
    return dict(camera_angle_x=fov, distance=.5/math.tan(fov/2), mesh_scale=1.)


PHOTO_FACING = (.25, .65)   # smoothstep on cos(normal, view ray) for the photo blend
PAIR_WEIGHT = .5            # only clearly head-on texels train the palette


def _neighbourhood(values, radius, reduce):
    import numpy as np
    result = values.copy()
    for dy in range(-radius, radius+1):
        for dx in range(-radius, radius+1):
            if dy or dx:
                result = reduce(result, np.roll(np.roll(values, dy, 0), dx, 1))
    return result


def _match_photo(vertices, faces, uv, texture, photo, distance, size=1024, strength=1.):
    """Match the palette without copying photo features onto the generated UV.

    Camera-visible pairs supply colour statistics only. ``strength`` is kept
    for old callers; it can no longer enable a photographic overlay.
    """
    import numpy as np
    from PIL import Image
    d = distance
    eye = np.array([0., 0., d])
    denom = d-vertices[:, 2]
    screen = np.stack((.5+d*vertices[:, 0]/denom, .5-d*vertices[:, 1]/denom), 1)
    depth = np.full(size*size, np.inf, np.float32)
    for pixels, ids, bary in projection.raster_batches(screen, faces, (size, size)):
        np.minimum.at(depth, pixels, np.einsum('ij,ij->i', bary, denom[faces[ids]]).astype(np.float32))
    depth = depth.reshape(size, size)
    full = np.asarray(photo.convert('RGBA'), np.float32)/255
    small = np.asarray(photo.convert('RGBA').resize((size, size), Image.Resampling.LANCZOS), np.float32)/255
    finite = np.where(np.isfinite(depth), depth, 1e3).astype(np.float32)
    jump = _neighbourhood(finite, 2, np.maximum)-_neighbourhood(finite, 2, np.minimum)
    trusted = (_neighbourhood(small[:, :, 3], 2, np.minimum) > .98) & (jump < .02)
    height, width = texture.shape[:2]
    tex = np.asarray(texture, np.float32)[::-1].reshape(-1, 3)/255   # raster rows follow v upward
    tri = vertices[faces]
    normals = np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1)[:, None], 1e-12)
    weight = np.zeros(height*width, np.float32)
    photo_rgb = np.zeros((height*width, 3), np.float32)
    for pixels, ids, bary in projection.raster_batches(uv, None, (height, width)):
        points = np.einsum('ij,ijk->ik', bary, tri[ids])
        ray = eye-points
        facing = np.einsum('ij,ij->i', normals[ids], ray)/np.maximum(np.linalg.norm(ray, axis=1), 1e-12)
        den = d-points[:, 2]
        position = np.stack((.5+d*points[:, 0]/den, .5-d*points[:, 1]/den), 1)
        xy = np.clip((position*size).astype(np.int64), 0, size-1)
        ok = (facing > PHOTO_FACING[0]) & (den <= depth[xy[:, 1], xy[:, 0]]+.004) & trusted[xy[:, 1], xy[:, 0]]
        if not ok.any():
            continue
        w = np.clip((facing[ok]-PHOTO_FACING[0])/(PHOTO_FACING[1]-PHOTO_FACING[0]), 0, 1)
        target = pixels[ok]
        weight[target] = w*w*(3-2*w)
        photo_rgb[target] = projection.sample(full[:, :, :3], np.clip(position[ok], 0, 1))
    pick = weight > PAIR_WEIGHT
    generated, target = projection.linear_rgb(tex[pick]), projection.linear_rgb(photo_rgb[pick])
    luma = target@np.array([.2126, .7152, .0722], np.float32)
    keep = (luma > .004) & (luma < .8)
    model = palette_transfer.fit(generated[keep], target[keep])
    if model is None:
        return texture, dict(applied=False, reason='too few photographed texels', pairs=int(keep.sum()))
    moved = palette_transfer.apply(model, projection.linear_rgb(tex)).reshape(height, width, 3)
    result = np.clip(projection.srgb(moved), 0, 1)
    result = np.uint8(np.round(result*255))[::-1]
    return np.ascontiguousarray(result), dict(applied=True, palette=model['report'], photo_strength=0.,
                                              photo_texels=0, head_on_texels=int(pick.sum()),
                                              photo_size=list(photo.size), facing=list(PHOTO_FACING))


def _generate_shape(input_path, output_directory, runtime_root, params=None, progress=lambda *_: None,
                    cancel=lambda: False, appearance_path=None):
    import numpy as np
    import torch
    from PIL import Image
    global LAST_PROVIDER, LAST_MODEL
    if not _LOCK.acquire(blocking=False):
        raise RuntimeError('Pixal3D 正在运行')
    pipe = None
    try:
        params = parameters(params)

        def check():
            if cancel():
                raise InterruptedError('生成已取消')
        check(); started = time.perf_counter()
        root = Path(runtime_root).absolute()
        progress('verify_runtime', {})
        info = pixal_prepare.verify_runtime(root)
        _environment(root)
        import o_voxel
        settings = multiview_inputs.read(input_path)['settings']
        texture_size = int(settings.get('texture_resolution', 2048))
        texture_on = bool(settings.get('texture', True))
        output = mesh_asset.no_links(output_directory); output.mkdir(parents=True, exist_ok=True)
        data, images, views, resources = multiview_inputs.prepare_images(input_path, output/'inputs', progress, cancel)
        available = list(multiview_inputs.ordered_views(images))
        multiview = (params['view_policy'] == 'ALL' and len(images) == 4
                     and len({tuple(images[v].size) for v in images}) == 1)
        if multiview:
            pixal_prepare.verify_runtime(root, multiview=True)
        shape_views = available if multiview else ['front']
        views = {name: views[name] for name in shape_views}
        used = {value for view in views.values() for key, value in view.items() if key in ('resource', 'original_resource')}
        resources = {key: path for key, path in resources.items() if key in used}
        input_digest = mesh_asset.sha256(input_path)
        if not torch.cuda.is_available():
            raise RuntimeError('没有可用的 NVIDIA CUDA')
        torch.set_num_threads(params['intra_op_threads'])
        torch.cuda.reset_peak_memory_stats()
        pipeline_type, steps = QUALITY[params['quality']]
        stages = ['sparse_structure_flow_model', 'sparse_structure_decoder', 'shape_slat_flow_model_512', 'shape_slat_decoder',
                  'shape_slat_flow_model_1024', 'tex_slat_flow_model_1024', 'tex_slat_decoder']
        seen = []

        def stage(name):
            check()
            if name in stages and name not in seen:
                seen.append(name)
                progress('infer_generate', dict(completed=len(seen), total=len(stages), provider=PROVIDER,
                                                detail='Pixal3D '+name))
        progress('load_model', {})
        pipe = _pipeline(root, multiview, pipeline_type, stage)
        camera_report = {}
        front, crop, crop_report = _preprocess(images['front'])
        photo=_full_crop(images['front'],crop_report)
        if multiview:
            # Camera, conditioning and photo projection must use the identical canvas.
            photo=_square(images['front'])
            rgba=np.asarray(photo,np.float32)/255
            front=Image.fromarray(np.uint8(np.clip(rgba[:,:,:3]*rgba[:,:,3:4],0,1)*255))
        camera = _camera(root, front, camera_report)
        run_args = dict(seed=params['seed'], pipeline_type=pipeline_type, return_latent=True,
                        sparse_structure_sampler_params=dict(steps=steps), shape_slat_sampler_params=dict(steps=steps),
                        tex_slat_sampler_params=dict(steps=steps))
        infer_started = time.perf_counter()
        with torch.inference_mode():
            if not multiview:
                result, latents = pipe.run(front, camera_params=camera, preprocess_image=False, **run_args)
            else:
                ordered = [images[v] for v in multiview_inputs.VIEWS]
                def condition(image, size):
                    rgba = np.asarray(_square(image).resize((size, size), Image.Resampling.LANCZOS)).astype(np.float32)/255
                    return torch.from_numpy((rgba[:, :, :3]*rgba[:, :, 3:4]).copy()).permute(2, 0, 1)
                d = camera['distance']
                front_pose = np.array([[1, 0, 0, 0], [0, 0, -1, -d], [0, 1, 0, 0], [0, 0, 0, 1]], np.float32)
                poses = []
                # Plugin convention: Left is seen from the main image's left (camera at -X).
                for angle in (0, -math.pi/2, math.pi, math.pi/2):
                    c, s = math.cos(angle), math.sin(angle)
                    poses.append(np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], np.float32)@front_pose)
                payload = dict(images={size: torch.stack([condition(im, size) for im in ordered])[None] for size in (512, 1024)},
                               camera_angle_x=torch.full((1, 4), camera['camera_angle_x']),
                               camera_distance=torch.full((1, 4), d), transform_matrix=torch.tensor(np.array(poses))[None],
                               mesh_scale=1.)
                result, latents = pipe.run_mv(payload, **run_args)
        torch.cuda.synchronize(); check()
        mesh = result[0]; grid = int(latents[2])
        timing = dict(load_and_infer_seconds=time.perf_counter()-infer_started, total_seconds=time.perf_counter()-started)
        for model in list(pipe.models.values()):
            model.cpu()
        progress('extract_mesh', dict(detail='Pixal3D 导出网格与 PBR', resolution=grid))
        export_started = time.perf_counter()
        glb = o_voxel.postprocess.to_glb(vertices=mesh.vertices, faces=mesh.faces, attr_volume=mesh.attrs, coords=mesh.coords,
                                         attr_layout=pipe.pbr_attr_layout, grid_size=grid, aabb=[[-.5, -.5, -.5], [.5, .5, .5]],
                                         decimation_target=params['max_faces'], texture_size=texture_size, remesh=True,
                                         remesh_band=1, remesh_project=0)
        timing['export_seconds'] = time.perf_counter()-export_started
        raw_faces = int(len(mesh.faces))
        del result, mesh, latents
        pipe = None; gc.collect(); torch.cuda.empty_cache(); check()
        # to_glb converts Z-up to Y-up, but Pixal's native frame is already
        # x-right, y-up, z-toward-camera (the project frame): undo the swap.
        exported = np.asarray(glb.vertices, np.float64)
        native = np.stack((exported[:, 0], -exported[:, 2], exported[:, 1]), 1)
        faces = np.asarray(glb.faces, np.int64)
        uv = np.asarray(glb.visual.uv, np.float32)
        corner_uv = uv[faces]
        key = np.round(native*2**20).astype(np.int64)
        _, first, inverse = np.unique(key, axis=0, return_index=True, return_inverse=True)
        merged = native[first]; faces = inverse.reshape(-1)[faces].astype('<i4')
        tri = merged[faces]; area = np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0])
        keep = np.einsum('ij,ij->i', area, area) > 0
        faces, corner_uv, area = faces[keep], corner_uv[keep], area[keep]
        vertex_normals = np.zeros_like(merged)
        for side in range(3):
            np.add.at(vertex_normals, faces[:, side], area)
        length = np.linalg.norm(vertex_normals, axis=1)
        vertex_normals /= np.maximum(length[:, None], 1e-12)
        face_normals = area/np.maximum(np.linalg.norm(area, axis=1)[:, None], 1e-30)
        corner_normals = vertex_normals[faces]
        # Thin opposite-facing sheets cancel their vertex normal; use the face normal there.
        weak = length[faces] < 1e-10
        corner_normals[weak] = np.repeat(face_normals[:, None], 3, axis=1)[weak]
        corner_normals /= np.maximum(np.linalg.norm(corner_normals, axis=2)[:, :, None], 1e-30)
        calibration = dict(applied=False, reason='texture off')
        material = dict(base_color=[.7, .7, .7, 1.], roughness=.5)
        if texture_on:
            pbr = glb.visual.material
            base = np.asarray(pbr.baseColorTexture.convert('RGB'))
            mr = np.asarray(pbr.metallicRoughnessTexture.convert('RGB'))
            check()
            base, calibration = _match_photo(native, np.asarray(glb.faces, np.int64)[keep], corner_uv, base,
                                             photo, camera['distance'])
            for name, image in (('pixal_base_color', Image.fromarray(base)), ('pixal_roughness', Image.fromarray(mr[:, :, 1], 'L')),
                                ('pixal_metallic', Image.fromarray(mr[:, :, 2], 'L'))):
                path = output/f'{name}.png'; image.save(path); resources[name] = path
            material = dict(base_color=[1., 1., 1., 1.], roughness=1., metallic=1., textures=dict(
                base_color=dict(resource='pixal_base_color', uv_set='ISBWorkUV', color_space='sRGB'),
                roughness=dict(resource='pixal_roughness', uv_set='ISBWorkUV', color_space='Non-Color'),
                metallic=dict(resource='pixal_metallic', uv_set='ISBWorkUV', color_space='Non-Color')))
        center = (merged.min(0)+merged.max(0))*.5
        scale = 1/max(float(np.ptp(merged, axis=0).max()), 1e-8)
        points = ((merged-center)*scale).astype('<f4')
        transform = np.eye(4); transform[:3, :3] *= scale; transform[:3, 3] = -center*scale
        surface = dict(vertices=points, faces=faces, material_indices=np.zeros(len(faces), np.int32),
                       uv_sets={'ISBWorkUV': corner_uv.astype('<f4')}, normals=corner_normals.astype('<f4'))
        timing.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(), peak_reserved_bytes=torch.cuda.max_memory_reserved())
        effective = dict(params, pipeline_type=pipeline_type, steps=steps, grid_resolution=grid, texture_size=texture_size,
                         export='upstream to_glb remesh band 1 project 0', raw_faces=raw_faces, exported_faces=int(len(faces)),
                         multiview=multiview)
        provenance = dict(backend='pixal', provider=PROVIDER, model_id=info['model_id'], model_revision=info['model_revision'],
                          model_sha256=info['model_sha256'], code_revision=info['source_revision'], requested_params=params,
                          effective_params=effective, input_file_sha256=input_digest, input_sha256=input_digest,
                          input_size=list(images['front'].size), views=views, shape_views=shape_views,
                          model_received_views=[dict(view_indices=[multiview_inputs.VIEW_INDEX[v] for v in shape_views])],
                          input_available_views=available, view_policy=params['view_policy'], input_digest=data['input_digest'],
                          draft_id=data['draft_id'], draft_revision=data['revision'],
                           preprocessing=(dict(kind='shared_square_black',size=list(photo.size)) if multiview else
                                          dict(kind='upstream_pixal_crop_1_1_black', **crop_report)), camera=camera_report,
                          color_calibration=calibration, timing=timing, native_to_object=transform.tolist(),
                          work_mesh=dict(method='Pixal3D upstream remesh + atlas', faces=int(len(faces))))
        check()
        if mesh_asset.sha256(input_path) != input_digest:
            raise ValueError('生成期间输入改变')
        manifest = mesh_asset.write_asset(output/uuid.uuid4().hex, source=surface, working=surface, materials=[material],
                                          source_materials=[material], resources=resources, provenance=provenance,
                                          coordinates=dict(handedness='right', axes='x-right,y-up,z-towards-viewer',
                                                           units='normalized-object',
                                                           transform_chain=[dict(native_to_object=transform.tolist(),
                                                                                 kind='fixed-axis-uniform-scale')]),
                                          cancel=cancel)
        LAST_PROVIDER, LAST_MODEL = PROVIDER, (info['model_id'], info['model_revision'])
        return str(manifest)
    finally:
        pipe = None
        gc.collect()
        if torch.cuda.is_initialized():
            torch.cuda.empty_cache()
        _LOCK.release()


def run_shape(input_path, output_directory, runtime_root, params=None, progress=lambda *_: None,
              cancel=lambda: False, appearance_path=None):
    """Run the CUDA generation in a child process of the same Python.

    The worker thread hosting the protocol stays free; native CUDA/Triton
    extensions load on the child's main thread and all GPU memory is returned
    when it exits. Cancelling terminates the child.
    """
    import subprocess
    global LAST_PROVIDER, LAST_MODEL
    params = parameters(params)
    output = mesh_asset.no_links(output_directory); output.mkdir(parents=True, exist_ok=True)
    request = dict(input=str(input_path), output=str(output), runtime=str(runtime_root), params=params)
    (output/'pixal-request.json').write_text(json.dumps(request), encoding='utf8')
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith('PYTHON')}
    env.update(PYTHONUTF8='1', PYTHONDONTWRITEBYTECODE='1')
    command = [sys.executable, '-u', '-B', str(Path(__file__).resolve()), '--child', str(output/'pixal-request.json')]
    with (output/'pixal-stderr.log').open('wb') as stderr:
        child = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=stderr, stdin=subprocess.DEVNULL, env=env,
                                 cwd=str(output), creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        lines = []
        reader = threading.Thread(target=lambda: lines.extend(iter(child.stdout.readline, b'')), daemon=True)
        reader.start()
        manifest = None; seen = 0; last = time.monotonic()
        try:
            while True:
                if cancel():
                    raise InterruptedError('生成已取消')
                while seen < len(lines):
                    line = lines[seen].decode('utf8', errors='replace').strip(); seen += 1
                    if line.startswith('PIXAL_PROGRESS '):
                        stage, detail = json.loads(line[len('PIXAL_PROGRESS '):])
                        progress(stage, detail); last = time.monotonic()
                    elif line.startswith('PIXAL_RESULT '):
                        manifest = line[len('PIXAL_RESULT '):]
                if child.poll() is not None and not reader.is_alive():
                    break
                if time.monotonic()-last > 20:
                    progress('infer_generate', dict(detail='Pixal3D 生成中')); last = time.monotonic()
                time.sleep(.1)
        finally:
            if child.poll() is None:
                child.kill(); child.wait(30)
    if child.returncode or not manifest:
        tail = (output/'pixal-stderr.log').read_bytes()[-3000:].decode('utf8', errors='replace')
        raise RuntimeError('Pixal3D 生成失败：'+tail)
    manifest = mesh_asset.no_links(Path(manifest))
    if not manifest.is_relative_to(output):
        raise ValueError('Pixal3D 结果越出输出目录')
    info = mesh_asset.read_asset(manifest)['provenance']
    LAST_PROVIDER, LAST_MODEL = info['provider'], (info['model_id'], info['model_revision'])
    return str(manifest)


def _child(request_path):
    request = json.loads(Path(request_path).read_text(encoding='utf8'))

    def report(stage, detail):
        print('PIXAL_PROGRESS '+json.dumps([stage, detail], ensure_ascii=False, default=str), flush=True)
    manifest = _generate_shape(Path(request['input']), Path(request['output']), Path(request['runtime']),
                               params=request['params'], progress=report)
    print('PIXAL_RESULT '+str(manifest), flush=True)


def run_generate_stages(input_path, output_directory, runtime_root, params=None, progress=lambda *_: None,
                        cancel=lambda: False, resume_job=None, blender_executable=None, appearance_path=None):
    """Pixal's exported mesh already carries the working atlas and PBR; later stages retain it."""
    output = mesh_asset.no_links(output_directory)
    jobs_root, job_id = output.parent.parent, output.parent.name
    params = parameters(params)

    def shape(upstream, directory):
        return Path(run_shape(input_path, directory, runtime_root, params=params, progress=progress, cancel=cancel))

    def retain(upstream, directory):
        mesh_asset.read_asset(upstream)
        return upstream
    settings = dict(shape=dict(params=params, input_sha256=mesh_asset.sha256(input_path),
                               source_program_sha256=mesh_asset.sha256(Path(__file__))),
                    mesh_uv=dict(retained=True), appearance=dict(retained=True))
    manifest = generation_stages.run(jobs_root, job_id, dict(shape=shape, mesh_uv=retain, appearance=retain, validate=retain),
                                     resume=resume_job, settings=settings, cancel=cancel, progress=progress)
    if not Path(manifest).is_relative_to(output):
        try:
            from . import generation_pipeline
        except ImportError:
            import generation_pipeline
        manifest = generation_pipeline._materialize(manifest, output/'restored', cancel)
    info = mesh_asset.read_asset(manifest)['provenance']
    global LAST_PROVIDER, LAST_MODEL
    LAST_PROVIDER, LAST_MODEL = info['provider'], (info['model_id'], info['model_revision'])
    return str(manifest)


def run_generate(*args, **kwargs):
    return run_generate_stages(*args, **kwargs)


def close_sessions(*args, **kwargs):
    return None


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == '--child':
        _child(sys.argv[2])
    else:
        raise SystemExit('usage: pixal_inference.py --child request.json')
