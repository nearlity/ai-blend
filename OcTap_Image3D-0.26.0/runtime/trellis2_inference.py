"""TRELLIS.2 native mesh/PBR through a cancellable, isolated CUDA child."""
import gc
import json
import os
from pathlib import Path
import sys
import threading
import time
import uuid
try:
    from . import trellis2_prepare, multiview_inputs, mesh_asset, generation_stages
except ImportError:
    import trellis2_prepare, multiview_inputs, mesh_asset, generation_stages
PROVIDER = 'PyTorchCUDA'
LAST_PROVIDER = LAST_MODEL = None
QUALITY = {'FAST': ('512', 8), 'HIGH': ('1024_cascade', 8), 'ULTRA': ('1536_cascade', 8)}
def parameters(values=None):
    defaults = dict(quality='HIGH', max_faces=500000, accelerator='auto', intra_op_threads=8, seed=12345,
                    source_orientation=1, view_policy='ALL')
    if not isinstance(values or {}, dict) or set(values or {})-set(defaults):
        raise ValueError('未知 TRELLIS.2 参数')
    result = dict(defaults, **(values or {}))
    if result['quality'] not in QUALITY:
        raise ValueError('未知质量档')
    if result['view_policy'] not in ('ALL', 'FRONT'):
        raise ValueError('未知建模输入方式')
    for key, low, high in [('max_faces', 1000, mesh_asset.WORK_FACES), ('intra_op_threads', 1, 32), ('seed', 0, 2**31-1)]:
        if type(result[key]) is not int or not low <= result[key] <= high:
            raise ValueError('TRELLIS.2 参数超出范围：'+key)
    if result['accelerator'] != 'auto':
        raise ValueError('TRELLIS.2 需要 NVIDIA CUDA')
    return result


def preload_dependencies():
    import numpy  # noqa: F401
    import torch  # noqa: F401
    import scipy.sparse.linalg  # noqa: F401
    import scipy.spatial  # noqa: F401


def pipeline(paths, pipeline_type, stage):
    import torch
    from accelerate import init_empty_weights
    from safetensors.torch import load
    from trellis2 import models
    from trellis2.pipelines import Trellis2ImageTo3DPipeline, samplers
    from trellis2.modules.image_feature_extractor import DinoV3FeatureExtractor

    class Lazy(torch.nn.Module):
        def __init__(self, name, factory, constants=None):
            super().__init__()
            for key, value in dict(_factory=factory, _model=None, _name=name, _settings={}, _constants=constants or {}).items():
                object.__setattr__(self, key, value)
        def _load(self):
            if self._model is None:
                stage(self._name)
                with torch.random.fork_rng(devices=[0]):
                    model = self._factory()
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
        def __call__(self, *args, **kwargs):
            return self._load()(*args, **kwargs)

    def load_model(path):
        config = json.loads(path.with_suffix('.json').read_text())
        with init_empty_weights(include_buffers=False):
            model = getattr(models, config['name'])(**config['args'])
        expected = model.state_dict()
        # Read once sequentially as the existing Pixal worker does. Memory-mapped
        # page faults on the local model disk dominated the first two trials.
        weights = load(path.with_suffix('.safetensors').read_bytes())
        weights = {key: value.to(expected[key].dtype) if key in expected else value for key, value in weights.items()}
        # Upstream from_pretrained uses strict=False. Keep stricter validation here:
        # only the analytically constructed position cache may be absent.
        for key in set(expected) - set(weights):
            if key == 'rope_phases' and config['name'] == 'SparseStructureFlowModel':
                from trellis2.modules.attention import RotaryPositionEmbedder
                embedder = RotaryPositionEmbedder(model.model_channels // model.num_heads, 3)
                coords = torch.stack(torch.meshgrid(*[torch.arange(model.resolution)] * 3, indexing='ij'), -1).reshape(-1, 3)
                weights[key] = embedder(coords)
        model.load_state_dict(weights, strict=True, assign=True)
        if any(t.is_meta for t in list(model.parameters()) + list(model.buffers())):
            raise ValueError('Incomplete model loading')
        if config['name'] in ('FlexiDualGridVaeDecoder', 'SparseUnetVaeDecoder'):
            try:
                from . import trellis2_memory
            except ImportError:
                import trellis2_memory
            trellis2_memory.configure(model)
        return model.eval()

    cfg = json.loads((paths['models'] / 'pipeline.json').read_text())['args']
    loaded = {}
    model_paths = {}
    for name, relative in cfg['models'].items():
        if pipeline_type == '512' and name.endswith('_1024'):
            continue
        if name == 'sparse_structure_decoder':
            path = paths['sparse'] / 'ckpts/ss_dec_conv3d_16l8_fp16'
        elif name == 'shape_slat_decoder':
            path = paths['pixal'] / 'models/pixal3d' / relative
        elif name.startswith('tex_'):
            path = paths['texture'] / relative
        else:
            path = paths['models'] / relative
        constants = {key: value for key, value in json.loads(path.with_suffix('.json').read_text())['args'].items()
                     if key in ('resolution', 'in_channels')}
        loaded[name] = Lazy(name, lambda p=path: load_model(p), constants)
        model_paths[name] = str(path)
    kwargs = {}
    for name in ('sparse_structure_sampler', 'shape_slat_sampler', 'tex_slat_sampler'):
        kwargs[name] = getattr(samplers, cfg[name]['name'])(**cfg[name]['args'])
        kwargs[name+'_params'] = cfg[name]['params']
    for name in ('shape_slat_normalization', 'tex_slat_normalization'):
        kwargs[name] = cfg[name]
    cond = Lazy('dinov3', lambda: DinoV3FeatureExtractor(str(paths['pixal'] / 'models/dinov3')))
    pipe = Trellis2ImageTo3DPipeline(models=loaded, **kwargs, image_cond_model=cond,
                                    rembg_model=None, low_vram=True, default_pipeline_type=pipeline_type)
    pipe.to(torch.device('cuda'))
    return pipe, model_paths

def _generate_shape(input_path, output_directory, runtime_root, params=None, progress=lambda *_: None,
                    cancel=lambda: False, appearance_path=None):
    import numpy as np
    import torch
    from PIL import Image
    global LAST_PROVIDER, LAST_MODEL
    params = parameters(params)
    started = time.perf_counter()
    info = trellis2_prepare.verify_runtime(runtime_root, full=True, cancel=cancel, progress=progress)
    paths = trellis2_prepare.paths(runtime_root)
    sys.path.insert(0, str(paths['source']))
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', ATTN_BACKEND='sdpa',
        TRITON_CACHE_DIR=str(Path(runtime_root)/'triton-cache'),
        TORCHINDUCTOR_CACHE_DIR=str(Path(runtime_root)/'inductor-cache'),
        FLEX_GEMM_AUTOTUNE_CACHE_PATH=str(paths['pixal']/'source/autotune_cache.json'))
    from trellis2.modules.sparse import config
    config.set_attn_backend('sdpa')
    import o_voxel
    output = mesh_asset.no_links(output_directory); output.mkdir(parents=True, exist_ok=True)
    data, images, views, resources = multiview_inputs.prepare_images(input_path, output/'inputs', progress, cancel)
    if len(images) != 1:
        raise ValueError('TRELLIS.2 仅支持主图，多图请选择 Hunyuan / Pixal3D')
    input_digest = mesh_asset.sha256(input_path)
    settings = data['settings']
    texture_size = int(settings.get('texture_resolution', 2048))
    texture_on = bool(settings.get('texture', True))
    if not torch.cuda.is_available(): raise RuntimeError('需要 NVIDIA CUDA')
    torch.set_num_threads(params['intra_op_threads']); torch.cuda.reset_peak_memory_stats()
    pipeline_type, steps = QUALITY[params['quality']]
    if settings.get('cutout_photo'):steps=12  # Matched complete-object Cutout baseline.
    def stage(name):
        if cancel(): raise InterruptedError('生成已取消')
        progress('infer_generate', dict(detail='TRELLIS.2 · '+name))
    pipe, model_paths = pipeline(paths, pipeline_type, stage)
    photo = images['front'].convert('RGBA')
    if photo.getchannel('A').getextrema()[0] == 255:
        # Upstream preprocessing requires alpha; an opaque image is an explicit no-cutout choice.
        photo = photo.convert('RGB')
    else:
        photo = pipe.preprocess_image(photo)
    infer_started = time.perf_counter()
    try:
        with torch.inference_mode():
            result, latents = pipe.run(photo, seed=params['seed'], preprocess_image=False, return_latent=True,
                sparse_structure_sampler_params={'steps':steps}, shape_slat_sampler_params={'steps':steps},
                tex_slat_sampler_params={'steps':steps})
        torch.cuda.synchronize()
        mesh = result[0]; grid = int(latents[2]); raw_faces = len(mesh.faces)
        timing = dict(load_and_infer_seconds=time.perf_counter()-infer_started)
        for model in pipe.models.values(): model.cpu()
        progress('extract_mesh', dict(detail='TRELLIS.2 导出网格与 PBR',resolution=grid))
        export_started = time.perf_counter()
        glb = o_voxel.postprocess.to_glb(vertices=mesh.vertices, faces=mesh.faces, attr_volume=mesh.attrs,
            coords=mesh.coords, attr_layout=pipe.pbr_attr_layout, grid_size=grid,
            aabb=[[-.5,-.5,-.5],[.5,.5,.5]], decimation_target=params['max_faces'], texture_size=texture_size,
            remesh=True, remesh_band=1, remesh_project=0)
        timing['export_seconds'] = time.perf_counter()-export_started
        # Official export is already x-right, y-up, z-front (ISB coordinates).
        native = np.asarray(glb.vertices, np.float64)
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
        material = dict(base_color=[.7, .7, .7, 1.], roughness=.5)
        if texture_on:
            pbr = glb.visual.material
            base = np.asarray(pbr.baseColorTexture.convert('RGB'))
            mr = np.asarray(pbr.metallicRoughnessTexture.convert('RGB'))
            for name, image in (('trellis2_base_color', Image.fromarray(base)), ('trellis2_roughness', Image.fromarray(mr[:, :, 1], 'L')),
                                ('trellis2_metallic', Image.fromarray(mr[:, :, 2], 'L'))):
                path = output/f'{name}.png'; image.save(path); resources[name] = path
            material = dict(base_color=[1., 1., 1., 1.], roughness=1., metallic=1., textures=dict(
                base_color=dict(resource='trellis2_base_color', uv_set='ISBWorkUV', color_space='sRGB'),
                roughness=dict(resource='trellis2_roughness', uv_set='ISBWorkUV', color_space='Non-Color'),
                metallic=dict(resource='trellis2_metallic', uv_set='ISBWorkUV', color_space='Non-Color')))
        center = (merged.min(0)+merged.max(0))*.5
        scale = 1/max(float(np.ptp(merged, axis=0).max()), 1e-8)
        points = ((merged-center)*scale).astype('<f4')
        transform = np.eye(4); transform[:3, :3] *= scale; transform[:3, 3] = -center*scale
        surface = dict(vertices=points, faces=faces, material_indices=np.zeros(len(faces), np.int32),
                       uv_sets={'ISBWorkUV': corner_uv.astype('<f4')}, normals=corner_normals.astype('<f4'))
        timing.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(), peak_reserved_bytes=torch.cuda.max_memory_reserved())
        effective = dict(params, pipeline_type=pipeline_type, steps=steps, grid_resolution=grid, texture_size=texture_size,
                         export='upstream to_glb remesh band 1 project 0', raw_faces=raw_faces, exported_faces=int(len(faces)),
                         multiview=False)
        timing['total_seconds'] = time.perf_counter()-started
        provenance = dict(backend='trellis2', provider=PROVIDER, model_id=info['model_id'],
            model_revision=info['model_revision'], model_sha256=info['model_sha256'],
            requested_params=params, effective_params=effective, input_file_sha256=input_digest,
            input_sha256=input_digest, input_size=list(images['front'].size), views=views, shape_views=['front'],
            input_digest=data['input_digest'],draft_id=data['draft_id'],draft_revision=data['revision'],
            model_received_views=[dict(view_indices=[0])],timing=timing,native_to_object=transform.tolist(),
            work_mesh=dict(method='TRELLIS.2 upstream remesh + atlas', faces=int(len(faces))))
        if cancel(): raise InterruptedError("生成已取消")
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
        if torch.cuda.is_initialized(): torch.cuda.empty_cache()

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
    (output/'trellis2-request.json').write_text(json.dumps(request), encoding='utf8')
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith('PYTHON')}
    env.update(PYTHONUTF8='1', PYTHONDONTWRITEBYTECODE='1')
    command = [sys.executable, '-u', '-B', str(Path(__file__).resolve()), '--child', str(output/'trellis2-request.json')]
    with (output/'trellis2-stderr.log').open('wb') as stderr:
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
                    if line.startswith('TRELLIS2_PROGRESS '):
                        stage, detail = json.loads(line[len('TRELLIS2_PROGRESS '):])
                        progress(stage, detail); last = time.monotonic()
                    elif line.startswith('TRELLIS2_RESULT '):
                        manifest = line[len('TRELLIS2_RESULT '):]
                if child.poll() is not None and not reader.is_alive():
                    break
                if time.monotonic()-last > 20:
                    progress('infer_generate', dict(detail='TRELLIS.2 生成中')); last = time.monotonic()
                time.sleep(.1)
        finally:
            if child.poll() is None:
                child.kill(); child.wait(30)
    if child.returncode or not manifest:
        tail = (output/'trellis2-stderr.log').read_bytes()[-3000:].decode('utf8', errors='replace')
        raise RuntimeError('TRELLIS.2 生成失败：'+tail)
    manifest = mesh_asset.no_links(Path(manifest))
    if not manifest.is_relative_to(output):
        raise ValueError('TRELLIS.2 结果越出输出目录')
    info = mesh_asset.read_asset(manifest)['provenance']
    LAST_PROVIDER, LAST_MODEL = info['provider'], (info['model_id'], info['model_revision'])
    return str(manifest)


def _child(request_path):
    request = json.loads(Path(request_path).read_text(encoding='utf8'))

    def report(stage, detail):
        print('TRELLIS2_PROGRESS '+json.dumps([stage, detail], ensure_ascii=False, default=str), flush=True)
    manifest = _generate_shape(Path(request['input']), Path(request['output']), Path(request['runtime']),
                               params=request['params'], progress=report)
    print('TRELLIS2_RESULT '+str(manifest), flush=True)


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
    photo=bool(multiview_inputs.read(input_path)['settings'].get('cutout_photo'))
    def appearance(upstream,directory):
        if not photo:return retain(upstream,directory)
        try:
            from . import headless_blender
        except ImportError:
            import headless_blender
        return headless_blender.run_stage(blender_executable,'appearance',upstream,directory,
            settings=dict(resolution=2048,uv_set='ISBWorkUV',channels=['base_color'],photo_overlay=True),
            timeout=600,cancel=cancel,progress=progress)
    settings = dict(shape=dict(params=params, input_sha256=mesh_asset.sha256(input_path),
                               source_program_sha256=mesh_asset.sha256(Path(__file__))),
                    mesh_uv=dict(retained=True), appearance=dict(retained=not photo,photo_overlay=photo))
    manifest = generation_stages.run(jobs_root, job_id, dict(shape=shape, mesh_uv=retain, appearance=appearance, validate=retain),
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
        raise SystemExit('usage: trellis2_inference.py --child request.json')
