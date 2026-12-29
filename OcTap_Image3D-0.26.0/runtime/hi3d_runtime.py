"""Hi3D detail refinement orchestrated from the CPU asset worker.

1. Hi3D (own Python/CUDA) refines the asset's source surface with its front photo.
2. Headless Blender builds the working mesh/UV at the requested face budget.
3. Publish the UV-ready geometry without generating or baking any texture.
   A later explicit Repaint prepares its own projection and texture.
The final revision keeps the asset id and names the input revision as parent.
"""
import json
import os
from pathlib import Path
import time

try:
    from . import mesh_asset, headless_blender, paint_runtime
    from .transport import ProcessTransport
except ImportError:
    import mesh_asset
    import headless_blender
    import paint_runtime
    from transport import ProcessTransport

RESOLUTIONS = (512, 1024, 1536)


def surface_ratio(before, refined):
    """A severe loss of aligned surface must not replace the intact input."""
    import numpy as np
    def area(mesh):
        triangles = mesh['vertices'][mesh['faces']]
        return float(np.linalg.norm(np.cross(triangles[:, 1]-triangles[:, 0],
                                             triangles[:, 2]-triangles[:, 0]), axis=1).sum())
    return area(refined)/max(area(before), 1e-20)


def verify(root, *, full=False, cancel=lambda: False):
    root = Path(root)
    if not (root/'venv/Scripts/python.exe').is_file():
        raise ValueError('Hi3D 环境缺少 Python')
    return paint_runtime.verify(root, full=full, cancel=cancel, reuse_verified=True, catalog_name='hi3d_catalog.json')


def _progress_metadata(event):
    """Translate official per-pass events into continuous inference progress."""
    meta = dict(detail='Hi3D 增强细节', refine_phase='infer')
    if not isinstance(event, dict):
        return meta
    index, passes, step, steps = (event.get(key) for key in
                                 ('pass_index', 'num_passes', 'step', 'num_inference_steps'))
    if not all(type(value) is int for value in (index, passes, step, steps)):
        return meta
    if not (1 <= passes <= len(RESOLUTIONS) and 0 <= index < passes and 0 <= step <= steps and steps > 0):
        return meta
    meta.update(detail=f'Hi3D 细化 {index+1}/{passes} · {step}/{steps} 步',
                pass_index=index, passes=passes, step=step, steps=steps,
                completed=index+step/steps, total=passes)
    return meta


def _refine(source, directory, settings, cancel, progress):
    root = mesh_asset.no_links(Path(settings['hi3d_root']))
    python = root/'venv/Scripts/python.exe'
    env = dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', PYTHONDONTWRITEBYTECODE='1', PYTHONUTF8='1')
    for key in [k for k in env if k.upper().startswith('PYTHON') and k.upper() not in ('PYTHONDONTWRITEBYTECODE', 'PYTHONUTF8')]:
        env.pop(key)
    temporary = directory/'temp'; temporary.mkdir(parents=True, exist_ok=True); env.update(TEMP=str(temporary), TMP=str(temporary))
    command = [str(python), '-B', str(Path(__file__).with_name('hi3d_inference.py')), '--runtime', str(root),
               '--manifest', str(source), '--output', str(directory/'hi3d'), '--resolution', str(settings['resolution']),
               '--steps', str(settings.get('steps', 25)), '--seed', str(settings.get('seed', 12345)),
               '--target-faces', str(settings['source_faces'])]
    instance = ProcessTransport(command, cwd=str(directory), env=env)
    started = time.monotonic(); last = started; buffer = ''; tail = ''
    labels = {'load': '加载 Hi3D 模型', 'infer': 'Hi3D 增强细节', 'align': '对齐增强网格'}
    active_meta = dict(detail=labels['load'], refine_phase='load')
    try:
        with (directory/'hi3d-stdout.log').open('wb') as stdout, (directory/'hi3d-stderr.log').open('wb') as stderr:
            while True:
                if cancel():
                    raise InterruptedError('增强已取消，原模型保持')
                if time.monotonic()-started > 3000:
                    raise TimeoutError('Hi3D 处理超时')
                out, err, code = instance.poll(); stdout.write(out); stderr.write(err); stdout.flush(); stderr.flush()
                tail = (tail+err.decode('utf8', errors='replace'))[-2500:]
                buffer += out.decode('utf8', errors='replace')
                while '\n' in buffer:
                    line, buffer = buffer.split('\n', 1)
                    line = line.strip()
                    if line.startswith('HI3D_STAGE '):
                        name = line.split()[1]
                        active_meta = dict(detail=labels.get(name, 'Hi3D'), refine_phase=name)
                        progress('refine', dict(active_meta)); last = time.monotonic()
                    elif line.startswith('HI3D_PROGRESS '):
                        try:
                            event = json.loads(line[len('HI3D_PROGRESS '):])
                        except json.JSONDecodeError:
                            event = {}
                        active_meta = _progress_metadata(event)
                        progress('refine', dict(active_meta)); last = time.monotonic()
                if time.monotonic()-last > 5:
                    progress('refine', dict(active_meta, elapsed_seconds=time.monotonic()-started)); last = time.monotonic()
                if code is not None and instance.output_closed:
                    if code:
                        raise RuntimeError('Hi3D 失败：'+tail)
                    break
                time.sleep(.05)
    finally:
        instance.close()
    receipt = json.loads((directory/'hi3d/result.json').read_text(encoding='utf8'))
    result = mesh_asset.no_links(Path(receipt['output_manifest']))
    if receipt.get('status') != 'PASS' or not result.is_relative_to(directory):
        raise ValueError('Hi3D 结果无效')
    return result, receipt


def run(manifest, directory, settings, *, cancel=lambda: False, progress=lambda stage, detail: None, blender_executable=None):
    manifest = mesh_asset.no_links(manifest); directory = mesh_asset.no_links(directory)
    resolution = int(settings.get('resolution', 1024))
    if resolution not in RESOLUTIONS:
        raise ValueError('Hi3D 精度无效')
    if directory.exists() and any(directory.iterdir()):
        raise ValueError('增强需要新的输出目录')
    root = mesh_asset.no_links(Path(settings['hi3d_root']))
    if directory.is_relative_to(root) or root.is_relative_to(directory):
        raise ValueError('增强输出不能覆盖模型目录')
    directory.mkdir(parents=True, exist_ok=True)
    before = mesh_asset.read_asset(manifest)
    progress('refine', dict(detail='校验 Hi3D 模型', refine_phase='verify'))
    verify(root, full=True, cancel=cancel)
    refined, receipt = _refine(manifest, directory, dict(settings, resolution=resolution), cancel, progress)
    if cancel():
        raise InterruptedError('增强已取消，原模型保持')
    if settings.get('mode') == 'DETAIL':
        return _detail(manifest, before, refined, receipt, directory, settings, cancel, progress, blender_executable)
    work_faces = int(settings.get('work_faces') or len(before['working']['faces']))
    mesh_settings = dict(face_budget=min(work_faces, mesh_asset.WORK_FACES), uv_method='SMART')
    ratio = surface_ratio(before['working'], mesh_asset.read_stage(refined)['source'])
    if ratio < .72:
        # Hi3D sometimes returns a sparse, torn reconstruction even when the
        # inference succeeds. Transfer trustworthy displacement onto the input
        # surface instead; this is real geometry, not a normal-map substitute.
        mesh_settings['detail_parent'] = str(manifest)
        progress('mesh_uv', dict(detail='保留完整表面并转移细节'))
    progress('mesh_uv', dict(detail='重建工作网格 / UV'))
    working = headless_blender.run_stage(blender_executable, 'mesh_uv', refined, directory/'mesh_uv',
                                         settings=mesh_settings, cancel=cancel, progress=progress, timeout=2400)
    info = mesh_asset.read_asset(working)
    resources = {k: Path(working).parent/v['file'] for k, v in info['resources'].items()}
    provenance = dict(info['provenance'], refinement=dict(receipt.get('refinement', {}), mode='SHAPE',
                                                          hi3d_seconds=receipt.get('seconds_total'),
                                                          surface_area_ratio=ratio,
                                                          work_faces=len(info['working']['faces']),texture_state='awaiting_explicit_repaint'))
    result = mesh_asset.write_asset(directory/'asset', source=info['source'], working=info['working'],
                                    materials=info['materials'], source_materials=info.get('source_materials', info['materials']),
                                    resources=resources, provenance=provenance, coordinates=info['coordinates'],
                                    asset_id=before['asset_id'], parent_revision_id=before['revision_id'], cancel=cancel)
    mesh_asset.read_asset(result)
    return result


def _detail(manifest, before, refined, receipt, directory, settings, cancel, progress, blender_executable):
    """Keep shape, UV and colour; bake only Hi3D surface detail into the normal map.

    The Hi3D surface is the bake source and the unchanged working mesh is the
    target. Where Hi3D disagrees strongly with the existing normal (a moved
    eye, an added part, a bad ray) the existing normal is kept.
    """
    import numpy as np
    hi3d = mesh_asset.read_stage(refined)
    resources = {k: manifest.parent/v['file'] for k, v in before['resources'].items()}
    reference = next((m.get('textures', {}).get('normal', {}).get('resource') for m in before['materials']
                      if m.get('textures', {}).get('normal')), None)
    stage = mesh_asset.write_asset(directory/'detail-input', source=hi3d['source'], working=before['working'],
                                   materials=before['materials'], source_materials=[dict(base_color=[.7, .7, .7, 1.], roughness=.5)],
                                   resources=resources, provenance=dict(before['provenance']), coordinates=before['coordinates'],
                                   asset_id=before['asset_id'], parent_revision_id=before['revision_id'], cancel=cancel)
    diagonal = float(np.linalg.norm(np.ptp(before['working']['vertices'], axis=0)))
    bake = dict(resolution=int(settings.get('texture_resolution', 2048)), uv_set='ISBWorkUV', channels=['normal'],
                cage_extrusion=diagonal*.015, ray_distance=diagonal*.03, normal_reference=reference)
    progress('appearance', dict(detail='烘焙 Hi3D 细节法线'))
    baked = headless_blender.run_stage(blender_executable, 'appearance', stage, directory/'detail-bake',
                                       settings=bake, cancel=cancel, progress=progress, timeout=2400)
    info = mesh_asset.read_asset(baked)
    if any(info['digests'][k] != before['digests'][k] for k in ('geometry', 'topology', 'uv')):
        raise ValueError('细节烘焙改变了网格或 UV')
    report = info['provenance'].get('bake_report', {})
    provenance = dict(before['provenance'], refinement=dict(receipt.get('refinement', {}), mode='DETAIL',
        hi3d_seconds=receipt.get('seconds_total'), texture_state='kept', work_faces=len(before['working']['faces']),
        detail_bake={k: report.get(k) for k in ('ray_distance', 'cage_extrusion', 'ray_diagnostics', 'normal_quality', 'seconds', 'resolution')}))
    files = {k: Path(baked).parent/v['file'] for k, v in info['resources'].items()}
    result = mesh_asset.write_asset(directory/'asset', source=before['source'], working=before['working'],
                                    materials=info['materials'], source_materials=before.get('source_materials', before['materials']),
                                    resources=files, provenance=provenance, coordinates=before['coordinates'],
                                    asset_id=before['asset_id'], parent_revision_id=before['revision_id'], cancel=cancel)
    mesh_asset.read_asset(result)
    return result
