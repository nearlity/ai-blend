"""Generation uses the existing worker and four fixed artifact boundaries."""
import json
from pathlib import Path
import shutil
import uuid

try:
    from . import generation_stages, mesh_asset, headless_blender
except ImportError:
    import generation_stages, mesh_asset, headless_blender


def _materialize(manifest, destination, cancel):
    info = mesh_asset.read_asset(manifest)
    destination = mesh_asset.no_links(destination)
    if destination.exists():
        raise ValueError('结果目录已存在')
    staging = destination.with_name('.' + destination.name + '.' + uuid.uuid4().hex + '.part')
    staging.mkdir(parents=True)
    try:
        files = {info[key]['file'] for key in ('source_mesh', 'working_mesh')}
        files.update(entry['file'] for entry in info['resources'].values())
        for name in sorted(files):
            if cancel():
                raise InterruptedError('复制结果已取消')
            target = mesh_asset.relative_file(staging, name)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(mesh_asset.relative_file(Path(manifest).parent, name), target)
        shutil.copyfile(manifest, staging / 'manifest.json')
        mesh_asset.read_asset(staging / 'manifest.json')
        if cancel():
            raise InterruptedError('发布结果已取消')
        staging.rename(destination)
        return destination / 'manifest.json'
    finally:
        if staging.exists():
            mesh_asset.no_links(staging)
            shutil.rmtree(staging)


def run(input_path, output_directory, runtime_root, *, params, shape, progress, cancel, resume_job=None,
        blender_executable=None, appearance_path=None, appearance_settings=None, source_program=None):
    output = mesh_asset.no_links(output_directory)
    jobs_root, job_id = output.parent.parent, output.parent.name
    def run_shape(upstream, directory):
        extra = {'appearance_path': appearance_path} if appearance_path is not None else {}
        return Path(shape(input_path, directory, runtime_root, params=params, progress=progress, cancel=cancel, **extra))
    mesh_settings = dict(face_budget=params.get('max_faces', mesh_asset.DEFAULT_WORK_FACES), uv_method='SMART')
    if Path(input_path).suffix=='.json':
        frozen=mesh_asset.json_file(input_path)
        if 'shape_refinement' in frozen.get('settings',{}):
            mesh_settings['refinement']=frozen['settings']['shape_refinement']
    def work_mesh(upstream, directory):
        return headless_blender.run_stage(blender_executable, 'mesh_uv', upstream, directory,
                                         settings=mesh_settings, cancel=cancel, progress=progress, timeout=600)
    def retain(upstream, directory):
        mesh_asset.read_asset(upstream)
        return upstream
    bake_settings = dict(resolution=1024, uv_set='ISBWorkUV', channels=['base_color', 'normal'])
    bake_settings.update(appearance_settings or {})
    def appearance(upstream, directory):
        mesh_asset.read_asset(upstream)
        if not bake_settings.get('enabled',True):
            return upstream
        arguments = {key:value for key,value in bake_settings.items() if key != 'enabled'}
        return headless_blender.run_stage(blender_executable, 'appearance', upstream, directory,
            settings=arguments, cancel=cancel, progress=progress, timeout=600)
    callbacks = dict(shape=run_shape, mesh_uv=work_mesh, appearance=appearance, validate=retain)
    settings = dict(shape=dict(params=params, input_sha256=mesh_asset.sha256(input_path),
        appearance_sha256=mesh_asset.sha256(appearance_path) if appearance_path else None,
        source_program_sha256=mesh_asset.sha256(source_program or Path(__file__).with_name('gen_inference.py'))),
        mesh_uv=dict(mesh_settings, processor_sha256=mesh_asset.canonical_digest({name:mesh_asset.sha256(Path(__file__).with_name(name))
            for name in ('native_mesh.py','mesh_rna.py','mesh_asset.py','native_shape.py','shape_refinement.py',
                         'shape_evidence.py','native_cavity.py','native_sphere.py','spherical_parts.py','native_surface.py')})),
        appearance=dict(bake_settings, processor_sha256=mesh_asset.canonical_digest({name:mesh_asset.sha256(Path(__file__).with_name(name))
            for name in ('native_bake.py','native_view_texture.py','view_projection.py')})))
    manifest = generation_stages.run(jobs_root, job_id, callbacks, resume=resume_job,
        settings=settings, cancel=cancel, progress=progress)
    if not manifest.is_relative_to(output):
        manifest = _materialize(manifest, output / 'restored', cancel)
    return str(manifest)
