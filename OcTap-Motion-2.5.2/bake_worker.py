"""Bake a snapshot into an isolated Action library; never save the source blend."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import traceback


def target_signature(context, armature, settings):
    """Changes to target rest/reference/world units or time invalidate the result."""
    from . import characters
    mapping = settings.get('target_mapping') or characters.auto_mapping(armature)
    reference = characters.reference_matrices(armature, mapping)
    data = {'target': armature.name, 'rest': characters.rest_fingerprint(armature),
            'mapping': mapping, 'reference': {key: [list(row) for row in matrix]
                                             for key, matrix in reference.items()},
            'world': [list(row) for row in armature.matrix_world],
            'settings': settings, 'unit': context.scene.unit_settings.scale_length,
            'fps': context.scene.render.fps / context.scene.render.fps_base}
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def cancelled(folder):
    return any((Path(folder) / name).exists() for name in ('cancel', 'cancel.request', 'cancel.flag'))


def run(job_path):
    import bpy
    from . import motion_export, text_motion
    from .storage import read_json, atomic_json, file_hash
    job_path = Path(job_path)
    folder = job_path.parent
    job = read_json(job_path, {})
    if cancelled(folder):
        raise InterruptedError('已取消后台烘焙')
    scene = bpy.data.scenes.get(job['scene'])
    if scene is None:
        raise ValueError('快照中没有原场景')
    bpy.context.window.scene = scene
    target = bpy.data.objects.get(job['target'])
    if target is None or target.type != 'ARMATURE':
        raise ValueError('快照中没有目标骨架')
    settings = job['settings']
    if target_signature(bpy.context, target, settings) != job['target_signature']:
        raise ValueError('目标快照与提交时的骨架设置不一致')
    atomic_json(folder / 'progress.json', {'state': 'running', 'stage': 'bake',
        'message': '后台烘焙动作；可以继续操作 Blender', 'progress': 0})
    if job.get('motion_asset'):
        from .motion_asset import read_asset
        from .motion_asset_blender import apply_asset
        directory = Path(job['motion_asset'])
        metadata, arrays = read_asset(directory)
        expected = job['motion_fingerprint']
        if (file_hash(directory / 'motion.json') != expected['json'] or
                metadata['npz_sha256'] != expected['npz']):
            raise ValueError('标准动作在提交后已变化，请重新预览')
        action = apply_asset(bpy.context, target, metadata, arrays,
                             mapping=settings.get('target_mapping'), settings=settings,
                             root_policy=text_motion.root_policy(metadata))
    else:
        source = bpy.data.objects.get(job['source'])
        source_action = bpy.data.actions.get(job['source_action'])
        if source is None or source_action is None:
            raise ValueError('快照中缺少源骨架或源动作')
        action = motion_export.retarget(bpy.context, source, target, source_action, settings)
    if cancelled(folder):
        raise InterruptedError('已取消后台烘焙')
    temporary = folder / 'action.pending.blend'
    destination = folder / 'action.blend'
    bpy.data.libraries.write(str(temporary), {action}, fake_user=True)
    if cancelled(folder):
        temporary.unlink(missing_ok=True)
        raise InterruptedError('已取消后台烘焙')
    temporary.replace(destination)
    return {'ok': True, 'state': 'completed', 'message': '后台烘焙完成，点击导入烘焙结果预览',
            'action_file': str(destination), 'action_name': action.name,
            'sha256': file_hash(destination), 'target_signature': job['target_signature'],
            'frame_start': float(action.frame_range[0]), 'frame_end': float(action.frame_range[1])}


def main(argv=None):
    from .storage import atomic_json
    parser = argparse.ArgumentParser()
    parser.add_argument('--job', required=True)
    args = parser.parse_args(argv)
    folder = Path(args.job).parent
    try:
        from .version_guard import validate_file
        validate_file(args.job)
        result = run(args.job)
        code = 0
    except InterruptedError as exc:
        result = {'ok': False, 'state': 'cancelled', 'message': str(exc)}
        code = 2
    except Exception as exc:
        traceback.print_exc()
        result = {'ok': False, 'state': 'failed', 'message': str(exc)}
        code = 1
    atomic_json(folder / 'result.json', result)
    atomic_json(folder / 'progress.json', {'state': result['state'], 'stage': 'bake',
                                         'message': result['message'], 'progress': 1 if code == 0 else 0})
    return code


if __name__ == '__main__':
    # Blender runs this file directly. Re-enter as a package for relative imports.
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from octap_motion2imgvid.bake_worker import main as package_main
    arguments = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else sys.argv[1:]
    raise SystemExit(package_main(arguments))
