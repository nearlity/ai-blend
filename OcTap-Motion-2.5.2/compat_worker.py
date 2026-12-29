"""Small offline compatibility check, executed only in an isolated Blender worker."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
import traceback


def _synthetic_source(context, folder):
    """Create our own tiny FK fixture; no private/user character is required."""
    import bpy
    from mathutils import Vector
    from . import characters, compat
    points = {'hips': (0, 0, 1), 'spine': (0, 0, 1.15), 'chest': (0, 0, 1.4),
              'neck': (0, 0, 1.6), 'head': (0, 0, 1.75), 'head_top': (0, 0, 1.9)}
    for side, sign in (('left', 1), ('right', -1)):
        for name, point in {'shoulder': (.12, 0, 1.45), 'upper_arm': (.22, 0, 1.45),
                            'forearm': (.48, 0, 1.45), 'hand': (.72, 0, 1.45),
                            'hand_tip': (.82, 0, 1.45), 'thigh': (.1, 0, 1),
                            'shin': (.1, -.02, .55), 'foot': (.1, 0, .1),
                            'toe': (.1, -.15, .04), 'toe_tip': (.1, -.23, .04)}.items():
            points[side+'_'+name] = (point[0]*sign, point[1], point[2])
    armature = bpy.data.armatures.new('OcTap self-check')
    rig = bpy.data.objects.new('OcTap self-check', armature)
    context.collection.objects.link(rig)
    characters._select(context, [rig], rig)
    bpy.ops.object.mode_set(mode='EDIT')
    for name, start, end, parent in characters._bone_layout():
        bone = armature.edit_bones.new(name)
        bone.head, bone.tail = Vector(points[start]), Vector(points[end])
        if parent:
            bone.parent = armature.edit_bones[parent]
    bpy.ops.object.mode_set(mode='OBJECT')
    for bone in rig.pose.bones:
        bone.rotation_mode = 'QUATERNION'
    hips = rig.pose.bones['hips']
    for frame, x in ((1, 0), (2, .05), (3, .1)):
        hips.location.x = x
        hips.keyframe_insert('location', frame=frame)
    rig.animation_data.action['octap_source_fps'] = 30.
    context.scene.render.fps = 30
    context.scene.frame_start, context.scene.frame_end = 1, 3
    compat.ensure_fbx_importer()
    source = folder / 'self-check.fbx'
    bpy.ops.export_scene.fbx(filepath=str(source), use_selection=True, object_types={'ARMATURE'},
                             add_leaf_bones=False, bake_anim=True, bake_anim_use_all_actions=False,
                             bake_anim_use_nla_strips=False)
    return source, rig


def run(job_path):
    import bpy
    from mathutils import Vector
    from . import characters, compat, motion
    from .storage import atomic_json, read_json, file_hash
    folder = Path(job_path).resolve().parent
    job = read_json(job_path, {})
    checks = []
    started = time.monotonic()

    def check(stage, fact):
        if (folder / 'cancel').exists() or (folder / 'cancel.request').exists():
            raise InterruptedError('已取消自检')
        checks.append({'stage': stage, 'detail': fact})
        atomic_json(folder / 'progress.json', {'state': 'running', 'stage': 'compat',
                    'message': '兼容性自检', 'progress': len(checks)/6})

    bpy.ops.object.select_all(action='SELECT')
    bpy.ops.object.delete(use_global=False)
    source, target = _synthetic_source(bpy.context, folder)
    check('source', {'kind': 'synthetic FK', 'sha256': file_hash(source)})
    imported = motion.import_character(bpy.context, str(source))
    source_rig = imported['armature']
    source_action = source_rig.animation_data.action
    mapping = characters.validate_mapping(source_rig, characters.auto_mapping(source_rig))
    check('import', {'mapped_joints': len(mapping)})
    output = motion.retarget(bpy.context, source_rig, target, source_action, {'smooth': 0, 'foot_lock': False})
    assert any(True for _ in motion._action_curves(output, target))
    motion._set_action(target, output)
    check('retarget', {'frames': list(output.frame_range), 'slots': len(output.slots)})
    output.asset_mark()
    output.asset_data.author = 'OcTap'
    output.asset_data.tags.new('octap_selfcheck')
    preview = output.preview_ensure()
    preview.image_size = (4, 4)
    preview.image_pixels_float = [.5, .5, .5, 1] * 16
    destination = folder / 'self-check.blend'
    bpy.data.libraries.write(str(destination), {output, target}, fake_user=True)
    with bpy.data.libraries.load(str(destination), link=False, assets_only=True) as (src, dst):
        assert output.name in src.actions
        dst.actions = [output.name]
    loaded = dst.actions[0]
    assert loaded.asset_data.author == 'OcTap' and tuple(loaded.preview.image_size) == (4, 4)
    check('asset_roundtrip', {'sha256': file_hash(destination), 'preview': list(loaded.preview.image_size)})
    library = bpy.context.preferences.filepaths.asset_libraries.new(name='OcTap self-check', directory=str(folder))
    compat.configure_asset_library(library)
    check('library', {'import_method': library.import_method, 'saved_preferences': False})
    scene = bpy.context.scene
    scene.frame_set(2)
    for bone in target.pose.bones:
        bpy.ops.mesh.primitive_uv_sphere_add(segments=8, ring_count=4, radius=.035,
                                            location=target.matrix_world @ bone.head)
        bpy.context.object.color = (.55, .55, .55, 1)
    bpy.ops.object.camera_add(location=(2.5, -4, 2.2))
    camera = bpy.context.object
    camera.rotation_euler = (Vector((0, 0, 1))-camera.location).to_track_quat('-Z', 'Y').to_euler()
    camera.data.type, camera.data.ortho_scale = 'ORTHO', 2.4
    scene.camera = camera
    scene.render.resolution_x = scene.render.resolution_y = 128
    scene.render.resolution_percentage = 100
    scene.render.engine = job.get('engine', 'BLENDER_WORKBENCH')
    scene.display.shading.color_type = 'OBJECT'
    scene.view_settings.view_transform = 'Standard'
    compat.set_render_media(scene, 'IMAGE')
    if scene.render.engine == 'CYCLES':
        scene.cycles.device, scene.cycles.samples = 'CPU', 2
    scene.render.filepath = str(folder / 'self-check.png')
    bpy.ops.render.render(write_still=True)
    assert Path(scene.render.filepath).is_file()
    check('render', {'engine': scene.render.engine, 'image': scene.render.filepath})
    return {'ok': True, 'state': 'complete', 'message': '兼容性自检通过',
            'blender': bpy.app.version_string, 'checks': checks, 'elapsed_s': time.monotonic()-started}


def main(argv=None):
    from .storage import atomic_json
    parser = argparse.ArgumentParser()
    parser.add_argument('--job', type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        from .version_guard import validate_file
        validate_file(args.job)
        result = run(args.job)
        code = 0
    except InterruptedError as exc:
        result, code = {'ok': False, 'state': 'cancelled', 'message': str(exc)}, 2
    except Exception as exc:
        traceback.print_exc()
        result, code = {'ok': False, 'state': 'failed', 'message': str(exc)}, 1
    atomic_json(args.job.parent / 'result.json', result)
    atomic_json(args.job.parent / 'progress.json', {'state': result['state'], 'stage': 'compat',
                'message': result['message'], 'progress': 1 if code == 0 else 0})
    return code


if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from octap_motion2imgvid.compat_worker import main as package_main
    arguments = sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else sys.argv[1:]
    raise SystemExit(package_main(arguments))
