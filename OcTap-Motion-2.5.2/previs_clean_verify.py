"""Offline, factory-startup verifier. Does not import or register the add-on."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile

import bpy
import numpy as np


def _portable(assets):
    packed_sounds = {s.filepath.replace('\\', '/') for s in bpy.data.sounds if s.packed_file}
    for raw in bpy.utils.blend_paths(absolute=False, packed=False, local=False):
        if not raw:
            continue
        if raw.replace('\\', '/') in packed_sounds:
            # Scene strip paths can remain enumerable even when the backing
            # Sound has been packed. No other virtual dependency is allowed.
            continue
        path = Path(bpy.path.abspath(raw)).resolve()
        if not raw.startswith('//') or not path.is_relative_to(assets) or not path.is_file():
            raise ValueError(f'外部依赖未安全迁移：{raw}')
    for image in bpy.data.images:
        for packed in image.packed_files:
            if not packed.filepath.replace('\\', '/').startswith('//packed/'):
                raise ValueError(f'已打包贴图仍引用原目录：{image.name}')
    for scene in bpy.data.scenes:
        if scene.render.filepath and not scene.render.filepath.startswith('//'):
            raise ValueError(f'输出目录仍引用原目录：{scene.name}')
        if not scene.sequence_editor:
            continue
        for strip in scene.sequence_editor.strips_all:
            if strip.type == 'SOUND':
                if not strip.sound:
                    raise ValueError(f'声音素材无法复开：{strip.name}')
                files = [] if strip.sound.packed_file else [strip.sound.filepath]
            elif strip.type == 'MOVIE':
                files = [strip.filepath]
            elif strip.type == 'IMAGE':
                files = [strip.directory + el.filename for el in strip.elements]
            else:
                continue
            for name in files:
                path = Path(bpy.path.abspath(name)).resolve()
                if not name.startswith('//') or not path.is_relative_to(assets) or not path.is_file():
                    raise ValueError(f'剪辑素材无法复开：{strip.name}')


def _frame(scene, objects, deps, camera_index):
    # Include the evaluated pose, not just F-curves. For large custom meshes
    # use distributed vertex probes and the full evaluated vertex count.
    rows = []
    for obj in objects:
        ev = obj.evaluated_get(deps)
        rows.extend(x for row in ev.matrix_world for x in row)
        rows.append(int(ev.hide_render))
        if ev.type == 'CAMERA':
            rows.extend((ev.data.lens, ev.data.shift_x, ev.data.shift_y, ev.data.ortho_scale))
        elif ev.type == 'ARMATURE' and ev.pose:
            for pb in ev.pose.bones:
                rows.extend(x for row in pb.matrix for x in row)
        elif ev.type == 'MESH' and (ev.modifiers or ev.data.shape_keys):
            verts = ev.data.vertices
            rows.append(len(verts))
            if len(verts):
                # The regular block figures fit the entire buffer. Avoid
                # copying high-poly characters in full on every frame.
                if len(verts) <= 2048:
                    buf = np.empty(len(verts) * 3, dtype='f')
                    verts.foreach_get('co', buf)
                    rows.extend(buf.tolist())
                else:
                    for n in range(32):
                        rows.extend(verts[(len(verts) - 1) * n // 31].co)
    rows.append(camera_index.get(scene.camera, -1))
    return np.asarray(rows, dtype='<f4')


def _state(scene, objects, mapped):
    markers = [(m.frame, m.name, mapped(m.camera)) for m in scene.timeline_markers]
    strips = [] if not scene.sequence_editor else [
        (s.type, s.name, s.channel, s.frame_final_start, s.frame_final_end, s.mute)
        for s in scene.sequence_editor.strips_all]
    tracks = []
    for ob in objects:
        ad = ob.animation_data
        if ad:
            tracks.append((mapped(ob), mapped(ad.action), getattr(ad, 'action_slot_handle', 0),
                           [(t.name, t.mute, [(s.name, mapped(s.action), s.frame_start, s.frame_end)
                                             for s in t.strips]) for t in ad.nla_tracks]))
    strips.sort()
    return (scene.frame_start, scene.frame_end, scene.frame_current, scene.frame_subframe,
            scene.render.fps, scene.render.fps_base, markers, strips, tracks)


def _compare(before, after, plan, buffers):
    mapping = {(kind, old): new for kind, old, new in plan['renamed']}
    baseline, checked = {}, 0
    for pass_no, filename in enumerate((before, after)):
        bpy.ops.wm.open_mainfile(filepath=str(filename), load_ui=False, use_scripts=False)
        if pass_no:
            _portable(after.parent / plan['assets'])

        def mapped(obj):
            if obj is None:
                return ''
            if pass_no:
                return obj.name
            return mapping.get((obj.bl_rna.identifier, obj.name), obj.name)

        if pass_no and set(baseline) != {s.name for s in bpy.data.scenes}:
            raise ValueError('交付工程复开后场景列表变化')
        for sc in sorted(bpy.data.scenes, key=mapped):
            bpy.context.window.scene = sc
            name = mapped(sc)
            objects = sorted(sc.objects, key=mapped)
            names = [mapped(o) for o in objects]
            state = _state(sc, objects, mapped)
            if not pass_no:
                baseline[name] = (names, state)
            elif baseline[name] != (names, state):
                raise ValueError(f'复开后场景、剪辑、动作或标记发生变化：{name}')
            indices = {obj: i for i, obj in enumerate(objects)}
            for f in range(sc.frame_start, sc.frame_end + 1):
                sc.frame_set(f)
                sample = _frame(sc, objects, bpy.context.evaluated_depsgraph_get(), indices)
                if not pass_no:
                    buffers.write(len(sample).to_bytes(8, 'little'))
                    buffers.write(sample.tobytes())
                else:
                    count = int.from_bytes(buffers.read(8), 'little')
                    prev = np.frombuffer(buffers.read(count * 4), dtype='<f4')
                    if count != len(sample) or not np.allclose(prev, sample, rtol=1e-6, atol=1e-5):
                        raise ValueError(f'{name} 第 {f} 帧相机、姿态或变形与清理前不符')
                    checked += 1
        buffers.seek(0)
    return checked


def main():
    plan_path = Path(sys.argv[sys.argv.index('--') + 1])
    plan = json.loads(plan_path.read_text('utf-8'))
    report_path = plan_path.with_name('reopen.json')
    try:
        if bpy.context.preferences.addons.get('octap_motion2imgvid') or hasattr(bpy.types.Scene, 'octap_motion'):
            raise RuntimeError('无法在未启用插件的环境中验证')
        with tempfile.TemporaryFile(dir=plan_path.parent) as buffers:
            checked = _compare(Path(plan['before']), Path(plan['project']), plan, buffers)
        report = dict(ok=True, frames_checked=checked, version=bpy.app.version_string)
    except Exception as exc:
        report_path.write_text(json.dumps(dict(ok=False, message=str(exc)), ensure_ascii=False), 'utf-8')
        raise
    report_path.write_text(json.dumps(report), 'utf-8')


if __name__ == '__main__':
    main()

