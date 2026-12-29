"""Explicit, shot-local handoff between two generated FK takes."""
import json

import bpy

from . import agent_cast_color as color
from . import previs_cast_segments as segments
from .previs_widgets import animated_master


JOINED = 'octap_manual_actor_join'
CACHE_KEYS = ('octap_dense_action', 'octap_sparse_action', 'octap_sparse_slot',
              'octap_sparse_result', 'octap_sparse_spacing', 'octap_keyframe_review',
              'octap_pose_reference_action', 'octap_pose_applied_action')


def _take(scene, rig, start, end):
    if (not color.generated(rig) or not color._isolated(scene, rig)
            or not animated_master(rig) or rig.parent or rig.constraints
            or any(b.constraints for b in rig.pose.bones) or rig.data.users != 1
            or len(rig.children_recursive) != 1 or rig.get('octap_previs_actor_segment') is None):
        raise ValueError('请选择同镜头中两段独立的原生 FK 白模')
    mesh = rig.children_recursive[0]
    if (mesh.type != 'MESH' or mesh.find_armature() != rig or not color._isolated(scene, mesh)
            or mesh.constraints or mesh.data.shape_keys or mesh.data.users != 1
            or any(m.type != 'ARMATURE' for m in mesh.modifiers)):
        raise ValueError('请先处理附着物、共享网格或自定义变形')
    for obj in (rig, mesh):
        ad = obj.animation_data
        if (not ad or not ad.action or ad.use_tweak_mode or ad.action_influence != 1.
                or ad.action_blend_type != 'REPLACE' or len(ad.action.layers) != 1
                or len(ad.action.layers[0].strips) != 1 or ad.action.pose_markers):
            raise ValueError('请先退出分层或带标记的动作编辑')
    curves = segments._curves(rig)
    display = segments._curves(mesh)
    if (set(display) != {(k, 0) for k in segments.VISIBILITY}
            or not curves or any(c.lock or (c.group and c.group.lock)
                                 for c in (*curves.values(), *display.values()))):
        raise ValueError('曲线已锁定或存在驱动、修改器、额外动作')
    # A hidden mesh can leave its skeleton visible after the last exposure.
    # Never use that stray handle to infer a second on-camera person.
    span = segments._visibility(display, start, end)
    if not span or any((k, 0) not in curves for k in segments.VISIBILITY):
        raise ValueError('只支持各自连续可见的一段动作')
    first, last = span
    for key in segments.VISIBILITY:
        if any(curves[key, 0].evaluate(f) >= .5 for f in range(first, last + 1)):
            raise ValueError('网格显示期间骨架被隐藏，请先检查显隐关键帧')
    for (path, _), curve in curves.items():
        if path in segments.VISIBILITY or path == 'delta_location':
            continue
        if not curve.keyframe_points or any(k.co.x < first or k.co.x > last for k in curve.keyframe_points):
            raise ValueError('可见范围外还有手动关键帧，已保留两段动作')
    # Keep the reference colour, but validate rest pose, mesh and scale.
    signature = segments._signature(rig, mesh)[:-1]
    return int(rig['octap_previs_actor_segment']), (rig, mesh), curves, first, last, signature


def _history(scene, other, mesh):
    history = json.loads(scene.get(color.HISTORY, '{}'))
    for token, entry in list(history.items()):
        rows = entry['rows']
        keep = [r for r in rows if color._record_object(scene, r) != mesh]
        if not keep:
            del history[token]
        elif len(keep) != len(rows):
            entry['rows'] = keep
            entry['overrides'] = [
                v for v in entry.get('overrides', [])
                if (v.get('shot'), v.get('identity')) != color._scope(other, True)
            ]
    return json.dumps(history, ensure_ascii=False)


def _restore(obj, key, value):
    if value is not None:
        obj[key] = value
    elif key in obj:
        del obj[key]


def _plan(scene, reference, other):
    if reference == other or not all(color.generated(r) for r in (reference, other)):
        raise ValueError('请先设参考角色，再选另一段白模')
    shot = str(reference[color.SHOT])
    if shot != str(other[color.SHOT]):
        raise ValueError('只能接续同一镜头，请跨镜使用匹配角色颜色')
    if scene.get(color.TRANSACTION):
        raise ValueError('请先采用或取消配色')
    project = json.loads(scene.get('octap_previs_project', '{}'))
    info = next((s for s in project.get('shots', []) if str(s['id']) == shot), None)
    if not info:
        raise ValueError('缺少对应的原始镜头范围')
    runs = [_take(scene, r, int(info['first']) + 1, int(info['end'])) for r in (reference, other)]
    chain = sorted(runs, key=lambda t: t[3])
    gap = chain[1][3] - chain[0][4] - 1
    fps = float(project['fps'])
    if gap < 0:
        raise ValueError('两人同时出现，不能接为同一人')
    if gap > fps * segments.VISIBLE_GAP_SECONDS:
        raise ValueError('间隔超过一秒，请检查是否同一角色')
    members = []
    for idx, (rig, _), _, first, last, _ in chain:
        members.extend(segments.bindings(rig) or [(idx, first, last)])
    if len({i for i, _, _ in members}) != len(members):
        raise ValueError('两段来源重复，无法接续')
    plan = segments._merge_plan(chain, fps)
    if not plan:
        raise ValueError('两段骨架、曲线或边界关键帧不兼容，原动作已保留')
    return runs, plan, members, gap


def inspect(scene, shot_id, reference_actor, other_actor):
    """Return the proposed handoff and a session-local guard without mutating the stage."""
    from .agent_action_edit import _slot_hash
    if not all(isinstance(x, str) and x.strip() for x in (shot_id, reference_actor, other_actor)):
        raise ValueError('请指定镜头和两段白模的骨架名称')
    reference = scene.objects.get(reference_actor)
    other = scene.objects.get(other_actor)
    if not all(color.generated(r) and str(r[color.SHOT]) == shot_id for r in (reference, other)):
        raise ValueError('请使用指定镜头内两段白模的骨架名称')
    runs, _, members, gap = _plan(scene, reference, other)
    # Frame-local scene revisions miss native edits on other frames. Include
    # both rigs, mesh visibility, keys, handles, slots and the retained colour.
    guard = [scene.session_uid, hash(scene['octap_previs_project'])]
    for _, (rig, mesh), *_ in runs:
        guard.append((rig.get('octap_previs_actor'), color._scope(rig, True),
                      rig.get(segments.SEGMENTS), rig.get('octap_previs_actor_segment')))
        for obj in (rig, mesh):
            action = obj.animation_data.action
            guard.append((obj.session_uid, obj.data.session_uid, action.session_uid,
                          obj.animation_data.action_slot.identifier,
                          _slot_hash(obj, action)))
        guard.append(tuple((s.material.session_uid, tuple(s.material.diffuse_color))
                           if s.material else None for s in mesh.material_slots))
    return dict(shot_id=shot_id, reference_actor=reference_actor, other_actor=other_actor,
                gap_frames=gap, source_segments=[dict(index=i, first=a, last=b) for i,a,b in members]), guard


def join(scene, reference, other):
    """Join evaluated source segments, keeping the reference rig and both originals."""
    runs, plan, members, gap = _plan(scene, reference, other)
    retained, removed = (t[1][1] for t in runs)
    history = _history(scene, other, removed)
    old_overrides = scene.get(color.OVERRIDES)
    scope = color._scope(other, True)
    overrides = color._read(scene, color.OVERRIDES)
    if scope and scope[1] in overrides.get(scope[0], {}) and not any(
            obj != other and color._scope(obj, True) == scope for obj in scene.objects):
        # The retired shot-local dye must not leak into a later retake.
        # Keep global choices and any scope still represented on stage.
        del overrides[scope[0]][scope[1]]
        if not overrides[scope[0]]:
            del overrides[scope[0]]
    archive = bpy.data.collections.new('OcTap · 接续前 · ' + reference.name)
    archive.use_fake_user = True
    active = [(obj, obj.animation_data.action, obj.animation_data.action_slot.identifier)
              for obj in (reference, retained)]
    old = {k: reference.get(k) for k in (*CACHE_KEYS, JOINED, segments.SEGMENTS)}
    old_history = scene.get(color.HISTORY)
    old_layers = [(obj, list(obj.users_collection)) for obj in (other, removed)]
    try:
        archive['original_action'] = active[0][1]
        archive['original_visibility'] = active[1][1]
        archive['original_history'] = old_history or '{}'
        archive['original_overrides'] = old_overrides or '{}'
        for k in (JOINED, segments.SEGMENTS):
            if k in reference:
                archive[k] = reference[k]
        for k in CACHE_KEYS:
            if k in reference:
                archive[k] = reference[k]
                del reference[k]
        segments._bind_plan(reference, retained, plan)
        reference[segments.SEGMENTS] = json.dumps(members, separators=(',', ':'))
        reference[JOINED] = archive
        reference.animation_data.action.name = reference.name + ' · 接续动作'
        for obj, layers in old_layers:
            archive.objects.link(obj)
            for layer in layers:
                layer.objects.unlink(obj)
        if old_history:
            scene[color.HISTORY] = history
        if old_overrides:
            scene[color.OVERRIDES] = json.dumps(overrides, ensure_ascii=False)
        scene.frame_set(scene.frame_current, subframe=scene.frame_subframe)
    except Exception:
        for obj, layers in old_layers:
            for layer in layers:
                if obj.name not in layer.objects:
                    layer.objects.link(obj)
        for obj, action, slot_id in active:
            ad = obj.animation_data
            ad.action = action
            ad.action_slot = next(slot for slot in action.slots if slot.identifier == slot_id)
        for key, value in old.items():
            _restore(reference, key, value)
        _restore(scene, color.HISTORY, old_history)
        _restore(scene, color.OVERRIDES, old_overrides)
        bpy.data.collections.remove(archive)
        raise
    return gap

