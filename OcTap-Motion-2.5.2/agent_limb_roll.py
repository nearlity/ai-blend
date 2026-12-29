"""Verify an isolated roll on a published one-segment mannequin, including its skin."""
import numpy as np


def control(rig, target):
    if rig.get('octap_block_preset') != 'RIGIFY' or not rig.animation_data.action.get('octap_rigify_native'):
        return None
    side, end = target.split('_')
    stem = 'upper_arm' if end == 'hand' else 'thigh'
    suffix = '.L' if side == 'left' else '.R'
    part = side + '_' + stem
    pose = rig.pose.bones
    tweak = pose.get(stem + '_tweak' + suffix)
    base = pose.get('MCH-' + stem + '_tweak' + suffix)
    deform = pose.get('DEF-' + stem + suffix)
    if not (tweak and base and deform and tweak.parent == base and deform.bone.bbone_segments == 1
            and deform.name + '.001' not in pose and tweak.rotation_mode == 'ZXY'
            and tuple(tweak.lock_rotation) == (True, False, True)):
        return None
    link = base.constraints.get('OcTap · Limb Roll')
    if not (link and link.type == 'COPY_ROTATION' and link.target == rig and link.influence == 1.
            and not link.mute and link.subtarget == 'ORG-' + stem + suffix
            and link.owner_space == link.target_space == 'POSE'):
        return None
    return tweak.name, part


def probe(context, rig, name):
    deform = 'DEF-' + name.replace('_tweak.', '.')
    meshes = [o for o in context.scene.objects if o.type == 'MESH' and not o.hide_render
              and o.find_armature() == rig and deform in o.vertex_groups]
    if len(meshes) != 1:
        raise ValueError('找不到唯一的白模蒙皮')
    skin = meshes[0]
    group = skin.vertex_groups[deform].index
    ids = [v.index for v in skin.data.vertices if any(w.group == group and w.weight > .999 for w in v.groups)]
    if len(ids) < 8:
        raise ValueError('缺少刚性肢段，保留原动作')
    def read():
        obj = skin.evaluated_get(context.evaluated_depsgraph_get())
        if obj.hide_render or len(obj.data.vertices) != len(skin.data.vertices):
            raise ValueError('白模可见性或拓扑发生变化')
        pts = np.array([tuple(obj.matrix_world @ obj.data.vertices[i].co) for i in ids])
        matrix = rig.matrix_world @ rig.pose.bones[deform].matrix
        return pts, np.array(matrix.to_quaternion())
    return read


def verify(before, after):
    xyz, rot = (np.array(a) for a in zip(*before))
    moved, turned = (np.array(a) for a in zip(*after))
    delta = np.linalg.norm(moved - xyz, axis=-1) * 1000.
    if not all(np.isfinite(a).all() for a in (delta, rot, turned)):
        raise ValueError('白模扭转评估出现无效坐标')
    # q and -q represent the same rotation. Compare the deformed segment and
    # its weighted vertices at the same exposure, including both boundaries.
    angle = 4 * np.degrees(np.arcsin(np.minimum(1., np.minimum(
        np.linalg.norm(turned - rot, axis=1), np.linalg.norm(turned + rot, axis=1)) / 2)))
    active = (delta.max(axis=1) > .01) & (angle > .01)
    if (delta[[0,-1]].max() > .02 or angle[[0,-1]].max() > .01 or not active[2:-2:2].any()):
        raise ValueError('白模蒙皮未随扭转变化或段端姿态改变，已撤销')
    return dict(max_skin_change_mm=float(delta.max()), max_segment_degrees=float(angle.max()))
