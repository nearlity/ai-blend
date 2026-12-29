"""Fit a fresh FK cast in metre space, leaving the local character asset alone."""
import numpy as np
from mathutils import Matrix

from . import base_bodies, previs_deck_contact as deck, previs_height, rig_adapter

M = base_bodies.MODEL_TO_BODY
NAMES = base_bodies.NAMES


def _vertices(mesh):
    xyz = np.empty(len(mesh.data.vertices)*3, dtype=np.float32)
    mesh.data.vertices.foreach_get('co', xyz)
    return xyz.reshape(-1, 3)


def normalize_for_previs(made, height_scale=1.):
    """Bake a single uniform body scale before point measurements or animation.

    A Rigify template is published by replacing the driver with a copy in
    the original units. Do not change its driver independently.
    """
    rig = made['armature']
    if (not rig.get('octap_custom_character') or rig.get('octap_rigify_template')
            or rig.get('octap_previs_cast_scale') or rig.animation_data or rig.parent):
        return made
    meshes = [o for o in made['objects'] if o.type == 'MESH' and o.parent == rig and o.data.vertices]
    if not meshes:
        return made
    if any(ob.data.users - int(ob.data.use_fake_user) > 1 or ob.data.library for ob in [rig, *meshes]):
        raise ValueError('请先为预演角色创建独立的本地副本')

    # Bind coordinates have already been transformed into the same armature
    # space by previs_cast.make. Use the real surface, not bone tails or widgets.
    bounds = [(float(z.min()), float(z.max())) for ob in meshes for z in [_vertices(ob)[:, 2]]]
    bottom, top = min(a for a, b in bounds), max(b for a, b in bounds)
    height = top-bottom
    if not np.isfinite(height) or height < 1.e-5:
        raise ValueError('角色身高无效，请检查网格与单位')
    bones = rig.data.bones
    ankle = min(bones[k+'_foot'].head_local.z for k in ('left', 'right'))
    span = bones['head'].head_local.z - ankle
    if not .40*height < span < 1.18*height:
        raise ValueError('头脚方向或比例异常，请校准角色正面和关节')

    ratio = previs_height.clamp(height_scale)
    scale = base_bodies.starter_height()*ratio/height
    transform = Matrix.Scale(scale, 4)
    if rig.get('octap_reference_pose'):
        from . import characters
        reference = rig_adapter.reference_for_copy(rig, characters.auto_mapping(rig), transform)
    else:
        reference = {}
    rig.data.transform(transform)
    for mesh in meshes:
        mesh.data.transform(transform, shape_keys=True)
        mesh.data.update()
    rig_adapter.preserve_reference(rig, reference)
    rig['octap_previs_cast_scale'] = scale
    rig['octap_previs_cast_height'] = ratio
    return made


def _shoe_probes(rig, rest):
    """Combine actual shoe meshes, including toes and weighted skin helpers."""
    coords, influences = [], []
    for ob in rig.children:
        if ob.type != 'MESH' or ob.find_armature() != rig or not ob.data.vertices:
            continue
        channels = {}
        for group in ob.vertex_groups:
            bone = rig.data.bones.get(group.name)
            # A static helper under a posed main bone inherits its rigid motion.
            while bone and bone.name not in NAMES:
                bone = bone.parent
            if bone:
                channels[group.index] = NAMES.index(bone.name)
        if not {4, 5, 7, 8, 10, 11}.intersection(channels.values()):
            continue
        vertices = _vertices(ob) @ M
        # Culling in the bind pose is independent of running or airborne motion.
        cutoff = max(rest[7, 1], rest[8, 1]) + .08
        candidates = np.flatnonzero(vertices[:, 1] <= cutoff)
        if not len(candidates):
            continue
        weights = np.zeros((len(candidates), len(NAMES)), dtype=np.float32)
        for row, idx in enumerate(candidates):
            for item in ob.data.vertices[int(idx)].groups:
                if item.group in channels:
                    weights[row, channels[item.group]] += item.weight
        weights /= np.maximum(weights.sum(axis=1, keepdims=True), 1.e-8)
        coords.append(vertices[candidates])
        influences.append(weights)
    if not coords:
        return []
    probes = deck.sole_probes(np.concatenate(coords), np.concatenate(influences))
    if len(probes) != 2 or any(len(v) < 3 for v, _ in probes):
        return []
    return probes


def _low(rotations, rest, probes):
    positions = deck._positions(rotations, np.zeros((len(rotations), 3)), rest)
    return np.minimum.reduce([deck._skin(rotations, positions, rest, side)[:, :, 2].min(axis=1)
                              for side in probes])


def align_custom_feet(rig, base_kind, source_rotations, target_rotations, roots, *, trusted=None):
    """Transfer the source sole trajectory, including the height of jumps."""
    if not rig.get('octap_previs_cast_scale') or not len(roots):
        return roots
    measured = np.ones(len(roots), dtype=bool) if trusted is None else np.broadcast_to(
        np.asarray(trusted, dtype=bool), (len(roots),))
    if not measured.any():
        return roots
    target_rest = np.array([rig.data.bones[n].head_local[:] for n in NAMES]) @ M
    probes = _shoe_probes(rig, target_rest)
    if not probes:
        return roots
    data = base_bodies.data()
    index = 0 if base_kind == 'BASE_1' else 1
    factor = float(rig.get('octap_previs_cast_height', 1.))
    source_rest = (data['joints'][index] @ M)*factor
    source_probes = deck.sole_probes((data['vertices'][index] @ M)*factor, data['weights'])
    if not source_probes:
        return roots
    difference = _low(source_rotations, source_rest, source_probes) - _low(
        target_rotations, target_rest, probes)
    if not np.isfinite(difference).all():
        return roots
    correction = np.clip(difference, -.25, .25)
    if len(correction) > 4:
        correction = deck._smooth(correction, 2)
    if not measured.all():
        # Fade near crop boundaries. Never displace frames without evidence.
        correction *= deck._smooth(measured.astype(float), 3) * measured
    result = roots.copy()
    result[:, 2] += correction
    rig['octap_previs_cast_sole_offset_max'] = float(np.max(np.abs(correction)))
    return result
