"""Human rig profiles and guided, non-destructive local binding.

This module only creates data. Registration and UI belong to the host add-on.
Guide positions use world coordinates (+Z up, -Y front, character left +X).
"""
from __future__ import annotations

import hashlib
import json
import math
import uuid

import bpy
from mathutils import Vector

from . import storage


CORE = ("hips", "spine", "head", "left_upper_arm", "left_forearm", "left_hand",
        "right_upper_arm", "right_forearm", "right_hand", "left_thigh", "left_shin",
        "left_foot", "right_thigh", "right_shin", "right_foot")
ALIASES = {
    "hips": ("hips", "pelvis", "hip"),
    "spine": ("spine", "spine01", "spine1"),
    "chest": ("spine1", "spine02", "spine2", "chest"),
    "upper_chest": ("spine2", "spine03", "upperchest"),
    "neck": ("neck", "neck01", "neck1"),
    "head": ("head", "head01"),
}
for _side in ("left", "right"):
    _short = _side[0]
    for _part, _names in {
        "shoulder": ("shoulder", "clavicle", "clav"),
        "upper_arm": ("arm", "upperarm", "uparm"),
        "forearm": ("forearm", "lowerarm"),
        "hand": ("hand", "wrist"),
        "thigh": ("upleg", "upperleg", "thigh"),
        "shin": ("leg", "lowerleg", "shin", "calf"),
        "foot": ("foot", "ankle"),
        "toe": ("toebase", "toe", "ball"),
    }.items():
        ALIASES[f"{_side}_{_part}"] = tuple(
            n for name in _names for n in (_side + name, _short + name, name + _short))
    for _finger in ("thumb", "index", "middle", "ring", "pinky"):
        for _index in range(1, 4):
            ALIASES[f"{_side}_{_finger}_{_index}"] = (
                f"{_side}hand{_finger}{_index}", f"{_side}{_finger}{_index}",
                f"{_finger}{_index}{_short}", f"{_finger}0{_index}{_short}")


def detect_armature(context):
    obj = context.object
    if obj and obj.type == 'ARMATURE':
        return obj
    if obj:
        armature = obj.find_armature()
        if armature:
            return armature
    return next((obj for obj in context.selected_objects if obj.type == 'ARMATURE'), None)


def _normal_name(name):
    name = name.split(':')[-1].lower()
    for prefix in ('mixamorig', 'def-', 'org-', 'bip001', 'bip01'):
        if name.startswith(prefix):
            name = name[len(prefix):]
    return ''.join(ch for ch in name if ch.isalnum())


def auto_mapping(armature, *, fill_missing=False):
    if armature is None or armature.type != 'ARMATURE':
        raise ValueError("请选择角色骨架")
    from . import previs_rigify
    native=previs_rigify.generated(armature)
    saved = armature.get('octap_mapping')
    valid = {}
    if saved:
        try:
            mapping = json.loads(saved)
            if isinstance(mapping, dict):
                valid = {k: v for k, v in mapping.items() if k in ALIASES and v in armature.data.bones}
                if valid and not fill_missing and not native:
                    return valid
        except (ValueError, TypeError):
            pass
    if native:
        return dict(previs_rigify.mapping(armature),**valid)
    from . import rig_adapter
    for key, name in rig_adapter.mapping(armature).items():
        if key not in valid and name not in valid.values():
            valid[key] = name
    normalized = {}
    for bone in armature.data.bones:
        normalized.setdefault(_normal_name(bone.name), []).append(bone.name)
    result, used = dict(valid), set(valid.values())
    for canonical, aliases in ALIASES.items():
        if canonical in result:
            continue
        # The module's own names take precedence over fuzzy external names.
        names = [_normal_name(canonical)] + list(aliases)
        for name in names:
            matches = [n for n in normalized.get(name, ()) if n not in used]
            if len(matches) == 1:
                result[canonical] = matches[0]
                used.add(matches[0])
                break
    return result


def validate_mapping(armature, mapping, require_core=True):
    if armature is None or armature.type != 'ARMATURE':
        raise ValueError("请选择角色骨架")
    from . import previs_rigify
    if previs_rigify.metarig(armature):
        raise ValueError('这是 Rigify 元骨架，请先 Generate Rig，再选择生成的控制骨架')
    if not isinstance(mapping, dict):
        raise ValueError("骨骼对应格式不正确")
    mapping = {str(k): str(v) for k, v in mapping.items() if v}
    unknown = [k for k in mapping if k not in ALIASES]
    missing = [name for name in mapping.values() if name not in armature.data.bones]
    if unknown or missing:
        raise ValueError("骨骼对应包含不存在的骨骼或部位")
    if len(set(mapping.values())) != len(mapping):
        raise ValueError("同一骨骼不能对应两个部位")
    if require_core:
        absent = [key for key in CORE if key not in mapping]
        if absent:
            raise ValueError("请补充骨骼对应：" + ', '.join(absent))
    return mapping


def rig_kind(armature):
    from . import previs_rigify, rig_adapter
    if previs_rigify.generated(armature):return 'RIGIFY'
    if previs_rigify.metarig(armature):return 'RIGIFY_META'
    if rig_adapter.is_arp(armature):return 'CONTROL_RIG'
    names = [b.name for b in armature.data.bones]
    if armature.data.get('rig_id') or any(n.startswith('MCH-') for n in names):
        return 'CONTROL_RIG'
    if any(n.startswith('c_') for n in names) and any(n.startswith('cc_') for n in names):
        return 'CONTROL_RIG'
    return 'MIXAMO' if any('mixamorig' in n.lower() for n in names) else 'FK'


def _rest_geometry_fingerprint(armature):
    data = [(b.name, b.parent.name if b.parent else '',
             [round(x, 7) for row in b.matrix_local for x in row], round(b.length, 7))
            for b in armature.data.bones]
    return hashlib.sha256(json.dumps(data, separators=(',', ':')).encode()).hexdigest()


def rest_fingerprint(armature):
    data = (_rest_geometry_fingerprint(armature), armature.get('octap_reference_pose', ''),
            [round(x, 7) for row in armature.matrix_world.to_3x3() for x in row])
    return hashlib.sha256(json.dumps(data, separators=(',', ':')).encode()).hexdigest()


def reference_matrices(armature, mapping):
    text = armature.get('octap_reference_pose')
    if not text:
        return {key: armature.data.bones[name].matrix_local.copy() for key, name in mapping.items()}
    from mathutils import Matrix
    try:
        reference = json.loads(text)
        if reference['base_fingerprint'] != _rest_geometry_fingerprint(armature):
            raise ValueError("骨架已变动，请重新设置校准姿态")
        if any(reference['mapping'].get(key) != name for key, name in mapping.items()):
            raise ValueError("骨骼对应已变动，请重新设置校准姿态")
        return {key: Matrix(reference['matrices'][key]) for key in mapping}
    except (KeyError, TypeError, json.JSONDecodeError):
        raise ValueError("校准姿态记录不完整，请重新校准")


def save_profile(armature, mapping=None, use_current_pose=False, clear_reference=False):
    mapping = validate_mapping(armature, mapping if mapping is not None else auto_mapping(armature))
    if use_current_pose:
        bpy.context.view_layer.update()
        armature['octap_reference_pose'] = json.dumps({
            'base_fingerprint': _rest_geometry_fingerprint(armature), 'mapping': mapping,
            'matrices': {key: [list(row) for row in armature.pose.bones[name].matrix]
                         for key, name in mapping.items()},
        })
    elif clear_reference and 'octap_reference_pose' in armature:
        del armature['octap_reference_pose']
    reference = reference_matrices(armature, mapping)
    profile_id = armature.get('octap_profile_id') or uuid.uuid4().hex
    profile = {
        'version': 1, 'id': profile_id, 'name': armature.name, 'armature_name': armature.name,
        'kind': rig_kind(armature), 'mapping': mapping, 'rest_fingerprint': rest_fingerprint(armature),
        'rest_matrices': {k: [list(row) for row in armature.data.bones[v].matrix_local]
                          for k, v in mapping.items()},
        'calibration': {'heading': 0.0, 'scale': 1.0, 'ground': 0.0,
                        'reference': 'CURRENT_POSE' if armature.get('octap_reference_pose') else 'REST',
                        'reference_matrices': {key: [list(row) for row in matrix] for key, matrix in reference.items()}},
    }
    storage.atomic_json(storage.data_root() / 'library' / 'profiles' / f'{profile_id}.json', profile)
    armature['octap_profile_id'] = profile_id
    armature['octap_mapping'] = json.dumps(mapping, ensure_ascii=False)
    return profile


def list_profiles():
    folder = storage.data_root() / 'library' / 'profiles'
    if not folder.exists():
        return []
    return [profile for path in sorted(folder.glob('*.json'))
            if isinstance(profile := storage.read_json(path), dict) and profile.get('version') == 1]


def _sources(context):
    meshes = [o for o in context.selected_objects if o.type == 'MESH']
    if not meshes:
        raise ValueError("请先选中未绑定的人形网格")
    if any(binding_rig(obj) for obj in meshes):
        raise ValueError("已绑定角色请使用骨骼校准；本地绑骨只处理未绑定副本")
    if any(not obj.data.vertices for obj in meshes):
        raise ValueError("所选网格没有顶点")
    return meshes


def binding_rig(obj):
    """Deleted bones leave an Armature modifier that still resolves in Blender."""
    if obj is None or obj.type not in {'MESH', 'ARMATURE'}:
        return None
    rig = obj if obj.type == 'ARMATURE' else obj.find_armature()
    return rig if rig is not None and len(rig.data.bones) else None


def _bbox(meshes):
    points = [obj.matrix_world @ Vector(corner) for obj in meshes for corner in obj.bound_box]
    low = Vector(tuple(min(v[i] for v in points) for i in range(3)))
    high = Vector(tuple(max(v[i] for v in points) for i in range(3)))
    return low, high


def _select(context, objects, active=None):
    if context.object and context.object.mode != 'OBJECT':
        bpy.ops.object.mode_set(mode='OBJECT')
    for obj in context.selected_objects:
        obj.select_set(False)
    for obj in objects:
        obj.select_set(True)
    context.view_layer.objects.active = active or (objects[0] if objects else None)


def create_guides(context):
    from . import segmented_binding
    context.view_layer.update()
    meshes = _sources(context)
    low, high = _bbox(meshes)
    height = high.z - low.z
    if height <= 1e-5 or high.x - low.x <= 1e-5:
        raise ValueError("模型尺寸不正确；请让头朝 +Z，正面朝 -Y")
    center = (low + high) * 0.5
    width = high.x - low.x
    points = {
        'hips': (0, 0, .52), 'spine': (0, 0, .64), 'chest': (0, 0, .76),
        'neck': (0, 0, .85), 'head': (0, 0, .90), 'head_top': (0, 0, .985),
    }
    for side, sign in (('left', 1), ('right', -1)):
        for name, x, y, z in (
            ('shoulder', .11, 0, .79), ('upper_arm', .16, 0, .79),
            ('forearm', .31, -.015, .78), ('hand', .43, 0, .77), ('hand_tip', .49, 0, .77),
            ('thigh', .07, 0, .51), ('shin', .075, -.025, .29),
            ('foot', .08, 0, .065), ('toe', .08, -.09, .035), ('toe_tip', .08, -.14, .035),
        ):
            # Arms follow mesh width; legs follow body height rather than T-pose span.
            x_factor = width if name in {'shoulder', 'upper_arm', 'forearm', 'hand', 'hand_tip'} else height
            points[f'{side}_{name}'] = (sign * x * x_factor / height, y, z)
    fit = segmented_binding.detect(meshes)
    group = bpy.data.objects.new('OcTap 关节标记', None)
    context.collection.objects.link(group)
    group['octap_guides'] = True
    group['source_names'] = json.dumps([o.name for o in meshes], ensure_ascii=False)
    group['center_x'] = center.x
    group['instruction'] = '正面 -Y / 头朝 +Z；先调整关节，再生成绑定副本'
    for name, coords in points.items():
        obj = bpy.data.objects.new(name, None)
        obj.empty_display_type = 'SPHERE'
        obj.empty_display_size = height * .012
        obj.show_in_front = True
        obj.color = (.15, .8, 1, 1) if name.startswith('left') else (1, .45, .15, 1)
        obj['octap_joint'] = name
        context.collection.objects.link(obj)
        obj.parent = group
        obj.location = (center.x + coords[0] * height, center.y + coords[1] * height,
                        low.z + coords[2] * height)
        if fit:
            obj.location = fit[0][name]
    _select(context, [group])
    context.view_layer.update()
    return group


def find_guides(context):
    obj = context.object
    if obj and obj.get('octap_guides'):
        return obj
    if obj and obj.parent and obj.parent.get('octap_guides'):
        return obj.parent
    matches = [o for o in context.scene.objects if o.get('octap_guides')]
    if len(matches) == 1:
        return matches[0]
    raise ValueError("请选中对应的关节标记组")


def mirror_guides(guides, side='LEFT'):
    if not guides or not guides.get('octap_guides'):
        raise ValueError("请选择关节标记组")
    joints = {obj.get('octap_joint'): obj for obj in guides.children if obj.get('octap_joint')}
    source, dest = ('left_', 'right_') if side.upper() == 'LEFT' else ('right_', 'left_')
    # Mirror in guide-local coordinates, preserving a rotated/moved guide group.
    center_x = float(guides.get('center_x', 0))
    count = 0
    for key, obj in joints.items():
        if key.startswith(source) and (target := joints.get(dest + key[len(source):])):
            target.location = (-obj.location.x + 2 * center_x, obj.location.y, obj.location.z)
            count += 1
    return count


def _bone_layout():
    layout = [
        ('hips', 'hips', 'spine', None), ('spine', 'spine', 'chest', 'hips'),
        ('chest', 'chest', 'neck', 'spine'), ('neck', 'neck', 'head', 'chest'),
        ('head', 'head', 'head_top', 'neck'),
    ]
    for side in ('left', 'right'):
        for name, end, parent in (
            ('shoulder', 'upper_arm', 'chest'), ('upper_arm', 'forearm', f'{side}_shoulder'),
            ('forearm', 'hand', f'{side}_upper_arm'), ('hand', 'hand_tip', f'{side}_forearm'),
            ('thigh', 'shin', 'hips'), ('shin', 'foot', f'{side}_thigh'),
            ('foot', 'toe', f'{side}_shin'), ('toe', 'toe_tip', f'{side}_foot'),
        ):
            layout.append((f'{side}_{name}', f'{side}_{name}', f'{side}_{end}', parent))
    return layout


def _segmented_mannequin(mesh):
    """Recognize the rigid head, trunk and eight links of a block mannequin.

    Require separate solid components, two symmetric limb chains and a trunk.
    Continuous skin, clothing shells, fingers and ambiguous/extended poses
    stay on the heat solver. Use world geometry so object and vertex names,
    materials, vertex ordering and uniform scale do not affect recognition.
    """
    data = mesh.data
    if not 80 <= len(data.vertices) <= 4096 or not data.polygons:
        return {}
    from . import segmented_binding
    points = [mesh.matrix_world @ vertex.co for vertex in data.vertices]
    components = segmented_binding._islands(points, (e.vertices for e in data.edges), False)
    return _simple_parts(points, components)


def _simple_parts(points, components):
    islands = []
    for ids in components:
        if len(ids) < 8 or len(islands) >= 10:
            return {}
        low = Vector(tuple(min(points[i][k] for i in ids) for k in range(3)))
        high = Vector(tuple(max(points[i][k] for i in ids) for k in range(3)))
        islands.append((ids, low, high, (high + low) * .5))
    if len(islands) != 10:
        return {}
    low = Vector(tuple(min(p[1][k] for p in islands) for k in range(3)))
    high = Vector(tuple(max(p[2][k] for p in islands) for k in range(3)))
    height = high.z - low.z
    if height < 1e-6:
        return {}
    axis = (low.x + high.x) * .5
    central = sorted((part for part in islands if abs(part[3].x-axis) < .025*height),
                     key=lambda part: part[3].z)
    if len(central) != 2:
        return {}
    torso, head = central
    if (abs(torso[2].z - head[1].z) > .06*height or
            torso[1].z > low.z + .62*height or head[1].z < low.z + .74*height):
        return {}
    parts = {'chest': torso, 'head': head}
    for side, sign in (('left', 1), ('right', -1)):
        limbs = sorted((part for part in islands if (part[3].x-axis)*sign >= .025*height),
                       key=lambda part: (part[3].x-axis)*sign)
        if len(limbs) != 4:
            return {}
        for pair, upper_name, lower_name, hip in ((limbs[:2], 'thigh', 'shin', True),
                                                  (limbs[2:], 'upper_arm', 'forearm', False)):
            lower, upper = sorted(pair, key=lambda part: part[3].z)
            if (abs(lower[2].z - upper[1].z) > .065*height or
                    abs(lower[3].x - upper[3].x) > .12*height or
                    any(len(p[0]) > 64 or p[2].z-p[1].z < .12*height or
                        p[2].x-p[1].x > p[2].z-p[1].z for p in pair)):
                return {}
            if hip:
                if lower[1].z > low.z + .10*height or abs(upper[2].z - torso[1].z) > .09*height:
                    return {}
            elif abs(upper[2].z - torso[2].z) > .10*height or lower[1].z < low.z + .23*height:
                return {}
            parts[side+'_'+upper_name], parts[side+'_'+lower_name] = upper, lower
    for key in ('thigh', 'shin', 'upper_arm', 'forearm'):
        left, right = parts['left_'+key][3], parts['right_'+key][3]
        if abs(left.x+right.x-2*axis) > .08*height or abs(left.z-right.z) > .055*height:
            return {}
    return parts


def _weight_coverage(mesh, rig):
    group_ids = {g.index for g in mesh.vertex_groups if g.name in rig.data.bones}
    return sum(any(g.group in group_ids and g.weight > 1e-6 for g in v.groups)
               for v in mesh.data.vertices) / max(1, len(mesh.data.vertices))


def _proxy_weight_candidate(context, mesh, rig, resolution=100):
    """Solve on a disposable voxel surface and transfer only deform weights.

    The recipient is a separate mesh copy too: unsuccessful transfer cannot
    damage direct Bone Heat weights, topology, materials, UVs or shape keys.
    Returned weights are plain data and neither temporary object is retained.
    """
    created = []
    selected, active = list(context.selected_objects), context.view_layer.objects.active
    try:
        points = [mesh.matrix_world @ vertex.co for vertex in mesh.data.vertices]
        if not points:
            raise ValueError('代理权重需要有面的网格')
        extent = max(max(p[i] for p in points) - min(p[i] for p in points) for i in range(3))
        if extent <= 1e-6 or not mesh.data.polygons:
            raise ValueError('网格没有可体素化的表面')
        voxel_size = extent / max(48, min(int(resolution), 160))
        proxy_data = bpy.data.meshes.new('OcTap 临时权重代理')
        proxy_data.from_pydata(points, [], [list(p.vertices) for p in mesh.data.polygons])
        proxy_data.update()
        proxy = bpy.data.objects.new('OcTap 临时权重代理', proxy_data)
        context.collection.objects.link(proxy)
        created.append(proxy)
        _select(context, [proxy])
        remesh = proxy.modifiers.new('封闭代理', 'REMESH')
        remesh.mode, remesh.voxel_size = 'VOXEL', voxel_size
        remesh.use_smooth_shade = True
        bpy.ops.object.modifier_apply(modifier=remesh.name)
        if not proxy.data.polygons or len(proxy.data.vertices) > 300000:
            raise ValueError('代理表面无效或过密，请先整理分离部件/薄片')
        if len(proxy.data.polygons) > 16000:
            reduce = proxy.modifiers.new('代理减面', 'DECIMATE')
            reduce.ratio = 16000 / len(proxy.data.polygons)
            bpy.ops.object.modifier_apply(modifier=reduce.name)
        _select(context, [proxy, rig], rig)
        bpy.ops.object.parent_set(type='ARMATURE_AUTO')
        context.view_layer.update()
        proxy_coverage = _weight_coverage(proxy, rig)
        if proxy.find_armature() != rig or proxy_coverage < .98:
            raise ValueError(f'代理骨热覆盖不足（{proxy_coverage:.1%}）；请调整关节点或分离衣物')
        candidate = mesh.copy()
        candidate.data = mesh.data.copy()
        candidate.name = 'OcTap 临时权重转移'
        candidate.animation_data_clear()
        candidate.modifiers.clear()
        candidate.parent = None
        context.collection.objects.link(candidate)
        candidate.matrix_world = mesh.matrix_world.copy()
        created.append(candidate)
        # Copy group definitions before clear so Blender also removes all
        # inherited deform data from the mesh, then introduce a fresh layout.
        candidate.vertex_groups.clear()
        for bone in rig.data.bones:
            candidate.vertex_groups.new(name=bone.name)
        transfer = candidate.modifiers.new('代理权重', 'DATA_TRANSFER')
        transfer.object = proxy
        transfer.use_vert_data = True
        transfer.data_types_verts = {'VGROUP_WEIGHTS'}
        transfer.vert_mapping = 'POLYINTERP_NEAREST'
        transfer.layers_vgroup_select_src = 'ALL'
        transfer.layers_vgroup_select_dst = 'NAME'
        transfer.mix_mode, transfer.mix_factor = 'REPLACE', 1.
        _select(context, [candidate])
        bpy.ops.object.modifier_apply(modifier=transfer.name)
        context.view_layer.update()
        names = {group.index: group.name for group in candidate.vertex_groups if group.name in rig.data.bones}
        weights = {name: [] for name in names.values()}
        for vertex in candidate.data.vertices:
            valid = [(names[group.group], group.weight) for group in vertex.groups if group.group in names and group.weight > 1e-6]
            total = sum(weight for _, weight in valid)
            for name, weight in valid:
                weights[name].append((vertex.index, weight / total))
        report = {'method': 'voxel_proxy_data_transfer', 'proxy_vertices': len(proxy.data.vertices),
                  'proxy_faces': len(proxy.data.polygons), 'voxel_size': voxel_size,
                  'proxy_heat_coverage': proxy_coverage, 'coverage': _weight_coverage(candidate, rig)}
        return weights, report
    finally:
        if context.object and context.object.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')
        for obj in reversed(created):
            block = obj.data
            bpy.data.objects.remove(obj, do_unlink=True)
            if block.users == 0:
                bpy.data.meshes.remove(block)
        _select(context, [obj for obj in selected if obj.name in context.scene.objects],
                active if active and active.name in context.scene.objects else None)


def _apply_weight_candidate(mesh, rig, weights, only_indices=None):
    for group in list(mesh.vertex_groups):
        if group.name in rig.data.bones:
            if only_indices is None:
                mesh.vertex_groups.remove(group)
            elif only_indices:
                group.remove(list(only_indices))
    for name, rows in weights.items():
        group = mesh.vertex_groups.get(name) or mesh.vertex_groups.new(name=name)
        for index, value in rows:
            if only_indices is None or index in only_indices:
                group.add([index], value, 'REPLACE')


def bind_mesh_weights(context, mesh, rig, *, method='AUTO', rigid_groups=None):
    """Bind a disposable user-model copy; keep direct heat when it succeeds.

    AUTO tries a voxel candidate only after poor/failed direct heat. DIRECT and
    PROXY are explicit diagnostic routes, useful for deformation comparisons.
    Coverage reports allocation, never a claim of skin deformation quality.
    """
    if method not in {'AUTO', 'DIRECT', 'PROXY'}:
        raise ValueError('未知权重方式')
    groups = {}
    if method == 'AUTO':
        groups = rigid_groups or {name: part[0] for name, part in _segmented_mannequin(mesh).items()}
    if groups and all(name in rig.data.bones for name in groups):
        world = mesh.matrix_world.copy()
        _select(context, [mesh, rig], rig)
        bpy.ops.object.parent_set(type='ARMATURE', keep_transform=True)
        mesh.matrix_world = world
        for group in list(mesh.vertex_groups):
            if group.name in rig.data.bones:
                mesh.vertex_groups.remove(group)
        for name, indices in groups.items():
            mesh.vertex_groups.new(name=name).add(indices, 1., 'REPLACE')
        report = {'method': 'rigid_segments', 'segments': len(groups), 'final_coverage': _weight_coverage(mesh, rig),
                  'nearest_repaired_vertices': 0, 'proxy_attempted': False}
        mesh['octap_weight_method'] = report['method']
        mesh['octap_weight_report'] = json.dumps(report)
        mesh['octap_weight_repaired_vertices'] = 0
        mesh['octap_weight_note'] = '独立硬质部件已绑定，请播放测试动作检查关节'
        return report
    heat_error = ''
    for group in list(mesh.vertex_groups):
        if group.name in rig.data.bones:
            mesh.vertex_groups.remove(group)
    _select(context, [mesh, rig], rig)
    try:
        bpy.ops.object.parent_set(type='ARMATURE_AUTO')
    except RuntimeError as exc:
        heat_error = str(exc)
    context.view_layer.update()
    direct_coverage = _weight_coverage(mesh, rig)
    report = {'method': 'direct_bone_heat', 'direct_coverage': direct_coverage,
              'heat_error': heat_error, 'proxy_attempted': False}
    if method == 'PROXY' or (method == 'AUTO' and (heat_error or direct_coverage < .98)):
        report['proxy_attempted'] = True
        try:
            weights, proxy_report = _proxy_weight_candidate(context, mesh, rig)
            report['proxy'] = proxy_report
            if method == 'PROXY' or proxy_report['coverage'] > direct_coverage + .001:
                if method == 'AUTO' and direct_coverage >= .5:
                    group_ids = {group.index for group in mesh.vertex_groups if group.name in rig.data.bones}
                    uncovered = {vertex.index for vertex in mesh.data.vertices
                                 if not any(group.group in group_ids and group.weight > 1e-6 for group in vertex.groups)}
                    _apply_weight_candidate(mesh, rig, weights, uncovered)
                    report['method'] = 'bone_heat_proxy_fill'
                    group_ids = {group.index for group in mesh.vertex_groups if group.name in rig.data.bones}
                    filled = sum(any(group.group in group_ids and group.weight > 1e-6 for group in mesh.data.vertices[index].groups)
                                 for index in uncovered)
                    report['proxy_fill_attempted_vertices'] = len(uncovered)
                    report['proxy_filled_vertices'] = filled
                else:
                    _apply_weight_candidate(mesh, rig, weights)
                    report['method'] = 'voxel_proxy_data_transfer'
        except (RuntimeError, ValueError) as exc:
            report['proxy_error'] = str(exc)
            if method == 'PROXY':
                raise ValueError('代理权重失败：' + str(exc)) from exc
    coverage = _weight_coverage(mesh, rig)
    if mesh.find_armature() != rig:
        # A failed automatic parenting can leave valid candidate weights but no
        # deformation modifier. Establish just that relationship explicitly.
        _select(context, [mesh, rig], rig)
        bpy.ops.object.parent_set(type='ARMATURE')
    if coverage < .5:
        detail = report.get('proxy_error') or heat_error
        raise ValueError(f'权重覆盖不足（{coverage:.1%}），请调整关节点、清理重叠衣物或使用网页绑骨。{detail}')
    repaired = _repair_isolated_weights(mesh, rig) if coverage < 1 else 0
    report.update(coverage_before_nearest_repair=coverage, nearest_repaired_vertices=repaired,
                  final_coverage=_weight_coverage(mesh, rig))
    mesh['octap_bone_heat_coverage'] = direct_coverage
    mesh['octap_weight_method'] = report['method']
    mesh['octap_weight_report'] = json.dumps(report, ensure_ascii=False)
    mesh['octap_weight_repaired_vertices'] = repaired
    mesh['octap_weight_note'] = ({'voxel_proxy_data_transfer': '代理表面权重已转移，请测试肩髋与衣物',
                                'bone_heat_proxy_fill': '保留骨热权重，缺失部分已用代理补权；请测试变形'}.get(report['method'], '请测试肩髋变形'))
    if repaired:
        mesh['octap_weight_note'] += f'；{repaired} 个顶点按最近骨补权'
    return report


def _repair_isolated_weights(mesh, rig):
    """Assign only heat-unassigned vertices; report repairs for visual review.

    Separate eyes/joint shells may be unreachable by bone heat. This geometric
    fallback is deliberately limited to uncovered vertices, not a silent second
    auto-skinning algorithm for an entirely failed mesh.
    """
    group_ids = {g.index for g in mesh.vertex_groups if g.name in rig.data.bones}
    bones = [b for b in rig.data.bones if b.use_deform]
    if not bones:
        raise ValueError('骨架没有可蒙皮的变形骨')
    transform = rig.matrix_world.inverted() @ mesh.matrix_world
    repaired = 0
    for vertex in mesh.data.vertices:
        if any(g.group in group_ids and g.weight > 1e-6 for g in vertex.groups):
            continue
        point = transform @ vertex.co
        distances = []
        for bone in bones:
            segment = bone.tail_local - bone.head_local
            fraction = max(0, min(1, (point - bone.head_local).dot(segment) / max(segment.length_squared, 1e-12)))
            distance = (point - bone.head_local - segment * fraction).length
            distances.append((distance, bone.name))
        distances.sort()
        # Use the nearest segment for independent rigid islands (eyes/joint shells).
        distance, name = distances[0]
        group = mesh.vertex_groups.get(name) or mesh.vertex_groups.new(name=name)
        group.add([vertex.index], 1.0, 'REPLACE')
        repaired += 1
    return repaired


def _restore_visibility(scene, saved):
    restored = 0
    layer = scene.view_layers.get(saved['view_layer'])
    for row in saved['sources']:
        source = scene.objects.get(row['name'])
        if source is None:
            continue
        source.hide_viewport = row['hide_viewport']
        source.hide_render = row['hide_render']
        if layer and source.name in layer.objects:
            source.hide_set(row['hide_layer'], view_layer=layer)
        restored += 1
    return restored


def restore_source_visibility(context, armature):
    """Restore visibility only; original mesh data, transforms and weights never change."""
    if not armature or not armature.get('octap_source_visibility'):
        raise ValueError("该角色没有原模型可见性记录")
    saved, sources, _copies = _binding_pair(context, armature)
    saved = dict(saved, sources=[dict(row, name=sources[row['name']].name) for row in saved['sources']])
    restored = _restore_visibility(context.scene, saved)
    if not restored:
        raise ValueError("原模型已被移除或重命名，请在大纲视图手动恢复显示")
    return restored


def binding_guides(context, rig):
    group = rig.get('octap_binding_guides')
    if (group is not None and group.type == 'EMPTY' and group.get('octap_guides')
            and context.scene.objects.get(group.name) == group):
        return group
    return None


def visible_binding_markers(layer, group):
    if group is None:
        return []
    return [obj for obj in (group, *group.children)
            if (obj == group or (obj.type == 'EMPTY' and obj.get('octap_joint')))
            and obj.name in layer.objects and not obj.hide_get(view_layer=layer) and not obj.hide_viewport]


def binding_copies(scene, rig):
    return [obj for obj in scene.objects if obj.type == 'MESH'
            and obj.get('octap_source') and obj.find_armature() == rig]


def source_for_copy(scene, obj):
    source = obj.get('octap_source_object')
    if source and source.type == 'MESH' and scene.objects.get(source.name) == source:
        return source
    return None


def confirm_binding_source(context, rig, copy, source):
    copies = binding_copies(context.scene, rig)
    if copy not in copies or source_for_copy(context.scene, copy):
        raise ValueError('绑定副本已更换，请重新打开确认窗口')
    if (not source or source.type != 'MESH' or context.scene.objects.get(source.name) != source
            or source == copy or binding_rig(source) or source.get('octap_source')):
        raise ValueError('请选择当前场景中对应的原始未绑定网格')
    if any(source_for_copy(context.scene, other) == source for other in copies):
        raise ValueError('这个网格已与当前角色的另一部分配对')
    copy['octap_source_object'] = source


def _binding_pair(context, rig):
    saved = json.loads(rig['octap_source_visibility'])
    copies = binding_copies(context.scene, rig)
    if len(copies) != len(saved['sources']) or {obj['octap_source'] for obj in copies} != {row['name'] for row in saved['sources']}:
        raise ValueError('绑定副本与原记录不符，请先检查角色的网格归属')
    sources = {}
    for obj in copies:
        name = obj['octap_source']
        source = source_for_copy(context.scene, obj)
        if source:
            sources[name] = source
    if not copies or any(row['name'] not in sources for row in saved['sources']):
        raise ValueError('源模型关联缺失，请在绑定页点“指定源网格”确认原件')
    return saved, sources, copies


def switch_binding_display(context, rig):
    """Alternate the paired meshes only, preserving each copy's display flags."""
    saved, sources, copies = _binding_pair(context, rig)
    show_source = not rig.get('octap_viewing_source', False)
    layer = context.view_layer if show_source else (
        context.scene.view_layers.get(rig.get('octap_comparison_layer', '')) or context.view_layer)
    if any(obj.name not in layer.objects for obj in [rig, *copies, *sources.values()]):
        raise ValueError('请先在当前视图层启用角色和源模型集合')
    originals = set(sources.values())
    shared = set()
    for other in context.scene.objects:
        if other != rig and other.type == 'ARMATURE' and other.get('octap_viewing_source'):
            shared.update(originals.intersection(source_for_copy(context.scene, obj)
                                                 for obj in binding_copies(context.scene, other)))
            if show_source and shared:
                raise ValueError(f'源网格正在由“{other.name}”显示，请先切回该角色的绑定结果')
    if show_source:
        rig['octap_comparison_layer'] = layer.name
        rig['octap_bound_display'] = json.dumps([
            (obj.name, obj.hide_get(view_layer=layer), obj.hide_render) for obj in [rig, *copies]
        ], ensure_ascii=False)
        for obj in [rig, *copies]:
            obj.hide_set(True, view_layer=layer)
            obj.hide_render = True
        for row in saved['sources']:
            obj = sources[row['name']]
            obj.hide_viewport = row['hide_viewport']
            obj.hide_render = row['hide_render']
            obj.hide_set(row['hide_layer'], view_layer=layer)
    else:
        for obj in originals - shared:
            obj.hide_set(True, view_layer=layer)
            obj.hide_render = True
        original = {name: (hidden, render) for name, hidden, render
                    in json.loads(rig.get('octap_bound_display', '[]'))}
        for obj in [rig, *copies]:
            hidden, render = original.get(obj.name, (False, False))
            obj.hide_set(hidden, view_layer=layer)
            obj.hide_render = render
        if rig.name in context.view_layer.objects and rig.visible_get(view_layer=context.view_layer):
            _select(context, [rig])
    rig['octap_viewing_source'] = show_source
    return show_source


def build_rig(context, guides=None, *, register_profile=True):
    from . import segmented_binding
    context.view_layer.update()
    guides = guides or find_guides(context)
    if not guides.get('octap_guides'):
        raise ValueError("请选择关节标记组")
    try:
        names = json.loads(guides['source_names'])
        meshes = [context.scene.objects.get(name) for name in names]
    except (KeyError, ValueError):
        raise ValueError("关节标记缺少源模型，请重新创建")
    if not meshes or any(obj is None or obj.type != 'MESH' for obj in meshes):
        raise ValueError("源模型已被移除或重命名，请重新创建关节标记")
    if any(binding_rig(obj) for obj in meshes):
        raise ValueError("源模型已经绑定；请使用未绑定副本")
    joints = {obj.get('octap_joint'): obj.matrix_world.translation.copy() for obj in guides.children
              if obj.get('octap_joint')}
    layout = _bone_layout()
    for name, head, tail, _ in layout:
        if head not in joints or tail not in joints:
            raise ValueError(f"缺少关节标记：{name}")
        if (joints[head] - joints[tail]).length < 1e-5:
            raise ValueError(f"关节重合：{name}")
    created = []
    armature = None
    visibility = {'version': 1, 'view_layer': context.view_layer.name, 'sources': [
        {'name': obj.name, 'hide_viewport': obj.hide_viewport, 'hide_render': obj.hide_render,
         'hide_layer': obj.hide_get(view_layer=context.view_layer)} for obj in meshes]}
    previous_selected = list(context.selected_objects)
    previous_active = context.view_layer.objects.active
    try:
        data = bpy.data.armatures.new('OcTap 人形骨架')
        armature = bpy.data.objects.new('OcTap 绑定角色', data)
        context.collection.objects.link(armature)
        created.append(armature)
        armature.show_in_front = True
        _select(context, [armature])
        bpy.ops.object.mode_set(mode='EDIT')
        for name, head, tail, parent in layout:
            bone = data.edit_bones.new(name)
            bone.head, bone.tail = joints[head], joints[tail]
            if parent:
                bone.parent = data.edit_bones[parent]
            # Reproducible rolls. Calibration later uses actual rest matrices.
            bone.align_roll(Vector((0, -1, 0)))
        bpy.ops.object.mode_set(mode='OBJECT')
        fit = segmented_binding.detect(meshes)
        if fit:
            armature['octap_rigid_islands'] = fit[2]
        for index, source in enumerate(meshes):
            clone = source.copy()
            clone.data = source.data.copy()
            clone.animation_data_clear()
            clone.name = source.name + ' · 绑定副本'
            clone.parent = None
            clone.matrix_world = source.matrix_world.copy()
            for modifier in list(clone.modifiers):
                if modifier.type == 'ARMATURE' and (not modifier.object or not len(modifier.object.data.bones)):
                    clone.modifiers.remove(modifier)
            context.collection.objects.link(clone)
            created.append(clone)
            clone.hide_viewport = clone.hide_render = False
            clone.hide_set(False, view_layer=context.view_layer)
            bind_mesh_weights(context, clone, armature, rigid_groups=fit[1][index] if fit else None)
            clone['octap_source'] = source.name
            clone['octap_source_object'] = source
        armature['octap_generated'] = True
        methods = {obj.get('octap_weight_method', '') for obj in created if obj.type == 'MESH'}
        if methods == {'rigid_segments'}:
            armature['octap_weight_method'] = 'Rigid segments'
        else:
            armature['octap_weight_method'] = 'Bone Heat / Voxel Proxy' if any('proxy' in method for method in methods) else 'Blender Bone Heat'
        armature['octap_mapping'] = json.dumps({name: name for name, *_ in layout})
        armature['octap_quality_note'] = '请播放测试动作，检查肩髋、膝盖与衣物权重；可使用权重绘制修正'
        armature['octap_weight_repaired_vertices'] = sum(int(obj.get('octap_weight_repaired_vertices', 0))
                                                        for obj in created if obj.type == 'MESH')
        if register_profile:
            save_profile(armature)
        _select(context, [armature])
        armature['octap_source_visibility'] = json.dumps(visibility, ensure_ascii=False)
        for source in meshes:
            source.hide_set(True, view_layer=context.view_layer)
            source.hide_render = True
        armature['octap_binding_guides'] = guides
        for obj in visible_binding_markers(context.view_layer, guides):
            obj.hide_set(True, view_layer=context.view_layer)
        return armature
    except Exception:
        _restore_visibility(context.scene, visibility)
        if context.object and context.object.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')
        for obj in reversed(created):
            block = obj.data
            bpy.data.objects.remove(obj, do_unlink=True)
            if block and block.users == 0:
                (bpy.data.armatures if isinstance(block, bpy.types.Armature) else bpy.data.meshes).remove(block)
        _select(context, [o for o in previous_selected if o.name in context.scene.objects],
                previous_active if previous_active and previous_active.name in context.scene.objects else None)
        raise


def test_pose(context, armature):
    """Produce an independent 4-second FK deformation test, never apply it silently."""
    from .motion import assert_fk_target, capture_animation, restore_animation
    mapping = validate_mapping(armature, auto_mapping(armature))
    from . import previs_rigify
    if previs_rigify.generated(armature):
        with previs_rigify.fk_proxy(context,armature) as proxy:
            test=test_pose(context,proxy)
            try:
                proxy.animation_data_create().action=test
                native=previs_rigify.bake_from_actor(context,proxy,armature,range(1,101),name=test.name)
                native['octap_test']=True
                native.use_fake_user=True
                return native
            finally:bpy.data.actions.remove(test)
    assert_fk_target(armature, mapping)
    old = capture_animation(armature)
    action = bpy.data.actions.new('OcTap · 测试变形')
    try:
        armature.animation_data_create().action = action
        for frame, phase in ((1, 0), (25, 1), (50, 0), (75, 2), (100, 0)):
            for canonical, name in mapping.items():
                bone = armature.pose.bones[name]
                bone.rotation_mode = 'QUATERNION'
                bone.location = (0, 0, 0)
                bone.rotation_quaternion = (1, 0, 0, 0)
                bone.scale = (1, 1, 1)
                if phase == 1 and canonical.endswith('upper_arm'):
                    angle = math.radians(55 if canonical.startswith('left') else -55)
                    from mathutils import Quaternion
                    bone.rotation_quaternion = Quaternion((0, 0, 1), angle)
                if phase == 2 and canonical.endswith('shin'):
                    from mathutils import Quaternion
                    bone.rotation_quaternion = Quaternion((1, 0, 0), math.radians(55))
                if phase == 2 and canonical.endswith('thigh'):
                    from mathutils import Quaternion
                    bone.rotation_quaternion = Quaternion((1, 0, 0), math.radians(-30))
                bone.keyframe_insert('rotation_quaternion', frame=frame, group=name)
        action.use_fake_user = True
        action['octap_test'] = True
        action['octap_target_fingerprint'] = rest_fingerprint(armature)
        action['octap_rotation_modes'] = json.dumps({name: 'QUATERNION' for name in mapping.values()})
        return action
    except Exception:
        bpy.data.actions.remove(action)
        raise
    finally:
        restore_animation(armature, old)
        context.view_layer.update()
