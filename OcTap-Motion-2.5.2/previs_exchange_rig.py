"""Build and validate a controller-free skin in a private FBX snapshot."""
from dataclasses import dataclass, field

import bpy
import numpy as np
from mathutils import Matrix


SKIN_TOLERANCE = .002


def _surface(obj, graph):
    evaluated = obj.evaluated_get(graph)
    vertices = evaluated.data.vertices
    coordinates = np.empty(len(vertices) * 3, dtype=np.float32)
    vertices.foreach_get('co', coordinates)
    matrix = np.asarray(evaluated.matrix_world, dtype=np.float32)
    return coordinates.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3]


def _weighted(mesh, rig):
    groups = {g.index: g.name for g in mesh.vertex_groups
              if g.name in rig.data.bones and rig.data.bones[g.name].use_deform}
    return {groups[w.group] for v in mesh.data.vertices for w in v.groups
            if w.group in groups and w.weight > 0}


def _parts(rig, meshes, *, include_endpoints=False):
    names = set().union(*(_weighted(mesh, rig) for mesh in meshes))
    if not names:
        raise ValueError('缺少带权重的形变骨')
    root = next((rig.data.bones.get(n) for n in ('motion_root', 'root') if n in rig.data.bones), None)
    parts = {name: () for name in sorted(names)}
    splits = {mesh: {} for mesh in meshes}
    for bone in rig.pose.bones:
        name, count = bone.name, bone.bone.bbone_segments
        if name not in names or count < 2:
            continue
        # N segments have N+1 weighting samples. Keep the samples actually used
        # by the skin, followed by enough unused samples to form an N-bone chain.
        used = set()
        for mesh in meshes:
            group = mesh.vertex_groups.get(name)
            if not group:
                continue
            relative = rig.matrix_world.inverted_safe() @ mesh.matrix_world
            rows = []
            for vertex in mesh.data.vertices:
                weight = next((w.weight for w in vertex.groups if w.group == group.index), 0)
                if not weight:
                    continue
                index, factor = bone.bbone_segment_index(relative @ vertex.co)
                weights = [(i, w) for i, w in ((index, weight * (1-factor)),
                            (index + 1, weight * factor)) if w > 0]
                used.update(i for i, _ in weights)
                rows.append((vertex.index, weights))
            if rows:
                splits[mesh][name] = rows
        if len(used) > count and not include_endpoints:
            raise ValueError(f'{name} 蒙皮需要额外的弯曲骨端点')
        indices = sorted(used.union([i for i in range(count + 1) if i not in used][:max(0, count - len(used))]))
        parts[name] = tuple((i, name if j == 0 else f'{name}.segment_{j:02}') for j, i in enumerate(indices))
    if root:
        parts.setdefault(root.name, ())
    return root, parts, splits


@dataclass
class ExchangeRig:
    source: object
    target: object
    copies: dict
    bones: dict
    peak: float = 0.
    fallback: str = ''
    previous: dict = field(default_factory=dict)
    witness: dict = field(default_factory=dict)

    def sample(self, frame, graph):
        if self.fallback:
            return
        rig = self.source.evaluated_get(graph)
        inverse = self.target.matrix_world.inverted_safe()
        local = inverse @ rig.matrix_world
        matrices = {}
        for bone in self.target.pose.bones:
            original, segment, rest, adjustment = self.bones[bone.name]
            desired = local
            if original is not None:
                source = rig.pose.bones[original]
                desired = local @ source.matrix
                if segment is not None:
                    desired = desired @ source.bbone_segment_matrix(segment)
                desired = desired @ adjustment
            parent = bone.parent
            inherited = (dict(parent_matrix=matrices[parent.name], parent_matrix_local=parent.bone.matrix_local)
                         if parent else {})
            basis = bone.bone.convert_local_to_pose(desired, rest, invert=True, **inherited)
            location, rotation, scale = basis.decompose()
            if bone.name in self.previous:
                rotation.make_compatible(self.previous[bone.name])
            self.previous[bone.name] = rotation.copy()
            bone.rotation_mode = 'QUATERNION'
            bone.location, bone.rotation_quaternion, bone.scale = location, rotation, scale
            matrices[bone.name] = bone.bone.convert_local_to_pose(
                Matrix.LocRotScale(location, rotation, scale), rest, **inherited)
            for channel in ('location', 'rotation_quaternion', 'scale'):
                bone.keyframe_insert(channel, frame=frame, group=bone.name)

    def verify(self, graph, frame, capture):
        if self.fallback:
            return
        surfaces={}
        for mesh, copy in self.copies.items():
            if mesh.hide_render:
                continue
            a, b = _surface(mesh, graph), _surface(copy, graph)
            if a.shape != b.shape:
                self.fallback = '改绑后网格拓扑发生变化'
                return
            deviation=float(np.linalg.norm(a - b, axis=1).max(initial=0))
            self.peak = max(self.peak, deviation)
            if not np.isfinite(deviation) or self.peak > SKIN_TOLERANCE:
                self.fallback = f'改绑后网格偏差 {self.peak * 1000:.2f} 毫米'
                return
            if capture or not self.witness:
                surfaces[copy]=a
        if surfaces:self.witness[frame]=surfaces

    def discard(self):
        for copy in [*self.copies.values(), self.target]:
            bpy.data.objects.remove(copy, do_unlink=True)


def make(scene, rig, meshes):
    if rig.hide_viewport or rig.library:
        raise ValueError('骨架未启用或来自外链')
    graph = bpy.context.evaluated_depsgraph_get()
    for mesh in meshes:
        modifiers = [m for m in mesh.modifiers if m.type == 'ARMATURE' and m.show_viewport]
        if (len(modifiers) != 1 or modifiers[0].object != rig or modifiers[0].use_bone_envelopes
                or not modifiers[0].use_vertex_groups or mesh.parent_type == 'BONE'):
            raise ValueError('蒙皮绑定需要完整骨架')
    evaluated = rig.evaluated_get(graph)
    root, parts, splits = _parts(evaluated, meshes)
    root_name = root.name if root else 'OcTap Root'
    while not root and root_name in parts:
        root_name += '_'
    sources = {name for name, segments in parts.items() if not segments} | {
        segment for segments in parts.values() for _, segment in segments}
    if len(sources) != sum(len(segments) or 1 for segments in parts.values()):
        raise ValueError('弯曲骨分段名称与源骨架冲突')
    if any(o.parent_type == 'BONE' or o not in meshes for o in rig.children):
        raise ValueError('骨架还有其他子对象需要完整导出')
    data = bpy.data.armatures.new(rig.name + ' · 交换')
    target = bpy.data.objects.new(data.name, data)
    scene.collection.objects.link(target)
    target.parent = rig.parent
    target.matrix_basis = rig.matrix_basis.copy()
    target.matrix_parent_inverse = rig.matrix_parent_inverse.copy()
    old_active = bpy.context.view_layer.objects.active
    copies = {}
    rest = {}
    try:
        # Read these from the evaluated rig before edit mode rebuilds the graph.
        segments = {name: [(i, key, evaluated.pose.bones[name].bbone_segment_matrix(i, rest=True))
                          for i, key in rows] for name, rows in parts.items() if rows}
        bpy.context.view_layer.objects.active = target
        bpy.ops.object.mode_set(mode='EDIT')
        edit = data.edit_bones
        if not root:
            bone = edit.new(root_name)
            bone.tail.y = .05
            bone.use_deform = False
            rest[root_name] = None, None, Matrix.Identity(4)
        for name in parts:
            bone = rig.data.bones[name]
            rows = segments.get(name, [(None, name, Matrix.Identity(4))])
            for i, key, segment in rows:
                new = edit.new(key)
                local = bone.matrix_local @ segment
                new.head = local.translation
                length = bone.length / len(rows)
                new.tail = new.head + local.to_3x3().col[1].normalized() * length
                new.align_roll(local.to_3x3().col[2])
                new.use_deform = bone.use_deform and (name != root_name or any(
                    mesh.vertex_groups.get(name) is not None for mesh in meshes))
                new.inherit_scale = 'NONE'
                rest[key] = name, i, local
        for name, rows in parts.items():
            if name == root_name:
                continue
            current = rig.data.bones[name].parent
            while current and current.name not in parts:
                current = current.parent
            parent = edit[parts[current.name][0][1] if current and parts[current.name]
                          else current.name if current else root_name]
            for key in [segment for _, segment in rows] or [name]:
                edit[key].parent = parent
                parent = edit[key]
        if root and not edit[root_name].use_deform:
            # FBX readers infer the unweighted root's drawing length from its
            # children. Position the bind-only root closer to them; the baked
            # root trajectory still uses the source root's world matrix.
            root_edit = edit[root_name]
            children = list(root_edit.children)
            if children:
                center = sum((child.head for child in children), root_edit.head * 0) / len(children)
                toward = center - root_edit.head
                move = max(0., toward.length - .75 * root_edit.length)
                if move:
                    offset = toward.normalized() * move
                    root_edit.translate(offset)
        bpy.ops.object.mode_set(mode='OBJECT')
        for mesh in meshes:
            copy = mesh.copy()
            copy.data = mesh.data.copy()
            scene.collection.objects.link(copy)
            copies[mesh] = copy
            if copy.parent == rig:
                copy.parent = target
            for modifier in copy.modifiers:
                if modifier.type == 'ARMATURE' and modifier.object == rig:
                    modifier.object = target
            for name, rows in splits[mesh].items():
                copy.vertex_groups.remove(copy.vertex_groups[name])
                names = dict(parts[name])
                groups = {index: copy.vertex_groups.new(name=key) for index, key in names.items()}
                for vertex, weights in rows:
                    for index, weight in weights:
                        groups[index].add([vertex], weight, 'REPLACE')
        bones = {key: (name, i, data.bones[key].matrix_local.copy(),
                       Matrix.Identity(4) if key == root_name else local.inverted_safe() @ data.bones[key].matrix_local)
                 for key, (name, i, local) in rest.items()}
        return ExchangeRig(rig, target, copies, bones)
    except Exception:
        if target.mode == 'EDIT':
            bpy.ops.object.mode_set(mode='OBJECT')
        for copy in [*copies.values(), target]:
            bpy.data.objects.remove(copy, do_unlink=True)
        raise
    finally:
        bpy.context.view_layer.objects.active = old_active
