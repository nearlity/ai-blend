"""Game FBX. Only bake in the export worker's disposable scene snapshot."""
import os
from pathlib import Path
import re
import tempfile

import bpy
from bpy.props import EnumProperty, StringProperty
from bpy_extras.io_utils import ExportHelper
from mathutils import Matrix, Vector
import numpy as np

from . import motion_asset, previs_exchange_rig as exchange, rig_adapter


def _target(context):
    from .previs_person import character
    from .target_sync import is_valid_target, resolve_target
    active = character(context.object)
    if is_valid_target(context, active):
        return active
    target = resolve_target(context)
    if target:
        return target
    from .previs_cast import scene_rigs
    actors = [rig for rig in scene_rigs(context.scene) if rig.visible_get()]
    if len(actors) == 1:
        return actors[0]
    raise ValueError('请选中要导出的角色网格或骨架')


class OM_OT_ExportGameFBX(bpy.types.Operator, ExportHelper):
    bl_idname = 'octap_motion.export_game_fbx'
    bl_label = '导出游戏角色 FBX'
    bl_description = '将单个角色转换为游戏骨架并回导检查，保留原工程'
    filename_ext = '.fbx'
    filter_glob: StringProperty(default='*.fbx', options={'HIDDEN'})
    engine: EnumProperty(name='目标引擎', items=[
        ('UE', 'Unreal Engine', '厘米，Z 向上，单一根骨'),
        ('UNITY', 'Unity', '米，Y 向上，人形骨骼名称')], default='UE')
    content: EnumProperty(name='导出内容', items=[
        ('MESH_ANIMATION', '角色和动作', '骨架、蒙皮和当前帧范围的动作'),
        ('ANIMATION', '仅动作', '骨架和动作，配合同角色同引擎导出的骨架使用'),
        ('MESH', '仅角色', '骨架和绑定姿势下的网格')], default='MESH_ANIMATION')
    root_motion: EnumProperty(name='根位移', items=[
        ('TRAVEL', '保留位移', '把髋部水平位移放入根骨，保留起跳高度'),
        ('IN_PLACE', '原地动作', '去除髋部水平位移，保留起跳高度')], default='TRAVEL')

    @classmethod
    def poll(cls, context):
        return bool(context.scene and not context.scene.octap_motion.busy)

    def draw(self, context):
        layout = self.layout
        try:
            layout.label(text=_target(context).name, icon='ARMATURE_DATA')
        except ValueError as exc:
            layout.label(text=str(exc), icon='ERROR')
        layout.prop(self, 'engine')
        layout.prop(self, 'content')
        if self.content != 'MESH':
            layout.prop(self, 'root_motion')
            layout.label(text=f'场景帧范围 {context.scene.frame_start} – {context.scene.frame_end}')

    def invoke(self, context, event):
        from .storage import data_root
        try:
            target = _target(context)
        except ValueError as exc:
            self.report({'WARNING'}, str(exc))
            return {'CANCELLED'}
        settings = context.scene.octap_motion
        folder = Path(bpy.path.abspath(settings.output_path)) if settings.output_path else data_root()/'exports'
        name = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', '_', settings.output_name or target.name).strip(' .')
        self.filepath = str(folder / (name + '-' + self.engine + '.fbx'))
        return ExportHelper.invoke(self, context, event)

    def execute(self, context):
        from .operators import _launch, _require_task_slot
        from .export import start_previs_export
        from .ui_state import ensure_current_preview
        try:
            _require_task_slot(context)
            ensure_current_preview(context)
            rig = _target(context)
            if not self.filepath.strip():
                raise ValueError('请选择 FBX 文件')
            path = bpy.path.ensure_ext(bpy.path.abspath(self.filepath), '.fbx')
            game = dict(engine=self.engine, content=self.content, root_motion=self.root_motion)
            folder, command = start_previs_export(context, path, character=rig, game=game)
            _launch(context, folder, command)
        except (RuntimeError, ValueError, OSError) as exc:
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}
        return {'FINISHED'}


def draw(layout, context):
    row = layout.row(align=True)
    for engine, label in [('UE', 'UE FBX'), ('UNITY', 'Unity FBX')]:
        row.operator(OM_OT_ExportGameFBX.bl_idname, text=label, icon='EXPORT').engine = engine


def register():
    bpy.utils.register_class(OM_OT_ExportGameFBX)


def unregister():
    bpy.utils.unregister_class(OM_OT_ExportGameFBX)


def _names(engine):
    ue = engine == 'UE'
    names = (dict(hips='pelvis', spine='spine_01', chest='spine_02', upper_chest='spine_03',
                  neck='neck_01', head='head') if ue else
             dict(hips='Hips', spine='Spine', chest='Chest', upper_chest='UpperChest', neck='Neck', head='Head'))
    for side in ('left', 'right'):
        for part, unreal, unity in [('shoulder', 'clavicle', 'Shoulder'), ('upper_arm', 'upperarm', 'Arm'),
                                    ('forearm', 'lowerarm', 'ForeArm'), ('hand', 'hand', 'Hand'),
                                    ('thigh', 'thigh', 'UpperLeg'), ('shin', 'calf', 'LowerLeg'),
                                    ('foot', 'foot', 'Foot'), ('toe', 'ball', 'Toes')]:
            names[side + '_' + part] = unreal + '_' + side[0] if ue else side.title() + unity
    return names


def _skeleton(rig, meshes, engine, transform, mapping):
    """Preserve major joints even when all their direct weights live on twist bones."""
    evaluated = rig.evaluated_get(bpy.context.evaluated_depsgraph_get())
    old_root, parts, splits = exchange._parts(evaluated, meshes, include_endpoints=True)
    principal = {mapping[k]: (k, v) for k, v in _names(engine).items() if k in mapping}
    if old_root and old_root.name not in principal and not any(
            old_root.name in exchange._weighted(mesh, rig) for mesh in meshes):
        parts.pop(old_root.name, None)
    for key in principal:
        parts.setdefault(key, ())
    names, rows = {}, {}
    reserved = {'root', *(v.casefold() for k, v in principal.values())}
    for name, segments in parts.items():
        for index, (segment, alias) in enumerate(segments or [(None, name)]):
            if index == 0 and name in principal:
                label = principal[name][1]
            else:
                base = re.sub(r'[^A-Za-z0-9_]+', '_', alias).strip('_')[:52] or 'aux'
                label = base
                suffix = 0
                while label.casefold() in reserved:
                    suffix += 1
                    label = f'{base}_{suffix:02}'
                reserved.add(label.casefold())
            names[name, segment] = label
            bone = evaluated.pose.bones[name]
            rest = bone.bone.matrix_local.copy()
            if segment is not None:
                rest = rest @ bone.bbone_segment_matrix(segment, rest=True)
            rows[label] = name, segment, rest, bone.length / max(1, len(segments))

    def first(name):
        return names[name, parts[name][0][0] if parts[name] else None]

    def parent_label(name):
        if name in principal:
            parent = motion_asset.PARENTS[motion_asset.JOINTS.index(principal[name][0])]
            while parent >= 0:
                key = mapping.get(motion_asset.JOINTS[parent])
                if key in principal:
                    return first(key)
                parent = motion_asset.PARENTS[parent]
            return 'root'
        parent = rig.data.bones[name].parent
        while parent and parent.name not in parts:
            parent = parent.parent
        return first(parent.name) if parent else 'root'

    # Unreal removes the standard Blender armature wrapper when named Armature.
    occupied = bpy.data.objects.get('Armature')
    if occupied:
        occupied.name = 'OcTap original armature'
    data = bpy.data.armatures.new('OcTapGame')
    target = bpy.data.objects.new('Armature', data)
    bpy.context.scene.collection.objects.link(target)
    bpy.context.view_layer.objects.active = target
    target.select_set(True)
    bpy.ops.object.mode_set(mode='EDIT')
    try:
        edit = data.edit_bones
        root = edit.new('root')
        # An upright UE root keeps its rest transform distinct from the armature wrapper.
        length = .085 * transform.to_scale().x
        root.tail = (0, 0, length) if engine == 'UE' else (0, length, 0)
        root.use_deform = False
        for label, (name, segment, rest, length) in rows.items():
            local = transform @ rest
            bone = edit.new(label)
            bone.head = local.translation
            bone.tail = bone.head + local.to_3x3().col[1] * length
            bone.align_roll(local.to_3x3().col[2])
        for name, segments in parts.items():
            previous = parent_label(name)
            for segment, _ in segments or [(None, name)]:
                label = names[name, segment]
                edit[label].parent = edit[previous]
                previous = label
        if rig_adapter.is_arp(rig):
            # ARP's weighted twist/stretch branches often descend from the
            # trajectory controller. A retargeter needs them on the limb.
            links = {part: edit[label] for part, label in principal.values()}
            extras = {name: edit[first(name)] for name in parts if name not in principal}
            rig_adapter.attach_segments({**extras, **links}, extras)
    finally:
        bpy.ops.object.mode_set(mode='OBJECT')
    bindings = {label: (name, segment, (transform @ rest).inverted() @ data.bones[label].matrix_local)
                for label, (name, segment, rest, _) in rows.items()}
    return target, names, splits, bindings


def _skin(source, rig, target, names, splits, transform):
    from .previs_fbx import _materials
    modifiers = [m for m in source.modifiers if m.type == 'ARMATURE' and m.show_viewport]
    if len(modifiers) != 1 or modifiers[0].object != rig or not modifiers[0].use_vertex_groups:
        raise ValueError(f'{source.name} 需要一副有效蒙皮骨架')
    obj = source.copy()
    obj.data = source.data.copy()
    obj.animation_data_clear()
    obj.parent = target
    obj.parent_type = 'OBJECT'
    obj.matrix_parent_inverse = Matrix.Identity(4)
    obj.matrix_basis = Matrix.Identity(4)
    obj.constraints.clear()
    obj.modifiers.clear()
    obj.data.transform(transform @ source.matrix_world, shape_keys=True)
    bpy.context.scene.collection.objects.link(obj)
    _materials(obj)
    groups = {g.index: g.name for g in source.vertex_groups
              if g.name in rig.data.bones and rig.data.bones[g.name].use_deform}
    obj.vertex_groups.clear()
    lookup = {name: dict(values) for name, values in splits.items()}
    output = {}
    for v in source.data.vertices:
        weights = []
        for group in v.groups:
            name = groups.get(group.group)
            if not name or group.weight <= 0:
                continue
            segments = lookup[name][v.index] if name in lookup else [(None, group.weight)]
            weights.extend((w, names[name, seg]) for seg, w in segments if w > 0)
        keep = sorted(weights, reverse=True)[:4]
        total = sum(w for w, name in keep)
        if not np.isfinite(total) or total <= 0:
            raise ValueError(f'{source.name} 顶点 {v.index} 缺少有效权重')
        for weight, name in keep:
            if name not in output:
                output[name] = obj.vertex_groups.new(name=name)
            output[name].add([v.index], weight / total, 'REPLACE')
    modifier = obj.modifiers.new('OcTap game skin', 'ARMATURE')
    modifier.object = target
    return obj


def _morph_targets(copies):
    """FBX readers often clamp negative blend shape weights to zero."""
    for src, obj in copies.items():
        keys = obj.data.shape_keys
        if not keys:
            continue
        if not keys.use_relative or any(k.relative_key != keys.reference_key for k in keys.key_blocks[1:]):
            raise ValueError(f'{src.name} 的形态键需要先转为相对基础形态')
        if not any(k.slider_min < 0 or k.slider_max > 1 for k in keys.key_blocks[1:]):
            continue
        # Construct an unambiguous positive and negative target. Keep Basis
        # unchanged, so the mesh bind pose stays the same as the source.
        basis = np.empty(len(obj.data.vertices) * 3, dtype=np.float32)
        keys.reference_key.data.foreach_get('co', basis)
        keys.animation_data_clear()
        for k in list(keys.key_blocks)[1:]:
            if k.mute:
                k.value = 0
                continue
            original = src.data.shape_keys.key_blocks[k.name]
            delta = np.empty_like(basis)
            k.data.foreach_get('co', delta)
            delta -= basis
            if k.slider_min < 0:
                neg = obj.shape_key_add(name=k.name + '_negative', from_mix=False)
                neg.vertex_group = k.vertex_group
                neg.data.foreach_set('co', basis + delta * k.slider_min)
                yield original, neg, 1. / k.slider_min
            scale = max(k.slider_max, 1.)
            if scale != 1.:
                k.data.foreach_set('co', basis + delta * scale)
            k.slider_min = 0.
            k.slider_max = 1.
            yield original, k, 1. / scale


def _bake_morphs(morphs, frame=None):
    for src, target, factor in morphs:
        target.value = max(0., min(1., src.value * factor))
        if frame is not None:
            target.keyframe_insert('value', frame=frame)


def _keyframe(target, bindings, evaluated, transform, root_location, frame, previous):
    world = transform @ evaluated.matrix_world
    matrices = {}
    for bone in target.pose.bones:
        if bone.name == 'root':
            desired = Matrix.Translation(root_location) @ bone.bone.matrix_local
        else:
            name, segment, correction = bindings[bone.name]
            src = evaluated.pose.bones[name]
            desired = world @ src.matrix
            if segment is not None:
                desired = desired @ src.bbone_segment_matrix(segment)
            desired = desired @ correction
        rest = bone.bone.matrix_local
        parent = bone.parent
        inherited = (dict(parent_matrix=matrices[parent.name], parent_matrix_local=parent.bone.matrix_local)
                     if parent else {})
        basis = bone.bone.convert_local_to_pose(desired, rest, invert=True, **inherited)
        loc, rot, scale = basis.decompose()
        if bone.name in previous:
            rot.make_compatible(previous[bone.name])
        previous[bone.name] = rot.copy()
        bone.rotation_mode = 'QUATERNION'
        bone.location, bone.rotation_quaternion, bone.scale = loc, rot, scale
        matrices[bone.name] = bone.bone.convert_local_to_pose(
            Matrix.LocRotScale(loc, rot, scale), rest, **inherited)
        for channel in ('location', 'rotation_quaternion', 'scale'):
            bone.keyframe_insert(channel, frame=frame, group=bone.name)
    return matrices


def _verify(scene, path, rig, meshes, witnesses, content):
    from .previs_fbx import _surface_distance
    expected = {b.name: b.parent.name if b.parent else None for b in rig.data.bones}
    checked = bpy.data.scenes.new('OcTap game FBX validation')
    checked.render.fps = scene.render.fps
    checked.render.fps_base = scene.render.fps_base
    mesh_names = {m: m.name for m in meshes}
    for m in meshes:
        m.name = 'OcTap check source'
    bpy.context.window.scene = checked
    importer = bpy.ops.wm.fbx_import if bpy.app.version >= (5, 0, 0) else bpy.ops.import_scene.fbx
    if 'FINISHED' not in importer(filepath=str(path), anim_offset=0):
        raise RuntimeError('游戏 FBX 回导失败')
    imported = [o for o in checked.objects if o.type == 'ARMATURE']
    if len(imported) != 1:
        raise ValueError('游戏 FBX 回导缺少唯一骨架')
    actor = imported[0]
    actual = {b.name: b.parent.name if b.parent else None for b in actor.data.bones}
    if actual != expected or actor.parent or [k for k, v in actual.items() if v is None] != ['root']:
        raise ValueError('游戏 FBX 回导骨架层级变化')
    action = actor.animation_data and actor.animation_data.action
    if content != 'MESH' and (not action or any(abs(t-f) > .1 for t, f in
            zip(action.frame_range, (scene.frame_start, scene.frame_end)))):
        raise ValueError('游戏 FBX 回导动画范围不符')
    if content == 'MESH' and action:
        raise ValueError('仅角色 FBX 混入了动画')
    if content == 'ANIMATION' and any(o.type == 'MESH' for o in checked.objects):
        raise ValueError('仅动作 FBX 混入了模型')
    peak = skin = 0.
    for frame, (bones, surfaces) in witnesses.items():
        checked.frame_set(frame)
        graph = bpy.context.evaluated_depsgraph_get()
        read = actor.evaluated_get(graph)
        for label, point in bones.items():
            position = read.matrix_world @ read.pose.bones[label].head
            error = (point - position).length
            if not np.isfinite(error) or error > .004:
                raise ValueError(f'第 {frame} 帧 {label} 回导偏差 {error * 1000:.2f} 毫米')
            peak = max(peak, error)
        for m, original in surfaces.items():
            copy = checked.objects.get(mesh_names[m])
            if not copy or copy.find_armature() != actor:
                raise ValueError(f'回导缺少已蒙皮网格 {mesh_names[m]}')
            restored = exchange._surface(copy, graph)
            error = _surface_distance(original, restored)
            if not np.isfinite(error) or error > .008:
                raise ValueError(f'第 {frame} 帧蒙皮回导偏差 {error * 1000:.2f} 毫米，请检查权重与修改器')
            skin = max(skin, error)
    return dict(passed=True, frames=list(witnesses), bones=len(actual), parents=actual,
                peak_bone_m=peak, peak_skin_m=skin)


def export(scene, output, rig, *, engine, content='MESH_ANIMATION', root_motion='TRAVEL'):
    """Worker only. Changes the disposable snapshot, never the interactive scene."""
    from . import base_bodies, previs_cast, previs_rigify
    from .previs_fbx import _enable_for_export
    if not bpy.app.background:
        raise RuntimeError('请从导出按钮提交独立后台任务')
    if (engine not in {'UE', 'UNITY'} or content not in {'MESH_ANIMATION', 'ANIMATION', 'MESH'}
            or root_motion not in {'TRAVEL', 'IN_PLACE'}):
        raise ValueError('游戏导出参数无效')
    output = Path(output)
    if output.suffix.lower() != '.fbx' or output.exists():
        raise ValueError('请选择未使用的 FBX 文件名')
    if not rig or rig.library:
        raise ValueError('请选择本地绑定角色，外链角色请先导入副本')
    if bpy.context.object and bpy.context.object.mode != 'OBJECT':
        bpy.ops.object.mode_set(mode='OBJECT')
    mapping = previs_cast.humanoid_mapping(rig)
    if previs_rigify.generated(rig):
        # Controller aliases such as "head" may coexist with the real skin.
        mapping.update({key: name for key, name in zip(base_bodies.NAMES, previs_cast.RIGIFY)
                        if name in rig.data.bones})
    meshes = [o for o in previs_cast.source_parts(scene, rig) if o.name in bpy.context.view_layer.objects
              and len(o.data.vertices) and not o.hide_render]
    if not meshes and rig.get('octap_previs_actor'):
        meshes = previs_cast.source_parts(scene, rig)
    if not meshes:
        raise ValueError('没有可导出的角色蒙皮网格')
    if rig.get('octap_previs_actor') and content != 'MESH':
        visible = []
        for frame in range(scene.frame_start, scene.frame_end + 1):
            scene.frame_set(frame)
            if any(not mesh.hide_render for mesh in meshes):
                visible.append(frame)
        if not visible:
            raise ValueError('角色在导出帧范围内不可见')
        scene.frame_start, scene.frame_end = visible[0], visible[-1]
    for obj in [rig, *meshes]:
        _enable_for_export(obj)
    scene.frame_set(scene.frame_start)
    bpy.context.view_layer.update()
    units = scene.unit_settings.scale_length if scene.unit_settings.system != 'NONE' else 1.
    centimeters = engine == 'UE'
    factor = 100. if centimeters else 1.
    origin = rig.matrix_world.translation.copy()
    # Convert mesh, rest bone positions AND animated translations to the same unit.
    base = Matrix.Scale(factor * units, 4) @ Matrix.Translation(-origin)
    target, names, splits, bindings = _skeleton(rig, meshes, engine, base @ rig.matrix_world, mapping)
    copies = {} if content == 'ANIMATION' else {
        source: _skin(source, rig, target, names, splits[source], base) for source in meshes}
    morphs = list(_morph_targets(copies))
    witnesses, previous = {}, {}
    animated = content != 'MESH'
    if animated:
        start, end = scene.frame_start, scene.frame_end
        if end <= start:
            raise ValueError('动作导出至少需要两帧')
        checks = {start + round((end - start) * i / 8) for i in range(9)}
        first = None
        for frame in range(start, end + 1):
            scene.frame_set(frame)
            graph = bpy.context.evaluated_depsgraph_get()
            evaluated = rig.evaluated_get(graph)
            hip = evaluated.matrix_world @ evaluated.pose.bones[mapping['hips']].head
            if first is None:
                first = hip.copy()
            travel = hip - first
            travel.z = 0.
            removed = travel if root_motion == 'IN_PLACE' else Vector()
            transform = base @ Matrix.Translation(-removed)
            matrices = _keyframe(target, bindings, evaluated, transform, (travel - removed) * factor * units,
                                 frame, previous)
            _bake_morphs(morphs, frame)
            if frame in checks:
                bones = {k: m.translation / factor for k, m in matrices.items()}
                surfaces = {copy: (exchange._surface(source, graph) - np.array(origin + removed)) * units
                            for source, copy in copies.items()}
                witnesses[frame] = bones, surfaces
    else:
        _bake_morphs(morphs)
        bpy.context.view_layer.update()
        graph = bpy.context.evaluated_depsgraph_get()
        witnesses[scene.frame_start] = (
            {b.name: b.head_local / factor for b in target.data.bones},
            {m: exchange._surface(m, graph) / factor for m in copies.values()})
    scene.unit_settings.system = 'METRIC'
    scene.unit_settings.scale_length = 1 / factor
    scene.frame_set(scene.frame_start)
    bpy.ops.object.select_all(action='DESELECT')
    for obj in [target, *copies.values()]:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = target
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        staged = Path(temp) / output.name
        status = bpy.ops.export_scene.fbx(
            filepath=str(staged), use_selection=True, object_types={'ARMATURE', 'MESH'},
            use_mesh_modifiers=False, mesh_smooth_type='FACE', add_leaf_bones=False,
            use_armature_deform_only=False, bake_anim=animated, bake_anim_use_nla_strips=False,
            bake_anim_use_all_actions=False, bake_anim_step=1, bake_anim_simplify_factor=0.,
            axis_forward='-Y' if centimeters else '-Z', axis_up='Z' if centimeters else 'Y',
            apply_unit_scale=True, apply_scale_options='FBX_SCALE_NONE' if centimeters else 'FBX_SCALE_UNITS',
            path_mode='COPY', embed_textures=True)
        if 'FINISHED' not in status or not staged.is_file() or not staged.stat().st_size:
            raise RuntimeError('游戏 FBX 导出失败')
        report = _verify(scene, staged, target, copies.values(), witnesses, content)
        if os.name == 'nt':
            os.rename(staged, output)
        else:
            os.link(staged, output)
    return dict(engine=engine, content=content, root_motion=root_motion, output=str(output),
                frames=scene.frame_end-scene.frame_start+1 if animated else 1,
                actors=1, final_check=report)

