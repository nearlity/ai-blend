"""Object-mode movement of one identified character in its own reference space."""
import bpy
from mathutils import Matrix, Vector

ROOT = 'octap_previs_root'


def with_ground_travel(rig, source, slot_id):
    """Prepare an independent ground-driven copy of a legacy, linearly baked hip take."""
    from .previs_widgets import animated_master
    from .motion_asset_blender import ground_translation
    import numpy as np

    master = animated_master(rig)
    ad = rig.animation_data
    if (not master or not source or not slot_id or source.get('octap_ground_travel')
            or rig.get('octap_previs_actor') or rig.library or ad.use_tweak_mode
            or ad.drivers or ad.action_blend_type != 'REPLACE' or ad.action_influence != 1.
            or ad.use_nla and any(t.strips and not t.mute for t in ad.nla_tracks)
            or source in (rig.get('octap_dense_action'), rig.get('octap_sparse_action'))
            or len(source.layers) != 1 or len(source.layers[0].strips) != 1):
        return source
    slot = next((s for s in source.slots if s.identifier == slot_id), None)
    bag = source.layers[0].strips[0].channelbag(slot) if slot else None
    hips = rig.pose.bones['hips']
    if not bag or master.constraints or hips.constraints or len(master.children) != 1:
        return source
    if not np.allclose(master.matrix_basis, np.eye(4), rtol=0, atol=1.e-6):
        return source
    hip_path = hips.path_from_id('location')
    master_path = master.path_from_id('location')
    defaults = {master_path:(0,0,0), master.path_from_id('rotation_quaternion'):(1,0,0,0),
                master.path_from_id('scale'):(1,1,1)}
    sources = {}
    for curve in bag.fcurves:
        if curve.data_path != hip_path and not curve.data_path.startswith(master.path_from_id()+'.'):
            continue
        keys = curve.keyframe_points
        if (curve.mute or curve.lock or curve.modifiers or curve.sampled_points or not keys
                or curve.extrapolation != 'CONSTANT'
                or any(key.interpolation != 'LINEAR' for key in keys)):
            return source
        coords = np.empty(2*len(keys), dtype=np.float32)
        keys.foreach_get('co', coords)
        times, values = coords[::2], coords[1::2]
        if curve.data_path == hip_path:
            sources[curve.array_index] = (times, values)
        elif (curve.data_path not in defaults
              or np.max(np.abs(values-defaults[curve.data_path][curve.array_index])) > 1.e-6):
            return source
    if not sources:
        return source
    times = np.unique(np.concatenate([ts for ts, _ in sources.values()]))
    locations = np.tile(np.asarray(hips.location), (len(times), 1))
    for i, (ts, values) in sources.items():
        locations[:, i] = np.interp(times, ts, values)
    ground, residual = ground_translation(master, hips, locations)
    if np.max(np.abs(ground)) <= 1.e-6:
        return source
    # Linear interpolation commutes with this constant change of basis. The
    # union of source knots preserves all subframes and original end holds.
    work = source.copy()
    work.use_fake_user = False
    try:
        work.name = source.name + ' · 脚底轨迹'
        out_slot = next(s for s in work.slots if s.identifier == slot_id)
        out = work.layers[0].strips[0].channelbag(out_slot)
        linear = bpy.types.Keyframe.bl_rna.properties['interpolation'].enum_items['LINEAR'].value
        interpolation = np.full(len(times), linear, dtype=np.int32)
        for path, name, vectors in ((master_path, master.name, ground), (hip_path, hips.name, residual)):
            for i in range(3):
                curve = out.fcurves.find(path, index=i)
                if curve:
                    curve.keyframe_points.clear()
                else:
                    curve = out.fcurves.new(path, index=i)
                    curve.group = out.groups.get(name) or out.groups.new(name)
                curve.keyframe_points.add(len(times))
                curve.keyframe_points.foreach_set('co', np.column_stack((times, vectors[:,i])).ravel())
                curve.keyframe_points.foreach_set('interpolation', interpolation)
                curve.update()
        work['octap_ground_source'] = source
        work['octap_ground_travel'] = True
        return work
    except Exception:
        bpy.data.actions.remove(work)
        raise


def character(obj):
    from .characters import binding_rig
    if obj and obj.get(ROOT):
        return next((child for child in obj.children if child.type == 'ARMATURE'), None)
    return binding_rig(obj)


def root_for(context, rig):
    from . import previs_rigify
    if previs_rigify.generated(rig):return rig.pose.bones['root']
    from .previs_widgets import animated_master, whole_person, sync_root_display
    master = animated_master(rig)
    if master:
        sync_root_display(rig)
        return master
    if rig.parent and rig.parent.get(ROOT):
        whole_person(rig.parent)
        sync_root_display(rig)
        return rig.parent
    scene = context.scene
    meshes = [o for o in scene.objects if o.type == 'MESH' and o.find_armature() == rig]
    descendants = set(rig.children_recursive)
    external = [o for o in meshes if o not in descendants]
    if any(o.parent and o.parent != rig.parent for o in external):
        raise ValueError('角色分件有独立父级，请先在角色副本中整理装配')
    if any(o.parent_type != 'OBJECT' for o in [rig, *external]):
        raise ValueError('角色使用骨骼父级，请先在副本中烘焙父级')
    bones = rig.pose.bones
    feet = [b for b in bones if b.name.lower() in
            {'left_foot','right_foot','leftfoot','rightfoot','def-foot.l','def-foot.r','l_ankle','r_ankle'}]
    if not feet:
        feet = [b for b in bones if 'foot' in b.name.lower() and b.bone.use_deform]
    pivot = rig.matrix_world.translation.copy()
    if feet:
        pivot = sum((rig.matrix_world @ b.head for b in feet), Vector()) / len(feet)
    elif meshes:
        obj = meshes[0].evaluated_get(context.evaluated_depsgraph_get())
        corners = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
        pivot = sum(corners, Vector()) / len(corners)
        pivot.z = min(v.z for v in corners)
    root = bpy.data.objects.new('整人 · ' + rig.name, None)
    (rig.users_collection[0] if rig.users_collection else scene.collection).objects.link(root)
    root[ROOT] = True
    whole_person(root)
    root.parent = rig.parent
    root.matrix_world = Matrix.Translation(pivot)
    context.view_layer.update()
    root['octap_root_reference']=[v for row in root.matrix_basis for v in row]
    for child in [rig, *external]:
        old_basis = child.matrix_basis.copy()
        old_parent = child.parent
        parent_space = (old_parent.matrix_world if old_parent else Matrix.Identity(4)) @ child.matrix_parent_inverse if old_parent else Matrix.Identity(4)
        child.parent = root
        child.matrix_parent_inverse = root.matrix_world.inverted_safe() @ parent_space
        child.matrix_basis = old_basis
    sync_root_display(rig)
    context.view_layer.update()
    return root


class OM_OT_SelectPerson(bpy.types.Operator):
    bl_idname = 'octap_motion.select_person'
    bl_label = '选择整个人物'
    bl_description = '选中脚底根控制器；带走位的预演白模可用 G 平移、R 绕脚底旋转'
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        if context.mode not in {'OBJECT', 'POSE'}:
            return False
        rig = character(context.active_object)
        return rig is not None and rig.visible_get(view_layer=context.view_layer)

    def execute(self, context):
        rig = character(context.active_object)
        from .previs_pose_session import edit_issue
        issue = edit_issue(rig)
        if issue:
            self.report({'WARNING'}, issue)
            return {'CANCELLED'}
        try:
            root = root_for(context, rig)
            ad = rig.animation_data
            if isinstance(root, bpy.types.PoseBone) and ad and ad.action_slot:
                slot_id = ad.action_slot.identifier
                work = with_ground_travel(rig, ad.action, slot_id)
                if work != ad.action:
                    if ad.action == rig.get('octap_pose_applied_action'):
                        reference = rig.get('octap_pose_reference_action')
                        if reference:
                            rig['octap_pose_reference_action'] = with_ground_travel(rig, reference, slot_id)
                        rig['octap_pose_applied_action'] = work
                    ad.action = work
                    ad.action_slot = next(s for s in work.slots if s.identifier == slot_id)
                    context.view_layer.update()
        except ValueError as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}
        if context.mode == 'POSE' and (context.object != rig or not isinstance(root, bpy.types.PoseBone)):
            bpy.ops.object.mode_set(mode='OBJECT')
        for obj in context.selected_objects:
            obj.select_set(False)
        if isinstance(root, bpy.types.PoseBone):
            rig.select_set(True)
            context.view_layer.objects.active = rig
            if context.mode != 'POSE':
                bpy.ops.object.mode_set(mode='POSE')
            bpy.ops.pose.select_all(action='DESELECT')
            rig.data.bones.active = root.bone
            if hasattr(root, 'select'):
                root.select = True
            else:
                root.bone.select = True
        else:
            root.select_set(True)
            context.view_layer.objects.active = root
        return {'FINISHED'}
