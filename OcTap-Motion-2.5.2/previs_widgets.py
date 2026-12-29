"""Wire widgets from the reference mannequin, attached to editable FK bones."""
from functools import lru_cache
import json
from pathlib import Path

import bpy


# Both the object handle and the pose-bone widget use the reference wire in metres.
ROOT_WIRE_SCALE = .43
_shot_object_handles = set()


@lru_cache(maxsize=1)
def _wire_shapes():
    return json.loads(Path(__file__).with_name('previs-widgets.json').read_text('utf8'))


def standard_character(rig):
    return (rig.get('octap_previs_character_family') in {'BOTS', 'BASE'}
            or bool(rig.get('octap_standard_cast_controls'))
            or rig.get('octap_default_character_id') in {'X_BOT','Y_BOT','BASE_1','BASE_2'}
            or rig.get('octap_base_body') in {'BASE_1','BASE_2'})


def attach(rig, names=None):
    from .previs_characters import stable_shoulders
    shapes = _wire_shapes()
    existing={obj.get('octap_reference_widget'):obj for obj in bpy.data.objects if 'octap_reference_widget' in obj}
    central = {'motion_root':'root', 'hips':'hips', 'spine':'torso', 'chest':'chest',
               'upper_chest':'chest', 'neck':'neck', 'head':'head'}
    limbs = {'upper_arm':'upper_arm_fk.L', 'forearm':'forearm_fk.L', 'hand':'hand_fk.L',
             'shoulder':'shoulder.L', 'thigh':'thigh_fk.L', 'shin':'shin_fk.L', 'foot':'foot_fk.L'}
    canonical = {actual: key for key, actual in (names or {}).items()}
    for bone in rig.pose.bones:
        if bone.custom_shape is not None:
            continue
        key = canonical.get(bone.name, bone.name)
        if key in {'left_shoulder', 'right_shoulder'} and stable_shoulders(rig):
            continue
        name = central.get(key) or limbs.get(key.partition('_')[2])
        if name not in shapes:
            continue
        obj = existing.get(name)
        if obj is None:
            data=bpy.data.meshes.new('OcTap WGT '+name)
            data.from_pydata(shapes[name]['vertices'],shapes[name]['edges'],[])
            data.update()
            # The custom shape data-block has a user through the pose bone.
            # Keeping it out of scene collections also keeps it out of renders.
            obj=bpy.data.objects.new(data.name,data)
            obj['octap_reference_widget']=name
            existing[name]=obj
        bone.custom_shape=obj
    rig.show_in_front=True
    sync_root_display(rig)


def whole_person(root):
    if root.get('octap_arrow_control'):
        return
    # Collection instancing gives an Empty a selectable wire outline without
    # changing the transform, animation or parent relationships of old rigs.
    group=next((c for c in bpy.data.collections if c.get('octap_root_outline')),None)
    if group is None:
        group=bpy.data.collections.new('OcTap · 整人控制器形状')
        group['octap_root_outline']=True
        shape=_wire_shapes()['root']
        data=bpy.data.meshes.new('OcTap · 四向箭头')
        data.from_pydata(shape['vertices'],shape['edges'],[])
        data.update()
        wire=bpy.data.objects.new(data.name,data)
        wire.scale=(ROOT_WIRE_SCALE,)*3
        wire.hide_render=True
        wire.display_type='WIRE'
        group.objects.link(wire)
    root.instance_type='COLLECTION'
    root.instance_collection=group
    root.empty_display_type='PLAIN_AXES'
    root.empty_display_size=.001
    root.show_in_front=True
    root['octap_arrow_control']=True


def animated_master(rig):
    """The built-in block skeleton owns an editable ground bone in both workflows."""
    if (rig and rig.pose and rig.get('octap_block_preset') in {'REFERENCE', 'CLASSIC'}
            and (rig.get('octap_previs_actor') or not rig.get('octap_custom_character'))):
        master = rig.pose.bones.get('motion_root')
        hips = rig.pose.bones.get('hips')
        if master and not master.parent and not master.bone.use_deform and hips and hips.parent == master:
            return master
    return None


def sync_root_display(rig):
    """Present one root handle without touching the rig's pose or its action."""
    if rig.library or not rig.pose:
        return
    root=rig.parent
    if root and (not root.get('octap_arrow_control') or not root.instance_collection or
                 not root.instance_collection.get('octap_root_outline')):
        root=None
    master=rig.pose.bones.get('motion_root')
    owns_shape=master and master.custom_shape and master.custom_shape.get('octap_reference_widget')=='root'
    native=animated_master(rig) is not None
    if root and not native and rig.get('octap_previs_actor'):
        _shot_object_handles.add(rig.name)
    pose_handle=owns_shape and rig.mode=='POSE' and rig.data.show_bone_custom_shapes and not master.bone.hide
    if root and not root.library:
        # Pre-1.0.7 shot files can contain an animated or transformed Empty.
        # Keep its transform and action, but draw only the moving ground bone.
        instance='NONE' if native or pose_handle or rig.hide_viewport else 'COLLECTION'
        if root.instance_type!=instance:
            root.instance_type=instance
    if not owns_shape:
        return
    # The 1.0.3 bone inherited its length as a scale multiplier. Suppress
    # only our own drawing when the object handle is present. The master is
    # still a fully editable/animated bone, including on linked-data copies.
    scale=ROOT_WIRE_SCALE if (native or root is None or pose_handle) else 0.
    if master.use_custom_shape_bone_size:
        master.use_custom_shape_bone_size=False
    if any(abs(value-scale)>1.e-6 for value in master.custom_shape_scale_xyz):
        master.custom_shape_scale_xyz=(scale,)*3


@bpy.app.handlers.persistent
def _sync_loaded(_file=None):
    _shot_object_handles.clear()
    for obj in bpy.data.objects:
        if obj.type=='ARMATURE':
            sync_root_display(obj)


@bpy.app.handlers.persistent
def _sync_frame(scene, _depsgraph=None):
    # Blender can omit the rig from object updates precisely when a cut hides
    # it. Only visit actors that have actually acquired an object-mode handle.
    for name in tuple(_shot_object_handles):
        rig = bpy.data.objects.get(name)
        if rig is None or not rig.parent or not rig.parent.get('octap_arrow_control'):
            _shot_object_handles.discard(name)
        elif scene.objects.get(name) == rig:
            sync_root_display(rig)


@bpy.app.handlers.persistent
def _sync_updated(_scene,depsgraph):
    if not depsgraph.id_type_updated('OBJECT'):
        return
    for update in depsgraph.updates:
        obj=update.id.original
        if isinstance(obj,bpy.types.Object) and obj.type=='ARMATURE':
            sync_root_display(obj)


def register():
    bpy.app.handlers.load_post.append(_sync_loaded)
    bpy.app.handlers.frame_change_post.append(_sync_frame)
    bpy.app.handlers.depsgraph_update_post.append(_sync_updated)
    bpy.app.timers.register(_sync_loaded,first_interval=0.)


def unregister():
    if bpy.app.timers.is_registered(_sync_loaded):
        bpy.app.timers.unregister(_sync_loaded)
    bpy.app.handlers.load_post.remove(_sync_loaded)
    bpy.app.handlers.frame_change_post.remove(_sync_frame)
    bpy.app.handlers.depsgraph_update_post.remove(_sync_updated)
    _shot_object_handles.clear()
