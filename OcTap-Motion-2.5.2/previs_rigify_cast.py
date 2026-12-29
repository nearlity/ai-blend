"""Publish an independently editable Rigify actor after the native previs bake."""
import tempfile
from pathlib import Path

import bpy
from mathutils import Matrix

from . import previs_rigify
from .compat import action_curves


def _copy_character(scene, source, parts):
    # Blender remaps pose-constraint targets, driver IDs, shape keys, widget
    # objects and rig_ui Text together. Python copies of just the mesh and
    # armature would leave driver targets referring to the library character.
    originals = [source,*parts]
    with tempfile.TemporaryDirectory(prefix='octap-rigify-') as folder:
        path = str(Path(folder)/'actor.blend')
        bpy.data.libraries.write(path,set(originals),path_remap='ABSOLUTE',compress=False)
        with bpy.data.libraries.load(path,link=False) as (_,loaded):
            loaded.objects = [obj.name for obj in originals]
        duplicates = list(loaded.objects)
    target,*meshes = duplicates
    from .previs_rigify_stock import share_ui
    share_ui(target,source)
    for obj in duplicates:
        scene.collection.objects.link(obj)
    # Position the chosen library asset relative to its origin. Keep its
    # transform and the mesh bind matrices, including imported units.
    target.parent = None
    target.matrix_parent_inverse = Matrix.Identity(4)
    local = source.matrix_world.copy()
    local.translation = (0,0,0)
    target.matrix_basis = local
    for old,mesh in zip(parts,meshes):
        if mesh.parent not in duplicates:
            # A modifier-only skin may share an import Empty with the rig.
            # Keep its bind transform independent of that external hierarchy.
            mesh.parent=target
            mesh.parent_type='OBJECT'
            mesh.matrix_parent_inverse=Matrix.Identity(4)
            mesh.matrix_basis=source.matrix_world.inverted_safe() @ old.matrix_world
    for obj in duplicates:
        obj.hide_set(False)
        obj.hide_viewport = obj.hide_render = False
    return target,meshes


def _visibility(source,target):
    ad = source.animation_data
    if not ad or not ad.action:
        target.hide_viewport,target.hide_render = source.hide_viewport,source.hide_render
        return
    channels = ('hide_viewport','hide_render')
    for curve in action_curves(ad.action,ad.action_slot):
        if curve.data_path in channels:
            for key in curve.keyframe_points:
                setattr(target,curve.data_path,key.co.y>=.5)
                target.keyframe_insert(curve.data_path,frame=key.co.x,group='镜头显隐')
    if target.animation_data and target.animation_data.action:
        ad = target.animation_data
        for curve in action_curves(ad.action,ad.action_slot):
            if curve.data_path in channels:
                for key in curve.keyframe_points:
                    key.interpolation='CONSTANT'


def publish(context,driver,first,last):
    from . import previs_cast,previs_lighting
    scene = context.scene
    source = driver.get('octap_rigify_template')
    builtin=bool(driver.get('octap_publish_stock_rigify'))
    if source is None and not builtin:
        return driver
    proxy_meshes = [o for o in scene.objects if o.type=='MESH' and o.find_armature()==driver]
    if builtin:
        from . import previs_rigify_stock
        from .previs_height import rig_scale
        loaded=previs_rigify_stock.load(context)
        target=loaded['armature']
        target.scale*=rig_scale(driver)
        meshes=[o for o in loaded['objects'] if o.type=='MESH' and o.find_armature()==target]
        if proxy_meshes:
            surface=proxy_meshes[0]
            for mesh in meshes:
                # Set the slots in place so Blender preserves the accent face indices.
                for i,mat in enumerate(surface.data.materials):
                    if i<len(mesh.data.materials):mesh.data.materials[i]=mat
                    else:mesh.data.materials.append(mat)
                mesh.color=surface.color
    else:
        source_scene = scene.octap_motion_shots.original_scene or scene
        parts = previs_cast.source_parts(source_scene,source)
        if not parts:
            raise ValueError('Rigify 角色缺少已蒙皮网格')
        target,meshes = _copy_character(scene,source,parts)
    target.parent=driver.parent
    target.matrix_parent_inverse=driver.matrix_parent_inverse.copy()
    context.view_layer.update()
    frames = set(range(first,last+1))
    subframe_bones = {}
    ad = driver.animation_data
    if ad and ad.action:
        paths = {bone.path_from_id():bone.name for bone in driver.pose.bones}
        for curve in action_curves(ad.action,ad.action_slot):
            bone=paths.get(curve.data_path.rsplit('.',1)[0])
            if bone:
                for key in curve.keyframe_points:
                    tick=float(key.co.x)
                    if first<=tick<=last and not tick.is_integer():
                        subframe_bones.setdefault(tick,set()).add(bone)
        frames.update(subframe_bones)
    from . import base_bodies,characters
    names=characters.auto_mapping(driver)
    # Work rigs always have the canonical body. Auxiliary DEF/twist weights
    # can introduce equally named aliases into the automatic mapper.
    names.update({name:name for name in base_bodies.NAMES if name in driver.pose.bones})
    options={'use_ik':True} if builtin else {}
    action = previs_rigify.bake_from_actor(context,driver,target,sorted(frames),name=driver.name+' · Rigify',
                                          source_mapping=names,subframe_bones=subframe_bones,**options)
    ad = target.animation_data_create()
    # Sources can have authored NLA or an Action. The new take uses its own
    # Action; keep the source character and library data independent.
    ad.use_nla=False
    ad.action=action
    if len(action.slots)==1:
        ad.action_slot=action.slots[0]
    for key in driver.keys():
        if (key.startswith(('octap_previs_','octap_recovered_person_')) or key=='octap_display_color_id') and isinstance(driver[key],(int,float,str)):
            target[key]=driver[key]
    target['octap_rigify_native']=True
    if driver.get('octap_motion_events'):
        target['octap_motion_events']=driver['octap_motion_events']
    if builtin:
        target['octap_previs_character_model']='RIGIFY'
    else:
        target['octap_custom_character']=source.name
    _visibility(driver,target)
    for mesh in meshes:
        # The temporary FK take and its skin share the actor's shot interval.
        _visibility(proxy_meshes[0] if proxy_meshes else driver,mesh)
        if 'octap_previs_shot_id' in driver:
            mesh['octap_previs_shot_id']=driver['octap_previs_shot_id']
        if 'octap_recovered_person_owner' in driver:
            mesh['octap_recovered_person_owner']=driver['octap_recovered_person_owner']
    previs_lighting.replace_actor(scene,driver,meshes)
    for child in list(driver.children):
        if child not in proxy_meshes:
            matrix=child.matrix_world.copy()
            child.parent=target
            if child.parent_type=='BONE':
                child.parent_bone=previs_rigify.mapping(target).get(child.parent_bone,child.parent_bone)
            child.matrix_world=matrix
    name=driver.name
    if scene.octap_motion.target==driver:
        scene.octap_motion.target=target
    if context.view_layer.objects.active==driver:
        target.select_set(True)
        context.view_layer.objects.active=target
    for obj in [*proxy_meshes,driver]:
        bpy.data.objects.remove(obj,do_unlink=True)
    target.name=name
    scene.frame_set(scene.frame_current,subframe=scene.frame_subframe)
    return target
