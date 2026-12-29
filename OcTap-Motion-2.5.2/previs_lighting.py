"""Editable studio light for newly assembled previs scenes."""
from pathlib import Path
import json
import math

import numpy as np


def _shot_light(shot, dark):
    """Read the JPEG thumbnail in its encoded space without letterbox borders."""
    import bpy

    if dark:
        return 0.0
    path = shot.get('thumbnail')
    if not path or not Path(path).is_file():
        return .65
    image = None
    try:
        image = bpy.data.images.load(str(path), check_existing=False)
        image.colorspace_settings.name = 'Non-Color'
        width, height = image.size
        if min(width, height) < 8:
            return .65
        rgba = np.empty(width * height * 4, dtype=np.float32)
        image.pixels.foreach_get(rgba)
        pixels = rgba.reshape(height, width, 4)[height//8:height-height//8:3, width//8:width-width//8:3, :3]
        luminance = pixels @ [.2126,.7152,.0722]
        value = max(0., float(np.percentile(luminance, 75)))
        return float(np.clip((value-.07)/.30, 0., 1.))
    except (OSError, RuntimeError, ValueError):
        return .65
    finally:
        if image is not None:
            bpy.data.images.remove(image)


def _constant_keys(block):
    animation = block.animation_data
    if animation is None or animation.action is None:
        return
    bag = animation.action.layers[0].strips[0].channelbag(animation.action_slot)
    for curve in bag.fcurves:
        for point in curve.keyframe_points:
            point.interpolation = 'CONSTANT'


def _source_colors(reports):
    return {str(row['shot_id']):tuple(row['world_background_color']['linear'])
            for row in reports if row.get('world_background_color')}


_SOURCE_PALETTE = 'octap_world_source_palette'


def _record_palette(scene, shots, colors):
    if colors:
        scene[_SOURCE_PALETTE] = json.dumps([[int(s['first'])+1,colors.get(str(s['id']))] for s in shots])


def apply_background_palette(scene, shots=None, reports=None):
    if shots is not None:
        _record_palette(scene,shots,_source_colors(reports or ()))
    if not scene.get(_SOURCE_PALETTE):
        return
    palette = json.loads(scene[_SOURCE_PALETTE])
    world = scene.world
    tree = world.node_tree if world.use_nodes else None
    sky = tree.nodes.get('OcTap Source Sky') if tree else None
    background = sky.inputs['Color'] if sky else None
    block = tree if background else world
    target = background if background else world
    field = 'default_value' if background else 'color'
    base = tuple(getattr(target,field))[:3]
    for frame,color in palette:
        rgb = color or base
        setattr(target,field,(*rgb,1.) if background else rgb)
        if len(palette)>1:
            target.keyframe_insert(data_path=field,frame=frame)
    _constant_keys(block)
    scene.frame_set(scene.frame_current)


def measured_sky(scene, first):
    """Resolve a sky landmark to the live source-colored World surface."""
    from .compat import action_curves

    palette = scene.get(_SOURCE_PALETTE)
    world = scene.world
    if not palette or world is None or scene.render.film_transparent:
        return False
    colors = dict(json.loads(palette))
    expected = colors.get(first)
    if expected is None:
        return False
    tree = world.node_tree if world.use_nodes else None
    node = tree.nodes.get('OcTap Source Sky') if tree else None
    if scene.render.engine == 'BLENDER_WORKBENCH':
        if scene.display.shading.background_type != 'WORLD':
            return False
        block, field, current = world,'color',list(world.color)
    elif node and any(link.from_node == node for link in tree.links):
        color = node.inputs['Color']
        block, field, current = tree,color.path_from_id('default_value'),list(color.default_value[:3])
    else:
        return False
    animation = block.animation_data
    curves = action_curves(animation.action,animation.action_slot,require_slot=True) if animation and animation.action else ()
    for curve in curves:
        if curve.data_path==field and not curve.mute and 0<=curve.array_index<len(current):
            current[curve.array_index]=curve.evaluate(first)
    return bool(np.allclose(current,expected,rtol=0.,atol=1.e-5))


def _set_exposure(scene, set_light, shots, dark, dark_solids, colors):
    world = scene.world
    world.use_nodes = True
    tree = world.node_tree
    ambient = next(node for node in tree.nodes if node.type == 'BACKGROUND')
    ambient.inputs['Color'].default_value = (.026,.028,.032,1.)
    sky = tree.nodes.new('ShaderNodeBackground')
    sky.name = 'OcTap Source Sky'
    path = tree.nodes.new('ShaderNodeLightPath')
    mix = tree.nodes.new('ShaderNodeMixShader')
    output = next(node for node in tree.nodes if node.type == 'OUTPUT_WORLD')
    tree.links.new(path.outputs['Is Camera Ray'], mix.inputs[0])
    tree.links.new(ambient.outputs[0], mix.inputs[1])
    tree.links.new(sky.outputs[0], mix.inputs[2])
    tree.links.new(mix.outputs[0], output.inputs['Surface'])
    settings = []
    for shot in shots:
        value = _shot_light(shot, str(shot['id']) in dark)
        minimum = .50 if str(shot['id']) in dark_solids else .035
        power = max(minimum, .035+1.33*value**1.5)
        color = colors.get(str(shot['id']))
        if not settings or abs(value-settings[-1][1]) > .01 or abs(power-settings[-1][2]) > .01 or color != settings[-1][3]:
            settings.append((int(shot['first'])+1, value, power, color))
    if not settings:
        settings.append((1,.65,.72,None))
    for frame, value, power, color in settings:
        level = .006+.145*value**1.6
        illumination = .008+.018*value
        ambient.inputs['Color'].default_value = (illumination,illumination,illumination,1.)
        sky.inputs['Color'].default_value = (*(color or (level,level,level)),1.)
        if set_light is not None:
            set_light.energy = power
        if len(settings) > 1:
            ambient.inputs['Color'].keyframe_insert(data_path='default_value',frame=frame)
            sky.inputs['Color'].keyframe_insert(data_path='default_value',frame=frame)
            if set_light is not None:
                set_light.keyframe_insert(data_path='energy',frame=frame)
    _constant_keys(tree)
    if set_light is not None:
        _constant_keys(set_light)


_GROUP = 'octap_previs_light_receivers'


def interior_fill(row, collection, owner_key, owner, visibility):
    """Put diffuse studio fill inside an enclosed set for this cut only."""
    import bpy
    eye=np.asarray(row.get('indoor_light_eye',[]),dtype=float)
    points=np.asarray(row.get('vertices',[]),dtype=float)
    if eye.shape!=(3,) or points.shape!=(4,3) or not row.get('frames'):
        return
    points=points+row['location']
    if not np.isfinite(points).all() or not np.isfinite(eye).all():return
    # Find the pair of end sections with the greater separation, then mount the
    # first lamp by the part of the ceiling nearest the camera.
    centers=(points+np.roll(points,-1,axis=0))*.5
    a=int(np.linalg.norm(centers[1]-centers[3])>np.linalg.norm(centers[0]-centers[2]))
    near,far=sorted([centers[a],centers[a+2]],key=lambda p:np.linalg.norm(p-eye))
    span=np.linalg.norm(far-near)
    if span<.5:return
    width=float(np.clip(np.linalg.norm(points[a]-points[(a+1)%4]),1.,6.))
    lit_span=min(span,7.5*width)
    count=min(4,max(1,int(np.ceil(lit_span/(2.*width)))))
    heading=far-near
    for i in range(count):
        fraction=(i+.20)*lit_span/(count*span)
        point=near+fraction*(far-near)
        lamp=bpy.data.lights.new('室内漫射补光','AREA')
        lamp[owner_key]=owner
        lamp.shape='RECTANGLE';lamp.size=width*1.12;lamp.size_y=width*2.6;lamp.specular_factor=.12
        lamp.energy=float(np.clip(8.0*width**2,32,145))/(1+.38*i)
        obj=bpy.data.objects.new(lamp.name,lamp);obj[owner_key]=owner
        collection.objects.link(obj)
        obj.location=point-[0,0,.14]
        obj.rotation_euler.z=math.atan2(-heading[0],heading[1])
        visibility([obj],*row['frames'])
        obj.animation_data.action[owner_key]=owner


def _actor(mesh):
    return (mesh.parent and mesh.parent.type == 'ARMATURE') or mesh.get('octap_previs_partial')


def _receivers(scene, role):
    return {group for obj in scene.objects if obj.type == 'LIGHT'
            and (group := obj.light_linking.receiver_collection) is not None
            and group.get(_GROUP) == role}


def _link(group, meshes):
    for mesh in meshes:
        if mesh.name not in group.objects:
            group.objects.link(mesh)


def replace_actor(scene, old_rig, objects):
    old_meshes = {obj for obj in old_rig.children_recursive if obj.type == 'MESH'}
    for group in _receivers(scene, 'ACTORS'):
        if any(mesh.name in group.objects for mesh in old_meshes):
            _link(group, [obj for obj in objects if obj.type == 'MESH'])


def _dark_planes(reports):
    return {str(row['shot_id']) for row in reports if 'relief_frame' in row.get('structures', {})
            and not row['structures'].get('measured_solids', 0)}


def _ambient_only(reports):
    return {identifier for row in reports for identifier in row.get('structures', {}).get('ambient_only_ids', [])}


def include_set(scene, meshes, reports):
    groups = _receivers(scene, 'SET')
    if groups:
        dark = _dark_planes(reports)
        ambient = _ambient_only(reports)
        visible = [obj for obj in meshes if str(obj.get('octap_blockout_shot', '')) not in dark
                   and obj.get('octap_blockout_id') not in ambient]
        for group in groups:
            _link(group, visible)


def update_cut(scene, shot_id, reports):
    from .previs_retake import SHOT

    meshes = [obj for obj in scene.objects if obj.type == 'MESH']
    for group in _receivers(scene, 'ACTORS'):
        _link(group, [obj for obj in meshes if obj.get(SHOT) == str(shot_id) and _actor(obj)])
    if str(shot_id) not in _dark_planes(reports):
        ambient = _ambient_only(reports)
        for group in _receivers(scene, 'SET'):
            _link(group, [obj for obj in meshes if str(obj.get('octap_blockout_shot', '')) == str(shot_id)
                          and obj.get('octap_blockout_id') not in ambient])


def build(scene, reports, shots):
    """Call once, after building the new scene's actors and set."""
    import bpy
    from mathutils import Vector

    if scene.world is None or scene.world.use_nodes or scene.world.animation_data or any(obj.type == 'LIGHT' for obj in scene.objects):
        return
    dark = {str(row['shot_id']) for row in reports if 'relief_frame' in row.get('structures', {})}
    dark_solids = {str(row['shot_id']) for row in reports if row.get('structures', {}).get('measured_solids', 0) > 0 and str(row['shot_id']) in dark}
    meshes = [obj for obj in scene.objects if obj.type == 'MESH']
    actors = [obj for obj in meshes if _actor(obj)]
    ambient_only = _ambient_only(reports)
    scenery = [obj for obj in meshes if obj.get('octap_blockout_shot') is not None
               and str(obj['octap_blockout_shot']) not in dark - dark_solids
               and obj.get('octap_blockout_id') not in ambient_only]
    if not actors and not scenery:
        return

    def group(name, role, objects):
        if not objects:
            return None
        collection = bpy.data.collections.new(name)
        collection[_GROUP] = role
        scene.collection.children.link(collection)
        # FULL_COPY remaps scene collections and their members. Excluding this
        # extra layer path preserves the user's original collection visibility.
        for layer in scene.view_layers:
            layer.layer_collection.children[collection.name].exclude = True
        _link(collection, objects)
        return collection

    def sun(label, direction, power, receivers, shadows=False):
        if receivers is None:
            return None
        lamp = bpy.data.lights.new(label, 'SUN')
        lamp.energy = power
        lamp.angle = math.radians(18)
        lamp.use_shadow = shadows
        obj = bpy.data.objects.new(label, lamp)
        scene.collection.objects.link(obj)
        direction = Vector(direction).normalized()
        obj.location = direction*12.
        obj.rotation_euler = (-direction).to_track_quat('-Z','Y').to_euler()
        obj.light_linking.receiver_collection = receivers
        return lamp

    performers = group('OcTap · 角色布光', 'ACTORS', actors)
    set_receivers = group('OcTap · 场景布光', 'SET', scenery)
    sun('OcTap · 角色主光', (-.55,-.80,1.2), .56, performers, True)
    sun('OcTap · 角色辅光', (.82,.56,.50), .22, performers)
    key = sun('OcTap · 布景主光', (-.40,-.67,1.05), 1.33, set_receivers, True)
    colors = _source_colors(reports)
    _record_palette(scene,shots,colors)
    _set_exposure(scene,key,shots,dark,dark_solids,colors)
    scene.frame_set(scene.frame_current)

