"""Optional render-only studio framing, applied to the saved worker snapshot.

Material output uses EEVEE and Blender's built-in studio environment. Clay
output uses Workbench without changing any character materials.
"""
import math
from pathlib import Path


SCENE = 'SCENE'
TENNIS_STUDIO = 'TENNIS_STUDIO'


def light_default_previs(scene):
    """Match the generated, unlit stage to its material-color viewport in the export copy."""
    owner=scene.get('octap_previs_owner')
    world=scene.world
    if (not owner or not scene.get('octap_previs_result') or not world or world.get('octap_previs_owner')!=owner
            or scene.render.engine not in {'BLENDER_EEVEE_NEXT','BLENDER_EEVEE'}
            or any(obj.type=='LIGHT' for obj in scene.objects)
            or getattr(scene,'compositing_node_group',None)
            or getattr(scene,'node_tree',None)):
        return
    if any(abs(a-b)>1e-5 for a,b in zip(world.color,(.035,.04,.05))) or world.animation_data:
        return
    tree=world.node_tree
    if tree:
        # Blender 5 creates a default, two-node world even for an empty stage.
        if tree.animation_data or len(tree.nodes)!=2 or len(tree.links)!=1:
            return
        link=tree.links[0]
        bg=link.from_node
        if (bg.type!='BACKGROUND' or link.to_node.type!='OUTPUT_WORLD' or link.to_socket.name!='Surface'
                or abs(bg.inputs['Strength'].default_value-1)>1e-5
                or any(abs(a-b)>1e-5 for a,b in zip(bg.inputs['Color'].default_value,(.05,.05,.05,1)))):
            return
    scene.render.engine='BLENDER_WORKBENCH'
    scene.display.shading.light='STUDIO'
    scene.display.shading.color_type='MATERIAL'
    scene.display.shading.show_shadows=True


def orthographic_fit(minimum, maximum, width, height, pixel_aspect=(1., 1.), margin=1.2):
    """Fit complete motion bounds with a vertical-sensor orthographic camera."""
    values = (*minimum, *maximum, width, height, *pixel_aspect, margin)
    if not all(math.isfinite(value) for value in values):
        raise ValueError('角色范围或输出尺寸无效')
    if min(width, height, *pixel_aspect) <= 0 or margin < 1:
        raise ValueError('输出尺寸无效')
    extent = [maximum[i] - minimum[i] for i in range(3)]
    if min(extent) < 0 or max(extent) <= 1e-8:
        raise ValueError('角色范围为空')
    aspect = width * pixel_aspect[0] / (height * pixel_aspect[1])
    scale = max(extent[2], extent[0] / aspect, 1e-4) * margin
    return {'center': [(a + b) / 2 for a, b in zip(minimum, maximum)],
            'ortho_scale': scale, 'aspect': aspect,
            'distance': max(max(extent) * 3, .1), 'extent': extent}


def character_meshes(scene, target):
    """Include skinned clothing and parented attachments, not scene props."""
    result = []
    for obj in scene.objects:
        if obj.type != 'MESH' or obj.hide_render:
            continue
        parent = obj.parent
        attached = False
        while parent is not None:
            if parent == target:
                attached = True
                break
            parent = parent.parent
        if attached or any(mod.type == 'ARMATURE' and mod.object == target for mod in obj.modifiers):
            result.append(obj)
    return result


def _renderable_objects(layer_collection, parent_enabled=True):
    enabled = parent_enabled and not layer_collection.exclude and not layer_collection.collection.hide_render
    result = set(layer_collection.collection.objects) if enabled else set()
    for child in layer_collection.children:
        result.update(_renderable_objects(child, enabled))
    return result


def validate_target(scene, target, view_layer=None):
    if target is None or target.type != 'ARMATURE' or target.name not in scene.objects:
        raise ValueError('请先选择目标角色')
    meshes = character_meshes(scene, target)
    if not meshes:
        raise ValueError('目标角色没有可渲染网格')
    if view_layer is None:
        import bpy
        view_layer = bpy.context.view_layer
    enabled = _renderable_objects(view_layer.layer_collection)
    if any(obj not in enabled for obj in [target, *meshes]):
        raise ValueError('角色所在集合未开启渲染')
    return meshes


def camera_mapping(target, mapping=None):
    from . import characters
    mapping = characters.validate_mapping(target, mapping or characters.auto_mapping(target), require_core=False)
    required = ('hips', 'head', 'left_upper_arm', 'right_upper_arm')
    if any(key not in mapping for key in required):
        raise ValueError('请补充头部、胯部与左右上臂对应')
    return mapping


def _modifier_dependencies(objects):
    """Include standard modifier/constraint object inputs and parent chains."""
    import bpy
    found, pending = set(), list(objects)
    while pending:
        obj = pending.pop()
        if obj in found:
            continue
        found.add(obj)
        if obj.parent:
            pending.append(obj.parent)
        for effect in [*obj.modifiers, *obj.constraints]:
            for prop in effect.bl_rna.properties:
                if prop.type == 'POINTER':
                    value = getattr(effect, prop.identifier, None)
                    if isinstance(value, bpy.types.Object):
                        pending.append(value)
    return found


def studio_look(scene, appearance='MATERIAL', *, world=None, portable=False):
    """Use the tennis preset's actual studio environment without changing shot geometry."""
    import bpy

    if appearance not in {'MATERIAL','CLAY'}:
        raise ValueError('未知渲染外观')
    embedded = None
    previous = scene.world
    if (appearance == 'MATERIAL' and previous and previous.get('octap_output_template') == TENNIS_STUDIO
            and previous.use_nodes and previous.node_tree):
        embedded = next((node.image for node in previous.node_tree.nodes
                         if node.type == 'TEX_ENVIRONMENT' and node.image and node.image.packed_file), None)
    if world is None:
        world = bpy.data.worlds.new('OcTap Tennis Studio World')
    world.color = (.055, .065, .08)
    scene.world = world
    if appearance == 'CLAY':
        scene.render.engine = 'BLENDER_WORKBENCH'
        shading = scene.display.shading
        shading.light = 'STUDIO'
        shading.studio_light = 'paint.sl'
        shading.color_type = 'SINGLE'
        shading.single_color = (.8, .8, .8)
        shading.show_shadows = True
        shading.show_specular_highlight = False
        shading.show_cavity = True
        shading.cavity_type = 'BOTH'
        shading.background_type = 'WORLD'
        lighting = 'Workbench studio / paint.sl'
    else:
        scene.render.engine = 'BLENDER_EEVEE' if bpy.app.version >= (5, 0, 0) else 'BLENDER_EEVEE_NEXT'
        eevee = getattr(scene, 'eevee', None)
        if hasattr(eevee, 'taa_render_samples'):
            eevee.taa_render_samples = 32
        # Use the same built-in environment family as Material Preview; no
        # downloads, user lighting edits, material replacement or slot changes.
        studio = Path(bpy.utils.resource_path('LOCAL')) / 'datafiles/studiolights/world/studio.exr'
        if embedded is None and not studio.is_file():
            studio = next((Path(item.path) for item in bpy.context.preferences.studio_lights
                           if item.type=='WORLD' and Path(item.path).name=='studio.exr' and Path(item.path).is_file()), None)
            if studio is None:
                raise ValueError('Blender棚拍环境缺失，请修复Blender安装或改用白模')
        world.use_nodes = True
        nodes, links = world.node_tree.nodes, world.node_tree.links
        nodes.clear()
        environment = nodes.new('ShaderNodeTexEnvironment')
        environment.image = embedded or bpy.data.images.load(str(studio), check_existing=not portable)
        if portable and not environment.image.packed_file:
            environment.image.pack()
        illumination = nodes.new('ShaderNodeBackground')
        illumination.inputs['Strength'].default_value = .82
        links.new(environment.outputs['Color'], illumination.inputs['Color'])
        background = nodes.new('ShaderNodeBackground')
        background.name = 'OcTap Source Sky'
        background.inputs['Color'].default_value = (*world.color, 1.)
        rays = nodes.new('ShaderNodeLightPath')
        mix = nodes.new('ShaderNodeMixShader')
        links.new(rays.outputs['Is Camera Ray'], mix.inputs[0])
        links.new(illumination.outputs[0], mix.inputs[1])
        links.new(background.outputs[0], mix.inputs[2])
        output = nodes.new('ShaderNodeOutputWorld')
        links.new(mix.outputs[0], output.inputs['Surface'])
        lighting = 'EEVEE / studio.exr'
    scene.view_settings.view_transform = 'AgX' if appearance == 'MATERIAL' else 'Standard'
    scene.view_settings.look = 'None'
    scene.view_settings.exposure = 0
    scene.view_settings.gamma = 1
    world['octap_output_template'] = TENNIS_STUDIO
    return lighting


def apply_template(scene, target, *, mode='VIDEO', progress=None, mapping=None, appearance='MATERIAL'):
    """Apply the tennis look in a dedicated render process only.

    All integer output frames contribute to one fixed camera, so a wide swing,
    travelling motion or an attached prop will not trigger camera pumping.
    """
    import bpy
    from mathutils import Matrix, Vector
    from . import characters, motion

    if appearance not in {'MATERIAL','CLAY'}:
        raise ValueError('未知渲染外观')
    meshes = validate_target(scene, target)
    mapping = camera_mapping(target, mapping)
    dependencies = _modifier_dependencies([target, *meshes])
    modifier_state = [(mod, mod.show_viewport, getattr(mod, 'levels', None))
                      for obj in dependencies for mod in obj.modifiers]
    limited_types = sorted({mod.type for mod, _, _ in modifier_state
                            if mod.show_render and mod.type in
                            {'NODES', 'CLOTH', 'FLUID', 'PARTICLE_SYSTEM', 'SOFT_BODY'}})
    limitations = (['Geometry Nodes/模拟可能因视口与渲染求值不同而超出自动取景范围']
                   if limited_types else [])
    simplify = scene.render.simplify_subdivision
    frame, subframe = scene.frame_current, scene.frame_subframe
    frames = [frame] if mode == 'IMAGE' else range(scene.frame_start, scene.frame_end + 1)
    if not frames:
        raise ValueError('帧范围无效')
    original_materials = {obj.name: [slot.material.name if slot.material else None
                                   for slot in obj.material_slots] for obj in meshes}
    try:
        scene.frame_set(frames[0])
        bpy.context.view_layer.update()
        basis = motion._rig_axes(target, mapping).to_matrix()
        inverse = basis.transposed()
        minimum = [math.inf] * 3
        maximum = [-math.inf] * 3
        for index, sample in enumerate(frames):
            scene.frame_set(sample)
            for mod, _, _ in modifier_state:
                mod.show_viewport = mod.show_render
                if mod.type in {'SUBSURF', 'MULTIRES'}:
                    mod.levels = mod.render_levels
            scene.render.simplify_subdivision = scene.render.simplify_subdivision_render
            bpy.context.view_layer.update()
            graph = bpy.context.evaluated_depsgraph_get()
            for mesh in meshes:
                evaluated = mesh.evaluated_get(graph)
                for corner in evaluated.bound_box:
                    point = inverse @ (evaluated.matrix_world @ Vector(corner))
                    for axis in range(3):
                        minimum[axis] = min(minimum[axis], point[axis])
                        maximum[axis] = max(maximum[axis], point[axis])
            if progress and (index % 30 == 0 or index == len(frames) - 1):
                progress(index + 1, len(frames))
    finally:
        for mod, show_viewport, levels in modifier_state:
            mod.show_viewport = show_viewport
            if mod.type in {'SUBSURF', 'MULTIRES'}:
                mod.levels = levels
        scene.render.simplify_subdivision = simplify
        scene.frame_set(frame, subframe=subframe)
        bpy.context.view_layer.update()
    fit = orthographic_fit(minimum, maximum, scene.render.resolution_x,
                           scene.render.resolution_y,
                           (scene.render.pixel_aspect_x, scene.render.pixel_aspect_y))
    center = basis @ Vector(fit['center'])
    camera_data = bpy.data.cameras.new('OcTap Tennis Studio')
    camera_data.type = 'ORTHO'
    camera_data.sensor_fit = 'VERTICAL'
    camera_data.ortho_scale = fit['ortho_scale']
    camera_data.clip_start = max(fit['distance'] / 10000, .0001)
    camera_data.clip_end = fit['distance'] + max(fit['extent']) * 6
    camera = bpy.data.objects.new(camera_data.name, camera_data)
    scene.collection.objects.link(camera)
    camera.location = center + basis @ Vector((0, -fit['distance'], 0))
    camera.rotation_euler = Matrix((basis.col[0], basis.col[2], -basis.col[1])).transposed().to_euler()
    scene.camera = camera
    # Bound cameras and existing scene compositing must not override the preset.
    for marker in scene.timeline_markers:
        marker.camera = None
    keep = {target, camera, *meshes}
    for obj in scene.objects:
        if obj not in keep:
            obj.hide_render = True
    scene.render.use_sequencer = False
    scene.render.use_compositing = False
    scene.render.use_border = False
    scene.render.use_crop_to_border = False
    scene.render.film_transparent = False
    if hasattr(scene.render, 'use_motion_blur'):
        scene.render.use_motion_blur = False
    lighting = studio_look(scene, appearance)
    return {'preset': TENNIS_STUDIO, 'camera': camera.name,
            'sampled_frames': len(frames), 'character_meshes': [obj.name for obj in meshes],
            'materials': original_materials, 'world_center': list(center),
            'camera_position': list(camera.location), 'lighting': lighting, 'appearance': appearance,
            'target_mapping': mapping, 'render_modifier_settings_sampled': True,
            'framing_limitations': limitations, 'limited_modifier_types': limited_types,
            'bounds': {'minimum': minimum, 'maximum': maximum}, **fit}
