"""Capability-based Blender 4.5+ helpers, shared by interactive and worker code."""
from __future__ import annotations


def scene_undo(context, message):
    """Record a native undo checkpoint for scene edits outside ordinary operators."""
    import bpy
    if (not bpy.app.background and context.window and context.preferences.edit.use_global_undo
            and bpy.ops.ed.undo_push.poll()):
        bpy.ops.ed.undo_push(message=message)


def solid_material(name, rgba, *, roughness=.5, metallic=0.):
    """Create a new flat-color surface with the same viewport and rendered tint."""
    import bpy
    material = bpy.data.materials.new(name)
    material.diffuse_color = rgba
    material.roughness = roughness
    material.metallic = metallic
    if not material.node_tree:
        material.use_nodes = True
    shader = next(node for node in material.node_tree.nodes if node.type == 'BSDF_PRINCIPLED')
    shader.inputs['Base Color'].default_value = rgba
    shader.inputs['Roughness'].default_value = roughness
    shader.inputs['Metallic'].default_value = metallic
    return material


def action_curves(action, slot=None, *, require_slot=False):
    """Iterate layered channels, never merge other objects into a selected slot."""
    if require_slot and len(action.slots) > 1 and slot is None:
        raise ValueError('A multi-slot Action needs an object slot')
    for layer in action.layers:
        for strip in layer.strips:
            for bag in strip.channelbags:
                if slot is None or bag.slot_handle == slot.handle:
                    yield from bag.fcurves


def new_action_channelbag(action, obj, name='Motion v1'):
    slot = action.slots.new(id_type='OBJECT', name=obj.name)
    layer = action.layers.new(name)
    strip = layer.strips.new(type='KEYFRAME')
    bag = strip.channelbag(slot, ensure=True)
    obj.animation_data_create().action = action
    obj.animation_data.action_slot = slot
    return slot, bag


def set_render_media(scene, mode, *, image_format='PNG', quality='MEDIUM'):
    """Configure still/video output, including Blender's separate media selector."""
    settings = scene.render.image_settings
    video = mode == 'VIDEO'
    if hasattr(settings, 'media_type'):
        settings.media_type = 'VIDEO' if video else 'IMAGE'
    if video:
        if not hasattr(settings, 'media_type'):
            settings.file_format = 'FFMPEG'
        scene.render.ffmpeg.format = 'MPEG4'
        scene.render.ffmpeg.codec = 'H264'
        scene.render.ffmpeg.constant_rate_factor = quality
    else:
        settings.file_format = image_format


def configure_asset_library(library):
    """Use actual setters: RNA's static enum still contains removed values."""
    try:
        library.import_method = 'APPEND_REUSE'
    except (TypeError, ValueError):
        library.import_method = 'APPEND'
    return library


def ensure_fbx_importer():
    import bpy
    try:
        bpy.ops.import_scene.fbx.get_rna_type()
    except (AttributeError, RuntimeError):
        import addon_utils
        addon_utils.enable('io_scene_fbx', default_set=False)
        bpy.ops.import_scene.fbx.get_rna_type()
