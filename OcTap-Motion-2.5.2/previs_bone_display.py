"""Display the built-in mannequin's posed skeleton alongside its native wire controls."""
import bpy


_draw_handle = None
_active_pose = {}
_pending = set()


def _block(rig):
    return (rig and rig.type == 'ARMATURE'
            and rig.get('octap_previs_character_family') == 'BLOCK'
            and rig.get('octap_block_preset') in {'REFERENCE', 'CLASSIC'})


def _prepare_binding():
    from .previs_characters import preview_legacy_block_skin
    while _pending:
        name = _pending.pop()
        rig = bpy.data.objects.get(name)
        if _block(rig) and rig.mode == 'POSE':
            staged = preview_legacy_block_skin(rig)
            if staged:
                obj, original, _corrected = staged
                obj['octap_original_torso_mesh'] = original


@bpy.app.handlers.persistent
def _mode_changed(_scene, depsgraph):
    layer = depsgraph.view_layer
    rig = layer.objects.active
    key = layer.as_pointer()
    if not _block(rig) or rig.mode != 'POSE':
        _active_pose.pop(key, None)
        return
    if _active_pose.get(key) != rig.session_uid:
        _active_pose[key] = rig.session_uid
        _pending.add(rig.name)
        # Topology and weights may only be changed outside dependency-graph evaluation.
        if not bpy.app.timers.is_registered(_prepare_binding):
            bpy.app.timers.register(_prepare_binding, first_interval=0.)


@bpy.app.handlers.persistent
def _reset(_file):
    _active_pose.clear()
    _pending.clear()


def _draw():
    import gpu
    from gpu_extras.batch import batch_for_shader
    ctx = bpy.context
    space = ctx.space_data
    if not space or space.type != 'VIEW_3D' or not space.overlay.show_overlays or not space.overlay.show_bones:
        return
    shading = space.shading
    if not ((ctx.mode == 'POSE' and space.overlay.show_xray_bone)
            or (shading.type == 'SOLID' and shading.show_xray)
            or (shading.type == 'WIREFRAME' and shading.show_xray_wireframe)):
        return
    obj = ctx.active_object
    rig = obj.find_armature() if obj and obj.type == 'MESH' else obj
    if (not _block(rig) or rig.mode not in {'POSE', 'OBJECT'}
            or not rig.data.show_bone_custom_shapes or not rig.visible_get(viewport=space)):
        return
    # Custom shapes replace Blender's bone shafts. Show the same evaluated pivots
    # in X-ray, including when the active object is the skinned mesh.
    evaluated = rig.evaluated_get(ctx.evaluated_depsgraph_get())
    bones = evaluated.pose.bones
    world = evaluated.matrix_world
    visible = {b.name for b in bones if b.bone.use_deform and not b.bone.hide
               and (not b.bone.collections or any(c.is_visible_effectively for c in b.bone.collections))}
    lines = []
    for name in visible:
        b = bones[name]
        lines.extend((world @ b.head, world @ b.tail))
        parent = b.parent
        if parent and parent.name in visible and (b.head - parent.tail).length_squared > 1.e-10:
            lines.extend((world @ parent.head, world @ b.head))
    if not lines:
        return
    shader = gpu.shader.from_builtin('POLYLINE_UNIFORM_COLOR')
    batch = batch_for_shader(shader, 'LINES', {'pos': lines})
    blend, depth = gpu.state.blend_get(), gpu.state.depth_test_get()
    try:
        gpu.state.blend_set('ALPHA')
        gpu.state.depth_test_set('NONE')
        shader.bind()
        shader.uniform_float('viewportSize', gpu.state.viewport_get()[2:])
        for width, color in ((3., (.04, .06, .07, .85)), (1.6, (.83, .94, 1., 1.))):
            shader.uniform_float('lineWidth', width * ctx.preferences.system.ui_scale)
            shader.uniform_float('color', color)
            batch.draw(shader)
    finally:
        gpu.state.depth_test_set(depth)
        gpu.state.blend_set(blend)


def register():
    global _draw_handle
    bpy.app.handlers.depsgraph_update_post.append(_mode_changed)
    bpy.app.handlers.load_post.append(_reset)
    if not bpy.app.background:
        _draw_handle = bpy.types.SpaceView3D.draw_handler_add(_draw, (), 'WINDOW', 'POST_VIEW')


def unregister():
    global _draw_handle
    if _draw_handle is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_draw_handle, 'WINDOW')
        _draw_handle = None
    bpy.app.handlers.depsgraph_update_post.remove(_mode_changed)
    bpy.app.handlers.load_post.remove(_reset)
    if bpy.app.timers.is_registered(_prepare_binding):
        bpy.app.timers.unregister(_prepare_binding)
    _reset(None)
