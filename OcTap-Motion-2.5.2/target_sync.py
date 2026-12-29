"""Current-scene target ownership and selection following on the UI thread.

This module changes pointers and preview ownership, never the motion solver.
Membership is checked again at the write boundary, independently of UI polling.
"""

_observed = {}
_synchronizing = set()
_updating = set()
_preview_backups = {}
_owner = object()
_enabled = False


def reset():
    """Drop transient selection observations after a file load or undo."""
    _observed.clear()
    _synchronizing.clear()
    _updating.clear()
    _preview_backups.clear()


def _pointer(value):
    if value is None:
        return 0
    try:
        return int(value.as_pointer())
    except AttributeError:
        return id(value)
    except (ReferenceError, RuntimeError):
        return 0


def _contains(objects, obj):
    try:
        found = objects.get(obj.name)
        return found is not None and _pointer(found) == _pointer(obj) != 0
    except (AttributeError, ReferenceError, RuntimeError):
        return False


def is_valid_target(context, obj):
    """An existing armature owned by both the current Scene and ViewLayer."""
    try:
        return bool(obj is not None and obj.type == 'ARMATURE' and obj.users > 0
                    and _contains(context.scene.objects, obj)
                    and _contains(context.view_layer.objects, obj))
    except (AttributeError, ReferenceError, RuntimeError):
        return False


def poll_target(settings, obj):
    """Pointer menus use the PropertyGroup's owning Scene, not global bpy.data."""
    try:
        return bool(obj is not None and obj.type == 'ARMATURE' and obj.users > 0
                    and _contains(settings.id_data.objects, obj))
    except (AttributeError, ReferenceError, RuntimeError):
        return False


def _active_target(context):
    try:
        obj = context.view_layer.objects.active
        if obj is not None and obj.type == 'MESH':
            obj = obj.find_armature()
        if (obj is not None and obj.type == 'ARMATURE'
                and getattr(context.scene.octap_motion, 'source_mode', None) in {'BINDING','LIBRARY'}
                and not len(obj.data.bones)):
            return None
        return obj if is_valid_target(context, obj) else None
    except (AttributeError, ReferenceError, RuntimeError):
        return None


def _background():
    try:
        import bpy
        return bool(getattr(bpy.app, 'background', False))
    except ImportError:
        return False


def resolve_target(context):
    """Follow an active character; unrelated selections retain a valid target."""
    stored = getattr(context.scene.octap_motion, 'target', None)
    # Import workers activate source FBXs while adapting to their explicit target.
    if _background() and is_valid_target(context, stored):
        return stored
    active = _active_target(context)
    if active is not None:
        return active
    return stored if is_valid_target(context, stored) else None


def require_target(context, obj):
    """Reject a stale explicit owner instead of writing to a different rig."""
    if not is_valid_target(context, obj):
        raise ValueError('目标角色不在当前场景或视图层，请重新选择角色')
    return obj


def _same(a, b):
    if a is None or b is None:
        return a is b
    return _pointer(a) == _pointer(b) != 0


def _key(context):
    return (_pointer(context.scene), _pointer(context.view_layer))


def _signature(context):
    target = context.scene.octap_motion.target
    active = context.view_layer.objects.active
    selected = tuple(sorted(_pointer(obj) for obj in context.selected_objects))
    return (_pointer(active), selected, _pointer(target), is_valid_target(context, target))


def _activate_target(context, target):
    if _same(_active_target(context), target):
        return  # A selected skinned Mesh stays selected and active.
    target.select_set(True)
    context.view_layer.objects.active = target


def _remember_preview(context):
    from . import motion
    scene_key = _pointer(context.scene)
    # The existing motion accessor drops an unlinked/deleted owner's state. Keep
    # its scene range before a panel read can discard it; never relink that ID.
    state = motion._PREVIEWS.get(scene_key)
    settings = context.scene.octap_motion
    if state is not None:
        _preview_backups[scene_key] = state
    elif not (settings.preview_active or settings.preview_recipe_json or settings.preview_reference_json):
        _preview_backups.pop(scene_key, None)
    return state if state is not None else _preview_backups.get(scene_key)


def _cancel_target_preview(context):
    from . import motion, ui_state
    from .operators import restore_preview_reference
    settings = context.scene.octap_motion
    state = _remember_preview(context)
    saved_owner = any(obj.type == 'ARMATURE' and obj.get('octap_preview_backup')
                      for obj in context.scene.objects)
    if state is None and not (saved_owner or settings.preview_active or settings.preview_recipe_json or settings.preview_reference_json):
        return False
    restored = False
    if saved_owner:
        # File load/undo may replace the RNA owner. Let the existing accessor
        # reconstruct its serialized backup before falling back to our snapshot.
        try:
            restored = motion.cancel_preview(context)
        except ReferenceError:
            pass
    if state is not None:
        owner = state['target']
        if not restored:
            motion._PREVIEWS.pop(_pointer(context.scene), None)
            import bpy
            if _contains(bpy.data.objects, owner):
                try:
                    motion.restore_animation(owner, state['animation'])
                    if 'octap_preview_backup' in owner:
                        del owner['octap_preview_backup']
                except ReferenceError:
                    pass
            context.scene.frame_start, context.scene.frame_end = state['range']
            context.scene.frame_set(state['frame'], subframe=state['subframe'])
    restore_preview_reference(context)
    ui_state.clear_preview(context)
    settings.preview_active = False
    _preview_backups.pop(_pointer(context.scene), None)
    return True


def target_changed(settings, context):
    """Property callback; both direct menu changes and selection sync use it."""
    from . import characters
    scene_key = _pointer(settings.id_data)
    if scene_key in _updating:
        return
    _updating.add(scene_key)
    try:
        settings.mappings.clear()
        if context is not None and _same(context.scene, settings.id_data):
            from .operators import _bump_preview_revision
            _cancel_target_preview(context)
            _bump_preview_revision(context)
            if not is_valid_target(context, settings.target):
                settings.target = None
            elif not _background() and scene_key not in _synchronizing:
                _activate_target(context, settings.target)
        if poll_target(settings, settings.target):
            found = characters.auto_mapping(settings.target)
            for key in characters.ALIASES:
                item = settings.mappings.add()
                item.canonical, item.bone = key, found.get(key, '')
        if context is not None and _same(context.scene, settings.id_data):
            _observed[_key(context)] = _signature(context)
    finally:
        _updating.discard(scene_key)


def sync_context(context):
    if _background():
        return False
    _remember_preview(context)
    key = _key(context)
    signature = _signature(context)
    if _observed.get(key) == signature:
        return False
    old = context.scene.octap_motion.target
    target = resolve_target(context)
    if not is_valid_target(context, old) and _cancel_target_preview(context):
        from .operators import _bump_preview_revision
        _bump_preview_revision(context)
    if not _same(old, target):
        _synchronizing.add(key[0])
        try:
            context.scene.octap_motion.target = target
        finally:
            _synchronizing.discard(key[0])
    _observed[key] = _signature(context)
    return not _same(old, context.scene.octap_motion.target)


def _contexts():
    import bpy
    context = bpy.context
    # Blender temporarily disables overrides while a file-browser window is
    # created/closed. The regular timer will synchronize once it is available.
    if not callable(getattr(context,'temp_override',None)) or not context.window_manager:
        return
    windows = tuple(context.window_manager.windows)
    if not windows:
        if hasattr(context.scene, 'octap_motion'):
            yield context
        return
    for window in windows:
        with context.temp_override(window=window):
            if hasattr(context.scene, 'octap_motion'):
                yield context


def _tick():
    if not _enabled or _background():
        return None
    for context in _contexts():
        try:
            sync_context(context)
        except (ReferenceError, RuntimeError):
            # File/undo replacement may invalidate a context during this turn.
            _observed.pop(_key(context), None)
    return .2


def _selection_changed():
    # RNA notifications and the timer share one observation cache. Selection
    # changes are processed after the current operator, never mid FBX import.
    _observed.clear()


def _depsgraph_changed(_scene, _depsgraph=None):
    if not _enabled or _background():
        return
    # Only retain the existing transaction here. RNA writes run on the timer.
    # This catches deletion before panel reads discard motion's invalid owner.
    for context in _contexts():
        try:
            _remember_preview(context)
        except (ReferenceError, RuntimeError):
            pass


def _loaded(_unused):
    reset()


def _undo_redo(_unused):
    _observed.clear()


def register():
    import bpy
    global _enabled
    if _enabled or _background():
        return
    reset()
    _enabled = True
    handlers = bpy.app.handlers
    for name, callback in (('depsgraph_update_post', _depsgraph_changed),
                           ('load_post', _loaded), ('undo_post', _undo_redo),
                           ('redo_post', _undo_redo)):
        callbacks = getattr(handlers, name)
        if callback not in callbacks:
            callbacks.append(handlers.persistent(callback))
    bpy.msgbus.subscribe_rna(key=(bpy.types.LayerObjects, 'active'), owner=_owner,
                            args=(), notify=_selection_changed, options={'PERSISTENT'})
    if not bpy.app.timers.is_registered(_tick):
        bpy.app.timers.register(_tick, first_interval=.2, persistent=True)


def unregister():
    import bpy
    global _enabled
    _enabled = False
    bpy.msgbus.clear_by_owner(_owner)
    if bpy.app.timers.is_registered(_tick):
        bpy.app.timers.unregister(_tick)
    for name, callback in (('depsgraph_update_post', _depsgraph_changed),
                           ('load_post', _loaded), ('undo_post', _undo_redo),
                           ('redo_post', _undo_redo)):
        callbacks = getattr(bpy.app.handlers, name)
        if callback in callbacks:
            callbacks.remove(callback)
    reset()
