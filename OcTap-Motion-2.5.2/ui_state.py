"""Short-lived UI messages and reproducible preview requests.

Rendering the panel only reads this state. Deferred selection and expiry run on
Blender's main-thread timer; a new preview still uses the existing transaction.
"""
import json
import time

_messages = {}
_library_messages = {}
_auto_previews = {}
_enabled = False
STATUS_SECONDS = 8.


def _key(scene):
    return int(scene.as_pointer())


def status_changed(settings, context):
    scene = settings.id_data
    settings.status_error = False
    _messages[_key(scene)] = (settings.status, time.monotonic())
    _redraw(scene)


def library_status_changed(settings, context):
    scene = settings.id_data
    _library_messages[_key(scene)] = (settings.library_status, time.monotonic())
    _redraw(scene)


def set_status(context, message, error=False):
    settings = context.scene.octap_motion
    settings.status = str(message)
    settings.status_error = bool(error)


def _parameters(context):
    if _recipe(context).get('kind') == 'PATH':
        from .motion_path import signature
        return signature(context)
    from .operators import retarget_settings
    return retarget_settings(context)


def _recipe(context):
    try:
        value = json.loads(context.scene.octap_motion.preview_recipe_json or '{}')
        return value if isinstance(value, dict) else {}
    except (ValueError, TypeError):
        return {}


def capture_preview(context, asset_id='', source=None, source_action=None, motion_path='',metadata=None,source_action_slot=None):
    settings = context.scene.octap_motion
    target = settings.target
    data = getattr(target, 'animation_data', None)
    if not data or not data.action:
        return
    _auto_previews.pop(_key(context.scene), None)
    source = getattr(settings, 'source', None) if source is None else source
    source_action = getattr(settings, 'source_action', None) if source_action is None else source_action
    recipe = {'kind': 'ASSET' if asset_id else 'GENERATED' if motion_path else 'SCENE', 'asset_id': asset_id,
              'motion_path':str(motion_path),'metadata':metadata or {},
              'target': target.name, 'action': target.animation_data.action.name,
              'parameters': _parameters(context),
              'source': source if isinstance(source, str) else source.name if source else '',
              'source_action': source_action if isinstance(source_action, str) else source_action.name if source_action else ''}
    recipe['source_action_slot'] = getattr(settings,'source_action_slot','') if source_action_slot is None else source_action_slot
    settings.preview_recipe_json = json.dumps(recipe, ensure_ascii=False, sort_keys=True)


def clear_preview(context):
    context.scene.octap_motion.preview_recipe_json = ''
    _auto_previews.pop(_key(context.scene), None)


def preview_stale(context):
    from .motion import preview_active
    settings = context.scene.octap_motion
    recipe = _recipe(context)
    if not recipe or not settings.target or recipe.get('target') != settings.target.name:
        return False
    if not preview_active(context):
        return False
    return recipe.get('parameters') != _parameters(context)


def refresh_preview(context):
    from .licensing import require_authorized
    require_authorized()
    import bpy
    from . import library_actions, motion
    from .operators import (_target, _long_action, _start_bake, _bump_preview_revision,
                            restore_preview_reference, _reference_from_asset)
    settings = context.scene.octap_motion
    recipe = _recipe(context)
    if settings.busy:
        raise ValueError('任务处理中，请稍后重试')
    if not recipe or not settings.target or recipe.get('target') != settings.target.name:
        raise ValueError('请重新选择动作预览')
    if not motion.preview_active(context):
        raise ValueError('没有待更新的预览')
    if recipe.get('kind') == 'PATH':
        from .motion_path import preview
        preview(context)
        return
    frame, subframe = context.scene.frame_current, context.scene.frame_subframe
    title = settings.action_name
    def refreshed():
        if not settings.busy:
            settings.action_name = title
            context.scene.frame_set(max(context.scene.frame_start,min(context.scene.frame_end,frame)),subframe=subframe)
            set_status(context,'预览已更新')
    if recipe.get('kind') == 'ASSET':
        library_actions.preview(context, asset_id=recipe['asset_id'])
        refreshed()
        return
    if recipe.get('kind') == 'GENERATED':
        library_actions.preview_motion(context,recipe['motion_path'],recipe.get('metadata',{}))
        refreshed()
        return
    source = bpy.data.objects.get(recipe.get('source', ''))
    source_action = bpy.data.actions.get(recipe.get('source_action', ''))
    if not source or not source_action:
        raise ValueError('源骨架或动作已移除，请重新选择')
    parameters = _parameters(context)
    if _long_action(source_action):
        from .scene_actions import start_bake_recipe
        start_bake_recipe(context, recipe, parameters)
        return
    # Build first: failure preserves the current preview and its original backup.
    from .scene_actions import retarget_recipe
    action = retarget_recipe(context, recipe, parameters)
    restore_preview_reference(context)
    motion.begin_preview(context, settings.target, action)
    _bump_preview_revision(context)
    _reference_from_asset(context, {})
    settings.preview_active = True
    recipe.update(action=action.name, parameters=parameters)
    settings.preview_recipe_json = json.dumps(recipe, ensure_ascii=False, sort_keys=True)
    refreshed()


def ensure_current_preview(context):
    """Never silently save the old Action after the preview parameters changed."""
    settings=context.scene.octap_motion
    if settings.busy:raise ValueError('任务处理中，请完成后再保存')
    if settings.bake_ready:raise ValueError('请先导入烘焙结果，再保存或输出')
    if preview_stale(context):
        raise ValueError('参数尚未更新，请先点击“更新预览”')


def library_filters_changed(settings, context):
    if context is None or context.scene != settings.id_data:
        return
    from . import library_actions
    if getattr(library_actions, 'is_refreshing', lambda ctx: False)(context):
        return
    try:
        settings.library_selected_asset=''
        settings.library_index=-1
        settings.library_page=0
        library_actions.refresh(context)
    except Exception as exc:
        set_status(context, str(exc), error=True)


def library_selection_changed(settings, context):
    if context and context.scene == settings.id_data:
        from . import library_actions
        if not library_actions.is_refreshing(context) and 0 <= settings.library_index < len(settings.library):
            settings.library_selected_asset = settings.library[settings.library_index].asset_id
    if not settings.library_auto_preview or not context or context.scene != settings.id_data:
        return
    from . import library_actions
    if getattr(library_actions, 'is_refreshing', lambda ctx: False)(context):
        return
    if settings.busy or not settings.target or not 0 <= settings.library_index < len(settings.library):
        return
    _auto_previews[_key(context.scene)] = settings.library[settings.library_index].asset_id


def cancel_library_preview(context):
    _auto_previews.pop(_key(context.scene), None)


def _redraw(scene=None):
    import bpy
    manager = getattr(bpy.context, 'window_manager', None)
    for window in getattr(manager, 'windows', ()):
        if scene is not None and getattr(window, 'scene', None) != scene:
            continue
        for area in window.screen.areas:
            if area.type in {'VIEW_3D', 'PREFERENCES'}:
                area.tag_redraw()


def tick(now=None):
    import bpy
    now = time.monotonic() if now is None else now
    live = {_key(scene): scene for scene in bpy.data.scenes if hasattr(scene, 'octap_motion')}
    for key, scene in live.items():
        if key not in _messages and scene.octap_motion.status:
            _messages[key] = (scene.octap_motion.status, now)
        if key not in _library_messages and scene.octap_motion.library_status:
            _library_messages[key] = (scene.octap_motion.library_status, now)
    changed = False
    for key, (message, started) in list(_messages.items()):
        scene = live.get(key)
        if scene is None:
            _messages.pop(key, None)
            continue
        settings = scene.octap_motion
        if settings.status != message:
            _messages.pop(key, None)
            continue
        if settings.busy or settings.status_error:
            continue
        if message and now - started >= STATUS_SECONDS:
            settings.status = ''
            _messages.pop(key, None)
            changed = True
    for key, (message, started) in list(_library_messages.items()):
        scene = live.get(key)
        if scene is None or scene.octap_motion.library_status != message:
            _library_messages.pop(key, None)
            continue
        settings = scene.octap_motion
        if not settings.busy and message and now - started >= STATUS_SECONDS:
            settings.library_status = ''
            _library_messages.pop(key, None)
            changed = True
    for key, asset_id in list(_auto_previews.items()):
        _auto_previews.pop(key, None)
        scene = live.get(key)
        if scene is None or scene != bpy.context.scene:
            continue
        settings = scene.octap_motion
        if not settings.library_auto_preview or settings.busy or not settings.target:
            continue
        if not 0 <= settings.library_index < len(settings.library):
            continue
        if settings.library[settings.library_index].asset_id != asset_id:
            continue
        try:
            from . import library_actions
            library_actions.preview(bpy.context, asset_id=asset_id)
        except Exception as exc:
            set_status(bpy.context, str(exc), error=True)
        changed = True
    if changed:
        _redraw()
    return .5 if _enabled else None


def _load_post(_unused=None):
    import bpy
    _messages.clear()
    _library_messages.clear()
    _auto_previews.clear()
    for scene in bpy.data.scenes:
        settings = getattr(scene, 'octap_motion', None)
        if settings:
            # Notifications belong to this session, never to a saved .blend.
            settings.status = ''
            settings.status_error = False
            settings.library_status = ''
    _messages.clear()
    _library_messages.clear()


def register():
    global _enabled
    import bpy
    _enabled = True
    if not bpy.app.timers.is_registered(tick):
        bpy.app.timers.register(tick, first_interval=.5, persistent=True)
    bpy.app.handlers.persistent(_load_post)
    if _load_post not in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.append(_load_post)


def unregister():
    global _enabled
    import bpy
    _enabled = False
    if bpy.app.timers.is_registered(tick):
        bpy.app.timers.unregister(tick)
    if _load_post in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.remove(_load_post)
    _messages.clear()
    _library_messages.clear()
    _auto_previews.clear()
