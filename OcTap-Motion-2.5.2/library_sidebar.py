"""A reversible asset browser owned by one window and workspace screen."""

import time

_states = {}
_blocked = {}
_callbacks = {}
_catalog_callbacks = {}
_loading_handlers = []
_EDGE_TOLERANCE = 4


def _pointer(value):
    if value is None:
        return None
    try:
        method = getattr(value, 'as_pointer', None)
        return method() if method else id(value)
    except ReferenceError:
        return None


def _key(context):
    window = getattr(context, 'window', None)
    screen = getattr(context, 'screen', None)
    try:
        valid = window is not None and screen is not None and _pointer(window.screen) == _pointer(screen)
    except ReferenceError:
        valid = False
    if not valid:
        return None
    return _pointer(window), _pointer(screen)


def _area(screen, pointer):
    return next((area for area in screen.areas if _pointer(area) == pointer), None)


def _asset_browser(area):
    return area is not None and area.type == 'FILE_BROWSER' and area.ui_type == 'ASSETS'


def _aligned(sidebar, owner):
    edge = _EDGE_TOLERANCE
    return (sidebar.x < owner.x
            and abs(sidebar.x + sidebar.width - owner.x) <= edge
            and abs(sidebar.y - owner.y) <= edge
            and abs(sidebar.height - owner.height) <= edge)


def _current(context):
    key = _key(context)
    state = _states.get(key)
    if state is None:
        return None
    sidebar = _area(context.screen, state['sidebar'])
    owner = _area(context.screen, state['owner'])
    owned_browser = (_asset_browser(sidebar) or
                     (sidebar is not None and sidebar.type == 'FILE_BROWSER'
                      and (state['initializing'] or state.get('init_failed'))))
    valid = (owned_browser and owner is not None and owner.type == 'VIEW_3D'
             and _pointer(sidebar.spaces.active) == state['sidebar_space']
             and _pointer(owner.spaces.active) == state['owner_space'])
    if valid and (_aligned(sidebar, owner) or state['initializing']):
        return state, sidebar, owner
    _states.pop(key, None)
    # The user adopted/rearranged this editor. Never close it or pile another
    # asset pane beside it when the original safe join is no longer possible.
    if _asset_browser(sidebar):
        _blocked[key] = state['sidebar']
    return None


def is_open(context):
    return _current(context) is not None


def is_library_area(context):
    current = _current(context)
    return bool(current and _pointer(context.area) == current[0]['sidebar'])


def _region(area):
    return next((region for region in area.regions if region.type == 'WINDOW'), None)


def _needs_files_draw():
    import bpy
    # Blender 5.2 must initialize SpaceFile.layout before its first ASSETS
    # banner draw. 4.5 can enter the Asset Browser directly.
    return getattr(bpy.app, 'version', (0, 0)) >= (5, 2, 0)


def _loading_state(context):
    """Only mask our owned, initializing FILES space; never another editor."""
    state = _states.get(_key(context))
    area = getattr(context, 'area', None)
    if (state and state.get('mask_files') and state.get('initializing')
            and area is not None and area.type == 'FILE_BROWSER' and area.ui_type == 'FILES'
            and _pointer(area) == state['sidebar']
            and _pointer(area.spaces.active) == state['sidebar_space']):
        return state
    return None


def _draw_loading():
    """Cover the compatibility FILES draw without changing RNA during drawing."""
    import bpy
    if _loading_state(bpy.context) is None:
        return
    import blf
    import gpu
    from gpu_extras.batch import batch_for_shader
    region = bpy.context.region
    width, height = region.width, region.height
    shader = gpu.shader.from_builtin('UNIFORM_COLOR')
    batch = batch_for_shader(shader, 'TRI_FAN',
                             {'pos': ((0, 0), (width, 0), (width, height), (0, height))})
    shader.bind()
    shader.uniform_float('color', (.11, .11, .11, 1.))
    batch.draw(shader)
    if region.type == 'WINDOW':
        blf.size(0, 14)
        blf.color(0, .72, .72, .72, 1.)
        blf.position(0, 20, max(20, height - 32), 0)
        blf.draw(0, '正在打开资产库…')


def _add_loading_handlers():
    import bpy
    if _loading_handlers:
        return
    # The underlying normal draw still creates Blender's layout. Each region
    # is covered only for the brief compatibility phase, then handles are freed.
    for region in ('WINDOW', 'HEADER', 'TOOLS', 'UI', 'TOOL_PROPS', 'EXECUTE'):
        try:
            handle = bpy.types.SpaceFileBrowser.draw_handler_add(
                _draw_loading, (), region, 'POST_PIXEL')
            _loading_handlers.append((handle, region))
        except (AttributeError, RuntimeError, TypeError, ValueError):
            pass


def _remove_loading_handlers():
    if not _loading_handlers:
        return
    if any(state.get('mask_files') and state.get('initializing') for state in _states.values()):
        return
    import bpy
    for handle, region in _loading_handlers:
        try:
            bpy.types.SpaceFileBrowser.draw_handler_remove(handle, region)
        except (AttributeError, ReferenceError, RuntimeError, TypeError, ValueError):
            pass
    _loading_handlers.clear()


def _split_area(context, owner, factor):
    import bpy
    with context.temp_override(window=context.window, screen=context.screen,
                               area=owner, region=_region(owner)):
        result = bpy.ops.screen.area_split(direction='VERTICAL', factor=factor)
    if 'FINISHED' not in result:
        raise RuntimeError('未能展开资产库')


def _join_areas(context, owner, sidebar):
    import bpy
    # Blender keeps source_xy and removes target_xy. Name both areas explicitly
    # rather than letting area_close choose a neighbor in a custom user layout.
    source = (owner.x + owner.width // 2, owner.y + owner.height // 2)
    target = (sidebar.x + sidebar.width // 2, sidebar.y + sidebar.height // 2)
    with context.temp_override(window=context.window, screen=context.screen,
                               area=owner, region=_region(owner)):
        result = bpy.ops.screen.area_join(source_xy=source, target_xy=target)
    if 'FINISHED' not in result:
        raise RuntimeError('未能收起资产库')


def current_source(context):
    current = _current(context)
    if not current:
        return ''
    state, sidebar, _ = current
    if state.get('requested_source'):
        return state['requested_source'][0]
    params = sidebar.spaces.active.params
    return getattr(params, 'asset_library_reference', '')


def _set_source(context, sidebar, name, path):
    from . import library_external
    entry = library_external.source(context, name, path)
    params = sidebar.spaces.active.params
    if params.asset_library_reference != entry.name:
        params.asset_library_reference = entry.name
    if getattr(params, 'catalog_id', '') not in {'', '00000000-0000-0000-0000-000000000000'}:
        params.catalog_id = ''
    if getattr(params, 'filter_search', ''):
        params.filter_search = ''
    filters = getattr(params, 'filter_asset_id', None)
    if filters and hasattr(filters, 'filter_action') and not filters.filter_action:
        filters.filter_action = True
    sidebar.tag_redraw()


def show_source(context, name, path, *, refresh=False):
    """Switch only the owned pane. No preference writes or rescan of other editors."""
    import bpy
    from . import library_external, ui_state
    library_external.source(context, name, path)
    current = _current(context)
    if not current:
        toggle(context)
        current = _current(context)
    if not current:
        raise ValueError('资产区未就绪，请重试')
    state, sidebar, _ = current
    for label in ('requested_catalog', 'catalog_path', 'cast_slot', 'cast_scene'):
        state.pop(label, None)
    state['data_ready'] = False
    state['requested_source'] = (name, path)
    if not state['initializing']:
        with context.temp_override(window=context.window, screen=context.screen,
                                   area=sidebar, region=_region(sidebar)):
            _set_source(bpy.context, sidebar, name, path)
            if refresh and bpy.ops.asset.library_refresh.poll():
                bpy.ops.asset.library_refresh()
        state.pop('requested_source', None)
    settings = context.scene.octap_motion
    settings.library_index = -1
    settings.library_selected_asset = ''
    ui_state.cancel_library_preview(context)


def _configure(context, sidebar):
    from . import preferences
    space = sidebar.spaces.active
    params = space.params
    if params is None:
        return False
    state = _states.get(_key(context), {})
    source = state.get('requested_source')
    library = None if source else preferences.sync_library_registration(context)
    if params.display_type != 'THUMBNAIL':
        params.display_type = 'THUMBNAIL'
    if params.display_size != 96:
        params.display_size = 96
    if hasattr(space, 'show_region_toolbar') and not space.show_region_toolbar:
        space.show_region_toolbar = True
    if source:
        _set_source(context, sidebar, *source)
        state.pop('requested_source', None)
    elif params.asset_library_reference != library.name:
        params.asset_library_reference = library.name
    sidebar.tag_redraw()
    return True


def _needs_list_guard(context):
    import bpy
    if getattr(bpy.app, 'version', (0, 0))[:2] != (4, 5):
        return False
    from . import preferences
    from .storage import read_json
    index = read_json(preferences.library_root(context) / '.octap/index.json', {})
    return isinstance(index, dict) and bool(index.get('assets'))


def _list_ready(context):
    import bpy
    if getattr(context, 'selected_assets', None) or getattr(context, 'asset', None):
        return True
    try:
        if 'FINISHED' not in bpy.ops.file.select_all(action='SELECT'):
            return False
        try:
            return bool(context.selected_assets)
        finally:
            bpy.ops.file.select_all(action='DESELECT')
    except (AttributeError, ReferenceError, RuntimeError, TypeError, ValueError):
        return False


def _queue_configure(context, key, state):
    import bpy
    window, screen = context.window, context.screen
    attempts = 0
    files_ready = False
    assets_started = False
    needs_list_guard = None
    list_wait_started = None

    def finish():
        if _callbacks.get(key) is initialize:
            _callbacks.pop(key, None)
        state['mask_files'] = False
        _remove_loading_handlers()
        return None

    def retry():
        nonlocal attempts
        attempts += 1
        if attempts < 30:return .1
        state['initializing'] = False
        state['init_failed'] = True
        window.scene.octap_motion.status = '资产区未就绪，请收起后重试'
        return finish()

    def initialize():
        nonlocal files_ready, assets_started, needs_list_guard, list_wait_started
        try:current_screen = _pointer(window.screen)
        except ReferenceError:
            _states.pop(key,None)
            state['initializing'] = False
            return finish()
        if _states.get(key) is not state or current_screen != key[1]:
            state['initializing'] = False
            state['init_failed'] = True
            return finish()
        sidebar, owner = _area(screen, state['sidebar']), _area(screen, state['owner'])
        if (sidebar is None or sidebar.type != 'FILE_BROWSER'
                or assets_started and not _asset_browser(sidebar)
                or owner is None or owner.type != 'VIEW_3D'
                or _pointer(sidebar.spaces.active) != state['sidebar_space']
                or _pointer(owner.spaces.active) != state['owner_space']):
            _states.pop(key,None)
            if _asset_browser(sidebar):_blocked[key] = state['sidebar']
            state['initializing'] = False
            return finish()
        if _aligned(sidebar, owner):
            try:
                with bpy.context.temp_override(window=window, screen=screen,
                                               area=sidebar, region=_region(sidebar)):
                    # 5.2's first ASSETS draw can update an offline/remote
                    # banner before its layout exists. Let normal FILES draw
                    # initialize this same space, then switch subtype. Never
                    # change the user's remote-library or network settings.
                    if sidebar.ui_type != 'ASSETS':
                        if sidebar.spaces.active.params is None:
                            return retry()
                        if not files_ready:
                            files_ready = True
                            return retry()
                        sidebar.ui_type = 'ASSETS'
                        state['mask_files'] = False
                        _remove_loading_handlers()
                    assets_started = True
                    if sidebar.spaces.active.params is None:
                        return retry()
                    if needs_list_guard is None:
                        needs_list_guard = _needs_list_guard(bpy.context)
                    # A published entry shows this 4.5 browser's initial read
                    # has started; switching while it is queued may strand it.
                    if needs_list_guard and not _list_ready(bpy.context):
                        if list_wait_started is None:
                            list_wait_started = time.monotonic()
                        if time.monotonic() - list_wait_started >= 180:
                            state['initializing'] = False
                            state['init_failed'] = True
                            window.scene.octap_motion.status = '资产加载超时，请收起后重试'
                            return finish()
                        return .5
                    if _configure(bpy.context, sidebar):
                        state['initializing'] = False
                        _queue_catalog(bpy.context,key,state)
                        return finish()
            except (AttributeError, ReferenceError, RuntimeError, TypeError, ValueError):
                pass  # File-browser parameters and the dynamic library enum are lazy.
        return retry()

    _callbacks[key] = initialize
    bpy.app.timers.register(initialize, first_interval=.1)


def _queue_catalog(context, key, state):
    import bpy
    if key in _catalog_callbacks:return
    window,screen=context.window,context.screen
    started=time.monotonic()
    armed=False

    def finish():
        if _catalog_callbacks.get(key) is choose:
            _catalog_callbacks.pop(key,None)
        return None

    def choose():
        nonlocal armed
        if _states.get(key) is not state:return finish()
        try:
            if _pointer(window.screen)!=key[1]:return finish()
            sidebar,owner=_area(screen,state['sidebar']),_area(screen,state['owner'])
            if (not _asset_browser(sidebar) or owner is None or owner.type!='VIEW_3D'
                    or _pointer(sidebar.spaces.active)!=state['sidebar_space']
                    or _pointer(owner.spaces.active)!=state['owner_space']
                    or not _aligned(sidebar,owner)):
                return finish()
            if time.monotonic()-started>=180:
                # A normal browser can legitimately be empty. Only an explicit
                # catalog request needs feedback when it could not be selected.
                if 'requested_catalog' in state:
                    window.scene.octap_motion.status='资产尚未就绪，请稍后刷新'
                return finish()
            if state['initializing']:return .1
            with bpy.context.temp_override(window=window,screen=screen,area=sidebar,region=_region(sidebar)):
                params=sidebar.spaces.active.params
                if params is None:return .1
                from . import preferences,asset_library
                library=preferences.sync_library_registration(bpy.context)
                if params.asset_library_reference!=library.name:
                    if 'requested_catalog' not in state:
                        return finish()  # A native library choice supersedes passive loading.
                    state['data_ready']=False
                    _configure(bpy.context,sidebar)
                    armed=False
                    return .5
                if not state.get('data_ready'):
                    if not armed:
                        armed=True
                        return .1  # The changed library must get a normal draw first.
                    if not _list_ready(bpy.context):return .5
                    state['data_ready']=True
                if 'requested_catalog' not in state:
                    return finish()  # Observe normal opening without changing its filter.
                import uuid
                path=state.get('requested_catalog','')
                identity=str(uuid.uuid5(asset_library.NAMESPACE,path)) if path else ''
                current=str(getattr(params,'catalog_id',''))
                if current=='00000000-0000-0000-0000-000000000000':current=''
                if current!=identity:params.catalog_id=identity
                if getattr(params,'filter_search',''):params.filter_search=''
                filters=getattr(params,'filter_asset_id',None)
                if path=='Characters' and filters is not None and hasattr(filters,'filter_collection'):
                    if not filters.filter_collection:filters.filter_collection=True
                state.pop('requested_catalog', None)
                state['catalog_path']=path
                sidebar.tag_redraw()
                return finish()
        except (AttributeError,ReferenceError,RuntimeError,TypeError,ValueError):
            return .5

    _catalog_callbacks[key]=choose
    bpy.app.timers.register(choose,first_interval=.1)


def show_catalog(context, path=''):
    """Open our own pane and select its catalog only after native data is ready."""
    current=_current(context)
    if current is None:
        toggle(context)
        current=_current(context)
    if current is None:raise ValueError('资产区未就绪，请重试')
    state,sidebar,_owner=current
    state.pop('cast_scene',None)
    state.pop('cast_slot',None)
    state.pop('requested_source', None)
    state['requested_catalog']=str(path)
    if not state['initializing']:
        _queue_catalog(context,_key(context),state)
    return {'open':True,'area':state['sidebar'],'catalog':str(path)}


def cast_picker_target(context):
    current=_current(context)
    if current and current[0].get('cast_scene')==_pointer(context.scene):
        return current[0].get('cast_slot','')
    return None


def toggle_cast_picker(context,picker_id=''):
    if cast_picker_target(context)==picker_id:
        return toggle(context)
    result=show_catalog(context,'Characters')
    _current(context)[0].update(cast_scene=_pointer(context.scene),cast_slot=picker_id)
    return result


def toggle(context):
    """Split the current 3D area, or join only our still-owned left-hand pane."""
    key = _key(context)
    if key is None:
        raise ValueError('请在3D视图中打开资产库')
    current = _current(context)
    if current:
        state, sidebar, owner = current
        if not _aligned(sidebar, owner):
            raise ValueError('资产区正在展开，请稍候')
        _join_areas(context, owner, sidebar)
        if (_area(context.screen, state['sidebar']) is not None
                or _area(context.screen, state['owner']) is None):
            raise RuntimeError('未能安全收起资产库')
        _states.pop(key, None)
        # Queued timers check state identity before touching an area; let a
        # rapid reopen queue its own timers without waiting for stale callbacks.
        _callbacks.pop(key,None)
        _catalog_callbacks.pop(key,None)
        _blocked.pop(key, None)
        _remove_loading_handlers()
        owner.tag_redraw()
        return {'open': False, 'area': state['owner']}
    blocked = _blocked.get(key)
    if blocked is not None:
        if _asset_browser(_area(context.screen, blocked)):
            raise ValueError('布局已变化，请先手动收起原资产区')
        _blocked.pop(key, None)
    owner = getattr(context, 'area', None)
    if owner is None or owner.type != 'VIEW_3D':
        choices = [area for area in context.screen.areas if area.type == 'VIEW_3D']
        owner = max(choices, key=lambda area: area.width * area.height, default=None)
    if owner is None:
        raise ValueError('当前窗口没有3D视图')
    if owner.width < 650:
        raise ValueError('当前3D区域过窄，请先放大')
    before = {_pointer(area) for area in context.screen.areas}
    owner_space = _pointer(owner.spaces.active)
    preferred = min(560., max(420., getattr(context.window,'width',1400)*.34))
    factor = min(.44, max(.3, preferred / owner.width))
    _split_area(context, owner, factor)
    created = [area for area in context.screen.areas if _pointer(area) not in before]
    if len(created) != 1:
        raise RuntimeError('未能识别新建资产区')
    # A factor below one half creates the new left area; the original 3D editor
    # and its view, tool settings and N panel remain in the right-hand area.
    sidebar = created[0]
    sidebar.type = 'FILE_BROWSER'
    needs_files_draw = _needs_files_draw()
    sidebar.ui_type = 'FILES' if needs_files_draw else 'ASSETS'
    state = {'sidebar': _pointer(sidebar), 'owner': _pointer(owner),
             'sidebar_space': _pointer(sidebar.spaces.active),
             'owner_space': owner_space, 'initializing': True,
             'mask_files': needs_files_draw}
    _states[key] = state
    if needs_files_draw:
        _add_loading_handlers()
    _queue_configure(context, key, state)
    owner.tag_redraw()
    return {'open': True, 'area': state['sidebar']}


def clear():
    """Forget ownership before file replacement/disable without changing layout."""
    import bpy
    for callback in list(_callbacks.values())+list(_catalog_callbacks.values()):
        if bpy.app.timers.is_registered(callback):
            bpy.app.timers.unregister(callback)
    _callbacks.clear()
    _catalog_callbacks.clear()
    _states.clear()
    _blocked.clear()
    _remove_loading_handlers()


def _load_pre(_unused=None):
    # Blender drops nonpersistent initialization timers when loading a file.
    # Release their captured editors and global draw handlers before that happens.
    clear()


def register():
    import bpy
    if _load_pre not in bpy.app.handlers.load_pre:
        bpy.app.handlers.load_pre.append(bpy.app.handlers.persistent(_load_pre))


def unregister():
    import bpy
    if _load_pre in bpy.app.handlers.load_pre:
        bpy.app.handlers.load_pre.remove(_load_pre)
    clear()
