"""Native asset selection and transactional previews in the current scene."""
import json
from pathlib import Path

import bpy
from bpy.props import StringProperty, BoolProperty, EnumProperty
from . import asset_library, asset_queue, motion, preferences, library_external
from .storage import read_json

_refreshing = set()
_path_ids = {}
_native_selections = {}
_native_keymaps = []
_native_enabled = False
_shelf_presses = {}


def _paired_shelf_release(context, event, inputs):
    # 5.3 may invoke an AssetShelf activation twice, once on each edge of
    # one click. Applying the duplicate also destroys the true undo backup.
    if not inputs['relative_asset_identifier'] or getattr(event, 'type', '') != 'LEFTMOUSE':
        return False
    key = (context.window.as_pointer(), context.area.as_pointer())
    if event.value == 'PRESS':
        _shelf_presses[key] = inputs
    elif event.value == 'RELEASE':
        return _shelf_presses.pop(key, None) == inputs
    return False


def is_refreshing(context):
    return context.scene.as_pointer() in _refreshing


def root(context=None):
    return preferences.library_root(context)


def refresh(context):
    s = context.scene.octap_motion
    previous = s.library[s.library_index].asset_id if 0 <= s.library_index < len(s.library) else s.library_selected_asset
    token = context.scene.as_pointer()
    _refreshing.add(token)
    try:
        s.library.clear()
        from . import library_index
        from .storage import data_root
        if previous and previous not in library_index.snapshot(root(context))['rows']:previous=''
        page = library_index.page(root(context),query=s.query,favorites=s.favorites_only,
            category=getattr(s,'library_category','ALL'),sort=getattr(s,'library_sort','RECENT'),
            asset_kind=getattr(s,'library_asset_kind','motion'),
            motion_category=s.library_motion_category,genre=getattr(s,'library_genre','ALL'),movement=s.library_movement,loop=s.library_loop,
            duration_min=s.library_duration_min,duration_max=s.library_duration_max,
            page_number=s.library_page,page_size=s.library_rows,
            usage=(read_json(data_root()/'recent-assets.json',{}) or {}).get('assets',{}))
        s.library_total=page['total'];s.library_pages=page['pages'];s.library_page=page['page']
        for record in page['items']:
            row = s.library.add()
            row.asset_id, row.title = record['id'], record['title']
            row.path = record['cache_path']
            row.favorite = record.get('favorite', False)
            row.available = record.get('available', True)
            row.thumbnail = record.get('thumbnail', '')
            row.tags = ', '.join(record.get('tags', []))
            row.category=record.get('category','')
            row.asset_kind=str(record.get('asset_kind') or record.get('metadata',{}).get('asset_kind') or
                               ('pose' if record.get('source')=='pose' or record.get('frame_count')==1 else 'motion')).lower()
            row.category_inferred=bool(record.get('metadata',{}).get('classification',{}).get('genre_heuristic'))
            details = asset_library.asset_details(record)
            for field,value in details.items():
                if hasattr(row,field):
                    setattr(row,field,value)
            label = {'mixamo':'Mixamo','video':'视频','pose':'姿势','custom':'我的','text':'文字','file':'导入'}.get(details['source_kind'],'动作')
            finger_label = {'YES':'手指', 'NO':'无手指', 'UNKNOWN':'手指未知'}[details['finger_state']]
            row.detail = (f'姿势 · {label} · {finger_label}' if row.asset_kind=='pose' else
                          f"{details['duration_seconds']:g} 秒 · {details['frame_count']} 帧 · {label} · {finger_label}")
        s.library_index = next((i for i, row in enumerate(s.library) if row.asset_id == previous), -1 if previous else 0)
        s.library_selected_asset = s.library[s.library_index].asset_id if 0 <= s.library_index < len(s.library) else previous
    finally:
        _refreshing.discard(token)
    import sys
    ui=sys.modules.get(__package__+'.ui')
    if ui is not None and hasattr(ui,'prune_thumbnails'):ui.prune_thumbnails()


def _character_record(context, identity):
    from .character_assets import cached_native_lookup
    entry = cached_native_lookup(root(context), refresh=False)['by_id'].get(identity)
    if entry is None:
        raise ValueError('此角色不在当前角色库，请重新选择')
    return dict(entry, character_id=identity, asset_kind='character')


def _path_identity(base, path):
    key = str(base)
    token = asset_library.index_token(base)
    cached = _path_ids.get(key)
    if cached is None or cached[0] != token:
        rows = asset_library._index(base)['assets']
        cached = token, {str(record['asset_path']).replace('\\','/').casefold(): identity
                         for identity, record in rows.items()}
        _path_ids[key] = cached
    normalized=str(path).replace('\\','/')
    if '.blend/' in normalized:normalized=normalized.split('.blend/',1)[0]+'.blend'
    resolved = Path(normalized).resolve()
    try:relative = resolved.relative_to(base).as_posix().casefold()
    except ValueError:raise ValueError('请选择当前 OcTap 资产库中的资产')
    identity = cached[1].get(relative)
    if identity is None:
        raise ValueError('请选择当前 OcTap 资产库中的动作')
    return identity


def record_from_asset(context, asset):
    external = library_external.from_asset(context, asset)
    if external:
        return external
    from .character_assets import character_id_from_asset, id_property
    identity = character_id_from_asset(asset, root(context), refresh=False)
    if identity:
        return _character_record(context, identity)
    local = getattr(asset, 'local_id', None)
    local_identity = id_property(local, 'octap_asset_id')
    if local_identity:
        return _selected(context, local_identity)
    path = getattr(asset, 'full_library_path', '')
    if path:
        return _selected(context, asset_path=path)
    raise ValueError('请选择当前 OcTap 资产库中的资产')


def native_record(context):
    """Read the native editor selection, without ever falling back to the N list.

    Header buttons lose their editor selection after a dialog/context switch;
    callers should bind the returned ID to the operator while drawing them.
    This is metadata-only: no payload hashing or animation reads occur here.
    """
    active = getattr(context, 'asset', None)
    candidates = [active] if active is not None else list(getattr(context, 'selected_assets', ()) or ())
    if len(candidates) != 1:
        raise ValueError('请在资产库中选择一个资产')
    asset = candidates[0]
    if getattr(asset, 'id_type', '') == 'ACTION':
        external = library_external.from_asset(context, asset)
        if external:
            from . import library_sidebar
            if library_sidebar.is_library_area(context):
                return external
            raise ValueError('请在 OcTap 动作库中选择此动作')
    expected = {'ACTION': 'OcTap Motion', 'COLLECTION': 'OcTap Character'}.get(getattr(asset, 'id_type', ''))
    metadata = getattr(asset, 'metadata', None)
    if not expected or not metadata or not any(tag.name == expected for tag in metadata.tags):
        raise ValueError('请选择当前 OcTap 资产库中的资产')
    return record_from_asset(context, asset)


def _native_signature(context):
    asset = getattr(context, 'asset', None)
    if asset is None:
        selected = list(getattr(context, 'selected_assets', ()) or ())
        if len(selected) != 1:
            return None
        asset = selected[0]
    local = getattr(asset, 'local_id', None)
    return (context.scene.as_pointer(), str(root(context)), getattr(asset, 'id_type', ''),
            str(getattr(asset, 'full_library_path', '')), str(getattr(asset, 'name', '')),
            local.as_pointer() if local is not None else 0)


def sync_native_selection(context, key=None):
    """Publish a changed browser selection to controls; selecting never applies."""
    if key is None:
        key = context.area.as_pointer()
    signature = _native_signature(context)
    if _native_selections.get(key) == signature:
        return False
    _native_selections[key] = signature
    try:
        record = native_record(context)
    except (ValueError, KeyError, OSError, ReferenceError):
        return False
    if record.get('asset_kind') == 'character':
        return False
    select_record(context, record)
    return True


def _native_selection_tick():
    if not _native_enabled:
        return None
    live = set()
    for window in tuple(bpy.context.window_manager.windows):
        for area in tuple(window.screen.areas):
            if area.type != 'FILE_BROWSER' or area.ui_type != 'ASSETS':
                continue
            key = (window.as_pointer(), window.screen.as_pointer(), area.as_pointer())
            live.add(key)
            region = next((item for item in area.regions if item.type == 'WINDOW'), None)
            if region is None:
                continue
            try:
                with bpy.context.temp_override(window=window, area=area, region=region):
                    if hasattr(bpy.context.scene, 'octap_motion') and sync_native_selection(bpy.context, key):
                        for editor in window.screen.areas:
                            if editor.type in {'VIEW_3D', 'FILE_BROWSER'}:
                                editor.tag_redraw()
            except (AttributeError, ReferenceError, RuntimeError, TypeError, ValueError):
                _native_selections.pop(key, None)
    for key in set(_native_selections) - live:
        _native_selections.pop(key, None)
    return .2


def _selected(context, asset_id='', asset_path=''):
    base = root(context)
    if asset_id:
        if asset_id.startswith(library_external.PREFIX):
            return library_external.resolve(context, asset_id)
        return asset_library.get_asset(asset_id, root=base, verify=False)
    def by_path(path):
        from .character_assets import character_id_from_asset
        from types import SimpleNamespace
        identity = character_id_from_asset(SimpleNamespace(full_library_path=str(path)), base, refresh=False)
        if identity:return _character_record(context, identity)
        return asset_library.get_asset(_path_identity(base,path),root=base,verify=False)
    # An explicit click must not be combined with a stale active selection.
    if asset_path:return by_path(asset_path)
    active=getattr(context,'asset',None)
    if active:return record_from_asset(context,active)
    candidates=list(getattr(context,'selected_assets',()) or ())
    if candidates:
        selected={record['id']:record for record in (record_from_asset(context,item) for item in candidates)}
        if len(selected)!=1:raise ValueError('请选择一个资产')
        return next(iter(selected.values()))
    s = context.scene.octap_motion
    if 0 <= s.library_index < len(s.library):
        return asset_library.get_asset(s.library[s.library_index].asset_id, root=base, verify=False)
    if s.library_selected_asset:
        return _selected(context, s.library_selected_asset)
    raise ValueError('请先在 OcTap 动作库选择一个动作')


def select_record(context, record):
    """Keep a native click authoritative without queuing a second preview."""
    if record.get('asset_kind') == 'character':return
    s = context.scene.octap_motion
    token = context.scene.as_pointer()
    _refreshing.add(token)
    try:
        s.library_selected_asset = record['id']
        s.library_index = next((i for i, row in enumerate(s.library) if row.asset_id == record['id']), -1)
    finally:
        _refreshing.discard(token)
    from .ui_state import cancel_library_preview
    cancel_library_preview(context)


def _weak_library_items():
    # Native shelf writes numeric enum values; use Blender's actual values.
    return [(item.identifier, item.name, item.description, item.value)
            for item in bpy.types.AssetWeakReference.bl_rna.properties['asset_library_type'].enum_items]


_CLICK_PROPERTIES = ('character_id', 'asset_id', 'asset_path', 'asset_library_type',
                     'asset_library_identifier', 'relative_asset_identifier')


def _click_inputs(operator):
    # Blender copies the previous operator's values as ghost properties before
    # invoke. Only this event's explicit properties identify the clicked tile.
    # is_property_set's default ghost=True excludes those inherited values.
    properties = getattr(operator, 'properties', None)
    explicit = getattr(properties, 'is_property_set', None)
    return {name: getattr(operator, name, '') if explicit is None or explicit(name) else ''
            for name in _CLICK_PROPERTIES}


def _clicked(context, operator):
    inputs = _click_inputs(operator)
    if inputs['character_id']:
        return _character_record(context, inputs['character_id'])
    if inputs['asset_id'] or inputs['asset_path']:
        return _selected(context, inputs['asset_id'], inputs['asset_path'])
    relative = inputs['relative_asset_identifier'].replace('\\', '/')
    if relative:
        if inputs['asset_library_type'] == 'LOCAL':
            local = relative.lstrip('/')
            if local.startswith('Collection/'):
                collection=bpy.data.collections.get(local[len('Collection/'):])
                if collection is None:raise ValueError('本地角色资产已移除')
                return record_from_asset(context,collection)
            if not local.startswith('Action/'):raise ValueError('无效本地资产路径')
            name = local[len('Action/'):]
            action = bpy.data.actions.get(name)
            if action is None or not action.get('octap_asset_id'):
                raise ValueError('此本地动作未关联 OcTap 动作库')
            return _selected(context, action['octap_asset_id'])
        if inputs['asset_library_type'] == 'CUSTOM' and inputs['asset_library_identifier']:
            library = context.preferences.filepaths.asset_libraries.get(inputs['asset_library_identifier'])
            if library is None:
                raise ValueError('资产库已移除，请重新选择')
            if Path(library.path).resolve() not in {root(context).resolve(),asset_library.native_root(root(context))}:
                entry = library_external.source(context, inputs['asset_library_identifier'], library.path)
                return library_external.from_weak_reference(entry, relative)
        elif inputs['asset_library_type']:
            raise ValueError('请选择 OcTap 动作库中的动作')
        # Native Windows weak references use backslashes, unlike browser paths.
        if not any(marker in relative for marker in ('.blend/Action/','.blend/Collection/')):
            raise ValueError('无效资产路径')
        path = relative.split('.blend/', 1)[0] + '.blend'
        if Path(path).is_absolute() or ':' in path or any(p in {'..', '_trash', '.octap'} for p in Path(path).parts):
            raise ValueError('无效动作资产路径')
        native = asset_library.native_root(root(context))
        return _selected(context, asset_path=str(native / path))
    return _selected(context)


def _load_character(context, record):
    from .resource_browser import load_character
    from . import library_sidebar
    if library_sidebar.is_library_area(context):
        picker_id=library_sidebar.cast_picker_target(context)
        if picker_id is not None:
            from .previs_cast import load_cast_character
            return load_cast_character(context,record['character_id'],picker_id,root=root(context))
    result=load_character(context,record['character_id'],root=root(context))
    context.scene.octap_motion.status=('已选择 ' if result['reused'] else '已加载 ')+result['character']['title']
    return result


def _execution_record(context, operator):
    cached=getattr(operator,'_resolved_record',None)
    operator._resolved_record = None  # A dialog consumes its snapshot once.
    if cached is not None:
        if cached.get('asset_kind') == 'blender_action' and getattr(operator,'_resolved_inputs',None)==_click_inputs(operator):
            return library_external.resolve(context, cached['id'])
        if getattr(operator,'_resolved_root','')!=str(root(context)):
            raise ValueError('资产库已切换，请重新选择资产')
        if (getattr(operator,'_resolved_token',None)==asset_library.index_token(root(context))
                and getattr(operator,'_resolved_inputs',None)==_click_inputs(operator)):
            return cached
    return _clicked(context,operator)


def _canonical(record, context):
    from .storage import file_hash
    directory = record.get('metadata', {}).get('motion_asset')
    if (record.get('motion_integrity') != 'mismatch' and directory
            and all(Path(directory,name).is_file() for name in ('motion.json','motion.npz'))):
        try:
            expected=record.get('motion_json_sha256')
            if expected and file_hash(Path(directory)/'motion.json')!=expected:
                raise ValueError('动作元数据校验失败')
            return asset_library.read_motion(record)
        except (OSError,ValueError):pass
    # A self-contained reference rig lets a moved Action asset recover its data.
    from .motion_asset_blender import export_action_asset
    expected=record.get('blend_sha256')
    if expected and file_hash(record['cache_path'])!=expected:
        raise ValueError('原生动作资产校验失败，请重新导入')
    objects = []
    try:
        with bpy.data.libraries.load(record['cache_path'], link=False) as (source, destination):
            destination.objects = source.objects
        objects = [obj for obj in destination.objects if obj]
        for obj in objects:
            context.scene.collection.objects.link(obj)
        rig = next((obj for obj in objects if obj.type == 'ARMATURE' and obj.animation_data and obj.animation_data.action), None)
        if rig is None:
            raise ValueError('资产缺少参考骨架，请重建此资产')
        return export_action_asset(context, rig, rig.animation_data.action, fps=record.get('fps', 30))
    finally:
        for obj in objects:
            if obj.name in bpy.data.objects:
                bpy.data.objects.remove(obj, do_unlink=True)


def preview(context, asset_id='', asset_path='', *, record=None):
    record = record if record is not None else _selected(context, asset_id, asset_path)
    if record.get('asset_kind')=='character':
        return _load_character(context,record)
    if record.get('asset_kind') == 'blender_action':
        return library_external.use(context, record)
    from .licensing import require_authorized
    require_authorized()
    if not record.get('available') and not record.get('canonical_recoverable'):
        raise ValueError('资产缺失或损坏，请重新导入')
    metadata, arrays = _canonical(record, context)
    return _preview_data(context,record,metadata,arrays)


def preview_motion(context, directory, metadata):
    """Preview a completed result directly; never creates a library request."""
    from .licensing import require_authorized
    require_authorized()
    from .motion_asset import read_asset
    canonical, arrays = read_asset(directory)
    record={'id':'','title':metadata.get('title') or '生成动作','metadata':metadata}
    return _preview_data(context,record,canonical,arrays,motion_path=str(directory))


def _preview_data(context, record, metadata, arrays, motion_path=''):
    from .licensing import require_authorized
    require_authorized()
    from .operators import (_target,retarget_settings,_reference_from_asset,
                            restore_preview_reference,_start_bake,_bump_preview_revision)
    from .motion_asset_blender import apply_asset
    from .storage import file_hash
    target = _target(context)
    settings = retarget_settings(context)
    if len(arrays['timestamps_s']) > 1800:
        # Persist recovered data even if the asset's original external Motion
        # directory has moved. The background worker gets an immutable snapshot.
        from . import jobs,motion_asset
        folder=jobs.new_job('canonical_bake_input',{'asset_id':record['id']})
        directory=motion_asset.write_asset(folder/'motion',metadata,arrays)
        _start_bake(context, target, settings, motion_path=str(directory),
                    motion_fingerprint={'json': file_hash(directory/'motion.json'), 'npz': metadata['npz_sha256']},
                    asset=record,preview_motion_path=motion_path)
        return
    # Compute and validate first. A failed candidate leaves the old preview active.
    from .text_motion import root_policy
    action = apply_asset(context, target, metadata, arrays, mapping=settings.get('target_mapping'),
                         name='OcTap · ' + record['title'], settings=settings, root_policy=root_policy(metadata))
    from .text_motion import action_origin
    if action_origin(action) and motion_path:
        action['octap_text_motion_path'] = str(motion_path)
    if motion.preview_active(context):
        restore_preview_reference(context)
    motion.begin_preview(context, target, action)
    _bump_preview_revision(context)
    s = context.scene.octap_motion
    _reference_from_asset(context, record)
    s.review_data_path = record.get('metadata', {}).get('review_data_path', '')
    s.preview_active = True
    s.action_name = record['title']
    s.status = ''
    from . import ui_state
    ui_state.capture_preview(context, asset_id=record['id'],motion_path=motion_path,
                             metadata=record.get('metadata',{}))


def queue_finished(result, folder):
    from . import rig_assistant
    if rig_assistant.received(result,bpy.context):
        for scene in bpy.data.scenes:
            if hasattr(scene,'octap_motion'):
                with bpy.context.temp_override(scene=scene):refresh(bpy.context)
        return
    request = read_json(Path(folder)/'job.json', {}).get('request', {})
    metadata = request.get('metadata', {})
    for scene in bpy.data.scenes:
        if not hasattr(scene, 'octap_motion'):
            continue
        with bpy.context.temp_override(scene=scene):
            refresh(bpy.context)
            s = scene.octap_motion
            s.library_status = result.get('message') or ('已入库' if result.get('ok') else '文件待处理')
            reasons=[a.get('thumbnail_info',{}).get('fallback_reason') for a in result.get('assets',[])]
            reason=next((r for r in reasons if r),'')
            if reason:s.library_status+=' · 缩略图回退：'+reason
            if metadata.get('save_scene')==scene.name:
                from .ui_state import set_status
                set_status(bpy.context,('已存入动作库'+(' · 缩略图回退：'+reason if reason else '')) if result.get('ok') else
                           result.get('message') or '入库未完成，请查看动作库',error=not result.get('ok'))
            if metadata.get('job_id') and s.video_job_id == metadata['job_id'] and result.get('ok'):
                records = result.get('assets', [])
                if records:
                    s.last_generated_asset = records[0]['id']
                    # A late result belongs to the original target only.
                    from .operators import _preview_guard_matches
                    if metadata.get('auto_preview',True) and _preview_guard_matches(bpy.context,s.target,metadata.get('preview_guard')):
                        preview(bpy.context, records[0]['id'])
                    else:
                        s.status = '已入库，选择角色后预览'
    refresh_asset_browsers()


def refresh_asset_browsers(library_name=None):
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            area.tag_redraw()
            if area.type == 'FILE_BROWSER' and area.ui_type == 'ASSETS':
                try:
                    params=area.spaces.active.params
                    if library_name and params and params.asset_library_reference not in {'ALL',library_name}:
                        continue
                    region=next((r for r in area.regions if r.type=='WINDOW'),None)
                    if not region:continue
                    with bpy.context.temp_override(window=window, area=area, region=region):
                        if bpy.ops.asset.library_refresh.poll():
                            bpy.ops.asset.library_refresh()
                except RuntimeError:
                    pass


def start_queue(context=None):
    return asset_queue.start(root(context), preferences.writer_binary(context), queue_finished)


def enqueue(context, path=None, metadata=None, motion_path=None):
    metadata=dict(metadata or {})
    choice=getattr(preferences.settings(context),'thumbnail_character','X_BOT')
    metadata.setdefault('thumbnail_character',choice)
    target=context.scene.octap_motion.target
    if choice=='CURRENT' and target and not metadata.get('character_thumbnail'):
        from . import jobs
        from .character_thumbnail import capture_model
        folder=jobs.new_job('thumbnail_character',{})
        metadata['character_thumbnail']=capture_model(context,target,folder/'model')
    request = asset_library.enqueue(path, metadata, motion_path, root=root(context))
    start_queue(context)
    context.scene.octap_motion.library_status = '文件已加入处理队列'
    return request


def action_for_saving(target, frame):
    """Resolve an active Action or the applied people's clip at the playhead."""
    animation = getattr(target, 'animation_data', None)
    if not animation:
        return None
    if animation.action:
        return animation.action
    if not animation.use_nla:
        return None
    tracks = animation.nla_tracks
    solo = any(track.is_solo for track in tracks)
    clips = [strip for track in tracks if not track.mute and (not solo or track.is_solo)
             for strip in track.strips if not strip.mute and strip.type == 'CLIP'
             and strip.action and strip.action.get('octap_applied') and strip.action.get('octap_people_group')
             and strip.frame_start <= frame <= strip.frame_end]
    # At an abutting cut, the new clip starts on this frame. Overlapping clips
    # may be blended or mixed, so do not silently export one of them.
    if len(clips) > 1:
        clips = [strip for strip in clips if strip.frame_end > frame]
    return clips[0].action if len(clips) == 1 else None


def save_current(context, *, catalog_path='Custom', title=None, tags=None):
    from .ui_state import ensure_current_preview
    ensure_current_preview(context)
    from .operators import _target
    from .motion_asset import write_asset
    from . import jobs
    target = _target(context)
    action = action_for_saving(target, context.scene.frame_current_final)
    if action is None:
        raise ValueError('当前角色没有动作')
    asset_library.resolve_save_catalog(catalog_path, root(context))
    s = context.scene.octap_motion
    folder = jobs.new_job('save_motion', {})
    metadata, arrays = _export_current(context, target, action)
    choice=preferences.settings(context).thumbnail_character
    character_thumbnail={}
    if choice=='CURRENT':
        from .character_thumbnail import capture_motion
        character_thumbnail=capture_motion(context,target,metadata,arrays,folder/'thumbnail')
    write_asset(folder/'motion', metadata, arrays)
    save_title = title or (s.action_name if motion.preview_active(context) else '') or action.name
    from .text_motion import action_origin
    origin = action_origin(action)
    request=enqueue(context, metadata={'source':'text' if origin else 'custom', 'title':save_title,
                    **({'text_generation':origin, 'prompt':origin['prompt'], 'description':origin['prompt'],
                        'seed':origin['seed'], 'requested_duration':origin.get('requested_duration',0)} if origin else {}),
                    'tags':s.asset_tags if tags is None else tags, 'save_catalog':catalog_path,
                    'reference_video_path':s.reference_video_path,
                    'reference_start_seconds':s.reference_start_seconds,
                    'save_scene':context.scene.name,
                    'thumbnail_character':choice,
                    'character_thumbnail':character_thumbnail}, motion_path=folder/'motion')
    s.status='已存入动作库' if request.get('status')=='complete' else '正在存入动作库'
    return request


def _export_current(context, target, action):
    from .motion_export import export_action_asset
    return export_action_asset(context, target, action)


class OM_OT_LibrarySource(bpy.types.Operator):
    bl_idname = 'octap_motion.library_source'
    bl_label = '打开 Blender 资产库'
    bl_description = '浏览偏好设置中的本地资产库，兼容的骨骼动作可直接预览和应用'
    library_name: StringProperty(options={'SKIP_SAVE'})
    directory: StringProperty(options={'SKIP_SAVE'})
    refresh: BoolProperty(default=False, options={'SKIP_SAVE'})

    def execute(self, context):
        from . import library_sidebar
        try:
            library_sidebar.show_source(context, self.library_name, self.directory, refresh=self.refresh)
            return {'FINISHED'}
        except (RuntimeError, OSError, ValueError, TypeError, ReferenceError) as exc:
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}


class OM_OT_AssetActivate(bpy.types.Operator):
    bl_idname = 'octap_motion.asset_activate'
    bl_label = '预览 OcTap 动作'
    bl_options = {'REGISTER', 'UNDO'}
    asset_id: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})
    asset_path: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})
    character_id: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})
    asset_library_reference: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})
    asset_library_type: EnumProperty(items=_weak_library_items(), options={'HIDDEN', 'SKIP_SAVE'})
    asset_library_identifier: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})
    relative_asset_identifier: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})

    def execute(self, context):
        try:
            record = _clicked(context, self)
            preview(context,record=record)
            select_record(context, record)
            return {'FINISHED'}
        except Exception as exc:
            from .ui_state import set_status
            set_status(context, str(exc), error=True)
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}


class OM_OT_AssetRename(bpy.types.Operator):
    bl_idname = 'octap_motion.asset_rename'
    bl_label = '重命名动作'
    bl_options = {'REGISTER'}
    asset_id: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})
    title: StringProperty(name='名称')

    def invoke(self, context, event):
        try:
            record = _selected(context,self.asset_id)
            self.asset_id,self.title = record['id'],record['title']
            return context.window_manager.invoke_props_dialog(self)
        except Exception as exc:
            self.report({'ERROR'},str(exc))
            return {'CANCELLED'}

    def execute(self, context):
        try:
            asset_library.enqueue_rename(self.asset_id,self.title,root=root(context))
            start_queue(context)
            context.scene.octap_motion.library_status = '正在重命名'
            return {'FINISHED'}
        except Exception as exc:
            from .ui_state import set_status
            set_status(context, str(exc), error=True)
            self.report({'ERROR'},str(exc))
            return {'CANCELLED'}


class OM_OT_AssetApply(bpy.types.Operator):
    bl_idname = 'octap_motion.asset_apply'
    bl_label = '应用'
    bl_description = '将所选动作应用到当前角色；角色资产则载入场景'
    bl_options = {'REGISTER', 'UNDO'}
    asset_id: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})
    asset_path: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})
    character_id: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})
    asset_library_reference: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})
    asset_library_type: EnumProperty(items=_weak_library_items(), options={'HIDDEN', 'SKIP_SAVE'})
    asset_library_identifier: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})
    relative_asset_identifier: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})
    replace_stale: BoolProperty(name='使用当前参数覆盖预览', default=False, options={'SKIP_SAVE'})

    def invoke(self, context, event):
        self._resolved_record = None
        if _paired_shelf_release(context, event, _click_inputs(self)):
            return {'CANCELLED'}
        try:
            # Resolve the clicked asset before a confirmation changes context.
            record=_clicked(context,self)
            self._resolved_record=record
            self._resolved_root=str(root(context))
            self._resolved_token=asset_library.index_token(root(context))
            self._resolved_inputs=_click_inputs(self)
            if record.get('asset_kind')=='character':
                return self.execute(context)
            from . import ui_state
            if ui_state.preview_stale(context):
                self.replace_stale = True
                return context.window_manager.invoke_props_dialog(self, width=460)
            return self.execute(context)
        except Exception as exc:
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}

    def draw(self, context):
        self.layout.label(text='当前预览参数已变化，重新适配会覆盖预览。')
        self.layout.prop(self, 'replace_stale')

    def execute(self, context):
        try:
            from .character_actions import apply_asset
            record = _execution_record(context, self)
            if record.get('asset_kind')=='character':
                _load_character(context,record)
                return {'FINISHED'}
            if record.get('asset_kind') == 'blender_action':
                library_external.use(context, record, apply=True, replace_stale=self.replace_stale)
                select_record(context, record)
                return {'FINISHED'}
            result = apply_asset(context, record['id'], replace_stale=self.replace_stale,record=record)
            if not result['applied']:
                raise ValueError('；'.join(row['reason'] for row in result['skipped']))
            select_record(context, record)
            return {'FINISHED'}
        except Exception as exc:
            from .ui_state import set_status
            set_status(context, str(exc), error=True)
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}


class OM_OT_BrowserAssetApply(bpy.types.Operator):
    """Only intercept activation of managed assets, preserving other browsers."""
    bl_idname = 'octap_motion.browser_asset_apply'
    bl_label = '应用资产'
    bl_description = '双击动作应用到当前角色，双击角色载入场景'
    bl_options = {'INTERNAL'}

    @classmethod
    def poll(cls, context):
        area = getattr(context, 'area', None)
        region = getattr(context, 'region', None)
        return bool(area and area.type == 'FILE_BROWSER' and area.ui_type == 'ASSETS'
                    and region and region.type == 'WINDOW'
                    and hasattr(context.scene, 'octap_motion'))

    def invoke(self, context, event):
        try:
            record = native_record(context)
        except (ValueError, KeyError, OSError, ReferenceError):
            return {'PASS_THROUGH'}
        props = ({'character_id': record['character_id']} if record.get('asset_kind') == 'character'
                 else {'asset_id': record['id']})
        # Keep the actual application in the existing undoable transaction.
        return bpy.ops.octap_motion.asset_apply('INVOKE_DEFAULT', **props)


def asset_context_menu(self, context):
    asset = getattr(context, 'asset', None)
    if asset and getattr(asset, 'id_type', '') in {'ACTION','COLLECTION'}:
        metadata = getattr(asset, 'metadata', None)
        from . import library_sidebar
        if (metadata and any(tag.name in {'OcTap Motion','OcTap Character'} for tag in metadata.tags)
                or library_sidebar.is_library_area(context)):
            try:record = record_from_asset(context,asset)
            except (ValueError, KeyError, OSError):return
            if record.get('asset_kind')=='character':
                self.layout.operator(OM_OT_AssetApply.bl_idname,text='载入角色',icon='ARMATURE_DATA').character_id=record['character_id']
                return
            self.layout.operator(OM_OT_AssetActivate.bl_idname, text='预览').asset_id=record['id']
            self.layout.operator(OM_OT_AssetApply.bl_idname, text='应用').asset_id=record['id']


def register():
    global _native_enabled
    from .character_assets import cached_native_lookup
    cached_native_lookup(root(),refresh=True)
    bpy.utils.register_class(OM_OT_LibrarySource)
    bpy.utils.register_class(OM_OT_AssetActivate)
    bpy.utils.register_class(OM_OT_AssetRename)
    bpy.utils.register_class(OM_OT_AssetApply)
    bpy.utils.register_class(OM_OT_BrowserAssetApply)
    from . import character_actions
    character_actions.register()
    bpy.types.ASSETBROWSER_MT_context_menu.append(asset_context_menu)
    shelf_menu = getattr(bpy.types, 'ASSETSHELF_MT_context_menu', None)
    if shelf_menu is not None:
        shelf_menu.append(asset_context_menu)
    if not bpy.app.background:
        config = bpy.context.window_manager.keyconfigs.addon
        if config is not None:
            keymap = config.keymaps.new(name='File Browser Main', space_type='FILE_BROWSER', region_type='WINDOW')
            # Blender prepends each add-on item while merging the user keymap,
            # reversing add-on order. Append here to run before Pose Library's
            # generic Action double-click handler in the merged keymap.
            item = keymap.keymap_items.new(OM_OT_BrowserAssetApply.bl_idname, 'LEFTMOUSE', 'DOUBLE_CLICK')
            _native_keymaps.append((keymap, item))
        _native_enabled = True
        if not bpy.app.timers.is_registered(_native_selection_tick):
            bpy.app.timers.register(_native_selection_tick, first_interval=.2, persistent=True)


def unregister():
    global _native_enabled
    _native_enabled = False
    if bpy.app.timers.is_registered(_native_selection_tick):
        bpy.app.timers.unregister(_native_selection_tick)
    for keymap, item in _native_keymaps:
        keymap.keymap_items.remove(item)
    _native_keymaps.clear()
    _native_selections.clear()
    _shelf_presses.clear()
    _path_ids.clear()
    shelf_menu = getattr(bpy.types, 'ASSETSHELF_MT_context_menu', None)
    if shelf_menu is not None:
        shelf_menu.remove(asset_context_menu)
    bpy.types.ASSETBROWSER_MT_context_menu.remove(asset_context_menu)
    from . import character_actions
    character_actions.unregister()
    bpy.utils.unregister_class(OM_OT_BrowserAssetApply)
    bpy.utils.unregister_class(OM_OT_AssetApply)
    bpy.utils.unregister_class(OM_OT_AssetActivate)
    bpy.utils.unregister_class(OM_OT_LibrarySource)
    bpy.utils.unregister_class(OM_OT_AssetRename)
