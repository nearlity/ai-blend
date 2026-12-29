"""Visible character assets, safe explicit loading and source-library status."""
from pathlib import Path

from . import library_portability, character_assets

CHARACTER_ID_PROPERTY = character_assets.CHARACTER_ID_PROPERTY
LIBRARY_ID_PROPERTY = character_assets.LIBRARY_ID_PROPERTY
CHARACTER_SHA_PROPERTY = character_assets.CHARACTER_SHA_PROPERTY
SUPPORTED_CHARACTERS = {'.blend', '.fbx', '.bvh', '.glb', '.gltf'}
_json_cache = {}
_enum_cache = {}
_CLASSES = ()


def _root(context=None, root=None):
    if root is None:
        from .preferences import library_root
        root = library_root(context)
    return Path(root).expanduser().resolve()


def _read_cached(path):
    from .storage import read_json
    path = Path(path)
    stamp = (path.stat().st_mtime_ns, path.stat().st_size) if path.is_file() else None
    cached = _json_cache.get(str(path))
    if cached is None or cached[0] != stamp:
        value = read_json(path, {}) or {}
        cached = _json_cache[str(path)] = (stamp, value if isinstance(value, dict) else {})
    return cached[1]


def library_identity(root):
    manifest = _read_cached(library_portability.inside(root, library_portability.MANIFEST))
    identity = manifest.get('id')
    if manifest.get('schema_version') != 1 or not isinstance(identity, str) or not identity:
        raise ValueError('当前目录尚未配置可移动资源库')
    return identity


def conversion_reason(record):
    status = str(record.get('status', '')).casefold()
    tags = ' '.join(str(tag) for tag in record.get('tags', [])).casefold()
    if status == 'conversion_required' or 'fbx6100' in tags or '待转换' in tags:
        return str(record.get('reason') or record.get('error') or
                   '此角色需要先用原软件转换为新版 FBX/BVH，再重新登记')
    suffix = Path(record.get('relative_path') or record.get('path', '')).suffix.lower()
    if suffix not in SUPPORTED_CHARACTERS:
        return '此格式不能直接载入角色，请先导出 FBX/BVH/GLB/glTF'
    return ''


def character_choices(root):
    """Keep enum strings alive, and avoid statting every model each redraw."""
    base = _root(root=root)
    path = library_portability.inside(base, library_portability.CHARACTERS)
    stamp = (path.stat().st_mtime_ns, path.stat().st_size) if path.is_file() else None
    key = (str(base), stamp)
    if key not in _enum_cache:
        rows = library_portability.list_characters(base)
        items = []
        for row in rows:
            reason = conversion_reason(row)
            title = ('待转换 · ' if reason else '') + row['title']
            if row.get('category'):
                title += ' · ' + str(row['category'])
            description = reason or row.get('relative_path', '')
            items.append((row['id'], title, description))
        # Only retain this root's current strings and the active popup's items.
        for old in list(_enum_cache):
            if old[0] == str(base) and old != key:
                _enum_cache.pop(old, None)
        _enum_cache[key] = items
    return _enum_cache[key]


def find_existing(scene, character_id, manifest_id, *, preferred=None, sha256=''):
    objects = list(scene.objects)

    def matches(obj):
        return (obj.type == 'ARMATURE'
                and obj.get(CHARACTER_ID_PROPERTY) == character_id
                and obj.get(LIBRARY_ID_PROPERTY) == manifest_id
                and (not sha256 or not obj.get(CHARACTER_SHA_PROPERTY)
                     or obj.get(CHARACTER_SHA_PROPERTY) == sha256))

    if preferred is not None and any(obj is preferred for obj in objects) and matches(preferred):
        return preferred
    return next((obj for obj in objects if matches(obj)), None)


def _select(context, objects, target):
    from .characters import _select as select_objects
    if target is not None:
        target.hide_set(False)
    select_objects(context, objects, target)


def _cleanup_imported(result):
    character_assets.cleanup_imported(result)


def load_character(context, character_id, *, root=None, importer=None, selector=None, cleanup=None, validate=None):
    """Load one verified model or select its marked instance without changing it."""
    base = _root(context, root)
    identity = library_identity(base)
    record = character_assets.cached_native_lookup(base)['by_id'].get(character_id)
    if record is None:
        raise ValueError('当前资源库没有此角色，请重新选择')
    reason = conversion_reason(record)
    if reason:
        raise ValueError(reason)
    settings = context.scene.octap_motion
    selector = selector or _select
    existing = find_existing(context.scene, character_id, identity,
                             preferred=settings.target, sha256=record.get('sha256', ''))
    if existing is None and character_id in {'X_BOT', 'Y_BOT'}:
        # The accepted starter buttons may already have loaded this same model
        # before the portable library was switched. Match its actual SHA, never
        # its display name, and retain its Action and user edits as-is.
        existing = next((obj for obj in context.scene.objects if obj.type == 'ARMATURE'
                         and obj.get('octap_default_character_id') == character_id
                         and obj.get('octap_default_character_sha256') == record.get('sha256')), None)
    if existing is not None:
        if validate is not None:
            validate(existing)
        if settings.target != existing:
            settings.target = existing
        selector(context, [existing], existing)
        return {'armature': existing, 'objects': [existing], 'reused': True, 'character': record}
    native = None
    if importer is None and record.get('native_asset_path'):
        native = character_assets.verify_native(base, record)
        verified = record
    else:
        verified = library_portability.resolve_character(base, character_id, verify=True)
    if importer is None and native is None and Path(verified['path']).suffix.lower()=='.blend':
        native=Path(verified['path'])
    if importer is None and native is None:
        from .motion import import_character
        importer = import_character
    previous_target = settings.target
    previous_selected = list(context.selected_objects)
    previous_active = context.view_layer.objects.active
    result = None
    try:
        if native is not None:
            result = character_assets.append_character(context, native,
                                collection_name=record.get('native_collection_name'))
        else:
            result = importer(context, verified['path'], image_search=True)
        target = result.get('armature')
        if target is None or target.type != 'ARMATURE':
            raise ValueError('此素材未包含角色骨架；可手动导入后在绑定页设置')
        if validate is not None:
            validate(target)
        # Name only this newly loaded rig; reused/user-renamed characters return
        # above. The target selector must distinguish real character names.
        target.name = str(verified.get('title') or target.name)
        target[CHARACTER_ID_PROPERTY] = character_id
        target[LIBRARY_ID_PROPERTY] = identity
        target[CHARACTER_SHA_PROPERTY] = verified['sha256']
        if character_id in {'X_BOT','Y_BOT'}:
            target['octap_default_character_id'] = character_id
            target['octap_default_character_sha256'] = verified['sha256']
        settings.target = target
        selector(context, result.get('objects') or [target], target)
        return dict(result, reused=False, character=verified)
    except Exception:
        if result is not None:
            (cleanup or _cleanup_imported)(result)
        if settings.target != previous_target:
            settings.target = previous_target
        objects = list(context.scene.objects)
        retained = [obj for obj in previous_selected if any(obj is current for current in objects)]
        active = previous_active if any(previous_active is current for current in objects) else None
        selector(context, retained, active)
        raise


def resource_status(context=None, *, root=None):
    base = _root(context, root)
    catalog = _read_cached(library_portability.inside(base, '.octap/source-catalog.json'))
    summary = catalog.get('summary') if isinstance(catalog.get('summary'), dict) else {}
    index = _read_cached(library_portability.inside(base, '.octap/index.json'))
    assets = index.get('assets')
    rows = library_portability.list_characters(base)
    def ready_character(row):
        if conversion_reason(row):
            return False
        if row.get('available', False):
            return True
        try:
            return bool(row.get('native_asset_path') and library_portability.inside(
                base, row['native_asset_path']).is_file())
        except ValueError:
            return False
    ready = sum(ready_character(row) for row in rows)
    waiting = sum(bool(conversion_reason(row)) for row in rows)
    sources = library_portability.inside(base, 'Sources')
    return {'root': str(base), 'catalog_available': bool(catalog),
            'native_actions': len(assets) if isinstance(assets, dict) else None,
            'characters_ready': ready,
            'characters_conversion_required': waiting,
            'source_files': summary.get('source_files'), 'fbx': summary.get('fbx'),
            'imotion': summary.get('imotion'), 'summary': dict(summary),
            'sources_directory': str(sources), 'sources_available': sources.is_dir()}


def draw_status(layout, context):
    status = resource_status(context)
    layout.label(text=status['root'], icon='FILE_FOLDER')
    count = status['native_actions']
    layout.label(text='已入库动作：' + (str(count) if count is not None else '未读取'))
    layout.label(text=f"可用角色：{status['characters_ready']} · 待转换：{status['characters_conversion_required']}")
    if status['catalog_available']:
        for key, label in [('source_files', '原始素材'), ('fbx', 'FBX'), ('imotion', 'iMotion')]:
            if status[key] is not None:
                layout.label(text=f'{label}：{status[key]}')
    else:
        layout.label(text='尚未生成原始素材清单', icon='INFO')
    layout.separator()
    paired=status['summary'].get('status_counts',{}).get('alternate_source',0)
    if status.get('imotion') and paired>=status['imotion']:
        layout.label(text='iMotion 原件已关联 FBX，不重复入库')
    else:layout.label(text='iMotion 请先在 iClone 导出 FBX/BVH')
    layout.label(text='原始素材数量不等于已入库动作数量')
    row = layout.row()
    row.enabled = status['sources_available']
    row.operator('octap_motion.resource_sources', text='打开原始素材目录', icon='FILE_FOLDER')


def draw_entry(layout, context):
    layout.operator('octap_motion.character_library', text='角色库', icon='ARMATURE_DATA')


def _enum_items(self, context):
    return character_choices(_root(context, self.library_path or None)) if context else []


def register():
    global _CLASSES
    import bpy
    from bpy.props import EnumProperty, StringProperty

    class OM_OT_CharacterLibrary(bpy.types.Operator):
        bl_idname = 'octap_motion.character_library'
        bl_label = '从角色库加载'
        bl_options = {'REGISTER', 'UNDO'}
        bl_property = 'character_id'
        character_id: EnumProperty(items=_enum_items)
        library_path: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})
        manifest_id: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})

        def invoke(self, context, event):
            try:
                self.library_path = str(_root(context))
                self.manifest_id = library_identity(self.library_path)
                lookup = character_assets.cached_native_lookup(self.library_path)
                if not lookup['by_id']:
                    raise ValueError('当前资源库尚未登记角色，可手动导入角色')
                from . import library_sidebar
                library_sidebar.show_catalog(context, 'Characters')
                return {'FINISHED'}
            except Exception as exc:
                self.report({'ERROR'}, str(exc))
                return {'CANCELLED'}

        def execute(self, context):
            try:
                current = _root(context)
                if self.manifest_id and library_identity(current) != self.manifest_id:
                    raise ValueError('资源库已切换，请重新选择角色')
                result = load_character(context, self.character_id, root=current)
                context.scene.octap_motion.status = ('已选择 ' if result['reused'] else '已加载 ') + result['character']['title']
                return {'FINISHED'}
            except Exception as exc:
                self.report({'ERROR'}, str(exc))
                return {'CANCELLED'}

    class OM_OT_ResourceStatus(bpy.types.Operator):
        bl_idname = 'octap_motion.resource_status'
        bl_label = '素材库状态'
        bl_options = {'INTERNAL'}

        def invoke(self, context, event):
            return context.window_manager.invoke_popup(self, width=560)

        def draw(self, context):
            draw_status(self.layout, context)

        def execute(self, context):
            return {'FINISHED'}

    class OM_OT_ResourceSources(bpy.types.Operator):
        bl_idname = 'octap_motion.resource_sources'
        bl_label = '打开原始素材目录'
        bl_options = {'INTERNAL'}

        def execute(self, context):
            try:
                status = resource_status(context)
                if not status['sources_available']:
                    raise ValueError('原始素材目录不存在')
                return bpy.ops.wm.path_open(filepath=status['sources_directory'])
            except Exception as exc:
                self.report({'ERROR'}, str(exc))
                return {'CANCELLED'}

    _CLASSES = (OM_OT_CharacterLibrary, OM_OT_ResourceStatus, OM_OT_ResourceSources)
    for cls in _CLASSES:
        bpy.utils.register_class(cls)


def unregister():
    global _CLASSES
    import bpy
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
    _CLASSES = ()
    _enum_cache.clear()
    _json_cache.clear()
    character_assets.clear_cache()
