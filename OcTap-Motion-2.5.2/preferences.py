"""Global settings, explicit preference writes, and one-time scene migration."""
from pathlib import Path
import json
import os
import shutil
import time
from types import SimpleNamespace
from queue import Empty, SimpleQueue
from threading import Thread

import bpy
from bpy.props import BoolProperty, StringProperty, EnumProperty
from .storage import atomic_json, data_root, read_json, rebased_download, record_library_relocation, relocation_roots
from . import compute_devices

_restoring = False
_library_counts = {}
_startup_gpu_probe = None


def defaults():
    downloads = Path('Y:/下载')
    return {'library_path': str(data_root()/'assets'),
            'download_folder': str(downloads if downloads.is_dir() else Path.home() / 'Downloads'),
            'auto_receive': False, 'asset_writer': '', 'compatibility_glb': False,
            'migrated_scene_settings': False, 'thumbnail_character':'X_BOT', 'text_root': '', 'resource_root': '',
            'install_root': str(Path.home() / 'Documents/OcTap-AI'), 'video_gpu': 'AUTO'}


def settings(context=None):
    context = context or bpy.context
    addon = context.preferences.addons.get(__package__)
    if addon and isinstance(addon.preferences, OM_Preferences):
        return addon.preferences
    values = defaults()
    values.update(read_json(data_root() / 'settings.json', {}) or {})
    return SimpleNamespace(**values)


def persist(self, context):
    if _restoring:
        return
    values = read_json(data_root() / 'settings.json', {}) or {}
    for key in defaults():
        values[key] = getattr(self, key)
    atomic_json(data_root() / 'settings.json', values)



def text_path_changed(self, context):
    global _restoring
    if self.text_root.startswith('//'):
        _restoring = True
        try:
            self.text_root = bpy.path.abspath(self.text_root)
        finally:
            _restoring = False
    persist(self, context)
    from . import text_runtime
    text_runtime.refresh(bpy.path.abspath(self.text_root) if self.text_root else '')


def gpu_changed(self,context):
    if _restoring:return
    persist(self,context)
    from . import operators
    if getattr(context,'scene',None):operators._runtime_status(context)


def resource_management_changed(self, context):
    if self.resource_management_expanded:
        self.resource_setup_mode = 'EXISTING'


def sync_library_registration(context, destination=None):
    """Update only this add-on's in-memory library; settings JSON is durable."""
    context = context or bpy.context
    from .asset_library import native_root
    destination = native_root(destination or library_root(context))
    libraries = context.preferences.filepaths.asset_libraries
    from . import library_external
    # Compare local preference strings without probing disconnected drives.
    # A library called OcTap Motion is not sufficient proof of ownership.
    item = next((entry for entry in library_external.libraries(context)
                 if library_external.same_path(entry.path, destination)), None)
    if item is None:
        previous = next((entry for entry in libraries
                         if (entry.name == 'OcTap Motion' or entry.name.startswith('OcTap Motion.'))
                         and getattr(entry, 'enabled', True) and not getattr(entry, 'use_remote_url', False)
                         and (not entry.path or library_external.is_managed(entry.path))), None)
        if previous is None:
            item = libraries.new(name='OcTap Motion', directory=str(destination))
        else:
            item = previous
            item.path = str(destination)
    library_external.set_managed(destination)
    if item.name == 'OcTap Motion' or item.name.startswith('OcTap Motion.'):
        from .compat import configure_asset_library
        configure_asset_library(item)
    return item


def library_path_changed(self, context):
    global _restoring
    if _restoring:return
    path=data_root()/'settings.json'
    values=read_json(path,{}) or {}
    old=values.get('library_path')
    values.update({key:getattr(self,key) for key in defaults()})
    record_library_relocation(values,old,self.library_path,abspath=bpy.path.abspath)
    if self.download_folder!=values['download_folder']:
        _restoring=True
        try:self.download_folder=values['download_folder']
        finally:_restoring=False
    atomic_json(path,values)
    if context:
        sync_library_registration(context)
        from . import library_actions
        if hasattr(context.scene,'octap_motion'):
            library_actions.refresh(context)


def writer_binary(context=None):
    value = settings(context).asset_writer
    if value:
        path = Path(bpy.path.abspath(value))
        if not path.is_file():
            raise ValueError('生成资产的 Blender 程序不存在，请检查路径')
        return str(path)
    candidate = Path('C:/Program Files/Blender Foundation/Blender 4.5/blender.exe')
    return str(candidate) if candidate.is_file() else bpy.app.binary_path


def library_root(context=None):
    value=os.environ.get('OCTAP_MOTION_LIBRARY') or settings(context).library_path
    return Path(bpy.path.abspath(value)).expanduser().resolve()


def status_snapshot(context=None):
    """Small local state only: no model loading, subprocess, scan or network."""
    context = context or bpy.context
    destination = library_root(context)
    now = time.monotonic()
    cached = _library_counts.get(str(destination))
    if cached is None or now-cached[0] >= 2:
        index = read_json(destination/'.octap/index.json', {}) or {}
        records = index.get('assets', {})
        count = len(records) if isinstance(records, dict) else None
        _library_counts[str(destination)] = (now, count)
    else:
        count = cached[1]
    from .asset_library import native_root
    from . import library_external
    native = native_root(destination)
    registered = any(library_external.same_path(item.path, native)
                     for item in library_external.libraries(context))
    scene = getattr(context, 'scene', None)
    state = getattr(scene, 'octap_motion', None)
    try:
        runtime = json.loads(state.runtime_info) if state else {}
        if not isinstance(runtime, dict):runtime = {}
    except (TypeError, ValueError):
        runtime = {}
    checked = 'runtime_ready' in runtime
    return {'library_count': count, 'library_registered': registered,
            'body_ready': bool(runtime.get('runtime_ready') and runtime.get('weights_ready')) if checked else None,
            'hands_ready': bool(runtime.get('hands', {}).get('ready')) if checked else None,
            'smplx_ready': bool(runtime.get('models', {}).get('smplx', {}).get('present')) if checked else None,
            'weights_ready': bool(runtime.get('weights_ready')) if checked else None,
            'receiving': any(getattr(getattr(item, 'octap_motion', None), 'watch_active', False)
                             for item in bpy.data.scenes)}


def _ready_label(value):
    return '✓ 已就绪' if value else '未就绪' if value is not None else '未检查'


def _same_library_path(left, right):
    if not left or not right:return False
    try:return Path(bpy.path.abspath(left)).expanduser().resolve()==Path(bpy.path.abspath(right)).expanduser().resolve()
    except (OSError,TypeError,ValueError):return False


def migrate_scene(scene, context=None):
    global _restoring
    context = context or bpy.context
    prefs = settings(context)
    previous = read_json(data_root() / 'settings.json', {}) or {}
    # Global JSON survives factory preferences and version upgrades. Explicit RNA
    # values still win; suppress callbacks until the whole saved record is loaded.
    if isinstance(prefs, OM_Preferences):
        _restoring = True
        try:
            relocation=previous.get('library_relocation',{})
            if (isinstance(relocation, dict)
                    and _same_library_path(relocation.get('to'), previous.get('library_path'))
                    and any(_same_library_path(prefs.library_path, old) for old in relocation_roots(relocation))):
                rebased = rebased_download(prefs.download_folder, prefs.library_path, relocation['to'], abspath=bpy.path.abspath)
                prefs.library_path = relocation['to']
                if rebased is not None:
                    prefs.download_folder = rebased
            for key in defaults():
                if key in previous and not prefs.is_property_set(key):
                    setattr(prefs, key, previous[key])
        finally:
            _restoring = False
        if context:
            sync_library_registration(context)
    if prefs.migrated_scene_settings:
        return
    # The new preference wins. Only explicit old scene values are migrated.
    state = scene.octap_motion
    if 'download_folder' not in previous and state.is_property_set('download_folder') and state.download_folder:
        prefs.download_folder = state.download_folder
    prefs.migrated_scene_settings = True
    persist(prefs, context)


def register_asset_library(context=None):
    context = context or bpy.context
    base = library_root(context)
    from .asset_library import ensure_catalogs, native_root
    ensure_catalogs(root=base)
    destination = native_root(base)
    destination.mkdir(parents=True, exist_ok=True)
    preference_file = Path(bpy.utils.user_resource('CONFIG')) / 'userpref.blend'
    if preference_file.is_file():
        backup = data_root() / 'backups/preferences' / (time.strftime('%Y%m%d_%H%M%S') + '.blend')
        backup.parent.mkdir(parents=True, exist_ok=True)
        if not backup.exists():
            shutil.copy2(preference_file, backup)
    item = sync_library_registration(context, base)
    bpy.ops.wm.save_userpref()
    return item


def initialize_library(context=None):
    """Resolve only recorded root moves before any asset UI starts scanning."""
    global _startup_gpu_probe
    context = context or bpy.context
    if _startup_gpu_probe is None:
        _startup_gpu_probe = SimpleQueue()
        results = _startup_gpu_probe
        compute_devices.apply_probe([], '正在读取显卡', pending=True)
        _restore_video_gpu_choice(context)
        Thread(target=lambda: results.put(compute_devices.probe()), name='OcTap GPU inventory', daemon=True).start()
        bpy.app.timers.register(_finish_startup_gpu_probe, first_interval=.1, persistent=True)
    if getattr(context, 'scene', None) is not None:
        migrate_scene(context.scene, context)
    from . import text_runtime
    text_runtime.refresh(settings(context).text_root)
    return sync_library_registration(context)


def _restore_video_gpu_choice(context):
    global _restoring
    prefs = settings(context)
    if not isinstance(prefs, OM_Preferences):
        return
    # Blender stores the numeric enum value. Reapply the stable UUID whenever
    # the set of choices changes during startup.
    previous = _restoring
    _restoring = True
    try:
        prefs.video_gpu = compute_devices.selected()
    finally:
        _restoring = previous


def _finish_startup_gpu_probe():
    global _startup_gpu_probe
    try:
        inventory = _startup_gpu_probe.get_nowait()
    except Empty:
        return .1
    _startup_gpu_probe = None
    compute_devices.apply_probe(*inventory)
    _restore_video_gpu_choice(bpy.context)


class OM_OT_connect_resources(bpy.types.Operator):
    bl_idname = 'octap_motion.connect_resources'
    bl_label = '选择资源文件夹'
    bl_description = '选择已解压的整合包或资源子文件夹，自动连接其中的环境、模型和动作库'
    directory: StringProperty(subtype='DIR_PATH')
    filter_folder: BoolProperty(default=True, options={'HIDDEN'})

    def invoke(self, context, event):
        self.directory = settings(context).resource_root
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def execute(self, context):
        from contextlib import ExitStack
        from . import runtime, resource_setup, text_runtime, hand_runtime, operators
        prefs = settings(context)
        try:
            operators._require_task_slot(context)
            result = resource_setup.discover(bpy.path.abspath(self.directory), resource_setup.current_paths())
            selected = result['selected']
            if result['ambiguous']:
                names = '、'.join(resource_setup.LABELS[key] for key in result['ambiguous'])
                raise ValueError(names + '有多份，请直接选择需要使用的子文件夹')
            if not selected:
                raise ValueError('未找到完整资源，请选择整合包或资源子文件夹')
            if result['truncated']:
                raise ValueError('子文件夹过多，请直接选择整合包或资源子文件夹')
            # Block configuration changes while any process owns either runtime.
            with ExitStack() as stack:
                roots = {runtime.runtime_root(), hand_runtime.root(), Path(selected.get('runtime', runtime.runtime_root()))}
                if 'hands' in selected:roots.add(Path(selected['hands']))
                for root in sorted(roots):
                    stack.enter_context(runtime.exclusive_runtime('connect-resources', root=root))
                backup = data_root() / 'backups/settings' / time.strftime('%Y%m%d-%H%M%S')
                for name in ('settings.json', 'runtime-config.json'):
                    source = data_root() / name
                    if source.is_file():
                        backup.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(source, backup / name)
                config = read_json(data_root() / 'runtime-config.json', {}) or {}
                config['schema'] = 1
                if 'runtime' in selected:config['root'] = selected['runtime']
                if 'hands' in selected:config['hands_root'] = selected['hands']
                if 'smplx' in selected:config.setdefault('model_paths', {})['smplx'] = selected['smplx']
                atomic_json(data_root() / 'runtime-config.json', config)
                if 'library' in selected:prefs.library_path = selected['library']
                if 'text' in selected:prefs.text_root = selected['text']
                prefs.resource_root = result['root']
                persist(prefs, context)
                if 'runtime' in selected:
                    from .offline_install import connect_starters
                    connect_starters(Path(selected['runtime']))
            operators._runtime_status(context)
            text_runtime.refresh(prefs.text_root)
            prefs.resource_message = '已连接：' + '、'.join(resource_setup.LABELS[key] for key in selected)
            self.report({'INFO'}, prefs.resource_message)
            return {'FINISHED'}
        except (OSError, ValueError, RuntimeError) as exc:
            prefs.resource_message = str(exc)
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}


class OM_OT_RemovePlugin(bpy.types.Operator):
    bl_idname='octap_motion.remove_plugin'
    bl_label='Remove'
    bl_description='移除当前 Blender 中的插件；独立模型、动作库和工程保留'

    @classmethod
    def poll(cls,context):
        from . import jobs
        return not any(task.get('lane') in {'foreground','library','watch'} for task in jobs._running.values())

    def invoke(self,context,event):
        return context.window_manager.invoke_props_dialog(self,width=340)

    def draw(self,context):
        self.layout.label(text='移除当前 Blender 中的 OcTap Motion？',icon='QUESTION')
        self.layout.label(text='独立模型、动作库、工程和设置文件会保留。')

    def execute(self,context):
        if not self.poll(context):
            self.report({'ERROR'},'请先停止正在运行的任务');return {'CANCELLED'}
        parts=__package__.split('.')
        if len(parts)!=3 or parts[0]!='bl_ext' or parts[2]!='octap_motion2imgvid':
            bpy.ops.preferences.addon_show(module=__package__)
            self.report({'INFO'},'请在 Blender 插件管理中移除');return {'FINISHED'}
        repository=next((repo for repo in context.preferences.extensions.repos if repo.module==parts[1]),None)
        if not repository:
            self.report({'ERROR'},'未找到插件所属仓库');return {'CANCELLED'}
        # Return before Blender unregisters this operator's class.
        directory=repository.directory;package=parts[2]
        def remove():
            bpy.ops.extensions.package_uninstall('EXEC_DEFAULT',repo_directory=directory,pkg_id=package)
            return None
        bpy.app.timers.register(remove,first_interval=.1)
        return {'FINISHED'}


class OM_Preferences(bpy.types.AddonPreferences):
    bl_idname = __package__
    text_root: StringProperty(name='文字环境目录', subtype='DIR_PATH', update=text_path_changed)
    resource_root: StringProperty(name='资源文件夹', subtype='DIR_PATH', update=persist)
    install_root: StringProperty(name='安装目录', subtype='DIR_PATH', default=defaults()['install_root'], update=persist,
        description='新组件的总目录；已连接的环境和模型保留原位置')
    resource_message: StringProperty(options={'SKIP_SAVE'})
    video_gpu: EnumProperty(name='视频计算显卡', items=compute_devices.items, update=gpu_changed)
    advanced_expanded: BoolProperty(name='高级设置', default=False, options={'SKIP_SAVE'})
    account_expanded: BoolProperty(name='授权与设备',default=True,options={'SKIP_SAVE'})
    resource_directory_expanded: BoolProperty(name='资源目录',default=True,options={'SKIP_SAVE'})
    resource_manual_feature: StringProperty(options={'SKIP_SAVE'})
    library_expanded: BoolProperty(name='动作库管理', default=False, options={'SKIP_SAVE'})
    mixamo_expanded: BoolProperty(name='Mixamo 下载接收', default=False, options={'SKIP_SAVE'})
    resource_management_expanded: BoolProperty(name='资源管理', default=True, options={'SKIP_SAVE'})
    resource_setup_mode: EnumProperty(name='资源设置', items=[
        ('INSTALL', '安装资源', '从配套离线包安装到指定位置'),
        ('EXISTING', '已有资源', '使用已经解压或安装的资源文件夹')], default='INSTALL', options={'SKIP_SAVE'})
    resource_locations_expanded: BoolProperty(name='资源位置', default=False, options={'SKIP_SAVE'})
    thumbnail_character: EnumProperty(name='缩略图角色',items=[('X_BOT','X Bot',''),('Y_BOT','Y Bot',''),
        ('CURRENT','当前角色','新保存时使用当前模型'),('MANNEQUIN','简易人偶','')],default='X_BOT',update=persist)
    library_path: StringProperty(name='资产根目录', subtype='DIR_PATH', default=defaults()['library_path'], update=library_path_changed)
    download_folder: StringProperty(name='接收目录', subtype='DIR_PATH', default=defaults()['download_folder'], update=persist)
    auto_receive: BoolProperty(name='启动 Blender 时自动接收', default=False, update=persist,
        description='启动或打开工程后接收目录中的新动作；已有文件需手动扫描')
    compatibility_glb: BoolProperty(name='兼容 GLB', default=False, update=persist,
        description='额外生成旧版兼容 GLB；普通视频动作无需开启')
    asset_writer: StringProperty(name='生成资产的 Blender 程序', subtype='FILE_PATH', update=persist,
        description='留空优先使用本机 Blender 4.5，未安装时使用当前版本；不影响当前场景')
    migrated_scene_settings: BoolProperty(default=False, options={'HIDDEN'})
    library_maintenance_expanded: BoolProperty(name='维护', default=False, options={'SKIP_SAVE'})
    offline_expanded: BoolProperty(name='离线导入', default=False, options={'SKIP_SAVE'})
    diagnostics_expanded: BoolProperty(name='高级诊断', default=False, options={'SKIP_SAVE'})
    asset_compatibility_expanded: BoolProperty(name='资产兼容性（高级）', default=False, options={'SKIP_SAVE'})
    plugin_management_expanded: BoolProperty(name='插件管理', default=False, options={'SKIP_SAVE'})

    def draw(self, context):
        draw_settings(self.layout, context, self)


def draw_settings(layout, context, self):
    from .ui import button, file_button, fold
    from . import license_ui, licensing
    account = layout.box()
    if fold(account,self,'account_expanded') or not licensing.is_authorized():
        license_ui.draw_preferences(account, context)
    layout.operator('octap_motion.export_job_log', text='导出诊断日志', icon='EXPORT')
    if not licensing.is_authorized():
        return
    status = status_snapshot(context)
    from . import text_runtime, text_generation, runtime
    text_status = text_runtime.snapshot()
    from . import offline_ui
    from . import agent_connection
    agent_connection.draw(layout, context)
    offline_ui.draw(layout, context, self)
    state = getattr(context.scene, 'octap_motion', None)
    box = layout.box()
    from .workflow_tools import draw_batch
    if fold(box, self, 'library_expanded'):
        row=box.row(align=True)
        file_button(row, '导入文件', 'LIBRARY')
        row.operator('octap_motion.bulk_folder',text='批量导入文件夹…')
        button(row, '回收站', 'TRASH_BROWSER')
        box.prop(self,'thumbnail_character')
        draw_batch(box,context,'bulk')
    box = layout.box()
    if fold(box, self, 'advanced_expanded'):
        device=box.column();device.enabled=not bool(state and state.busy)
        device.prop(self,'video_gpu')
        if fold(box, self, 'resource_locations_expanded'):
            box.prop(self, 'library_path', text='动作库')
            box.prop(self, 'text_root', text='文字生成')
            from . import hand_runtime
            box.label(text='视频：'+str(runtime.runtime_root()))
            box.label(text='手指：'+str(hand_runtime.root()))
            box.operator('octap_motion.connect_resources',text='选择已有资源文件夹…',icon='FILE_FOLDER')
            row=box.row(align=True)
            button(row, '打开动作库', 'OPEN_LIBRARY', 'FILE_FOLDER')
            row.operator('octap_motion.resource_status',text='详情',icon='INFO')
        if fold(box, self, 'library_maintenance_expanded'):
            row=box.row(align=True)
            row.operator('octap_motion.rebuild_previews',text='备份并重建缩略图')
            button(row, '重建索引', 'REBUILD_INDEX')
            row=box.row(align=True)
            button(row, '恢复最近删除', 'RESTORE_LAST'); button(row, '迁移旧库', 'MIGRATE_LIBRARY')
            row=box.row(align=True)
            button(row, '重试待处理', 'RETRY_LIBRARY'); button(row, '暂停入库', 'CANCEL_LIBRARY')
            draw_batch(box,context,'thumbnail')
            button(box, '刷新动作库连接', 'REGISTER_LIBRARY', 'LINKED')
        if fold(box, self, 'diagnostics_expanded'):
            row = box.row(align=True)
            button(row, '检查视频 / 手指', 'CHECK_RUNTIME', 'CHECKMARK')
            text_generation.button(row, '检查文字', 'CHECK', 'FILE_REFRESH')
            from . import prerequisites
            prerequisites.draw(box, context, expanded=True)
            button(box, '联网补齐缺少组件', 'SETUP')
            row=box.row(align=True)
            file_button(row, '导入模型文件', 'MODEL')
            file_button(row, '导入 AI 模型包', 'OFFLINE')
            button(box, '获取人体模型', 'SMPLX_URL')
            row = box.row(align=True)
            button(row, '数据目录', 'OPEN_DATA', 'FILE_FOLDER')
            button(row, '任务日志', 'OPEN_LOG', 'TEXT')
            button(row, '清理缓存', 'CLEAN_CACHE')
            button(box, '兼容性自检', 'SELF_CHECK', 'CHECKMARK')
            if fold(box, self, 'asset_compatibility_expanded'):
                box.prop(self, 'asset_writer')
                box.prop(self,'compatibility_glb')
                if self.compatibility_glb and context.scene:
                    box.prop(context.scene.octap_motion,'video_reference',text='参考 FBX')
    if fold(layout,self,'plugin_management_expanded'):
        layout.operator('preferences.addon_show',text='Blender 插件管理').module=__package__
        row=layout.row();row.enabled=OM_OT_RemovePlugin.poll(context)
        row.operator('octap_motion.remove_plugin',text='Remove',icon='CANCEL')


def register():
    from . import offline_ui
    for cls in offline_ui.CLASSES:bpy.utils.register_class(cls)
    bpy.utils.register_class(OM_OT_connect_resources)
    bpy.utils.register_class(OM_OT_RemovePlugin)
    bpy.utils.register_class(OM_Preferences)


def unregister():
    global _startup_gpu_probe
    if bpy.app.timers.is_registered(_finish_startup_gpu_probe):
        bpy.app.timers.unregister(_finish_startup_gpu_probe)
    _startup_gpu_probe = None
    _library_counts.clear()
    from . import library_external
    library_external.set_managed('')
    bpy.utils.unregister_class(OM_Preferences)
    bpy.utils.unregister_class(OM_OT_connect_resources)
    bpy.utils.unregister_class(OM_OT_RemovePlugin)
    from . import offline_ui
    for cls in reversed(offline_ui.CLASSES):bpy.utils.unregister_class(cls)
