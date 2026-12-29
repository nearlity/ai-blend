"""Independent offline 07-12 installer. Workers never access Blender or prefs.

Integration: include CLASSES, call register() / unregister() from addon lifecycle.
Only optional_bundle.install owns/removes staging; published/existing roots stay.
"""
import os
from pathlib import Path
import re
import shutil
import threading
import zipfile

import bpy
from bpy.props import StringProperty
from .runtime import data_paths, optional_bundle, optional_engines, paint_runtime, hunyuan_prepare

ORDER = ('paint21', 'pixal', 'encoder', 'hi3d', 'trellis2', 'flux')
LABELS = {'paint21': '07 Paint 2.1', 'pixal': '08 Pixal3D',
          'encoder': '09 TRELLIS.2 encoder', 'hi3d': '10 Hi3D',
          'trellis2': '11 TRELLIS.2', 'flux': '12 贴图增强'}
# Published archive receipts, decimal bytes; display only, never a space budget.
SIZES = {'paint21': (11485067064, 11498923610), 'pixal': (52533426948, 56728242408),
         'encoder': (708816618, 708835814), 'hi3d': (14183063331, 17166920980),
         'trellis2': (20147937762, 24341922717), 'flux': (22517000514, 26722827579)}
DEPENDENCIES = {'paint21': '依赖 05 Hunyuan 已安装环境',
                'pixal': '独立环境；生成无需 09，已有模型上色需 09',
                'encoder': '依赖 08 Pixal3D；仅已有模型上色需要',
                'hi3d': '独立环境；重绘另需所选 Paint 资源',
                'trellis2': '独立环境与模型；无需安装 Pixal3D',
                'flux': '独立环境与模型；先绘制贴图，再增强'}
CATALOGS = {'paint21': ('paint21_catalog.json', 'files'),
            'pixal': ('pixal_generate_catalog.json', 'files'),
            'encoder': ('pixal_texture_catalog.json', 'encoder'),
            'hi3d': ('hi3d_catalog.json', 'files'),
            'trellis2': ('trellis2_catalog.json', 'files'),
            'flux': ('flux_diffusers_catalog.json', 'files')}


def pinned_files(feature):
    """Map linked-runtime catalogs to the self-contained release layout."""
    catalog, section = CATALOGS[feature]
    entries = paint_runtime.mesh_asset.json_file(Path(paint_runtime.__file__).with_name(catalog))[section]
    roots = {
        'trellis2': dict(source='source', models='models/trellis2', texture='models/trellis2',
                         sparse='models/sparse', pixal='.'),
        'flux': dict(model='models/flux', marigold='models/marigold'),
    }.get(feature)
    return {(Path(roots[item['root']])/item['path']).as_posix() if roots else item['path']:
            dict(size=item['size'], sha256=item['sha256']) for item in entries}
STATE = {}
_statuses = {}
_job = None
_enabled = True
MAX_DIRS, MAX_ENTRIES, MAX_ZIPS, MAX_DEPTH = 64, 2048, 32, 2


def scan(folder, cancel=lambda: False, allow_empty=False):
    """Bounded metadata-only scan, including numbered download subdirectories."""
    root = optional_bundle.no_links(folder)
    if not root.is_dir():
        raise ValueError('请选择离线资源文件夹')
    pending = [(root, 0)]
    found = {}
    entries = zips = 0
    for directory, depth in pending:
        with os.scandir(directory) as children:
            for child in children:
                if cancel():
                    raise InterruptedError('已取消新增引擎安装')
                entries += 1
                if entries > MAX_ENTRIES:
                    raise ValueError('扫描范围过大，请直接选择 07-12 资源文件夹')
                # Old releases are not inspected or handled by this installer.
                if re.match(r'^0[1-6](?:[_ .-]|$)', child.name):
                    continue
                path = Path(child.path)
                if child.is_symlink() or getattr(child.stat(follow_symlinks=False), 'st_file_attributes', 0) & 0x400:
                    continue
                if child.is_dir(follow_symlinks=False):
                    if child.name.lower() in {'venv','models','source','sources','python','env','env_hy','env_hi3d','env_klein','logs','cache','output'}:continue
                    if depth < MAX_DEPTH:
                        if len(pending) >= MAX_DIRS:
                            raise ValueError('目录过多，请直接选择 07-12 资源文件夹')
                        pending.append((path, depth + 1))
                    continue
                if path.suffix.lower() != '.zip':
                    continue
                zips += 1
                if zips > MAX_ZIPS:
                    raise ValueError('ZIP 过多，请只保留本次要安装的新增资源')
                optional_bundle.no_links(path)
                with zipfile.ZipFile(path) as archive:
                    if optional_bundle.MANIFEST not in archive.namelist():
                        continue
                info = optional_bundle.inspect_bundle(path)
                feature = info['feature']
                if feature in found:
                    raise ValueError(LABELS[feature] + ' 有多个安装包，请只保留一个版本')
                for name, spec in pinned_files(feature).items():
                    if info['files'].get(name) != spec:
                        raise ValueError(LABELS[feature] + ' 与当前插件资源清单不匹配：' + name)
                checksum = optional_bundle.no_links(Path(str(path) + '.sha256'))
                with checksum.open('r', encoding='utf-8-sig') as stream:
                    text = stream.read(4097).strip()
                match = re.fullmatch(r'([0-9a-fA-F]{64})(?:\s+\*?([^\r\n]+))?', text)
                if len(text) > 4096 or not match or (match[2] and match[2] != path.name):
                    raise ValueError('SHA256 文件无效：' + checksum.name)
                found[feature] = dict(path=str(path), sha256=match[1].lower(),
                    archive_bytes=path.stat().st_size, payload_bytes=sum(s['size'] for s in info['files'].values()),
                    required_bytes=info['required_bytes'])
    if not found and not allow_empty:
        raise ValueError('未找到 07-12 离线包；请选择含 ZIP 和 .sha256 的文件夹')
    return found


def verify_root(feature, root, *, full=False, cancel=lambda: False):
    """Pinned resource validation only. Never import or launch supplied Python."""
    if not root:
        raise ValueError(LABELS[feature] + ' 未连接')
    root = optional_bundle.no_links(root)
    if not root.is_dir():
        raise ValueError('资源目录不存在：' + str(root))
    if feature in ('trellis2', 'flux'):
        from .runtime import trellis2_prepare, flux_runtime
        if feature == 'trellis2':
            trellis2_prepare.verify_runtime(root, full=full, cancel=cancel)
        else:
            flux_runtime.verify(root, full=full, cancel=cancel)
        return str(root)
    field = optional_bundle.FEATURES[feature][1]
    for marker in optional_engines.MARKERS[field]:
        path = optional_bundle.no_links(root / marker)
        valid = path.is_dir() if marker == 'source/hy3dpaint' else path.is_file()
        if not valid:
            raise ValueError('资源不完整：' + str(path))
    catalog, section = CATALOGS[feature]
    paint_runtime.verify(root, full=full, cancel=cancel, catalog_name=catalog, section=section)
    return str(root)


def refresh(prefs):
    """Explicit metadata refresh, never filesystem work in drawing."""
    for feature in ORDER:
        raw = getattr(prefs, optional_bundle.FEATURES[feature][1], '')
        status = '可选 · 未连接'
        if raw:
            try:
                verify_root(feature, bpy.path.abspath(raw))
                status = '已连接 · 执行时检查'
            except (OSError, ValueError) as exc:
                status = '需检查 · ' + str(exc)
        _statuses[feature] = (raw, status)


def status_rows(prefs):
    result = []
    for feature in ORDER:
        raw = getattr(prefs, optional_bundle.FEATURES[feature][1], '')
        saved, status = _statuses.get(feature, (None, ''))
        if saved != raw:
            status = '已连接 · 待检查' if raw else '可选 · 未连接'
        download, payload = SIZES[feature]
        result.append(dict(key=feature, label=LABELS[feature], status=status,
            download_bytes=download, payload_bytes=payload,
            sizes=('下载 %.2f GB · ' % (download / 1e9) if download else '') + '展开 %.2f GB' % (payload / 1e9),
            dependency=DEPENDENCIES[feature]))
    return result


def _work(job, folder, parent, roots, hunyuan):
    cancel = job['cancel'].is_set

    def update(**values):
        with job['lock']:
            job['view'].update(values)

    try:
        bundles = scan(folder, cancel)
        entries = []
        # Preflight the entire plan before publishing any new directory.
        if 'paint21' in bundles:
            optional_bundle.no_links(hunyuan)
            if not hunyuan_prepare.metadata_status(hunyuan)['depth']['installed']:
                raise ValueError('07 Paint 2.1 需要已安装的 05 Hunyuan；请先安装或连接 05')
        for feature in ORDER:
            if feature not in bundles:
                continue
            if cancel():
                raise InterruptedError('已取消新增引擎安装')
            incoming = optional_bundle.inspect_bundle(bundles[feature]['path'])
            target = optional_bundle.install_target(feature, roots[feature], parent, incoming,
                                                     bundles[feature]['sha256'])
            reuse = target.exists()
            if reuse:
                verify_root(feature, target, cancel=cancel)
            if feature == 'encoder' and not any(e['feature'] == 'pixal' for e in entries):
                pixal = roots['pixal'] or parent / optional_bundle.FEATURES['pixal'][0]
                pixal = verify_root('pixal', pixal, cancel=cancel)
                entries.append(dict(feature='pixal', root=pixal, reuse=True))
            entries.append(dict(feature=feature, root=str(target), reuse=reuse))
        new = [bundles[e['feature']] for e in entries if not e['reuse']]
        required = sum(info['required_bytes'] for info in new)
        total_bytes = sum(info['archive_bytes'] + info['payload_bytes'] for info in new)
        update(required_bytes=required, total_bytes=total_bytes, completed_bytes=0,
               detail='检查新增资源空间', fraction=0.)
        # Every new target is under parent; configured/existing roots are reuse-only.
        if required:
            free = shutil.disk_usage(parent).free
            if free < required:
                raise OSError('新增资源空间不足：需要约 %.2f GB，剩余 %.2f GB' % (required / 1e9, free / 1e9))
        for entry in entries:
            if entry['reuse']:
                update(detail='校验并复用 ' + LABELS[entry['feature']])
                verify_root(entry['feature'], entry['root'], full=True, cancel=cancel)
        completed_bytes = 0
        for entry in entries:
            if cancel():
                raise InterruptedError('已取消新增引擎安装；已完成目录保留，可再次选择文件夹复用')
            feature = entry['feature']
            if not entry['reuse']:
                info = bundles[feature]
                def progress(name, completed, total):
                    update(detail=LABELS[feature] + ' · 校验并解压')
                def byte_progress(phase, completed, total):
                    done = completed_bytes + completed + (info['archive_bytes'] if phase == 'extract' else 0)
                    done = min(done, total_bytes)
                    update(detail=LABELS[feature] + (' · 整包 SHA256' if phase == 'sha256' else ' · 校验并解压'),
                           completed_bytes=done, fraction=done / max(1, total_bytes))
                result = optional_bundle.install(info['path'], entry['root'], expected_sha256=info['sha256'],
                                                 cancel=cancel, progress=progress, byte_progress=byte_progress)
                if result['feature'] != feature or Path(result['target']) != Path(entry['root']):
                    raise ValueError('安装结果与所选资源不一致')
                # The archive inventory was matched to pinned hashes before extraction;
                # install already streamed every byte. Do not hash multi-GB weights twice.
                verify_root(feature, entry['root'], cancel=cancel)
                completed_bytes += info['archive_bytes'] + info['payload_bytes']
        if cancel():
            raise InterruptedError('已取消新增引擎安装；已完成目录保留')
        update(status='READY', entries=entries, fraction=1., detail='新增引擎已校验，正在连接')
    except InterruptedError as exc:
        update(status='CANCELLED', detail=str(exc))
    except Exception as exc:
        update(status='FAILED', detail=str(exc))


def running():
    return _job is not None


def begin(prefs, folder):
    """Main thread only: snapshot paths, reserve the shared idle lock, start worker."""
    global _job
    from . import settings_page, ai_ops
    settings_page.require_idle()
    data_paths.require_available()
    if not _enabled or running():
        raise ValueError('新增引擎安装正在结束，请稍后再试')
    raw_parent = prefs.ai_install_location.strip()
    if not raw_parent:
        raise ValueError('请先选择新资源保存位置')
    parent = optional_bundle.no_links(bpy.path.abspath(raw_parent))
    if not parent.is_dir():
        raise ValueError('保存位置不存在，请先选择已有的本地非同步文件夹')
    code_root=Path(__file__).resolve().parent
    if code_root.name=='image_scene_builder' and code_root.parent.name=='src':
        code_root=code_root.parent.parent
    if (parent.is_relative_to(code_root)
            or any(part.lower() == 'dropbox' or part.lower().startswith('onedrive') for part in parent.parts)):
        raise ValueError('新资源请保存在项目和同步目录之外')
    fields = [field for _, field in optional_bundle.FEATURES.values()]
    before = {field: getattr(prefs, field) for field in fields +
              ['ai_install_location', 'hunyuan_runtime_root', 'runtime_root']}
    roots = {feature: bpy.path.abspath(before[field]) if before[field] else ''
             for feature, (_, field) in optional_bundle.FEATURES.items()}
    view = dict(status='RUNNING', detail='扫描 07-12 离线包', fraction=0., entries=[])
    job = dict(cancel=threading.Event(), lock=threading.Lock(), view=view, before=before)
    job['thread'] = threading.Thread(target=_work,
        args=(job, bpy.path.abspath(folder), parent, roots, ai_ops.effective_hunyuan_root(prefs)),
        name='ISB-optional-install', daemon=True)
    _job = job
    STATE.clear(); STATE.update(view)
    data_paths.INSTALLING = True
    try:
        job['thread'].start()
        if not bpy.app.timers.is_registered(tick):
            bpy.app.timers.register(tick, first_interval=.1, persistent=True)
    except Exception:
        unregister()
        register()
        raise


def cancel():
    if _job:
        _job['cancel'].set()
        STATE.update(status='CANCELLING', detail='正在取消；仅清理本次未完成的临时目录')


def tick():
    """Main timer is the only preference writer, including concurrent-edit checks."""
    global _job
    job = _job
    if job is None:
        return None
    alive = job['thread'].is_alive()
    with job['lock']:
        view = dict(job['view'])
    if alive:
        if not job['cancel'].is_set():
            STATE.update(view)
    else:
        if job['thread'].ident is not None:
            job['thread'].join()
        STATE.update(view)
        try:
            if _enabled and view['status'] == 'READY' and not job['cancel'].is_set():
                from . import ai_jobs
                prefs = ai_jobs.preferences()
                if any(getattr(prefs, field) != value for field, value in job['before'].items()):
                    raise ValueError('安装期间资源设置已改变，未覆盖；已完成目录保留')
                for entry in view['entries']:
                    verify_root(entry['feature'], entry['root'])
                changed = {}
                try:
                    for entry in view['entries']:
                        field = optional_bundle.FEATURES[entry['feature']][1]
                        # Preserve even the spelling of a usable configured preference.
                        if not job['before'][field]:
                            changed[field] = getattr(prefs, field)
                            setattr(prefs, field, entry['root'])
                    if changed and bpy.ops.wm.save_userpref() != {'FINISHED'}:
                        raise RuntimeError('无法保存资源设置')
                except Exception:
                    for field, value in changed.items():
                        setattr(prefs, field, value)
                    raise
                refresh(prefs)
                STATE.update(detail='新增引擎已连接；未改动 02-06，运行依赖在使用时检查')
            elif job['cancel'].is_set():
                STATE.update(status='CANCELLED', detail='已取消；已有及已完成目录保留，可重新选择文件夹复用')
        except Exception as exc:
            STATE.update(status='FAILED', detail=str(exc))
        finally:
            _job = None
            data_paths.INSTALLING = False
    if _enabled:
        for window in bpy.context.window_manager.windows:
            for area in window.screen.areas:
                if area.type == 'VIEW_3D':
                    area.tag_redraw()
    return .1 if _job else None


def register():
    global _enabled
    _enabled = True


def unregister():
    """Cancel without touching unregistered RNA; a slow IO worker retains the lock."""
    global _enabled
    _enabled = False
    cancel()
    if _job:
        if _job['thread'].ident is not None:
            _job['thread'].join(timeout=.2)
        tick()
    if not _job and bpy.app.timers.is_registered(tick):
        bpy.app.timers.unregister(tick)
    elif _job:
        data_paths.INSTALLING = True
        if not bpy.app.timers.is_registered(tick):
            bpy.app.timers.register(tick, first_interval=.1, persistent=True)
    _statuses.clear()


class ISB_OT_install_optional_resources(bpy.types.Operator):
    bl_idname = 'isb.install_optional_resources'
    bl_label = '安装新增引擎 (07–12)'
    bl_description = '选择可信发布的离线 ZIP 和 SHA256 文件夹；按 07-12 顺序安装，不联网'
    directory: StringProperty(subtype='DIR_PATH')

    def invoke(self, context, event):
        from . import settings_page
        try:
            settings_page.require_idle()
            data_paths.require_available()
        except ValueError as exc:
            self.report({'ERROR'}, str(exc)); return {'CANCELLED'}
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def execute(self, context):
        from . import ai_jobs
        try:
            begin(ai_jobs.preferences(), self.directory)
        except (OSError, ValueError, RuntimeError) as exc:
            self.report({'ERROR'}, str(exc)); return {'CANCELLED'}
        return {'FINISHED'}


class ISB_OT_cancel_optional_resources(bpy.types.Operator):
    bl_idname = 'isb.cancel_optional_resources'
    bl_label = '取消新增引擎安装'

    def execute(self, context):
        cancel()
        return {'FINISHED'}


CLASSES = (ISB_OT_install_optional_resources, ISB_OT_cancel_optional_resources)
