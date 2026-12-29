"""One folder selection starts one durable, cancellable offline installation."""
from pathlib import Path
import textwrap
import time
import bpy
from bpy.props import BoolProperty, StringProperty
from . import jobs, offline_install, offline_packages, text_runtime, prerequisites, resource_manager
from .storage import data_root, read_json, atomic_json

_cache = (0, {})


def _repair_result(latest):
    reference = read_json(data_root() / 'offline/repair-latest.json', {}) or {}
    job_id = reference.get('job_id', '')
    if not job_id or Path(job_id).name != job_id or reference.get('session') != latest.get('session'):
        return {}
    result = read_json(data_root() / 'jobs' / job_id / 'result.json', {}) or {}
    return dict(result, job_id=job_id) if result else {}


def snapshot(refresh=False):
    global _cache
    if refresh or time.monotonic() - _cache[0] > 2:
        latest = read_json(data_root() / 'offline/latest.json', {}) or {}
        session = read_json(latest.get('session', ''), {}) or {}
        _cache = time.monotonic(), dict(paths=offline_install.current_paths(), session=session, latest=latest, repair=_repair_result(latest),
                                        runtime=offline_install.runtime.status(), checks=read_json(data_root()/'offline/checks.json',{}) or {})
    return _cache[1]


def start_repair(context):
    from . import __version__, operators
    operators._require_task_slot(context)
    current = snapshot(True)
    session = current['session']
    folder = jobs.new_job('offline_repair', dict(plugin_version=__version__, install_session={
        'source': session.get('source'), 'root': session.get('root'), 'components': list(session.get('components', {})),
    }))
    scene, window, area = context.scene, context.window, context.area

    def done(result, _folder):
        snapshot(True)
        if not window or window not in bpy.context.window_manager.windows[:] or window.scene != scene:
            return
        with bpy.context.temp_override(window=window, area=area if area in window.screen.areas[:] else None):
            operators._runtime_status(bpy.context)
            if result.get('state') == 'failed' or any(row['state'] == 'failed' for row in result.get('checks', ())):
                bpy.ops.octap_motion.resource_check_details('INVOKE_DEFAULT')

    operators._launch(context, folder, [text_runtime.python_executable(), '-I', '-B',
                      Path(__file__).with_name('offline_repair.py'), '--job', folder / 'job.json'], done)
    atomic_json(data_root() / 'offline/repair-latest.json', dict(job_id=folder.name, session=current['latest'].get('session')))
    context.scene.octap_motion.status = '正在检测本机资源…'
    snapshot(True)


def finished(result, folder):
    from . import preferences, operators, library_actions
    job=read_json(folder/'job.json',{}) or {}
    session=read_json(job.get('session',''),{}) or {}
    if session and session.get('state') not in ('complete','failed','cancelled'):
        session.update(state='cancelled' if result.get('state')=='cancelled' else 'failed',
                       error=result.get('message') or '安装进程异常退出，请查看任务日志',updated=time.time())
        atomic_json(job['session'],session)
    # The worker commits each successful component; a later failure must not undo it.
    value = read_json(data_root() / 'settings.json', {}) or {}
    prefs = preferences.settings()
    previous_library=prefs.library_path
    preferences._restoring = True
    try:
        for name in ('text_root', 'library_path'):
            if name in value:
                setattr(prefs, name, value[name])
        if previous_library!=prefs.library_path:
            from .storage import rebased_download
            downloads=rebased_download(prefs.download_folder,previous_library,prefs.library_path,abspath=bpy.path.abspath)
            if downloads is not None:prefs.download_folder=downloads
    finally:
        preferences._restoring = False
    preferences.initialize_library()
    library=session.get('components',{}).get('library',{})
    if previous_library!=prefs.library_path or library.get('manifest_sha256'):
        for scene in bpy.data.scenes:
            if hasattr(scene,'octap_motion'):
                with bpy.context.temp_override(scene=scene):
                    library_actions.refresh(bpy.context)
        library_actions.refresh_asset_browsers('OcTap Motion')
    operators._runtime_status(bpy.context)
    text_runtime.refresh(prefs.text_root)
    snapshot(True)


class OM_OT_OfflineInstall(bpy.types.Operator):
    bl_idname = 'octap_motion.offline_install'
    bl_label = '选择资源包自动安装'
    bl_description = '选择基础包、06 起的增量 ZIP 或它们所在的文件夹，已有资源会复用'
    filepath: StringProperty(subtype='FILE_PATH')
    filter_glob: StringProperty(default='*.zip', options={'HIDDEN'})
    directory: StringProperty(subtype='DIR_PATH')
    filter_folder: BoolProperty(default=True, options={'HIDDEN'})
    retry: BoolProperty(default=False, options={'HIDDEN'})
    feature: StringProperty(options={'HIDDEN'})

    def invoke(self, context, event):
        if self.retry:
            return self.execute(context)
        latest = snapshot().get('session', {})
        self.directory = latest.get('source', '')
        if Path(self.directory).is_file():self.directory=str(Path(self.directory).parent)
        self.filepath=''
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def execute(self, context):
        from . import __version__, preferences, operators
        try:
            operators._require_task_slot(context)
            prefs = preferences.settings(context)
            previous = snapshot(True)
            source = previous['session'].get('source', '') if self.retry else bpy.path.abspath(
                self.filepath if self.filepath and Path(self.filepath).suffix.lower()=='.zip' else self.directory)
            root = bpy.path.abspath(resource_manager.destination(prefs,previous['paths']))
            if not root or not source:
                raise ValueError('请选择安装目录和离线包文件夹')
            root = offline_packages.no_links(root)
            # A second Blender process may own a live installer. Don't
            # replace its session with a retry while its OS lock is held.
            with offline_install.runtime.exclusive_runtime('offline-ui',root=data_root()/'offline-lock'):
                pass
            folder = jobs.new_job('offline_install', {})
            # Each retry has a fresh receipt; installed components are reused from disk.
            session = data_root() / 'offline/sessions' / (folder.name + '.json')
            job = read_json(folder / 'job.json', {}) or {}
            job.update(install_root=str(root), source=source, session=str(session), plugin_version=__version__)
            features=previous['session'].get('features',[]) if self.retry else [self.feature] if self.feature else []
            prior=previous.get('session') or {}
            if prior.get('state') in {'failed','cancelled','running','starting'}:
                # Pre-ticket versions used the initial job ID as their stage.
                # Keep that hint across a failed source scan or a locked recheck.
                origin=prior.get('previous_install')
                if not isinstance(origin,dict) or origin.get('root')!=prior.get('root'):
                    origin=prior
                job['previous_install']={'root':origin.get('root'),'job_id':origin.get('job_id')}
            job['features']=features
            atomic_json(folder / 'job.json', job)
            atomic_json(session, dict(root=str(root), source=source, state='starting', job_id=folder.name,
                                     message='正在识别资源', components={}, features=features,
                                     previous_install=job.get('previous_install')))
            atomic_json(data_root() / 'offline/latest.json', dict(session=str(session)))
            jobs.launch(folder, [text_runtime.python_executable(), '-I', '-B',
                        Path(__file__).with_name('offline_install.py'), '--job', folder / 'job.json'], finished)
            prefs.resource_message=''
            state = context.scene.octap_motion
            state.job_id = folder.name; state.job_kind = 'offline_install'; state.busy = True
            state.progress = 0; state.job_progress_known=False;state.job_elapsed=0;state.status = '正在识别离线包'
            snapshot(True)
            return {'FINISHED'}
        except (OSError, ValueError, RuntimeError) as exc:
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}


class OM_OT_ResourceDirectory(bpy.types.Operator):
    bl_idname='octap_motion.resource_directory'
    bl_label='选择资源目录'
    bl_description='自动连接已有资源，新安装也使用此目录；更换目录不会移动原文件'
    directory:StringProperty(subtype='DIR_PATH')
    filter_folder:BoolProperty(default=True,options={'HIDDEN'})

    def invoke(self,context,event):
        from .preferences import settings
        self.directory=resource_manager.destination(settings(context),snapshot()['paths'])
        context.window_manager.fileselect_add(self);return {'RUNNING_MODAL'}

    def execute(self,context):
        from . import preferences,operators,resource_setup
        try:
            operators._require_task_slot(context)
            root=offline_packages.no_links(bpy.path.abspath(self.directory))
            if root==Path(root.anchor):raise ValueError('请选择资源文件夹，不要选择整个磁盘')
            prefs=preferences.settings(context);prefs.install_root=str(root);prefs.resource_message=''
            if root.is_dir() and offline_packages.has_install_source(root):
                return bpy.ops.octap_motion.offline_install('EXEC_DEFAULT',directory=str(root))
            found=resource_setup.discover(root,resource_setup.current_paths()) if root.is_dir() else {}
            if found.get('selected') or found.get('ambiguous'):
                return bpy.ops.octap_motion.offline_install('EXEC_DEFAULT',directory=str(root))
            prefs.resource_message='新资源将安装到此目录'
            return {'FINISHED'}
        except (OSError,ValueError,RuntimeError) as exc:
            self.report({'ERROR'},str(exc));return {'CANCELLED'}


class OM_OT_ResourceAction(bpy.types.Operator):
    bl_idname='octap_motion.resource_action'
    bl_label='资源操作'
    feature:StringProperty()
    action:StringProperty()

    def execute(self,context):
        from . import preferences,operators
        prefs=preferences.settings(context)
        try:
            if self.feature not in offline_packages.FEATURES:raise ValueError('未知资源组件')
            if self.action=='MANUAL':
                prefs.resource_manual_feature='' if prefs.resource_manual_feature==self.feature else self.feature
            elif self.action=='DOWNLOAD':
                bpy.ops.wm.url_open(url=resource_manager.DOWNLOAD_URL)
            elif self.action=='VERIFY':
                operators._require_task_slot(context)
                path=snapshot(True)['paths'].get(self.feature)
                if not path:raise ValueError('请先安装或连接资源')
                folder=jobs.new_job('resource_verify',dict(feature=self.feature,path=path))
                jobs.launch(folder,[text_runtime.python_executable(),'-I','-B',
                    str(Path(__file__).with_name('resource_manager.py')),'--job',str(folder/'job.json')],lambda *_:snapshot(True))
                state=context.scene.octap_motion
                state.job_id=folder.name;state.job_kind='resource_verify';state.busy=True
                state.progress=0;state.job_progress_known=False;state.job_elapsed=0;state.status='正在校验文件'
            return {'FINISHED'}
        except (OSError,ValueError,RuntimeError) as exc:
            self.report({'ERROR'},str(exc));return {'CANCELLED'}


class OM_OT_ResourceCheckDetails(bpy.types.Operator):
    bl_idname = 'octap_motion.resource_check_details'
    bl_label = '资源运行检查详情'
    bl_options = {'INTERNAL'}

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self, width=560)

    def draw(self, context):
        status = snapshot()
        repair = status.get('repair', {})
        checks = repair.get('checks') or ()
        warnings = _install_warnings(status, checks)
        if repair:
            self.layout.label(text=repair['message'])
        for check in checks:
            box = self.layout.box()
            icon = 'ERROR' if check['state'] == 'failed' else 'CHECKMARK'
            box.label(text=check['name'], icon=icon)
            for key in ('detail', 'repair_error', 'next_step'):
                for line in textwrap.wrap(check.get(key, ''), width=42):
                    box.label(text=line)
        if not warnings and not repair:
            self.layout.label(text='最近一次资源安装没有检查报错。')
        for warning in warnings:
            box = self.layout.box()
            for line in textwrap.wrap(str(warning), width=42):
                box.label(text=line)
        if repair and (repair.get('state') == 'failed' or any(row['state'] == 'failed' for row in checks)):
            row = self.layout.row()
            row.operator_context = 'INVOKE_DEFAULT'
            row.operator('octap_motion.export_job_log', text='导出本次检测日志', icon='EXPORT').job_id = repair['job_id']

    def execute(self, context):
        return {'FINISHED'}


def _install_warnings(status, checks):
    session = status['session']
    components = session.get('components', {})
    superseded = set()
    for row in checks:
        feature = row.get('feature')
        previous = components.get(feature, {}).get('check', {})
        if previous.get('state') == 'failed':
            superseded.add(row['name'] + '：' + previous.get('error', ''))
    return [warning for warning in session.get('warnings', ()) if warning not in superseded]


def draw(layout, context, prefs):
    from .ui import button,fold
    status=snapshot();state=getattr(context.scene,'octap_motion',None)
    busy=bool(state and state.busy);session=status['session']
    repair=status.get('repair', {})
    folder=layout.box()
    if fold(folder,prefs,'resource_directory_expanded'):
        controls=folder.column(align=True);controls.enabled=not busy
        controls.operator('octap_motion.resource_directory',text=resource_manager.destination(prefs,status['paths']),icon='FILE_FOLDER')
        row=controls.row();row.scale_y=1.3
        row.operator('octap_motion.offline_install',text='选择资源包自动安装',icon='IMPORT')
        row = controls.row()
        row.operator_context = 'INVOKE_DEFAULT'
        row.operator('octap_motion.repair_previs_worker', icon='TOOL_SETTINGS').check_resources = True
        if busy:
            message = {'offline_install': '正在安装资源', 'offline_repair': '正在检测并修复资源'}
            folder.label(text=message.get(state.job_kind, '当前任务结束后可安装资源'))
        elif prefs.resource_message:folder.label(text=prefs.resource_message)
        if session and not busy:
            if session.get('state')!='complete':
                message=session.get('error') or '安装尚未完成，继续时将核对已有资源'
                if '已保留解压文件' in message:
                    message='已保留文件，检查占用和写入权限后继续安装'
                folder.label(text=message,icon='ERROR')
                folder.operator('octap_motion.offline_install',text='继续安装').retry=True
            elif session.get('state')=='complete':
                if not repair:
                    folder.label(text=session.get('message') or '所选资源已处理')
                source=Path(session['source']) if session.get('source') else None
                if (source and not status['paths'].get('library') and not session.get('features') and
                        (source.is_dir() or source.name.startswith(('02_', '04_', '05_')))):
                    pick=folder.operator('octap_motion.offline_install',text='补装 04 动作库',icon='IMPORT')
                    pick.feature='library'
            original=session.get('components',{}).get('library',{}).get('previous_library')
            if original:
                folder.label(text='原动作库已保留')
                folder.operator('wm.path_open',text='打开原动作库文件夹',icon='FILE_FOLDER').filepath=original
        if not busy and (repair or session.get('warnings')):
            if repair:
                folder.label(text=repair['message'])
            row = folder.row(align=True)
            row.operator_context = 'INVOKE_DEFAULT'
            row.operator('octap_motion.resource_check_details', text='查看检查详情', icon='INFO')
        runtime_info=status.get('runtime',{})
        driver_hint=runtime_info.get('probe',{}).get('driver_hint')
        if driver_hint and runtime_info.get('validated_here') and not runtime_info.get('runtime_ready'):
            folder.label(text=driver_hint,icon='ERROR')
    if busy and state.job_kind in {'offline_install','offline_repair','resource_verify','setup','text_check'}:
        if state.job_progress_known:layout.progress(factor=state.progress,type='BAR',text=f'{round(state.progress*100)}%')
        layout.label(text=f'已用时 {state.job_elapsed} 秒')
        button(layout,'取消任务','CANCEL_JOB','CANCEL')
    resources=layout.box()
    if fold(resources,prefs,'resource_management_expanded'):
        for feature,(name,_) in offline_packages.FEATURES.items():
            item=resources.column(align=True);item.label(text=name,icon='PACKAGE')
            path=status['paths'].get(feature,'');check=status.get('checks',{}).get(feature,{})
            if check.get('path')!=path:check={}
            label='已安装' if path else '未安装'
            if check:label={'verified':'文件已校验','basic':'基础检查通过','failed':'文件异常','cancelled':'校验已取消'}.get(check['state'],label)
            item.label(text=label,icon='ERROR' if check.get('state')=='failed' else 'NONE')
            row=item.row(align=True)
            repair=check.get('state')=='failed'
            install=row.row(align=True);install.enabled=not busy and (not path or repair)
            install.operator('octap_motion.offline_install',text='修复' if repair else '已安装' if path else '安装').feature=feature
            verify=row.row(align=True);verify.enabled=not busy and bool(path)
            op=verify.operator('octap_motion.resource_action',text='校验文件');op.feature=feature;op.action='VERIFY'
            op=row.operator('octap_motion.resource_action',text='手动下载',depress=prefs.resource_manual_feature==feature);op.feature=feature;op.action='MANUAL'
            if prefs.resource_manual_feature==feature:
                details=item.box();details.label(text=resource_manager.BUNDLES[feature])
                details.label(text='下载后选择资源包，无需逐个配置')
                if feature in {'video','hands','text'}:details.label(text='首次安装另需 05_Setup.zip')
                if feature in offline_packages.SUPPLEMENTS:
                    details.label(text='选择对应补充资源包')
                else:
                    op=details.operator('octap_motion.resource_action',text='打开下载页',icon='URL');op.feature=feature;op.action='DOWNLOAD'
                pick=details.row();pick.enabled=not busy
                pick.operator('octap_motion.offline_install',text='选择已下载资源包').feature=feature
            resources.separator(factor=.4)
        resources.label(text=prerequisites.snapshot()['message'])


CLASSES = (OM_OT_OfflineInstall,OM_OT_ResourceDirectory,OM_OT_ResourceAction,OM_OT_ResourceCheckDetails) + prerequisites.blender_classes()
