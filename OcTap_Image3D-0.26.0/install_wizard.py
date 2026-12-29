"""One installation session using the existing preparation queue and receipts."""
import json
import subprocess
import re
import sys
import tempfile
from pathlib import Path
import time
import uuid

import bpy

from .runtime import install_plan as plan,vc_runtime,data_paths
from .runtime.mesh_asset import no_links

STATE={};DISCOVERY={};EXISTING={};GPU={};FREE=0
SHOW_OPTIONS=False
_refreshing=False
_checks=None
_component=None
_helper=None
_helper_started=0.
_helper_output=bytearray()
_paint_installer=None
_generate_installer=None
_scan_job=None


def save(**values):
    STATE.update(values)
    if STATE:plan.save_session(STATE)


def load():
    try:
        if STATE:return None
        STATE.update(plan.load_session())
        from . import ai_jobs
        prefs=ai_jobs.preferences()
        if STATE.get('entries') and STATE.get('status')!='READY':
            global _refreshing
            _refreshing=True
            try:
                prefs.ai_install_location=STATE['root']
                prefs.ai_bundle_folder=STATE.get('folder','')
            finally:
                _refreshing=False
            prefs.ai_install_migrate=STATE.get('migrate',False);prefs.show_ai_installer=True
            keys={entry['feature'] for entry in STATE['entries']}
            for key in plan.FEATURES:setattr(prefs,'install_'+key,key in keys)
        from . import settings_page
        settings_page.refresh(prefs)
    except (OSError,ValueError,RuntimeError):pass
    return None


def refresh(prefs, *, supplied=None, scan_folder=True):
    global DISCOVERY,EXISTING,GPU,FREE
    from . import ai_ops,ai_jobs
    roots=dict(base=bpy.path.abspath(prefs.runtime_root),pro=ai_ops.effective_pro_root(prefs),
               triposr=ai_ops.effective_gen_root(prefs),hunyuan=ai_ops.effective_hunyuan_root(prefs))
    EXISTING={}
    for feature,root in roots.items():
        state=ai_jobs._runtime_state(root,plan.FEATURES[feature]['backend'],refresh=True)
        installed=bool(state.get('depth',{}).get('installed'))
        if feature=='base':
            installed=installed and bool(state.get('background',{}).get('installed')) and bool(state.get('high_depth')) and bool(state.get('upscale',{}).get('installed'))
        present=any((Path(root)/name).exists() for name in ('.isb-runtime.json','venv/Scripts/python.exe','models'))
        EXISTING[feature]=dict(root=str(root),installed=installed,present=present)
    from .runtime import paint_runtime
    root=bpy.path.abspath(prefs.paint_runtime_root) if prefs.paint_runtime_root else ''
    installed=False
    if root:
        try:installed=bool(paint_runtime.verify(root))
        except (OSError,ValueError):pass
    EXISTING['paint']=dict(root=root,installed=installed,present=bool(root and Path(root).exists()))
    from . import generate_0250
    root=bpy.path.abspath(prefs.engine_dir) if prefs.engine_dir else ''
    installed=bool(root and all(generate_0250.engine_ready(key) for key in ('TRELLIS','PIXAL3D','HUNYUAN','HI3D'))
                   and generate_0250.klein_ready())
    EXISTING['generate']=dict(root=root,installed=installed,present=bool(root and Path(root).exists()))
    GPU=plan.hardware()
    if not prefs.ai_install_location:
        global _refreshing
        previous=_refreshing
        _refreshing=True
        try:prefs.ai_install_location=plan.recommend_root()
        finally:_refreshing=previous
    FREE=plan.disk_space(bpy.path.abspath(prefs.ai_install_location))
    try:
        if supplied is not None:
            DISCOVERY=supplied
        elif scan_folder:
            DISCOVERY=plan.scan(bpy.path.abspath(prefs.ai_bundle_folder)) if prefs.ai_bundle_folder else dict(bundles={},errors=[])
    except (OSError, ValueError) as exc:
        # A removed installer folder (for example an unplugged USB disk) must
        # not prevent opening settings for the already installed runtimes.
        DISCOVERY=dict(bundles={},errors=[dict(file=prefs.ai_bundle_folder,reason=str(exc))])


def paths_changed(prefs,context):
    global _refreshing
    from . import runtime_locations
    if _refreshing or data_paths.INSTALLING or runtime_locations.RESTORING:return
    _refreshing=True
    try:refresh(prefs)
    except (OSError,ValueError,RuntimeError) as exc:
        DISCOVERY.clear();DISCOVERY.update(bundles={},errors=[dict(file='所选文件夹',reason=str(exc))])
    finally:_refreshing=False


def selection(prefs):
    return [key for key in plan.FEATURES if getattr(prefs,'install_'+key)]


def start_folder_scan(folder):
    global _scan_job
    from .settings_page import require_idle
    require_idle()
    if _scan_job is not None:
        raise ValueError('正在识别资源包')
    from .ai_ops import default_bootstrap_python
    python = Path(default_bootstrap_python()) if sys.platform=='win32' else Path(sys.prefix)/'bin/python3'
    if not python.is_file():
        raise ValueError('未找到 Blender 自带的 Python，请检查 Blender 安装')
    stream = tempfile.TemporaryFile()
    try:
        proc = subprocess.Popen([str(python), '-I', '-B', str(Path(plan.__file__).with_name('scan_offline.py')), folder],
            stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    except Exception:
        stream.close()
        raise
    _scan_job=(proc,stream,folder)
    data_paths.INSTALLING=True
    STATE.clear()
    STATE.update(schema=1,status='SCANNING',detail='识别离线资源包',started_at=time.time())
    if not bpy.app.timers.is_registered(tick):
        bpy.app.timers.register(tick,first_interval=.1)


def close_scan():
    global _scan_job
    if _scan_job is not None:
        proc,stream,_ = _scan_job
        if proc.poll() is None:
            proc.kill()
        proc.wait()
        stream.close()
        _scan_job=None


def finish_scan(prefs):
    proc,stream,folder=_scan_job
    if proc.poll() is None:
        return
    try:
        if proc.returncode:
            raise ValueError('资源包识别进程未完成，请重新选择文件夹')
        stream.seek(0)
        supplied=json.load(stream)
    finally:
        close_scan()
        data_paths.INSTALLING=False
    install_from_folder(prefs, folder, supplied=supplied)


def install_from_folder(prefs, folder, *, supplied=None):
    """The folder chooser confirms installation; no second start action."""
    data_paths.require_available()
    from .settings_page import require_idle
    require_idle()
    from . import settings_page, runtime_locations, optional_install
    from .runtime import resource_discovery
    if supplied is None:
        supplied=plan.scan(bpy.path.abspath(folder))
    components=supplied.get('bundles',{}).get('generate',{}).get('kind')=='components'
    if supplied.get('errors'):
        error=supplied['errors'][0]
        raise ValueError(error['file']+'：'+error['reason'])
    if not components and (Path(bpy.path.abspath(folder))/'octap-resources.json').is_file():
        library=settings_page.select_resource_root(prefs,folder)
        STATE.clear();save(schema=1,status='READY',detail='已连接 %d 项本地资源，无需重复下载'%len(library),entries=[])
        return
    discovery=dict(found={},selected={},ambiguous={}) if components else resource_discovery.discover(bpy.path.abspath(folder),settings_page.roots(prefs),runtime_locations.valid)
    if any(discovery['found'].values()):
        settings_page._connection.clear();settings_page._connection.update(discovery)
        if discovery['selected']:settings_page.connect(prefs,discovery['selected'])
        STATE.clear();save(schema=1,status='READY',detail='本地资源已连接' if not discovery['ambiguous'] else '发现多套资源，请选择要使用的目录',entries=[])
        return
    optional=[] if components else optional_install.scan(bpy.path.abspath(folder),allow_empty=True)
    if not prefs.ai_install_location:raise ValueError('请先选择资源目录，再选择资源包自动安装')
    global _refreshing
    _refreshing=True
    try:
        prefs.ai_bundle_folder=folder
        prefs.ai_install_migrate=False
    finally:
        _refreshing=False
    refresh(prefs,supplied=supplied)
    if DISCOVERY.get('errors'):
        error=DISCOVERY['errors'][0]
        raise ValueError(error['file']+'：'+error['reason'])
    keys,skipped=plan.selected_features(EXISTING,DISCOVERY.get('bundles',{}),GPU)
    if not keys:
        if optional:
            optional_install.begin(prefs,bpy.path.abspath(folder));return
        if skipped:
            STATE.update(skipped=skipped)
            raise ValueError('；'.join(skipped_messages(STATE)))
        if all(EXISTING.get(key,{}).get('installed') for key in plan.FEATURES):
            STATE.clear()
            save(schema=1,status='READY',detail='所有 AI 功能已安装，无需重复安装',entries=[])
            return
        if DISCOVERY.get('errors'):
            error=DISCOVERY['errors'][0]
            raise ValueError(error['file']+'：'+error['reason'])
        if not DISCOVERY.get('bundles'):
            raise ValueError('此文件夹没有 AI 离线包，请重新选择')
        supplied=set(DISCOVERY['bundles'])
        unsupported=[key for key in supplied if not EXISTING.get(key,{}).get('installed')]
        if unsupported:
            raise ValueError(plan.FEATURES[unsupported[0]]['label']+'：'+plan.compatibility(unsupported[0],GPU))
        STATE.clear()
        save(schema=1,status='READY',detail='所选功能已安装，无需重复安装',entries=[])
        return
    for key in plan.FEATURES:setattr(prefs,'install_'+key,key in keys)
    begin(prefs, refreshed=True)
    save(skipped=skipped,optional_folder=bpy.path.abspath(folder) if optional else None)


def completed_entry(prefs,key):
    if not prefs.ai_install_migrate or STATE.get('root')!=str(Path(bpy.path.abspath(prefs.ai_install_location)).absolute()):return None
    bundle=DISCOVERY.get('bundles',{}).get(key)
    for entry in STATE.get('entries',[]):
        if (entry['feature']==key and entry['status']=='SUCCEEDED'
                and Path(entry['root']).is_dir() and entry.get('bundle')==bundle):return entry
    return None


def required(prefs):
    total=0
    for key in selection(prefs):
        if DISCOVERY.get('bundles',{}).get(key,{}).get('kind')=='components':continue # Worker checks actual missing bytes.
        if not prefs.ai_install_migrate and EXISTING.get(key,{}).get('installed'):continue
        if completed_entry(prefs,key):continue
        total+=DISCOVERY.get('bundles',{}).get(key,{}).get('required_bytes',0)
    return total


def begin(prefs, *, refreshed=False):
    global _checks
    from . import ai_jobs
    data_paths.require_available()
    if any(j['status'] not in ai_jobs.TERMINAL for j in ai_jobs.JOBS):raise ValueError('请先完成或取消当前任务')
    if not refreshed:refresh(prefs)
    keys=selection(prefs)
    if not keys:raise ValueError('请选择需要的功能')
    if 'paint' in keys and 'hunyuan' not in keys:
        if not EXISTING['hunyuan']['installed']:raise ValueError('06 Paint 需要 05 Hunyuan 包或已安装的 Hunyuan 环境')
        prefs.install_hunyuan=True;keys=selection(prefs)
    root=no_links(Path(bpy.path.abspath(prefs.ai_install_location)).absolute())
    if required(prefs)>FREE:raise ValueError('空间不足，需要 %.1f GiB，剩余 %.1f GiB'%(required(prefs)/1024**3,FREE/1024**3))
    root.mkdir(parents=True,exist_ok=True)
    probe=root/('.isb-write-check-'+uuid.uuid4().hex)
    try:
        with probe.open('xb') as stream:stream.write(b'check')
    finally:probe.unlink(missing_ok=True)
    entries=[]
    for key in keys:
        reason=plan.compatibility(key,GPU)
        if reason:raise ValueError(plan.FEATURES[key]['label']+'：'+reason)
        completed=completed_entry(prefs,key)
        reuse=bool(completed) or not prefs.ai_install_migrate and EXISTING[key]['installed']
        bundle=None if reuse else DISCOVERY.get('bundles',{}).get(key)
        if not reuse and bundle is None:raise ValueError('缺少'+plan.FEATURES[key]['label']+'功能包')
        target=Path(completed['root']) if completed else Path(EXISTING[key]['root']) if reuse else root/plan.FEATURES[key]['folder']
        supplied=DISCOVERY.get('bundles',{}).get(key)
        if supplied and supplied.get('kind')=='components':
            from .runtime import resource_library
            bundle=dict(supplied);reuse=False
            # Chosen resources and remembered model locations are only read as
            # reuse sources. Publication stays inside the selected resource root.
            bundle['source_roots']=list(dict.fromkeys([str(root),bpy.path.abspath(prefs.ai_bundle_folder)]+
                [bpy.path.abspath(getattr(prefs,field,'')) for field in resource_library.FIELDS.values() if getattr(prefs,field,'')]))
            target=root/plan.FEATURES[key]['folder']
        entries.append(dict(feature=key,root=str(target),reuse=reuse,bundle=bundle,status='PENDING'))
    session_id=str(uuid.uuid4())
    STATE.clear();save(schema=1,session_id=session_id,status='CHECKING',detail='检查文件',root=str(root),
        folder=bpy.path.abspath(prefs.ai_bundle_folder),entries=entries,started_at=time.time(),migrate=prefs.ai_install_migrate,
        old_roots={k:v['root'] for k,v in EXISTING.items()})
    _checks=plan.Preflight(entry['bundle'] for entry in entries if entry['bundle'])
    data_paths.INSTALLING=True
    if not bpy.app.timers.is_registered(tick):bpy.app.timers.register(tick,first_interval=.1)


def phase(job):
    stage=(job.get('progress') or {}).get('stage') or job.get('stage') or ''
    if stage in {'extract_model','download_model'}:return '安装模型'
    if stage in {'ready','verify_runtime','import_check','pip_check'}:return '验证可用性'
    if stage.startswith(('extract','prepare_file','download')):return '安装 AI 环境与模型'
    return '安装 AI 环境'


def entry_phase(entry, job):
    labels={'base':'Cutout3D 基础','pro':'Cutout3D Pro'}
    feature=entry['feature']
    label=labels.get(feature,plan.FEATURES[feature]['label'])
    stage=(job.get('progress') or {}).get('stage') or job.get('stage','')
    if stage=='import_check':
        return label+' · 检查运行环境'
    if entry.get('reuse') and stage in {'','ready','verify_runtime','preflight','starting','queued'}:
        return label+' · 校验已有文件'
    return label+' · '+phase(job)


def skipped_messages(state):
    return [plan.FEATURES[row['feature']]['label']+'：'+row['reason']
            for row in state.get('skipped',[]) if row.get('feature') in plan.FEATURES and row.get('reason')]


def next_job():
    global _paint_installer,_generate_installer
    from . import ai_jobs
    entry=next((e for e in STATE['entries'] if e['status']!='SUCCEEDED'),None)
    if entry is None:
        prefs=ai_jobs.preferences()
        from . import runtime_locations
        roots={item['feature']:item['root'] for item in STATE['entries'] if item['feature'] in runtime_locations.records.OWNERS}
        if roots:runtime_locations.records.remember(roots,runtime_locations.valid)
        runtime_locations.RESTORING=True
        try:
            for item in STATE['entries']:setattr(prefs,plan.FEATURES[item['feature']]['field'],item['root'])
        finally:runtime_locations.RESTORING=False
        bpy.ops.wm.save_userpref()
        from .runtime import resource_library
        resource_library.write_index(STATE['root'],{item['feature']:item['root'] for item in STATE['entries']})
        data_paths.INSTALLING=False
        save(status='READY',detail='所选资源可以使用' if not STATE.get('skipped') else '可用资源安装完成，部分资源未安装',completed_at=time.time(),job_id=None)
        from . import settings_page
        settings_page.refresh(prefs)
        if STATE.get('optional_folder'):
            from . import optional_install
            folder=STATE['optional_folder'];save(optional_folder=None)
            optional_install.begin(prefs,folder)
        return
    key=entry['feature'];settings=dict(runtime_root=entry['root'],verify_only=entry['reuse'],_installation=True)
    if key=='generate':
        entry['status']='INSTALLING'
        save(status='INSTALLING',detail='安装 Generate3D 资源',job_id=None,completed=0,total=0)
        if entry['reuse']:
            from .generate_0250.portable import connect
            connect(entry['root']);complete_current()
        else:
            from .runtime import generate_bundle,component_install
            installer=component_install if entry['bundle'].get('kind')=='components' else generate_bundle
            _generate_installer=installer.Installer(entry['bundle'],entry['root'])
        return
    if key=='paint':
        from . import ai_ops
        from .runtime import paint_prepare
        dependency=next(e['root'] for e in STATE['entries'] if e['feature']=='hunyuan' and e['status']=='SUCCEEDED')
        logs=Path(STATE['root'])/'.install-logs'/('paint-'+STATE['session_id'])
        _paint_installer=paint_prepare.Installer(ai_ops.default_bootstrap_python(),entry['root'],dependency,logs,
            bundle=entry['bundle']['path'] if entry['bundle'] else None,verify_only=entry['reuse'])
        entry['status']='INSTALLING';save(status='INSTALLING',detail='检查 Paint' if entry['reuse'] else '安装 Paint',job_id=None)
        return
    if key=='base':settings['profile']='directml'
    else:settings[{'pro':'moge3','triposr':'triposr','hunyuan':'hunyuan'}[key]]=True
    if entry['bundle']:settings['bundle']=entry['bundle']['path']
    job=ai_jobs.enqueue('prepare_background' if key=='base' else 'prepare_runtime',**settings)
    job['install_temp']=str(no_links(Path(STATE['root'])/'.install-temp'/STATE['session_id']))
    job['install_session_id']=STATE['session_id'];ai_jobs.save_record(job)
    entry['status']='INSTALLING'
    save(status='INSTALLING',detail='验证可用性' if entry['reuse'] else '安装 AI 环境',job_id=job['job_id'])


def fail(exc):
    global _checks,_paint_installer,_generate_installer
    if _checks is not None:_checks.close();_checks=None
    if _paint_installer is not None:_paint_installer.close();_paint_installer=None
    if _generate_installer is not None:_generate_installer.close();_generate_installer=None
    from . import optional_install
    if not optional_install.running():data_paths.INSTALLING=False
    save(status='FAILED',detail=str(exc),failed_at=time.time())


def complete_current():
    from . import ai_jobs
    for entry in STATE['entries']:
        if entry['status']=='INSTALLING':entry['status']='SUCCEEDED'
    if not STATE.get('migrate'):
        prefs=ai_jobs.preferences()
        for entry in STATE['entries']:
            if entry['status']=='SUCCEEDED':setattr(prefs,plan.FEATURES[entry['feature']]['field'],entry['root'])
        bpy.ops.wm.save_userpref()
    save();next_job()


def tick():
    global _checks,_component,_helper,_paint_installer,_generate_installer
    from . import ai_jobs
    try:
        if _scan_job is not None:
            finish_scan(ai_jobs.preferences())
        elif _generate_installer is not None:
            with _generate_installer.lock:STATE.update(_generate_installer.progress)
            result=_generate_installer.poll()
            if result is not None:
                _generate_installer=None
                from .generate_0250.portable import connect
                connect(result['root'])
                save(generate_verification=result);complete_current()
        elif _paint_installer is not None:
            result=_paint_installer.poll()
            STATE.update(_paint_installer.progress)
            if result is not None:
                _paint_installer.close();_paint_installer=None
                save(paint_verification=result);complete_current()
        elif _helper is not None:
            out,err,code=_helper.poll()
            if len(_helper_output)<262144:_helper_output.extend(out)
            if err:STATE['component_log']=err.decode('utf-8',errors='replace')[-8000:]
            if time.monotonic()-_helper_started>180:raise TimeoutError('运行组件准备超时')
            if code is not None and _helper.output_closed:
                _helper.close();_helper=None
                if code:raise ValueError(STATE.get('component_log') or '运行组件准备失败')
                verified=json.loads(_helper_output.decode('utf-8').strip().splitlines()[-1])
                _component=vc_runtime.Installer(verified,Path(STATE['root'])/'.install-logs')
                save(status='COMPONENT',detail='准备系统组件')
        elif _component is not None:
            result=_component.poll()
            if result is not None:
                _component=None
                if result['status']=='RESTART_REQUIRED':
                    data_paths.INSTALLING=False;save(**result)
                else:
                    save(component=result);next_job()
        elif _checks is not None:
            finished,progress=_checks.poll()
            STATE.update(progress)
            if finished:
                _checks=None;component=vc_runtime.status();save(component=component,completed=0,total=0)
                if component['ready']:next_job()
                else:
                    data_paths.INSTALLING=False;save(status='NEEDS_COMPONENT',detail=component['reason'])
                    # Folder confirmation already authorized installing supplied
                    # components. Keep signature validation and Windows UAC.
                    if vc_runtime.candidates(STATE.get('folder','')):
                        bpy.ops.isb.install_system_component('EXEC_DEFAULT')
        elif STATE.get('status')=='INSTALLING':
            job=ai_jobs.find_job(STATE.get('job_id'))
            if job is None:raise ValueError('安装任务未找到，请重新开始安装')
            if job['status']=='SUCCEEDED':
                complete_current()
            elif job['status'] in ai_jobs.TERMINAL:
                raise ValueError(job.get('technical_detail') or job.get('detail') or '安装失败')
            else:
                detail=entry_phase(next(e for e in STATE['entries'] if e['status']=='INSTALLING'),job)
                if detail!=STATE.get('detail'):save(detail=detail)
        else:return None
    except (OSError,ValueError,RuntimeError,KeyError,TimeoutError) as exc:
        cancelled=_generate_installer is not None and _generate_installer.cancelled.is_set()
        if _helper is not None:_helper.close();_helper=None
        if _component is not None:_component.close();_component=None
        fail(exc)
        if cancelled:save(status='CANCELLED',detail='已取消安装，已完成的功能保留')
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type in {'PREFERENCES','VIEW_3D'}:area.tag_redraw()
    return .15 if STATE.get('status') in {'SCANNING','CHECKING','INSTALLING','COMPONENT','FETCH_COMPONENT'} else None


class ISB_OT_ai_install_wizard(bpy.types.Operator):
    bl_idname='isb.ai_install_wizard'
    bl_label='安装 AI 功能'
    def execute(self,context):
        if context.area and context.area.type=='VIEW_3D':
            from . import settings_page
            settings_page.navigate(context,'install')
            return {'FINISHED'}
        from . import ai_jobs
        prefs=ai_jobs.preferences();prefs.show_ai_installer=False
        try:refresh(prefs)
        except (OSError,ValueError) as exc:self.report({'ERROR'},str(exc))
        if context.area and context.area.type!='PREFERENCES':bpy.ops.isb.open_settings()
        return {'FINISHED'}


class ISB_OT_choose_ai_folder(bpy.types.Operator):
    bl_idname='isb.choose_ai_folder'
    bl_label='选择离线资源总文件夹'
    bl_description='自动识别文件夹内的资源包并安装，已有资源原位检查复用；无需逐个选择'
    directory:bpy.props.StringProperty(subtype='DIR_PATH')
    filter_folder:bpy.props.BoolProperty(default=True,options={'HIDDEN'})

    def invoke(self,context,event):
        from . import ai_jobs
        self.directory=ai_jobs.preferences().ai_bundle_folder
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def execute(self,context):
        from . import ai_jobs
        if data_paths.INSTALLING:
            self.report({'ERROR'},'安装正在进行');return {'CANCELLED'}
        from .settings_page import busy
        if busy():self.report({'WARNING'},'请先完成当前任务');return {'CANCELLED'}
        try:start_folder_scan(bpy.path.abspath(self.directory))
        except (OSError,ValueError,RuntimeError) as exc:
            if not STATE:STATE.update(schema=1)
            fail(exc);self.report({'ERROR'},str(exc));return {'CANCELLED'}
        return {'FINISHED'}


class ISB_OT_install_options(bpy.types.Operator):
    bl_idname='isb.install_options'
    bl_label='安装选项'
    def execute(self,context):
        global SHOW_OPTIONS
        SHOW_OPTIONS=not SHOW_OPTIONS
        return {'FINISHED'}


class ISB_OT_refresh_install(bpy.types.Operator):
    bl_idname='isb.refresh_install';bl_label='检查文件夹'
    def execute(self,context):
        from . import ai_jobs
        if data_paths.INSTALLING:return {'CANCELLED'}
        try:refresh(ai_jobs.preferences(),scan_folder=False)
        except (OSError,ValueError) as exc:self.report({'ERROR'},str(exc));return {'CANCELLED'}
        reasons=[plan.compatibility(row['feature'],GPU) for row in STATE.get('skipped',[]) if row['feature'] in plan.FEATURES]
        self.report({'INFO'},next((r for r in reasons if r),'检测完成，可重新选择资源包继续安装'))
        return {'FINISHED'}


class ISB_OT_start_ai_install(bpy.types.Operator):
    bl_idname='isb.start_ai_install';bl_label='开始安装'
    def execute(self,context):
        from . import ai_jobs
        if data_paths.INSTALLING:
            self.report({'ERROR'},'安装正在进行');return {'CANCELLED'}
        try:begin(ai_jobs.preferences())
        except (OSError,ValueError,RuntimeError) as exc:
            # Preflight failures also stay on the installation surface.
            if not STATE:STATE.update(schema=1)
            fail(exc);self.report({'ERROR'},str(exc));return {'CANCELLED'}
        return {'FINISHED'}


class ISB_OT_cancel_ai_install(bpy.types.Operator):
    bl_idname='isb.cancel_ai_install';bl_label='取消安装'
    def execute(self,context):
        from . import ai_jobs, optional_install
        if optional_install.running():
            self.report({'WARNING'},'请使用新增引擎安装的取消按钮');return {'CANCELLED'}
        if _generate_installer is not None:
            _generate_installer.close();save(detail='正在取消资源安装…')
            return {'FINISHED'}
        close_scan()
        job=ai_jobs.find_job(STATE.get('job_id'))
        if job is not None and job['status'] not in ai_jobs.TERMINAL:ai_jobs.cancel(job)
        fail('已取消安装，已完成的功能保留');save(status='CANCELLED')
        return {'FINISHED'}


class ISB_OT_install_system_component(bpy.types.Operator):
    bl_idname='isb.install_system_component';bl_label='安装微软运行组件'
    bl_description='使用微软官方程序；Windows 管理员确认由你完成，不自动重启'
    def invoke(self,context,event):return context.window_manager.invoke_props_dialog(self,width=320)
    def draw(self,context):self.layout.label(text='将安装微软运行组件；不会自动重启。')
    def execute(self,context):
        global _helper,_helper_started
        from . import ai_ops
        from .runtime.transport import ProcessTransport
        try:
            data_paths.require_available()
            if not STATE.get('entries'):raise ValueError('请先选择功能并开始安装')
            root=no_links(Path(STATE['root'])/'.install-components');root.mkdir(parents=True,exist_ok=True)
            command=[ai_ops.default_bootstrap_python(),'-X','utf8','-E','-s','-B',str(Path(vc_runtime.__file__)),
                '--folder',STATE.get('folder',''),'--target',str(root)]
            if bpy.app.online_access:command.append('--online')
            import os
            env=dict(os.environ,TEMP=str(root),TMP=str(root))
            _helper=ProcessTransport(command,cwd=str(root),env=env);_helper_started=time.monotonic();_helper_output.clear()
            data_paths.INSTALLING=True;save(status='FETCH_COMPONENT',detail='检查微软运行组件')
            if not bpy.app.timers.is_registered(tick):bpy.app.timers.register(tick,first_interval=.1)
        except (OSError,ValueError) as exc:fail(exc);return {'CANCELLED'}
        return {'FINISHED'}


def support_summary():
    from . import VERSION,ai_jobs
    from .maintenance_ops import _portable_self_check
    job=ai_jobs.find_job(STATE.get('job_id')) or {}
    progress=job.get('progress') or {}
    hardware=GPU or plan.hardware()
    entries=[{k:item.get(k) for k in ('feature','status','reuse')} for item in STATE.get('entries',())]
    # Task records contain customer paths. Export diagnostic fields individually.
    detail=str(STATE.get('detail',''))+' '+str(job.get('technical_detail',''))
    issues=[label for label in ('空间不足','离线包已改变','缺少公共组件','SHA256','显卡驱动','显卡架构','缺少','超时','DLL','PermissionError','磁盘空间','拒绝访问') if label in detail]
    issues.extend(re.findall(r'(?:WinError|errno) \d+',detail))
    skipped=[dict(feature=row['feature'],reason=row['reason']) for row in STATE.get('skipped',[])
             if row.get('feature') in plan.FEATURES and row.get('reason') in {
             '请先更新 NVIDIA 显卡驱动','未检测到兼容 NVIDIA 显卡','当前运行包不支持此显卡架构',
             '06 Paint 需要 05 Hunyuan 包或已安装的 Hunyuan 环境'}]
    return dict(plugin='.'.join(map(str,VERSION)),hardware={k:hardware.get(k) for k in ('cuda','compute','driver')},
                self_check=_portable_self_check(),installation=dict(status=STATE.get('status'),entries=entries,
                skipped=skipped,issues=issues,stage=progress.get('stage'),completed=progress.get('completed'),total=progress.get('total')))


class ISB_OT_export_install_log(bpy.types.Operator):
    bl_idname='isb.export_install_log';bl_label='导出诊断日志'
    filepath:bpy.props.StringProperty(subtype='FILE_PATH',default='OcTap Image3D 诊断日志.json')
    def invoke(self,context,event):context.window_manager.fileselect_add(self);return {'RUNNING_MODAL'}
    def execute(self,context):
        try:data_paths.atomic_json(Path(bpy.path.abspath(self.filepath)),support_summary())
        except (OSError,RuntimeError,ValueError) as exc:
            self.report({'ERROR'},str(exc));return {'CANCELLED'}
        self.report({'INFO'},'已导出诊断日志')
        return {'FINISHED'}


def draw(layout,prefs):
    box=layout.box();running=STATE.get('status') in {'CHECKING','INSTALLING','COMPONENT','FETCH_COMPONENT'}
    installed=sum(bool(EXISTING.get(key,{}).get('installed')) for key in plan.FEATURES)
    label='安装中' if running else ('可以使用 · 已安装 %d 项'%installed if installed else '未安装 AI')
    if not running and STATE.get('status')=='FAILED':label='上次安装失败 · 已安装 %d 项'%installed
    row=box.row(align=True);row.label(text=label,icon='CHECKMARK' if installed and not running else 'INFO')
    row.operator('isb.refresh_install',text='',icon='FILE_REFRESH')
    for key,info in plan.FEATURES.items():
        row=box.row(align=True);row.label(text=info['label'])
        ready=bool(EXISTING.get(key,{}).get('installed'))
        reason=plan.compatibility(key,GPU) if GPU else ''
        row.label(text='已安装' if ready else '显卡不支持' if reason else '未安装',
                  icon='CHECKMARK' if ready else 'INFO')
        if reason and (SHOW_OPTIONS or ready):box.label(text=reason)
    controls=box.column();controls.enabled=not running
    controls.prop(prefs,'ai_install_location',text='AI 安装位置')
    controls.operator('isb.choose_ai_folder',icon='FILE_FOLDER')
    controls.operator('isb.install_options',text='安装选项',emboss=False,
                      icon='TRIA_DOWN' if SHOW_OPTIONS else 'TRIA_RIGHT')
    if SHOW_OPTIONS:
        advanced=controls.box()
        advanced.prop(prefs,'ai_bundle_folder',text='离线包文件夹')
        for key,info in plan.FEATURES.items():
            row=advanced.row();row.enabled=not plan.compatibility(key,GPU)
            row.prop(prefs,'install_'+key,text=info['label'])
        advanced.label(text='需要 %.1f GiB · 剩余 %.1f GiB'%(required(prefs)/1024**3,FREE/1024**3))
        advanced.prop(prefs,'ai_install_migrate',text='迁移现有 AI 到此位置')
        advanced.operator('isb.start_ai_install',text='安装所选 / 迁移',icon='PLAY')
    if STATE.get('status')=='CHECKING' and STATE.get('total'):
        box.progress(factor=min(1,STATE.get('completed',0)/STATE['total']),text='检查文件')
    elif STATE.get('detail') and (running or STATE.get('status') in {'FAILED','INTERRUPTED','NEEDS_COMPONENT','RESTART_REQUIRED'}
                                 or STATE.get('status')=='CANCELLED' and installed<len(plan.FEATURES)):
        box.label(text=STATE['detail'][:120])
    if running:
        box.label(text='已用 %.1fs'%(time.time()-STATE.get('started_at',time.time())))
        if STATE['status'] not in {'COMPONENT','FETCH_COMPONENT'}:box.operator('isb.cancel_ai_install',icon='CANCEL')
    if STATE.get('status')=='NEEDS_COMPONENT' or STATE.get('status')=='FAILED' and any(
            key in STATE.get('detail','') for key in ('DLL','运行组件','vcruntime','onnxruntime_pybind11_state')):
        box.operator('isb.install_system_component',icon='TOOL_SETTINGS')
    if DISCOVERY.get('errors'):
        for error in DISCOVERY['errors'][:3]:box.label(text=error['file']+'：'+error['reason'][:64],icon='ERROR')
    if STATE and (SHOW_OPTIONS or STATE.get('status') in {'FAILED','INTERRUPTED','NEEDS_COMPONENT'}):
        box.operator('isb.export_install_log',icon='EXPORT')


def register():
    if not bpy.app.timers.is_registered(load):bpy.app.timers.register(load,first_interval=.2)


def unregister():
    global _checks,_helper,_component,_paint_installer,_generate_installer
    close_scan()
    if _generate_installer is not None:_generate_installer.close();_generate_installer=None
    if _paint_installer is not None:_paint_installer.close();_paint_installer=None
    if _checks is not None:_checks.close();_checks=None
    if _helper is not None:_helper.close();_helper=None
    if _component is not None:_component.close();_component=None
    data_paths.INSTALLING=False
    for callback in (load,tick):
        if bpy.app.timers.is_registered(callback):bpy.app.timers.unregister(callback)


CLASSES=(ISB_OT_ai_install_wizard,ISB_OT_choose_ai_folder,ISB_OT_install_options,ISB_OT_refresh_install,ISB_OT_start_ai_install,ISB_OT_cancel_ai_install,
         ISB_OT_install_system_component,ISB_OT_export_install_log)
