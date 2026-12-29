"""In-sidebar settings; existing preferences, installers and operators own all data."""
from pathlib import Path
import time
import bpy
from bpy.props import StringProperty
from .runtime import install_plan, vc_runtime, paint_runtime, resource_discovery, data_paths

_pages = {}
_paint = {}
_component = {}
_connection = {}
_extra = {}


def state(context):
    key = (context.window.as_pointer() if context.window else 0,
           context.area.as_pointer() if context.area else 0)
    return _pages.setdefault(key, dict(open=False, resources=None, branch='install',
        advanced=False, paths=False, maintenance=False, plugin=False, scroll=0.))


def active(context): return state(context)['open']


def busy():
    from . import ai_jobs, generation_draft, generate_0250
    return data_paths.INSTALLING or generate_0250.CARD_JOB is not None or generate_0250._PROC['p'] is not None or generate_0250.dl.busy() or bool(generation_draft.ACTIVE) or any(
        job['status'] not in ai_jobs.TERMINAL for job in ai_jobs.JOBS)


def require_idle():
    if busy(): raise ValueError('任务进行中，完成或取消后可修改资源、设备或卸载插件')


def roots(prefs):
    from . import ai_ops
    return dict(base=bpy.path.abspath(prefs.runtime_root), pro=ai_ops.effective_pro_root(prefs),
        generate=bpy.path.abspath(prefs.engine_dir) if prefs.engine_dir else '',
        triposr=ai_ops.effective_gen_root(prefs), hunyuan=ai_ops.effective_hunyuan_root(prefs),
        paint=bpy.path.abspath(prefs.paint_runtime_root) if prefs.paint_runtime_root else '')


def refresh(prefs):
    """Explicit refresh/lifecycle boundary. No probes or filesystem reads in draw."""
    from . import install_wizard
    install_wizard.refresh(prefs,scan_folder=False)
    _component.clear(); _component.update(vc_runtime.status())
    _paint.clear(); _paint.update(root=roots(prefs)['paint'], installed=False, issue='')
    if _paint['root']:
        try: paint_runtime.verify(_paint['root']); _paint['installed'] = True
        except (OSError, ValueError) as exc: _paint['issue'] = str(exc)
    from . import optional_install
    optional_install.refresh(prefs)
    from .runtime import resource_library
    _extra.clear()
    for key,label in resource_library.LABELS.items():
        raw=getattr(prefs,resource_library.FIELDS[key],'')
        status='未连接'
        if raw:
            try:
                resource_library.verify(key,bpy.path.abspath(raw));status='已连接 · 文件检查通过'
            except (OSError,ValueError,KeyError,RuntimeError) as exc:status='需检查 · '+str(exc)
        _extra[key]=dict(key=key,label=label,status=status,installed=status.startswith('已连接'),reason='',root=raw)


def navigate(context, destination):
    page = state(context)
    page['navigation']=page.get('navigation',0)+1
    navigation=page['navigation']
    region = context.region if context.region and context.region.type == 'UI' else next(
        (r for r in context.area.regions if r.type == 'UI'), None)
    if destination != 'back':
        from . import ai_jobs
        refresh(ai_jobs.preferences())
        if not page['open'] and region: page['scroll'] = region.view2d.region_to_view(0, region.height)[1]
        page['open'] = True
        if destination == 'install': page.update(resources=True, branch='install')
        target = 0.
    else:
        page['open'] = False; target = page['scroll']
    context.area.tag_redraw()
    if region:
        window, area = context.window, context.area
        attempts=0
        def restore():
            nonlocal attempts
            if page['navigation']!=navigation:return None
            try:
                if area not in list(window.screen.areas): return None
                current = region.view2d.region_to_view(0, region.height)[1]
                if abs(current-target)<1 or attempts>=4:return None
                scale = region.view2d.view_to_region(0, 0, clip=False)[1] - region.view2d.view_to_region(0, -100, clip=False)[1]
                with bpy.context.temp_override(window=window, area=area, region=region):
                    bpy.ops.view2d.pan(deltay=round((target-current)*scale/100))
                area.tag_redraw()
                attempts+=1
                return .05
            except (ReferenceError, RuntimeError):return None
        bpy.app.timers.register(restore, first_interval=.1)


def feature_rows(prefs):
    from . import ai_jobs, install_wizard, runtime_status
    values=[]; paths=roots(prefs)
    for feature, spec in install_plan.FEATURES.items():
        if feature=='paint':continue
        if feature=='generate':
            info=install_wizard.EXISTING.get('generate',{})
            installed=info.get('installed',False)
            values.append(dict(key=feature,label=spec['label'],installed=installed,
                status='已就绪' if installed else '未安装',reason=''))
            continue
        info=ai_jobs._runtime_state(paths[feature],spec['backend'])
        entry=info['depth']; installed=entry.get('installed',False)
        if feature=='base': installed=installed and all(info.get(k,{}).get('installed',False) for k in ('background','upscale')) and bool(info.get('high_depth'))
        job=next((j for j in reversed(ai_jobs.JOBS) if runtime_status._key(j.get('runtime_root',''))==runtime_status._key(paths[feature])
                  and j.get('operation') in ai_jobs.PREPARATION),None)
        reason=install_plan.compatibility(feature,install_wizard.GPU) if install_wizard.GPU else ''
        if job and job['status'] not in ai_jobs.TERMINAL: status='检查中'; reason=job.get('detail','')
        elif job and job['status']=='FAILED': status='检查失败'; reason=job.get('detail','')
        elif installed: status='已就绪 · 依赖检查通过' if entry.get('verified') else '已安装 · 待检查'
        elif entry.get('state')=='invalid' and install_wizard.EXISTING.get(feature,{}).get('present'):
            status='安装未完成'; reason='请重新安装或连接完整资源目录'
        elif reason: status='不支持'
        else: status='可选 · 未安装' if feature!='base' else '未安装'
        if feature=='triposr':continue  # Legacy runtime remains usable by old assets.
        label={'hunyuan':'Hunyuan · 单图 / 多图'}.get(feature,spec['label'])
        values.append(dict(key=feature,label=label,status=status,installed=installed,reason=reason))
    installed=bool(_paint.get('installed') and _paint.get('root')==paths['paint'])
    shape=next(v for v in values if v['key']=='hunyuan')
    values.append(dict(key='paint',label='Hunyuan 贴图 · 快速',installed=installed,
        status='已安装 · 执行时检查' if installed and shape['installed'] else '需连接 Hunyuan 环境' if installed else '可选 · 未安装',
        reason=_paint.get('issue','')))
    for key in ('trellis2','pixal','paint21','hi3d','flux','encoder'):
        from .runtime.resource_library import LABELS
        values.append(_extra.get(key,dict(key=key,label=LABELS[key],status='待刷新',installed=False,reason='')))
    return values


def specification(context,width):
    from . import ai_jobs, licensing, install_wizard, optional_install
    from .sidebar_sections import Rows
    prefs=ai_jobs.preferences(); page=state(context); rows=[]; r=Rows(rows,width,10)
    locked=busy(); features=feature_rows(prefs); session=install_wizard.STATE
    r.add('settings:back','← 返回',28)
    r.add('','OcTap Image3D · 设置',25)
    rows[-1]['kind']='title'
    r.add('','账户与帮助',22)
    account=licensing.get_state()
    r.add('','授权已激活' if licensing.is_active() else '尚未激活',20)
    r.group([('settings:account','管理账户…',False),('settings:support','客服 · 复制',False)])
    r.add('','AI 与资源',22)
    for item in features:
        r.add('',item['label'],20)
        action=('check:' if item['installed'] else 'need:')+item['key']
        label='已安装 · 点击检查' if item['status']=='已安装 · 待检查' else item['status']
        r.add('settings:'+action,label,25,enabled=not locked)
        if item['reason'] and item['status'] in {'检查失败','安装未完成','不支持','检查中'}:
            # Full detail remains in the existing jobs/log viewer.
            r.add('',item['reason'],20)
    r.add('','系统运行组件 · '+('已安装' if _component.get('ready') else '待检查'),20)
    opened=page['resources'] if page['resources'] is not None else (
        not any(f['installed'] for f in features) or session.get('status') not in {None,'READY'})
    r.header('settings:fold:resources','资源设置',opened)
    if opened:
        r.add('','资源目录',20)
        r.add('settings:folder:ai_install_location',prefs.ai_install_location or '选择资源目录…',30,enabled=not locked)
        r.add('','自动识别已有资源，下载和安装均使用此目录。',20)
        r.add('settings:install','选择资源包自动安装',34,primary=True,enabled=not locked)
        if _connection.get('detail'): r.add('',_connection['detail'],20)
        for feature,candidates in _connection.get('ambiguous',{}).items():
            r.add('',install_plan.FEATURES.get(feature,dict(label=feature))['label']+' · 请选择',20)
            for index,path in enumerate(candidates):
                r.add(f'settings:pick:{feature}:{index}',path,28,enabled=not locked)
        if session.get('detail'): r.add('',session['detail'],23)
        for item in session.get('skipped',[]):
            r.add('',install_plan.FEATURES[item['feature']]['label']+' · 未安装',20)
            r.add('',item['reason'],20)
        running=data_paths.INSTALLING and not optional_install.running()
        if running:
            if session.get('total'):
                rows.append(dict(kind='settings_progress',key='',text=session.get('detail','检查文件'),
                    fraction=min(1,session.get('completed',0)/session['total']),rect=(12,r.y,r.w,24)));r.y+=30
            r.add('','已用 %.1fs'%(time.time()-session.get('started_at',time.time())),20)
            if session.get('status') not in {'COMPONENT','FETCH_COMPONENT'}: r.add('settings:cancel','取消安装',27)
        elif session.get('status') in {'FAILED','INTERRUPTED','CANCELLED','NEEDS_COMPONENT','RESTART_REQUIRED'}:
            r.add('settings:resume','继续 / 重试缺少的组件',27,enabled=not locked)
            r.add('settings:install_log','导出安装日志',27)
        if session.get('status')=='NEEDS_COMPONENT': r.add('settings:component','选择 / 安装官方运行组件…',27,enabled=not locked)
        optional=optional_install.STATE
        if optional.get('detail'): r.add('',optional['detail'],23)
        if optional_install.running():
            rows.append(dict(kind='settings_progress',key='',text=optional.get('detail',''),
                fraction=optional.get('fraction',0.),rect=(12,r.y,r.w,24)));r.y+=30
            if optional.get('total_bytes'):
                r.add('','已处理 %.2f / %.2f GB' % (optional.get('completed_bytes',0)/1e9,optional['total_bytes']/1e9),20)
            r.add('settings:optional_cancel','取消新增引擎安装',27)
    r.header('settings:fold:advanced','高级设置',page['advanced'])
    if page['advanced']:
        r.add('','计算设备',20)
        mode='AUTO' if prefs.gpu_policy_version<2 else 'GPU' if prefs.ai_use_gpu else 'CPU'
        r.group([('settings:device:AUTO','自动',mode=='AUTO'),('settings:device:GPU','GPU',mode=='GPU'),
                 ('settings:device:CPU','CPU',mode=='CPU')],enabled=not locked)
        r.add('settings:preload','预加载 · '+('开启' if prefs.ai_preload else '关闭'),27,enabled=not locked)
        r.header('settings:fold:paths','资源位置',page['paths'])
        if page['paths']:
            for key,path in roots(prefs).items():
                r.add('',next((f['label'] for f in features if f['key']==key),'TripoSR · 旧资源'),20)
                r.add('settings:path:'+key,path or '未连接',27)
            for item in _extra.values():
                r.add('',item['label'],20)
                r.add('',item.get('root') or '未连接',27)
            r.add('settings:connect','重新连接已有资源',27,enabled=not locked)
        r.header('settings:fold:maintenance','诊断与维护',page['maintenance'])
        if page['maintenance']:
            for action,label in [('refresh','刷新文件状态'),('jobs','任务 / 检查日志'),('diagnostic','导出诊断'),
                                 ('data','数据位置…'),('clean','清理缓存…')]:
                r.add('settings:'+action,label,27,enabled=not locked or action in {'jobs','diagnostic'})
    r.header('settings:fold:plugin','插件管理',page['plugin'])
    if page['plugin']:
        r.add('settings:native','Blender 插件管理',27)
        r.add('settings:remove','Remove',27,enabled=not locked)
    if locked:r.add('','任务进行中，资源和设备设置暂不可改。',22)
    return rows,r.y+6


def select_resource_root(prefs, folder):
    """One user-facing root owns detection, new installs and manual downloads."""
    from . import runtime_locations
    from .runtime import resource_library
    from .runtime.mesh_asset import no_links
    require_idle()
    root=no_links(Path(bpy.path.abspath(folder)).absolute())
    if root==root.parent:raise ValueError('请选择具体资源文件夹，不要选择整个磁盘')
    selections=resource_library.read(root,relocate=True)
    if selections is None:
        found=resource_discovery.discover(root,{},runtime_locations.valid) if root.is_dir() else dict(selected={},ambiguous={})
        if found['ambiguous']:raise ValueError('此目录存在多套同类资源，请选择一套完整资源的总目录')
        selections=found['selected']
    direct=any((root/name).exists() for name in ('resource-manifest.json','INSTALLED','development-runtime.json','engine'))
    native=selections.get('generate',str(root if direct else root/install_plan.FEATURES['generate']['folder']))
    runtime_locations.RESTORING=True
    try:
        # Missing components get an internal destination under the same root.
        # Existing files elsewhere are retained, but are no longer silently used.
        prefs.runtime_root=selections.get('base',str(root/install_plan.FEATURES['base']['folder']))
        prefs.pro_runtime_root=selections.get('pro',str(root/install_plan.FEATURES['pro']['folder']))
        prefs.ai_install_location=str(root)
    finally:runtime_locations.RESTORING=False
    connect(prefs,dict(selections,generate=native))
    _connection.clear();_connection.update(detail='已识别现有资源；下载和安装均使用此目录',root=str(root))
    return selections


def connect(prefs, selections):
    from . import runtime_locations
    from .runtime import resource_library
    require_idle()
    if 'generate' in selections:
        from .generate_0250 import portable,server_stop
        portable.connect(selections['generate']);server_stop()
    core={k:v for k,v in selections.items() if k in runtime_locations.records.OWNERS}
    if core: runtime_locations.records.remember(core,runtime_locations.valid)
    runtime_locations.RESTORING=True
    try:
        for key,path in selections.items(): setattr(prefs,resource_library.FIELDS[key],path)
    finally: runtime_locations.RESTORING=False
    bpy.ops.wm.save_userpref(); refresh(prefs)


def check(feature):
    from . import ai_jobs
    require_idle(); prefs=ai_jobs.preferences()
    from .runtime import resource_library
    if feature=='generate':
        resource_library.verify(feature,prefs.engine_dir);refresh(prefs);return
    if feature in resource_library.LABELS:
        resource_library.verify(feature,bpy.path.abspath(getattr(prefs,resource_library.FIELDS[feature])))
        refresh(prefs)
        return
    path=roots(prefs)[feature]
    if feature=='paint':
        from . import install_wizard
        prefs.ai_install_migrate=False
        for key in install_plan.FEATURES:setattr(prefs,'install_'+key,key in {'hunyuan','paint'})
        return install_wizard.begin(prefs)
    options=dict(runtime_root=path,verify_only=True)
    if feature!='base': options[{'pro':'moge3','triposr':'triposr','hunyuan':'hunyuan'}[feature]]=True
    else: options['upscale']=True
    return ai_jobs.enqueue('prepare_background' if feature=='base' else 'prepare_runtime',**options)


def activate(context,key):
    if not key.startswith('settings:'): return False
    from . import ai_jobs, install_wizard, gpu_policy, runtime_status
    prefs=ai_jobs.preferences(); page=state(context); action=key[len('settings:'):]
    if action.startswith('pref_fold:'):
        from .generate_0250 import card
        key=action.split(':',1)[1]
        opened=set(prefs.ui_sections.split(','))-{''}
        opened.symmetric_difference_update({key})
        prefs.ui_sections=','.join(sorted(opened));card._state['open']=opened
        bpy.ops.wm.save_userpref()
    elif action=='back': navigate(context,'back')
    elif action.startswith('fold:'):
        name=action.split(':')[1]
        current=page[name]
        if current is None:
            current=not any(f['installed'] for f in feature_rows(prefs)) or install_wizard.STATE.get('status') not in {None,'READY'}
        page[name]=not current
    elif action.startswith('branch:'): page['branch']=action.split(':')[1]
    elif action.startswith('need:'):
        page.update(resources=True,branch='install')
    elif action=='account': bpy.ops.isb.settings_detail('INVOKE_DEFAULT',section='account')
    elif action=='support': bpy.ops.isb.copy_support_contact()
    elif action.startswith('folder:'): require_idle(); bpy.ops.isb.settings_folder('INVOKE_DEFAULT',field=action.split(':')[1])
    elif action=='connect': require_idle(); bpy.ops.isb.settings_folder('INVOKE_DEFAULT',field='connect')
    elif action.startswith('pick:'):
        _,feature,index=action.split(':'); path=_connection['ambiguous'][feature][int(index)]
        connect(prefs,{feature:path}); del _connection['ambiguous'][feature]
    elif action=='install': require_idle(); bpy.ops.isb.choose_ai_folder('INVOKE_DEFAULT')
    elif action=='optional_install': require_idle(); bpy.ops.isb.install_optional_resources('INVOKE_DEFAULT')
    elif action=='optional_cancel': bpy.ops.isb.cancel_optional_resources()
    elif action=='resume': require_idle(); install_wizard.install_from_folder(prefs,prefs.ai_bundle_folder)
    elif action=='cancel': bpy.ops.isb.cancel_ai_install()
    elif action=='component': require_idle(); bpy.ops.isb.install_system_component('INVOKE_DEFAULT')
    elif action=='install_log': bpy.ops.isb.export_install_log('INVOKE_DEFAULT')
    elif action.startswith('check:'): check(action.split(':')[1])
    elif action.startswith('device:'):
        require_idle(); value=action.split(':')[1]
        if value=='AUTO': prefs.gpu_policy_version=0; gpu_policy.detect_after_register()
        else: prefs.ai_use_gpu=value=='GPU'
        runtime_status.clear_cache(); refresh(prefs); bpy.ops.wm.save_userpref()
    elif action=='preload': require_idle(); prefs.ai_preload=not prefs.ai_preload; bpy.ops.wm.save_userpref()
    elif action.startswith('path:'): bpy.ops.isb.settings_detail('INVOKE_DEFAULT',section=action)
    elif action=='data':
        require_idle();bpy.ops.isb.settings_detail('INVOKE_DEFAULT',section='data')
    elif action=='native':
        bpy.ops.isb.open_settings('EXEC_DEFAULT',native=True)
    elif action=='remove': require_idle(); bpy.ops.isb.remove_addon('INVOKE_DEFAULT')
    elif action=='refresh': require_idle(); refresh(prefs)
    elif action=='jobs': bpy.ops.isb.sidebar_details('INVOKE_DEFAULT',section='jobs')
    elif action=='diagnostic': bpy.ops.isb.export_diagnostic('INVOKE_DEFAULT')
    elif action=='clean': require_idle(); bpy.ops.isb.clean_task_cache('INVOKE_DEFAULT')
    return True


class ISB_OT_settings_action(bpy.types.Operator):
    bl_idname='isb.settings_action'; bl_label='设置操作'
    action:StringProperty()
    def execute(self,context):
        try: activate(context,self.action)
        except (OSError,ValueError,RuntimeError,KeyError) as exc:
            self.report({'ERROR'},str(exc));return {'CANCELLED'}
        return {'FINISHED'}


class ISB_OT_settings_folder(bpy.types.Operator):
    bl_idname='isb.settings_folder';bl_label='选择资源文件夹'
    directory:StringProperty(subtype='DIR_PATH')
    field:StringProperty()
    def invoke(self,context,event):
        require_idle()
        from . import ai_jobs
        self.directory=ai_jobs.preferences().ai_install_location
        context.window_manager.fileselect_add(self);return {'RUNNING_MODAL'}
    def execute(self,context):
        from . import ai_jobs, runtime_locations
        try:
            require_idle(); prefs=ai_jobs.preferences()
            if self.field=='connect':
                select_resource_root(prefs,self.directory)
            elif self.field in ('trellis2_runtime_root','flux_runtime_root'):
                path=bpy.path.abspath(self.directory)
                if self.field=='trellis2_runtime_root':
                    from .runtime.trellis2_prepare import verify_runtime
                    verify_runtime(path,metadata_only=True)
                else:
                    from .runtime.flux_runtime import verify
                    verify(path)
                setattr(prefs,self.field,path);bpy.ops.wm.save_userpref()
            elif self.field=='ai_install_location':
                select_resource_root(prefs,self.directory)
            else: raise ValueError('未知资源位置')
        except (OSError,ValueError,RuntimeError) as exc:
            self.report({'ERROR'},str(exc));return {'CANCELLED'}
        return {'FINISHED'}


class ISB_OT_settings_detail(bpy.types.Operator):
    bl_idname='isb.settings_detail';bl_label='OcTap Image3D'
    section:StringProperty()
    def invoke(self,context,event):return context.window_manager.invoke_popup(self,width=380)
    def execute(self,context):return {'FINISHED'}
    def draw(self,context):
        from . import ai_jobs, license_ui
        if self.section=='account':
            license_ui.draw_authorization(self.layout,context);license_ui.draw_support(self.layout)
        elif self.section=='data':
            from . import data_location_ui
            self.layout.enabled=not busy()
            data_location_ui.draw(self.layout)
        elif self.section.startswith('path:'):
            path=roots(ai_jobs.preferences())[self.section.split(':')[1]]
            self.layout.label(text=path or '未连接')
            if path:self.layout.operator('wm.path_open',text='打开文件夹').filepath=path


def draw_preferences(layout, context, prefs):
    from . import license_ui, install_wizard, generate_0250 as gen
    from .sidebar_sections import draw_remove
    from .generate_0250.card import _resource_name
    layout.operator_context='INVOKE_DEFAULT'
    actions=layout.row(align=True)
    actions.operator('isb.export_install_log',icon='EXPORT')
    draw_remove(actions,context)
    opened=set(prefs.ui_sections.split(','))
    def section(key,label):
        box=layout.box()
        box.operator('isb.settings_action',text=label,icon='TRIA_DOWN' if key in opened else 'TRIA_RIGHT',
                     emboss=False).action='settings:pref_fold:'+key
        return box if key in opened else None

    box=section('account','授权与设备')
    if box is not None:
        license_ui.draw_authorization(box,context)
        license_ui.draw_support(box)
    box=section('folder','资源目录')
    if box is not None:
        controls=box.column(align=True)
        controls.enabled=not busy()
        controls.operator('isb_gen250.pick_engine_dir',text=prefs.ai_install_location or '选择资源目录',icon='FILE_FOLDER')
        controls.operator('isb.choose_ai_folder',text='选择资源包自动安装',icon='IMPORT')
        view=gen.installation_view()
        if view['busy']:
            if view['fraction'] is None:
                box.label(text='%s · 已用 %d 秒'%(view['detail'],view['elapsed']))
            else:
                box.progress(factor=view['fraction'],text=view['detail'])
            if view['status'] not in {'COMPONENT','FETCH_COMPONENT'}:
                box.operator('isb.cancel_ai_install')
        elif view['status'] in {'FAILED','INTERRUPTED','NEEDS_COMPONENT','RESTART_REQUIRED'}:
            box.label(text=view['detail'],icon='INFO')
        for warning in view['skipped']:box.label(text=warning,icon='INFO')
        if view['skipped'] or view['status'] in {'FAILED','INTERRUPTED','NEEDS_COMPONENT'}:
            row=box.row();row.enabled=not view['busy']
            row.operator('isb.refresh_install',text='重新检测',icon='FILE_REFRESH')
    box=section('downloads','资源管理')
    if box is not None:
        root=gen.engine_dir()
        for group in gen.dl.groups():
            gid=group['id']
            state,have,total,_=gen.dl.status(root,gid)
            row=box.row(align=True)
            row.label(text=_resource_name(group['name']))
            row.label(text={'ready':'已安装','pending':'待完成','partial':'部分已下载','missing':'未安装'}[state])
            controls=row.row(align=True);controls.enabled=bool(root) and not busy()
            if state!='ready' or gen.dl.needs_repair(root,gid):
                controls.operator('isb_gen250.dl_get',text='下载' if not have else '修复').group=gid
            verify=controls.row(align=True);verify.enabled=bool(have)
            op=verify.operator('isb_gen250.dl_get',text='校验文件');op.group=gid;op.verify=True
            row.operator('isb_gen250.dl_page',text='手动下载').group=gid
        for key,label in (('base','Cutout3D · 基础'),('pro','Cutout3D · Pro')):
            installed=install_wizard.EXISTING.get(key,{}).get('installed')
            row=box.row(align=True);row.label(text=label);row.label(text='已安装' if installed else '未安装')
            controls=row.row(align=True);controls.enabled=not busy()
            if installed:
                controls.operator('isb.settings_action',text='校验文件').action='settings:check:'+key
            else:
                controls.operator('isb.choose_ai_folder',text='安装')
            row.operator('isb_gen250.cutout_downloads',text='手动下载').feature=key
    box=section('ui','界面外观')
    if box is not None:
        for prop in ('ui_font','ui_density','ui_accent','corner'):box.prop(prefs,prop,text='圆角' if prop=='corner' else prefs.bl_rna.properties[prop].name)
    box=section('performance','性能管理')
    if box is not None:
        gen.request_meters(context)
        for key,label in (('vram','显存'),('ram','内存'),('gpu','GPU'),('cpu','CPU')):
            value=gen._STATS.get(key)
            if value is None:box.label(text=label+'  —')
            elif isinstance(value,tuple):
                box.progress(factor=min(1.,value[0]/max(.001,value[1])),text='%s   %.1f / %.0f GB'%(label,*value))
            else:box.progress(factor=min(1.,value),text='%s   %d%%'%(label,round(100*value)))
        controls=box.row();controls.enabled=not busy()
        controls.operator('isb_gen250.clear_cache',text='清理缓存')
    box=section('advanced','高级设置')
    if box is not None:
        controls=box.column();controls.enabled=not busy()
        controls.prop(prefs,'ai_use_gpu');controls.prop(prefs,'ai_preload')
        for prop in ('paste_mode','edge_length','terrain_density','body_depth_assist','fine_outline','alpha_threshold','preserve_image_colors'):
            controls.prop(prefs,prop)
        controls.operator('isb.settings_action',text='数据位置').action='settings:data'
        box.operator('isb.settings_action',text='任务日志').action='settings:jobs'


def draw_native(layout,context):
    """The fallback uses the same model/actions, never a second settings store."""
    rows,_=specification(context,max(300,context.region.width if context.region else 320))
    for row in rows:
        line=layout.row();line.enabled=row.get('enabled',True)
        if row['key']: line.operator('isb.settings_action',text=row['text']).action=row['key']
        else: line.label(text=row['text'])


def clear():
    _pages.clear();_paint.clear();_component.clear();_connection.clear()


CLASSES=(ISB_OT_settings_action,ISB_OT_settings_folder,ISB_OT_settings_detail)
