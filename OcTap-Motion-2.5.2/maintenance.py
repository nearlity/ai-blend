"""Explicit maintenance commands used by extension preferences."""
import os
from pathlib import Path
import time
import bpy
from . import asset_library, asset_queue, jobs, library_actions, preferences
from .storage import data_root, read_json

ACTIONS={'OPEN_SETTINGS','OPEN_RESOURCE_SETUP','REGISTER_LIBRARY','OPEN_LIBRARY','REBUILD_INDEX','REBUILD_THUMBNAILS',
         'MIGRATE_LIBRARY','TRASH_ASSET','TRASH_BROWSER','RESTORE_LAST','SAVE_ASSET','ASSET_APPLY',
         'SHOW_SHELF','SELF_CHECK','CLEAN_CACHE','RIG_ASSISTANT','RIG_RETURN','CANCEL_RIG_RETURN','RETRY_LIBRARY','CANCEL_LIBRARY'}

def execute(action,context):
    if action not in ACTIONS:return False
    s=context.scene.octap_motion
    root=library_actions.root(context)
    if action=='OPEN_RESOURCE_SETUP':
        prefs=preferences.settings(context)
        prefs.resource_management_expanded=True
        prefs.resource_setup_mode='INSTALL'
        s.source_mode='SETTINGS';s.sidebar_settings=False
        s.status='选择资源包或已有资源目录'
    elif action=='OPEN_SETTINGS':
        s.source_mode='SETTINGS';s.sidebar_settings=False
    elif action=='REGISTER_LIBRARY':
        asset_library.migrate_trash_previews(root=root)
        preferences.register_asset_library(context);s.status='动作库已显示'
    elif action=='OPEN_LIBRARY':root.mkdir(parents=True,exist_ok=True);os.startfile(str(root))
    elif action=='ASSET_APPLY':library_actions.preview(context)
    elif action=='SAVE_ASSET':library_actions.save_current(context)
    elif action=='REBUILD_INDEX':
        asset_library.rebuild_index(root=root);library_actions.refresh(context);s.status='索引已重建'
    elif action=='REBUILD_THUMBNAILS':
        count=len(asset_library.rebuild_thumbnails(root=root))
        library_actions.start_queue(context);s.library_status=f'缩略图重建：{count} 项'
    elif action=='MIGRATE_LIBRARY':
        result=asset_library.migrate_legacy(root=root)
        library_actions.start_queue(context);s.library_status='旧库已加入迁移队列'
    elif action=='TRASH_ASSET':
        entry=library_actions._selected(context)
        asset_library.trash(entry['id'],root=root)
        library_actions.refresh(context);s.status='已移到回收站'
    elif action=='TRASH_BROWSER':
        folder=root/'_trash';folder.mkdir(parents=True,exist_ok=True);os.startfile(str(folder))
    elif action=='RESTORE_LAST':
        folders=sorted((p for p in (root/'_trash').glob('*/record.json') if any((p.parent/name).is_file() for name in ('asset.blend.trash','asset.blend'))),key=lambda p:p.stat().st_mtime,reverse=True)
        if not folders:raise ValueError('回收站为空')
        asset_library.restore(folders[0].parent.name,root=root)
        library_actions.refresh(context);s.status='已恢复最近删除的动作'
    elif action=='RETRY_LIBRARY':
        for request in asset_library.pending(root=root,statuses=('failed','cancelled')):
            asset_library.retry(request['id'],root=root)
        library_actions.start_queue(context);s.library_status='继续处理待入库文件'
    elif action=='CANCEL_LIBRARY':
        asset_queue.cancel(root);s.library_status='已暂停入库'
    elif action=='SHOW_SHELF':
        from . import library_sidebar
        library_sidebar.show_catalog(context, '')
        s.status=''
    elif action=='SELF_CHECK':
        from .operators import _launch
        folder=jobs.new_job('compatibility',{})
        command=[bpy.app.binary_path,'--background','--factory-startup','--disable-autoexec','--python-exit-code','1',
                 '--python',Path(__file__).with_name('compat_worker.py'),'--','--job',folder/'job.json']
        _launch(context,folder,command)
    elif action=='CLEAN_CACHE':
        # Only derived retarget cache; original assets, body inference and models stay.
        if s.busy or any(t.get('lane')=='library' for t in jobs._running.values()):
            raise ValueError('请等待当前任务完成')
        cache=(data_root()/'cache/retarget').resolve()
        if cache.is_dir():
            destination=data_root()/'_trash'/('retarget-'+time.strftime('%Y%m%d_%H%M%S'))
            destination.parent.mkdir(parents=True,exist_ok=True)
            cache.rename(destination)
        s.status='适配缓存已移入回收站'
    elif action=='RIG_RETURN':
        from .rig_assistant import import_ready
        import_ready(context)
    elif action=='CANCEL_RIG_RETURN':
        from .rig_assistant import cancel
        cancel();s.status='已停止接收绑定角色'
    elif action=='RIG_ASSISTANT':
        def draw(menu,unused):
            from .ui import button
            button(menu.layout,'导出上传副本','PREPARE_UPLOAD','EXPORT')
            button(menu.layout,'打开 Mixamo','CONNECT','URL')
            menu.layout.label(text='网页绑定后下载 With Skin')
            button(menu.layout,'接收绑定角色','WATCH','IMPORT')
            button(menu.layout,'回导已接收角色','RIG_RETURN','ARMATURE_DATA')
            button(menu.layout,'停止接收绑定','CANCEL_RIG_RETURN','CANCEL')
            from .ui import file_button
            file_button(menu.layout,'回导角色','CHARACTER','IMPORT')
            button(menu.layout,'测试变形','TEST_POSE','PLAY')
        context.window_manager.popup_menu(draw,title='Mixamo 绑定助手',icon='ARMATURE_DATA')
    return True
