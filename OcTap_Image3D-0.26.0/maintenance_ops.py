"""Explicit local diagnostics and reversible cleanup of unused owned datablocks."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
import uuid

import bpy
from bpy.props import BoolProperty, StringProperty

from .error_reporting import report_error
from .maintenance_core import best_quality, cleanup_plan

_dismissed = set()


def suggestion():
    from .cutout_controls import quality_choices
    prefs, available, _reason = quality_choices()
    choice = best_quality(prefs.ai_depth_quality, available)
    key = (prefs.ai_depth_quality, choice, prefs.runtime_root, prefs.ai_use_gpu)
    return (choice if key not in _dismissed else None), key


def draw_suggestion(layout):
    choice, _key = suggestion()
    if choice:
        row = layout.row(align=True)
        row.label(text='最佳可用：' + {'PRO': 'Pro', 'HIGH': 'B', 'FAST': 'S'}[choice], icon='INFO')
        row.operator('isb.use_best_depth', text='使用最佳')
        row.operator('isb.dismiss_best_depth', text='', icon='X')


def self_check():
    from . import ai_jobs, runtime_status, gpu_policy
    from .ai_ops import effective_pro_root, effective_gen_root
    prefs = ai_jobs.preferences()
    paths = {'base': prefs.runtime_root, 'pro': effective_pro_root(prefs), 'gen': effective_gen_root(prefs)}
    checked = {}
    for name, value in paths.items():
        path = Path(bpy.path.abspath(value)).expanduser()
        parent = path
        while not parent.exists() and parent != parent.parent:
            parent = parent.parent
        checked[name] = {'path': str(path), 'exists': path.is_dir(), 'non_ascii': not str(path).isascii(),
                         'free_bytes': shutil.disk_usage(parent).free if parent.exists() else None}
    hardware = {}
    if not bpy.app.background:
        try:
            import gpu
            hardware = {'vendor': gpu.platform.vendor_get(), 'renderer': gpu.platform.renderer_get(),
                        'device': gpu.platform.device_type_get(), 'backend': gpu.platform.backend_type_get()}
        except (AttributeError, RuntimeError):
            hardware = {'status': '当前上下文无法读取显卡信息'}
    return {'blender': bpy.app.version_string, 'python': __import__('sys').version.split()[0],
            'viewport_gpu': hardware,

            'gpu_enabled': prefs.ai_use_gpu, 'gpu_status': gpu_policy.label(), 'paths': checked,
            'base': runtime_status.refresh_status(bpy.path.abspath(prefs.runtime_root)),
            'cuda_pro': runtime_status.refresh_pro_status(effective_pro_root(prefs)),
            'notes': ['刷新本机元数据与文件大小，不安装、不下载、不运行推理。',
                      '提供器可用性仍需现有环境完整校验或实际任务确认。',
                      '中文路径是兼容性检查项，不自动判定为失败。',
                      '其他显卡和电脑的实际推理仍需现场验收。']}


def inventory():
    items = []
    for kind, flag in (('images', 'isb_owned_image'), ('materials', 'isb_owned_material'), ('meshes', 'isb_owned_mesh')):
        for item in getattr(bpy.data, kind):
            if not item.get(flag):
                continue
            packed = getattr(item, 'packed_file', None)
            size = (int(item.size[0])*int(item.size[1])*16 if kind == 'images' else
                    len(item.vertices)*12+len(item.loops)*8 if kind == 'meshes' else 0)
            items.append({'type': kind, 'name': item.name, 'owned': True, 'users': item.users,
                          'uid': item.session_uid, 'fake_user': item.use_fake_user,
                          'library': bool(item.library or item.override_library),
                          'dirty': bool(getattr(item, 'is_dirty', False)), 'bytes': size,
                          'packed_hash': hashlib.sha256(bytes(packed.data)).hexdigest()
                          if packed and item.users == 0 else None})
    return cleanup_plan(items)


def _directory(value=''):
    path = Path(bpy.path.abspath(value)).expanduser() if value else Path(os.environ['LOCALAPPDATA'])/'ImageSceneBuilder'/'diagnostics'
    path = path.resolve()
    if any(part.lower() in {'dropbox', 'onedrive', '.git'} for part in path.parts):
        raise ValueError('请选择非同步的本地诊断目录')
    path.mkdir(parents=True, exist_ok=True)
    folder = path/(time.strftime('%Y%m%d-%H%M%S')+'-'+uuid.uuid4().hex[:8])
    folder.mkdir(exist_ok=False)
    return folder


def _diagnostic_selection(obj, include_original):
    from .geometry.cutout import decode_path
    if not getattr(getattr(obj, 'isb', None), 'managed', False) or obj.isb.source_image is None:
        return [], False
    if include_original:
        return [(0, 0), (1, 0), (1, 1), (0, 1)], True
    path = decode_path(obj.get('isb_path_uv', '[]'))
    if len(path) < 3:
        return [], False
    xs, ys = zip(*path)
    full = min(xs) <= .001 and min(ys) <= .001 and max(xs) >= .999 and max(ys) >= .999
    return path, not full


def _portable_self_check():
    data = self_check()
    result = {k: data[k] for k in ('blender', 'python', 'viewport_gpu', 'gpu_enabled')}
    result['paths'] = {name: {k: value[k] for k in ('exists', 'non_ascii', 'free_bytes')}
                       for name, value in data['paths'].items()}
    for group in ('base', 'cuda_pro'):
        result[group] = {name: {k: value[k] for k in ('state', 'installed', 'verified') if k in value}
                         for name, value in data[group].items()
                         if isinstance(value, dict) and 'state' in value}
    return result


def export_diagnostic(obj, directory='', include_original=False):
    from . import VERSION
    from .perspective_ops import selection_preview
    import numpy as np
    folder = _directory(directory)
    report = {'version': list(VERSION), 'self_check': _portable_self_check(), 'object': None,
              'image_policy': 'selected crop only; full source requires explicit checkbox'}
    if obj is not None and getattr(getattr(obj, 'isb', None), 'managed', False):
        # Keep source path lists and persistent IDs out of the portable object record.
        keys = ('isb_auto_strategy', 'isb_auto_confidence', 'isb_creation_seconds')
        report['object'] = {'kind': obj.isb.geometry_type,
                            'properties': {key: obj[key] for key in keys if key in obj}}
        image = obj.isb.source_image
        if image is not None:
            path, export_image = _diagnostic_selection(obj, include_original)
            if path and not export_image:
                report['crop'] = '选区覆盖全图；未导出预览'
            if export_image:
                rgb, rect = selection_preview(image, path, max_side=768)
                h, w = rgb.shape[:2]
                rgba = np.ones((h, w, 4), np.float32); rgba[:, :, :3] = rgb
                temporary = bpy.data.images.new('ISB Diagnostic Crop', width=w, height=h, alpha=True)
                try:
                    temporary.pixels.foreach_set(rgba.ravel())
                    temporary.filepath_raw = str(folder/'selection.png')
                    temporary.file_format = 'PNG'; temporary.save()
                finally:
                    bpy.data.images.remove(temporary)
                report['crop'] = {'rect': list(rect), 'file': 'selection.png'}
    (folder/'diagnostic.json').write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding='utf-8')
    return folder


class ISB_OT_use_best_depth(bpy.types.Operator):
    bl_idname = 'isb.use_best_depth'
    bl_label = '使用最佳可用深度'

    def execute(self, context):
        from .cutout_controls import quality_choices, apply_quality, DEPTH_PRESETS, redraw
        prefs, available, _reason = quality_choices()
        choice = best_quality(prefs.ai_depth_quality, available)
        if choice:
            apply_quality(prefs, next(item for item in DEPTH_PRESETS if item[0] == choice))
            redraw(context)
        return {'FINISHED'}


class ISB_OT_dismiss_best_depth(bpy.types.Operator):
    bl_idname = 'isb.dismiss_best_depth'
    bl_label = '本次不再提示'

    def execute(self, context):
        _dismissed.add(suggestion()[1])
        return {'FINISHED'}


class ISB_OT_self_check(bpy.types.Operator):
    bl_idname = 'isb.self_check'
    bl_label = '本机自检'

    def execute(self, context):
        try:
            folder = _directory()
            (folder/'self-check.json').write_text(json.dumps(self_check(), ensure_ascii=False, indent=2, default=str), encoding='utf-8')
            self.report({'INFO'}, '自检已保存：'+str(folder))
            return {'FINISHED'}
        except Exception as exc:
            report_error(self, exc); return {'CANCELLED'}


class ISB_OT_export_diagnostic(bpy.types.Operator):
    bl_idname = 'isb.export_diagnostic'
    bl_label = '导出诊断'
    directory: StringProperty(name='非同步目录（留空使用本地默认）', subtype='DIR_PATH')
    include_original: BoolProperty(name='允许导出原图全图预览', default=False, options={'SKIP_SAVE'})

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self, width=520)

    def draw(self, context):
        layout = self.layout
        layout.prop(self, 'directory')
        layout.prop(self, 'include_original')
        _, image = _diagnostic_selection(context.active_object, self.include_original)
        layout.label(text='导出文件：diagnostic.json' + ('、selection.png' if image else ''))
        if image:
            layout.label(text='图片内容：' + ('全图预览' if self.include_original else '选区预览'))

    def execute(self, context):
        try:
            folder = export_diagnostic(context.active_object, self.directory, self.include_original)
            self.report({'INFO'}, '诊断已导出：'+str(folder))
            return {'FINISHED'}
        except Exception as exc:
            report_error(self, exc); return {'CANCELLED'}


class ISB_OT_clean_plugin_data(bpy.types.Operator):
    bl_idname = 'isb.clean_plugin_data'
    bl_label = '清理插件数据'
    bl_description = '仅清理已无用户的插件图片、材质和网格；使用中的重复图片保留配方引用'
    bl_options = {'REGISTER', 'UNDO'}

    def invoke(self, context, event):
        self._plan = inventory()
        return context.window_manager.invoke_props_dialog(self, width=460)

    def draw(self, context):
        plan = getattr(self, '_plan', {'count': 0, 'bytes': 0})
        self.layout.label(text=f"可清理 {plan['count']} 项，估计 {plan['bytes']/1048576:.2f} MiB")
        self.layout.label(text='只删除无用户的插件数据；原图文件与使用中数据保持。')
        self.layout.label(text='确认后可用一次 Undo 还原。')

    def execute(self, context):
        from . import ai_jobs
        if any(job.get('status') in {'QUEUED', 'RUNNING', 'CANCELLING'} for job in ai_jobs.JOBS):
            self.report({'WARNING'}, '任务进行中，完成后再清理'); return {'CANCELLED'}
        # EXEC_DEFAULT is not a bypass for the review dialog.
        plan = getattr(self, '_plan', None)
        if plan is None:
            self.report({'WARNING'}, '请先打开清理预览并确认'); return {'CANCELLED'}
        current = {(item['type'], item['uid']) for item in inventory()['items']}
        for item in plan['items']:
            if (item['type'], item['uid']) in current:
                collection = getattr(bpy.data, item['type'])
                block = collection.get(item['name'])
                if block is not None and block.session_uid == item['uid'] and block.users == 0:
                    collection.remove(block)
        self.report({'INFO'}, '已清理无用户的插件数据，可撤销')
        return {'FINISHED'}


CLASSES = (ISB_OT_use_best_depth, ISB_OT_dismiss_best_depth, ISB_OT_self_check,
           ISB_OT_export_diagnostic, ISB_OT_clean_plugin_data)
