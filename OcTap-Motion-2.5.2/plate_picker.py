"""Nonblocking source-panel selection for stacked and side-by-side videos."""
import hashlib
from pathlib import Path
import subprocess
import tempfile

import bpy
from bpy.props import EnumProperty, IntVectorProperty

from . import source_plate
from .storage import data_root

_pending = {}


def _source(scene):
    current = Path(bpy.path.abspath(scene.octap_motion.video_path)).resolve()
    if str(current) == scene.get('octap_plate_video'):
        original = Path(scene.get('octap_plate_original', ''))
        if original.is_file():
            return original
    return current


def _select(scene, original, target):
    scene['octap_plate_original'] = str(original)
    scene['octap_plate_video'] = str(target)
    scene.octap_motion.video_path = str(target)


def _release(row):
    process, log, temporary = row[3:]
    if process.poll() is None:
        process.kill()
        process.wait()
    log.close()
    temporary.cleanup()


def _poll():
    from .video_info import _redraw
    for key, row in list(_pending.items()):
        scene, selected, target, process, log, temporary = row
        try:
            active = (scene.octap_motion.video_path == selected and not scene.octap_motion.busy)
        except ReferenceError:
            active = False
        if active and process.poll() is None:
            continue
        try:
            if active:
                partial = Path(temporary.name) / 'crop.mp4'
                if process.returncode or not partial.is_file() or not partial.stat().st_size:
                    scene.octap_motion.status = '真人区域裁切失败，请检查裁切范围'
                else:
                    try:source_plate.publish(partial, target)
                    except FileExistsError:pass
                    _select(scene, _source(scene), target)
        except (OSError, RuntimeError, ValueError):
            if active:scene.octap_motion.status = '无法保存真人画面，请检查缓存目录'
        finally:
            _pending.pop(key, None)
            _release(row)
        _redraw()
    return .2 if _pending else None


def clear():
    if bpy.app.timers.is_registered(_poll):bpy.app.timers.unregister(_poll)
    for row in _pending.values():_release(row)
    _pending.clear()


def busy(scene):
    return scene.as_pointer() in _pending


class OM_OT_PickSourcePlate(bpy.types.Operator):
    bl_idname = 'octap_motion.pick_source_plate'
    bl_label = '选择真人画面'
    bl_description = '从拼接视频提取用于动作与镜头识别的区域'
    region: EnumProperty(name='识别区域', items=[
        ('FULL', '完整原片', ''), ('TOP', '上半幅', ''), ('BOTTOM', '下半幅', ''),
        ('LEFT', '左半幅', ''), ('RIGHT', '右半幅', ''), ('RECT', '自定义矩形', '')], default='TOP')
    rect: IntVectorProperty(name='X / Y / 宽 / 高', size=4, min=0, default=(0, 0, 640, 360))

    @classmethod
    def poll(cls, context):
        return bool(context.scene.octap_motion.video_path) and not context.scene.octap_motion.busy and not busy(context.scene)

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self, width=320)

    def draw(self, context):
        self.layout.prop(self, 'region')
        if self.region == 'RECT':self.layout.prop(self, 'rect')

    def execute(self, context):
        scene = context.scene
        original = _source(scene)
        if not original.is_file():
            self.report({'ERROR'}, '找不到原片')
            return {'CANCELLED'}
        if self.region == 'FULL':
            scene.octap_motion.video_path = str(original)
            return {'FINISHED'}
        try:
            rect = tuple(self.rect) if self.region == 'RECT' else ()
            source_plate.crop_filter(self.region, rect)
            stat = original.stat()
            stamp = repr((str(original), stat.st_size, stat.st_mtime_ns, self.region, rect))
            digest = hashlib.sha256(stamp.encode('utf-8')).hexdigest()[:24]
            cache = data_root() / 'cache/source-plates'
            cache.mkdir(parents=True, exist_ok=True)
            target = cache / f'{original.stem[:32]}-真人-{digest}.mp4'
            if target.is_file() and target.stat().st_size:
                _select(scene, original, target)
                return {'FINISHED'}
            temporary = tempfile.TemporaryDirectory(prefix='crop-', dir=cache)
            log = (Path(temporary.name) / 'ffmpeg.log').open('wb')
            try:
                cmd = source_plate.command(data_root(), original, Path(temporary.name) / 'crop.mp4', self.region, rect)
                process = subprocess.Popen(cmd, stdout=log, stderr=log, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            except Exception:
                log.close()
                temporary.cleanup()
                raise
            _pending[scene.as_pointer()] = (scene, scene.octap_motion.video_path, target, process, log, temporary)
            if not bpy.app.timers.is_registered(_poll):bpy.app.timers.register(_poll, first_interval=.2)
            return {'FINISHED'}
        except (OSError, RuntimeError, ValueError) as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}
