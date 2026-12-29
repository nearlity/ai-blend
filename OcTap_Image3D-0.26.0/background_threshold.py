"""Non-destructive, modal adjustment of a reference's continuous alpha.

The worker preserves 8-bit alpha, not logits. A threshold of .5 is identity;
adjusting cannot recover pixels whose original predicted alpha was zero.
Each modal session owns a new image. Undo changes the reference's image ID,
rather than relying on Blender to undo edits to an existing image's pixels.
"""
import hashlib
import math
from pathlib import PurePath
import time

import bpy
import numpy as np

RESULT_JOB = 'isb_background_result_job'
BASE_IMAGE = 'isb_background_mask_source'
THRESHOLD = 'isb_background_threshold'
PACKED_SHA = 'isb_background_result_sha'
DEFAULT_THRESHOLD = .5
_editors = []


def remap_alpha(alpha, threshold, out=None):
    """Shift the midpoint of continuous alpha; preserve its exact zero/one ends."""
    value = float(threshold)
    if not math.isfinite(value) or not 0. <= value <= 1.:
        raise ValueError('阈值必须在 0 到 1 之间')
    alpha = np.asarray(alpha, dtype=np.float32)
    if out is None:
        out = np.empty_like(alpha)
    if value == .5:
        np.copyto(out, alpha)
    elif value == 0.:
        np.greater(alpha, 0., out=out)
    elif value == 1.:
        np.greater_equal(alpha, 1., out=out)
    else:
        numerator = alpha * (1. - value)
        denominator = numerator + (1. - alpha) * value
        np.divide(numerator, denominator, out=out)
    return out


def mark_result(image, job_id):
    """Mark a newly loaded, packed AI result before assigning it to an object."""
    if image.packed_file is None:
        raise ValueError('去背景结果尚未打包')
    image[RESULT_JOB] = str(job_id)
    image[THRESHOLD] = DEFAULT_THRESHOLD
    if BASE_IMAGE in image:
        del image[BASE_IMAGE]
    image[PACKED_SHA] = hashlib.sha256(image.packed_file.data).hexdigest()


def legacy_result_path(filepath, job_id):
    """Match the old worker's job/output/asset-id/rgba.png, without disk I/O."""
    path = PurePath(filepath.replace('\\', '/'))
    return (path.name == 'rgba.png' and path.parent.parent.name == 'output'
            and path.parent.parent.parent.name == job_id)


def _matches_result(image, job_id):
    if not isinstance(image, bpy.types.Image) or image.packed_file is None or image.is_dirty:
        return False
    marked = image.get(RESULT_JOB)
    if marked is not None:
        return marked == job_id
    # Old releases packed the result but did not mark it. Its original path
    # survives saving/reopening even after the local task cache is removed.
    return legacy_result_path(image.filepath, job_id)


def _binding(reference):
    if (reference is None or reference.type != 'EMPTY' or reference.empty_display_type != 'IMAGE'
            or not isinstance(reference.get('isb_original_image'), bpy.types.Image)):
        raise ValueError('请先去背景')
    job_id = reference.get('isb_background_job', '')
    image = reference.data
    if not job_id or not _matches_result(image, job_id):
        raise ValueError('请先去背景')
    source = image.get(BASE_IMAGE, image)
    if (not _matches_result(source, job_id) or source.get(BASE_IMAGE) is not None
            or tuple(source.size) != tuple(image.size)):
        raise ValueError('去背景原遮罩已改变，请重新去背景')
    value = float(image.get(THRESHOLD, DEFAULT_THRESHOLD))
    if not math.isfinite(value) or not 0. <= value <= 1.:
        raise ValueError('去背景阈值无效')
    return image, source, value, job_id


def current_threshold(reference):
    """HUD helper: current/preview threshold, or None without a usable result."""
    for editor in _editors:
        if not editor.finished and editor.reference == reference:
            return editor.threshold
    try:
        return _binding(reference)[2]
    except (AttributeError, ReferenceError, TypeError, ValueError):
        return None


def inherit_upscaled_mask(reference, image, job_id):
    """Keep V editable after an upscale, without running segmentation again.

    RGB comes from the neural result. The original continuous alpha is resized
    separately, then the current threshold is reapplied from that new baseline.
    """
    try:
        _before, source, threshold, _job = _binding(reference)
    except ValueError:
        return None
    for candidate in (_before, source):
        digest = candidate.get(PACKED_SHA)
        if digest and hashlib.sha256(candidate.packed_file.data).hexdigest() != digest:
            raise ValueError('去背景原遮罩已改变，请重新去背景')
    from .reference_ai import _resize_crop
    width, height = image.size
    sw, sh = source.size
    source_pixels = np.empty(sw * sh * 4, dtype=np.float32)
    source.pixels.foreach_get(source_pixels)
    alpha = _resize_crop(source_pixels.reshape(sh, sw, 4)[:, :, 3:4], width, height)[:, :, 0].astype(np.float32)
    del source_pixels
    pixels = np.empty(width * height * 4, dtype=np.float32)
    image.pixels.foreach_get(pixels)
    pixels[3::4] = alpha.ravel()
    baseline = bpy.data.images.new('ISB 高清原遮罩', width, height, alpha=True)
    try:
        baseline.colorspace_settings.name = image.colorspace_settings.name
        baseline.alpha_mode = 'STRAIGHT'
        baseline.file_format = 'PNG'
        baseline['isb_owned_image'] = True
        baseline.pixels.foreach_set(pixels)
        baseline.pack()
        mark_result(baseline, job_id)
        remap_alpha(alpha.ravel(), threshold, out=pixels[3::4])
        image.pixels.foreach_set(pixels)
        image.update()
        image.pack()
        mark_result(image, job_id)
        image[BASE_IMAGE] = baseline
        image[THRESHOLD] = threshold
        return baseline
    except Exception:
        if image.get(BASE_IMAGE) == baseline:
            del image[BASE_IMAGE]
        if baseline.users == 0:
            bpy.data.images.remove(baseline)
        raise


class ISB_OT_background_threshold(bpy.types.Operator):
    bl_idname = 'isb.background_threshold'
    bl_label = '去背景阈值'
    bl_description = '按 V 后左右调节，左键或 Enter 确认，Esc 或 V 取消'
    bl_options = {'UNDO', 'BLOCKING'}

    @classmethod
    def poll(cls, context):
        from .cutout_tool import tool_active
        return context.mode == 'OBJECT' and context.area and context.area.type == 'VIEW_3D' and tool_active(context)

    def invoke(self, context, event):
        self.finished = False
        self.reference = self.before_image = self.source_image = self._preview = None
        self._pixels = self._alpha = None
        self.area, self.workspace = context.area, context.workspace
        try:
            from .cutout_tool import target, _editors as tool_editors
            if tool_editors:
                raise ValueError('请先完成当前调整')
            self.reference = target(context)
            self.before_image, self.source_image, self.previous_threshold, self.job_id = _binding(self.reference)
            if self.reference.library or self.reference.override_library:
                raise ValueError('请先将对象转为本地')
            self.object_uid = self.reference.session_uid
            width, height = self.source_image.size
            if min(width, height) < 1 or width * height > 16777216:
                raise ValueError('图片尺寸超过处理预算')
            for image in (self.before_image, self.source_image):
                digest = image.get(PACKED_SHA)
                if digest and hashlib.sha256(image.packed_file.data).hexdigest() != digest:
                    raise ValueError('去背景原遮罩已改变，请重新去背景')
            self._pixels = np.empty(width * height * 4, dtype=np.float32)
            self.source_image.pixels.foreach_get(self._pixels)
            self._alpha = self._pixels[3::4].copy()
            if not np.isfinite(self._pixels).all() or np.any((self._alpha < 0.) | (self._alpha > 1.)):
                raise ValueError('去背景图片像素无效')
            self.threshold = self.previous_threshold
            self.previous_x = event.mouse_x
            self._last_preview = 0.
            _editors.append(self)
            tool_editors.append(self)
            context.window_manager.modal_handler_add(self)
            self._status()
            return {'RUNNING_MODAL'}
        except Exception as exc:
            self.cancel(context)
            self.report({'WARNING'}, str(exc))
            return {'CANCELLED'}

    def _status(self):
        self.workspace.status_text_set(f'去背景 {self.threshold:.3f} · 左右调整 · 左键/Enter 确认 · Esc/V 取消')

    def _valid(self, context):
        return (self.reference.session_uid == self.object_uid and context.mode == 'OBJECT'
                and self.reference.name in context.view_layer.objects
                and self.reference.get('isb_background_job') == self.job_id
                and self.reference.data == (self._preview if self._preview is not None else self.before_image))

    def _apply(self, *, force=False):
        now = time.monotonic()
        if not force and now - self._last_preview < 1. / 30.:
            return
        if self._preview is None:
            width, height = self.source_image.size
            self._preview = bpy.data.images.new('ISB 去背景阈值', width, height, alpha=True,
                                                float_buffer=self.source_image.is_float)
            self._preview.colorspace_settings.name = self.source_image.colorspace_settings.name
            self._preview.alpha_mode = 'STRAIGHT'
            self._preview.file_format = 'PNG'
            self._preview['isb_owned_image'] = True
        # Only alpha is rewritten, always from the immutable source array.
        remap_alpha(self._alpha, self.threshold, out=self._pixels[3::4])
        self._preview.pixels.foreach_set(self._pixels)
        self._preview.update()
        self.reference.data = self._preview
        self.reference.update_tag()
        self.area.tag_redraw()
        self._last_preview = now

    def finish(self):
        if self.finished:
            return
        self.finished = True
        from .cutout_tool import _editors as tool_editors
        if self in tool_editors:
            tool_editors.remove(self)
        if self in _editors:
            _editors.remove(self)
        self._pixels = self._alpha = None
        self._preview = None
        try:
            self.workspace.status_text_set(None)
            self.area.tag_redraw()
        except (AttributeError, ReferenceError):
            pass

    def cancel(self, context):
        if self.finished:
            return
        try:
            # Do not overwrite a newer AI result or a user's externally changed
            # image if the target was replaced while this modal was running.
            if self._preview is not None:
                try:
                    if self.reference.data == self._preview:
                        self.reference.data = self.before_image
                        self.reference.update_tag()
                except (AttributeError, ReferenceError):
                    pass
                if self._preview.users == 0:
                    bpy.data.images.remove(self._preview)
                self._preview = None
        finally:
            self.finish()

    def modal(self, context, event):
        if self.finished:
            return {'CANCELLED'}
        try:
            if not self._valid(context):
                raise ValueError('参考图已改变，已取消调整')
            if ((event.type in {'ESC', 'RIGHTMOUSE', 'V'} and event.value == 'PRESS'
                 and not getattr(event, 'is_repeat', False))
                    or event.type == 'WINDOW_DEACTIVATE'):
                self.cancel(context)
                return {'CANCELLED'}
            if event.type == 'MOUSEMOVE':
                step = .0002 if event.shift else .002
                self.threshold = min(1., max(0., self.threshold + (event.mouse_x - self.previous_x) * step))
                self.previous_x = event.mouse_x
                if self.threshold != self.previous_threshold or self._preview is not None:
                    self._apply()
                self._status()
            elif event.type in {'LEFTMOUSE', 'RET', 'NUMPAD_ENTER'} and event.value == 'PRESS':
                if abs(self.threshold - self.previous_threshold) < 1e-7:
                    self.cancel(context)
                    return {'CANCELLED'}
                self._apply(force=True)
                self._preview.pack()
                if self._preview.packed_file is None:
                    raise ValueError('去背景图片打包失败')
                mark_result(self._preview, self.job_id)
                self._preview[BASE_IMAGE] = self.source_image
                self._preview[THRESHOLD] = self.threshold
                self.finish()
                return {'FINISHED'}
            return {'RUNNING_MODAL'}
        except Exception as exc:
            self.cancel(context)
            self.report({'WARNING'}, str(exc))
            return {'CANCELLED'}


CLASSES = (ISB_OT_background_threshold,)
