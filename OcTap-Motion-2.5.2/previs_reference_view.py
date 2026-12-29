"""Timeline-synchronised original footage in the previs viewport."""
import os
import shutil
import subprocess
import tempfile
import atexit
import inspect
import time
from collections import OrderedDict
from contextlib import suppress
from functools import lru_cache
from pathlib import Path

import numpy as np

import bpy
from bpy.app.handlers import persistent

from . import previs_project, render_reference, viewport_notice

_streams = {}
_waiting = set()
_missing = set()
_handle = None
# The overlay shader applies the display transfer. Upload linear RGB once.
_srgb = np.arange(256, dtype=np.float32) / 255
_linear = np.where(_srgb <= .04045, _srgb / 12.92, ((_srgb + .055) / 1.055) ** 2.4)
_hidden = getattr(subprocess, 'CREATE_NO_WINDOW', 0)


@lru_cache(maxsize=4)
def _ffmpeg(python):
    # The standalone offline runtime can put its site-packages beside python.exe.
    for root in (python.parent, python.parent.parent):
        binaries = root / 'Lib/site-packages/imageio_ffmpeg/binaries'
        for path in binaries.glob('ffmpeg-*.exe'):
            if path.is_file():
                return str(path)
    return shutil.which('ffmpeg')


class MovieFrames:
    """Small raw-video pages, decoded by child processes, owned by one viewport scene."""
    def __init__(self, path, fps, size, runtime_python, *, exposure_indexed=False):
        self.exposure_indexed = exposure_indexed
        self.path, self.fps, self.size = path, fps, size
        self.stride = size[0] * size[1] * 4
        self.span = max(12, min(36, round(fps)))
        self.exe = _ffmpeg(runtime_python)
        self.python = runtime_python
        self.check_decoder_at = time.monotonic() + 5.
        self.retries = OrderedDict()
        self.error = '' if self.exe else '找不到 FFmpeg，请检查本地视频资源'
        self.temp = None
        self.pages = OrderedDict()
        self.texture = None
        self.texture_index = None

    @staticmethod
    def _stop(proc):
        if proc.poll() is None:
            proc.kill()
        proc.wait()

    def _discard(self, base):
        page = self.pages.pop(base, None)
        if page:
            self._stop(page[0])
            with suppress(OSError):
                page[1].unlink(missing_ok=True)

    def close(self):
        for proc, _ in self.pages.values():
            self._stop(proc)
        self.pages.clear()
        if self.temp:
            with suppress(OSError):
                self.temp.cleanup()

    def _page(self, base):
        page = self.pages.get(base)
        if page:
            self.pages.move_to_end(base)
            return page
        while len(self.pages) >= 3:
            self._discard(next(iter(self.pages)))
        if self.temp is None:
            self.temp = tempfile.TemporaryDirectory(prefix='octap-reference-')
        path = Path(self.temp.name) / f'{base}.rgba'
        path.parent.mkdir(exist_ok=True)
        start = max(0., (base - .25) / self.fps)
        width, height = self.size
        # The sub-frame lead avoids rounding the requested frame into the next one.
        cmd = [self.exe, '-nostdin', '-v', 'error', '-threads', '2']
        filters = []
        if self.exposure_indexed:
            filters.append(f'trim=start_frame={base}')
        else:
            cmd += ['-ss', f'{start:.9f}']
        filters.extend([f'scale={width}:{height}:flags=bilinear','vflip'])
        cmd += ['-i', self.path, '-map', '0:v:0', '-an', '-sn', '-dn', '-vsync', '0',
               '-vf', ','.join(filters), '-filter_threads', '1',
               '-frames:v', str(self.span), '-pix_fmt', 'rgba', '-threads', '1',
               '-f', 'rawvideo', 'pipe:1']
        with path.open('wb') as output:
            proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=output,
                                    stderr=subprocess.DEVNULL, creationflags=_hidden)
        self.pages[base] = (proc, path)
        return self.pages[base]

    def _failed(self, base, reason='无法读取原片，请检查素材和临时目录', *, prefetch=False):
        self._discard(base)
        if not prefetch:
            self.error = reason
        # Back off a corrupt page even when the playhead is paused on it.
        delay = min(30., 4*self.retries.pop(base, (0., .125, ''))[1])
        self.retries[base] = (time.monotonic()+delay, delay, reason)
        if len(self.retries) > 6:
            self.retries.popitem(last=False)

    def _blocked(self, base):
        retry = self.retries.get(base)
        return retry is not None and time.monotonic() < retry[0]

    def ready(self, index):
        base = index - index % self.span
        page = self.pages.get(base)
        if not page:
            return False
        proc, path = page
        try:
            finished = proc.poll() is not None
            if path.stat().st_size >= (index - base + 1) * self.stride:
                return True
            if finished:
                self._failed(base, '无法解码当前原片帧')
        except OSError:
            self._failed(base)
        return False

    def redraw_due(self, index):
        if not self.exe:
            return time.monotonic() >= self.check_decoder_at
        base = index - index % self.span
        return self.ready(index) or (base not in self.pages and not self._blocked(base))

    def frame(self, index):
        if not self.exe:
            if time.monotonic() < self.check_decoder_at:
                return None
            _ffmpeg.cache_clear()
            self.exe = _ffmpeg(self.python)
            self.check_decoder_at = time.monotonic()+5.
            if not self.exe:
                return None
        base = index - index % self.span
        if self._blocked(base):
            self.error = self.retries[base][2]
            return None
        self.error = ''
        try:
            _, path = self._page(base)
            if not self.ready(index):
                return None
            with path.open('rb') as src:
                src.seek((index-base)*self.stride)
                pixels = src.read(self.stride)
        except OSError:
            self._failed(base)
            return None
        if len(pixels) != self.stride:
            self._failed(base, '无法解码当前原片帧')
            return None
        self.retries.pop(base, None)
        if index-base >= self.span//3 and not self._blocked(base+self.span):
            try:
                self._page(base+self.span)
            except OSError:
                # An optional prefetch must not discard the valid current frame.
                self._failed(base+self.span, prefetch=True)
        return pixels


@lru_cache(maxsize=8)
def _movie(source, embedded, manifest, fallback_fps, fallback_size, replacement, manifest_epoch):
    raw = render_reference._document(embedded)
    if not raw and manifest:
        raw = render_reference._read_document(Path(bpy.path.abspath(manifest)))
    name = replacement or raw.get('source') or source
    if not name:
        return None
    path = bpy.path.abspath(name)
    width, height = raw.get('width') or fallback_size[0], raw.get('height') or fallback_size[1]
    scale = min(1., 480 / max(1, width), 300 / max(1, height))
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    return path, float(raw.get('fps') or fallback_fps), size, int(raw.get('frames') or 0), bool(raw.get('exposure_clock'))


@lru_cache(maxsize=16)
def _available(path, second):
    # A reconnected drive can recover without scrubbing or toggling the overlay.
    try:
        return Path(path).is_file()
    except OSError:
        return False


def _metadata(source, embedded, manifest, fallback_fps, fallback_size, replacement=''):
    second = int(time.monotonic())
    # Older projects may only have an external manifest. Don't cache its
    # absence indefinitely, or parse a modern project's embedded JSON on every tick.
    movie = _movie(source, embedded, manifest, fallback_fps, fallback_size, replacement,
                   second if manifest and not embedded else None)
    return movie if movie and _available(movie[0], second) else None


@lru_cache(maxsize=8)
def _expected_video(embedded):
    return render_reference._document(embedded).get('source_sha256')


def _key(scene):
    settings=scene.octap_motion
    override=getattr(settings,'render_reference_override','')
    replacement=override if override and render_reference.resolve(settings).get('path')==override else ''
    movie = _metadata(scene.octap_motion.video_path, scene.get('octap_previs_project', ''),
                     scene.get('octap_previs_result', ''), scene.render.fps / scene.render.fps_base,
                     (scene.render.resolution_x, scene.render.resolution_y), replacement)
    if movie and not replacement:
        digest=_expected_video(scene.get('octap_previs_project',''))
        if digest:
            from . import previs_resume
            if not previs_resume.matches(movie[0],digest):
                return None
    return (*movie, scene.as_pointer()) if movie else None


def _enabled(scene):
    return bool(scene and scene.octap_motion_shots.show_reference and previs_project.is_project(scene))


@lru_cache(maxsize=1)
def _display_options():
    from gpu_extras.presets import draw_texture_2d
    option = 'is_scene_linear_with_rec709_srgb_target'
    # Older Blender implicitly converts IMAGE draws in POST_PIXEL; newer
    # versions expose the same conversion as an explicit shader choice.
    return {option: True} if option in inspect.signature(draw_texture_2d).parameters else {}


def _draw():
    import gpu
    from gpu_extras.presets import draw_texture_2d
    from .runtime import runtime_python
    ctx = bpy.context
    if not _enabled(ctx.scene) or ctx.region is None:
        return
    key = _key(ctx.scene)
    if not key:
        _missing.add(ctx.scene.as_pointer())
        return
    frame = ctx.scene.frame_current - 1
    if frame < 0 or (key[3] and frame >= key[3]):
        return
    stream = _streams.get(key)
    if stream is None:
        stream = _streams[key] = MovieFrames(*key[:3], runtime_python(), exposure_indexed=key[4])
    width, height = stream.size
    if stream.texture_index != frame:
        pixels = stream.frame(frame)
        if pixels is None:
            _waiting.add((ctx.area.as_pointer(), key, frame))
            return
        values = _linear[np.frombuffer(pixels, dtype=np.uint8)]
        buf = gpu.types.Buffer('FLOAT', len(values), values)
        stream.texture = gpu.types.GPUTexture((width, height), format='RGBA16F', data=buf)
        stream.texture_index = frame
    scale = ctx.preferences.system.ui_scale
    left, bottom, right, top = viewport_notice.content_rect(ctx.area, ctx.region, ctx.space_data,
                                                          scale, sidebar_full=True)
    w = min((right-left)*.28, (top-bottom)*.25*width/height, 440*scale)
    if w < 42*scale:
        return
    h = w*height/width
    draw_texture_2d(stream.texture, (left+10*scale, top-10*scale-h), w, h, **_display_options())


def status(scene):
    key = _key(scene)
    if key is None:
        return '原片缺失或内容已更换'
    stream = _streams.get(key)
    frame = scene.frame_current - 1
    if not stream or stream.texture_index == frame:
        return ''
    if not stream.exe:
        return stream.error
    retry = stream.retries.get(frame - frame % stream.span)
    return retry[2] if retry else ''


def invalidate(scene):
    """Drop the old frame and pending requests after a source or path change."""
    _movie.cache_clear()
    _available.cache_clear()
    _ffmpeg.cache_clear()
    pointer = scene.as_pointer()
    _missing.discard(pointer)
    _waiting.difference_update([item for item in _waiting if item[1][-1] == pointer])
    for key in list(_streams):
        if key[-1] == pointer:
            _streams.pop(key).close()


def refresh(settings, context):
    scene = settings.id_data
    invalidate(scene)
    if context:
        for window in context.window_manager.windows:
            if window.scene == scene:
                for area in window.screen.areas:
                    if area.type == 'VIEW_3D':
                        area.tag_redraw()


def _tick():
    active = set()
    pending = set()
    missing = set()
    decoding = False
    for window in bpy.context.window_manager.windows:
        scene = window.scene
        if not _enabled(scene):
            continue
        key = _key(scene)
        if not key:
            missing.add(scene.as_pointer())
            if scene.as_pointer() not in _missing and any(k[-1] == scene.as_pointer() for k in _streams):
                for area in window.screen.areas:
                    if area.type == 'VIEW_3D':
                        area.tag_redraw()
            continue
        active.add(key)
        frame = scene.frame_current - 1
        for area in window.screen.areas:
            if area.type != 'VIEW_3D':
                continue
            if scene.as_pointer() in _missing:
                area.tag_redraw()
            token = (area.as_pointer(), key, frame)
            stream = _streams.get(key)
            if token in _waiting and stream:
                if stream.redraw_due(frame):
                    area.tag_redraw()
                else:
                    pending.add(token)
                    decoding = decoding or not stream.error
    for key in _streams.keys() - active:
        _streams.pop(key).close()
    _missing.clear()
    _missing.update(missing)
    # Retain requests for paused playheads while their first frame is loading.
    _waiting.intersection_update(pending)
    return .04 if decoding else .25


@persistent
def _reset(_unused=None):
    for stream in _streams.values():
        stream.close()
    _streams.clear()
    _waiting.clear()
    _missing.clear()
    _movie.cache_clear()
    _available.cache_clear()


def register():
    global _handle
    if not bpy.app.background and _handle is None:
        _handle = bpy.types.SpaceView3D.draw_handler_add(_draw, (), 'WINDOW', 'POST_PIXEL')
        bpy.app.handlers.load_pre.append(_reset)
        atexit.register(_reset)
        bpy.app.timers.register(_tick, persistent=True)


def unregister():
    global _handle
    if _handle is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_handle, 'WINDOW')
        bpy.app.handlers.load_pre.remove(_reset)
        atexit.unregister(_reset)
        if bpy.app.timers.is_registered(_tick):
            bpy.app.timers.unregister(_tick)
        _handle = None
    _reset()
