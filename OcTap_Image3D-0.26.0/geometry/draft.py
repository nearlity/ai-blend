"""Bounded image-plane selection drafts; no scene data, Blender or AI work."""
from __future__ import annotations

import math

import numpy as np

from .cutout import append_path_point, normalize_path, MAX_PATH_UV
from .drawing import primitive_path


class Draft:
    """One stroke, optional preview, and reversible affine edits in physical units.

    ``handle`` returns RUNNING, SUBMIT, CANCEL or NAVIGATE. The host owns the
    projection of pointer coordinates and is the only place that can submit.
    """
    def __init__(self, mode, point, width, height, *, perspective=False):
        if mode not in {'LASSO', 'POLYLINE', 'RECTANGLE', 'CIRCLE', 'ELLIPSE'}:
            raise ValueError('绘制方式无效')
        self.metric = np.asarray((width, height), dtype=np.float64)
        if not np.isfinite(self.metric).all() or np.any(self.metric <= 0):
            raise ValueError('参考图尺寸无效')
        self.mode, self.phase = mode, 'DRAW'
        self.perspective = bool(perspective)
        self.points = append_path_point([], point)
        self.anchor = self.cursor = tuple(self.points[0])
        self.down = True
        self.history = []
        self.revision = self.topology_revision = 0
        self.transform = None
        self.notice = ''
        self._release_gate = set()
        self._double_gate = False
        self._confirm_pointer = None
        self._preview_click = None
        self._held_keys = {'LEFTMOUSE'}
        self.pointer = None
        self._initial = self.snapshot()

    def snapshot(self):
        return (tuple(tuple(p) for p in self.points), self.anchor, self.cursor,
                self.phase, self.down)

    def _restore(self, snapshot):
        points, self.anchor, self.cursor, self.phase, self.down = snapshot
        self.points = list(points)
        self.revision += 1
        self.topology_revision += 1

    def _remember(self, snapshot):
        if not self.history or self.history[-1] != snapshot:
            self.history.append(snapshot)
            del self.history[:-64]

    def _changed(self, *, topology=True):
        self.revision += 1
        if topology:
            self.topology_revision += 1

    @property
    def preview_points(self):
        """Visible polyline including its live edge, without committing a point.

        A moving cursor only changes the overlay revision, not the fixed-path
        topology cache or undo history. There can be at most one extra preview
        point beyond the bounded committed path; submission still enforces
        the normal path budget. Affine edits display their transformed points.
        """
        if self.mode != 'POLYLINE' or self.phase != 'DRAW' or self.transform is not None:
            return self.points
        if len(self.points):
            if math.dist(self.points[-1], self.cursor) <= 1e-6:
                return self.points
            if len(self.points) >= 3 and math.dist(self.points[0], self.cursor) <= 1e-6:
                return self.points
        return [*self.points, self.cursor]

    def _set_cursor(self, point):
        if self.mode == 'POLYLINE' and self.phase == 'DRAW' and self.transform is None:
            # Keep the same finite, rounded coordinates as committed points.
            point = append_path_point([], point)[0]
            if point != self.cursor:
                self.cursor = point
                self._changed(topology=False)
        else:
            self.cursor = tuple(point)

    def _confirm_polyline(self, uv):
        if self.transform is not None:
            # The transform pointer is a control handle, not another vertex.
            if uv is not None:
                self._move_transform(uv)
            self._finish_transform()
        else:
            if uv is not None:
                self._set_cursor(uv)
            visible = self.preview_points
            if len(visible) > len(self.points):
                try:
                    committed = append_path_point(self.points, visible[-1])
                except ValueError as exc:
                    self.notice = str(exc)
                    self._release_gate.add('RIGHTMOUSE')
                    return 'RUNNING'
                self._remember(self.snapshot())
                self.points = committed
                self._changed()
        result = self._end_draw(False)
        if result != 'SUBMIT':
            self.down = False
            self._release_gate.add('RIGHTMOUSE')
        return result

    def _valid(self):
        try:
            normalize_path(self.points)
            return True
        except ValueError as exc:
            self.notice = str(exc)
            return False

    def _end_draw(self, preview):
        if not self._valid():
            if self.mode != 'POLYLINE':
                self.down = False
                self.phase = 'DONE'
                self._arm_tail()
            return 'RUNNING' if self.mode == 'POLYLINE' else 'CANCEL'
        self.down = False
        if preview:
            if self.mode != 'POLYLINE':
                initial = (*self._initial[:4], False)
                self._remember(initial)
            self.phase = 'PREVIEW'
            return 'RUNNING'
        self.phase = 'DONE'
        self._arm_tail()
        return 'SUBMIT'

    @property
    def pending_releases(self):
        """Held keys the host must consume after this modal draft submits."""
        return frozenset(self._release_gate)

    def _arm_tail(self):
        self._release_gate.update(self._held_keys)
        self._double_gate = True
        self._confirm_pointer = self.pointer
        self._preview_click = None

    def consume_tail(self, kind, value='PRESS', *, pointer=None, repeat=False):
        """Consume only the completed gesture's tail; never capture a new stroke.

        The host bounds its post-submit guard's lifetime and ends it on a new
        ordinary press. Releases of held keys remain owned until they arrive.
        """
        if kind in self._release_gate:
            if value == 'RELEASE':
                self._release_gate.remove(kind)
                self._held_keys.discard(kind)
            return True
        if repeat and value == 'PRESS' and kind in {'SPACE', 'G', 'S', 'R', 'RET', 'NUMPAD_ENTER'}:
            return True
        if pointer is not None and self._confirm_pointer is not None:
            if math.dist(pointer, self._confirm_pointer) > 4:
                self._double_gate = False
        if kind == 'LEFTMOUSE' and value == 'DOUBLE_CLICK' and self._double_gate:
            self._release_gate.add('LEFTMOUSE')
            return True
        return False

    def _begin_transform(self, kind, snapshot=None):
        if len(self.points) == 0:
            self.notice = '请先绘制选区'
            return
        values = np.asarray(self.points, dtype=np.float64)
        center = (values.min(axis=0) + values.max(axis=0)) * .5
        radial = (np.asarray(self.cursor) - center) * self.metric
        if kind in {'S', 'R'} and (np.linalg.norm(np.ptp(values,axis=0)) < 1e-12 or np.linalg.norm(radial) < 1e-10):
            self.notice = '请先绘制两个点，并将鼠标移离选区中心'
            return
        self.transform = dict(kind=kind, snapshot=self.snapshot() if snapshot is None else snapshot, values=values,
                              center=center, start=np.asarray(self.cursor), radial=radial,
                              anchor=np.asarray(self.anchor), cursor=np.asarray(self.cursor),
                              released=False)
        self.phase = 'SPACE' if kind == 'SPACE' else 'TRANSFORM'
        self._preview_click = None
        self.notice = ''

    def _move_transform(self, point):
        edit = self.transform
        point = np.asarray(point, dtype=np.float64)
        if edit['kind'] in {'G', 'SPACE'}:
            delta = point - edit['start']
            values = edit['values'] + delta
            anchor = edit['anchor'] + delta
        else:
            radial = (point - edit['center']) * self.metric
            if edit['kind'] == 'S':
                factor = max(1e-6, float(np.linalg.norm(radial) / np.linalg.norm(edit['radial'])))
                matrix = np.eye(2) * factor
            else:
                angle = math.atan2(radial[1], radial[0]) - math.atan2(edit['radial'][1], edit['radial'][0])
                co, si = math.cos(angle), math.sin(angle)
                matrix = np.array(((co, -si), (si, co)))
            values = ((edit['values'] - edit['center']) * self.metric) @ matrix.T / self.metric + edit['center']
            anchor = ((edit['anchor'] - edit['center']) * self.metric) @ matrix.T / self.metric + edit['center']
        if not np.isfinite(values).all() or np.max(np.abs(values)) > MAX_PATH_UV:
            self.notice = '变换范围过大'
            return
        # Keep an array while dragging: thousands of transient Python point
        # containers trigger periodic GC stalls in a live Blender process.
        self.points = values
        self.anchor = tuple(anchor)
        self.cursor = tuple(point)
        self._changed(topology=False)

    def _finish_transform(self, cancel=False):
        edit = self.transform
        if cancel:
            self._restore(edit['snapshot'])
        else:
            if isinstance(self.points, np.ndarray):
                self.points = [tuple(p) for p in self.points.tolist()]
            if tuple(self.points) != edit['snapshot'][0]:
                self._remember(edit['snapshot'])
            self.phase, self.down = edit['snapshot'][3:]
        # Polyline button release ends only that click, not the whole path.
        # Non-polyline mouse release submits before reaching this branch.
        if edit['released']:
            self.down = False
        self.transform = None

    def rebase_pointer(self, point):
        """Navigation changes the pointer ray, never the existing UV geometry."""
        self._preview_click = None
        point = tuple(point)
        if self.transform is not None:
            kind = self.transform['kind']
            original = self.transform['snapshot']
            released = self.transform['released']
            self.phase = original[3]
            self.cursor = point
            self._begin_transform(kind)
            if self.transform is not None:
                self.transform['snapshot'] = original
                self.transform['released'] = released
        else:
            # A newly projected pointer must not stretch a primitive merely
            # because a view was navigated. The host offsets following rays.
            self._set_cursor(point)

    def handle(self, kind, value='PRESS', *, uv=None, pointer=None, ctrl=False,
               repeat=False, sample=True, first_pointer=None):
        if self.phase == 'DONE':
            self.consume_tail(kind, value, pointer=pointer, repeat=repeat)
            return 'RUNNING'
        self.notice = ''
        if pointer is not None:
            self.pointer = tuple(pointer)
        if kind in {'LEFTMOUSE', 'RIGHTMOUSE', 'SPACE', 'G', 'S', 'R', 'RET', 'NUMPAD_ENTER'} or (kind == 'ESC' and self.mode == 'POLYLINE'):
            if value in {'PRESS', 'DOUBLE_CLICK'}:
                self._held_keys.add(kind)
            elif value == 'RELEASE':
                self._held_keys.discard(kind)
        if kind in self._release_gate:
            if value == 'RELEASE':
                self._release_gate.remove(kind)
            return 'RUNNING'
        if repeat and value == 'PRESS':
            return 'RUNNING'
        if (kind == 'LEFTMOUSE' and value in {'PRESS', 'DOUBLE_CLICK'}
                and self._double_gate and self.transform is None):
            self._release_gate.add('LEFTMOUSE')
            return 'RUNNING'
        if kind == 'MOUSEMOVE' and self._confirm_pointer and pointer is not None:
            if math.dist(pointer, self._confirm_pointer) > 4:
                self._double_gate = False
                self._confirm_pointer = None
        if kind in {'MIDDLEMOUSE', 'WHEELUPMOUSE', 'WHEELDOWNMOUSE'}:
            self._preview_click = None
            return 'NAVIGATE'
        undo = kind == 'Z' and ctrl and value == 'PRESS'
        cancel = kind in {'ESC', 'RIGHTMOUSE'} and value == 'PRESS'
        if self.mode == 'POLYLINE' and kind == 'ESC' and value == 'PRESS':
            self.phase, self.down, self.transform = 'DONE', False, None
            self._arm_tail()
            return 'CANCEL'
        if self.mode == 'POLYLINE' and kind == 'RIGHTMOUSE' and value == 'PRESS':
            return self._confirm_polyline(uv)
        if self.transform is not None:
            if cancel or undo:
                if self.phase == 'SPACE':
                    self._release_gate.add('SPACE')
                self._finish_transform(cancel=True)
                self._release_gate.add(kind)
            elif self.phase == 'SPACE':
                if kind == 'SPACE' and value == 'RELEASE':
                    self._finish_transform()
                elif kind == 'LEFTMOUSE' and value == 'RELEASE':
                    if self.mode != 'POLYLINE':
                        if uv is not None:
                            self._move_transform(uv)
                        self._finish_transform()
                        self._release_gate.add('SPACE')
                        return self._end_draw(False)
                    self.transform['released'] = True
                elif kind == 'MOUSEMOVE' and uv is not None:
                    self._move_transform(uv)
            elif kind in {'LEFTMOUSE', 'RET', 'NUMPAD_ENTER'} and value in {'PRESS', 'DOUBLE_CLICK'}:
                if uv is not None:
                    self._move_transform(uv)
                origin_phase = self.transform['snapshot'][3]
                self._finish_transform()
                self.down = False
                self._release_gate.add(kind)
                self._double_gate = True
                self._confirm_pointer = self.pointer
                if self.mode != 'POLYLINE' or origin_phase == 'PREVIEW':
                    return self._end_draw(False)
            elif kind in {'G', 'S', 'R'} and value == 'PRESS':
                if kind != self.transform['kind']:
                    if uv is not None:
                        self._move_transform(uv)
                    self._begin_transform(kind, snapshot=self.transform['snapshot'])
            elif kind == 'MOUSEMOVE' and uv is not None:
                self._move_transform(uv)
            return 'RUNNING'
        if cancel:
            self.phase = 'DONE'
            self._arm_tail()
            return 'CANCEL'
        if undo:
            self._preview_click = None
            if self.history:
                self._restore(self.history.pop())
                self.down = False
            return 'RUNNING'
        if uv is not None:
            self._set_cursor(uv)
        if kind == 'SPACE' and value == 'PRESS':
            self._begin_transform('SPACE')
        elif kind in {'G', 'S', 'R'} and value == 'PRESS':
            if self.phase == 'PREVIEW' or self.mode == 'POLYLINE':
                self._begin_transform(kind)
            else:
                self.notice = 'Ctrl + 松开左键进入预览，再 G / S / R'
        elif self.phase == 'PREVIEW':
            if kind in {'RET', 'NUMPAD_ENTER'} and value == 'PRESS' and self._valid():
                return self._end_draw(False)
            if kind == 'LEFTMOUSE' and value == 'PRESS' and pointer is not None:
                self._preview_click = (tuple(pointer), False)
            elif kind == 'MOUSEMOVE' and self._preview_click is not None and pointer is not None:
                start, moved = self._preview_click
                self._preview_click = (start, moved or math.dist(pointer, start) > 4)
            elif kind == 'LEFTMOUSE' and value == 'RELEASE':
                click, self._preview_click = self._preview_click, None
                if click is not None and pointer is not None and not click[1] and math.dist(pointer, click[0]) <= 4:
                    return self._end_draw(False)
        elif kind in {'RET', 'NUMPAD_ENTER'} and value == 'PRESS':
            return self._end_draw(ctrl)
        elif kind == 'LEFTMOUSE' and value == 'DOUBLE_CLICK' and self.mode == 'POLYLINE':
            return self._end_draw(False)
        elif kind == 'BACK_SPACE' and value == 'PRESS' and self.mode == 'POLYLINE':
            if self.points:
                self._remember(self.snapshot())
                self.points.pop()
                self._changed()
        elif kind == 'LEFTMOUSE' and value == 'PRESS' and uv is not None:
            if (self.mode == 'POLYLINE' and len(self.points) >= 3
                    and pointer is not None and first_pointer is not None
                    and math.dist(pointer, first_pointer) <= 8):
                self._release_gate.add('LEFTMOUSE')
                return self._end_draw(False)
            self._remember(self.snapshot())
            self.down = True
            if self.mode != 'POLYLINE':
                self.anchor = tuple(uv)
                self.points = append_path_point([], uv)
                self._initial = self.snapshot()
            else:
                self.points = append_path_point(self.points, uv)
            self._changed()
            if self.mode == 'POLYLINE' and self.perspective and len(self.points) == 4:
                return self._end_draw(False)
        elif kind == 'MOUSEMOVE' and self.down and uv is not None:
            if self.mode in {'RECTANGLE', 'CIRCLE', 'ELLIPSE'}:
                self._primitive(uv)
            elif self.mode == 'LASSO' and sample and (not self.points or math.dist(self.points[-1], uv) > .001):
                self.points = append_path_point(self.points, uv)
                self._changed()
        elif kind == 'LEFTMOUSE' and value == 'RELEASE':
            self.down = False
            if self.mode in {'RECTANGLE', 'CIRCLE', 'ELLIPSE'} and uv is not None:
                self._primitive(uv)
            if self.mode != 'POLYLINE':
                return self._end_draw(ctrl)
        return 'RUNNING'

    def _primitive(self, point):
        if any(abs(point[i] - self.anchor[i]) <= 1e-8 for i in (0, 1)):
            self.points = [self.anchor]
        else:
            self.points = primitive_path(self.mode, self.anchor, point, *self.metric)
        self._changed()

    def hint(self):
        if self.notice:
            return self.notice
        if self.phase == 'TRANSFORM':
            confirm = '左键确认并生成' if self.mode != 'POLYLINE' or self.transform['snapshot'][3] == 'PREVIEW' else '左键确认后继续添点'
            cancel = '右键生成 · Esc 取消整笔' if self.mode == 'POLYLINE' else 'Esc 还原'
            return f"{'G 移动' if self.transform['kind']=='G' else 'S 缩放' if self.transform['kind']=='S' else 'R 旋转'} · G / S / R 切换 · {confirm} · {cancel}"
        if self.phase == 'SPACE':
            return '临时移动 · 松开空格继续添点 · 右键生成 · Esc 取消整笔' if self.mode == 'POLYLINE' else '临时移动 · 松开左键生成 · 松开空格继续 · Esc 还原'
        if self.phase == 'PREVIEW':
            if self.mode == 'POLYLINE':
                return '选区预览 · G / S / R 变换 · 左键 / 右键确认生成 · 空格移动 · Ctrl Z 撤销 · Esc 取消'
            return '选区预览 · G / S / R 变换 · 左键确认并生成 · 空格移动 · Ctrl Z 撤销 · Esc 取消'
        if self.mode == 'POLYLINE':
            return '单击添点 · 右键确认生成 · Esc 取消 · 点击起点 / 双击闭合 · Ctrl Enter 预览 · G / S / R · 空格移动 · Backspace 退点'
        return '松开左键生成 · 按住空格移动 · Ctrl + 松开预览 · Esc 取消'
