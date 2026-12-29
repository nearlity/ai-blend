"""Local modal UV draft; scene data changes only after explicit confirmation."""
import json
import bpy
from .error_reporting import report_error as _report_error
import blf
import gpu
from gpu_extras.batch import batch_for_shader
from mathutils import Vector
from bpy_extras import view3d_utils

from .contour_ops import apply_contour
from .depth_ops import check_geometry
from .image_ops import _active

_editors = []


def cancel_editors():
    for editor in list(_editors):
        editor.finish()


class ISB_OT_edit_contour(bpy.types.Operator):
    bl_idname = "isb.edit_contour"
    bl_label = "绘制 / 编辑轮廓"
    bl_description = "点击加点，拖动顶点，Del 删除，C 闭合，Enter 应用，Esc 取消；Ctrl Z 仅撤销草稿"
    bl_options = {"REGISTER", "UNDO", "BLOCKING"}

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT" and context.area and context.area.type == "VIEW_3D" and _active(context) is not None

    def invoke(self, context, event):
        self.obj = _active(context)
        try:
            check_geometry(self.obj)
            self.points = json.loads(self.obj.isb.contour_points) if self.obj.isb.contour_points else []
        except Exception as exc:
            _report_error(self, exc)
            return {"CANCELLED"}
        self.closed = len(self.points) >= 3
        self.selected = len(self.points) - 1
        self.drag = False
        self.history = []
        self.area = context.area
        self.region = next(r for r in context.area.regions if r.type == "WINDOW")
        self.rv3d = context.space_data.region_3d
        self.finished = False
        self.handle = bpy.types.SpaceView3D.draw_handler_add(self.draw_overlay, (), "WINDOW", "POST_PIXEL")
        _editors.append(self)
        context.window_manager.modal_handler_add(self)
        self.area.header_text_set("轮廓草稿：点击加点 / 拖点 · Del删除 · C闭合 · Enter应用 · Esc取消 · Ctrl Z撤销草稿")
        self.area.tag_redraw()
        return {"RUNNING_MODAL"}

    def finish(self):
        if getattr(self, "finished", True):
            return
        self.finished = True
        if self.handle is not None:
            bpy.types.SpaceView3D.draw_handler_remove(self.handle, "WINDOW")
            self.handle = None
        if self in _editors:
            _editors.remove(self)
        try:
            self.area.header_text_set(None)
            self.area.tag_redraw()
        except ReferenceError:
            pass

    def save_draft(self):
        self.history.append(([list(p) for p in self.points], self.closed, self.selected))
        self.history = self.history[-64:]

    def world(self, uv):
        p = self.obj.isb
        width = p.applied_height * p.image_width / p.image_height
        return self.obj.matrix_world @ Vector(((uv[0] - .5) * width, (uv[1] - .5) * p.applied_height, 0))

    def screen(self, uv):
        return view3d_utils.location_3d_to_region_2d(self.region, self.rv3d, self.world(uv))

    def mouse_uv(self, event):
        coord = (event.mouse_x - self.region.x, event.mouse_y - self.region.y)
        origin = view3d_utils.region_2d_to_origin_3d(self.region, self.rv3d, coord)
        direction = view3d_utils.region_2d_to_vector_3d(self.region, self.rv3d, coord)
        inverse = self.obj.matrix_world.inverted()
        local_origin = inverse @ origin
        local_dir = inverse.to_3x3() @ direction
        if abs(local_dir.z) < 1e-8:
            raise ValueError("视线与图片平面平行，请转动视角")
        distance = -local_origin.z / local_dir.z
        if distance < 0:
            raise ValueError("图片平面位于视线后方，请调整视角")
        point = local_origin + local_dir * distance
        p = self.obj.isb
        uv = (point.x / (p.applied_height * p.image_width / p.image_height) + .5, point.y / p.applied_height + .5)
        if not all(0 <= v <= 1 for v in uv):
            raise ValueError("轮廓点需位于图片范围内")
        return list(uv)

    def nearest(self, event):
        mouse = Vector((event.mouse_x - self.region.x, event.mouse_y - self.region.y))
        candidates = [(i, self.screen(uv)) for i, uv in enumerate(self.points)]
        candidates = [(i, (screen - mouse).length) for i, screen in candidates if screen is not None]
        return min(candidates, key=lambda pair: pair[1])[0] if candidates and min(p[1] for p in candidates) <= 12 else -1

    def draw_overlay(self):
        if self.finished or bpy.context.area != self.area:
            return
        try:
            points = [self.screen(uv) for uv in self.points]
            if any(p is None for p in points):
                return
            shader = gpu.shader.from_builtin("UNIFORM_COLOR")
            if len(points) >= 2:
                line = points + [points[0]] if self.closed else points
                batch = batch_for_shader(shader, "LINE_STRIP", {"pos": line})
                shader.bind()
                shader.uniform_float("color", (1, .6, .05, 1))
                gpu.state.line_width_set(2)
                batch.draw(shader)
            if points:
                gpu.state.point_size_set(8)
                batch = batch_for_shader(shader, "POINTS", {"pos": points})
                shader.bind()
                shader.uniform_float("color", (1, .8, .2, 1))
                batch.draw(shader)
                if self.selected >= 0:
                    selected = batch_for_shader(shader, "POINTS", {"pos": [points[self.selected]]})
                    shader.uniform_float("color", (.2, 1, .5, 1))
                    selected.draw(shader)
            blf.position(0, 18, 30, 0)
            blf.size(0, 15)
            blf.color(0, 1, .8, .2, 1)
            blf.draw(0, f"{len(self.points)} points | {'CLOSED' if self.closed else 'OPEN'} | C close, Enter apply, Esc cancel")
        except (ReferenceError, RuntimeError):
            return
        finally:
            gpu.state.line_width_set(1)
            gpu.state.point_size_set(1)

    def modal(self, context, event):
        if self.finished:
            return {"CANCELLED"}
        try:
            if self.obj.name not in bpy.data.objects or context.active_object != self.obj:
                self.finish()
                return {"CANCELLED"}
            if event.type == "ESC" and event.value == "PRESS":
                self.finish()
                return {"CANCELLED"}
            if event.type == "Z" and event.ctrl and event.value == "PRESS":
                if self.history:
                    self.points, self.closed, self.selected = self.history.pop()
                self.drag = False
            elif event.type in {"RET", "NUMPAD_ENTER"} and event.value == "PRESS":
                if not self.closed:
                    self.report({"WARNING"}, "请先按 C 或点击第一个点闭合轮廓")
                else:
                    apply_contour(self.obj, self.points, self.obj.isb.contour_thickness)
                    self.finish()
                    return {"FINISHED"}
            elif event.type == "C" and event.value == "PRESS":
                if len(self.points) >= 3:
                    self.save_draft()
                    self.closed = True
            elif event.type in {"DEL", "BACK_SPACE"} and event.value == "PRESS":
                if self.points:
                    self.save_draft()
                    self.points.pop(self.selected if self.selected >= 0 else -1)
                    self.selected = len(self.points) - 1
                    self.closed = self.closed and len(self.points) >= 3
            elif event.type == "LEFTMOUSE" and event.value == "PRESS":
                nearest = self.nearest(event)
                if nearest == 0 and len(self.points) >= 3 and not self.closed:
                    self.save_draft()
                    self.closed = True
                elif nearest >= 0:
                    self.save_draft()
                    self.selected, self.drag = nearest, True
                elif not self.closed:
                    if len(self.points) >= 256:
                        raise ValueError("轮廓最多 256 个点")
                    uv = self.mouse_uv(event)
                    self.save_draft()
                    self.points.append(uv)
                    self.selected = len(self.points) - 1
            elif event.type == "LEFTMOUSE" and event.value == "RELEASE":
                self.drag = False
            elif event.type == "MOUSEMOVE" and self.drag:
                self.points[self.selected] = self.mouse_uv(event)
            elif event.type in {"MIDDLEMOUSE", "WHEELUPMOUSE", "WHEELDOWNMOUSE"}:
                return {"PASS_THROUGH"}
            self.area.tag_redraw()
            return {"RUNNING_MODAL"}
        except (ValueError, RuntimeError) as exc:
            self.report({"WARNING"}, str(exc))
            return {"RUNNING_MODAL"}
        except Exception as exc:
            _report_error(self, exc)
            self.finish()
            return {"CANCELLED"}

    def cancel(self, context):
        self.finish()


CLASSES = (ISB_OT_edit_contour,)
