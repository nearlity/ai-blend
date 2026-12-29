"""Persistent image drawing with local shape, image, thickness and view controls."""
import math
import time

import bpy
import gpu
import numpy as np
from gpu_extras.batch import batch_for_shader
from mathutils import Vector
from mathutils.geometry import tessellate_polygon
from bpy_extras import view3d_utils

from .clipboard_ops import image_reference
from .shape_ops import reference_frame
from .error_reporting import report_error
from . import cutout_controls
from .geometry.draft import Draft
from .geometry.cutout import decode_path, encode_path
from .geometry.reference_pick import plane_hit, defer_click, dragged

_editors=[]
_targets={}
_pending={}
_tool_registered=False
_keymaps=[]
_release_guards=[]
_tail_drafts={}
_reference_gizmos={}
_last_geometry_warmup={}


def _release_reference_gizmo(key):
    record = _reference_gizmos.pop(key, None)
    if record is None:
        return
    bpy.msgbus.clear_by_owner(record['owner'])
    try:
        # A user changing this option during the tool keeps their new choice.
        if not record['changed'] and not record['space'].show_gizmo_empty_image:
            record['space'].show_gizmo_empty_image = record['original']
    except ReferenceError:
        pass


def _watch_reference_gizmos():
    for key, record in list(_reference_gizmos.items()):
        try:
            window = record['window']
            present = any(area.type == 'VIEW_3D' and area.spaces.active == record['space']
                          for area in window.screen.areas)
            tool = record['workspace'].tools.from_space_view3d_mode('OBJECT', create=False)
            active = (window.workspace == record['workspace'] and present and tool
                      and tool.idname == 'isb.cutout_tool')
            if not active:
                _release_reference_gizmo(key)
        except (ReferenceError, RuntimeError):
            _release_reference_gizmo(key)
    return .1 if _reference_gizmos else None


def _suppress_reference_gizmo(context):
    space = context.space_data
    if space is None or space.type != 'VIEW_3D':
        return
    key = space.as_pointer()
    if key in _reference_gizmos:
        return
    record = dict(space=space, window=context.window, workspace=context.workspace,
                  original=space.show_gizmo_empty_image, owner=object(), changed=False)
    space.show_gizmo_empty_image = False
    _reference_gizmos[key] = record
    # SpaceView3D is not an ID, so Blender accepts its RNA type as the key.
    # Inspect only this owned space when another viewport publishes a change.
    def changed():
        try:
            if space.show_gizmo_empty_image:
                record['changed'] = True
        except ReferenceError:
            pass
    bpy.msgbus.subscribe_rna(key=(bpy.types.SpaceView3D, 'show_gizmo_empty_image'),
                            owner=record['owner'], args=(), notify=changed)
    if not bpy.app.timers.is_registered(_watch_reference_gizmos):
        bpy.app.timers.register(_watch_reference_gizmos, first_interval=.1)


def _restore_reference_gizmos():
    if bpy.app.timers.is_registered(_watch_reference_gizmos):
        bpy.app.timers.unregister(_watch_reference_gizmos)
    for key in list(_reference_gizmos):
        _release_reference_gizmo(key)


@bpy.app.handlers.persistent
def _before_load_reference_gizmos(*_args):
    # Loading a file removes ordinary timers and may invalidate saved Spaces.
    _restore_reference_gizmos()


def draft_status(context):
    """Read the local draft only; HUD callbacks never create work."""
    for editor in _editors:
        if (isinstance(editor, ISB_OT_cutout_stroke) and not editor.finished
                and editor.area == context.area and editor.window == context.window):
            if getattr(editor, 'pending_click', False):
                return None
            return editor.draft.phase, editor.draft.hint()
    return None


def target(context):
    ref=image_reference(context)
    key=context.window.as_pointer() if context.window else 0
    if ref is not None:
        _targets[key]=(ref.name,ref.session_uid)
        return ref
    obj=context.active_object
    cached=obj.get('isb_source_reference_object') if obj is not None else None
    if cached is None:
        name,uid=_targets.get(key,('',None))
        cached=bpy.data.objects.get(name)
        if cached is not None and cached.session_uid!=uid:
            cached=None
    if image_reference_object(cached) is not None and cached.name in context.view_layer.objects:
        _targets[key]=(cached.name,cached.session_uid)
        return cached
    return None


def activate_tool(context):
    global _last_geometry_warmup
    from .licensing import require_active
    require_active()
    if hasattr(context.scene,'isb_generation'):
        from .generate_0250 import card
        context.scene.isb_generation.sidebar_mode='GENERATE'
        if card._state.get('tab')!='cutout':card._state.update(tab='cutout',scroll=0.)
    cutout_controls.automatic_drawing(context)
    ref=target(context)
    if ref is not None:
        cutout_controls.normalize_drawing_quality()
        _targets[context.window.as_pointer()]=(ref.name,ref.session_uid)
    bpy.ops.wm.tool_set_by_id(name='isb.cutout_tool')
    _suppress_reference_gizmo(context)
    if ref is None:
        # F edits the selected object's stored geometry without its source.
        # Entering an editing-only session must not prepare or warm image AI.
        _last_geometry_warmup = {}
        return
    from .geometry.cache import warm_geometry
    warm_geometry()
    # Use the same display mode the generated result requests. Starting its
    # renderer while the user draws avoids a first-result shader stall without
    # creating dummy scene data or blocking input on an artificial warm-up.
    show_textures(context)
    from . import ai_jobs
    from .shape_ops import prepare_reference_geometry
    try:
        _last_geometry_warmup = prepare_reference_geometry(ref,
            alpha_threshold=ai_jobs.preferences().alpha_threshold)
    except (ValueError, RuntimeError, ReferenceError, MemoryError) as exc:
        # Optional preparation must never prevent entering the drawing tool.
        _last_geometry_warmup = dict(prepared=False, reason=type(exc).__name__)
    if ai_jobs.preferences().ai_depth_quality != 'FREE':
        ai_jobs.warm(['depth'])


def image_reference_object(obj):
    return obj if obj is not None and obj.type=='EMPTY' and obj.empty_display_type=='IMAGE' and obj.data else None


def reference_at_pointer(context, event):
    """Pick visible, selectable imported images without starting work or reading pixels."""
    region = next(r for r in context.area.regions if r.type == 'WINDOW')
    rv3d = context.space_data.region_3d
    coord = (event.mouse_x-region.x, event.mouse_y-region.y)
    origin = view3d_utils.region_2d_to_origin_3d(region, rv3d, coord)
    direction = view3d_utils.region_2d_to_vector_3d(region, rv3d, coord)
    candidates = []
    for obj in context.view_layer.objects:
        if image_reference_object(obj) is None or obj.hide_select or not obj.visible_get(view_layer=context.view_layer):
            continue
        if not getattr(obj, 'show_empty_image_perspective' if rv3d.is_perspective else 'show_empty_image_orthographic', True):
            continue
        try:
            width, height, matrix = reference_frame(obj)
            distance = plane_hit(origin, direction, matrix, width, height)
        except (ReferenceError, ValueError):
            continue
        if distance is not None:
            candidates.append((distance, obj != context.active_object, obj.name, obj))
    return min(candidates, key=lambda item: item[:3])[3] if candidates else None


def select_reference(context, reference):
    for obj in context.selected_objects:
        obj.select_set(False)
    reference.select_set(True)
    context.view_layer.objects.active = reference
    _targets[context.window.as_pointer()] = (reference.name, reference.session_uid)
    context.area.tag_redraw()


def select_at_pointer(context, event):
    """Use Blender's visible-object picker for an idle click, including meshes."""
    region = next(r for r in context.area.regions if r.type == 'WINDOW')
    extend = bool(getattr(event, 'shift', False))
    bpy.ops.view3d.select('EXEC_DEFAULT',
        location=(event.mouse_x-region.x, event.mouse_y-region.y),
        toggle=extend, deselect_all=not extend)
    selected = context.active_object
    if selected is None or not selected.select_get():
        return None
    if image_reference_object(selected) is not None:
        _targets[context.window.as_pointer()] = (selected.name, selected.session_uid)
    context.area.tag_redraw()
    return selected


def tool_active(context):
    tool=context.workspace.tools.from_space_view3d_mode('OBJECT',create=False) if context.workspace else None
    return bool(tool and tool.idname=='isb.cutout_tool')


class ISB_OT_toggle_cutout(bpy.types.Operator):
    bl_idname='isb.toggle_cutout'
    bl_label='剪出模式开关'
    bl_description='开启或关闭剪出模式（Shift+E，仅物体模式）'

    @classmethod
    def poll(cls,context):
        return context.mode=='OBJECT' and context.area is not None and context.area.type=='VIEW_3D'

    def execute(self,context):
        if tool_active(context):
            cancel_editors()
            bpy.ops.wm.tool_set_by_id(name='builtin.select_box')
            _release_reference_gizmo(context.space_data.as_pointer())
            return {'FINISHED'}
        try: activate_tool(context)
        except Exception as exc:
            report_error(self,exc)
            return {'CANCELLED'}
        return {'FINISHED'}


class ISB_OT_start_cutout(bpy.types.Operator):
    bl_idname='isb.start_cutout'
    bl_label='剪出'
    bl_description='圈选图片生成形状，可连续剪出'

    @classmethod
    def poll(cls,context):
        return context.mode=='OBJECT' and context.area and context.area.type=='VIEW_3D' and image_reference(context) is not None

    def execute(self,context):
        try: activate_tool(context)
        except Exception as exc:
            report_error(self,exc)
            return {'CANCELLED'}
        return {'FINISHED'}


def _shape_button(layout,data,prefs,key,label,icon):
    op=layout.operator('isb.create_shape',text=label,icon=icon)
    op.reference_name=data['reference']; op.path_uv=encode_path(data['points'])
    op.shape=key; op.edge_length=prefs.edge_length
    op.alpha_threshold=prefs.alpha_threshold; op.fine_outline=prefs.fine_outline
    op.thickness=data.get('thickness',.06)


def _depth_button(layout,data,key,label):
    op=layout.operator('isb.reference_ai',text=label,icon='MOD_DISPLACE')
    op.operation='depth'; op.shape=key
    op.reference_name=data['reference']; op.path_uv=encode_path(data['points'])
    op.thickness=data.get('thickness',.06)


class ISB_MT_cutout_shape(bpy.types.Menu):
    """Pie: left flat, right solid, top AI depth solid, bottom AI depth symmetric."""
    bl_idname='ISB_MT_cutout_shape'
    bl_label='剪出形状'

    def draw(self,context):
        data=_pending.get(context.window.as_pointer())
        if not data: return
        from . import ai_jobs
        prefs=ai_jobs.preferences()
        pie=self.layout.menu_pie()
        # Pie order: West, East, South, North, North-West, North-East, South-West, South-East.
        _shape_button(pie,data,prefs,'FLAT','平面','MESH_PLANE')
        _shape_button(pie,data,prefs,'SOLID','加厚','MOD_SOLIDIFY')
        _depth_button(pie,data,'DEPTH_SYMMETRIC','深度对称')
        _depth_button(pie,data,'DEPTH_SOLID','深度加厚')
        _shape_button(pie,data,prefs,'BALLOON','鼓起','SPHERE')
        job=ai_jobs.find_job(data.get('speculative',''))
        if job and job['status'] not in ai_jobs.TERMINAL:
            pie.label(text='深度计算中',icon='TIME')
        elif job and job['status']=='READY_TO_IMPORT':
            pie.label(text='深度已就绪',icon='CHECKMARK')


class ISB_OT_cutout_release_guard(bpy.types.Operator):
    """Consume the end of an owned stroke without delaying its scene undo."""
    bl_idname='isb.cutout_release_guard'
    bl_label='结束选区按键'
    bl_options={'INTERNAL'}

    def invoke(self,context,event):
        self.draft=_tail_drafts.pop(context.window.as_pointer(),None)
        if self.draft is None:return {'CANCELLED'}
        self.window=context.window
        self.manager=context.window_manager
        self.finished=False
        self.owned_releases=set(self.draft.pending_releases)
        delay=getattr(context.preferences.inputs,'mouse_double_click_time',350)/1000.
        self.deadline=time.monotonic()+max(.25,min(1.,delay))
        self.timer=self.manager.event_timer_add(.1,window=self.window)
        _release_guards.append(self)
        self.manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def finish(self):
        if getattr(self,'finished',True):return
        self.finished=True
        if self in _release_guards:_release_guards.remove(self)
        try:self.manager.event_timer_remove(self.timer)
        except (ReferenceError,RuntimeError,ValueError):pass

    def modal(self,context,event):
        if self.finished:return {'CANCELLED'}
        if context.window!=self.window or event.type=='WINDOW_DEACTIVATE':
            self.finish();return {'CANCELLED','PASS_THROUGH'}
        if event.value=='RELEASE' and event.type in self.owned_releases:
            self.draft.consume_tail(event.type,event.value,pointer=(event.mouse_x,event.mouse_y))
            return {'RUNNING_MODAL'}
        if self.draft.consume_tail(event.type,event.value,
                pointer=(event.mouse_x,event.mouse_y),repeat=getattr(event,'is_repeat',False)):
            return {'RUNNING_MODAL'}
        if ((event.type=='TIMER' and not self.draft.pending_releases and time.monotonic()>self.deadline)
                or (event.type in {'LEFTMOUSE','RIGHTMOUSE','SPACE'} and event.value=='PRESS'
                    and not getattr(event,'is_repeat',False) and event.type not in self.draft.pending_releases)):
            self.finish();return {'FINISHED','PASS_THROUGH'}
        return {'PASS_THROUGH'}

    def cancel(self,context):self.finish()


class ISB_OT_cutout_stroke(bpy.types.Operator):
    bl_idname='isb.cutout_stroke'
    bl_label='圈选剪出'
    bl_description='单击选择物体，拖拽松开生成；按住空格移动；Ctrl 松开预览后左键生成'
    bl_options={'BLOCKING','UNDO'}

    @classmethod
    def poll(cls,context):
        return context.mode=='OBJECT' and context.area and context.area.type=='VIEW_3D'

    def invoke(self,context,event):
        from .generate_0250 import card
        if card._visible(context) and card.over_card(context,event):
            return {'PASS_THROUGH'}
        if getattr(event, 'alt', False):
            state = cutout_controls.settings(context)
            if not state.perspective or state.drawing_mode != 'POLYLINE':
                return {'PASS_THROUGH'}
        try:
            from . import feedback
            from .perspective_retry import invalidate
            invalidate(context)
            feedback.clear()
            _suppress_reference_gizmo(context)
            previous = target(context)
            self.click_reference = reference_at_pointer(context, event)
            self.ref = self.click_reference if self.click_reference is not None else previous
            if self.ref is None:
                # A deleted or missing drawing source must not disable normal
                # scene selection while this workspace tool remains active.
                select_at_pointer(context, event)
                return {'CANCELLED'}
            state=cutout_controls.settings(context)
            # A polyline must place its first vertex on a reference immediately,
            # while an idle click on an existing object remains native selection.
            # Later polyline clicks are already owned by the draft's modal path.
            if state.drawing_mode == 'POLYLINE' or getattr(event, 'shift', False):
                picked = select_at_pointer(context, event)
                if getattr(event, 'shift', False) or (picked is not None and image_reference_object(picked) is None):
                    return {'CANCELLED'}
                if image_reference_object(picked) is not None:
                    self.click_reference = self.ref = picked
            self.width,self.height,self.matrix=reference_frame(self.ref)
            cutout_controls.normalize_drawing_quality()
            self.area=context.area
            self.region=next(r for r in self.area.regions if r.type=='WINDOW')
            self.rv3d=context.space_data.region_3d
            self.start=(event.mouse_x,event.mouse_y)
            self.drawing_mode=state.drawing_mode
            self.pending_click = defer_click(self.drawing_mode,
                self.click_reference is not None and self.click_reference != previous)
            self.pointer_error = None
            try:
                point = self.mouse_uv(event)
            except ValueError as exc:
                if not self.pending_click:
                    raise
                # Idle object selection also works when the image is edge-on.
                # Only a real drag requires a projectable reference plane.
                self.pointer_error = exc
                point = None
            if point is not None and state.perspective and self.drawing_mode == 'POLYLINE':
                point = self.snap_corner(event, point)
            self.draft=Draft(self.drawing_mode,point,
                self.width*self.matrix.col[0].to_3d().length,
                self.height*self.matrix.col[1].to_3d().length, perspective=state.perspective) if point is not None else None
            self.window=context.window
            self.scene=context.scene
            self.reference_uid=self.ref.session_uid
            self.image_uid=self.ref.data.session_uid
            self.image_size=tuple(self.ref.data.size)
            self.image_source=(self.ref.data.source,self.ref.data.filepath_raw)
            self.reference_matrix=self.ref.matrix_world.copy()
            self.reference_display=(self.ref.empty_display_size,tuple(self.ref.empty_image_offset))
            cutout_controls.automatic_drawing(context)
            self.request={key:getattr(state,key) for key in
                ('body_kind','shape_mode','thickness','body_depth_ratio','sides','perspective','closure')}
            from . import ai_jobs
            prefs=ai_jobs.preferences()
            self.request.update({key:getattr(prefs,key) for key in ('edge_length','alpha_threshold','fine_outline')})
            self.depth_settings={key:getattr(prefs,key) for key in
                ('ai_depth_quality','ai_max_side','ai_num_tokens','ai_use_gpu','runtime_root')}
            self.pointer_offset=np.zeros(2)
            self.navigating=False
            self.rebase=False
            self.view_matrix=self.rv3d.perspective_matrix.copy()
            self._overlay_topology=None
            self._triangles=[]
        except Exception as exc:
            report_error(self,exc)
            return {'CANCELLED'}
        self.finished=False
        self.handler=bpy.types.SpaceView3D.draw_handler_add(self.draw_overlay,(),'WINDOW','POST_PIXEL')
        self.workspace=context.workspace
        if not self.pending_click:
            self.workspace.status_text_set(self.draft.hint())
        _editors.append(self)
        context.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    @property
    def points(self):
        return self.draft.points

    def mouse_uv(self,event):
        coord=(event.mouse_x-self.region.x,event.mouse_y-self.region.y)
        inverse=self.matrix.inverted()
        origin=inverse @ view3d_utils.region_2d_to_origin_3d(self.region,self.rv3d,coord)
        direction=inverse.to_3x3() @ view3d_utils.region_2d_to_vector_3d(self.region,self.rv3d,coord)
        if abs(direction.z)<1e-7: raise ValueError('视线与参考图接近平行，请调整视角')
        distance=-origin.z/direction.z
        if distance<0: raise ValueError('参考图位于视线后方')
        hit=origin+direction*distance
        return (hit.x/self.width+.5,hit.y/self.height+.5)

    def snap_corner(self, event, point):
        """Read a bounded original-pixel crop only on a P corner click."""
        if getattr(event, 'alt', False):
            return point
        from types import SimpleNamespace
        from .geometry.image_features import refine_corner
        w, h = self.ref.data.size
        raw = np.asarray(self.mouse_uv(event))
        offsets = [np.asarray(self.mouse_uv(SimpleNamespace(mouse_x=event.mouse_x+dx,
                   mouse_y=event.mouse_y+dy))) - raw for dx, dy in ((12, 0), (0, 12))]
        radius = max(float(np.linalg.norm(delta * (w, h))) for delta in offsets)
        if not 1 <= radius <= 48:
            return point
        center = np.asarray(point) * (w, h)
        low = np.maximum(0, np.floor(center-radius-3).astype(int))
        high = np.minimum((w, h), np.ceil(center+radius+3).astype(int))
        cw, ch = high-low
        if min(cw, ch) < 8:
            return point
        pixels = np.empty((ch, cw, 4), dtype=np.float32)
        for y in range(ch):
            start = int(((y+low[1])*w+low[0])*4)
            pixels[y] = np.asarray(self.ref.data.pixels[start:start+int(cw*4)], dtype=np.float32).reshape(cw, 4)
        refined = refine_corner(point, rgb_preview=pixels[:, :, :3], alpha=pixels[:, :, 3],
            image_size=(w, h), rgb_rect=(low[0]/w, low[1]/h, cw/w, ch/h), radius_px=radius)
        return tuple(refined['point_uv'])

    def draw_overlay(self):
        if self.finished or self.draft is None or bpy.context.area != self.area: return
        visible=self.draft.preview_points
        if len(visible)<2: return
        # One snapshot keeps the moving edge and fill consistent. Cache
        # tessellation between pointer changes; affine edits reuse topology.
        uv=np.asarray(visible,dtype=np.float64)
        local=np.ones((len(uv),4))
        local[:,:2]=(uv-.5)*(self.width,self.height)
        local[:,2]=0.
        projected=local @ (np.asarray(self.rv3d.perspective_matrix) @ np.asarray(self.matrix)).T
        if np.any(projected[:,3]<=1e-10): return
        coords=np.asarray((projected[:,:2]/projected[:,3,None]+1.)*(self.region.width*.5,self.region.height*.5),dtype=np.float32)
        topology=(self.draft.topology_revision, tuple(self.draft.cursor)) if (
            self.drawing_mode=='POLYLINE' and self.draft.phase=='DRAW'
            and self.draft.transform is None) else self.draft.topology_revision
        if self._overlay_topology!=topology:
            self._overlay_topology=topology
            try:
                self._triangles=tessellate_polygon([[Vector((u,v,0)) for u,v in visible]]) if len(visible)>=3 else []
            except Exception:
                self._triangles=[]
        shader=gpu.shader.from_builtin('UNIFORM_COLOR')
        try:
            gpu.state.blend_set('ALPHA')
            if self._triangles:
                fill=batch_for_shader(shader,'TRIS',{'pos':coords},indices=self._triangles)
                shader.bind(); shader.uniform_float('color',(.85,.85,.85,.22)); fill.draw(shader)
            gpu.state.line_width_set(2)
            batch=batch_for_shader(shader,'LINE_STRIP',{'pos':np.concatenate((coords,coords[:1]))})
            shader.bind(); shader.uniform_float('color',(1,1,1,.9)); batch.draw(shader)
        finally:
            gpu.state.line_width_set(1); gpu.state.blend_set('NONE')

    def finish(self):
        if getattr(self,'finished',True): return
        self.finished=True
        if self.handler is not None:
            bpy.types.SpaceView3D.draw_handler_remove(self.handler,'WINDOW')
            self.handler=None
        if self in _editors: _editors.remove(self)
        try:
            self.workspace.status_text_set(None)
            self.area.tag_redraw()
        except (ReferenceError,RuntimeError):
            pass

    def guard_tail(self,context):
        if context.window!=self.window or getattr(self,'_guard_started',False):return
        _tail_drafts[context.window.as_pointer()]=self.draft
        try:
            bpy.ops.isb.cutout_release_guard('INVOKE_DEFAULT')
            self._guard_started=True
        finally:_tail_drafts.pop(context.window.as_pointer(),None)

    def complete(self,context):
        if len(self.points)<3:
            self.report({'WARNING'},'圈选至少需要三个点')
            return {'RUNNING_MODAL'}
        payload=encode_path(self.points)
        from . import ai_jobs
        prefs=ai_jobs.preferences()
        if any(getattr(prefs,key)!=value for key,value in self.depth_settings.items()):
            raise ValueError('草稿期间 AI 设置已变化，请重新绘制')
        request=self.request
        if any(getattr(prefs,key)!=request[key] for key in ('edge_length','alpha_threshold','fine_outline')):
            raise ValueError('草稿期间网格或轮廓设置已变化，请重新绘制')
        data={'reference':self.ref.name,'points':decode_path(payload),'thickness':request['thickness']}
        _pending[context.window.as_pointer()]=data
        self.guard_tail(context)
        self.finish()
        if request['perspective']:
            return bpy.ops.isb.create_perspective_face('EXEC_DEFAULT', reference_name=self.ref.name,
                path_uv=payload, explicit_corners=self.drawing_mode == 'POLYLINE',
                thickness=request['thickness'], edge_length=request['edge_length'], closure=request['closure'])
        if request['body_kind']!='FREE':
            return bpy.ops.isb.create_body('EXEC_DEFAULT',reference_name=self.ref.name,path_uv=payload,
                kind=request['body_kind'],sides=request['sides'],depth_ratio=request['body_depth_ratio'],
                thickness=request['thickness'],closure=request['closure'])
        from .reference_ai import start_adaptive
        result=start_adaptive(context,self.ref,decode_path(payload),shape=request['shape_mode'],
            thickness=request['thickness'],edge_length=request['edge_length'],
            alpha_threshold=request['alpha_threshold'],fine_outline=request['fine_outline'],closure=request['closure'])
        # AI geometry commits its own Undo step after the result is ready.
        return {'CANCELLED'} if isinstance(result,dict) else {'FINISHED'}

    def modal(self,context,event):
        if self.finished: return {'CANCELLED'}
        try:
            if (event.type=='WINDOW_DEACTIVATE' or context.window!=self.window or context.scene!=self.scene
                    or self.area.type!='VIEW_3D' or context.mode!='OBJECT' or not tool_active(context)
                    or self.ref.name not in bpy.data.objects or self.ref.session_uid!=self.reference_uid
                    or self.ref.name not in context.view_layer.objects
                    or self.ref.data is None or self.ref.data.session_uid!=self.image_uid
                    or tuple(self.ref.data.size)!=self.image_size
                    or (self.ref.data.source,self.ref.data.filepath_raw)!=self.image_source
                    or self.ref.matrix_world!=self.reference_matrix
                    or (self.ref.empty_display_size,tuple(self.ref.empty_image_offset))!=self.reference_display):
                self.finish(); return {'CANCELLED'}
            if self.pending_click:
                if event.type in {'ESC', 'RIGHTMOUSE'} and event.value == 'PRESS':
                    self.finish(); return {'CANCELLED'}
                if event.type in {'MIDDLEMOUSE', 'WHEELUPMOUSE', 'WHEELDOWNMOUSE'}:
                    self.finish(); return {'CANCELLED', 'PASS_THROUGH'}
                if event.type in {'MOUSEMOVE', 'LEFTMOUSE'} and dragged(self.start, (event.mouse_x,event.mouse_y)):
                    if self.draft is None:
                        raise self.pointer_error
                    self.pending_click = False
                    if self.click_reference is not None:
                        select_reference(context, self.ref)
                elif event.type == 'SPACE' and event.value == 'PRESS':
                    # Even before the drag threshold, the draft must own this
                    # key so its release cannot leak to timeline playback.
                    if self.draft is None:
                        raise self.pointer_error
                    self.pending_click = False
                elif event.type == 'LEFTMOUSE' and event.value == 'RELEASE':
                    select_at_pointer(context, event)
                    self.finish()
                    # Native selection creates no geometry or empty drawing undo step.
                    return {'CANCELLED'}
                else:
                    return {'RUNNING_MODAL'}
            if event.type == 'H' and event.value == 'PRESS' and not getattr(event, 'is_repeat', False):
                state = cutout_controls.settings(context)
                state.show_help = not state.show_help
                self.area.tag_redraw()
                return {'RUNNING_MODAL'}
            # View navigation may consume its terminating button release before
            # this modal operator receives it. The next event retains that
            # release in Blender's native event history; do not stay in a
            # pass-through state and let Esc cancel the entire drawing tool.
            if (self.navigating and getattr(event,'type_prev',None)=='MIDDLEMOUSE'
                    and getattr(event,'value_prev',None)=='RELEASE'):
                self.navigating=False
            if (event.type in {'WHEELUPMOUSE','WHEELDOWNMOUSE'}
                    and event.value == 'PRESS'
                    and getattr(self, 'request', {}).get('body_kind') == 'PRISM'
                    and self.draft.phase not in {'TRANSFORM', 'SPACE'}
                    and not event.ctrl and not getattr(event, 'alt', False)):
                self.request['sides'] = max(3, min(64, self.request['sides'] +
                    (1 if event.type == 'WHEELUPMOUSE' else -1)))
                cutout_controls.settings(context).sides = self.request['sides']
                self.workspace.status_text_set(f"多棱柱 {self.request['sides']} 边 · {self.draft.hint()}")
                self.area.tag_redraw()
                return {'RUNNING_MODAL'}
            if event.type in {'MIDDLEMOUSE','WHEELUPMOUSE','WHEELDOWNMOUSE'}:
                if event.type=='MIDDLEMOUSE': self.navigating=event.value!='RELEASE'
                self.rebase=True
                return {'PASS_THROUGH'}
            if self.navigating:
                return {'PASS_THROUGH'}
            uv=None
            if event.type in {'MOUSEMOVE','LEFTMOUSE','RIGHTMOUSE','RET','NUMPAD_ENTER','G','S','R','SPACE'}:
                raw=np.asarray(self.mouse_uv(event))
                if self.rebase or self.rv3d.perspective_matrix!=self.view_matrix:
                    self.pointer_offset=np.asarray(self.draft.cursor)-raw
                    self.draft.rebase_pointer(self.draft.cursor)
                    self.rebase=False
                self.view_matrix=self.rv3d.perspective_matrix.copy()
                uv=tuple(raw+self.pointer_offset)
                if (getattr(self, 'request', {}).get('perspective') and self.drawing_mode == 'POLYLINE'
                        and self.draft.phase == 'DRAW' and event.type == 'LEFTMOUSE' and event.value == 'PRESS'):
                    uv = self.snap_corner(event, uv)
            first_pointer=None
            if self.drawing_mode=='POLYLINE' and len(self.points):
                first=self.points[0]
                world=self.matrix @ Vector(((first[0]-.5)*self.width,(first[1]-.5)*self.height,0.))
                screen=view3d_utils.location_3d_to_region_2d(self.region,self.rv3d,world)
                if screen is not None:first_pointer=(screen.x+self.region.x,screen.y+self.region.y)
            result=self.draft.handle(event.type,event.value,uv=uv,first_pointer=first_pointer,
                pointer=(event.mouse_x,event.mouse_y),ctrl=event.ctrl,repeat=getattr(event,'is_repeat',False),
                sample=math.dist(self.start,(event.mouse_x,event.mouse_y))>4)
            if result=='SUBMIT': return self.complete(context)
            if result=='CANCEL':
                if self.draft.pending_releases:self.guard_tail(context)
                self.finish();return {'CANCELLED'}
            self.workspace.status_text_set(self.draft.hint())
            self.area.tag_redraw()
            return {'RUNNING_MODAL'}
        except Exception as exc:
            if getattr(self,'draft',None) is not None and self.draft.pending_releases:
                self.guard_tail(context)
            report_error(self,exc); self.finish(); return {'CANCELLED'}

    def cancel(self,context):
        from .perspective_retry import invalidate
        invalidate(context)
        self.finish()


class ISB_OT_exit_cutout(bpy.types.Operator):
    """Esc while not drawing leaves the cutout tool (a running AI request is cancelled first)."""
    bl_idname='isb.exit_cutout'
    bl_label='退出剪出'
    bl_options={'INTERNAL'}

    def invoke(self,context,event):
        from . import ai_jobs
        from .perspective_retry import invalidate
        invalidate(context)
        if any(j.get('auto_request') and not j.get('speculative') and j['status'] not in ai_jobs.TERMINAL for j in ai_jobs.JOBS):
            return {'PASS_THROUGH'}
        bpy.ops.wm.tool_set_by_id(name='builtin.select_box')
        _release_reference_gizmo(context.space_data.as_pointer())
        return {'FINISHED'}


def show_textures(context):
    """Show the result's actual material without changing scene lighting."""
    space=getattr(context,'space_data',None)
    if space is not None and space.type=='VIEW_3D' and space.shading.type=='SOLID':
        space.shading.color_type='TEXTURE'
        render=getattr(getattr(context,'scene',None),'render',None)
        if getattr(render,'engine','')!='BLENDER_WORKBENCH':
            space.shading.type='MATERIAL'


class ISB_WST_cutout(bpy.types.WorkSpaceTool):
    bl_space_type='VIEW_3D'
    bl_context_mode='OBJECT'
    bl_idname='isb.cutout_tool'
    bl_label='Cutout 3D'
    bl_description='圈选图片生成形状'
    bl_icon='ops.generic.select_lasso'
    bl_keymap=(('isb.cutout_stroke',{'type':'LEFTMOUSE','value':'PRESS'},None),
               ('isb.cutout_stroke',{'type':'LEFTMOUSE','value':'PRESS','shift':True},None),
               ('isb.cutout_stroke',{'type':'LEFTMOUSE','value':'PRESS','alt':True},None),
               ('isb.exit_cutout',{'type':'ESC','value':'PRESS'},None),
               ('isb.cutout_image_menu',{'type':'D','value':'PRESS','ctrl':True},None),
               ('isb.cutout_quality_menu',{'type':'F','value':'PRESS','ctrl':True},None),
               ('isb.cutout_thickness',{'type':'F','value':'PRESS'},None),
               ('isb.background_threshold',{'type':'V','value':'PRESS'},None),
               ('isb.cutout_cycle_quality',{'type':'J','value':'PRESS'},None),
               ('isb.cutout_perspective',{'type':'P','value':'PRESS'},None),
               ('isb.cutout_closure',{'type':'L','value':'PRESS'},None),
               ('isb.cutout_reset',{'type':'K','value':'PRESS'},None),
               ('isb.cutout_help',{'type':'H','value':'PRESS'},None),
               ('isb.cutout_view',{'type':'W','value':'PRESS'},None),
               ('isb.cutout_cycle_drawing',{'type':'Q','value':'PRESS','shift':True},None),
               *(( 'isb.cutout_drawing',{'type':key,'value':'PRESS'}, {'properties':[('mode',mode)]})
                 for key,mode in zip(('ONE','TWO','THREE','FOUR','FIVE'),('LASSO','RECTANGLE','POLYLINE','CIRCLE','ELLIPSE'))))

    def draw_settings(context,layout,tool):
        from . import ai_jobs
        p=ai_jobs.preferences()
        state=cutout_controls.settings(context)
        layout.enabled=not _editors
        layout.prop(state,'drawing_mode',text='')
        perspective = getattr(state, 'perspective', False)
        layout.label(text='单面透视 · P' if perspective else '自动成形')
        layout.prop(state,'thickness' if perspective else 'body_depth_ratio',text='厚度 F')
        layout.prop(p,'edge_length',slider=True)
        layout.prop(p,'fine_outline')
        layout.prop(p,'alpha_threshold',text='Alpha',slider=True)
        layout.operator('isb.cutout_cycle_quality',text=f'{cutout_controls.depth_quality_label()} J')


def register_tool():
    global _tool_registered
    from . import cutout_hud
    cutout_controls.register_settings()
    if _before_load_reference_gizmos not in bpy.app.handlers.load_pre:
        bpy.app.handlers.load_pre.append(_before_load_reference_gizmos)
    if not _tool_registered:
        bpy.utils.register_tool(ISB_WST_cutout,after={'builtin.select_box'},separator=True,group=False)
        _tool_registered=True
    keyconfig=bpy.context.window_manager.keyconfigs.addon
    if keyconfig is not None and not _keymaps:
        keymap=keyconfig.keymaps.new(name='Object Mode',space_type='EMPTY')
        _keymaps.append((keymap,keymap.keymap_items.new('isb.toggle_cutout','E','PRESS',shift=True)))
    cutout_hud.register_hud()


def cancel_editors():
    from .perspective_retry import invalidate
    invalidate()
    for guard in list(_release_guards):guard.finish()
    _tail_drafts.clear()
    for editor in list(_editors):
        try:
            editor.cancel(bpy.context)
        except (ReferenceError,ValueError,RuntimeError):
            editor.finish()
    # These legacy captures are never selection drafts and must not retain
    # references across load, undo, tool exit, or extension lifecycle changes.
    _targets.clear(); _pending.clear()


def unregister_tool():
    global _tool_registered
    from . import cutout_hud
    cutout_hud.unregister_hud()
    _restore_reference_gizmos()
    if _before_load_reference_gizmos in bpy.app.handlers.load_pre:
        bpy.app.handlers.load_pre.remove(_before_load_reference_gizmos)
    for keymap,item in _keymaps: keymap.keymap_items.remove(item)
    _keymaps.clear()
    cancel_editors()
    _targets.clear(); _pending.clear()
    cutout_controls.unregister_settings()
    if _tool_registered:
        # Restore the standard tool in this add-on's active viewports before removal.
        for window in bpy.context.window_manager.windows:
            for area in window.screen.areas:
                if area.type=='VIEW_3D':
                    tool=window.workspace.tools.from_space_view3d_mode('OBJECT',create=False)
                    if tool and tool.idname=='isb.cutout_tool':
                        with bpy.context.temp_override(window=window,area=area):
                            bpy.ops.wm.tool_set_by_id(name='builtin.select_box')
        bpy.utils.unregister_tool(ISB_WST_cutout)
        _tool_registered=False


CLASSES=cutout_controls.CLASSES+(ISB_OT_toggle_cutout,ISB_OT_start_cutout,ISB_MT_cutout_shape,ISB_OT_cutout_release_guard,ISB_OT_cutout_stroke,ISB_OT_exit_cutout)
