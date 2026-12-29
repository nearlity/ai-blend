"""Persistent body meshes and one-step, debounced parameter edits.

The panel edits a WindowManager proxy. Object RNA buttons themselves create an
Undo entry even when a custom setter only writes an external pending dictionary.
Keeping the proxy off undoable IDs lets the rebuild operator own the single step.
SPDX-License-Identifier: GPL-3.0-or-later
"""
import json
import math
import time
import uuid

import bpy
import numpy as np
from bpy.app.handlers import persistent
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty, PointerProperty, StringProperty

from .adapters.meshes import mesh_signature
from .error_reporting import report_error
from .geometry.body import analyze_body, build_body
from .geometry.cutout import decode_path, encode_path

BODY_ITEMS = (
    ('FREE', '基础形状', '按手选剪出方式生成', 0),
    ('AUTO', '自动', '自动选择轮廓体块、局部体积或起伏表面', 1),
    ('ROUND', '罐体', '沿轮廓变化的瓶、罐、碗', 2), ('SPHERE', '球', '球和椭球', 3),
    ('SQUARE', '方柱', '正方、长方柱和梯形台', 4), ('HOUSE', '房屋', '方盒和屋顶', 5),
    ('GENERATE', '生成', '实验：生成整物体，背面为推测', 6),
    ('CYLINDER', '柱体', '保留轮廓的圆柱；模型修正可规则化', 7), ('CONE', '锥体', '圆锥或圆台', 8),
    ('PRISM', '多棱柱', '可调整边数的棱柱', 9),
)
BACK_ITEMS = (('MIRROR', '镜像', '', 0), ('PURE', '纯色', '', 1))
DEPTH_ITEMS = (('AUTO', '自动', '', 0), ('OFF', '关', '', 1))
ROOF_ITEMS = (('AUTO', '自动', '', 0), ('GABLE', '两坡', '', 1), ('HIP', '四坡', '', 2),
              ('SHED', '单坡', '', 3), ('FLAT', '平顶', '', 4))
DEFAULTS = dict(kind='AUTO', segments=48, rotation=0., depth_ratio=1., back_mode='MIRROR',
    open_top=False, wall_thickness=.03, depth_detail=.5, depth_assist='AUTO', roof='AUTO',
    roof_height=.25, eaves=0., edge_length=.025, model_correction=False, taper_ratio=1., sides=6,
    texture_full=False)
ENUMS = dict(kind=BODY_ITEMS, back_mode=BACK_ITEMS, depth_assist=DEPTH_ITEMS, roof=ROOF_ITEMS)
BOUNDS = dict(segments=(3, 128), rotation=(-math.pi, math.pi), depth_ratio=(.05, 10.),
    wall_thickness=(.001, .49), depth_detail=(0., 1.), roof_height=(0., .95),
    eaves=(0., .5), edge_length=(.0001, .2), taper_ratio=(.05, 5.), sides=(3, 64))
BUILD_FIELDS = ('edge_length', 'segments', 'rotation', 'depth_ratio', 'open_top',
                'wall_thickness', 'roof', 'roof_height', 'eaves', 'sides')
FULL_PATH = ((0., 0.), (1., 0.), (1., 1.), (0., 1.))
_pending = {}
_watches = {}
_DEBOUNCE = .12


def validate_parameters(values):
    """Reject invalid recipes before any mesh or persistent parameter is changed."""
    if not isinstance(values, dict) or set(values) - set(DEFAULTS):
        raise ValueError('体块参数无效')
    result = dict(DEFAULTS, **values)
    for key, items in ENUMS.items():
        if result[key] not in {item[0] for item in items}:
            raise ValueError('体块参数无效：' + key)
    for key in ('open_top', 'model_correction', 'texture_full'):
        if not isinstance(result[key], bool):
            raise ValueError('开关参数无效：' + key)
    for key, (low, high) in BOUNDS.items():
        value = result[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not low <= value <= high:
            raise ValueError('体块参数超出范围：' + key)
        if key in {'segments', 'sides'}:
            if int(value) != value:
                raise ValueError('截面边数必须为整数')
            result[key] = int(value)
        else:
            result[key] = float(value)
    return result


def parameters(obj):
    return {key: getattr(obj.isb_body, key) for key in DEFAULTS}


def is_body(obj):
    return bool(obj and obj.type == 'MESH' and obj.isb.geometry_type == 'BODY'
                and obj.get('isb_body_version') == 1)


def edit_pending(uid):
    """A depth result must wait until this object's native edit is resolved."""
    if uid in _pending or any(key[1] == uid for key in _watches):
        return True
    # F previews scale without touching the mesh. An async depth commit must
    # not rebuild that target until the preview has confirmed or cancelled.
    import sys
    _editors = getattr(sys.modules.get(__package__ + '.cutout_tool'), '_editors', ())
    return any(getattr(getattr(editor, 'obj', None), 'session_uid', None) == uid
               and not getattr(editor, 'finished', False) for editor in _editors)


def _editable(obj):
    if not is_body(obj):
        raise ValueError('请选择体块对象')
    if bpy.context.mode != 'OBJECT' or obj.mode != 'OBJECT':
        raise ValueError('请先回到物体模式')
    if obj.library or obj.override_library or obj.data.library:
        raise ValueError('请先将对象转为本地')
    if obj.isb.mesh_signature != mesh_signature(obj.data):
        raise ValueError('体块网格已编辑，请使用未编辑的副本')
    if getattr(obj, 'modifiers', None) or getattr(obj.data, 'shape_keys', None):
        raise ValueError('对象有修改器或形态键；请在无修改器的体块副本上调整')
    if not obj.isb.source_image:
        raise ValueError('体块原图已丢失')


def _target(state):
    owner = state.id_data
    if isinstance(owner, bpy.types.WindowManager):
        # A WindowManager is shared by all Blender windows. Resolve the active
        # object in the current event/draw context, never the last panel drawn.
        return bpy.context.active_object
    return owner


def _get_proxy(key):
    def get(state):
        obj = _target(state)
        value = DEFAULTS[key]
        if is_body(obj):
            value = _pending.get(obj.session_uid, {}).get('parameters', {}).get(key, getattr(obj.isb_body, key))
        if key in ENUMS:
            return next(item[3] for item in ENUMS[key] if item[0] == value)
        return value
    return get


def _set_proxy(key):
    def set_value(state, value):
        obj = _target(state)
        if not is_body(obj):
            return
        if key in ENUMS:
            value = next(item[0] for item in ENUMS[key] if item[3] == value)
        current = _pending.get(obj.session_uid)
        if current and current.get('task'):
            from . import body_progress
            body_progress.cancel(('rebuild', obj.session_uid))
        values = dict(current['parameters']) if current else parameters(obj)
        if key == 'kind' and value != values['kind']:
            if value == 'SQUARE':
                values['segments'] = 4
            elif values['kind'] == 'SQUARE' and value in {'ROUND', 'CYLINDER', 'CONE', 'SPHERE', 'AUTO'}:
                values['segments'] = 48
        values[key] = value
        values = validate_parameters(values)
        if values == parameters(obj):
            _pending.pop(obj.session_uid, None)
            return
        from .ai_jobs import image_fingerprint
        _pending[obj.session_uid] = dict(parameters=values, due=time.monotonic() + _DEBOUNCE,
            mesh_signature=obj.isb.mesh_signature, source=image_fingerprint(obj.isb.source_image),
            context=_captured_context(bpy.context))
        if key in BOUNDS:
            _watch_native_edit(obj)
        if not bpy.app.timers.is_registered(_flush_pending):
            bpy.app.timers.register(_flush_pending, first_interval=_DEBOUNCE)
    return set_value


def _property_specs(proxy=False):
    values = {}
    labels = dict(kind='类型', segments='截面边数', rotation='旋转', depth_ratio='拉伸',
        back_mode='背面', open_top='开口', wall_thickness='壁厚', depth_detail='深度细节',
        depth_assist='深度辅助', roof='屋顶', roof_height='屋顶高度', eaves='出檐', edge_length='边长',
        model_correction='模型修正', taper_ratio='梯形化', sides='多棱柱边数', texture_full='精细贴图')
    for key, default in DEFAULTS.items():
        args = dict(name=labels[key], options=set())  # Deliberately not ANIMATABLE.
        if key == 'model_correction':
            args['description'] = '默认保留原图形态；开启修正规则主体。两种模式分别保留参数，关闭恢复原结果'
        if proxy:
            args.update(get=_get_proxy(key), set=_set_proxy(key))
        else:
            args['default'] = default
        if key in ENUMS:
            values[key] = EnumProperty(items=ENUMS[key], **args)
        elif isinstance(default, bool):
            values[key] = BoolProperty(**args)
        elif key in {'segments', 'sides'}:
            values[key] = IntProperty(min=int(BOUNDS[key][0]), max=int(BOUNDS[key][1]), **args)
        else:
            args.update(min=BOUNDS[key][0], max=BOUNDS[key][1])
            if key == 'rotation':
                args['subtype'] = 'ANGLE'
            if key == 'edge_length':
                args.update(soft_min=.005, soft_max=.05, precision=3)
            values[key] = FloatProperty(**args)
    return values


class ISB_PG_body(bpy.types.PropertyGroup):
    __annotations__ = _property_specs()


class ISB_PG_body_edit(bpy.types.PropertyGroup):
    __annotations__ = _property_specs(proxy=True)


def edit_settings(context, obj):
    """Use this proxy in panels; direct Object RNA buttons add an empty Undo."""
    if context.active_object is None or obj is None or context.active_object.session_uid != obj.session_uid:
        raise ValueError('请在当前窗口选择体块对象')
    return context.window_manager.isb_body_edit


def _watch_native_edit(obj):
    context = bpy.context
    # Scripted setters and enum/checkbox clicks are already discrete edits.
    # Native numeric buttons keep their initial LEFTMOUSE event while dragging.
    if (getattr(getattr(context, 'region', None), 'type', None) != 'UI'
            or getattr(context, 'window', None) is None):
        return
    key = (context.window.as_pointer(), obj.session_uid)
    if key not in _watches:
        bpy.ops.isb.body_edit_watch('INVOKE_DEFAULT')


class ISB_OT_body_edit_watch(bpy.types.Operator):
    """Observe native numeric edits without taking their events or Undo steps."""
    bl_idname = 'isb.body_edit_watch'
    bl_label = '体块参数输入'
    bl_options = {'INTERNAL'}

    def invoke(self, context, event):
        obj = context.active_object
        if (not is_body(obj) or context.region.type != 'UI'
                or event.type not in {'LEFTMOUSE', 'MOUSEMOVE', 'INBETWEEN_MOUSEMOVE'}):
            return {'CANCELLED'}
        self._key = (context.window.as_pointer(), obj.session_uid)
        if self._key in _watches:
            return {'CANCELLED'}
        self._closed = False
        self._wm = context.window_manager
        self._timer = self._wm.event_timer_add(.1, window=context.window)
        _watches[self._key] = self
        self._wm.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def _finish(self, cancelled=False):
        if self._closed:
            return
        self._closed = True
        _watches.pop(self._key, None)
        if cancelled:
            _pending.pop(self._key[1], None)
        elif self._key[1] in _pending:
            _pending[self._key[1]]['due'] = time.monotonic() + _DEBOUNCE
        try:
            self._wm.event_timer_remove(self._timer)
        except (ReferenceError, RuntimeError):
            pass

    def modal(self, context, event):
        if self._closed:
            return {'CANCELLED', 'PASS_THROUGH'}
        obj = context.active_object
        if (context.window.as_pointer() != self._key[0] or not is_body(obj)
                or obj.session_uid != self._key[1]):
            self._finish(cancelled=True)
            return {'CANCELLED', 'PASS_THROUGH'}
        if event.type in {'ESC', 'RIGHTMOUSE'} and event.value == 'PRESS':
            self._finish(cancelled=True)
            return {'CANCELLED', 'PASS_THROUGH'}
        if event.type in {'LEFTMOUSE', 'RET', 'NUMPAD_ENTER'} and event.value == 'RELEASE':
            self._finish()
            return {'FINISHED', 'PASS_THROUGH'}
        return {'PASS_THROUGH'}

    def cancel(self, context):
        self._finish(cancelled=True)


def _flush_pending():
    if bpy.context.mode != 'OBJECT':
        return .1 if _pending else None
    now = time.monotonic()
    for uid, request in list(_pending.items()):
        if request['due'] > now or any(key[1] == uid for key in _watches):
            continue
        if request.get('task'):
            continue
        obj = next((item for item in bpy.data.objects if item.session_uid == uid), None)
        if not is_body(obj):
            _pending.pop(uid, None)
            continue
        try:
            from .ai_jobs import image_fingerprint
            if obj.isb.mesh_signature != request['mesh_signature'] or image_fingerprint(obj.isb.source_image) != request['source']:
                raise ValueError('体块或原图已改变，请重新调整')
            if not getattr(bpy.app, 'background', True):
                with bpy.context.temp_override(**request.get('context', {})):
                    request['task'] = queue_rebuild(bpy.context, obj, request['parameters'], request)
            else:
                _pending.pop(uid, None)
                bpy.ops.isb.rebuild_body('EXEC_DEFAULT', True, object_name=obj.name,
                                        parameters_json=json.dumps(request['parameters']))
        except Exception as exc:
            _pending.pop(uid, None)
            from . import log
            log.logger().warning('Body rebuild cancelled: %s', exc)
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == 'VIEW_3D':
                area.tag_redraw()
    return .1 if _pending else None


@persistent
def clear_pending(*_args):
    if not getattr(bpy.app, 'background', True):
        from . import body_progress
        body_progress.clear()
    for watcher in list(_watches.values()):
        watcher.cancel(bpy.context)
    _watches.clear()
    _pending.clear()
    if bpy.app.timers.is_registered(_flush_pending):
        bpy.app.timers.unregister(_flush_pending)


def _mesh(result, materials, params):
    from .body_rebuild import _mesh as implementation
    return implementation(globals(), result, materials, params)


def _write_parameters(obj, params):
    # Restoring an explicitly selected old mode snapshot may predate fields
    # such as prism sides. Normalize only at this write seam, never on load.
    params = validate_parameters(params)
    for key, value in params.items():
        setattr(obj.isb_body, key, value)
    obj['isb_body_applied_parameters'] = json.dumps(params, sort_keys=True, separators=(',', ':'))


def _analysis(image, path, kind, threshold):
    from .shape_ops import image_pixels
    pixels = image_pixels(image)
    alpha = pixels['alpha'].astype(np.float32) / 255.
    try:
        analysis = analyze_body(alpha, path, kind=kind, alpha_threshold=threshold, preserve_topology=True,
                                components=True, refine_edges=True, edge_guidance=pixels['preview'])
    except ValueError:
        if kind != 'AUTO':
            raise
        # Small or fragmented selections can still be valid local surfaces.
        # The selector checks emptiness; only the primitive fitter is optional.
        analysis = dict(requested_kind='AUTO', resolved_kind='FREE', fallback=True,
                        scores={}, warnings=[], reason='轮廓不适合轴向拟合')
    if kind == 'AUTO':
        analysis.update(_auto_alpha=alpha, _auto_path=path, _auto_threshold=threshold)
    return analysis


def _body_payload(depth, kind):
    if depth is None:
        return None
    try:
        return depth.body_payload()
    except ValueError:
        # Legacy normalized depth can still be sampled by the local builder.
        # Invalid camera metadata or other corrupt inputs retain their errors.
        if kind == 'AUTO' and getattr(depth, 'raw_z', object()) is None:
            return None
        raise


def _write_auto(obj, analysis):
    parts = analysis.get('parts')
    if parts is not None:
        obj['isb_body_parts'] = json.dumps(parts, sort_keys=True, ensure_ascii=False)
    elif 'isb_body_parts' in obj:
        del obj['isb_body_parts']
    plan = analysis.get('auto_form')
    if plan is None:
        for key in ('isb_auto_strategy', 'isb_auto_reason', 'isb_auto_features', 'isb_auto_selector_version', 'isb_auto_confidence'):
            if key in obj:
                del obj[key]
        return
    obj['isb_auto_strategy'] = plan['strategy']
    obj['isb_auto_reason'] = plan['reason']
    obj['isb_auto_features'] = json.dumps(plan['features'], sort_keys=True, ensure_ascii=False)
    obj['isb_auto_selector_version'] = plan['version']
    confidence = plan.get('confidence')
    if isinstance(confidence, (int, float)) and 0 <= confidence <= 1:
        obj['isb_auto_confidence'] = float(confidence)
    elif 'isb_auto_confidence' in obj:
        del obj['isb_auto_confidence']


def _build_geometry(analysis,values,width,height,payload=None,rgb=None):
    if values['kind'] in {'ROUND', 'CYLINDER', 'SPHERE'}:
        from .geometry.body_parts import build_parts
        def local_builder(*args):
            from .shape_ops import build_local_attachment
            return build_local_attachment(*args)
        combined = build_parts(analysis, values, width, height, local_builder)
        if combined is not None:
            return combined
    if analysis.get('component_plan'):
        from .shape_ops import build_vessel_components
        combined = build_vessel_components(analysis, values, width, height, payload)
        if combined is not None:
            return combined
    if values['kind'] == 'AUTO' and '_auto_alpha' in analysis:
        from .geometry.auto_form import select_form
        plan = select_form(analysis['_auto_alpha'], analysis['_auto_path'],
            alpha_threshold=analysis['_auto_threshold'],
            analysis=analysis if 'profile_radius' in analysis else None,
            payload=payload if values['depth_assist'] == 'AUTO' else None)
        analysis = dict(analysis, auto_form=plan)
        for key in ('_auto_alpha', '_auto_path', '_auto_threshold'):
            analysis.pop(key, None)
        if plan['strategy'] != 'PROFILE':
            return None, {'applied':False}, analysis
        if plan['body_kind'] is not None:
            analysis.update(resolved_kind=plan['body_kind'], fallback=False, reason='')
            analysis['warnings'] = [item for item in analysis.get('warnings', [])
                                    if item != '自动：未识别，按鼓起']
    correction = None
    if values.get('model_correction'):
        from .geometry.body_correction import build_corrected_body
        result, correction, corrected_analysis = build_corrected_body(analysis, payload,
            width=width, height=height, parameters=values, rgb=rgb)
        if result is not None:
            return result, correction, corrected_analysis
    result, fit, analysis = _build_original_geometry(analysis,values,width,height,payload)
    if result is None and analysis.get('auto_form', {}).get('strategy') == 'PROFILE':
        analysis['auto_form'] = dict(analysis['auto_form'], strategy='ORGANIC',
            reason='截面拟合未通过轮廓校验，保留局部体积', body_kind=None)
    if correction is not None:
        fit.update({key:value for key,value in correction.items() if key.startswith('correction_')})
        fit['warnings'] = list(dict.fromkeys(list(fit.get('warnings', [])) + list(correction.get('warnings', []))))
    return result, fit, analysis


def _build_original_geometry(analysis,values,width,height,payload=None):
    if payload is not None and values['depth_assist']=='AUTO':
        from .geometry.body_depth import build_depth_body
        return build_depth_body(analysis,payload,width=width,height=height,
                                parameters=dict(values, preserve_profile=True))
    if analysis['fallback'] or values['kind']=='FREE':
        return None,{'applied':False},analysis
    result=build_body(analysis,width=width,height=height,preserve_profile=True,
                      **{key:values[key] for key in BUILD_FIELDS})
    return result,{'applied':False},analysis


def _warnings(analysis, result, fit):
    return '；'.join(dict.fromkeys(list(analysis.get('warnings', [])) +
        list(result.get('warnings', [])) + list(fit.get('warnings', []))))


def _atlas(image, analysis, result, width, height, fit, payload, values, prepared=None):
    from .body_textures import prepare_body_atlas, commit_body_atlas
    if prepared is None:
        texture, layout = prepare_body_atlas(image, analysis, result, width=width, height=height,
            fit=fit, payload=payload, parameters=values)
    else:
        texture, layout = commit_body_atlas(image, prepared)
    for key in ('color_loop_uv', 'face_regions', 'face_smooth', 'normal_valid'):
        result[key] = layout[key]
    return texture, layout


def _fit_json(fit):
    return json.dumps(fit,default=lambda value:value.tolist(),ensure_ascii=False)


def _prepare_steps(image, path, values, width, height, threshold, payload):
    from .body_rebuild import _prepare_steps as implementation
    return implementation(globals(), image, path, values, width, height, threshold, payload)


def prepare_create_steps(context, reference, path_uv, kind='AUTO', params=None, depth=None,
                         alpha_threshold=None, fine_outline=None, thickness=.06):
    from .body_rebuild import prepare_create_steps as implementation
    return implementation(globals(), context, reference, path_uv, kind, params, depth, alpha_threshold, fine_outline, thickness)


def prepare_rebuild_steps(obj, values, depth=None):
    from .body_rebuild import prepare_rebuild_steps as implementation
    return implementation(globals(), obj, values, depth)


def _captured_context(context):
    return {key: getattr(context, key) for key in ('window', 'area', 'region', 'collection')
            if getattr(context, key, None) is not None}


def _guard_target(obj, *, rebuild=False):
    from .ai_jobs import image_fingerprint
    uid, scene_uid = obj.session_uid, bpy.context.scene.session_uid
    image = obj.isb.source_image if rebuild else obj.data
    fingerprint = image_fingerprint(image)
    image_metadata = (image.session_uid, tuple(image.size), image.colorspace_settings.name, image.alpha_mode)
    matrix = obj.matrix_world.copy()
    display = None if rebuild else (obj.empty_display_size, tuple(obj.empty_image_offset))
    signature = obj.isb.mesh_signature if rebuild else None
    def validate(final):
        try:
            target = bpy.data.objects.get(obj.name)
            valid = target is not None and target.session_uid == uid
        except ReferenceError:
            valid = False
        if (not valid or bpy.context.mode != 'OBJECT' or bpy.context.scene.session_uid != scene_uid
                or target.name not in bpy.context.scene.objects or target.matrix_world != matrix):
            raise ValueError('目标、场景或模式已改变，请重试')
        if rebuild and target.isb.mesh_signature != signature:
            raise ValueError('体块已改变，请重新调整')
        if not rebuild and (target.empty_display_size, tuple(target.empty_image_offset)) != display:
            raise ValueError('参考图尺寸已改变，请重试')
        if final:
            current_image = target.isb.source_image if rebuild else target.data
            current_metadata = (current_image.session_uid, tuple(current_image.size),
                                current_image.colorspace_settings.name, current_image.alpha_mode)
            if current_metadata != image_metadata or image_fingerprint(current_image) != fingerprint:
                raise ValueError('原图已改变，请重试')
            if rebuild:
                _editable(target)
    return validate


def queue_create(context, reference, path, kind, params=None, thickness=.06, closure=False):
    from .licensing import require_active
    require_active()
    from . import body_progress
    override = _captured_context(context)
    validate = _guard_target(reference)
    def commit(token):
        with bpy.context.temp_override(**override):
            result = bpy.ops.isb.create_body('EXEC_DEFAULT', True, reference_name=reference.name,
                path_uv=encode_path(path), kind=kind, prepared_token=token, closure=closure)
            if result != {'FINISHED'}:
                raise ValueError('体块未生成，已保留原图')
    return body_progress.start(prepare_create_steps(context, reference, path, kind, params=params, thickness=thickness),
        key=('create', uuid.uuid4().hex), name=reference.name, validate=validate, commit=commit, context=override)


def queue_rebuild(context, obj, values, request=None):
    from . import body_progress
    override = _captured_context(context)
    guard = _guard_target(obj, rebuild=True)
    uid = obj.session_uid
    if request is None:
        _pending.pop(uid, None)
    def validate(final):
        guard(final)
        if request is not None and _pending.get(uid) is not request:
            raise ValueError('已采用较新的参数调整')
    def finish():
        if request is not None and _pending.get(uid) is request:
            _pending.pop(uid, None)
    def commit(token):
        with bpy.context.temp_override(**override):
            result = bpy.ops.isb.rebuild_body('EXEC_DEFAULT', True, object_name=obj.name,
                parameters_json=json.dumps(values), prepared_token=token)
            if result != {'FINISHED'}:
                raise ValueError('体块未调整，已保留原结果')
        finish()
    def error(exc):
        finish()
        from . import log
        log.logger().warning('Body rebuild cancelled: %s', exc)
    return body_progress.start(prepare_rebuild_steps(obj, values), key=('rebuild', uid),
        name=obj.name, validate=validate, commit=commit, on_error=error, context=override)


def _write_depth(obj,payload,depth=None,fit=None):
    if payload is not None:
        from .body_depth_assets import store_payload
        obj['isb_depth_asset']=store_payload(payload)
        obj['isb_has_depth']=True
    if depth is not None:
        obj.isb.depth_manifest=str(depth.manifest)
        obj['isb_depth_model']=json.dumps({key:depth.metadata.get(key) for key in
            ('model_id','model_revision','provider','intrinsics_convention')})
    if fit is not None:obj['isb_body_depth_fit']=_fit_json(fit)


def create_body(context, reference, path_uv, kind='AUTO', params=None, depth=None,
                alpha_threshold=None,fine_outline=None,prepared=None,thickness=.06,closure=False):
    from .licensing import require_active
    require_active()
    from .body_rebuild import create_body as implementation
    obj = implementation(globals(), context, reference, path_uv, kind, params, depth, alpha_threshold, fine_outline, prepared, thickness, closure)
    _result_feedback(obj, obj.get('isb_creation_seconds'))
    return obj


def _result_feedback(obj, seconds=None):
    # Feedback follows a successful commit; a UI failure cannot undo that fact.
    try:
        from .feedback import generated
        generated(obj, seconds=seconds)
    except Exception:
        from . import log
        log.logger().warning('Body committed but result feedback was unavailable')


def rebuild_body(obj, values, depth=None, prepared=None):
    _editable(obj)
    values = validate_parameters(values)
    if values == parameters(obj) and depth is None and _same_inputs(obj) and _applied_parameters_match(obj, values):
        return obj
    started = time.monotonic()
    if (values['model_correction'] or parameters(obj)['model_correction']
            or obj.get('isb_body_mode_original_mesh') is not None):
        from .body_modes import rebuild
        build = _rebuild_body if prepared is None else lambda obj, values, depth: _rebuild_body(obj, values, depth, prepared)
        result = rebuild(obj, values, depth, build, parameters, _write_parameters)
    else:
        result = _rebuild_body(obj, values, depth, prepared) if prepared is not None else _rebuild_body(obj, values, depth)
    _result_feedback(result, time.monotonic() - started)
    return result


def _same_inputs(obj):
    if not obj.get('isb_body_input_stamp'):
        return False
    from .body_modes import input_stamp
    return obj['isb_body_input_stamp'] == input_stamp(obj)


def _applied_parameters_match(obj, values):
    """RNA floats round to float32; externally changed RNA is not a no-op."""
    try:
        applied = json.loads(obj['isb_body_applied_parameters'])
    except (KeyError, TypeError, ValueError):
        return False
    return set(applied) == set(values) and all(
        math.isclose(value, applied[key], rel_tol=1e-7, abs_tol=1e-8)
        if type(value) in (int, float) and type(applied[key]) in (int, float)
        else value == applied[key] for key, value in values.items())


def _rebuild_body(obj, values, depth=None, prepared=None):
    from .body_rebuild import _rebuild_body as implementation
    return implementation(globals(), obj, values, depth, prepared)


def update_body_depth(obj,depth,prepared=None):
    return rebuild_body(obj,parameters(obj),depth=depth,prepared=prepared)


class ISB_OT_create_body(bpy.types.Operator):
    bl_idname = 'isb.create_body'
    bl_label = '生成体块'
    bl_options = {'UNDO'}
    reference_name: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})
    path_uv: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})
    prepared_token: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})
    closure: BoolProperty(default=False, options={'HIDDEN', 'SKIP_SAVE'})
    kind: EnumProperty(items=BODY_ITEMS, default='AUTO', options={'SKIP_SAVE'})
    sides: IntProperty(name='多棱柱边数', default=6, min=3, max=64, options={'SKIP_SAVE'})
    depth_ratio: FloatProperty(name='拉伸', default=1., min=.05, max=10., options={'SKIP_SAVE'})
    thickness: FloatProperty(name='厚度', default=.06, min=0., max=100., options={'SKIP_SAVE'})

    @classmethod
    def poll(cls, context):
        return context.mode == 'OBJECT'

    def execute(self, context):
        try:
            reference = bpy.data.objects.get(self.reference_name) if self.reference_name else context.active_object
            path = decode_path(self.path_uv) if self.path_uv else FULL_PATH
            params = dict(sides=self.sides, depth_ratio=self.depth_ratio)
            from .generation_ops import start_generation
            if self.kind=='GENERATE':
                start_generation(reference,path,depth_ratio=self.depth_ratio)
                return {'CANCELLED'}  # The final mesh owns one Undo step.
            from .reference_ai import body_depth_ready,enqueue_body_depth
            if not self.prepared_token and self.kind!='FREE':
                try:
                    use_depth = body_depth_ready()
                except ValueError as exc:
                    from .feedback import publish
                    publish(str(exc), outcome='rejected')
                    return {'CANCELLED'}
                if use_depth:
                    enqueue_body_depth(reference,path,self.kind,params=params,thickness=self.thickness,closure=self.closure)
                    return {'CANCELLED'}  # The async apply owns the single Undo step.
            if not self.prepared_token and not bpy.app.background:
                queue_create(context, reference, path, self.kind, params=params, thickness=self.thickness,closure=self.closure)
                return {'CANCELLED'}
            from . import body_progress
            prepared = body_progress.take(self.prepared_token) if self.prepared_token else None
            obj = create_body(context, reference, path, self.kind, params=params, prepared=prepared,
                              thickness=self.thickness,closure=self.closure)
            from .cutout_tool import show_textures
            show_textures(context)
        except Exception as exc:
            report_error(self, exc)
            return {'CANCELLED'}
        return {'FINISHED'}


class ISB_OT_rebuild_body(bpy.types.Operator):
    bl_idname = 'isb.rebuild_body'
    bl_label = '调整体块'
    bl_options = {'UNDO', 'INTERNAL'}
    object_name: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})
    parameters_json: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})
    prepared_token: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})

    @classmethod
    def poll(cls, context):
        return context.mode == 'OBJECT'

    def execute(self, context):
        try:
            obj = bpy.data.objects.get(self.object_name) if self.object_name else context.active_object
            if len(self.parameters_json) > 4096:
                raise ValueError('体块参数过长')
            values = json.loads(self.parameters_json)
            if not self.prepared_token and not bpy.app.background:
                queue_rebuild(context, obj, values)
                return {'CANCELLED'}
            from . import body_progress
            prepared = body_progress.take(self.prepared_token) if self.prepared_token else None
            rebuild_body(obj, values, prepared=prepared)
            from .cutout_tool import show_textures
            show_textures(context)
            if obj.get('isb_body_warnings'):
                self.report({'INFO'}, obj['isb_body_warnings'])
        except Exception as exc:
            report_error(self, exc)
            return {'CANCELLED'}
        return {'FINISHED'}


class ISB_OT_body_reidentify(bpy.types.Operator):
    bl_idname = 'isb.body_reidentify'
    bl_label = '重新识别'
    bl_options = {'UNDO'}

    @classmethod
    def poll(cls, context):
        return is_body(context.active_object) and context.mode == 'OBJECT'

    def execute(self, context):
        try:
            obj = context.active_object
            values = parameters(obj)
            values.update(kind='AUTO', segments=48)
            if not bpy.app.background:
                queue_rebuild(context, obj, values)
                return {'CANCELLED'}
            rebuild_body(obj, values)
        except Exception as exc:
            report_error(self, exc)
            return {'CANCELLED'}
        return {'FINISHED'}


class ISB_OT_refine_body_texture(bpy.types.Operator):
    bl_idname = 'isb.refine_body_texture'
    bl_label = '精细贴图'
    bl_description = '主动用原图重建最高4096贴图；保留当前几何和材质控制，不运行AI'
    bl_options = {'UNDO'}

    @classmethod
    def poll(cls, context):
        return is_body(context.active_object) and context.mode == 'OBJECT'

    def execute(self, context):
        try:
            from .body_refine import refine_body_texture
            obj = refine_body_texture(globals(), context.active_object)
        except Exception as exc:
            report_error(self, exc)
            return {'CANCELLED'}
        try:
            from .feedback import publish
            publish('精细贴图已完成', obj, details={'texture_full': True})
        except Exception:
            from . import log
            log.logger().warning('Full texture committed but result feedback was unavailable')
        return {'FINISHED'}


CLASSES = (ISB_PG_body, ISB_PG_body_edit, ISB_OT_create_body, ISB_OT_rebuild_body,
           ISB_OT_body_reidentify, ISB_OT_body_edit_watch, ISB_OT_refine_body_texture)


def register_properties():
    bpy.types.Object.isb_body = PointerProperty(type=ISB_PG_body)
    bpy.types.WindowManager.isb_body_edit = PointerProperty(type=ISB_PG_body_edit, options={'SKIP_SAVE'})
    for handlers in (bpy.app.handlers.undo_post, bpy.app.handlers.redo_post, bpy.app.handlers.load_pre):
        if clear_pending not in handlers:
            handlers.append(clear_pending)


def unregister_properties():
    clear_pending()
    for handlers in (bpy.app.handlers.undo_post, bpy.app.handlers.redo_post, bpy.app.handlers.load_pre):
        if clear_pending in handlers:
            handlers.remove(clear_pending)
    for owner, name in ((bpy.types.Object, 'isb_body'), (bpy.types.WindowManager, 'isb_body_edit')):
        if hasattr(owner, name):
            delattr(owner, name)
