"""Rectify one selected planar face without altering its source photograph."""
import json
import time
import uuid

import bpy
import numpy as np
from bpy.props import BoolProperty, FloatProperty, StringProperty

from .error_reporting import report_error
from .geometry.cutout import decode_path, encode_path


def selection_preview(image, path, max_side=320):
    """Read selected original scanlines, with bounded output and no full RGB copy."""
    w, h = image.size
    points = np.asarray(path, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
        raise ValueError('单面选区无效')
    low = np.maximum(0, np.floor(points.min(axis=0)*(w,h)).astype(int)-3)
    high = np.minimum((w,h), np.ceil(points.max(axis=0)*(w,h)).astype(int)+3)
    cw, ch = high-low
    if min(cw, ch) < 8:
        raise ValueError('所选面像素过少，请扩大圈选')
    factor = min(1., max_side/max(cw,ch))
    sw, sh = max(8, round(cw*factor)), max(8, round(ch*factor))
    xs = np.minimum(cw-1, ((np.arange(sw)+.5)*cw/sw).astype(int))
    ys = np.minimum(ch-1, ((np.arange(sh)+.5)*ch/sh).astype(int)) + low[1]
    preview = np.empty((sh,sw,3), dtype=np.float32)
    for i, y in enumerate(ys):
        start = int((y*w+low[0])*4)
        row = np.asarray(image.pixels[start:start+int(cw*4)],dtype=np.float32).reshape(-1,4)
        preview[i] = row[xs,:3]
    return preview, (low[0]/w, low[1]/h, cw/w, ch/h)


def thickness_modifier(obj):
    if obj is None or obj.type != 'MESH' or obj.isb.geometry_type != 'PERSPECTIVE':
        raise ValueError('请选择单面透视对象')
    modifier = obj.modifiers.get('ISB Perspective Thickness')
    if modifier is None or modifier.type != 'SOLIDIFY':
        raise ValueError('单面厚度修改器缺失，请在修改器面板检查')
    return modifier


def request_covers_path(request,path,image_size):
    """Only an existing crop that contains the whole selected face is reusable."""
    try:
        if request.get('image_size')!=list(image_size):return False
        x0,y0,x1,y1=map(float,request['crop_pixels'])
        w,h=map(float,image_size)
        if not (0<=x0<x1<=w and 0<=y0<y1<=h):return False
        points=np.asarray(path,dtype=float)*[w,h]
        return bool(points.ndim==2 and points.shape[1]==2 and len(points)>=3
            and np.isfinite(points).all() and np.all(points>=[x0-1e-6,y0-1e-6])
            and np.all(points<=[x1+1e-6,y1+1e-6]))
    except (KeyError,ValueError,TypeError):return False


def cached_depth_payload(reference,path=None):
    """Keep the matching sample, including its normal asset; never warm AI."""
    from . import ai_jobs
    from .reference_ai import DepthSample
    from .adaptive_depth_cache import valid_depth_normal_asset
    if ai_jobs.preferences().ai_depth_quality == 'FREE':
        return None
    fingerprint=ai_jobs.image_fingerprint(reference.data)
    for job in reversed(ai_jobs.JOBS):
        if (job.get('operation')=='depth' and job.get('status')=='SUCCEEDED'
                and job.get('image_fingerprint')==fingerprint and job.get('result')
                and (job.get('auto_request') or {}).get('image_size')==list(reference.data.size)
                and (path is None or request_covers_path(job.get('auto_request') or {},path,reference.data.size))):
            try:
                if not ai_jobs.depth_settings_match(job) or not valid_depth_normal_asset(job):
                    continue
                sample = DepthSample(job)
                sample.body_payload()
                return sample
            except (ValueError,OSError,KeyError,TypeError):continue
    return None


def prepare_face_steps(context,reference,path,*,explicit_corners=False,thickness=.06,edge_length=.025,depth=None,closure=False):
    """Pure preparation between redraws; no Blender data blocks are created."""
    from .geometry.perspective import fit_face_steps,build_face_geometry,analyze_face_cutout,rectified_normal_transform
    from .shape_ops import reference_frame,image_pixels,triangulate
    from . import perspective_retry
    started=time.perf_counter()
    width,height,matrix=reference_frame(reference)
    pixels=image_pixels(reference.data)
    if depth is None:
        depth=cached_depth_payload(reference,path)
    payload=depth.body_payload() if hasattr(depth,'body_payload') else depth
    if payload is None and not explicit_corners:
        perspective_retry.remember(context,reference,path,thickness=thickness,edge_length=edge_length,
            closure=closure,explicit_corners=explicit_corners)
        raise ValueError('缺少深度；在侧栏点击补算深度后重试')
    rgb,rgb_rect=(None,(0.,0.,1.,1.)) if explicit_corners else selection_preview(reference.data,path)
    yield dict(percent=5,stage='读取选区')
    steps=fit_face_steps(path,alpha=pixels['alpha'],rgb_preview=rgb,rgb_rect=rgb_rect,
        image_size=pixels['size'],explicit_corners=explicit_corners,depth_payload=payload,require_depth=not explicit_corners)
    while True:
        try:stage=next(steps)
        except StopIteration as done:plan=done.value;break
        # Counts are completed bounded passes, not guessed elapsed time.
        if stage['stage'].startswith('检查'):percent=12
        elif stage['stage']=='复用已验证平面':percent=90
        else:percent=15+int(75*stage['done']/max(1,stage['total']))
        yield dict(percent=percent,stage=f"{stage['stage']} {stage['done']}/{stage['total']}")
    if not plan['applied']:
        from .feedback import publish
        publish('未找到可靠平面 → 按 3 用四角折线',outcome='rejected',details={'reason':plan['reason']})
        raise ValueError(plan['reason'])
    analysis=analyze_face_cutout(plan,pixels['alpha'],edge_length=edge_length)
    topology=triangulate(analysis,refine=False)
    result=build_face_geometry(plan,width=width,height=height,thickness=0.,edge_length=edge_length,
        front_topology=topology)
    result['stats'].update(components=analysis['stats']['components'],holes=analysis['stats']['holes'])
    source_quad=np.asarray(plan['source_quad'])
    side_analysis=dict(mask=analysis['mask'],bounds_uv=(source_quad.min(axis=0),source_quad.max(axis=0)))
    normal_transform=(rectified_normal_transform(plan,payload,observed_alpha=pixels['alpha'])
        if hasattr(depth,'normal_image') else None)
    if not np.isfinite(thickness) or not 0<=thickness<=100.:raise ValueError('单面厚度无效')
    yield dict(percent=95,stage='单面网格已准备')
    return dict(plan=plan,result=result,pixels=pixels,width=width,height=height,matrix=matrix,
        started=started,reference_uid=reference.session_uid,image_uid=reference.data.session_uid,
        path=encode_path(path),explicit_corners=explicit_corners,edge_length=edge_length,
        normal_depth=depth if normal_transform is not None else None,normal_transform=normal_transform,
        side_analysis=side_analysis)


def queue_face(context,reference,path,*,explicit_corners=False,thickness=.06,edge_length=.025,closure=False,depth=None,
        on_success=None,on_error=None,on_cancel=None):
    from .licensing import require_active
    require_active()
    from . import body_progress,ai_jobs,perspective_retry
    from .body_ops import _captured_context,_guard_target
    if depth is None and ai_jobs.preferences().ai_depth_quality != 'FREE':
        depth=cached_depth_payload(reference,path)
        if depth is None:
            perspective_retry.remember(context,reference,path,thickness=thickness,edge_length=edge_length,
                closure=closure,explicit_corners=explicit_corners)
            return perspective_retry.request(context,explicit=False)
    override=_captured_context(context)
    guard=_guard_target(reference)
    epoch=ai_jobs._epoch
    generation=perspective_retry.generation(context)
    def validate(final):
        guard(final)
        if ai_jobs._epoch!=epoch or perspective_retry.generation(context)!=generation:
            raise ValueError('选区或撤销状态已改变，请重试')
    def commit(token):
        with bpy.context.temp_override(**override):
            result=bpy.ops.isb.create_perspective_face('EXEC_DEFAULT',True,
                reference_name=reference.name,path_uv=encode_path(path),explicit_corners=explicit_corners,
                thickness=thickness,edge_length=edge_length,closure=closure,prepared_token=token)
            if result!={'FINISHED'}:raise ValueError('单面未生成，已保留原图')
        if on_success:on_success()
    def error(exc):
        from .feedback import publish
        publish(str(exc),outcome='rejected')
        if on_error:on_error(exc)
    key=('perspective',context.window.as_pointer() if context.window else 0)
    return body_progress.start(prepare_face_steps(context,reference,path,explicit_corners=explicit_corners,
        thickness=thickness,edge_length=edge_length,depth=depth,closure=closure),key=key,
        name=reference.name,validate=validate,commit=commit,on_error=error,on_cancel=on_cancel,context=override)


def create_face(context, reference, path, *, explicit_corners=False, thickness=.06, edge_length=.025, depth=None, closure=False, prepared=None):
    from .licensing import require_active
    require_active()
    from . import ai_jobs
    from .adapters.materials import create_shape_material, create_body_material, copy_surface_controls
    from .adapters.meshes import mesh_signature
    from .body_ops import _mesh
    from .body_textures import prepare_body_texture
    from .image_ops import _remove_unused
    from .shape_ops import shared_reference_image
    if context.mode != 'OBJECT':
        raise ValueError('请先回到物体模式')
    from .geometry.perspective import _drain
    if prepared is None:
        prepared=_drain(prepare_face_steps(context,reference,path,explicit_corners=explicit_corners,
            thickness=thickness,edge_length=edge_length,depth=depth,closure=closure))
    if (prepared['reference_uid']!=reference.session_uid or prepared['image_uid']!=reference.data.session_uid
            or prepared['path']!=encode_path(path) or prepared['explicit_corners']!=explicit_corners
            or prepared['edge_length']!=edge_length):
        raise ValueError('单面准备结果与当前请求不符')
    plan,result,pixels=(prepared[key] for key in ('plan','result','pixels'))
    width,height,matrix,started=(prepared[key] for key in ('width','height','matrix','started'))
    image = normal_image = side_image = mesh = obj = None
    materials = []
    existing_images = {item.as_pointer() for item in bpy.data.images}
    selected, active = list(context.selected_objects), context.view_layer.objects.active
    try:
        image, source = shared_reference_image(reference.data)
        sample=prepared.get('normal_depth')
        normal_image=sample.normal_image() if sample is not None else None
        materials.append(create_shape_material(image, name='ISB 单面透视',
            preserve=float(ai_jobs.preferences().preserve_image_colors),normal_image=normal_image,
            normal_rect=sample.uv_rect() if normal_image is not None else None,
            normal_transform=prepared.get('normal_transform')))
        materials.append(create_shape_material(image,name='ISB 单面背面'))
        side_image,side_rect=prepare_body_texture(image,prepared['side_analysis'],clean_fringe=True)
        materials.append(create_body_material(side_image,side_rect))
        materials[-1].name='ISB 单面侧边'
        for material in materials[1:]:
            copy_surface_controls(materials[0],material)
        mesh = _mesh(result, materials, dict(kind='SQUARE', back_mode='MIRROR'))
        # Solidify repeats the observed back texture and extrudes boundary UVs.
        # Real alpha boundaries keep holes open through both caps and rims.
        mesh.polygons.foreach_set('material_index',np.asarray(result['surface'],dtype=np.int32))
        obj = bpy.data.objects.new('ISB 单面透视', mesh)
        obj.matrix_world = matrix
        solidify = obj.modifiers.new('ISB Perspective Thickness', 'SOLIDIFY')
        solidify.thickness = thickness*max(result['stats']['width'], result['stats']['height'])
        solidify.offset = -1.
        solidify.material_offset = 1
        solidify.material_offset_rim = 2
        state = obj.isb
        state.managed = True
        state.geometry_type = 'PERSPECTIVE'
        state.schema_version = 2
        state.source_image = image
        state.object_uuid = str(uuid.uuid4())
        state.source_revision = 1
        state.source_hash, state.source_path = source['source_hash'], source['source_path']
        state.image_width, state.image_height = image.size
        state.height = state.applied_height = height
        state.mesh_signature = mesh_signature(mesh)
        obj['isb_path_uv'] = encode_path(path)
        obj['isb_source_reference'] = reference.name
        obj['isb_source_reference_object'] = reference
        obj['isb_perspective_version'] = 1
        obj['isb_perspective_plan'] = json.dumps(plan, default=lambda item: item.tolist(), ensure_ascii=False)
        obj['isb_perspective_note'] = '；'.join([plan['reason'], *result.get('warnings', [])])
        obj['isb_perspective_confidence'] = float(plan['confidence'])
        obj['isb_creation_seconds'] = time.perf_counter() - started
        context.collection.objects.link(obj)
        for other in selected:
            other.select_set(False)
        obj.select_set(True)
        context.view_layer.objects.active = obj
        from .closure_ops import apply_generated
        apply_generated(context,obj,closure)
        try:
            from .feedback import generated
            label='单面透视（可靠子面，按3指定完整面）' if plan.get('partial_selection') else '单面透视'
            generated(obj,kind=label,seconds=obj['isb_creation_seconds'])
        except Exception:
            from . import log
            log.logger().warning('Perspective committed but result feedback was unavailable')
        return obj
    except Exception:
        if obj is not None:
            bpy.data.objects.remove(obj, do_unlink=True)
        _remove_unused([mesh],materials,[item for item in (image,normal_image,side_image)
            if item is not None and item.as_pointer() not in existing_images])
        for other in selected:
            other.select_set(True)
        context.view_layer.objects.active = active
        raise


class ISB_OT_create_perspective_face(bpy.types.Operator):
    bl_idname = 'isb.create_perspective_face'
    bl_label = '校正单个透视面'
    bl_options = {'REGISTER', 'UNDO', 'INTERNAL'}
    reference_name: StringProperty(options={'SKIP_SAVE'})
    path_uv: StringProperty(default='[]', options={'SKIP_SAVE'})
    explicit_corners: BoolProperty(default=False, options={'SKIP_SAVE'})
    closure: BoolProperty(default=False, options={'SKIP_SAVE'})
    prepared_token: StringProperty(options={'HIDDEN','SKIP_SAVE'})
    thickness: FloatProperty(default=.06, min=0., max=100., options={'SKIP_SAVE'})
    edge_length: FloatProperty(default=.025, min=.0001, max=.2, options={'SKIP_SAVE'})

    def execute(self, context):
        try:
            reference=bpy.data.objects.get(self.reference_name);path=decode_path(self.path_uv)
            if not self.prepared_token and not bpy.app.background:
                queue_face(context,reference,path,explicit_corners=self.explicit_corners,
                    thickness=self.thickness,edge_length=self.edge_length,closure=self.closure)
                return {'CANCELLED'}
            from . import body_progress
            prepared=body_progress.take(self.prepared_token) if self.prepared_token else None
            obj = create_face(context,reference,path,
                explicit_corners=self.explicit_corners, thickness=self.thickness, edge_length=self.edge_length,
                closure=self.closure,prepared=prepared)
            self.report({'INFO'}, obj['isb_perspective_note'])
            return {'FINISHED'}
        except Exception as exc:
            report_error(self, exc)
            return {'CANCELLED'}


class ISB_PT_perspective(bpy.types.Panel):
    bl_idname = 'ISB_PT_perspective'
    bl_label = '单面透视'
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'OcTap Image3D'

    @classmethod
    def poll(cls, context):
        from .panel import native_sidebar
        if not native_sidebar(context):return False
        obj = context.active_object
        return bool(obj and obj.type == 'MESH' and obj.isb.managed and obj.isb.geometry_type == 'PERSPECTIVE')

    def draw(self, context):
        from .panel import draw_shape_material
        self.layout.label(text='仅校正所选平面；宽高为估计值', icon='INFO')
        self.layout.label(text='F 调整厚度；原图保持不变')
        try:
            self.layout.prop(thickness_modifier(context.active_object), 'thickness', text='厚度')
        except ValueError as exc:
            self.layout.label(text=str(exc), icon='INFO')
        draw_shape_material(self.layout, context.active_object)


from .perspective_retry import ISB_OT_retry_perspective_depth

CLASSES = (ISB_OT_create_perspective_face, ISB_OT_retry_perspective_depth, ISB_PT_perspective)
