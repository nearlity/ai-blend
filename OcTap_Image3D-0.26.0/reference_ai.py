"""Reference-image AI requests with captured crops and automatic undoable results."""
import hashlib
import math
from pathlib import Path
import time

import bpy
import numpy as np
from bpy.props import EnumProperty, FloatProperty, IntProperty, StringProperty

from . import ai_jobs
from .clipboard_ops import image_reference
from .error_reporting import report_error
from .geometry.cutout import decode_path, normalize_path
from .shape_ops import create_shape, cutout_crop, image_pixels, reference_frame, update_shape_depth

FULL_PATH = [(0., 0.), (1., 0.), (1., 1.), (0., 1.)]
DEFAULT_RELIEF_RATIO = .35
_keymaps = []
_status_workspaces = set()


def _user_jobs():
    return [j for j in ai_jobs.JOBS if j.get('auto_request') and not j.get('speculative')]


def refresh_progress():
    from .cutout_tool import _editors
    if _editors: return
    job = next((j for j in _user_jobs() if j['status'] not in ai_jobs.TERMINAL), None)
    for window in bpy.context.window_manager.windows:
        workspace = window.workspace
        if job:
            workspace.status_text_set('图片 AI · ' + job['detail'][:100] + ' · Esc 取消')
            _status_workspaces.add(workspace.name)
        elif workspace.name in _status_workspaces:
            workspace.status_text_set(None)
            _status_workspaces.discard(workspace.name)


def register_shortcuts():
    kc = bpy.context.window_manager.keyconfigs.addon
    if kc and not _keymaps:
        km = kc.keymaps.new(name='Object Mode', space_type='EMPTY')
        _keymaps.append((km, km.keymap_items.new('isb.cancel_current_ai', 'ESC', 'PRESS')))


def unregister_shortcuts():
    for km, item in _keymaps: km.keymap_items.remove(item)
    _keymaps.clear()
    for workspace in bpy.data.workspaces:
        if workspace.name in _status_workspaces: workspace.status_text_set(None)
    _status_workspaces.clear()


def target_image(obj):
    if obj.type == 'EMPTY' and obj.empty_display_type == 'IMAGE':
        return obj.data
    if obj.type == 'MESH' and obj.isb.managed and obj.isb.geometry_type in {'SHAPE','BODY'}:
        return obj.isb.source_image
    raise ValueError('请选择图片参考或剪出形状')


def _resize_crop(crop, ow, oh):
    ch, cw = crop.shape[:2]
    if (ow, oh) == (cw, ch):
        return crop
    xs = np.clip((np.arange(ow) + .5) * cw / ow - .5, 0, cw - 1)
    ys = np.clip((np.arange(oh) + .5) * ch / oh - .5, 0, ch - 1)
    xa, ya = xs.astype(int), ys.astype(int)
    xb, yb = np.minimum(xa + 1, cw - 1), np.minimum(ya + 1, ch - 1)
    fx, fy = (xs - xa)[None, :, None], (ys - ya)[:, None, None]
    return ((crop[ya[:, None], xa] * (1 - fx) + crop[ya[:, None], xb] * fx) * (1 - fy)
            + (crop[yb[:, None], xa] * (1 - fx) + crop[yb[:, None], xb] * fx) * fy)


def _save_capture_pixels(crop, image, path):
    height, width = crop.shape[:2]
    temp = bpy.data.images.new('ISB AI input', width, height, alpha=True)
    try:
        temp.colorspace_settings.name = image.colorspace_settings.name
        temp.pixels.foreach_set(np.ascontiguousarray(crop, dtype=np.float32).ravel())
        temp.file_format = 'PNG'; temp.filepath_raw = str(path); temp.save()
    finally:
        bpy.data.images.remove(temp)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def capture(obj, directory, operation, request, *, max_side=None):
    if obj is None: raise ValueError('请先选中图片参考或剪出形状')
    if obj.library or obj.override_library:
        raise ValueError('请先将链接或库覆盖对象转为本地，再运行图片 AI')
    image = target_image(obj)
    if operation in {'depth','generate'} and obj.type == 'EMPTY': reference_frame(obj)
    fingerprint = ai_jobs.image_fingerprint(image)
    width, height = image.size
    if min(width, height) < 1 or width * height > 33554432:
        raise ValueError('图片尺寸无效或超过处理预算')
    request = dict(request)
    if operation != 'depth':
        request.pop('input_format', None)
    if operation == 'upscale':
        if obj.type != 'EMPTY':
            raise ValueError('请先对图片参考高清放大，再剪出形状')
        scale = request.get('upscale_scale', 2)
        if type(scale) is not int or scale not in (2, 4) or width * height * scale * scale > 16777216:
            raise ValueError('高清结果最多 1677 万像素，请降低倍率或先缩小原图')
    points = normalize_path(request.get('path_uv', FULL_PATH))
    request['path_uv'] = [list(point) for point in points]
    generation_pixels = None
    if operation == 'generate':
        from .generation_ops import input_pixels
        generation_pixels = input_pixels(image, request)
    if operation in {'background', 'upscale'}:
        x0, y0, x1, y1 = 0, 0, width, height
    else:
        # Same visible-content box as the mesh, so small cutouts on large
        # sheets get the full inference resolution.
        alpha = generation_pixels[:,:,3]*255. if generation_pixels is not None else image_pixels(image, fingerprint)['alpha']
        x0, y0, x1, y1 = cutout_crop(alpha, points,
                                     float(request.get('alpha_threshold', .1)))
    cw, ch = x1 - x0, y1 - y0
    if operation == 'generate' and request.get('reference_frame'):
        frame = request['reference_frame']
        fw, fh = frame['width'], frame['height']
        scale = max(cw / width * fw, ch / height * fh)
        local = np.diag([scale, scale, scale * request.get('depth_ratio', 1.), 1.])
        local[0, 3] = ((x0+x1) / (2*width) - .5) * fw
        local[1, 3] = ((y0+y1) / (2*height) - .5) * fh
        request['import_transform'] = (np.asarray(frame['matrix']) @ local).tolist()
    # Background preserves the original RGB and dimensions. Depth only sends
    # the selected crop and resizes it before crossing the worker boundary.
    limit = max(width, height) if operation in {'background', 'upscale'} else (
        ai_jobs.preferences().ai_max_side if max_side is None else max_side)
    if operation == 'generate':limit = 1024 if request.get('cutout_complete') else 512
    ratio = min(1., limit / max(cw, ch))
    ow, oh = max(1, round(cw * ratio)), max(1, round(ch * ratio))
    if operation in {'background', 'upscale'}:
        input_hash = ai_jobs._save_input(image, directory / 'input.png')
    else:
        if generation_pixels is None:
            pixels = np.empty(width * height * 4, dtype=np.float32)
            image.pixels.foreach_get(pixels)
            pixels = pixels.reshape(height, width, 4)
        else:pixels = generation_pixels
        if operation == 'generate':
            appearance_ratio = min(1., 4096 / max(cw, ch))
            aw, ah = max(1, round(cw * appearance_ratio)), max(1, round(ch * appearance_ratio))
            appearance = _resize_crop(pixels[y0:y1, x0:x1], aw, ah)
            request['appearance_input_hash'] = _save_capture_pixels(appearance, image, directory / 'appearance.png')
            request['appearance_size'] = [aw, ah]
            del appearance
        crop = _resize_crop(pixels[y0:y1, x0:x1], ow, oh)
        del pixels
        if operation == 'depth' and image.colorspace_settings.name in {'sRGB', 'Non-Color'}:
            from .runtime.depth_input import encode_pixels, FORMAT
            encoded = encode_pixels(crop)
            (directory / 'input.npy').write_bytes(encoded)
            input_hash = hashlib.sha256(encoded).hexdigest()
            request['input_format'] = FORMAT
        else:
            # Preserve Blender's configured conversion for uncommon color spaces.
            input_hash = _save_capture_pixels(crop, image, directory / 'input.png')
            request.pop('input_format', None)
    if operation=='generate' and request.get('cutout_complete'):
        import uuid
        from .runtime import multiview_inputs, mesh_asset
        from .adapters.images import inspect_image
        frozen,_=multiview_inputs.freeze(directory/'input-set',{'front':directory/'appearance.png'},
            draft_id=str(uuid.uuid4()),revision=1,
            settings=dict(texture=True,texture_resolution=2048,quality='FAST',cutout_photo=True),inspect=inspect_image)
        input_hash=mesh_asset.sha256(frozen)
        # Full-shape jobs refer to the high resolution appearance image.
        # Their reported input dimensions must match that frozen resource.
        ow,oh=aw,ah
    # Fingerprinting always reads and compares complete current bytes. Reuse
    # their digest only when those bytes are identical to the captured source.
    if ai_jobs.image_fingerprint(image) != fingerprint:
        raise ValueError('准备输入时图片发生改变，请重试')
    request.update(target_session_uid=obj.session_uid, target_name=obj.name,
                   image_size=[width, height], crop_pixels=[int(x0), int(y0), int(x1), int(y1)],
                   input_size=[ow, oh], target_type=obj.type,
                   scene_session_uid=bpy.context.scene.session_uid)
    collections={bpy.context.scene.collection, *bpy.context.scene.collection.children_recursive}
    candidates=[c for c in obj.users_collection if c in collections]
    if not candidates: raise ValueError('目标不在当前场景中')
    collection=bpy.context.collection if bpy.context.collection in candidates else candidates[0]
    request['collection_session_uid']=collection.session_uid
    if obj.type == 'MESH':
        from .adapters.meshes import mesh_signature
        request['target_mesh_signature'] = mesh_signature(obj.data)
    return request, fingerprint, input_hash


def validate_target(job):
    request = job['auto_request']
    if request.get('adaptive_chain'):
        from .adaptive_ops import validate_settings
        validate_settings(request)
    if request.get('gen_chain'):
        from .generation_ops import validate_settings
        validate_settings(request)
    if request.get('body_kind'):
        validate_body_settings(request)
    if job['identity']['project_session_id'] != ai_jobs._session:
        raise ValueError('工程已切换，结果已过期')
    if request.get('terrain_chain'):
        from .terrain_ops import validate_chain_settings
        validate_chain_settings(request)
    matches = [obj for obj in bpy.data.objects if obj.session_uid == request['target_session_uid']]
    if len(matches) != 1:
        raise ValueError('目标已删除，结果已过期')
    obj = matches[0]
    scene=next((s for s in bpy.data.scenes if s.session_uid==request['scene_session_uid']),None)
    if scene is None or obj.name not in scene.objects:
        raise ValueError('目标已从发起任务的场景移除，结果已过期')
    if obj.type != request['target_type'] or ai_jobs.image_fingerprint(target_image(obj)) != job['image_fingerprint']:
        raise ValueError('图片内容已改变，结果已过期')
    if obj.type == 'MESH':
        from .adapters.meshes import mesh_signature
        if mesh_signature(obj.data) != request['target_mesh_signature']:
            raise ValueError('网格或 UV 已改变，结果已过期')
        if request.get('body_parameters'):
            from .body_ops import parameters
            if parameters(obj)!=request['body_parameters']:
                raise ValueError('体块参数已改变，结果已过期')
    return obj


def fill_invalid(values, valid, rim=8):
    """Fill invalid pixels from valid neighbours.

    A few rings of 8-neighbour averaging give the alpha rim a smooth, local
    continuation of the object depth (no cliffs or tears along the outline);
    anything farther away gets a push-pull pyramid estimate.
    """
    values = np.asarray(values, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool) & np.isfinite(values)
    if valid.all():
        return values
    if not valid.any():
        return np.zeros_like(values)
    values = np.where(valid, values, 0.)
    known = valid.copy()
    height, width = values.shape
    for _ in range(rim):
        padded_w = np.pad(known, 1)
        count = np.zeros(values.shape, dtype=np.uint8)
        for dy in (0, 1, 2):
            for dx in (0, 1, 2):
                if dy == 1 and dx == 1:
                    continue
                count += padded_w[dy:dy + height, dx:dx + width]
        grow = ~known & (count > 0)
        rows, columns = np.nonzero(grow)
        if not len(rows):
            break
        # Unknown samples remain zero. Only the newly reached rim needs the
        # float64 sum, in exactly the original neighbour accumulation order.
        padded_v = np.pad(values, 1)
        total = np.zeros(len(rows), dtype=np.float64)
        for dy in (0, 1, 2):
            for dx in (0, 1, 2):
                if dy == 1 and dx == 1:
                    continue
                total += padded_v[rows + dy, columns + dx]
        values[grow] = total / count[grow]
        known |= grow
    if known.all():
        return values
    sums, weights = [np.where(known, values, 0.)], [known.astype(np.float64)]
    while max(sums[-1].shape) > 1:
        s, w = sums[-1], weights[-1]
        h, wd = s.shape
        s = np.pad(s, ((0, h % 2), (0, wd % 2)))
        w = np.pad(w, ((0, h % 2), (0, wd % 2)))
        sums.append(s[0::2, 0::2] + s[1::2, 0::2] + s[0::2, 1::2] + s[1::2, 1::2])
        weights.append(w[0::2, 0::2] + w[1::2, 0::2] + w[0::2, 1::2] + w[1::2, 1::2])
    estimate = np.divide(sums[-1], weights[-1], out=np.zeros_like(sums[-1]), where=weights[-1] > 0)
    for s, w in zip(reversed(sums[:-1]), reversed(weights[:-1])):
        up = np.repeat(np.repeat(estimate, 2, axis=0), 2, axis=1)[:s.shape[0], :s.shape[1]]
        estimate = np.where(w > 0, np.divide(s, w, out=np.zeros_like(s), where=w > 0), up)
    return np.where(known, values, estimate)


class DepthSample:
    """Host-side view of one depth result in source-image UV space."""

    def __init__(self, job):
        from .adapters.depth import read_depth_asset, read_raw_depth_asset
        manifest = job['result']['manifest_absolute_path']
        field, metadata, raw = read_depth_asset(manifest, include_raw=True)
        request = job['auto_request']
        self.manifest = Path(manifest)
        self.metadata = metadata
        self.w, self.h = request['image_size']
        self.crop = request['crop_pixels']
        values = np.asarray(field.values, dtype=np.float64).reshape(field.height, field.width)
        valid = np.frombuffer(field.valid, dtype=np.uint8).reshape(field.height, field.width) > 0
        self.valid = valid & np.isfinite(values)
        self.depth = fill_invalid(values, valid)
        ratio = np.ones_like(values)
        if raw is not None:
            description = metadata['raw_depth']
            raw = np.frombuffer(raw, dtype='<f4').reshape(description['height'], description['width']).astype(np.float64)
            if raw.shape != values.shape:
                ys = (np.arange(field.height) * raw.shape[0] // field.height)
                xs = (np.arange(field.width) * raw.shape[1] // field.width)
                raw = raw[ys[:, None], xs[None, :]]
            good = valid & np.isfinite(raw) & (raw > 0)
            if good.any():
                ratio = fill_invalid(raw / float(np.median(raw[good])), good)
        self.ratio = np.maximum(ratio, 1e-3)
        self.raw_z = raw
        relief = metadata.get('relief_ratio')
        self.relief = float(relief) if isinstance(relief, (int, float)) and relief > 0 else DEFAULT_RELIEF_RATIO

    def _bilinear(self, field, points):
        points = np.asarray(points, dtype=np.float64)
        height, width = field.shape
        x0, y0, x1, y1 = self.crop
        x = np.clip(((points[:, 0] * self.w - x0) / (x1 - x0)) * width - .5, 0, width - 1)
        y = np.clip(((points[:, 1] * self.h - y0) / (y1 - y0)) * height - .5, 0, height - 1)
        xa, ya = x.astype(int), y.astype(int)
        xb, yb = np.minimum(xa + 1, width - 1), np.minimum(ya + 1, height - 1)
        fx, fy = x - xa, y - ya
        return ((field[ya, xa] * (1 - fx) + field[ya, xb] * fx) * (1 - fy)
                + (field[yb, xa] * (1 - fx) + field[yb, xb] * fx) * fy)

    def sample(self, points):
        return self._bilinear(self.depth, points), self._bilinear(self.ratio, points)

    def body_payload(self):
        if self.raw_z is None:
            raise ValueError('旧深度没有原始数据，请重新取深度')
        from .body_depth_assets import compact_payload
        intrinsic=self.metadata.get('intrinsics')
        convention=self.metadata.get('intrinsics_convention')
        if intrinsic is not None and convention not in {None,'normalized-top-left'}:
            raise ValueError('相机内参坐标不支持')
        if self.metadata.get('camera_axes') not in {None,'x-right,y-down,z-forward'}:
            raise ValueError('相机轴向不支持')
        shift=self.metadata.get('camera_z_shift',0.)
        if type(shift) not in (int,float) or not math.isfinite(shift):
            raise ValueError('相机深度偏移无效')
        return compact_payload(dict(raw_z=self.raw_z+shift,valid=self.valid,
            intrinsics=intrinsic,crop_uv=self.uv_rect()))

    def mask_source_alpha(self, alpha):
        """Keep raw valid samples only; filled depth never turns sky into terrain."""
        alpha = np.asarray(alpha)
        if alpha.shape != (self.h, self.w):
            raise ValueError('深度与参考图尺寸不匹配')
        x0, y0, x1, y1 = map(int, self.crop)
        if not (0 <= x0 < x1 <= self.w and 0 <= y0 < y1 <= self.h):
            raise ValueError('深度裁剪范围无效')
        height, width = self.valid.shape
        xs = np.minimum(((np.arange(x1-x0)+.5)*width/(x1-x0)).astype(int), width-1)
        ys = np.minimum(((np.arange(y1-y0)+.5)*height/(y1-y0)).astype(int), height-1)
        result = np.zeros_like(alpha)
        result[y0:y1,x0:x1] = np.where(self.valid[ys[:,None],xs[None,:]], alpha[y0:y1,x0:x1], 0)
        return result

    def relief_scale(self, reference_width):
        """Object-unit height of normalized depth 1, from the crop's true proportions."""
        x0, _, x1, _ = self.crop
        return self.relief * (x1 - x0) / self.w * reference_width

    def uv_rect(self):
        x0, y0, x1, y1 = self.crop
        return (x0 / self.w, y0 / self.h, (x1 - x0) / self.w, (y1 - y0) / self.h)

    def normal_image(self):
        info = self.metadata.get('normal_map')
        if not isinstance(info, dict) or info.get('file') != 'normal.png':
            return None
        path = self.manifest.parent / 'normal.png'
        if not path.is_file() or path.is_symlink() or hashlib.sha256(path.read_bytes()).hexdigest() != info.get('sha256'):
            return None
        from .adapters.images import load_source_image
        image, _ = load_source_image(str(path), pack=True)
        image.colorspace_settings.name = 'Non-Color'
        image.name = 'ISB AI Normal'
        return image


def depth_sampler(job):
    """Legacy-compatible callable returning normalized depth per UV point."""
    sample = DepthSample(job)
    return lambda points: sample.sample(points)[0]


def apply(context, job, prepared=None):
    from .licensing import require_active
    require_active()
    obj = validate_target(job)
    if obj.library or obj.override_library:
        raise ValueError('目标已成为链接或库覆盖对象，请转为本地后重试')
    started = time.perf_counter()
    request = job['auto_request']
    if context.scene.session_uid != request['scene_session_uid']:
        raise ValueError('请切回发起任务的场景')
    if request.get('perspective_retry'):
        from .perspective_retry import resume_perspective_retry
        result = resume_perspective_retry(context, job, prepared=prepared)
    elif job['operation'] == 'generate':
        from .generation_ops import create_generated
        result = create_generated(context,obj,job)
    elif job['operation'] in {'background', 'upscale'}:
        from .adapters.images import load_source_image
        path = Path(job['result']['manifest_absolute_path']).parent / 'rgba.png'
        image, _ = load_source_image(str(path), pack=True)
        previous = obj.data
        original = baseline = None
        try:
            from .background_threshold import mark_result, inherit_upscaled_mask
            if job['operation'] == 'background':
                mark_result(image, job['job_id'])
            else:
                baseline = inherit_upscaled_mask(obj, image, job['job_id'])
            if not obj.get('isb_original_image'):
                from .clipboard_ops import copy_reference_image
                original, _ = copy_reference_image(obj.data)
                obj['isb_original_image'] = original
            obj.data = image
            if job['operation'] == 'background' or baseline is not None:
                obj['isb_background_job'] = job['job_id']
            elif 'isb_background_job' in obj:
                del obj['isb_background_job']
            if job['operation'] == 'upscale':
                obj['isb_upscale_job'] = job['job_id']
        except Exception:
            obj.data = previous
            if original is not None:
                if obj.get('isb_original_image') == original: del obj['isb_original_image']
                if original.users == 0: bpy.data.images.remove(original)
            if image.users == 0: bpy.data.images.remove(image)
            if baseline is not None and baseline.users == 0: bpy.data.images.remove(baseline)
            raise
        result = obj
    elif request.get('body_kind'):
        from .body_ops import create_body,update_body_depth
        if obj.type=='MESH':
            from .body_ops import edit_pending
            if edit_pending(obj.session_uid):
                raise ValueError('请先完成体块参数调整')
        sample=DepthSample(job)
        if obj.type=='MESH':
            result=update_body_depth(obj,sample,prepared=prepared)
        else:
            result=create_body(context,obj,request['path_uv'],kind=request['body_kind'],
                params=request.get('body_parameters'),depth=sample,
                alpha_threshold=request['alpha_threshold'],fine_outline=request['fine_outline'],prepared=prepared,
                thickness=request.get('thickness', .06),closure=bool(request.get('closure')))
    elif obj.type == 'MESH':
        from .body_ops import edit_pending
        if edit_pending(obj.session_uid):
            raise ValueError('请先完成厚度或参数调整')
        result = update_shape_depth(obj, DepthSample(job), request.get('depth_strength'))
    else:
        sample = DepthSample(job)
        normal_only = bool(request.get('normal_only'))
        result = create_shape(context, obj, request['path_uv'], shape=request['shape'],
            edge_length=request['edge_length'], alpha_threshold=request['alpha_threshold'],
            fine_outline=request['fine_outline'],
            thickness=request.get('thickness', .06),
            inflate=request.get('inflate'), adaptive=bool(request.get('adaptive')),
            depth=None if normal_only else sample,
            normal_depth=sample if normal_only else None,
            depth_strength=request.get('depth_strength', 1.),
            terrain=bool(request.get('terrain')), terrain_density=request.get('terrain_density', 1/128),
            closure=bool(request.get('closure')))
    if job['operation'] in {'depth','generate'}:
        from .cutout_tool import show_textures
        show_textures(context)
    job['apply_seconds'] = time.perf_counter() - started
    job['created_object'] = result.name
    return result


def auto_apply(job):
    if job['operation'] == 'generate' and not job.get('auto_request',{}).get('cutout_complete'):
        return False
    # Explicit undo boundary around a timer transaction is validated in GUI;
    # no save dialog or external project asset directory is involved.
    from .licensing import require_active
    try:
        require_active()
    except ValueError:
        # Preserve completed assets while authorization is unavailable.
        return False
    request=job['auto_request']
    if job.get('_body_task') or job.get('_perspective_task'):
        return False
    obj=validate_target(job)
    if job['operation']=='depth' and obj.type=='MESH':
        from .body_ops import edit_pending
        if edit_pending(obj.session_uid):
            detail=('深度已就绪；等待体块参数调整结束' if request.get('body_kind')
                    else '深度已就绪；等待厚度调整结束')
            if job['detail']!=detail: ai_jobs.change(job,'READY_TO_IMPORT',detail)
            return False
    for window in bpy.context.window_manager.windows:
        if window.scene.session_uid != request['scene_session_uid'] or obj.name not in window.view_layer.objects:
            continue
        candidates=[c for c in obj.users_collection if c == window.scene.collection or c in window.scene.collection.children_recursive]
        collection=next((c for c in candidates if c.session_uid==request['collection_session_uid']),None)
        if collection is None:
            collection=candidates[0] if candidates else window.scene.collection
        for area in window.screen.areas:
            if area.type != 'VIEW_3D': continue
            region = next((r for r in area.regions if r.type == 'WINDOW'), None)
            if region is None: continue
            with bpy.context.temp_override(window=window, area=area, region=region, collection=collection):
                if bpy.context.mode != 'OBJECT': continue
                if job['operation']=='generate' and request.get('cutout_complete'):
                    result=bpy.ops.isb.import_generated('EXEC_DEFAULT',job_id=job['job_id'])
                    if result!={'FINISHED'}:raise ValueError('完整成形未导入，已保留生成结果')
                    made=bpy.context.active_object
                    made.name='ISB 完整剪出'
                    made['isb_cutout_complete']=True
                    made['isb_source_reference_object']=obj
                    job['created_object']=made.name
                    return True
                if job['operation']=='background' and request.get('gen_chain'):
                    from .generation_ops import continue_generation
                    continue_generation(job)
                    return True
                if job['operation'] == 'depth' and request.get('perspective_retry') and not bpy.app.background:
                    from .perspective_retry import prepare_retry_apply
                    prepare_retry_apply(bpy.context, job)
                    return False
                if job['operation'] == 'depth' and request.get('body_kind') and not bpy.app.background:
                    _prepare_body_apply(bpy.context, job, obj)
                    return False
                result = bpy.ops.isb.commit_reference_ai('EXEC_DEFAULT', True, job_id=job['job_id'])
                if result != {'FINISHED'}: raise ValueError('自动应用未完成')
                return True
    detail='结果已就绪；请切回原场景、显示目标集合并进入物体模式，将自动应用'
    if job['detail']!=detail: ai_jobs.change(job,'READY_TO_IMPORT',detail)
    return False


def _prepare_body_apply(context, job, obj):
    """Keep READY_TO_IMPORT until the prepared mesh is committed successfully."""
    from . import body_ops, body_progress
    request = job['auto_request']
    sample = DepthSample(job)
    override = body_ops._captured_context(context)
    target_guard = body_ops._guard_target(obj, rebuild=obj.type == 'MESH')
    if obj.type == 'MESH':
        steps = body_ops.prepare_rebuild_steps(obj, body_ops.parameters(obj), depth=sample)
    else:
        steps = body_ops.prepare_create_steps(context, obj, request['path_uv'], kind=request['body_kind'],
            params=request.get('body_parameters'), depth=sample,
            alpha_threshold=request['alpha_threshold'], fine_outline=request['fine_outline'],
            thickness=request.get('thickness', .06))
    def validate(final):
        target_guard(final)
        if job['status'] != 'READY_TO_IMPORT':
            raise ValueError('任务已取消或过期')
        if final:
            validate_target(job)
            if obj.type == 'MESH' and body_ops.edit_pending(obj.session_uid):
                raise ValueError('体块参数已改变，结果已过期')
        elif (job['identity']['project_session_id'] != ai_jobs._session
                or request.get('body_epoch') != ai_jobs._epoch):
            raise ValueError('工程或撤销状态已改变，结果已过期')
    def commit(token):
        with bpy.context.temp_override(**override):
            if bpy.context.mode != 'OBJECT':
                raise ValueError('请先回到物体模式')
            result = bpy.ops.isb.commit_reference_ai('EXEC_DEFAULT', True, job_id=job['job_id'], prepared_token=token)
            if result != {'FINISHED'}:
                raise ValueError('自动应用未完成')
        job.pop('_body_task', None)
    def error(exc):
        job.pop('_body_task', None)
        if job['status'] not in ai_jobs.TERMINAL:
            from .error_reporting import describe_operator_error
            detail = describe_operator_error(exc, stage='auto_apply', operation=job['operation'])
            ai_jobs.change(job, 'STALE' if detail['code'] == 'STALE_RESULT' else 'FAILED', detail['message'], detail)
    job['_body_task'] = body_progress.start(steps, key=('ai', job['job_id']), name=obj.name,
        validate=validate, commit=commit, on_error=error, on_cancel=lambda: job.pop('_body_task', None), context=override)
    ai_jobs.change(job, 'READY_TO_IMPORT', '深度已就绪；正在构建体块')


def _same_path(a, b):
    return len(a) == len(b) and np.allclose(np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64), atol=1e-9)


def body_depth_ready():
    """Creation may use the selected installed backend; never prepare one implicitly."""
    from .adaptive_ops import _depth_available
    from .runtime_actions import drawing_uses_depth
    prefs=ai_jobs.preferences()
    if prefs.ai_depth_quality == 'FREE' or getattr(prefs,'body_depth_assist','AUTO')=='OFF':return False
    return drawing_uses_depth(prefs.ai_depth_quality, _depth_available())


def validate_body_settings(request):
    from .terrain_ops import depth_settings_snapshot
    if request.get('body_epoch')!=ai_jobs._epoch:
        raise ValueError('已撤销或切换工程，体块任务已过期')
    current = depth_settings_snapshot(explicit=True) if request.get('body_explicit') else depth_settings_snapshot()
    if request.get('body_depth_settings')!=current:
        raise ValueError('深度档或参数已改变，请重新生成体块')


def start_adaptive(context, reference, path_uv, **kwargs):
    from .adaptive_ops import start
    return start(context, reference, path_uv, **kwargs)


def enqueue_body_depth(reference,path,kind,parameters=None,*,params=None,thickness=.06,closure=False,explicit=False):
    from .terrain_ops import depth_settings_snapshot
    from .body_ops import DEFAULTS,validate_parameters
    prefs=ai_jobs.preferences()
    if params is not None:
        if parameters is not None:
            raise ValueError('体块参数重复')
        parameters = params
    if not explicit and getattr(prefs, 'ai_depth_quality', 'AUTO') == 'FREE':
        raise ValueError('极快不调用 AI；请选择 Fast、Basic 或 Pro')
    values=dict(DEFAULTS,kind=kind,edge_length=prefs.edge_length,
        segments=4 if kind=='SQUARE' else 48,depth_assist=getattr(prefs,'body_depth_assist','AUTO'))
    values.update(parameters or {})
    parameters=validate_parameters(values)
    request={'path_uv':path,'shape':'FLAT','edge_length':prefs.edge_length,
        'alpha_threshold':prefs.alpha_threshold,'fine_outline':prefs.fine_outline,
        'body_kind':kind,'body_parameters':parameters,'body_epoch':ai_jobs._epoch,
        'body_depth_settings':depth_settings_snapshot(explicit=True) if explicit else depth_settings_snapshot(),
        'body_explicit':bool(explicit),'thickness':thickness,'closure':bool(closure)}
    if reference.type=='EMPTY':
        from .adaptive_ops import enqueue
        return enqueue(reference, request)
    return ai_jobs.enqueue('depth',reference,auto_request=request,explicit=explicit)


def speculate(reference, path_uv):
    """Start depth for a fresh lasso before the shape is chosen; never raises."""
    from .licensing import is_active
    if not is_active():
        return None
    discard_speculative(reference)
    try:
        prefs = ai_jobs.preferences()
        if getattr(prefs, 'ai_depth_quality', 'AUTO') == 'FREE' or not getattr(prefs, 'ai_preload', True):
            return None
        from . import runtime_status
        status = runtime_status.get_status(bpy.path.abspath(prefs.runtime_root))
        if getattr(prefs, 'ai_depth_quality', 'AUTO') == 'PRO':
            from .ai_ops import effective_pro_root
            status = runtime_status.get_pro_status(effective_pro_root(prefs))
        if not status['depth']['installed']:
            return None
        return ai_jobs.enqueue('depth', reference, auto_request={
            'path_uv': [list(p) for p in path_uv], 'shape': None, 'speculative': True,
            'edge_length': prefs.edge_length, 'alpha_threshold': prefs.alpha_threshold,
            'fine_outline': prefs.fine_outline})
    except Exception as exc:
        from . import log
        log.logger().info('Speculative depth skipped: %s', exc)
        return None


def discard_speculative(reference=None):
    for job in list(ai_jobs.JOBS):
        if not job.get('speculative') or job['status'] in ai_jobs.TERMINAL:
            continue
        if reference is not None and job['auto_request'].get('target_name') != reference.name:
            continue
        ai_jobs.cancel(job)


def promote_speculative(reference, path_uv, shape, thickness=.06):
    """Turn a matching pre-computed depth into the user's request."""
    from .licensing import require_active
    require_active()
    for job in ai_jobs.JOBS:
        if (job.get('speculative') and job['status'] not in ai_jobs.TERMINAL | {'CANCELLING'}
                and job['auto_request'].get('target_name') == reference.name
                and _same_path(job['auto_request']['path_uv'], path_uv)):
            if not ai_jobs.depth_settings_match(job):
                continue
            job['speculative'] = False
            job['auto_request']['speculative'] = False
            job['auto_request']['shape'] = shape
            job['auto_request']['thickness'] = thickness
            ai_jobs.save_record(job)
            if not bpy.app.timers.is_registered(ai_jobs.tick):
                bpy.app.timers.register(ai_jobs.tick, first_interval=.01)
            ai_jobs.change(job, job['status'], job['detail'] if job['status'] != 'READY_TO_IMPORT' else '结果已预先算好，正在应用')
            return job
    return None


class ISB_OT_reference_ai(bpy.types.Operator):
    bl_idname = 'isb.reference_ai'
    bl_label = '本地 AI'
    bl_description = '本机处理，完成后自动生效'
    operation: EnumProperty(items=[('depth', '深度', ''), ('background', '去背景', ''), ('upscale', '高清放大', '')])
    upscale_scale: IntProperty(default=2, min=2, max=4, options={'SKIP_SAVE'})
    shape: EnumProperty(items=[('FLAT', '深度平面', ''), ('DEPTH_SOLID', '深度加厚', ''),
                              ('DEPTH_SYMMETRIC', '深度对称', '')], default='FLAT', options={'SKIP_SAVE'})
    # UI invokes restore last-used operator properties unless these transient
    # values opt out. A previous lasso's target must never retarget a later
    # context-menu request after the user selects another reference.
    reference_name: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})
    path_uv: StringProperty(default='[]', options={'HIDDEN', 'SKIP_SAVE'})
    thickness: FloatProperty(default=.06, min=0, max=100, options={'SKIP_SAVE'})

    def execute(self, context):
        try:
            from .licensing import require_active
            require_active()
            obj = bpy.data.objects.get(self.reference_name) if self.reference_name else context.active_object
            if obj is None: raise ValueError('请先选中图片')
            if self.operation in {'background', 'upscale'} and obj.type != 'EMPTY':
                raise ValueError('请先处理图片参考，再剪出形状')
            p = ai_jobs.preferences()
            if self.operation not in {'depth', 'background'} and getattr(p, 'ai_depth_quality', 'AUTO') == 'FREE':
                raise ValueError('极快不调用 AI；请在 Ctrl+F 选择 Fast、Basic 或 Pro')
            path = decode_path(self.path_uv, allow_empty=True) or (
                decode_path(obj.get('isb_path_uv', '[]')) if obj.type == 'MESH' else FULL_PATH)
            if obj.type=='MESH' and obj.isb.geometry_type=='BODY' and self.operation=='depth':
                from .body_ops import parameters
                values=parameters(obj)
                enqueue_body_depth(obj,path,values['kind'],values,explicit=True)
                return {'FINISHED'}
            if obj.type == 'EMPTY':
                discard_speculative(obj)
            from .cutout_controls import settings
            closure = bool(settings(context).closure) if obj.type == 'EMPTY' and self.operation == 'depth' else False
            ai_jobs.enqueue(self.operation, obj, auto_request={'path_uv': path, 'shape': self.shape,
                'thickness': self.thickness, 'edge_length': p.edge_length,
                'alpha_threshold': p.alpha_threshold, 'fine_outline': p.fine_outline,
                'closure': closure}, upscale_scale=self.upscale_scale,
                explicit=self.operation in {'depth', 'background'})
        except Exception as exc:
            report_error(self, exc); return {'CANCELLED'}
        return {'FINISHED'}


class ISB_OT_commit_reference_ai(bpy.types.Operator):
    bl_idname = 'isb.commit_reference_ai'
    bl_label = '应用本地 AI 结果'
    bl_options = {'UNDO', 'INTERNAL'}
    job_id: StringProperty(options={'HIDDEN'})
    prepared_token: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})

    def execute(self, context):
        job = ai_jobs.find_job(self.job_id)
        if not job or job['status'] != 'READY_TO_IMPORT' or not job.get('auto_request') or job.get('speculative'):
            return {'CANCELLED'}
        try:
            ai_jobs.validate_result(job, job['result'])
            if getattr(self, 'prepared_token', ''):
                from . import body_progress
                result = apply(context, job, prepared=body_progress.take(self.prepared_token))
            else:
                result = apply(context, job)
            ai_jobs.change(job, 'SUCCEEDED', '结果已直接应用；可撤销')
            if result.get('isb_terrain_warning'):
                self.report({'INFO'}, result['isb_terrain_warning'])
        except Exception as exc:
            report_error(self, exc); return {'CANCELLED'}
        if job['operation'] == 'background' and job['auto_request'].get('terrain_chain'):
            try:
                from .terrain_ops import continue_terrain
                continue_terrain(context, job, result)
            except Exception as exc:
                job['terrain_followup_error'] = str(exc)
                ai_jobs.change(job, 'SUCCEEDED', '去背景完成；地形未继续：' + str(exc))
                self.report({'WARNING'}, '去背景已保留；' + str(exc))
        if job['operation'] == 'background' and job['auto_request'].get('adaptive_chain'):
            try:
                from .adaptive_ops import continue_after_background
                continue_after_background(context, job, result)
            except Exception as exc:
                job['adaptive_followup_error'] = str(exc)
                ai_jobs.change(job, 'SUCCEEDED', '去背景完成；剪出未继续：' + str(exc))
                self.report({'WARNING'}, '去背景已保留；' + str(exc))
        return {'FINISHED'}


class ISB_OT_restore_reference(bpy.types.Operator):
    bl_idname = 'isb.restore_reference'
    bl_label = '恢复原图'
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        obj = image_reference(context)
        return obj is not None and isinstance(obj.get('isb_original_image'), bpy.types.Image)

    def execute(self, context):
        obj = image_reference(context)
        obj.data = obj['isb_original_image']
        del obj['isb_original_image']
        if 'isb_background_job' in obj: del obj['isb_background_job']
        if 'isb_upscale_job' in obj: del obj['isb_upscale_job']
        return {'FINISHED'}


class ISB_OT_cancel_current_ai(bpy.types.Operator):
    bl_idname='isb.cancel_current_ai'
    bl_label='取消当前图片 AI'

    def invoke(self, context, event):
        if context.area is None or context.area.type != 'VIEW_3D': return {'PASS_THROUGH'}
        job=next((j for j in _user_jobs() if j['status'] not in ai_jobs.TERMINAL),None)
        if job is None: return {'PASS_THROUGH'}
        ai_jobs.cancel(job)
        return {'FINISHED'}


CLASSES = (ISB_OT_reference_ai, ISB_OT_commit_reference_ai, ISB_OT_restore_reference, ISB_OT_cancel_current_ai)
