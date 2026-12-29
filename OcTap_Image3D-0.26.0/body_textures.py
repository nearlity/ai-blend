"""Packed, opaque body textures with original-image projection coordinates."""
import hashlib
import json

import bpy
import numpy as np

_ATLAS_LAYOUT_CACHE = {}


def dilate_colors(rgba, visible, radius=8):
    """Extend edge colors into transparent pixels without changing original RGB."""
    pixels=np.asarray(rgba,dtype=np.float32).copy()
    known=np.asarray(visible,dtype=bool).copy()
    if pixels.ndim!=3 or pixels.shape[2]!=4 or known.shape!=pixels.shape[:2] or not known.any():
        raise ValueError('体块贴图没有有效颜色')
    height,width=known.shape
    for _ in range(radius):
        values=np.pad(pixels[:,:,:3]*known[:,:,None],((1,1),(1,1),(0,0)))
        weights=np.pad(known.astype(np.float32),1)
        total=np.zeros((height,width,3),np.float32)
        count=np.zeros((height,width),np.float32)
        for dy,dx in ((0,0),(0,1),(0,2),(1,0),(1,2),(2,0),(2,1),(2,2)):
            total+=values[dy:dy+height,dx:dx+width]
            count+=weights[dy:dy+height,dx:dx+width]
        grow=~known & (count>0)
        if not grow.any():break
        pixels[grow,:3]=total[grow]/count[grow,None]
        known|=grow
    if not known.all():
        pixels[~known,:3]=np.median(pixels[np.asarray(visible,dtype=bool),:3],axis=0)
    pixels[:,:,3]=1.
    return pixels


def prepare_body_texture(image,analysis,*,clean_fringe=False):
    """Deduplicate a crop by its pixels/color space, keeping the source untouched."""
    width,height=image.size
    bounds=analysis.get('bounds_uv')
    if bounds is not None:
        bounds=np.asarray(bounds,dtype=float).reshape(2,2)
        x0,y0=np.floor(bounds[0]*[width,height]).astype(int)
        x1,y1=np.ceil(bounds[1]*[width,height]).astype(int)
    else:
        x0,y0,x1,y1=map(int,analysis['crop_pixels'])
    # Eight complete source pixels outside the selected footprint.
    x0,y0=max(0,x0-8),max(0,y0-8)
    x1,y1=min(width,x1+8),min(height,y1+8)
    if x1<=x0 or y1<=y0:raise ValueError('体块贴图裁剪范围无效')
    pixels=np.empty(width*height*4,np.float32)
    image.pixels.foreach_get(pixels)
    crop=pixels.reshape(height,width,4)[y0:y1,x0:x1].copy()
    # Rasterize the selected mask in full source coordinates when provided.
    mask=np.asarray(analysis['mask'],dtype=bool)
    ys=np.minimum(mask.shape[0]-1,((np.arange(y0,y1)+.5)*mask.shape[0]/height).astype(int))
    xs=np.minimum(mask.shape[1]-1,((np.arange(x0,x1)+.5)*mask.shape[1]/width).astype(int))
    visible=mask[ys[:,None],xs[None,:]] & (crop[:,:,3]>0)
    if clean_fringe:
        from .geometry.body_uv import _trusted_color_mask
        if not visible.any():
            raise ValueError('体块贴图没有有效颜色')
        visible=_trusted_color_mask(crop,visible)
    crop=dilate_colors(crop,visible,8)
    signature=hashlib.sha256()
    signature.update(np.asarray(crop.shape,dtype='<i4').tobytes())
    signature.update(image.colorspace_settings.name.encode())
    signature.update(crop.astype('<f4',copy=False).tobytes())
    key=signature.hexdigest()
    rect=(x0/width,y0/height,(x1-x0)/width,(y1-y0)/height)
    existing=next((item for item in bpy.data.images if item.get('isb_body_texture_hash')==key
        and item.packed_file and not item.is_dirty
        and item.get('isb_body_texture_packed_sha')==hashlib.sha256(item.packed_file.data).hexdigest()),None)
    if existing is not None:return existing,rect
    result=bpy.data.images.new('ISB 体块贴图',x1-x0,y1-y0,alpha=True)
    try:
        result['isb_owned_image']=True
        result.colorspace_settings.name=image.colorspace_settings.name
        result.pixels.foreach_set(np.ascontiguousarray(crop).ravel())
        result.pack()
        result['isb_body_texture_hash']=key
        result['isb_body_texture_packed_sha']=hashlib.sha256(result.packed_file.data).hexdigest()
        return result,rect
    except Exception:
        if result.users==0:bpy.data.images.remove(result)
        raise


def prepare_body_atlas(image, analysis, result, *, width, height, fit=None, payload=None, parameters=None):
    """Prepare a self-contained chart atlas; callers swap mesh/materials atomically."""
    steps = prepare_body_atlas_steps(image, analysis, result, width=width,
        height=height, fit=fit, payload=payload, parameters=parameters)
    while True:
        try:
            next(steps)
        except StopIteration as done:
            return commit_body_atlas(image, done.value)


def prepare_body_atlas_steps(image, analysis, result, *, width, height, fit=None, payload=None, parameters=None):
    """Only read Blender data while preparing; do not create IDs before commit."""
    from .geometry.body_uv import PADDING, atlas_input_signature, build_color_atlas_steps
    from .body_texture_budget import atlas_budget, bounded_source, clone_layout
    source_width, source_height = image.size
    parameters = dict(parameters or {})
    shared_projection = (len(result['faces']) > 1024 and not parameters.get('texture_full', False)
                         and (fit or {}).get('camera_transform') is None)
    budget = atlas_budget((source_width, source_height), analysis['mask'],
                          full_resolution=bool(parameters.get('texture_full', False)),
                          face_count=len(result['faces']), chart_padding=PADDING,
                          shared_projection=shared_projection)
    if shared_projection:
        parameters['_projection_detail'] = True
    source = np.empty(source_width * source_height * 4, np.float32)
    image.pixels.foreach_get(source)
    source = source.reshape(source_height, source_width, 4)
    source = bounded_source(source, budget['working_size'])
    digest = hashlib.sha256()
    digest.update(atlas_input_signature(source, analysis, result, width=width,
        height=height, fit=fit, payload=payload, parameters=parameters,
        max_size=budget['max_atlas_side']).encode())
    digest.update(repr(budget).encode())
    digest.update(image.colorspace_settings.name.encode())
    key = digest.hexdigest()
    existing = next((item for item in bpy.data.images if item.get('isb_owned_image')
        and item.get('isb_body_texture_hash') == key
        and item.colorspace_settings.name == image.colorspace_settings.name
        and item.packed_file and not item.is_dirty
        and item.get('isb_body_texture_packed_sha') == hashlib.sha256(item.packed_file.data).hexdigest()), None)
    if existing is not None and key in _ATLAS_LAYOUT_CACHE:
        return dict(key=key, existing=existing, atlas=None, layout=clone_layout(_ATLAS_LAYOUT_CACHE[key]))
    atlas, layout = yield from build_color_atlas_steps(source, analysis, result, width=width,
        height=height, fit=fit, payload=payload, parameters=parameters,
        max_size=budget['max_atlas_side'])
    layout['texture_budget'] = budget
    _ATLAS_LAYOUT_CACHE[key] = clone_layout(layout)
    while len(_ATLAS_LAYOUT_CACHE) > 8:
        _ATLAS_LAYOUT_CACHE.pop(next(iter(_ATLAS_LAYOUT_CACHE)))
    return dict(key=key, existing=existing, atlas=atlas, layout=layout)


def commit_body_atlas(image, prepared):
    key, layout = prepared['key'], prepared['layout']
    existing = prepared['existing']
    if existing is not None:
        if (existing.is_dirty or not existing.packed_file
                or existing.get('isb_body_texture_packed_sha') != hashlib.sha256(existing.packed_file.data).hexdigest()):
            raise ValueError('贴图已改变，请重新调整')
        return existing, layout
    atlas = prepared['atlas']
    target = bpy.data.images.new('ISB 体块分面贴图', *layout['atlas_size'], alpha=True)
    try:
        target['isb_owned_image'] = True
        target['isb_body_atlas_version'] = layout['layout_version']
        target['isb_body_texture_budget'] = json.dumps(layout.get('texture_budget', {}), sort_keys=True)
        target.colorspace_settings.name = image.colorspace_settings.name
        target.pixels.foreach_set(np.ascontiguousarray(atlas).ravel())
        target.pack()
        target['isb_body_texture_hash'] = key
        target['isb_body_texture_packed_sha'] = hashlib.sha256(target.packed_file.data).hexdigest()
        return target, layout
    except Exception:
        if not target.users:
            bpy.data.images.remove(target)
        raise
