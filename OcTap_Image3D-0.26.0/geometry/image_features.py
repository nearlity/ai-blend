"""Small NumPy image measurements on copies; source pixels are never modified."""
import numpy as np
from collections import OrderedDict
import hashlib
from functools import lru_cache

_EDGE_CACHE=OrderedDict()
_EDGE_CACHE_BYTES=16*1024*1024


def clear_refinement_cache():
    _EDGE_CACHE.clear()
    _edge_padding.cache_clear()
    from .cache import clear_geometry_cache
    clear_geometry_cache()


def box_mean(values, radius=2):
    values=np.asarray(values,dtype=np.float64)
    radius=max(0,int(radius))
    if radius==0:return values.copy()
    padded=np.pad(values,((radius,radius),(radius,radius)),mode='edge')
    integral=np.pad(padded,((1,0),(1,0))).cumsum(0).cumsum(1)
    width=radius*2+1
    return (integral[width:,width:]-integral[:-width,width:]
            -integral[width:,:-width]+integral[:-width,:-width])/(width*width)


def sample_image(values, uv):
    values=np.asarray(values)
    h,w=values.shape[:2]
    points=np.asarray(uv,dtype=float)
    x=np.clip(points[...,0]*w-.5,0,w-1)
    y=np.clip(points[...,1]*h-.5,0,h-1)
    xa,ya=np.floor(x).astype(int),np.floor(y).astype(int)
    xb,yb=np.minimum(xa+1,w-1),np.minimum(ya+1,h-1)
    tx,ty=x-xa,y-ya
    if values.ndim==3:tx,ty=tx[...,None],ty[...,None]
    return ((1-ty)*((1-tx)*values[ya,xa]+tx*values[ya,xb])
            +ty*((1-tx)*values[yb,xa]+tx*values[yb,xb]))


def resample_guidance(values, shape, crop=(0.,0.,1.,1.)):
    """Map a bounded full-image RGB preview into an alpha analysis crop."""
    values=np.asarray(values)
    scale=255. if values.dtype.kind in 'ui' else 1.
    if values.ndim==3:values=values[...,:3]@np.array((.2126,.7152,.0722))
    if values.ndim!=2 or not values.size:raise ValueError('边缘引导图像无效')
    h,w=shape
    if values.shape==(h,w) and tuple(crop)==(0.,0.,1.,1.):return values/scale
    # A regular grid is separable. Avoid an HxWx2 UV map and four HxW
    # gathers, especially when enlarging the small source preview.
    sh,sw=values.shape
    x=np.clip(((np.arange(w)+.5)/w*crop[2]+crop[0])*sw-.5,0,sw-1)
    y=np.clip(((np.arange(h)+.5)/h*crop[3]+crop[1])*sh-.5,0,sh-1)
    xa,ya=x.astype(int),y.astype(int)
    xb,yb=np.minimum(xa+1,sw-1),np.minimum(ya+1,sh-1)
    tx,ty=x-xa,y-ya
    if sh*w<=h*sw:
        rows=values[:,xa]*(1-tx)+values[:,xb]*tx
        result=rows[ya]*(1-ty[:,None])+rows[yb]*ty[:,None]
    else:
        cols=values[ya]*(1-ty[:,None])+values[yb]*ty[:,None]
        result=cols[:,xa]*(1-tx)+cols[:,xb]*tx
    return result/scale


def _edge_key(source,guidance,threshold,radius,epsilon):
    """Complete content identity; array mutation always invalidates a hit."""
    # Process-local identity only. Read every byte, but avoid the slow generic
    # SHA256 backend bundled with some Blender Python builds.
    digest=hashlib.blake2b(digest_size=32)
    values=guidance.get('values') if isinstance(guidance,dict) else guidance
    crop=guidance.get('crop',(0.,0.,1.,1.)) if isinstance(guidance,dict) else (0.,0.,1.,1.)
    intermediate=guidance.get('intermediate_shape') if isinstance(guidance,dict) else None
    for array in (source,values):
        if array is None:digest.update(b'none');continue
        array=np.ascontiguousarray(array)
        if array.dtype.hasobject:raise ValueError('边缘输入必须为数值数组')
        digest.update(str((array.shape,array.dtype.str)).encode())
        digest.update(memoryview(array).cast('B'))
    digest.update(repr((tuple(crop),tuple(intermediate) if intermediate is not None else None,
                        threshold,radius,epsilon)).encode())
    return digest.digest()


def _boundary_band(above):
    padded=np.pad(above,1,mode='edge')
    boundary=np.zeros_like(above)
    h,w=above.shape
    for y in range(3):
        for x in range(3):boundary |= padded[y:y+h,x:x+w]!=above
    return boundary


@lru_cache(maxsize=32)
def _edge_padding(shape,radius):
    return (np.clip(np.arange(-radius,shape[0]+radius),0,shape[0]-1),
            np.clip(np.arange(-radius,shape[1]+radius),0,shape[1]-1))


def _edge_box_mean(values,radius):
    """Same edge-padded mean, avoiding generic pad dispatch for small tiles."""
    radius=max(0,int(radius))
    if radius==0:return values.copy()
    rows,columns=_edge_padding(values.shape,radius)
    padded=values[rows[:,None],columns]
    integral=np.zeros((len(rows)+1,len(columns)+1),dtype=np.float64)
    np.cumsum(padded,axis=0,out=integral[1:,1:])
    np.cumsum(integral,axis=1,out=integral)
    width=2*radius+1
    return (integral[width:,width:]-integral[:-width,width:]
            -integral[width:,:-width]+integral[:-width,:-width])/(width*width)


def _guided_patch(value,guide,radius,epsilon):
    mean_i,mean_p=_edge_box_mean(guide,radius),_edge_box_mean(value,radius)
    covariance=_edge_box_mean(guide*value,radius)-mean_i*mean_p
    variance=np.maximum(0.,_edge_box_mean(guide*guide,radius)-mean_i*mean_i)
    slope=covariance/(variance+epsilon)
    intercept=mean_p-slope*mean_i
    return np.clip(_edge_box_mean(slope,radius)*guide+_edge_box_mean(intercept,radius),0.,1.)


def refine_alpha(alpha, guidance=None, *, threshold=.1, radius=2, epsilon=.002):
    """Guided subpixel edge values while keeping every threshold classification.

    The existing marching-square contour interpolates these values. Pinning the
    foreground/background side of the user's threshold prevents a filter from
    closing a one-pixel hole, merging islands or removing a fine appendage.
    This is geometry edge refinement, not repainting/decontaminating the image.
    """
    source=np.asarray(alpha)
    if source.ndim!=2 or not source.size or source.size>4*1024*1024:
        raise ValueError('边缘细化图像尺寸无效或超过预算')
    if not 0<=threshold<1:raise ValueError('边缘细化透明度无效')
    key=_edge_key(source,guidance,threshold,radius,epsilon)
    cached=_EDGE_CACHE.get(key)
    if cached is not None:
        _EDGE_CACHE.move_to_end(key)
        return cached.copy()
    value=source.astype(np.float64)/(255. if source.dtype.kind in 'ui' else 1.)
    if not np.isfinite(value).all() or np.any((value<0)|(value>1)):
        raise ValueError('边缘细化透明度无效')
    guide_values=guidance.get('values') if isinstance(guidance,dict) else guidance
    guide_crop=guidance.get('crop',(0.,0.,1.,1.)) if isinstance(guidance,dict) else (0.,0.,1.,1.)
    intermediate=guidance.get('intermediate_shape') if isinstance(guidance,dict) else None
    if guide_values is not None:
        guide_values=np.asarray(guide_values)
        if not np.isfinite(guide_values).all():raise ValueError('边缘引导图像包含无效值')
        if guide_values.ndim==3:
            scale=255. if guide_values.dtype.kind in 'ui' else 1.
            guide_values=(guide_values[...,:3]@np.array((.2126,.7152,.0722)))/scale
        elif guide_values.dtype.kind in 'ui':guide_values=guide_values.astype(float)/255.
    def guide_window(x0,y0,x1,y1):
        if guide_values is None:return value[y0:y1,x0:x1]
        if intermediate is not None and tuple(intermediate)!=value.shape:
            # Reproduce the existing two-stage host sampling exactly, but only
            # materialize intermediate pixels needed by this boundary patch.
            ih,iw=intermediate
            h,w=value.shape
            left=max(0,int(np.floor((x0+.5)/w*iw-.5)))
            bottom=max(0,int(np.floor((y0+.5)/h*ih-.5)))
            right=min(iw,int(np.floor((x1-.5)/w*iw-.5))+2)
            top=min(ih,int(np.floor((y1-.5)/h*ih-.5))+2)
            crop=(guide_crop[0]+left/iw*guide_crop[2],
                  guide_crop[1]+bottom/ih*guide_crop[3],
                  (right-left)/iw*guide_crop[2],(top-bottom)/ih*guide_crop[3])
            sampled=resample_guidance(guide_values,(top-bottom,right-left),crop)
            local=((x0/w*iw-left)/(right-left),(y0/h*ih-bottom)/(top-bottom),
                   (x1-x0)/w*iw/(right-left),(y1-y0)/h*ih/(top-bottom))
            return np.clip(resample_guidance(sampled,(y1-y0,x1-x0),local),0.,1.)
        if guide_values.shape==value.shape and tuple(guide_crop)==(0.,0.,1.,1.):
            return np.clip(guide_values[y0:y1,x0:x1],0.,1.)
        crop=(guide_crop[0]+x0/value.shape[1]*guide_crop[2],
              guide_crop[1]+y0/value.shape[0]*guide_crop[3],
              (x1-x0)/value.shape[1]*guide_crop[2],(y1-y0)/value.shape[0]*guide_crop[3])
        return np.clip(resample_guidance(guide_values,(y1-y0,x1-x0),crop),0.,1.)
    # Limit motion to subpixel boundary interpolation; do not soften the core.
    above=value>threshold
    boundary=_boundary_band(above)
    result=value.copy()
    h,w=value.shape
    tile=64;halo=2*max(0,int(radius))
    tiles=[(x,y,min(w,x+tile),min(h,y+tile)) for y in range(0,h,tile) for x in range(0,w,tile)
           if boundary[y:y+tile,x:x+tile].any()]
    # Dense texture/noise is cheaper as one patch. Sparse silhouettes only
    # evaluate a boundary band with the exact 2r dependency halo.
    if sum((x1-x0+2*halo)*(y1-y0+2*halo) for x0,y0,x1,y1 in tiles)>h*w*.65:
        filtered=_guided_patch(value,guide_window(0,0,w,h),radius,epsilon)
        result[boundary]=.65*value[boundary]+.35*filtered[boundary]
    else:
        for x0,y0,x1,y1 in tiles:
            a,b,c,d=max(0,x0-halo),max(0,y0-halo),min(w,x1+halo),min(h,y1+halo)
            filtered=_guided_patch(value[b:d,a:c],guide_window(a,b,c,d),radius,epsilon)
            filtered=filtered[y0-b:y1-b,x0-a:x1-a]
            take=boundary[y0:y1,x0:x1]
            result[y0:y1,x0:x1][take]=.65*value[y0:y1,x0:x1][take]+.35*filtered[take]
    margin=min(1e-5,(1.-threshold)*.25)
    result=np.where(above,np.maximum(result,threshold+margin),np.minimum(result,threshold))
    result=result.astype(np.float32)
    if result.nbytes<=_EDGE_CACHE_BYTES:
        _EDGE_CACHE[key]=result.copy()
        while len(_EDGE_CACHE)>4 or sum(item.nbytes for item in _EDGE_CACHE.values())>_EDGE_CACHE_BYTES:
            _EDGE_CACHE.popitem(last=False)
    return result


def refine_corner(point_uv, *, rgb_preview=None, alpha=None, image_size=None,
                  rgb_rect=(0.,0.,1.,1.), radius_px=12.):
    """Refine a click to a local two-direction corner; ambiguous edges stay put.

    Arrays and UV use the lower-left origin. ``radius_px`` is in original-image
    pixels; a host may convert its desired screen-pixel radius before calling.
    RGB may be an original-resolution local crop described by ``rgb_rect``.
    """
    point=np.asarray(point_uv,dtype=float)
    rect=np.asarray(rgb_rect,dtype=float)
    if (point.shape!=(2,) or not np.isfinite(point).all() or rect.shape!=(4,)
            or not np.isfinite(rect).all() or min(rect[2:])<=0
            or not np.isfinite(radius_px) or radius_px<=0):
        raise ValueError('角点吸附坐标或范围无效')
    rejected=dict(point_uv=point.tolist(),snapped=False,confidence=0.,reason='附近没有可靠的双向角点')
    value=rgb_preview if rgb_preview is not None else alpha
    if value is None:return rejected
    value=np.asarray(value)
    if value.ndim not in (2,3) or min(value.shape[:2])<5:return rejected
    h,w=value.shape[:2]
    scale=255. if value.dtype.kind in 'ui' else 1.
    gray=(value[...,:3]@np.asarray((.2126,.7152,.0722)) if value.ndim==3 else value).astype(float)/scale
    if not np.isfinite(gray).all():return rejected
    size=np.asarray(image_size if image_size is not None else (w,h),dtype=float)
    if size.shape!=(2,) or not np.isfinite(size).all() or min(size)<=0:raise ValueError('吸附原图尺寸无效')
    local=(point-rect[:2])/rect[2:]
    center=local*(w,h)-.5
    pixels_per_sample=size*rect[2:]/(w,h)
    radius=radius_px/pixels_per_sample
    if min(radius)<2.:return rejected
    low=np.maximum(0,np.floor(center-radius-3).astype(int))
    high=np.minimum((w,h),np.ceil(center+radius+4).astype(int))
    if min(high-low)<5:return rejected
    # Large zoom-derived windows remain bounded without allocating full-image
    # gradients. A 193-square patch spans up to a 96-sample snap radius.
    if max(high-low)>193:return rejected
    patch=gray[low[1]:high[1],low[0]:high[0]]
    dy,dx=np.gradient(patch)
    a,b,c=box_mean(dx*dx,2),box_mean(dx*dy,2),box_mean(dy*dy,2)
    discriminant=np.sqrt(np.maximum(0.,(a-c)**2+4*b*b))
    small,big=(a+c-discriminant)*.5,(a+c+discriminant)*.5
    y,x=np.indices(patch.shape,dtype=float)
    distance=np.hypot((x+low[0]-center[0])*pixels_per_sample[0],
                      (y+low[1]-center[1])*pixels_per_sample[1])
    confidence=np.divide(small,big+1e-12)
    valid=(distance<=radius_px)&(small>.00035)&(confidence>.16)
    valid[:2]=valid[-2:]=False;valid[:,:2]=valid[:,-2:]=False
    if not np.any(valid):return rejected
    score=np.where(valid,small*(1.-.65*distance/radius_px),-1.)
    py,px=np.unravel_index(np.argmax(score),score.shape)
    block=small[py-1:py+2,px-1:px+2]
    by,bx=np.indices(block.shape,dtype=float)
    refined=np.asarray((px-1+np.sum(bx*block)/block.sum(),py-1+np.sum(by*block)/block.sum()))+low
    target=(refined+.5)/(w,h)*rect[2:]+rect[:2]
    if np.linalg.norm((target-point)*size)>radius_px:return rejected
    return dict(point_uv=target.tolist(),snapped=True,
                confidence=float(np.clip(confidence[py,px],0.,1.)),reason='已吸附局部图像角点')
