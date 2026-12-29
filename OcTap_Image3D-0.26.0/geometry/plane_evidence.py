"""Camera-aware plane evidence, independent of image edges and Blender state."""
import math
import numpy as np
from .camera import validate_intrinsics
from .cutout import points_in_domain


def fit_depth_plane(path_uv,payload,*,max_samples=4096,observed_alpha=None):
    rejected=dict(trusted=False,reason='缺少带相机内参的现有深度',confidence=0.)
    if payload is None or payload.get('intrinsics') is None:return rejected
    z=np.asarray(payload['raw_z'],dtype=float)
    valid=np.asarray(payload['valid'],dtype=bool)
    if z.ndim!=2 or z.shape!=valid.shape or not z.size:return dict(rejected,reason='深度有效域尺寸不符')
    crop=np.asarray(payload.get('crop_uv',(0,0,1,1)),float)
    if crop.shape!=(4,) or not np.isfinite(crop).all() or min(crop[2:])<=0:return dict(rejected,reason='深度裁剪范围无效')
    k=validate_intrinsics(payload['intrinsics'])
    h,w=z.shape
    stride=max(1,int(math.ceil(math.sqrt(z.size/max_samples))))
    yy,xx=np.meshgrid(np.arange(0,h,stride),np.arange(0,w,stride),indexing='ij')
    raw=z[yy,xx]
    uv=np.stack(((xx+.5)/w,(yy+.5)/h),axis=-1)
    source_uv=uv*crop[2:]+crop[:2]
    selected=points_in_domain(source_uv.reshape(-1,2),[np.asarray(path_uv)]).reshape(raw.shape)
    selected_count=int(selected.sum())
    path=np.asarray(path_uv,float)
    area=abs(float(np.sum(path[:,0]*np.roll(path[:,1],-1)-path[:,1]*np.roll(path[:,0],-1))))*.5
    sampled_area=float(selected_count)*crop[2]*crop[3]/selected.size
    visible_fraction=1.
    if observed_alpha is not None:
        alpha=np.asarray(observed_alpha)
        if alpha.ndim!=2 or min(alpha.shape)<2:
            return dict(rejected,reason='可见轮廓尺寸无效')
        ay=np.clip((source_uv[...,1]*alpha.shape[0]).astype(int),0,alpha.shape[0]-1)
        ax=np.clip((source_uv[...,0]*alpha.shape[1]).astype(int),0,alpha.shape[1]-1)
        samples=alpha[ay,ax]
        visible=np.isfinite(samples) & (samples>(25.5 if alpha.dtype.kind in 'ui' else .1))
        selected &= visible
        visible_fraction=float(selected.sum())/max(1,selected_count)
        if visible_fraction<.05:
            return dict(rejected,reason='可见区域不足以确定平面',visible_fraction=visible_fraction)
    # Transparent pixels are outside the observed surface, not missing depth.
    # Invalid depth on the remaining visible surface still counts as missing.
    good=selected & valid[yy,xx] & np.isfinite(raw) & (raw>1e-8)
    selection_coverage=float(good.sum())/max(1,int(selected.sum()))*min(1.,sampled_area/max(area,1e-12))
    if good.sum()<64:return dict(rejected,reason='所选面有效深度不足',sample_count=int(good.sum()))
    grid=np.stack(((uv[...,0]-k[0,2])*raw/k[0,0],
                   (uv[...,1]-(1-k[1,2]))*raw/k[1,1],-raw),axis=-1)
    points=grid[good]
    observed=uv[good]*crop[2:]+crop[:2]
    center=np.median(points,axis=0)
    extent=float(np.linalg.norm(np.ptp(np.quantile(points,(.05,.95),axis=0),axis=0)))
    if extent<1e-8:return dict(rejected,reason='深度范围退化')
    tolerance=max(extent*.025,float(np.median(abs(points[:,2])))*.001)
    rng=np.random.default_rng(2203)
    triples=points[rng.integers(0,len(points),(96,3))]
    normals=np.cross(triples[:,1]-triples[:,0],triples[:,2]-triples[:,0])
    norm=np.linalg.norm(normals,axis=1)
    keep=norm>extent*extent*1e-5
    normals=normals[keep]/norm[keep,None]
    if not len(normals):return dict(rejected,reason='深度样本接近直线')
    offsets=-np.einsum('ij,ij->i',normals,triples[keep,0])
    residual=abs(points@normals.T+offsets)
    counts=np.sum(residual<tolerance,axis=0)
    selected_index=int(np.argmax(counts))
    inliers=residual[:,selected_index]<tolerance
    for _ in range(3):
        if inliers.sum()<64:return dict(rejected,reason='深度主平面支持不足')
        center=points[inliers].mean(axis=0)
        _,_,vh=np.linalg.svd(points[inliers]-center,full_matrices=False)
        normal=vh[-1]
        if normal[2]<0:normal=-normal
        offset=-float(np.dot(normal,center))
        distances=abs(points@normal+offset)
        inliers=distances<tolerance
    fraction=float(inliers.mean())
    spread=np.linalg.svd(points[inliers]-center,compute_uv=False)
    planar_support=float(spread[1]/max(spread[0],1e-12))
    error=float(np.quantile(distances[inliers],.8)/extent)
    # A narrow inlier strip is insufficient evidence for a complete plane.
    span=np.ptp(observed[inliers],axis=0)/np.maximum(np.ptp(observed,axis=0),1e-8)
    # Residual relative to a tall region alone can mistake a thin cylinder for
    # a plane. Independently require its measured local normals to agree.
    measured=np.cross(np.gradient(grid,axis=1),np.gradient(grid,axis=0))
    length=np.linalg.norm(measured,axis=-1)
    neighbours=good.copy()
    for axis in (0,1):neighbours &= np.roll(good,1,axis)&np.roll(good,-1,axis)
    neighbours[[0,-1],:]=False;neighbours[:,[0,-1]]=False
    measured=measured[neighbours]/np.maximum(length[neighbours,None],1e-12)
    normal_support=float(np.mean(abs(measured@normal)>=math.cos(math.radians(20)))) if len(measured) else 0.
    trusted=bool(fraction>=.78 and error<=.022 and min(span)>=.70 and normal[2]>.15
                 and normal_support>=.65 and selection_coverage>=.85
                 and (visible_fraction>=.99 or planar_support>=.1))
    xaxis=np.array((1.,0.,0.))-normal[0]*normal
    xaxis/=np.linalg.norm(xaxis)
    yaxis=np.cross(normal,xaxis)
    if yaxis[1]<0:yaxis=-yaxis
    rays=np.array(((1/(crop[2]*k[0,0]),0.,(-crop[0]/crop[2]-k[0,2])/k[0,0]),
                   (0.,1/(crop[3]*k[1,1]),(-crop[1]/crop[3]-(1-k[1,2]))/k[1,1]),
                   (0.,0.,-1.)))
    denominator=normal@rays
    matrix=np.stack((-offset*(xaxis@rays)-float(xaxis@center)*denominator,
                     -offset*(yaxis@rays)-float(yaxis@center)*denominator,denominator))
    return dict(trusted=trusted,confidence=fraction,normal=normal.tolist(),offset=offset,
                homography=matrix.tolist(),inlier_ratio=fraction,residual_ratio=error,
                coverage=span.tolist(),selection_coverage=selection_coverage,normal_support=normal_support,sample_count=len(points),extent=extent,
                visible_fraction=visible_fraction,planar_support=planar_support,
                reason='深度主平面通过' if trusted else '深度不是稳定的完整平面')


def cross_validate_quad(quad,plane):
    """Compare edge vanishing directions with independent camera/depth geometry."""
    if not plane.get('trusted'):return dict(trusted=False,reason=plane.get('reason','深度平面不可靠'))
    from .perspective import transform_uv
    quad=np.asarray(quad,float)
    mapped=transform_uv(quad,plane['homography'])
    edges=np.roll(mapped,-1,axis=0)-mapped
    lengths=np.linalg.norm(edges,axis=1)
    if min(lengths)<1e-8:return dict(trusted=False,reason='校正面边长退化')
    directions=edges/lengths[:,None]
    right_angle=max(abs(float(np.dot(directions[i],directions[(i+1)%4]))) for i in range(4))
    cross=lambda a,b:float(a[0]*b[1]-a[1]*b[0])
    parallel=max(abs(cross(directions[0],directions[2])),abs(cross(directions[1],directions[3])))
    homogeneous=np.column_stack((quad,np.ones(4)))
    lines=np.cross(homogeneous,np.roll(homogeneous,-1,axis=0))
    vanishing=[np.cross(lines[0],lines[2]),np.cross(lines[1],lines[3])]
    vanishing=[(p/max(np.linalg.norm(p),1e-12)).tolist() for p in vanishing]
    trusted=right_angle<=math.sin(math.radians(15)) and parallel<=math.sin(math.radians(10))
    return dict(trusted=bool(trusted),orthogonality_error=right_angle,parallel_error=parallel,
                vanishing_points=vanishing,rectified_aspect=float((lengths[0]+lengths[2])/(lengths[1]+lengths[3])),
                reason='图像直线/消失点与深度平面一致' if trusted else '图像透视边与深度主平面不一致')
