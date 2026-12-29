"""Normalized pinhole camera metadata, with an explicit old-result fallback."""
import numpy as np


def validate_intrinsics(value):
    k = np.asarray(value, dtype=np.float64)
    if k.shape != (3, 3) or not np.isfinite(k).all():
        raise ValueError('相机内参必须为有限 3×3 矩阵')
    if (not np.allclose(k[2], (0., 0., 1.), atol=1e-7)
            or abs(k[0, 1]) > 1e-7 or abs(k[1, 0]) > 1e-7
            or not .01 <= k[0, 0] <= 100 or not .01 <= k[1, 1] <= 100
            or not -1 <= k[0, 2] <= 2 or not -1 <= k[1, 2] <= 2):
        raise ValueError('相机内参不是归一化针孔参数')
    return k.copy()


def infer_intrinsics(points_top_left, valid, *, return_shift=False):
    """Recover the pinhole camera and MoGe's affine Z offset from point maps.

    The ONNX MoGe-2 output precedes the official focal/Z-shift recovery. Its Z
    therefore is not yet camera depth. With return_shift=True, camera Z is
    raw Z + shift; callers must preserve that offset alongside the returned K.
    """
    points = np.asarray(points_top_left, dtype=np.float64)
    if points.ndim != 3 or points.shape[2] != 3:
        raise ValueError('相机点必须为 H×W×3')
    mask = np.asarray(valid, dtype=bool)
    if mask.shape != points.shape[:2]:
        raise ValueError('相机有效域尺寸不匹配')
    mask = mask & np.isfinite(points).all(axis=2)
    yy, xx = np.nonzero(mask)
    if len(xx) < 32:
        raise ValueError('有效相机点不足')
    step = max(1, int(np.ceil(len(xx) / 20000)))
    xx, yy = xx[::step], yy[::step]
    p = points[yy, xx]
    uv = np.column_stack(((xx + .5) / points.shape[1], (yy + .5) / points.shape[0]))
    if min(np.ptp(np.quantile(uv, (.1,.9), axis=0),axis=0)) < .02:
        raise ValueError('相机点覆盖不足')
    scale = max(float(np.median(np.abs(p[:,2]))), float(np.ptp(np.quantile(p[:,2],(.1,.9)))), 1e-8)
    p = p / scale
    n = len(p)

    def residual(theta):
        distance = p[:,2] + theta[4]
        good = distance > 1e-7
        projected = np.full_like(uv, np.inf)
        projected[good] = p[good,:2] / distance[good,None] * theta[:2] + theta[2:4]
        error = projected - uv
        norm = np.linalg.norm(error,axis=1)
        return error, norm, good

    candidates = []
    # A known-pinhole/zero-shift seed also protects clean inputs and heavy
    # outliers from the unconstrained linear camera initialization below.
    if np.count_nonzero(p[:,2]>1e-7) >= n*.5:
        initial = []
        centers = []
        good = p[:,2]>1e-7
        for axis in (0,1):
            ratio = p[good,axis]/p[good,2]
            observed = uv[good,axis]
            order = np.argsort(ratio); count = len(order)
            lo,hi = order[count//5:2*count//5],order[3*count//5:4*count//5]
            span = float(np.median(ratio[hi])-np.median(ratio[lo]))
            if span <= 1e-7:
                break
            focal = (np.median(observed[hi])-np.median(observed[lo]))/span
            center = np.median(observed-focal*ratio)
            design = np.column_stack((ratio,np.ones(len(ratio))))
            for _ in range(4):
                error = abs(observed-(focal*ratio+center))
                keep = error <= max(1e-6,float(np.median(error))*4)
                if np.count_nonzero(keep)<32:break
                focal,center = np.linalg.lstsq(design[keep],observed[keep],rcond=None)[0]
            initial.append(focal);centers.append(center)
        if len(initial)==2:
            candidates.append(np.array((*initial,*centers,0.)))

    # Linear seed: u*Z = fx*X + cx*Z - u*shift + cx*shift,
    # with the same shift in the v equation. The product terms are independent
    # only for initialization; the refinement enforces a true five-parameter K.
    design = np.zeros((2*n,7))
    design[:n,0]=p[:,0];design[n:,1]=p[:,1]
    design[:n,2]=p[:,2];design[n:,3]=p[:,2]
    design[:n,4]=-uv[:,0];design[n:,4]=-uv[:,1]
    design[:n,5]=1.;design[n:,6]=1.
    linear,_,rank,_ = np.linalg.lstsq(design,np.concatenate((uv[:,0]*p[:,2],uv[:,1]*p[:,2])),rcond=None)
    if rank==7 and np.isfinite(linear).all():candidates.append(linear[:5])
    if not candidates:raise ValueError('相机点覆盖不足')
    accepted=[]
    for seed in candidates:
        theta=seed.copy()
        if min(theta[:2])<=0:continue
        for _ in range(12):
            error,norm,good=residual(theta)
            if np.count_nonzero(good)<n*.5:break
            median=float(np.median(norm[good]))
            keep=good & (norm<=max(1e-6,median*4.))
            count=int(np.count_nonzero(keep))
            if count<32:break
            distance=p[keep,2]+theta[4]
            ray=p[keep,:2]/distance[:,None]
            jac=np.zeros((2*count,5))
            jac[:count,0]=ray[:,0];jac[count:,1]=ray[:,1]
            jac[:count,2]=1.;jac[count:,3]=1.
            jac[:count,4]=-theta[0]*p[keep,0]/distance**2
            jac[count:,4]=-theta[1]*p[keep,1]/distance**2
            delta,_,rank,_=np.linalg.lstsq(jac,np.concatenate((error[keep,0],error[keep,1])),rcond=None)
            if rank<5:break  # Flat/degenerate Z cannot determine a new offset.
            updated=False
            for fraction in (1.,.5,.25,.125,.0625):
                trial=theta-delta*fraction
                if min(trial[:2])<=0:continue
                _,trial_error,trial_good=residual(trial)
                if np.count_nonzero(trial_good)>=n*.5 and np.median(trial_error)<=np.median(norm)*1.001:
                    theta=trial;updated=True;break
            if not updated or np.linalg.norm(delta*fraction)<1e-9:break
        error,norm,good=residual(theta)
        median=float(np.median(norm))
        keep=good & (norm<=max(1e-6,median*4.))
        if np.mean(keep)<.5 or np.count_nonzero(keep)<32:continue
        if np.max(np.median(np.abs(error[keep]),axis=0))>.005:continue
        try:
            matrix=validate_intrinsics(((theta[0],0,theta[2]),(0,theta[1],theta[3]),(0,0,1)))
        except ValueError:
            continue
        accepted.append((median,matrix,float(theta[4]*scale)))
    if not accepted:raise ValueError('相机拟合误差过大')
    _,matrix,shift=min(accepted,key=lambda item:item[0])
    return (matrix,shift) if return_shift else matrix


def unproject_depth(raw_z_bottom_left, intrinsics=None):
    """Return X right, Y up, Z towards the viewer; visible points have Z < 0."""
    depth = np.asarray(raw_z_bottom_left,dtype=np.float64)
    if depth.ndim != 2 or not min(depth.shape):
        raise ValueError('深度必须为二维数组')
    h,w = depth.shape
    v,u = np.meshgrid((np.arange(h)+.5)/h,(np.arange(w)+.5)/w,indexing='ij')
    if intrinsics is None:
        x,y = u-.5,v-.5
    else:
        k=validate_intrinsics(intrinsics)
        x=(u-k[0,2])*depth/k[0,0]
        y=(v-(1-k[1,2]))*depth/k[1,1]
    result=np.stack((x,y,-depth),axis=2)
    result[~np.isfinite(depth)|(depth<=0)]=np.nan
    return result


def project_points(points, intrinsics=None):
    p=np.asarray(points,dtype=np.float64)
    if p.ndim < 1 or p.shape[-1] != 3:
        raise ValueError('投影点必须为三维坐标')
    if intrinsics is None:
        uv=p[...,:2]+.5
    else:
        k=validate_intrinsics(intrinsics)
        distance=-p[...,2]
        with np.errstate(divide='ignore',invalid='ignore'):
            uv=np.stack((k[0,0]*p[...,0]/distance+k[0,2],
                         k[1,1]*p[...,1]/distance+1-k[1,2]),axis=-1)
    return np.where((np.isfinite(p).all(axis=-1)&(p[...,2]<-1e-8))[...,None],uv,np.nan)
