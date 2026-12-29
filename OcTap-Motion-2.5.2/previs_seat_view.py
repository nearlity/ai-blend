"""Grounded sit/rise with a shared gravity frame and two planted feet.

The observations are COCO keypoints on the decoded native clock, shape
(T,17,3). Unmeasured points must have zero confidence. C is Blender
camera-to-world; K is in source pixels. Depth is positive camera Z.
No Blender or OpenCV dependency during rig assembly.
"""
import numpy as np


def _ray(uv, C, K):
    normalized = (uv-K[:, :2, 2])/K[:, [0,1], [0,1]]
    return np.einsum('tij,tj->ti', C[:, :3, :3],
                     np.c_[normalized[:,0], -normalized[:,1], -np.ones(len(uv))])


def _project(points, C, K):
    local = np.einsum('tji,tj->ti', C[:, :3, :3], points-C[:, :3, 3])
    return K[:, :2, 2]+local[:, :2]*[1,-1]*K[:, [0,1], [0,1]]/np.maximum(.01,-local[:, 2:])


def _normalize(values):
    return values/np.maximum(1.e-8, np.linalg.norm(values, axis=-1, keepdims=True))


def _smooth(x, fps, seconds):
    n = max(2,round(fps*seconds))
    w = np.hanning(2*n+1)
    return np.stack([np.convolve(np.pad(a,n,mode='edge'), w/w.sum(), mode='valid')
                     for a in x.T], axis=1)


def _plane(depth, C, K, occluded):
    """Estimate a normal on visible lower-plate depth across nested bands."""
    if depth is None or np.ndim(depth)!=2 or min(depth.shape)<8:
        return
    h,w = depth.shape
    H,W = occluded.shape
    y,x = np.mgrid[2:h-2:3,2:w-2:3]
    u,v = (x+.5)*W/w, (y+.5)*H/h
    valid = (occluded[v.astype(int),u.astype(int)]==0) & (depth[y,x]>.01) & np.isfinite(depth[y,x])
    estimates = []
    for lower in (.78,.81,.84):
        keep = valid & (v/H>lower)
        if keep.sum()<100 or np.ptp(u[keep])<.45*W:
            return
        coords = np.c_[u[keep],v[keep], np.ones(keep.sum())]@np.linalg.inv(K).T
        cloud = coords*depth[y[keep],x[keep],None]
        weights = np.ones(len(cloud))
        for _ in range(4):
            normal = np.linalg.lstsq(cloud*weights[:,None],weights,rcond=None)[0]
            residual = np.abs(cloud@normal-1.)
            weights = 1./np.power(1.+(residual/.01)**2,.25)
        if np.percentile(residual,90)>.025:
            return
        up = _normalize(C[:3,:3]@(normal*[-1,1,1]))
        if up[2]<.75 or abs(up[0])>.08:
            return
        estimates.append(float(np.degrees(np.arctan2(-up[1],up[2]))))
    if np.ptp(estimates)>2.5:
        return
    return float(np.median(estimates))


def _background(image, depth, C, K, observations):
    """Independently require long outside-body lines to agree with floor depth."""
    import cv2
    h,w = image.shape[:2]
    factor = 640./h
    w,h = round(w*factor),640
    gray = cv2.resize(image,(w,h),interpolation=cv2.INTER_AREA)
    if gray.ndim==3:
        gray = cv2.cvtColor(gray,cv2.COLOR_BGR2GRAY)
    K = K.copy().astype(float)
    K[:2] *= factor
    mask = np.zeros((h,w),np.uint8)
    points = np.round(observations*factor).astype('int32')
    cv2.fillConvexPoly(mask,cv2.convexHull(points),255)
    mask = cv2.dilate(mask,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(27,27)))
    mask[:round(.2*h)] = 255
    plane = _plane(depth, C, K, mask)
    if plane is None:
        return
    lines = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(gray)[0]
    if lines is None:
        return
    lines = lines.reshape(-1,4)
    dx,dy = (lines[:,:2]-lines[:,2:]).T
    lines = lines[(abs(dy)>h*.055)&(np.hypot(dx,dy)>h*.075)]
    if len(lines)<4 or len(lines)>200:
        return
    xy = lines[None,:,:2]+np.linspace(.15,.85,6)[:,None,None]*(lines[None,:,2:]-lines[None,:,:2])
    ix = np.round(xy[...,0]).astype(int).clip(0,w-1)
    iy = np.round(xy[...,1]).astype(int).clip(0,h-1)
    lines = lines[(mask[iy,ix]==0).all(0)]
    if len(lines)<4:
        return
    X = np.cross(np.c_[lines[:,:2],np.ones(len(lines))], np.c_[lines[:,2:],np.ones(len(lines))])
    X = X/np.linalg.norm(X[:,:2],axis=1)[:,None]
    proposals = []
    for a,b in zip(*np.triu_indices(len(X),1)):
        direction = np.cross(X[a],X[b])
        if abs(direction[2])<.25:
            continue
        vp = direction/direction[2]
        inlier = np.abs(X@vp)<4.
        if inlier.sum()<4:
            continue
        A = X[inlier]
        pts = lines[inlier].reshape(-1,2,2).mean(axis=1)
        p = np.linalg.lstsq(A[:,:2],-A[:,2],rcond=None)[0]
        if min(pts[:,0])>p[0]-.08*w or max(pts[:,0])<p[0]+.08*w:
            continue
        if np.ptp(pts[:,0])<.30*w or pts[:,1].min()<p[1]+.1*h:
            continue
        if abs(p[0]-K[0,2])>.45*w:
            continue
        error = float(np.mean(abs(A@np.r_[p,1.])))
        ray = _ray(p[None],C[None],K[None])[0]
        angle = float(np.degrees(np.arctan2(ray[2],ray[1])))
        proposals.append((int(inlier.sum()),-error,angle))
    if not proposals:
        return
    count,neg_error,pitch = max(proposals)
    if abs(pitch-plane)>3. or -neg_error>2.:
        return
    return pitch,plane,count


def _orientation(rows):
    if len(rows)<6:
        return
    pitch = np.array([r[0] for r in rows])
    angle = float(np.median(pitch))
    if not np.isfinite(pitch).all() or not 5.<angle<32. or np.percentile(abs(pitch-angle),90)>1.:
        return
    a = np.radians(angle)
    c,s = np.cos(a),np.sin(a)
    R = np.array([[1.,0.,0.],[0.,c,s],[0.,-s,c]])
    return R,angle


def _stance(observations, keep, C, K, standing, heights):
    center = observations[:,:8].reshape(len(C),4,2,2).mean(axis=2)
    rays = np.stack([_ray(center[:,j],C,K) for j in range(4)], axis=1)
    if np.min(rays[keep,:,1])<.15:
        return
    slopes = -(rays[...,2]/rays[...,1])
    sr = np.median(slopes[standing&keep],axis=0)
    ankle = heights[-1]
    if min(sr[-1]-sr[:2])<.12:
        return
    eyes = ankle+sr[-1]*(heights[:2]-ankle)/(sr[-1]-sr[:2])
    eye = float(np.mean(eyes))
    if not .60<eye<2.20 or abs(eyes[0]-eyes[1])>.20:
        return
    spread = []
    for j in (6,7):
        ray = _ray(observations[:,j],C,K)[keep]
        if max(ray[:,2])>-.12:
            return
        points = -ray*((eye-ankle)/ray[:,2,None])
        target = np.median(points,axis=0)
        err = np.linalg.norm(points-target,axis=1)
        spread.append(float(np.percentile(err,90)))
        if np.percentile(err,99)>.12:
            return
    if max(spread)>.08:
        return
    return eye,spread


def estimate(cameras, intrinsics, size, keypoints, event, samples, heights):
    """A. Estimate initial gravity before scene construction. No temporal resampling.

    samples yields (native index, upright source BGR or gray, DA3 depth) at
    independently spaced exposures. Heights are shoulder, hip, knee and ankle
    heights above sole from the actual standing block rest pose, in metres.
    """
    C,K = np.asarray(cameras),np.asarray(intrinsics)
    if C.ndim!=3 or len(size)!=2 or min(size)<16:
        return
    count = len(C)
    if not isinstance(event,dict) or event.get('transition') not in ('sit','rise'):
        return
    if (C.shape!=(count,4,4) or K.shape!=(count,3,3) or count<20
            or np.shape(keypoints)!=(count,17,3) or np.shape(heights)!=(4,)
            or not np.isfinite(C).all() or not np.isfinite(K).all() or not np.isfinite(heights).all()
            or np.ptp(C[:,:3,3],axis=0).max()>.01 or np.ptp(C[:,:3,:3],axis=0).max()>.08
            or np.min(K[:,[0,1],[0,1]])<1. or np.ptp(K[:,[0,1],[0,1]],axis=0).max()>1.
            or not np.allclose(C[0,:3,:3],[[1,0,0],[0,0,-1],[0,1,0]],atol=.005)):
        return
    if not isinstance(event.get('transition_range'),(list,tuple)) or len(event['transition_range'])!=2:
        return
    a,b = event['transition_range']
    if not isinstance(a,(int,np.integer)) or not isinstance(b,(int,np.integer)) or not 0<=a<b<count:
        return
    ids = np.arange(count)
    standing = ids>=b if event['transition']=='rise' else ids<a
    seated = ids<a if event['transition']=='rise' else ids>=b
    joints = np.asarray(keypoints)[:,[5,6,11,12,13,14,15,16,7,8,9,10]]
    observed = joints[:,:,:2].copy()
    valid = (joints[:,:,2]>.5)&np.isfinite(joints).all(-1)&(observed>1).all(-1)&(observed<np.asarray(size)-1).all(-1)
    keep = valid[:,:8].all(1)
    if keep.mean()<.94 or min((standing&keep).sum(),(seated&keep).sum())<8:
        return
    if not keep.all() and np.max(np.diff(np.r_[-1,ids[keep],count]))>3:
        return
    rows = {}
    for i,image,depth in samples:
        if not 0<=i<count or not keep[i] or i in rows or not valid[i].all():
            continue
        if image is None or image.shape[:2]!=tuple(size)[::-1]:
            continue
        row = _background(image,depth,C[i],K[i],observed[i])
        if row is not None:
            rows[i] = row
    axes = _orientation(list(rows.values()))
    if axes is None or max(rows)-min(rows)<.70*count:
        return
    R,angle = axes
    camera = C.copy()
    camera[:,:3,:3] = R@C[:,:3,:3]
    camera[:,:3,3] = C[:,:3,3]@R.T
    # Fill isolated missing samples within this already verified identity.
    for j in range(8):
        for axis in range(2):
            observed[:,j,axis] = np.interp(ids, ids[keep], observed[keep,j,axis])
    calibration = _stance(observed, keep, camera, K, standing, np.asarray(heights))
    if calibration is None:
        return
    eye,spread = calibration
    return dict(rotation=R, angle=angle, eye=eye, spread=spread, keep=keep, evidence=rows,
                observed=observed[:,:8], camera=camera, standing=standing, seated=seated)


def rotate_actor(rotations, roots, fit):
    """Copy a world rotation track and its position track into the shared frame."""
    R = fit['rotation']
    return R@rotations, roots@R.T


def mount(current_height, eye, center, roots):
    """B. Keep existing foot-offset arrays intact. Return a new centre and root track."""
    shift = float(current_height-eye)
    if not np.isfinite(shift) or abs(shift)>.15:
        return
    return center+shift, roots+[0.,0.,shift]


def _align(rotation, local, goal):
    a = _normalize(rotation@local)
    b = _normalize(goal)
    v = np.cross(a,b)
    cosine = np.sum(a*b,axis=1)
    if np.min(cosine)<-.95:
        return
    skew = np.zeros_like(rotation)
    skew[:,0,1],skew[:,1,0] = -v[:,2],v[:,2]
    skew[:,0,2],skew[:,2,0] = v[:,1],-v[:,1]
    skew[:,1,2],skew[:,2,1] = -v[:,0],v[:,0]
    return (np.eye(3)+skew+skew@skew/(1.+cosine[:,None,None]))@rotation


def _leg(body, initial, hip, side, goal, forward, K, C, observed, fps):
    rest,verts,groups = body
    a,b,c = 1+side,4+side,7+side
    upper,lower = rest[b]-rest[a],rest[c]-rest[b]
    l1,l2 = np.linalg.norm(upper),np.linalg.norm(lower)
    axis = _normalize(goal-hip)
    d = np.linalg.norm(goal-hip,axis=1)
    length = d.clip(abs(l2-l1)+.00001,l1+l2-.001)
    along = (l1*l1-l2*l2+length*length)/(2*length)
    radius = np.sqrt(np.maximum(0.,l1*l1-along*along))
    center = hip+axis*along[:,None]
    tangent = _normalize(np.cross(axis,forward))
    bend = np.cross(tangent,axis)
    scores = []
    angles = np.linspace(-.65,.65,47)
    for theta in angles:
        knee = center+radius[:,None]*(bend*np.cos(theta)+tangent*np.sin(theta))
        err = _project(knee,C,K)-observed[:,4+side]
        scores.append(np.sum(err**2,axis=1)+(theta*.07*K[:,0,0])**2)
    angle = _smooth(angles[np.argmin(scores,axis=0)][:,None],fps,.24)
    knee = center+radius[:,None]*(bend*np.cos(angle)+tangent*np.sin(angle))
    ankle = hip+axis*length[:,None]
    thigh = _align(initial[:,a],upper,knee-hip)
    shin = _align(initial[:,b],lower,ankle-knee)
    if thigh is None or shin is None or not np.any(groups==b):
        return
    sole = (shin[:,2]@(verts[groups==b]-rest[c]).T).min(axis=1)
    return thigh,shin,sole,d-(l1+l2-.001),ankle


def _stance_shift(h, forward, C, K, observed, upright):
    # One robust distance for the whole standing phase, with the ankles fixed.
    if upright.sum()<8:
        return 0.
    points = h[upright][:,[16,17,1,2]]
    costs = []
    distances = np.linspace(-.11,.11,45)
    for d in distances:
        uv = np.stack([_project(p+forward*d,C[upright],K[upright]) for p in points.transpose(1,0,2)],axis=1)
        delta = np.linalg.norm(uv-observed[upright,:4],axis=2)
        costs.append(np.mean(delta))
    best = int(np.argmin(costs))
    return float(distances[best]) if costs[best] < .98*costs[len(costs)//2] else 0.


def plant(body, initial, base, positions, forward, K, C, observed, keep, standing,
          seat_weight, floor, fps):
    """Fit an existing seat solution to witnessed stationary supports, pre-bake.

    All arrays are indexed on the complete shot. Only the two hip and knee
    rotations, plus the pelvis track, may differ. The caller retains the seat.
    """
    n = len(base)
    if (np.shape(initial)!=(n,24,3,3) or positions.shape!=(n,24,3) or observed.shape!=(n,8,2)
            or np.shape(C)!=(n,4,4) or np.shape(K)!=(n,3,3) or np.shape(standing)!=(n,)
            or np.shape(keep)!=(n,) or np.shape(seat_weight)!=(n,) or not np.any(keep)
            or not np.isfinite(C).all() or not np.isfinite(K).all() or not np.isfinite(observed).all()
            or not np.isfinite(initial).all() or not np.isfinite(positions).all()):
        return
    result = initial.copy()
    rest,verts,groups = body
    distance = _stance_shift(positions,forward,C,K,observed,standing&keep)
    delta = (1.-seat_weight)[:,None]*distance*forward
    rootpos = base+delta
    targets,z = [],[]
    for side in range(2):
        j = 7+side
        local = verts[groups==j-3]-rest[j]
        if not len(local):
            return
        sole = (initial[:,j-3,2]@local.T).min(axis=1)
        ankle_z = np.median(floor+.004-sole[keep])
        r = _ray(observed[:,6+side],C,K)
        if r[:,2].max()>-.1:
            return
        hit = C[:,:3,3]+r*((ankle_z-C[:,2,3])/r[:,2])[:,None]
        anchor = np.median(hit[keep],axis=0)
        if np.percentile(np.linalg.norm(hit[keep]-anchor,axis=1),90)>.08:
            return
        targets.append(np.tile(anchor,(n,1)))
        z.append(np.tile(ankle_z,n))
    if not .12<np.linalg.norm(targets[0][0]-targets[1][0])<.65:
        return
    for iteration in range(5):
        lower = []
        for side,goal in enumerate(targets):
            goal[:,2] = z[side]
            hip = positions[:,1+side]+(rootpos-base)
            leg = _leg(body,initial,hip,side,goal,forward,K,C,observed,fps)
            if leg is None:
                return
            thigh,shin,sole,limit,ankle = leg
            result[:,1+side],result[:,4+side] = thigh,shin
            z[side] = floor+.004-sole
            lower.append(limit)
        if iteration<4:
            error = np.max(lower,axis=0)
            adjust = np.clip(base[:,2]-rootpos[:,2]+error,0.,.08)
            adjust = np.maximum(adjust,_smooth(adjust[:,None],fps,.12)[:,0])
            rootpos[:,2] = base[:,2]-adjust
    if np.max(lower)>.012 or not np.isfinite(result).all() or not np.isfinite(rootpos).all():
        return
    return result,rootpos,dict(distance=distance,reach_error=float(np.max(lower)))

def keep_support(hip, chain, pole, candidate, shell, floor, solve, gap):
    """During a blended extension, preserve the actual sole, not its prior angle."""
    if candidate is None:
        return candidate
    best = candidate
    residual = gap(best,chain,shell,floor)-.004
    if not np.isfinite(residual) or abs(residual)>.06:
        return candidate
    for _ in range(4):
        if abs(residual)<.0008:
            break
        target = best[1].copy()
        target[2] -= residual
        shape = solve(hip,*best,target,pole,target[2])
        if shape is None:
            break
        error = gap(shape,chain,shell,floor)-.004
        if not np.isfinite(error) or abs(error)>=abs(residual):
            break
        best,residual = shape,error
    return best
