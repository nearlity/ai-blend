"""Register overlapping depth views before using them as camera landmarks."""
import numpy as np


def similarity(source, target):
    a, b = np.asarray(source), np.asarray(target)
    ac, bc = a.mean(0), b.mean(0)
    x, y = a-ac, b-bc
    u, values, vt = np.linalg.svd(y.T @ x / len(x))
    sign = np.ones(3); sign[-1] = np.linalg.det(u@vt)
    rotation = u @ np.diag(sign) @ vt
    scale = float(values @ sign / max(1.e-10, np.sum(x*x)/len(x)))
    return scale, rotation, bc-scale*(rotation@ac)


def register(source, target):
    """Reserve matches before estimating a Sim(3); reject inconsistent depth views."""
    if len(source) < 24:
        return None
    source, target = np.asarray(source), np.asarray(target)
    held = np.arange(len(source)) % 5 == 0
    a,b = source[~held],target[~held]
    spread = np.linalg.norm(np.ptp(np.percentile(b,[10,90],axis=0),axis=0))
    tolerance = max(.025, .065*spread)
    rng=np.random.default_rng(47); best=None
    for _ in range(80):
        ids=rng.choice(len(a),5,replace=False)
        scale,rotation,shift=similarity(a[ids],b[ids])
        if not .5 < scale < 2.:
            continue
        errors=np.linalg.norm(scale*(a@rotation.T)+shift-b,axis=1)
        good=errors<tolerance
        if good.sum() >= max(16,.55*len(a)) and (best is None or good.sum()>best.sum()):
            best=good
    if best is None:
        return None
    scale,rotation,shift=similarity(a[best],b[best])
    error=np.linalg.norm(scale*(source[held]@rotation.T)+shift-target[held],axis=1)
    if np.median(error)>tolerance or np.mean(error<2*tolerance)<.7:
        return None
    return scale,rotation,shift,dict(matches=len(a),inliers=int(best.sum()),heldout_error=float(np.median(error)))


def connected(anchors, *, size=None):
    import cv2
    if __package__:
        from .previs_background import distributed_support
    else:
        from previs_background import distributed_support
    if not anchors:
        return [], []
    result=[anchors[0]]; report=[];matcher=cv2.BFMatcher()
    for frame,xy,des,points in anchors[1:]:
        for other,oxy,odes,opoints in reversed(result[-4:]):
            pairs=[p[0] for p in matcher.knnMatch(des,odes,k=2) if len(p)==2 and p[0].distance<.65*p[1].distance]
            if len(pairs)<24:
                continue
            src=np.array([p.queryIdx for p in pairs]);dst=np.array([p.trainIdx for p in pairs])
            if size is not None:
                selected = distributed_support(xy[src],oxy[dst],size)
                if selected is not None:
                    src,dst = src[selected],dst[selected]
            fit=register(points[src],opoints[dst])
            if fit is None:
                continue
            scale,rotation,shift,quality=fit
            result.append((frame,xy,des,scale*(points@rotation.T)+shift))
            report.append(dict(frame=frame,previous=other,scale=scale,**quality))
            break
    return result, report
