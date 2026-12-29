"""Test long, overlapping background views against an unstable depth registration.

A held-out bearing can disprove the old translation irrespective of scene
depth. Only then consider one constant focal length and a common eye.
"""
import numpy as np

if __package__:
    from . import previs_background as background
    from .previs_camera_anchor_guard import _baseline
else:
    import previs_background as background
    from previs_camera_anchor_guard import _baseline

KEY = 'long_bearing_fit_v1'


def _rays(points, k):
    a = np.column_stack((points, np.ones(len(points)))) @ np.linalg.inv(k).T
    return a / np.maximum(1.e-9, np.linalg.norm(a, axis=1, keepdims=True))


def _errors(x, y, k, rot):
    q = _rays(x, k) @ rot.T @ k.T
    return np.linalg.norm(q[:, :2] / np.maximum(q[:, 2:], .01) - y, axis=1)


def _solve(x, y, k, tol):
    a, b = _rays(x, k), _rays(y, k)
    keep = np.ones(len(a), bool)
    for _ in range(4):
        u, _, vt = np.linalg.svd(b[keep].T @ a[keep])
        rotation = u @ np.diag([1., 1., np.linalg.det(u @ vt)]) @ vt
        err = _errors(x, y, k, rotation)
        keep = err < max(tol, 2.*np.median(err))
    return rotation, np.median(err)


def _fixed(k, factor):
    out = k.copy()
    out[0, 0] *= factor
    out[1, 1] *= factor
    return out


def _calibrate(rows, k, width, anchors=None):
    # Exclude both reserved points and alternate times from focal estimation.
    use = [rows[i][:2] for i in range(0,len(rows),2) if anchors is None or not anchors[i]]
    scales = np.linspace(.70, 1.70, 21)
    costs = np.array([[_solve(x, y, _fixed(k, f), .002*width)[1] for x, y in use] for f in scales])
    candidates = np.median(costs, axis=1)
    best = np.argmin(candidates)
    base = candidates[np.argmin(abs(scales-1.))]
    if (0 < best < len(scales)-1 and candidates[best] < .65*base and base > .001*width
            and np.mean(costs[best] < .85*costs[np.argmin(abs(scales-1.))]) >= .70):
        return _fixed(k, scales[best])
    return k


def _against_old(x, y, k, relative):
    line = np.cross(_rays(x, k) @ relative[:3, :3].T, relative[:3, 3]) @ np.linalg.inv(k)
    target = np.column_stack((y, np.ones(len(y))))
    return np.abs((target*line).sum(1))/np.maximum(np.linalg.norm(line[:, :2], axis=1), 1.e-9)


def _corners(ref, gray, active):
    import cv2
    origin, mask = ref
    pts = cv2.goodFeaturesToTrack(origin, 700, .008, 5, mask=mask, blockSize=5)
    if pts is None or len(pts)<60:
        return None
    opts=dict(winSize=(15,15),maxLevel=3)
    found,ok,err = cv2.calcOpticalFlowPyrLK(origin,gray,pts,None,**opts)
    if found is None:
        return None
    back,rev,_ = cv2.calcOpticalFlowPyrLK(gray,origin,found,None,**opts)
    if back is None:
        return None
    h,w = origin.shape
    x,y = pts[:,0],found[:,0]
    valid = ((ok[:,0]>0) & (rev[:,0]>0) & (err[:,0]<18.) & (np.linalg.norm(back[:,0]-x,axis=1)<.7)
             & (y>1).all(1) & (y<[w-2,h-2]).all(1))
    col,row = np.rint(y[valid]).astype(int).T
    valid[valid] = active[row,col]>0
    return (x[valid],y[valid]) if valid.sum()>=45 else None


def _matches(video, people, fps, ix, cancel):
    import cv2
    sift = cv2.SIFT_create(nfeatures=1800, contrastThreshold=.025)
    matcher = cv2.BFMatcher()
    cap = cv2.VideoCapture(str(video))
    rows = []
    last_direct = None
    anchors = []
    try:
        for t in range(int(ix[-1])+1):
            cancel()
            if not cap.grab():
                return
            if t not in ix:
                continue
            ok, im = cap.retrieve()
            if not ok:
                return
            h, w = im.shape[:2]
            sw = min(768, w)
            sh = round(h*sw/w)
            mask = background.background_mask(people,t,fps,sw,sh,source=(w,h))
            image = cv2.cvtColor(cv2.resize(im,(sw,sh)),cv2.COLOR_BGR2GRAY)
            pts, desc = sift.detectAndCompute(image, mask)
            if desc is None or len(pts) < 60:
                return
            xy = np.array([p.pt for p in pts])*[w/sw,h/sh]
            if not t:
                origin, ref = xy, desc
                initial = image, mask
                continue
            pairs = [p for p, q in matcher.knnMatch(ref,desc,k=2) if p.distance < .71*q.distance]
            # Do not fit and check on different SIFT orientations of the same corner.
            pairs.sort(key=lambda m:m.distance)
            x = origin[[p.queryIdx for p in pairs]]
            y = xy[[p.trainIdx for p in pairs]]
            _, unique = np.unique(np.floor(x*sw/w/3.),axis=0,return_index=True)
            x, y = x[unique], y[unique]
            if len(x) < 100:
                other = _corners(initial,image,mask)
                if other is not None and (len(other[0]) > len(x) or len(x)<60):
                    x, y = [v*[w/sw,h/sh] for v in other]
            anchor = 0
            if len(x) < 45:
                # Foreground occlusion can hide the original features near
                # the end of a pan. Never chain across a second weak view.
                if last_direct is None:
                    return
                anchor, frame, reference = last_direct
                if anchor < max(6, .75*(len(ix)-1)) or t-frame > 1.6*fps:
                    return
                other = _corners(reference,image,mask)
                if other is None:
                    return
                x, y = [v*[w/sw,h/sh] for v in other]
            else:
                last_direct = len(rows)+1, t, (image,mask)
            anchors.append(anchor)
            # Spread unseen correspondences throughout the image. Sort by
            # location, not by feature strength or mask traversal order.
            order = np.lexsort((x[:,1],x[:,0]))
            x,y = x[order],y[order]
            hold = np.arange(len(x)) % 3 == 1
            rows.append((x[~hold],y[~hold],x[hold],y[hold]))
    finally:
        cap.release()
    return rows, (w,h), anchors


def _verify(rows, size, k, proposal, ix, relative, raw, distance, anchors=None):
    from scipy.spatial.transform import Rotation
    w,h = size
    rotations = [np.eye(3)]
    checks = []
    if anchors is None:
        anchors = [0]*len(rows)
    if len(rows) != len(ix)-1 or len(anchors) != len(rows):
        return
    for (x,y,hx,hy), t, ref in zip(rows,ix[1:],anchors):
        if not 0 <= ref < len(rotations) or (ref and anchors[ref-1]):
            return
        r,_ = _solve(x,y,proposal,.002*w)
        errors = _errors(hx,hy,proposal,r)
        good = errors < max(1.5, .004*w)
        if good.sum() < max(10,.60*len(hx)):
            return
        span = np.ptp(hx[good]/[w,h],axis=0)
        if max(span)<.55 or min(span)<.22:
            return
        pose = relative[t] if not ref else relative[t] @ np.linalg.inv(relative[ix[ref]])
        old = _against_old(hx,hy,k,pose)
        conflicts = good & (old > .003*w) & (old > 2*errors)
        width = np.ptp(hx[conflicts]/[w,h],axis=0) if conflicts.any() else [0.,0.]
        # Short-baseline observations may verify orientation, never veto
        # tracked translation. Require independent long-baseline witnesses.
        failed = (not ref and np.linalg.norm(pose[:3,3])>.075*distance and conflicts.sum()>=6
                  and np.mean(conflicts)>.32 and max(width)>.44 and min(width)>.18)
        checks.append(dict(frame=int(t), support=int(good.sum()), held_px=float(np.median(errors)),
                           epipolar_px=float(np.median(old)), contradiction=bool(failed)))
        if ref:
            checks[-1]['reference'] = int(ix[ref])
        rotations.append(r @ rotations[ref] if ref else r)
    if sum(row['contradiction'] for row in checks[1::2]) < 2:
        return
    targets = np.array(rotations)
    # Direction and magnitude must also agree with the independent depth poses.
    delta = targets @ (raw[:,:,:3] @ raw[0,:,:3].T).transpose(0,2,1)
    if np.max(Rotation.from_matrix(delta).magnitude()) > np.deg2rad(3.):
        return
    return targets, checks


def recover(video, people, k, E, report, fps, cancel):
    from scipy.spatial.transform import Rotation, Slerp
    if (not video or len(E) < max(30, 2*fps) or not 0 < fps <= 120 or 'focal_px' in report
            or report.get('verified_rotation_gaps_v1') or report.get('fixed_focal_pan_tail_v2')
            or report.get('verified_pan_tilt_tail_v1') or report.get('background_anchor_review_v1')):
        return k,E
    previous = report.get(KEY)
    if previous:
        if not isinstance(previous, dict) or not .70 <= previous.get('factor',0.) <= 1.7:
            return k,E
        curve = np.asarray(previous.get('rotations', ()), dtype=float)
        if curve.shape != (len(E),4) or not np.isfinite(curve).all() or np.min(np.linalg.norm(curve,axis=1)) < .9:
            return k,E
        updated = _fixed(k,previous['factor'])
        rotations = Rotation.from_quat(curve).as_matrix()
    else:
        if (report.get('rotation_only') or report.get('supported_frames',0) < .9*len(E)
                or len(report.get('registered_depth_anchors',())) < 7):
            return k,E
        baseline = _baseline(video,E)
        if baseline is None:
            return k,E
        ix, raw, depth, details = baseline
        if len(ix)>24 or ix[-1] != len(E)-1:
            return k,E
        people = background.camera_input(video,people,len(E),fps)
        import cv2
        try:
            pairs = _matches(video,people,fps,ix,cancel)
        except cv2.error:
            return k,E
        if not pairs:
            return k,E
        rows, size, anchors = pairs
        updated = _calibrate(rows,k,size[0],anchors)
        verified = _verify(rows,size,k,updated,ix,E@np.linalg.inv(E[0]),raw,depth,anchors)
        if verified is None:
            return k,E
        targets, checks = verified
        tracked, quality = background.track(video,people,updated,len(E),fps,cancel)
        if any(r.get('inliers',0)<35 or r.get('error_px',99)>1.5 for r in quality[1:]):
            return k,E
        residual = targets @ tracked[ix].transpose(0,2,1)
        delta = Rotation.from_matrix(residual)
        if np.max(delta.magnitude()) > np.deg2rad(5.):
            return k,E
        correction = Slerp(ix,delta)(np.arange(len(E))).as_matrix()
        rotations = correction @ tracked
        report[KEY] = dict(details, factor=float(updated[0,0]/k[0,0]), checks=checks,
                           rotations=Rotation.from_matrix(rotations).as_quat().tolist())
    result = E.copy()
    result[:,:3,:] = rotations @ E[0,:3,:]
    report.update(rotation_only=True, motion_policy='held-out long bearings; translation unconfirmed')
    return updated, result
