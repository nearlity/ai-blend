"""Challenge accumulated zoom drift with independent long-baseline background rays."""

import numpy as np

if __package__:
    from . import previs_background as background
else:
    import previs_background as background


REVIEW = 'background_zoom_anchors_v1'


def _fixed_background(points,size):
    """Broad static corners contradict a zoom from a moving foreground."""
    if len(points)<24:
        return False
    xy = points/size
    span = np.ptp(np.percentile(xy,[5,95],axis=0),axis=0)
    cells = np.floor(xy*[10,7]).astype(int)@[1,10]
    return min(span)>.30 and max(span)>.58 and len(np.unique(cells))>=12


def _pairs(video, people, times, count, fps, cancel):
    """Match the unmasked image between separated exposures, including a holdout set."""
    import cv2
    people = background.camera_input(video,people,count,fps)
    cap = cv2.VideoCapture(str(video))
    n,m = int(cap.get(3)),int(cap.get(4))
    if min(n,m)<96 or not cap.isOpened():
        cap.release()
        return
    w = min(768,n)
    h = round(w*m/n)
    sift = cv2.SIFT_create(nfeatures=1400,contrastThreshold=.018)
    matcher = cv2.BFMatcher()
    previous = None
    pairs = []
    try:
        for t in times:
            cancel()
            cap.set(cv2.CAP_PROP_POS_FRAMES,int(t))
            ok,img = cap.read()
            if not ok:
                return
            mask = background.background_mask(people,t,fps,w,h,source=(n,m),pad=8,margin=.1)
            mask[:round(.04*h)] = 0
            mask[-round(.04*h):] = 0
            gray = cv2.cvtColor(cv2.resize(img,(w,h)),cv2.COLOR_BGR2GRAY)
            points,desc = sift.detectAndCompute(gray,mask)
            if len(points)<40:
                return
            xy = np.array([p.pt for p in points],float)
            if previous is not None:
                prev,features = previous
                candidates = matcher.knnMatch(features,desc,k=2)
                good = sorted((a for a,b in candidates if a.distance<.78*b.distance),key=lambda x:x.distance)
                by_target = {}
                for item in good:
                    by_target.setdefault(item.trainIdx,item.queryIdx)
                a,b = prev[list(by_target.values())],xy[list(by_target)]
                # A fixed score, watermark or other overlay can dominate the
                # frame-by-frame flow. Require broad *moving* background even
                # when static ink supplies most of the local features.
                motion = np.linalg.norm(b-a,axis=1)
                if _fixed_background(a[motion<1.],(w,h)):
                    return
                moving = motion>max(2.,w*.008)
                if moving.sum()<40:
                    return
                a,b = a[moving],b[moving]
                pairs.append((a,b))
            previous = xy,desc
    finally:
        cap.release()
    return pairs,(w,h),w/n


def _residual(a,b,rotation,first,last,center):
    rays = np.c_[(a-center)/first,np.ones(len(a))]
    target = rays@rotation.T
    return target[:,:2]/target[:,2:]*last+center-b


def _solve(a,b,size,prior,continued=None):
    import cv2
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation
    w,h = size
    center = np.array([w*.5,h*.5])
    if len(a)<40:
        return
    # Keep entire image cells away from fitting. Multiple SIFT descriptors
    # at the same corner must not witness their own solution.
    u,v = np.floor(a/size*[16,12]).astype(int).T
    check = (u+2*v)%4==0
    x,y = a[~check],b[~check]
    if len(x)<28 or check.sum()<8:
        return
    H,inliers = cv2.findHomography(x,y,cv2.RANSAC,1.8)
    if H is None or inliers.sum()<max(26,.48*len(x)):
        return
    x,y = x[inliers[:,0]>0],y[inliers[:,0]>0]
    coverage = np.ptp(x,axis=0)/size
    if min(coverage)<.15 or np.prod(coverage)<.09:
        return
    wide = max(coverage)>.58
    if not wide and continued is None:
        return
    def residual(p):
        r = Rotation.from_rotvec(p[:3]).as_matrix()
        first = np.exp(p[3]) if wide else continued
        return _residual(x,y,r,first,np.exp(p[-1]),center).ravel()
    dims = 2 if wide else 1
    start = prior if wide else continued
    fit = least_squares(residual,[0.,0.,0.]+[np.log(start)]*dims,loss='soft_l1',f_scale=.6,
                        bounds=([-.48]*3+[np.log(.25*w)]*dims,[.48]*3+[np.log(5*w)]*dims),max_nfev=80)
    first = np.exp(fit.x[3]) if wide else continued
    last = np.exp(fit.x[-1])
    if (not fit.success or not .28*w<first<4.8*w or not .28*w<last<4.8*w
            or np.median(np.linalg.norm(fit.fun.reshape(-1,2),axis=1))>.95):
        return
    return first,last,x,y,a[check],b[check],wide


def _refit(times,pairs,size,focal,rotations):
    """Use agreement across the shot to resolve absolute focal length."""
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation,Slerp
    center = .5*np.array(size)
    ratios = [1.]
    starts,solutions = [],[]
    continued = None
    for a,b in pairs:
        solution = _solve(a,b,size,focal[0],continued)
        if not solution:
            return
        first,last = solution[:2]
        if solution[-1]:
            starts.append(first/ratios[-1])
        continued = last
        ratios.append(ratios[-1]*last/first)
        solutions.append(solution)
    if len(starts)<max(5,.75*len(solutions)) or len(solutions)+1!=len(times):
        return
    f = np.median(starts)
    # A changing foreground can imitate a zoom locally. An actual pan and
    # zoom must also agree on the starting focal across independent intervals.
    if (np.percentile(np.abs(np.log(starts/f)),80)>.18 or abs(np.log(f/focal[0]))<.22
            or np.ptp(np.log(ratios))<np.log(1.35)):
        return
    knots = f*np.array(ratios)
    estimates = [np.eye(3)]
    initial,final = [],[]
    for i,(s,t) in enumerate(zip(times,times[1:])):
        _,_,x,y,a,b,_ = solutions[i]
        def residual(p):
            r = Rotation.from_rotvec(p).as_matrix()
            return _residual(x,y,r,knots[i],knots[i+1],center).ravel()
        fit = least_squares(residual,np.zeros(3),loss='soft_l1',f_scale=.6,max_nfev=30)
        if not fit.success:
            return
        turn = Rotation.from_rotvec(fit.x).as_matrix()
        estimates.append(turn@estimates[-1])
        previous = rotations[t]@rotations[s].T
        old = _residual(a,b,previous,focal[s],focal[t],center)
        new = _residual(a,b,turn,knots[i],knots[i+1],center)
        initial.append(float(np.median(np.linalg.norm(old,axis=1))))
        final.append(float(np.median(np.linalg.norm(new,axis=1))))
    # Leave established lens/pose tracks alone unless the independent cells
    # improve substantially and the result is supported throughout the shot.
    if (np.median(initial)<1.6 or np.median(final)>.7 or max(final)>1.5
            or np.mean(np.asarray(final)<.60*np.asarray(initial))<.8):
        return
    ticks = np.arange(len(focal))
    adjust = np.array(estimates)@rotations[times].transpose(0,2,1)
    turns = Slerp(times,Rotation.from_matrix(adjust))(ticks).as_matrix()@rotations
    lens = focal*np.exp(np.interp(ticks,times,np.log(knots/focal[times])))
    turns,lens = _smooth(turns,lens,times)
    if min(lens)<.25*size[0] or max(lens)>5*size[0]:
        return
    return turns,lens,dict(anchors=times.tolist(),holdout_before_px=initial,holdout_after_px=final,
                           image_size=list(size))


def _smooth(turns,lens,anchors):
    """Keep every measured knot while damping sub-frame optical noise between them."""
    from scipy.interpolate import CubicSpline
    from scipy.signal import savgol_filter
    from scipy.spatial.transform import Rotation
    ticks = np.arange(len(lens))
    width = min(31,int(np.median(np.diff(anchors)))|1)
    if width<5 or width>len(ticks):
        return turns,lens
    quat = Rotation.from_matrix(turns).as_quat()
    for i in range(1,len(quat)):
        if quat[i]@quat[i-1]<0:
            quat[i]*=-1
    values = np.c_[quat,np.log(lens)]
    smooth = savgol_filter(values,width,3,axis=0)
    adjusted = smooth+CubicSpline(anchors,(values-smooth)[anchors],bc_type='natural')(ticks)
    r = Rotation.from_quat(adjusted[:,:4]).as_matrix()
    f = np.exp(adjusted[:,4])
    # Keep real camera accents. Reject smoothing that exceeds a few pixels.
    rotation = Rotation.from_matrix(r@turns.transpose(0,2,1)).magnitude()
    if np.max(rotation*lens+abs(f-lens))>2.:
        return turns,lens
    return r,f


def _height_witnesses(people,fps,rotations,lens,up,center):
    """Compare inferred eye height in body lengths at both ends of each long track."""
    count = len(lens)
    if (people.get('frames')!=count or abs(float(people.get('fps') or 0.)-fps)>.01
            or not np.array_equal(people.get('decoded_source_frames'),np.arange(count))):
        return []
    size = np.array([people.get('width') or 0,people.get('height') or 0])
    if min(size)<2 or np.ptp(2*center/size)>.01:
        return []
    flat = np.array([0.,-1.,0.])
    witnesses = []
    for track in people.get('tracks',()):
        for run in track.get('runs',()):
            times = np.arange(run['first'],run['end'])
            boxes = np.asarray(run['boxes'],float)
            visible = np.asarray(run.get('observed',()),bool)
            if (len(times)<.5*count or boxes.shape!=(len(times),4) or visible.shape!=(len(times),)
                    or times[0]<0 or times[-1]>=count):
                continue
            boxes = boxes*np.tile(2*center/size,2)
            h = boxes[:,3]-boxes[:,1]
            width = boxes[:,2]-boxes[:,0]
            keep = (visible & (boxes[:,1]>.035*center[1]) & (boxes[:,3]<1.955*center[1])
                    & (h>.30*center[1]) & (width<.7*h) & (width>.08*h))
            ticks = times[keep]
            if (len(ticks)<.42*count or ticks[0]>.30*count or ticks[-1]<.70*count):
                continue
            a,b = boxes[keep,:2],boxes[keep,2:]
            f = lens[ticks]
            x = (.5*(a[:,0]+b[:,0])-center[0])/f
            y = (b[:,1]-center[1])/f
            top = (a[:,1]-center[1])/f
            rays = np.c_[x,y,np.ones(len(x))]
            def inferred(normal):
                axis = rotations[ticks]@normal
                depth = (axis[:,1]-top*axis[:,2])/(top-y)
                heights = -depth*(rays*axis).sum(1)
                return float(np.median(heights)),float(np.ptp(np.percentile(heights,[15,85])))
            _,before = inferred(flat)
            level,after = inferred(up)
            witnesses.append(dict(id=str(track.get('id')),height=level,before=before,after=after,
                                  x=float(np.median(x*f/center[0]))))
            break
    return witnesses


def _level_pan(rotations,lens,people,fps,K):
    """A level pan sweeps camera right axes in one horizontal plane.

    Adopt the implied pitch only if independent full-body tracks preserve
    camera height more consistently than the original horizontal first view.
    """
    from scipy.spatial.transform import Rotation
    right = rotations[:,0]
    _,singular,axes = np.linalg.svd(right,full_matrices=False)
    if singular[1]<.12*singular[0]:
        return rotations,{}
    up = -np.sign(axes[-1,1])*axes[-1]
    off_plane = float(np.percentile(abs(right@up),90))
    if not (.10<-up[2]<.75 and abs(up[0])<.02 and off_plane<.009):
        return rotations,{}
    rows = _height_witnesses(people,fps,rotations,lens,up,np.asarray(K)[:2,2])
    good = [row for row in rows if 1.1<row['height']<8. and row['after']<.25*row['height']
            and row['after']<.65*row['before']]
    if len(good)<max(3,.70*len(rows)) or np.ptp([row['x'] for row in good])<.40:
        return rotations,{}
    heights = np.array([row['height'] for row in good])
    if np.ptp(np.percentile(heights,[10,90]))>.28*np.median(heights):
        return rotations,{}
    change = Rotation.align_vectors(up[None],[[0.,-1.,0.]])[0].as_matrix()
    return rotations@change,dict(up=up.tolist(),p90_plane_error_deg=float(np.degrees(np.arcsin(off_plane))),
                                tracks=rows)


def recheck(video,people,K,E,report,fps,cancel):
    """Keep the raw optical fit intact. Cache only an adopted correction or a no-op."""
    if (video is None or not report.get('rotation_only') or len(E)<max(16,2.5*fps)
            or report.get('focal_px') is None or len(report['focal_px'])!=len(E)
            or np.any(E[:,:3,3]) or np.any(np.asarray(K)[:2,2]<=0)):
        return E
    from scipy.spatial.transform import Rotation
    if REVIEW not in report:
        focal = np.array(report['focal_px'],float)
        if (not np.isfinite(focal).all() or min(focal)<=0
                or np.percentile(focal,95)/np.percentile(focal,5)<1.40):
            return E
        anchors = min(49,len(E),int(np.ceil(len(E)/fps/.70))+1)
        if anchors<6:
            return E
        times = np.rint(np.linspace(0,len(E)-1,anchors)).astype(int)
        evidence = _pairs(video,people,times,len(E),fps,cancel)
        solution = None
        if evidence:
            pairs,size,scale = evidence
            if np.allclose(.5*np.array(size),np.asarray(K)[:2,2]*scale,atol=.6):
                solution = _refit(times,pairs,size,focal*scale,E[:,:3,:3])
        if solution is None:
            report[REVIEW] = {}
            return E
        rotations,lens,review = solution
        rotations,level = _level_pan(rotations,lens/scale,people or {},fps,K)
        if level:
            review['pan_level'] = level
        review['rotations'] = Rotation.from_matrix(rotations).as_quat().tolist()
        review['prior_focal_px'] = focal.tolist()
        report[REVIEW] = review
        report['focal_px'] = (lens/scale).tolist()
    if not report[REVIEW]:
        return E
    result = E.copy()
    result[:,:3,:3] = Rotation.from_quat(report[REVIEW]['rotations']).as_matrix()
    return result
