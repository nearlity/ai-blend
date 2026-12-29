"""Recognize an independently travelling foreground body in a crowded shot."""
import numpy as np


def _intervals(track, width, height, fps, count):
    for run in track['runs']:
        stop = min(run['end'], count)-run['first']
        if stop <= 0 or run.get('observed') is None:
            continue
        observed = np.flatnonzero(np.asarray(run['observed'][:stop], bool))
        if len(observed) < max(12, .4*fps):
            continue
        boxes = np.asarray(run['boxes'][:stop])[observed]
        size = boxes[:, 2:]-boxes[:, :2]
        # A briefly occluded, camera-near figure can be narrower than the
        # seated leads while extending through most of the image vertically.
        if (np.median(size[:,1])/height < .72 or np.median(size[:,0])/width < .055
                or np.median(size[:,0])/width > .48):
            continue
        centers = (boxes[:,:2]+boxes[:,2:])/2
        if np.linalg.norm(np.ptp(centers, axis=0)) < .45*np.median(size[:,0]):
            continue
        yield run, set((observed+run['first']).tolist())


def _motion(a, b, box, next_box, rivals):
    import cv2
    h,w = a.shape
    def rect(mask, xy, value):
        x,y,r,t = np.rint(np.clip(xy,[0,0,0,0],[w,h,w,h])).astype(int)
        if r>x and t>y:
            mask[y:t,x:r] = value
    scene = np.full((h,w),255,'uint8')
    subject = np.zeros_like(scene)
    margin = .035*(box[2:]-box[:2])
    rect(subject, np.r_[box[:2]+margin,box[2:]-margin], 255)
    rect(scene, box, 0)
    for rival in rivals:
        rect(scene, rival, 0)
        rect(subject, rival, 0)
    bg = cv2.goodFeaturesToTrack(a, 350, .008, 4, mask=scene)
    fg = cv2.goodFeaturesToTrack(a, 100, .008, 3, mask=subject)
    if bg is None or fg is None or len(bg)<14 or len(fg)<5:
        return None
    src = np.concatenate((bg,fg))
    dst,ok,_ = cv2.calcOpticalFlowPyrLK(a,b,src,None)
    if dst is None:
        return None
    back,returned,_ = cv2.calcOpticalFlowPyrLK(b,a,dst,None)
    if back is None:
        return None
    good = ok.ravel().astype(bool) & returned.ravel().astype(bool)
    good &= np.linalg.norm(back[:,0]-src[:,0],axis=1) < 1.5
    bg_ok,fg_ok = good[:len(bg)],good[len(bg):]
    if bg_ok.sum()<12 or fg_ok.sum()<5:
        return None
    affine,inliers = cv2.estimateAffinePartial2D(bg[bg_ok],dst[:len(bg)][bg_ok],ransacReprojThreshold=2.)
    if affine is None or inliers.sum()<10 or inliers.mean()<.48:
        return None
    center = box.reshape(2,2).mean(axis=0)
    camera = cv2.transform(center[None,None,:],affine)[0,0]-center
    actual = next_box.reshape(2,2).mean(axis=0)-center
    travel = actual-camera
    distance = np.linalg.norm(travel)
    if distance < max(3.,.065*(box[2]-box[0])):
        return None
    # Parallax during a pan changes speed with depth. If the scene moves
    # substantially, require the figure itself to travel against that pan.
    if np.linalg.norm(camera)>2.5 and actual@camera >= 0:
        return None
    flow = dst[len(bg):][fg_ok,0]-cv2.transform(fg[fg_ok],affine)[:,0]
    good_flow = (flow@travel > .4*distance**2) & (np.linalg.norm(flow-travel,axis=1) < max(3.,.55*distance))
    if good_flow.sum()<4 or good_flow.mean()<.55:
        return None
    return np.median(flow[good_flow],axis=0)


def _heading(votes):
    if len(votes) < 3:
        return None
    vectors = np.stack([v / np.linalg.norm(v) for _, v in votes])
    mean = vectors.mean(axis=0)
    length = np.linalg.norm(mean)
    return mean / length if length >= .85 else None


def confirm(video, manifest, candidates, frame_count=None, phase=0):
    """Return indices whose source pixels agree with independent, directed travel."""
    import cv2
    w,h,rate = [manifest[k] for k in ('width','height','fps')]
    count = min(manifest['frames'],frame_count) if frame_count is not None else manifest['frames']
    intervals = [(i,run,seen) for i in candidates
                 for run,seen in _intervals(manifest['tracks'][i],w,h,rate,count)]
    if not intervals:
        return {}
    cap = cv2.VideoCapture(str(video))
    native = cap.get(cv2.CAP_PROP_FPS)
    width,height = cap.get(cv2.CAP_PROP_FRAME_WIDTH),cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    if not native or min(width,height)<=0:
        cap.release()
        return {}
    ratio = min(1.,960/max(width,height))
    factor = np.tile([width*ratio/w,height*ratio/h],2)
    gap = max(2,round(rate/8))
    result = {}
    def gray(f):
        cap.set(cv2.CAP_PROP_POS_FRAMES,round(f*native/rate))
        ok,img = cap.read()
        if not ok:
            return None
        if ratio<1:
            img=cv2.resize(img,None,fx=ratio,fy=ratio,interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
    def sample(index, run, seen, offset):
        votes = []
        for f in range(run['first']+offset, min(run['end'],count)-gap, max(2,gap//2)):
            if f not in seen or f+gap not in seen:
                continue
            a,b=gray(f),gray(f+gap)
            if a is None or b is None:
                continue
            rivals=[factor*r['boxes'][f-r['first']] for i,t in enumerate(manifest['tracks']) if i!=index
                    for r in t['runs'] if r['first']<=f<r['end']]
            n=f-run['first']
            flow=_motion(a,b,factor*run['boxes'][n],factor*run['boxes'][n+gap],rivals)
            if flow is not None:
                votes.append((f,flow))
        return votes

    def sufficient_span(votes):
        return votes[-1][0] + gap - votes[0][0] >= .30 * rate

    try:
        for index,run,seen in intervals:
            primary = sample(index, run, seen, phase)
            heading = _heading(primary)
            if heading is None:
                continue
            if sufficient_span(primary):
                result[index] = [f for f, _ in primary]
                continue
            # Sparse observations can support one strong direction but miss the
            # minimum time span on this phase. Verify a second phase independently.
            alternate = sample(index, run, seen, phase + 1)
            second = _heading(alternate)
            if second is not None and sufficient_span(alternate) and heading @ second >= .92:
                result[index] = sorted({f for f, _ in primary + alternate})
    finally:
        cap.release()
    return result
