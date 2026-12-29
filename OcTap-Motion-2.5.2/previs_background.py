"""Continuous background bearings, with moving-person regions excluded."""
import hashlib
import json
from pathlib import Path

import numpy as np


def camera_input(video, people, count, fps):
    """Build a camera-only mask timeline. Never add detector rows to the cast."""
    people = people or {}
    if '_camera_boxes' in people:
        return people
    rate = float(people.get('fps') or fps)
    decoded = people.get('decoded_source_frames')
    if decoded is None:
        decoded = ()
    ticks = int(people.get('frames') or len(decoded) or round(count*rate/fps))
    runs = [run for track in people.get('tracks', ()) for run in track['runs']]
    history = []
    # A detector can see a short-lived passer or reflection that the final
    # cast quite correctly omits. Only use rows from the *same* shot folder.
    if video and people.get('frames') and people.get('prepared'):
        path = Path(video).parent/'people-detections.json'
        if path.is_file() and Path(people['prepared']).parent == path.parent:
            try:
                rows = json.loads(path.read_bytes())
                if isinstance(rows, list) and len(rows) == ticks:
                    history = rows
            except (OSError, ValueError):
                pass
    try:
        clock = np.asarray(decoded)
    except ValueError:
        clock = np.empty(0)
    measured = (ticks > 0 and clock.shape == (ticks,) and np.issubdtype(clock.dtype, np.integer)
                and not np.any(np.diff(clock) < 0) and 0 <= clock[0] <= clock[-1] < count)
    if measured:
        left = np.searchsorted(clock, np.arange(count))
        right = np.searchsorted(clock, np.arange(count), side='right')
    frames = []
    extra = 0
    max_gap = int(np.ceil(fps/rate))
    for i in range(count):
        expected = round(i*rate/fps)
        if measured:
            # Repeated exposures share a mask. Bound missing high-FPS frames
            # by the adjacent detector samples without bridging long gaps.
            lo, hi = int(left[i]), int(right[i])
            if lo == hi:
                lo, hi = max(0, lo-1), min(ticks, hi+1)
            indices = [t for t in range(lo,hi) if abs(int(clock[t])-i) <= max_gap]
        else:
            indices = [expected]
        boxes = []
        found = False
        for tick in indices:
            for run in runs:
                if run['first'] <= tick < run['end']:
                    boxes.append(np.asarray(run['boxes'][tick-run['first']][:4],float).tolist())
            if tick >= len(history) or not isinstance(history[tick], list):
                continue
            for row in history[tick]:
                try:
                    box = np.asarray(row['box'][:4],float)
                    if (float(row['confidence']) >= .5 and box.shape == (4,) and np.isfinite(box).all()
                            and np.all(box[2:] > box[:2])):
                        boxes.append(box.tolist())
                        found = True
                except (KeyError, TypeError, ValueError):
                    continue
        extra += int(found)
        frames.append(boxes)
    signature = hashlib.sha256(json.dumps(
        ['background-v2', people.get('source_sha256'), float(fps), people.get('width'), people.get('height'), frames],
        separators=(',',':')).encode()).hexdigest()
    return dict(people, _camera_boxes=frames,
                _camera_evidence=dict(policy='background-v2', signature=signature, source=people.get('source_sha256'),
                                      decoded_clock=bool(measured), detector_frames=extra))


def background_mask(people, index, fps, width, height, *, source=None, pad=4, margin=0.):
    import cv2
    mask = np.full((height,width), 255, np.uint8)
    if '_camera_boxes' in people:
        boxes = people['_camera_boxes'][index]
    else:
        tick = round(index*float(people.get('fps') or fps)/fps)
        boxes = [r['boxes'][tick-r['first']][:4] for t in people.get('tracks', ()) for r in t['runs']
                 if r['first'] <= tick < r['end']]
    if not boxes:
        return mask
    w,h = source or (width,height)
    scale = np.array([width/(people.get('width') or w), height/(people.get('height') or h)])
    for raw in boxes:
        box = np.asarray(raw).reshape(2,2)*scale
        offset = max(pad, margin*(box[1,0]-box[0,0]))
        cv2.rectangle(mask, tuple(np.floor(box[0]-offset).astype(int)),
                      tuple(np.ceil(box[1]+offset).astype(int)), 0, -1)
    return mask


def distributed_support(a, b, size):
    """Prefer a broad motion over a competing compact texture, or leave the fit alone."""
    import cv2
    if len(a) < 48:
        return None
    # A dense texture on a single moving object can win ordinary RANSAC.
    # Only challenge it if the dominant motion is visibly concentrated.
    first, inliers = cv2.estimateAffinePartial2D(a,b,method=cv2.RANSAC,ransacReprojThreshold=1.1)
    if first is None or inliers.sum() < .45*len(a) or len(a)-inliers.sum() < 28:
        return None
    xy = a/np.asarray(size)
    patch = xy[inliers.ravel() > 0]
    extent = np.ptp(np.percentile(patch, [3,97], axis=0), axis=0)
    if np.prod(extent) > .34 or max(extent) > .8:
        return None
    # Require a *second* coherent motion. Isolated outliers or a narrow but
    # genuinely visible background strip cannot veto an existing fit.
    away = np.linalg.norm(a @ first[:,:2].T + first[:,2] - b, axis=1) > 1.35
    if np.sum(away) < 28:
        return None
    second, votes = cv2.estimateAffinePartial2D(a[away],b[away],method=cv2.RANSAC,ransacReprojThreshold=1.25)
    if second is None or votes.sum() < max(24,.55*np.sum(away)):
        return None
    wide = xy[away][votes.ravel() > 0]
    span = np.ptp(np.percentile(wide, [3,97], axis=0), axis=0)
    cells = np.floor(wide*[12,8]).astype(int) @ [1,12]
    if min(span) < .4 or max(span) < .68 or len(np.unique(cells)) < 14:
        return None
    keep = np.linalg.norm(a @ second[:,:2].T + second[:,2] - b, axis=1) <= 1.35
    return keep if keep.sum() >= 28 else None


def track(video, people, K, count, fps, cancel=lambda: None, *, start=0):
    import cv2
    from scipy.ndimage import gaussian_filter1d
    from scipy.spatial.transform import Rotation
    cap=cv2.VideoCapture(str(video));w=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH));h=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    sw=min(768,w);sh=round(h*sw/w);small=K.copy();small[:2]*=sw/w;inverse=np.linalg.inv(small)
    people = camera_input(video, people, count, fps)
    def mask(index):
        return background_mask(people,index,fps,sw,sh,source=(w,h),pad=10,margin=.08)
    previous=None;points=None;rotations=[];quality=[];R=np.eye(3)
    try:
        if start:cap.set(cv2.CAP_PROP_POS_FRAMES,start)
        for i in range(start,count):
            cancel();ok,im=cap.read()
            if not ok:raise ValueError('相机帧解码不完整')
            gray=cv2.cvtColor(cv2.resize(im,(sw,sh)),cv2.COLOR_BGR2GRAY);m=mask(i);good=None;row={}
            if previous is not None and points is not None and len(points)>12:
                target,st,_=cv2.calcOpticalFlowPyrLK(previous,gray,points,None,winSize=(25,25),maxLevel=3)
                if target is not None:
                    back,st2,_=cv2.calcOpticalFlowPyrLK(gray,previous,target,None,winSize=(25,25),maxLevel=3)
                    a=points[:,0];b=target[:,0];keep=(st[:,0]>0)&(st2[:,0]>0)&(np.linalg.norm(back[:,0]-a,axis=1)<1.)
                    pixel=np.rint(b).astype(int);inside=(pixel[:,0]>=0)&(pixel[:,0]<sw)&(pixel[:,1]>=0)&(pixel[:,1]<sh)
                    keep&=inside;keep[inside]&=m[pixel[inside,1],pixel[inside,0]]>0;a,b=a[keep],b[keep]
                    if len(a)>12:
                        selected = distributed_support(a,b,(sw,sh))
                        if selected is not None:
                            a,b = a[selected],b[selected]
                        A,inliers=cv2.estimateAffinePartial2D(a,b,method=cv2.RANSAC,ransacReprojThreshold=1.5,maxIters=1500,confidence=.999)
                        if A is not None:
                            keep=inliers[:,0]>0;a,b=a[keep],b[keep];coverage=np.ptp(b,axis=0)/[sw,sh];scale=np.sqrt(abs(np.linalg.det(A[:2,:2])))
                            if len(a)>=15 and max(coverage)>.3 and .95<scale<1.05:
                                good=b[:,None].astype('f4')
                                src=np.c_[a,np.ones(len(a))]@inverse.T;dst=np.c_[b,np.ones(len(b))]@inverse.T
                                src/=np.linalg.norm(src,axis=1,keepdims=True);dst/=np.linalg.norm(dst,axis=1,keepdims=True)
                                u,_,vt=np.linalg.svd(dst.T@src);delta=u@np.diag([1.,1.,np.linalg.det(u@vt)])@vt
                                projected=(src@delta.T)@small.T
                                errors=np.linalg.norm(projected[:,:2]/projected[:,2:]-b,axis=1)*w/sw
                                if np.median(errors)<2.5:
                                    R=delta@R
                                    row=dict(inliers=len(a),error_px=float(np.median(errors)),coverage=coverage.tolist())
                                    if selected is not None:
                                        row['excluded_local_matches'] = int((~selected).sum())
            rotations.append(R.copy());quality.append(row)
            points=cv2.goodFeaturesToTrack(gray,1000,.006,8,mask=m,blockSize=7) if good is None or len(good)<250 or i%12==0 else good
            previous=gray
    finally:cap.release()
    q=Rotation.from_matrix(np.array(rotations)).as_quat()
    for i in range(1,len(q)):
        if q[i]@q[i-1]<0:q[i]*=-1
    q=gaussian_filter1d(q,max(1.,fps/12),axis=0);q/=np.linalg.norm(q,axis=1,keepdims=True)
    rotations=Rotation.from_quat(q).as_matrix();rotations=rotations@rotations[0].T
    return rotations,quality
