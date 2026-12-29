"""Recover measured movement through cropped strides, split views and short lost tails.

The input pose is not itself evidence of visibility after a detection ends.
All image tests operate on this shot, apart from taking a colour sample of
the leg garment in a directly adjacent, unambiguous single-person view.
"""
import numpy as np

if __package__:
    from .previs_source_joints import observations
    from .previs_prop_fit import smooth
else:
    from previs_source_joints import observations
    from previs_prop_fit import smooth


def _eligible(data, shot):
    if not isinstance(data,dict) or not isinstance(shot,dict) or not data.get('source'):
        return False
    if not all(isinstance(data.get(k),(int,float)) and 0<data[k]<np.inf for k in ('fps','width','height')):
        return False
    if min(data['width'],data['height'])<90 or not all(type(shot.get(k)) is int for k in ('first','end')):
        return False
    stage = shot.get('stage_roles')
    if not isinstance(stage,dict) or stage.get('kind')!='unknown':
        return False
    rows,actors = stage.get('actors'),shot.get('actors')
    if not all(isinstance(r,(list,tuple)) and len(r)==1 and isinstance(r[0],dict) for r in (rows,actors)):
        return False
    row = rows[0]
    return (row.get('role') == 'principal' and row.get('actor') is not None
            and type(row.get('first')) is int and type(row.get('last')) is int
            and shot['first']<row['first']<=row['last']<=shot['end']
            and actors[0].get('data') and shot.get('camera')
            and data.get('block_model') == 'REFERENCE' and data.get('motion_profile') == 'SIMPLIFIED'
            and data.get('people_focus') == 'ALL' and data.get('held_prop_mode') == 'AUTO'
            and data.get('include_blockout', True) and not data.get('preserve_existing_cast')
            and not any(data.get('cast_signature') or ())
            and not any(shot.get(k) for k in ('detail_view', 'held_props', 'vehicle_view',
                                            'hand_detail', 'tabletop', 'string_instrument', 'racket'))
            and 12 <= shot['end']-shot['first'] <= min(900, data['fps']*20))


def _pose(data, shot, scale):
    try:
        raw = observations(shot,shot['actors'][0],(data['width'],data['height']),data['fps'])
        if raw is None or np.shape(raw)!=(shot['end']-shot['first'],17,3):
            return
        p = np.array(raw,dtype=float,copy=True)
    except (KeyError,TypeError,IndexError,ValueError,OSError):
        return
    p[:,:,:2] *= scale
    p[~np.isfinite(p).all(2)] = 0.
    return p


def _dense(coords, valid):
    ids = np.flatnonzero(valid)
    return np.column_stack([np.interp(np.arange(len(coords)), ids, col[ids]) for col in coords.T])


def _center(pts, a, b):
    return (pts[:,a,:2]+pts[:,b,:2])*.5


def _seam(frames):
    """A sharp full-width horizontal discontinuity stays fixed during motion."""
    h = frames[0].shape[0]
    top, end = int(.28*h), int(.72*h)
    edges = []
    for im in frames[::max(1,len(frames)//16)]:
        diff = np.abs(np.diff(im[top:end].astype(np.int16),axis=0)).mean(2)
        edges.append(np.mean(diff > 9.,axis=1))
    edge = np.median(edges,axis=0)
    peak = int(np.argmax(edge))
    if edge[peak] > .59 and edge[peak] > np.median(edge)+.4:
        return top+peak+1


def _crop(data, shot, indices, cancel, scale):
    # Only the inference worker has OpenCV. Loading an already computed shot
    # in Blender must not import the detector or its optional runtime.
    if __package__:
        from .previs_prop_observation import _images
    else:
        from previs_prop_observation import _images
    import cv2
    for i,im in _images(data,shot['first'],indices,cancel):
        if scale != 1.:
            im = cv2.resize(im,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
        yield i,im


def _trouser(data, shot, scale, cancel):
    """Recover a discriminative chroma direction from actually observed thighs."""
    import cv2
    p = _pose(data,shot,scale)
    if p is None:
        return
    ids = np.flatnonzero(np.min(p[:,11:15,2],1)>.5)
    if len(ids) < len(p)*.35:
        return
    samples, ground = [],[]
    for i,img in _crop(data,shot,set(ids[::max(1,len(ids)//12)]),cancel,scale):
        chroma = cv2.cvtColor(img,cv2.COLOR_BGR2YCrCb)[:,:,1:].astype(float)
        h,w = img.shape[:2]
        for side in (0,1):
            a,b = p[i,[11+side,13+side],:2]
            if np.linalg.norm(a-b) < .095*h:
                continue
            x,y = np.rint(a*.57+b*.43).astype(int)
            r = max(2,int(.018*h))
            if r<x<w-r and r<y<h-r:
                samples.append(np.median(chroma[y-r:y+r,x-r:x+r],axis=(0,1)))
        ground.append(np.median(chroma[::4,::4],axis=(0,1)))
    if len(samples)<6:
        return
    base = np.median(ground,axis=0)
    diff = np.median(samples,axis=0)-base
    strength = np.linalg.norm(diff)
    if strength<21 or np.median(np.linalg.norm(samples-base-diff,axis=1))>.48*strength:
        return
    return diff/strength, strength


def _mask(image, model):
    import cv2
    chroma = cv2.cvtColor(image,cv2.COLOR_BGR2YCrCb)[:,:,1:].astype(np.float32)
    direction,strength = model
    projection = chroma@direction.astype(np.float32)
    base = np.median(projection[::5,::5])
    return cv2.morphologyEx((projection>base+max(12.,strength*.43)).astype('uint8'),
                           cv2.MORPH_OPEN, np.ones((3,3),np.uint8))


def _background(frames, center, radius, fps):
    """Forward/backward checked sparse flow outside the primary actor."""
    import cv2
    offsets = [[0.,0.]]
    prev = None
    for i,img in enumerate(frames):
        gray = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
        if prev is not None:
            h,w = gray.shape
            mask = np.full((h,w),255,np.uint8)
            l,r = sorted(center[i-1:i+1])
            mask[:,max(0,int(l-radius)):min(w,int(r+radius))] = 0
            features = cv2.goodFeaturesToTrack(prev,100,.007,max(3.,.018*h),mask=mask)
            delta = [np.nan,np.nan]
            if features is not None and len(features)>=5:
                new,ok,err = cv2.calcOpticalFlowPyrLK(prev,gray,features,None)
                back,rev,_ = cv2.calcOpticalFlowPyrLK(gray,prev,new,None)
                valid = (ok[:,0]>0)&(rev[:,0]>0)&(err[:,0]<22)&(np.linalg.norm((back-features)[:,0],axis=1)<1.5)
                flow = (new-features)[valid,0]
                if len(flow)>=5:
                    shift = np.median(flow,axis=0)
                    keep = np.linalg.norm(flow-shift,axis=1)<max(1.8,h*.011)
                    if keep.sum()>=max(4,len(flow)*.57) and np.linalg.norm(shift)<.09*w:
                        delta = np.median(flow[keep],axis=0)
            offsets.append(delta)
        prev = gray
    offsets = np.asarray(offsets)
    seen = np.isfinite(offsets[:,0])
    if seen.mean()<.44:
        return np.zeros((len(frames),2))
    shift = _dense(offsets,seen)
    view = smooth(np.cumsum(shift,axis=0),fps*.07)
    return view-view[0]


def _stride(p, h, fps):
    """Track two unlabelled legs with continuity in joint position.

    An observation may reverse side labels during a crossing. Solve both
    states over the shot before interpolating holes or smoothing flexion.
    """
    valid = np.min(p[:,11:17,2],axis=1)>.38
    ids = np.flatnonzero(valid)
    if len(ids)<max(len(p)*.52,10):
        return
    obs = p[ids,11:17,:2].reshape(-1,3,2,2)
    root = obs[:,0].mean(1)
    relative = obs-root[:,None,None,:]
    spread = np.ptp(relative[:,2,:,0],axis=1)
    if np.percentile(spread,90)<.245*h or np.ptp(root[:,0])<.147*h:
        return
    # Ambiguous, mobile single-person views only; do not re-solve a wide
    # shot, a planted two-foot stance or a grounded walk with full shoes.
    if np.median(np.max(obs[:,2,:,1],axis=1))<.93*h or np.median(np.min(obs[:,2,:,1],axis=1))<.67*h:
        return
    states = np.stack([relative,relative[:,:,::-1]],axis=1)/h
    cost = np.array([0.,.04])
    prev = []
    for i in range(1,len(ids)):
        dt = min(4,ids[i]-ids[i-1])
        travel = ((states[i-1,:,None]-states[i,None])**2).sum(axis=(2,3,4))/dt
        scores = cost[:,None]+travel+np.array([[0.,.007],[.007,0.]])
        prev.append(np.argmin(scores,axis=0))
        cost = np.min(scores,axis=0)+[0.,.0006]
    path = [int(np.argmin(cost))]
    for pair in prev[::-1]:
        path.append(pair[path[-1]])
    resolved = states[np.arange(len(ids)),path[::-1]]*h
    dense = np.column_stack([np.interp(np.arange(len(p)),ids,col) for col in resolved.reshape(len(ids),12).T])
    padded = np.pad(dense,((1,1),(0,0)),mode='edge')
    median = np.median([padded[i:i+len(dense)] for i in range(3)],axis=0)
    filtered = smooth(median,max(.7,fps*.032))
    pts = filtered.reshape(-1,3,2,2)
    motion = np.diff(pts,axis=1)
    leg = np.arctan2(motion[:,:,:,0],np.maximum(.025*h,motion[:,:,:,1]))
    # An ankle disappearing directly behind the opposite knee can look
    # like a horizontal kick. Preserve a foreshortened shank instead.
    length = np.linalg.norm(motion[:,1],axis=2)
    leg[:,1] *= np.clip((length/h-.065)/.125,.13,1.)
    return leg


def _bars(mask):
    """Estimate the axes in the upper view independently from the face crop."""
    h,w = mask.shape
    import cv2
    _,labels,stats,_ = cv2.connectedComponentsWithStats(mask)
    tall = (stats[:,cv2.CC_STAT_HEIGHT]>.50*h)&(stats[:,cv2.CC_STAT_AREA]>.013*h*w)
    tall[0] = False
    y,x = np.nonzero(tall[labels])
    if len(x)<h*w*.034 or np.ptp(y)<.57*h:
        return
    top = np.percentile(y,5)
    bands = []
    for level in (.08,.49,.89):
        row = top+level*(h-top)
        xx = x[np.abs(y-row)<.072*h]
        if len(xx)<.25*h:
            return
        l,r = np.percentile(xx,(7,93))
        if r-l>.89*w:
            return
        bands.append((l+.045*h,r-.045*h))
    return [top, *np.array(bands).ravel()]


def _reach(p,w,fps):
    """A hand reaching the crop boundary can lose its distal joints first."""
    for side in range(2):
        arm = p[:,[5+side,7+side,9+side]]
        seen = np.min(arm[:,:,2],axis=1)>.48
        ids = np.flatnonzero(seen)
        if len(ids)<3:
            continue
        i = ids[-1]
        if (len(p)-i>fps*.45 or not seen[i-2:i+1].all()
                or min(arm[i,2,0],w-arm[i,2,0])>.24*w):
            continue
        upper,lower = np.diff(arm[i,:,:2],axis=0)
        reach = upper+lower
        if (abs(reach[0])<.22*w or np.sign(reach[0])!=np.sign(arm[i,2,0]-w/2)
                or min(abs(upper[0]),abs(lower[0]))<.08*w
                or reach[0]*(arm[i,2,0]-arm[i-2,2,0])<=0):
            continue
        blend = np.clip((np.arange(len(p))-i+fps*.19)/max(1,fps*.24),0.,1.)
        return dict(side=side,axis=(reach/np.linalg.norm(reach)).round(5).tolist(),
                    influence=(blend*blend*(3-2*blend)).round(5).tolist())


def _split(data, shot, frames, p, seam, scale, cancel):
    fps = data['fps']
    h,w = frames[0].shape[:2]
    reliable = (p[:,0,2]>.45)&(p[:,0,1]>seam)
    if (reliable.mean()<.42 or (np.max(p[:,13:17,2],axis=1)>.41).mean()>.12
            or np.median(p[reliable,0,1])<seam+.05*h):
        return
    for neighbor in data.get('shots') or ():
        if (not isinstance(neighbor,dict) or not neighbor.get('camera')
                or not all(type(neighbor.get(k)) is int for k in ('first','end'))
                or (neighbor['end']!=shot['first'] and neighbor['first']!=shot['end'])):
            continue
        if len(neighbor.get('actors') or ())!=1 or neighbor.get('detail_view') or not neighbor['actors'][0].get('data'):
            continue
        model = _trouser(data,neighbor,scale,cancel)
        if not model:
            continue
        values = [_bars(_mask(img[:seam],model)) for img in frames]
        detected = np.array([v is not None for v in values])
        if detected.mean()<.72:
            continue
        traces = smooth(_dense(np.array([v or [0.]*7 for v in values]),detected),fps*.052)
        bars = traces[:,1:].reshape(-1,3,2)
        if np.ptp(bars[:,2].mean(axis=1))<.1*w or np.ptp(bars[:,2,1]-bars[:,2,0])<.1*w:
            continue
        legs = np.arctan2(np.diff(bars,axis=1),(.41*(seam-traces[:,0]))[:,None,None])
        legs = legs[:,:,::-1]
        nose = smooth(_dense(p[:,0,:2],reliable),fps*.075)
        shoulder = (np.min(p[:,5:7,2],axis=1)>.45)
        if shoulder.sum()>=4:
            nose[:,0] = smooth(_dense(_center(p,5,6),shoulder),fps*.075)[:,0]
        view = _background([im[:seam] for im in frames],bars[:,0].mean(axis=1),.235*w,fps)
        return dict(mode='split',reach=_reach(p,w,fps),seam=seam/h,legs=legs.round(5).tolist(),
                    upper=np.column_stack([bars[:,0].mean(axis=1)/w,traces[:,0]/h]).round(5).tolist(),
                    center=(nose/[w,h]).round(5).tolist(),background=(view/[w,h]).round(5).tolist(),
                    events=[int(np.argmax(np.ptp(bars[:,2],axis=1))),int(np.argmin(np.ptp(bars[:,2],axis=1)))])


def _tail(frames, p, stop, model, fps):
    """Require a moving torso with head and lower-clothing witnesses to the end."""
    import cv2
    h,w = frames[0].shape[:2]
    valid = (np.min(p[:,11:13,2],axis=1)>.48)&(p[:,0,2]>.48)
    if valid.sum()<.44*len(p) or not valid[max(0,stop-4):stop].any():
        return
    root = _dense(_center(p,11,12),valid)
    nose = _dense(p[:,0,:2],valid)
    span = np.median((root-nose)[valid,1])
    if span<.27*h:
        return
    first = max(0,stop-max(5,round(fps*.28)))
    pos = root[first].copy()
    head = nose[first].copy()
    centers = []
    for i,img in enumerate(frames[first:],first):
        mask = _mask(img,model)
        n,_,stats,centroid = cv2.connectedComponentsWithStats(mask)
        candidates = []
        for k in range(1,n):
            x,y,ww,hh,area = stats[k]
            if area<.011*h*w or hh<.115*h or min(ww,hh)<5:
                continue
            mark = np.array([centroid[k,0],y])
            if np.linalg.norm(mark-pos)>.35*span:
                continue
            candidates.append(mark)
        if not candidates:
            # At a fade the garment can desaturate shortly before the head.
            if not centers or len(frames)-i>round(.075*fps):
                return
        else:
            pos = min(candidates,key=lambda x:np.linalg.norm(x-pos))
        # A second cue must keep following the upper body. Flat background
        # colour by itself cannot bridge a missing person or a true exit.
        x,y = pos
        l,r = max(0,int(x-.43*span)),min(w,int(x+.43*span))
        u,v = max(0,int(y-1.36*span)),min(h,int(y-.29*span))
        if r-l<.32*span or v-u<.26*span:
            return
        crop = cv2.cvtColor(img[u:v,l:r],cv2.COLOR_BGR2GRAY)
        t = np.percentile(crop,68)-32
        pixels = np.argwhere(crop<t)
        if len(pixels)<.018*span*span:
            return
        mid = np.median(pixels,axis=0)[::-1]+[l,u]
        if centers and np.linalg.norm(mid-head)>.26*span:
            return
        head = mid
        centers.append(np.r_[pos,mid])
    centers = smooth(np.array(centers),fps*.05)
    visible = centers[:stop-first]
    if np.median(np.abs(visible[:,0]-root[first:stop,0]))>.2*span:
        return
    if np.ptp(centers[stop-first:,0])<.035*w or np.ptp(centers[stop-first:,2])<.03*w:
        return
    # The two independent signals must share horizontal displacement.
    if np.corrcoef(centers[:,0],centers[:,2])[0,1] < .52:
        return
    delta = centers[stop-first:]-centers[stop-first-1]
    root[stop:] = root[stop-1]+.72*delta[:,:2]+.28*delta[:,2:]
    correction = np.zeros((len(p),2))
    correction[stop:] = (delta[:,2:]-delta[:,:2])/span
    return smooth(root,fps*.049), smooth(correction,fps*.059)


def _cropped_legs(p,stop,h,fps):
    """If both feet are cropped, use observed thighs, never invented foot lifts."""
    seen = (np.min(p[:,11:15,2],axis=1)>.45)&(np.max(p[:,13:15,1],axis=1)>.85*h)
    if seen[:stop].mean()<.58 or (np.min(p[:stop,15:17,2],axis=1)>.42).mean()>.3:
        return
    thigh = p[:,13:15,:2]-p[:,11:13,:2]
    angles = np.arctan2(thigh[:,:,0],np.maximum(thigh[:,:,1],h*.13))
    dense = smooth(_dense(angles,seen),fps*.068)
    return np.stack((dense,.39*dense),axis=1).round(5).tolist()


def prepare(data,shot,info,cancel):
    if not _eligible(data,shot):
        return False
    fps = data['fps']
    scale = min(1.,384/max(data['width'],data['height']))
    p = _pose(data,shot,scale)
    if p is None:
        return False
    n = len(p)
    row = shot['stage_roles']['actors'][0]
    first = shot['first']+1
    stop = row.get('last',0)-first+1
    valid = np.min(p[:,11:13,2],axis=1)>.4
    if stop<.5*n or not (p[:,0,2]>.4).any():
        return False
    normal = row.get('first')==first and stop==n and valid.mean()>.68
    missing = row.get('first')==first and max(4,fps*.11)<=n-stop<=fps*.95
    panels = np.mean((p[:,0,1]>.38*scale*data['height']) & (p[:,0,2]>.42))>.42
    if not (normal or missing or panels):
        return False
    stride = _stride(p,data['height']*scale,fps) if normal else None
    if stride is None and not (missing or panels):
        return False
    frames = [img for _,img in _crop(data,shot,set(range(n)),cancel,scale)]
    if len(frames)!=n:
        return False
    h,w = frames[0].shape[:2]
    if min(w,h)<90:
        return False
    plan = None
    seam = _seam(frames) if panels else None
    if seam:
        plan = _split(data,shot,frames,p,seam,scale,cancel)
    elif stride is not None:
        root = smooth(_dense(_center(p,11,12),valid),fps*.045)
        view = _background(frames,root[:,0],.189*h,fps)
        if np.ptp(view[:,0])>=.061*w:
            plan = dict(mode='stride',center=(root/[w,h]).round(5).tolist(),
                        legs=stride.round(5).tolist(),background=(view/[w,h]).round(5).tolist(),
                        events=[int(np.argmax(np.abs(stride[:,1,k]))) for k in (0,1)])
    elif missing:
        model = _trouser(data,shot,scale,cancel)
        if model:
            track = _tail(frames,p,stop,model,fps)
            if track is not None:
                root,tilt = track
                view = _background(frames,root[:,0],.23*h,fps)
                plan = dict(mode='reacquire',legs=_cropped_legs(p,stop,h,fps),center=(root/[w,h]).round(5).tolist(),
                            lean=tilt.round(5).tolist(),background=(view/[w,h]).round(5).tolist(),
                            events=[stop-1,stop,(stop+n)//2,n-1],lost_from=first+stop)
    if not plan:
        return False
    events = plan.pop('events')
    shot['track_continuity'] = dict(plan,actor=str(row['actor']),
                                    review_frames=sorted({first+i for i in events}))
    return True


def install(scene,shot,actors,cam,w,h,fps):
    from . import previs_track_continuity_scene
    return previs_track_continuity_scene.install(scene,shot,actors,cam,w,h,fps)

