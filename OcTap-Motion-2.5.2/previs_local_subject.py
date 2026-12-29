"""Local held-object observations independent of a stationary support plane."""
import numpy as np


def _candidates(im, hand, size, detector):
    import cv2
    h,w = im.shape[:2]
    unit = min(w,h)
    lab = cv2.cvtColor(im,cv2.COLOR_BGR2Lab)
    lines = []
    for channel in (cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),lab[:,:,1],lab[:,:,2]):
        detected = detector.detect(channel)[0]
        if detected is not None:
            lines.extend(detected[:,0])
    if len(lines)<2:
        return []
    p,q = np.asarray(lines,float).reshape(-1,2,2).transpose(1,0,2)
    length = np.linalg.norm(q-p,axis=1)
    ids = np.argsort(-length)
    ids = ids[length[ids]>max(.086*unit,.15*size)][:50]
    if len(ids)<2:
        return []
    p,q = p[ids],q[ids]
    u = (q-p)/length[ids,None]
    a,b = np.where(np.triu(abs(u@u.T)>.996,1))
    if not len(a):
        return []
    # Use a length-weighted common tangent and signed perpendicular offsets.
    t = (q[a]-p[a])+(q[b]-p[b])*np.sign((u[a]*u[b]).sum(1))[:,None]
    t /= np.linalg.norm(t,axis=1)[:,None]
    v = np.column_stack((-t[:,1],t[:,0]))
    edges = np.stack((p[a],q[a],p[b],q[b]),axis=1)
    x = (edges*t[:,None]).sum(2).reshape(-1,2,2)
    y = (edges*v[:,None]).sum(2).reshape(-1,2,2).mean(2)
    width = abs(y[:,0]-y[:,1])
    mid = y.mean(1)
    start,end = x.min(2).max(1),x.max(2).min(1)
    lo,hi = x.min((1,2)),x.max((1,2))
    along,across = t@hand,v@hand-mid
    gap = np.maximum(np.maximum(lo-along,along-hi),0)
    valid = np.where((width>3)&(width<.31*size)&(end-start>-.055*unit)&
                     (hi-lo>np.maximum(2.8*width,.235*unit))&
                     (np.hypot(gap,across)<.68*size)&(abs(across)<.6*size))[0]
    if not len(valid):
        return []
    t,v,mid,width,lo,hi,start,end,along,across = (x[valid] for x in
        (t,v,mid,width,lo,hi,start,end,along,across))
    # Require a distinct interior strip between the measured contours.
    x = np.linspace(lo,hi,19).T
    offsets = np.array([-.74,-.28,0,.28,.74])
    y = mid[:,None]+width[:,None]*offsets
    points = x[:,:,None,None]*t[:,None,None]+y[:,None,:,None]*v[:,None,None]
    samples = cv2.remap(lab,points.reshape(-1,5,2).astype(np.float32),None,
                        cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).reshape(-1,19,5,3).astype(float)
    center = samples[:,:,1:4].mean(2)
    outside = samples[:,:,[0,4]]
    contrast = np.linalg.norm(center[:,:,None]-outside,axis=3).min(2)
    noise = np.linalg.norm(samples[:,:,1:4]-center[:,:,None],axis=3).mean(2)
    match = np.mean(np.clip((contrast-.65*noise-8)/42,0,1),axis=1)
    # Direction runs from the grasp towards the exposed end, regardless of rotation.
    far = np.where(abs(lo-along)>abs(hi-along),lo,hi)
    near = np.where(far==lo,hi,lo)
    direction = np.sign(far-near)
    dist = abs(far-along)
    proximal = (along-near)*direction
    # Prefer the contour ending at the grasp over a background seam spanning the view.
    support = np.maximum(0,end-start)*.4+hi-lo
    merit = support*(.15+match)/(unit+gap[valid]*3+np.maximum(0,proximal-.3*size)*9)
    valid = np.where((match>.28)&(dist>.235*unit)&(merit>.15))[0]
    if not len(valid):
        return []
    i = valid[np.argmax(merit[valid])]
    projected = hand-across[i]*v[i]
    return [*projected, *(t[i]*direction[i]), width[i], dist[i], proximal[i]]


def possible(rows):
    # Never replace a visible face, a walking body or a second performer.
    if len(rows)!=1 or len(rows[0])<4:
        return False
    ok = rows[0][:,:,2]>.38
    return (max((ok[:,j]&ok[:,j-2]).mean() for j in (9,10))>.55 and
            (ok[:,:5].sum(1)>=3).mean()<.12 and ok[:,5:7].all(1).mean()<.20 and
            (ok[:,13:17].sum(1)>=2).mean()<.25)


def _associate(row, hits, count, wh, orig):
    # Keep a consistent side for the duration, not the largest detection in each frame.
    by_side = [{},{}]
    unit = min(wh)
    for f,uv in hits:
        p = np.asarray(uv,float)*wh
        size = np.ptp(p,axis=0).max()
        if not .22*unit<size<1.1*unit:
            continue
        q = row[min(len(row)-1,round(f*len(row)/count))]
        for side,j in enumerate((9,10)):
            if q[j,2]<.38 or q[j-2,2]<.26:
                continue
            wrist,elbow = q[[j,j-2],:2]*wh/orig
            center = p.mean(0)
            if (np.linalg.norm(wrist-center)>.80*size or np.linalg.norm(wrist-elbow)<.12*unit):
                continue
            cost = np.linalg.norm(wrist-p[0])/size
            if cost<.70 and cost<by_side[side].get(f,[1.])[0]:
                by_side[side][f] = cost,center,size,wrist,elbow
    return max(by_side,key=len)


def _median(x,radius):
    padded = np.pad(x,((radius,radius),(0,0)),mode='edge')
    return np.median(np.stack([padded[i:i+len(x)] for i in range(2*radius+1)]),axis=0)


def observe(frames,rows,hits,orig,fps,cancel):
    if not possible(rows):
        return []
    import cv2
    try:
        from .previs_insert_motion import _smooth
    except ImportError:
        from previs_insert_motion import _smooth
    n = len(frames)
    h,w = frames[0].shape[:2]
    unit = min(w,h)
    stride = max(1,round(fps/15))
    side = _associate(rows[0],hits,n,np.array([w,h]),np.array(orig))
    if len(side)<max(5,.65*n/stride):
        return []
    detector = cv2.createLineSegmentDetector(cv2.LSD_REFINE_NONE)
    measured = []
    for f,(_,center,size,wrist,elbow) in sorted(side.items()):
        cancel()
        c = _candidates(frames[f],center,size,detector)
        if c:
            measured.append([f,*c,*center,size,*wrist,*elbow])
    if len(measured)<max(5,.55*n/stride):
        return []
    # Reject isolated edges and do not fill long gaps across disjoint objects.
    a = np.array(measured)
    mid = _median(a,2)
    a = a[(np.linalg.norm(mid[:,3:5]-a[:,3:5],axis=1)<.20)&
          (np.linalg.norm(mid[:,1:3]-a[:,1:3],axis=1)<.14*unit)]
    if len(a)<max(5,.50*n/stride):
        return []
    if np.diff(np.r_[0,a[:,0],n-1]).max()>max(3,.4*fps):
        return []
    b = _median(a,2)
    axis = b[:,3:5]
    grip = b[:,1:3]
    hand = b[:,8:10]
    # A fixed rim underneath a moving hand also gives a projected point.
    # Check transverse motion, which cannot be supplied by that projection.
    normal = np.column_stack((-axis[:,1],axis[:,0]))
    step = min(len(b)//2,max(2,round(.45*fps/stride)))
    delta = grip[step:]-grip[:-step]
    actual = (delta*normal[:-step]).sum(1)
    expected = ((hand[step:]-hand[:-step])*normal[:-step]).sum(1)
    moving = abs(actual)>.025*unit
    if (moving.mean()<.14 or np.mean((actual*expected>0)[moving])<.68 or
            np.median(abs(actual-expected)[moving])>.08*unit):
        return []
    # Width is a scale observation. Dampen changes in the detected specular edges.
    b[:,[5,10]] = _median(b[:,[5,10]],max(2,round(.35*fps/stride)))
    samples = np.array([np.interp(np.arange(n),a[:,0],col) for col in b[:,1:].T]).T
    for _ in range(max(1,round(fps*.10))):
        samples = _smooth(samples)
    grip = samples[:,:2]
    axis = samples[:,2:4]
    axis /= np.maximum(.001,np.linalg.norm(axis,axis=1))[:,None]
    diameter = samples[:,4]
    reach = samples[:,5]
    size = samples[:,9]
    wrist,elbow = samples[:,10:12],samples[:,12:14]
    tail = np.maximum(0,samples[:,6])
    start = grip-axis*tail[:,None]
    end = grip+axis*reach[:,None]
    arm = .35*wrist+.65*elbow
    if np.any(np.linalg.norm(arm-grip,axis=1)<.06*unit):
        return []
    return [dict(kind='block',start=0,points=np.column_stack((arm,grip,.50*size)).round(2).tolist()),
            dict(kind='shaft',start=0,points=np.column_stack((start,end,diameter)).round(2).tolist())]

