"""Conservative cropped-side exit refinement. No driver or scene changes."""
import math

import cv2
import numpy as np


def locate(image,edge):
    # Search for compact, dark rectangular exterior hardware near the leading contour.
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    h,w=gray.shape;top=round(.16*h);bottom=round(.68*h);left=max(0,round(edge-.045*w))
    if w-left<.07*w:return []
    roi=gray[top:bottom,left:]
    lo,hi=np.percentile(roi,[12,82])
    if hi-lo<55:return []
    threshold=lo+.28*(hi-lo)
    dark=(roi<threshold).astype('uint8')
    dark=cv2.morphologyEx(dark,cv2.MORPH_OPEN,np.ones((4,5),np.uint8))
    first=np.where(dark.any(1),dark.argmax(1)+left,w)
    pts=[]
    def span(column,y):
        line=gray[:,column]<threshold
        if not line[y]:return 0,0
        y0=np.flatnonzero(~line[:y]);y1=np.flatnonzero(~line[y:])
        return (int(y0[-1]+1) if len(y0)else 0,int(y1[0]+y) if len(y1)else h)
    for t in range(1,len(first)-1,max(2,h//60)):
        x=first[t];y=t+top
        if x<=left+5 or x>min(w-.054*w,edge+.20*w):continue
        a,b=span(x+round(.03*w),y);height=b-a
        if not .045*h < height < .29*h:continue
        if a<=top or b>bottom:continue
        y=(a+b)//2
        middle=first[max(0,y-top-height//4):min(len(first),y-top+height//4)]
        x=int(np.median(middle))
        if x<=left+4 or x+height*.9>w-1 or np.ptp(middle)>.12*height:continue
        columns=[x+round(height*z) for z in (.3,.56,.82)]
        values=np.array([span(u,y)for u in columns])
        if np.ptp(values,axis=0).max()>.16*height:continue
        a,b=np.median(values,axis=0).astype(int);height=b-a
        if not .045*h < height < .29*h or not a>.12*h or b>.79*h:continue
        pad=max(3,round(.14*height));x0=x+round(.22*height);x1=x+round(.78*height)
        if x1>=w or x-pad<0:continue
        sample=gray[a+pad:b-pad,x0:x1]
        contrast=np.array([gray[a-pad:a,x0:x1].mean(),gray[b:b+pad,x0:x1].mean(),gray[a+pad:b-pad,x-pad:x].mean()])-sample.mean()
        if min(contrast)<24 or np.std(sample)>32:continue
        score=float(min(contrast)+.4*height)
        if not any(abs(u[1]-x)<8 and abs(u[2]-y)<8 for u in pts):pts.append([round(score,1),int(x),int(y),int(height)])
    return sorted(pts,reverse=True)


def background(a,b,edge):
    h,w=a.shape
    # Exclude the tracked foreground vehicle before measuring independent scale.
    mask=np.zeros_like(a);mask[:,:int(edge-.03*w)]=255
    pts=cv2.goodFeaturesToTrack(a,maxCorners=280,qualityLevel=.012,minDistance=max(4,w*.012),mask=mask)
    if pts is None or len(pts)<20:return
    def track(a,b,p):
        q,st,err=cv2.calcOpticalFlowPyrLK(a,b,p,None,winSize=(21,21),maxLevel=3)
        if q is None or st is None or err is None:
            return None, None
        return q,st.ravel().astype(bool)&(err.ravel()<16)
    q,ok=track(a,b,pts)
    if q is None:return
    r,g=track(b,a,q)
    if r is None:return
    valid=ok&g&(np.linalg.norm(r[:,0]-pts[:,0],axis=1)<1.5)&(q[:,0,0]<edge)
    if valid.sum()<15:return
    M,inside=cv2.estimateAffinePartial2D(pts[valid],q[valid],ransacReprojThreshold=.005*w)
    if M is None or inside is None or not inside.any():return
    active=pts[valid][inside.ravel().astype(bool)][:,0]
    return (len(active),np.ptp(active,axis=0)/[w,h],np.linalg.norm(M[:,:2],axis=0)[0],np.linalg.norm(M[:,2])/w,M)


def tail_match(before,after,box):
    h,w=before.shape[:2]
    x0=max(0,int(box[0]));x1=min(w,round(box[2]))
    if not 0.025*w < x1-x0 < .105*w or x1<w*.985:return
    reach=max(12,round((w-x0)*.3));pad=round(.085*h)
    top=max(2*pad,int(box[1]) + round(.07*h));low=min(h,int(box[3]))
    if low-top < .085*h:return
    img=before[top-pad:low, x0:w]
    target=after[top:low,w-reach:w]
    if target.size == 0 or img.shape[1]<reach:return
    if np.std(cv2.cvtColor(target,cv2.COLOR_BGR2GRAY))<18.:return
    scores=cv2.matchTemplate(img,target,cv2.TM_CCOEFF_NORMED)
    score=cv2.minMaxLoc(scores)[1];xx,yy=cv2.minMaxLoc(scores)[3]
    sx=(w-reach)-(x0+xx);sy=pad-yy
    matched=img[yy:yy+low-top,xx:xx+reach]
    error=np.mean(abs(matched.astype(float)-target))
    return dict(sx=sx,sy=sy,score=score,error=error,same=np.mean(abs(before[top:low,w-reach:w].astype(float)-target)),sd=np.std(cv2.cvtColor(target,cv2.COLOR_BGR2GRAY)))


def observe(video, measured, size, fps, side, held):
    """Use native exposures. Canonicalize only the search area to a right-side crop."""
    w, h = size
    first = int(measured[0]['frame'])
    last = int(measured[-1]['frame'])
    ticks = np.arange(first, last + 1)
    contour = np.array([r['box'][0] if side < 0 else w - r['box'][2] for r in measured])
    edge = np.interp(ticks, [r['frame'] for r in measured], contour)
    if first != 0 or min(size) < 240 or len(ticks) > fps * 4 or edge[0] < .36*w:
        return
    cap = cv2.VideoCapture(str(video))
    mirrors, duplicate = [], set()
    last_flat = first_gray = last_gray = None
    tail = []
    try:
        for i in range(last + 3):
            ok, image = cap.read()
            if not ok or image.shape[:2] != (h, w):
                return
            if side > 0:
                image = cv2.flip(image, 1)
            if i >= last:
                tail.append(image)
            if i > last:
                continue
            flat = cv2.resize(image, (160, 90), interpolation=cv2.INTER_AREA)
            if last_flat is not None and cv2.absdiff(flat, last_flat).mean() < .55:
                duplicate.add(i)
            last_flat = flat
            found = locate(image, edge[i])
            mirrors.append(found)
            if found and side > 0:
                found[0][1] = w-1-found[0][1]
            if not found or i in held or i in duplicate:
                continue
            last_gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            if i == first:
                first_gray = last_gray
    finally:
        cap.release()
    if first_gray is None:
        return
    trace = np.array([[i, *row[0][1:]] for i, row in enumerate(mirrors)
                      if row and i not in duplicate and i not in held])
    if len(trace) < max(9, .42*fps) or np.diff(trace[:, 0]).max() > max(3, .12*fps):
        return
    t, x, y, scale = trace.T
    x = -side*x
    growth = np.median(scale[-3:])/np.median(scale[:3])
    if (growth < 1.5 or x[-1]-x[0] < .10*w or np.diff(x).min() < -.009*w
            or np.abs(np.diff(y)).max() > .06*h or np.abs(np.diff(np.log(scale))).max() > .26
            or np.corrcoef(t, x)[0, 1] < .91 or np.corrcoef(t, scale)[0, 1] < .91):
        return
    bg = background(first_gray, last_gray, edge[0])
    if not bg:
        return
    support, span, zoom, travel, _ = bg
    if support < 15 or np.any(span < [.22, .18]) or abs(zoom-1) > .09 or travel > .08:
        return
    box = list(measured[-1]['box'])
    if side > 0:
        box[0], box[2] = w-box[2], w-box[0]
    match = tail_match(tail[0], tail[1], box)
    if (not match or match['score'] < .92 or match['sx'] < .006*w
            or match['error'] > min(12., .70*match['same'])):
        return
    last_edge = box[0]+match['sx']
    if not .01*w < w-last_edge < .06*w:
        return
    # Require actual disappearance in the same strip on the next exposure.
    strip = tail[2][int(box[1]):int(box[3]), int(last_edge):]
    if cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY).std() > min(18., match['sd']*.5):
        return
    report = dict(mirror_frames=len(trace), mirror_growth=round(float(growth), 3),
                  background_scale=round(float(zoom), 3), background_points=support,
                  tail_score=round(float(match['score']), 3), duplicate_frames=sorted(duplicate))
    return mirrors, duplicate, last_edge if side < 0 else w-last_edge, report


def solve(measured, mirrors, first, end, body, cameras, lenses, parts, side, z, fps, size, held, duplicate=(), tail_x=None):
    from scipy.optimize import least_squares
    w,h=size
    times=np.arange(first,end+1,dtype=int)
    n=len(times)
    lens=lenses[times];cam=cameras[times]
    hardware=np.array([[i-first,*row[0][1:]]for i,row in enumerate(mirrors) if row and first<=i<=end and i not in held],float)
    hardware=hardware[~np.isin(hardware[:,0]+first,list(duplicate))]
    ht=hardware[:,0].astype(int)
    seen=[m for m in measured if first<=m['frame']<=end and m['frame'] not in held and m['frame'] not in duplicate]
    t=np.array([r['frame']-first for r in seen],int)
    edge=np.array([m['box'][0] if side<0 else m['box'][2] for m in seen])
    wheel=np.array([[r['frame']-first,*r['stripe']] for r in seen if r['stripe'] is not None])
    stripe_distance=np.array([abs(m['stripe'][0]-m['box'][0 if side<0 else 2])for m in seen if m['stripe'] is not None])
    wheel=wheel[stripe_distance < max(.115*w,np.median(stripe_distance)*2.1)]
    if len(wheel)<3: return
    wt=wheel[:,0].astype(int)
    wide,lon,height=body['size']
    mirrorsize=np.array([.103*wide,.044*lon,.098*height])
    center=np.array([side*.542*wide,.21*lon,(.305 if body.get('vehicle_livery')=='police' else .18)*height])
    mirror=center+(np.indices((2,2,2)).reshape(3,-1).T-.5)*mirrorsize
    tire=min((part for part in parts if len(part)>15 and part[:,1].mean()>0),key=lambda a:-side*a[:,0].mean())
    nose=parts[0].copy()
    if body.get('vehicle_livery')=='police':
        # Match the actual lower-body width in previs_pickup_surface.apply().
        nose[:,0]*=.94
    points=np.vstack([mirror,nose,tire]);seam=8+len(nose)
    knots=np.linspace(0,n-1,5)
    def project(P):
        # path speed sampled at equidistant knots and integrated on the road plane
        rates=np.interp(np.arange(n-1)+.5,knots,P[3:8])/fps
        if len(duplicate):
            rates*=~np.isin(times[1:],list(duplicate))
            rates*=(n-1)/max(1,np.count_nonzero(rates))
        curv=np.interp(np.arange(n-1)+.5,np.linspace(0,n-1,4),P[8:])
        angle=P[2]+np.r_[0.,np.cumsum(rates*curv)]
        ux,uy=np.cos(angle),np.sin(angle);forward=np.c_[-uy,ux]
        mid=.5*(angle[1:]+angle[:-1]);direction=np.c_[-np.sin(mid),np.cos(mid)]
        dx=-np.cumsum(direction*rates[:,None],axis=0)
        centers=np.c_[P[:2]+np.vstack([np.zeros(2),dx])+tire[:,1].mean()*(forward-forward[0]),np.full(n,z)]
        rot=np.zeros((n,3,3));rot[:,0,0]=rot[:,1,1]=ux;rot[:,0,1]=uy;rot[:,1,0]=-uy;rot[:,2,2]=1
        pts=points@rot+centers[:,None]
        rel=(pts-cam[:,None,:3,3])@cam[:,:3,:3]
        uv=rel[:,:,:2]*[1,-1]/np.maximum(-rel[:,:,2,None],.05)*lens[:,None,[0,1],[0,1]]+lens[:,None,:2,2]
        return centers,rel,uv,angle
    def bounds(uv):
        lo=np.min(uv[:,:8],axis=1);hi=np.max(uv[:,:8],axis=1)
        def near(x):return (np.max if side>0 else np.min)(x,axis=1)
        front=near(uv[:,8:seam,0]);fringe=near(uv[:,:8,0])
        x=uv[:,seam:,0];y=uv[:,seam:,1]
        valid=np.where(y<h,x,-side*1.e5)
        tire_edge=near(valid)
        bound=near(np.c_[front,tire_edge,fringe])
        return fringe,(lo[:,1]+hi[:,1])*.5,hi[:,1]-lo[:,1],bound,x,y
    def error(P):
        centers,rel,uv,angle=project(P)
        x,y,H,bound,xx,yy=bounds(uv)
        # tire centroid below the belt and fixed front corners have independent support
        wheel_center=.5*(xx[wt].min(1)+xx[wt].max(1))
        # Last measured hood top remains an independent height check after the wheels disappear.
        hood=np.array([[m['frame']-first,m['box'][1]]for m in seen if m['stripe'] is None],float).reshape(-1,2)
        hticks=hood[:,0].astype(int)
        near=uv[hticks,8:seam];top=near[:,:,1].min(1)
        return np.r_[(x[ht]-hardware[:,1])/(.014*w),(y[ht]-hardware[:,2])/(.08*h),
            np.log(np.maximum(H[ht],1)/hardware[:,3])/.16,(top-hood[:,1])/(.14*h),
            (bound[t]-edge)/(.017*w),(wheel_center-wheel[:,1])/(.033*w),
            np.diff(P[3:8])/.65,np.diff(P[3:8],n=2)/.40,P[8:]/.1,np.diff(P[8:])/.055,np.maximum(.48+rel[ht,:8,2].max(1),0.)/.016,
            (bound[-1]-tail_x)/(.006*w)]
    best=None
    ref=hardware[0];depth=lens[0,0,0]*mirrorsize[2]/ref[3]
    for yaw in [.03,.18,.35,-.10]:
        theta=math.atan2(cam[0,0,2],-cam[0,1,2])-side*yaw
        rot=np.array([[math.cos(theta),-math.sin(theta)],[math.sin(theta),math.cos(theta)]])
        aim=np.array([(ref[1]-lens[0,0,2])/lens[0,0,0],(lens[0,1,2]-ref[2])/lens[0,1,1],-1.])
        xy=(cam[0,:3,3]+depth*(cam[0,:3,:3]@aim))[:2]-rot@center[:2]
        speed=depth*(1.-ref[3]/hardware[-1,3])*fps/max(1,ht[-1])
        start=np.r_[xy,theta,np.full(5,speed),np.zeros(4)]
        result=least_squares(error,start,bounds=(np.r_[xy-2,theta-.4,np.zeros(5),np.full(4,-.16)],np.r_[xy+2,theta+.4,np.full(5,8.),np.full(4,.16)]),
                loss='soft_l1',f_scale=1.,max_nfev=120)
        if best is None or result.cost<best.cost:best=result
    if not best.success: return
    P=best.x;centers,rel,uv,angle=project(P)
    return P,centers,bounds(uv),best.cost,angle


def refine(body, profile, measured, cameras, lenses, size, fps, held, parts, video, side, mask, silhouette, overlap, prior_iou):
    """Offer a stricter second solution only when the accepted baseline reverses direction."""
    if (body.get('set_part', {}).get('id') != 'vehicle.pickup'
            or profile.get('near_end') != 'side' or profile.get('door') in ('opening','closing','open')
            or profile.get('nose_side') != ('left' if side < 0 else 'right')
            or body.get('sample_vehicle_headings') or len(held) < 2):
        return
    first, end = body['sample_range']
    if first != 0 or end != measured[-1]['frame']+1 or end+1 >= len(cameras) or fps < 5:
        return
    width, height = size
    yaw = body['rotation'][2]
    old = np.asarray([p for _,p in body['sample_vehicle_locations']])
    movement = np.diff(old[:, :2], axis=0) @ [-math.sin(yaw), math.cos(yaw)]
    if min(movement.clip(min=0).sum(), -movement.clip(max=0).sum()) < .08*body['size'][1]:
        return
    evidence = observe(video, measured, size, fps, side, held)
    if not evidence:
        return
    mirrors, duplicate, tail_x, report = evidence
    if any(not mirrors[i] or i in duplicate for i in held):
        return
    # pickup_trim positions are the mesh's own anchors. Livery is never used as motion evidence.
    anchor = dict(body, vehicle_livery=body.get('vehicle_livery') or profile.get('livery'))
    z = float(body['location'][2])
    path = solve(measured, mirrors, first, end, anchor, cameras, lenses, parts, side,
                 z, fps, size, held, duplicate, tail_x)
    if path is None:
        return
    P, centers, metrics, cost, angles = path
    mx, my, mh, edge = metrics[:4]
    if (not np.isfinite(centers).all() or np.ptp(angles) > .38 or np.max(np.abs(np.diff(angles))) > .036
            or np.min(P[3:8]) < .12 or np.max(P[3:8]) > 5. or abs(tail_x-edge[-1]) > .013*width
            or np.min(-side*np.diff(edge)) < -.024*width):
        return
    # Recover the signed near-side check from the complete projected path, even when
    # a rear corner is behind the camera. The model's front must point into the image.
    forward = np.c_[-np.sin(angles), np.cos(angles)]
    right = np.c_[np.cos(angles), np.sin(angles)]
    offset = centers[:,:2] - cameras[:end+1, :2,3]
    if np.min(-side*(offset*right).sum(axis=1)) < body['size'][0]*.50:
        return
    axle = centers[:, :2]-forward*max(part[:,1].mean() for part in parts if len(part)>15)
    route = np.diff(axle, axis=0)
    mid = .5*(angles[1:]+angles[:-1])
    if (np.max((route*np.c_[-np.sin(mid),np.cos(mid)]).sum(axis=1)) > 1.e-6
            or np.abs((route*np.c_[np.cos(mid),np.sin(mid)]).sum(axis=1)).max() > .001):
        return
    shape = (90, max(32, round(90*width/height)))
    scores = []
    for m in measured:
        i = m['frame']
        if i not in held:
            continue
        x, y, h = mirrors[i][0][1:]
        if abs(x-mx[i]) > .023*width or abs(my[i]-y) > .075*height or abs(mh[i]/h-1) > .24:
            return
        guess = silhouette(parts, centers[i], angles[i], cameras[i], lenses[i], size, shape)
        scores.append(overlap(mask(m['outline'], size, shape), guess))
    if len(scores) != len(held) or min(scores) < .48 or np.median(scores) < prior_iou-.04:
        return
    report.update(last_visible=end, heldout_iou=round(float(np.median(scores)),3),
                  motion_evidence='exterior_mirror_scale_background_and_clipped_edge',
                  rear_axle_travel=round(float(np.linalg.norm(route,axis=1).sum()),3))
    refined = dict(body, rotation=[0., 0., float(angles[0])], location=centers[0].tolist(),
                   sample_vehicle_locations=[[i, c.tolist()] for i, c in enumerate(centers)],
                   sample_vehicle_headings=[[i, float(a)] for i, a in enumerate(angles)],
                   sample_range=[first, end+1])
    return refined, report
