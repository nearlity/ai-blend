"""Source-image observations for close-ups of hand contact and cropped forearms."""
from pathlib import Path

import numpy as np


def _largest(mask):
    import cv2
    contours, _ = cv2.findContours(mask.astype('uint8'), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return np.zeros_like(mask)
    contour = max(contours, key=cv2.contourArea)
    return cv2.drawContours(np.zeros(mask.shape, 'uint8'), [contour], -1, 1, -1).astype(bool)


def _layers(image, depth):
    """Separate a projecting branch against a backlit opening and two distinct support surfaces."""
    import cv2
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    valid = np.isfinite(depth) & (depth > 0)
    if valid.mean() < .92:
        return None
    near, middle, far = np.percentile(depth[valid], [22,70,92])
    if far < 1.13*middle or middle < 1.06*near:
        return None
    window = valid & (depth > (middle+far)/2) & (gray > 85)
    if not .055 < window.mean() < .48:
        return None
    hull = cv2.convexHull(np.argwhere(window)[:, ::-1].astype('int32'))
    opening = cv2.fillConvexPoly(np.zeros(depth.shape,'uint8'), hull, 1).astype(bool)
    foreground = valid & (depth < .4*middle + .6*far)
    inside = _largest(opening & foreground & (depth > near) & (gray < 115))
    if not .025 < inside.mean() < .28:
        return None
    # The inset dark silhouette must project into the aperture, not just be
    # its window frame. A thin bar has little interior area and no lobes.
    contour = max(cv2.findContours(inside.astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)
    hull_area = cv2.contourArea(cv2.convexHull(contour))
    if not .25 < cv2.contourArea(contour)/max(1.,hull_area) < .86:
        return None
    dilation = cv2.dilate(inside.astype('uint8'),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(21,21))).astype(bool)
    # Keep the base of the protrusion slightly under the contact surface.
    branch = _largest(inside | (dilation & foreground & (depth > near) & (gray < 115) & 
                      (image[:,:,1].astype(float) > image[:,:,2]*.99)))
    closer = _largest(foreground & (depth < near))
    body = _largest(foreground & ~opening & ~closer & ~branch)
    if closer.mean() < .09 or body.mean() < .2:
        return None
    return body, closer, branch


LANDMARKS = (
    'shoulder_outer', 'neck_base', 'back_center', 'upper_forearm', 'upper_wrist',
    'upper_palm', 'thumb_tip', 'index_tip', 'middle_tip', 'ring_tip', 'little_tip',
    'contact', 'lower_forearm', 'lower_wrist', 'lower_palm', 'lower_thumb_tip', 'lower_finger_tip',
)


def _shoulder(gray, lower):
    """Trace the lit silhouette between the base of the neck and the foreground arm."""
    h, w = gray.shape
    threshold = np.clip(np.percentile(gray, 84), 105, 160)
    bright_y, bright_x = np.where(gray >= threshold)
    rows = np.arange(max(1, round(.04*h)), round(.82*h))
    edge = np.full(len(rows), np.nan)
    for i, y in enumerate(rows):
        values = bright_x[abs(bright_y-y) <= 1]
        if len(values) >= .045*w:
            edge[i] = np.percentile(values, 96)
    good = np.isfinite(edge) & (edge > .12*w) & (edge < .88*w)
    neck_band = good & (rows < .52*h)
    if neck_band.sum() < .12*h:
        return None
    # The hairline bounds the rightmost part of the opening. The shoulder then
    # slopes down towards the hand. Fitted through visible rows only.
    outer = np.percentile(edge[neck_band], 90)
    neck_rows = rows[neck_band & (edge >= outer-2)]
    neck = np.array([outer, np.median(neck_rows)])
    use = good & (rows > neck[1]+.09*h) & (edge < neck[0]-.09*w) & (edge > neck[0]-.32*w)
    for _ in range(3):
        if use.sum() < max(6, round(.07*h)):
            return None
        slope, intercept = np.polyfit(rows[use], edge[use], 1)
        residual = abs(slope*rows+intercept-edge)
        use &= residual < max(3., 2.6*np.median(residual[use]))
    if not -3.0 < slope < -.12:
        return None
    # End the visible shoulder at the occluding arm, not at the bottom of the frame.
    candidates = np.arange(round(neck[1]+.13*h), round(.86*h))
    x = np.clip(np.rint(candidates*slope+intercept).astype(int), 0, w-1)
    covered = np.flatnonzero(lower[candidates,x])
    if not len(covered):
        return None
    y = candidates[covered[0]]
    shoulder = np.array([slope*y+intercept+1, y-1.])
    back = np.array([neck[0] + .67*(w-neck[0]), shoulder[1] + .32*(h-shoulder[1])])
    return shoulder, neck, back


def _near_hand(gray, lower, shoulder_edge):
    """Find the near forearm and the upper ridge of its extended fingers."""
    import cv2
    y,x = np.where(lower)
    h,w = lower.shape
    reach = np.percentile(x,99.7)
    base = np.percentile(x,3)
    if reach-base < .22*w or np.mean(lower[:,0]) < .05:
        return None
    def in_band(where, q):
        ys = y[abs(x-where)<.023*w]
        return np.percentile(ys,q) if len(ys) else np.nan
    wrist_x = base + .39*(reach-base)
    palm_x = base + .79*(reach-base)
    wrist = np.array([wrist_x,in_band(wrist_x,48)])
    palm = np.array([palm_x,in_band(palm_x,40)])
    if not np.isfinite([wrist,palm]).all():
        return None
    # The depth boundary loses the fingertips against skin. A coherent bright
    # knuckle ridge across that boundary supports their direction and endpoint.
    ridge = cv2.GaussianBlur(gray.astype('float32'),(0,0),1.)
    ridge -= cv2.GaussianBlur(ridge,(0,0),4.)
    xs = np.arange(round(palm_x), min(w-1,round(reach+.20*w)))
    if len(xs)<8:
        return None
    origin = in_band(palm_x,10)
    best = None
    for y0 in np.linspace(origin-.045*h,origin+.045*h,9):
        for slope in np.linspace(-.15,.68,26):
            yp = np.rint(y0+(xs-xs[0])*slope).astype(int)
            score = ridge[np.clip(yp,0,h-1),xs]
            used = (xs<=reach+.045*w) & (yp>=0) & (yp<h)
            if not np.any(used):
                continue
            value = np.mean(np.clip(score[used],0,27))
            if best is None or value>best[0]:
                best = value,yp,score
    if best is None:
        return None
    value,yp,score = best
    valid = np.flatnonzero((score>max(3.,.19*value)) & (yp>=0) & (yp<h))
    if len(valid)<4:
        tip = palm.copy()
        tip_conf = 0.
    else:
        # Do not join a disconnected highlight on the far shoulder.
        groups = np.split(valid,np.flatnonzero(np.diff(valid)>max(4,.035*w))+1)
        group = max(groups,key=lambda g:len(g) if xs[g[0]]<reach else 0)
        k=group[-1]
        tip = np.array([xs[k],yp[k]+1.5])
        tip_conf = .64 if value>5. and xs[k]-palm_x>.12*w else 0.
    forearm = wrist+(wrist-palm)*((wrist[0]+.10*w)/(palm[0]-wrist[0]))
    # The near thumb's summit has a compact corner just above the hand's ridge.
    xx,yy=np.meshgrid(np.arange(w),np.arange(h))
    thumb_x = base+.85*(reach-base)
    thumb_y = min(in_band(thumb_x,5), shoulder_edge[1])
    if not np.isfinite(thumb_y):
        return None
    thumb_y -= .035*h
    region = ((abs(xx-thumb_x)<.070*w)&(abs(yy-thumb_y)<.087*h)).astype('uint8')
    corners=cv2.goodFeaturesToTrack(gray,24,.035,3,mask=region,blockSize=5)
    if corners is None:
        thumb=np.array([thumb_x,thumb_y]); thumb_conf=0.
    else:
        pts=corners[:,0]
        cost=((pts[:,0]-thumb_x)/(.071*w))**2 + ((pts[:,1]-thumb_y)/(.065*h))**2
        thumb=pts[np.argmin(cost)]
        thumb_conf=.48 if np.min(cost)<.95 else 0.
    return forearm,wrist,palm,thumb,tip,thumb_conf,tip_conf


def _observe(image, layers):
    import cv2
    from scipy.signal import find_peaks
    body,lower,upper = layers
    h,w = upper.shape
    mirrored = np.nonzero(body)[1].mean() < np.nonzero(upper)[1].mean()
    if mirrored:
        body,lower,upper = [np.fliplr(mask) for mask in layers]
        image=np.fliplr(image)
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    shoulder=_shoulder(gray,lower)
    if shoulder is None or upper[0].sum()<3:
        return None
    near=_near_hand(gray,lower,shoulder[0])
    if near is None:
        return None
    ys,xs=np.where(upper)
    high=np.percentile(xs,99.5)
    span=high-np.percentile(xs,4)
    if span<.20*w:
        return None
    extent=np.max(np.where(upper,np.arange(w)[None],-w),axis=1).astype(float)
    peaks=find_peaks(np.r_[-w,extent,-w],distance=max(2,round(.012*w)),prominence=1.25)[0]-1
    tips=sorted([(extent[y],y) for y in peaks if extent[y]>high-.15*span],reverse=True)[:3]
    if not tips:
        return None
    tips=sorted(tips,key=lambda point:point[1])
    index_tip=np.array(tips[-1])
    upper_tip=np.array(tips[0])
    bottom=np.max(np.where(upper,np.arange(h)[:,None],-h),axis=0)
    columns=np.arange(w)
    allowed=(columns>high-.65*span)&(columns<high-.25*span)
    tx=np.argmax(np.where(allowed,bottom,-h))
    ty=bottom[tx]
    if ty<=index_tip[1]+.04*h:
        return None
    near_tip=allowed&(bottom>=ty-1)&(abs(columns-tx)<.04*w)
    tx=np.median(columns[near_tip])
    palm_x=tx-.095*(high-tx)
    wrist_x=palm_x-.42*(high-palm_x)
    def section(x,q):
        pixels=ys[abs(xs-x)<.02*w]
        return np.percentile(pixels,q) if len(pixels) else np.nan
    palm=np.array([palm_x,section(palm_x,35)])
    wrist=np.array([wrist_x,section(wrist_x,50)])
    if not np.isfinite([wrist,palm]).all():
        return None
    arm=wrist-palm
    arm/=np.linalg.norm(arm)
    reach=min((edge-wrist[k])/v for k,v in enumerate(arm) if abs(v)>.01
              for edge in ([-.05*[w,h][k]] if v<0 else [1.05*[w,h][k]]))
    forearm=wrist+(reach+3)*arm
    # Only reliably separated visible projections can be named individually.
    ring=.8*upper_tip+.2*palm
    little=.6*upper_tip+.4*palm
    middle=upper_tip
    ring_conf=0.
    if len(tips)==3 and min(np.linalg.norm(tips[1]-side) for side in (index_tip,upper_tip))>3:
        ring=upper_tip
        middle=np.array(tips[1])
        ring_conf=.55
    points=np.array([*shoulder,forearm,wrist,palm,[tx,ty],index_tip,middle,ring,little,index_tip,*near[:5]])
    confidence=np.array([.76,.78,.45,.42,.78,.82,.80,.85,.76 if len(tips)>1 else 0.,
                         ring_conf,0.,.85,.4,.67,.60,near[5],near[6]])
    if mirrored:
        points[:,0]=w-1-points[:,0]
    return points,confidence


def _track(points, confidence, grays):
    """Fuse local measurements with verified image motion between consecutive frames."""
    import cv2
    from scipy.linalg import solve_banded
    from scipy.ndimage import gaussian_filter1d,median_filter
    base=median_filter(points,size=(3,1,1),mode='nearest')
    n,k=confidence.shape
    flow=np.zeros((n-1,k,2))
    weight=np.zeros((n-1,k))
    for i in range(n-1):
        prev=base[i].astype('float32')[:,None]
        # An independent backward check rejects a wrist patch that lands on the window.
        nextp,ok,_=cv2.calcOpticalFlowPyrLK(grays[i],grays[i+1],prev,None,winSize=(15,15),maxLevel=2)
        back,rev,_=cv2.calcOpticalFlowPyrLK(grays[i+1],grays[i],nextp,None,winSize=(15,15),maxLevel=2)
        err=np.linalg.norm(back[:,0]-prev[:,0],axis=1)
        delta=nextp[:,0]-prev[:,0]
        valid=(ok[:,0]>0)&(rev[:,0]>0)&(err<1.4)&(np.linalg.norm(delta,axis=1)<.08*grays[i].shape[1])
        flow[i,valid]=delta[valid]
        weight[i,valid]=4.*np.exp(-err[valid])
    fixed=base.copy()
    for j in range(k):
        w=np.maximum(.12,confidence[:,j])
        links=weight[:,j]+.6
        bands=np.zeros((3,n))
        bands[1]=w+np.r_[links,0]+np.r_[0,links]
        bands[0,1:]=-links
        bands[2,:-1]=-links
        rhs=w[:,None]*base[:,j]
        step=weight[:,j,None]*flow[:,j]
        rhs[:-1]-=step
        rhs[1:]+=step
        fixed[:,j]=solve_banded((1,1),bands,rhs)
    return gaussian_filter1d(fixed,.8,axis=0,mode='nearest')


def _contact(gray, palm, end, grid):
    """Follow the visible dorsal fingertip edge and measure any bright air gap underneath."""
    import cv2
    h,w=gray.shape
    ratio=np.array([w,h])/grid
    position=end*ratio
    root=palm*ratio
    mirror=position[0]<root[0]
    if mirror:
        gray=gray[:,::-1]
        position[0]=w-1-position[0]
        root[0]=w-1-root[0]
    x,y=np.rint(position).astype(int)
    radius=max(2,round(.006*w))
    if x<radius or x>=w-radius or y<.035*h or y>.80*h:
        return end,end,0.
    blurred=cv2.GaussianBlur(gray.astype('float32'),(0,0),1.)
    contrast=cv2.Sobel(blurred,cv2.CV_32F,0,1,ksize=3,scale=-.125)
    begin=max(0,x-round(.025*w))
    stop=min(w,x+round(.044*w))
    tangent=np.clip((position[1]-root[1])/max(1.,position[0]-root[0]),-.4,.55)
    guess=position[1]+tangent*(begin-position[0])-.015*h
    ys=np.arange(max(0,round(guess-.038*h)),min(h,round(guess+.030*h)))
    if not len(ys):
        return end,end,0.
    prev=ys[np.argmax(contrast[ys,begin]-.14*abs(ys-guess))]
    trace=[]
    weak=0
    for col in range(begin,stop):
        window=np.arange(max(1,prev-2),min(h,prev+4))
        if not len(window):
            break
        yy=window[np.argmax(contrast[window,col]-.8*abs(window-(prev+tangent)))]
        weak=weak+1 if contrast[yy,col]<3 else 0
        if weak>=3 or (len(trace)>12 and yy<max(p[1] for p in trace[-9:])-3.5):
            break
        tangent=.7*tangent+.3*(yy-prev)
        prev=yy
        trace.append((col,yy))
    offset=np.array([.006*w,.018*h])
    if trace:
        traced=max(trace,key=lambda p:p[1]+.09*(p[0]-begin))
        delta=np.array(traced)-position
        if delta[0]>=0 and delta[1]>=-.015*h:
            offset=np.clip(delta+[0,.018*h],[0,0],[.021*w,.075*h])
    strip=blurred[max(0,y-round(.018*h)):min(h,y+round(.13*h)),x-radius:x+radius]
    luminance=strip.mean(axis=1)
    initial=luminance[:max(2,round(.035*h))]
    below=luminance[round(.043*h):]
    if not len(below):
        return end,end,0.
    # A continuous bright band below the dark finger is direct non-contact
    # evidence. Keep the fingertip in the hand and the shoulder target below it.
    bright=below>max(113.,np.min(initial)+63.)
    floating=np.convolve(bright,np.ones(3,dtype=int),mode='valid').max()>=3 if len(bright)>=3 else False
    if floating:
        offset*=np.array([.65,.18])
    tip=position+offset
    surface=tip.copy()
    if floating:
        surface[1]=max(tip[1]+1,y+np.flatnonzero(bright)[-1]+.025*h)
    if mirror:
        tip[0]=w-1-tip[0]
        surface[0]=w-1-surface[0]
    return tip/ratio,surface/ratio,.06 if floating else .8


def _world(points,confidence,depths,size,grid,cameras,intrinsics):
    from scipy.ndimage import gaussian_filter1d
    uv=(points+.5)*size/grid
    eyes=(uv-intrinsics[:,None,:2,2])/intrinsics[:,None,[0,1],[0,1]]
    # Body and hands have one common metric scale. A monocular depth network
    # does not determine it for an isolated insert, so use a typical adult
    # wrist-to-fingertip length. The contact point sits on the shoulder surface.
    z=gaussian_filter1d(np.array(depths),1.5,axis=0,mode='nearest')
    zz=np.tile(z[:,0,None],(1,len(LANDMARKS)))
    zz[:,[3,4,5,6]]*=np.array([.88,.92,.95,.98])
    zz[:,7:12]*=.989
    seen=np.flatnonzero(confidence[:,7]>.25)
    lifted=(confidence[seen,11]<.25).astype(float)
    if len(seen):
        lift=gaussian_filter1d(np.interp(np.arange(len(z)),seen,lifted),.8,mode='nearest')
        zz[:,7]*=1.-.013*lift
        zz[:,11]+=(z[:,0]-zz[:,11])*lift
    zz[:,12:15]=z[:,1,None]
    zz[:,15:17]=.85*z[:,1,None]+.15*z[:,0,None]
    rays=np.concatenate((eyes,np.ones((*eyes.shape[:2],1))),axis=2)*[1,-1,-1]
    camera_points=rays*zz[:,:,None]
    observed=np.linalg.norm(camera_points[:,4]-camera_points[:,7],axis=1)
    length=np.median(observed)
    if not np.isfinite(length) or length<1e-5:
        return None
    # Reject large instantaneous jumps or inconsistent hand size rather than
    # sending a partial, disconnected stand-in to the Blender scene.
    if np.percentile(observed,95)>2.*np.percentile(observed,5):
        return None
    direct=np.linalg.norm(np.diff(uv[:,[4,5,6,7]],axis=0),axis=2)
    if np.max(direct)>.085*size[0]:
        return None
    scale=.19/length
    world=np.einsum('tij,tkj->tki',cameras[:,:3,:3],camera_points*scale)+cameras[:,None,:3,3]
    radii=np.broadcast_to([.10,.065,.16,.04,.027,.028,.008,.007,.008,.007,.006,.003,.044,
                           .027,.032,.008,.008],confidence.shape)
    return dict(schema='octap.contact_anatomy.v1',indices=np.arange(len(cameras)),names=LANDMARKS,
                world=world.astype('float32'),uv=uv.astype('float32'),confidence=confidence.astype('float32'),
                radii=radii.astype('float32'),size=size,hand_side=0,depth_scale=scale)

def build(video, depth, cameras, intrinsics, scale, output, cancel):
    """Track local contact in source frames. Preserve the original motion and depth inputs."""
    import cv2
    from scipy.ndimage import distance_transform_edt
    if not Path(video).is_file() or 'indices' not in depth or 'depth' not in depth:
        return None
    samples=np.asarray(depth['indices'],int); raw=np.asarray(depth['depth'])
    cameras=np.asarray(cameras);intrinsics=np.asarray(intrinsics)
    if (samples.ndim!=1 or len(samples)<3 or np.any(np.diff(samples)<=0)
            or raw.ndim!=3 or len(raw)!=len(samples) or min(raw.shape[1:])<3
            or not 6<=len(cameras)<=240 or cameras.shape[1:]!=(4,4)
            or intrinsics.shape!=(len(cameras),3,3) or not np.isfinite(scale) or scale<=0
            or not np.isfinite(cameras).all() or not np.isfinite(intrinsics).all()
            or np.any(intrinsics[:,[0,1],[0,1]]<=0)):
        return None
    # A compact screen grid retains the finger and contact silhouettes.
    ww=256;hh=max(64,round(raw.shape[1]*ww/raw.shape[2]))
    if hh>768:
        return None
    zbank=np.asarray([cv2.resize(z,(ww,hh),interpolation=cv2.INTER_AREA)*scale for z in raw])
    cap=cv2.VideoCapture(str(video)); previous=None; depths=[]; estimates=[]; grays=[]; detail_grays=[]; size=None
    try:
        for f in range(len(cameras)):
            cancel();ok,im=cap.read()
            if not ok:return None
            size=(im.shape[1],im.shape[0])
            ratio=min(640./size[0],480./size[1],1.)
            detail_grays.append(cv2.cvtColor(cv2.resize(im,None,fx=ratio,fy=ratio,interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY))
            im=cv2.resize(im,(ww,hh),interpolation=cv2.INTER_AREA)
            hi=min(len(samples)-1,int(np.searchsorted(samples,f))); lo=max(0,hi-1)
            u=np.clip((f-samples[lo])/max(1,samples[hi]-samples[lo]),0.,1.)
            z=(1-u)*zbank[lo]+u*zbank[hi]
            row=_layers(im,z)
            if row is None:return None
            valid=np.isfinite(z) & (z>0)
            if not valid.all():
                nearest=distance_transform_edt(~valid,return_distances=False,return_indices=True)
                z=z[tuple(nearest)]
            if previous is not None:
                scores=[(p&q).sum()/max(1,(p|q).sum()) for p,q in zip(previous,row)]
                if min(scores)<.52:return None
            previous=row
            depths.append([np.median(z[mask]) for mask in row])
            estimates.append(_observe(im,row))
            grays.append(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY))
    finally:
        cap.release()
    good=np.array([result is not None for result in estimates])
    valid=np.flatnonzero(good)
    if (len(valid)<.86*len(cameras) or valid[0]>2 or valid[-1]<len(cameras)-3
            or np.max(np.diff(valid))>5):
        return None
    measured=np.array([estimates[i][0] for i in valid])
    labels=np.array([estimates[i][1] for i in valid])
    if np.mean(labels[:,8]>.4)<.35:
        return None
    frames=np.arange(len(cameras))
    points=np.empty((len(frames),len(LANDMARKS),2))
    for j in range(len(LANDMARKS)):
        for axis in (0,1):
            points[:,j,axis]=np.interp(frames,valid,measured[:,j,axis])
    confidence=np.zeros(points.shape[:2])
    confidence[valid]=labels
    points=_track(points,confidence,grays)
    for i,gray in enumerate(detail_grays):
        tip,surface,contact=_contact(gray,points[i,5],points[i,7],np.array([ww,hh]))
        points[i,7]=tip
        points[i,11]=surface
        confidence[i,11]=min(confidence[i,7],contact)
    from scipy.ndimage import gaussian_filter1d
    points[:,[7,11]]=gaussian_filter1d(points[:,[7,11]],.75,axis=0,mode='nearest')
    data=_world(points,confidence,depths,np.array(size),np.array([ww,hh]),cameras,intrinsics)
    if data is None:
        return None
    np.savez_compressed(output,**data)
    return str(output)


def _hand_views(model, image, grid):
    """Match a large hand mask in two views and independently localize its forearm."""
    import cv2
    if __package__:
        from .compute_devices import predict_on_cpu
    else:
        from compute_devices import predict_on_cpu
    views = []
    arms = []
    height, width = image.shape[:2]
    grid_size = np.array(grid)
    for flip in (False, True):
        view = cv2.flip(image, 1) if flip else image
        try:
            result = predict_on_cpu(model, view, imgsz=640, conf=.012, iou=.65,
                                   verbose=False, max_det=25)[0]
        except (OSError, ValueError, RuntimeError, IndexError):
            return None
        if result.masks is None:
            return None
        hands = []
        for cls, confidence, polygon in zip(result.boxes.cls, result.boxes.conf, result.masks.xy):
            label = result.names[int(cls)]
            if (label not in {'hand', 'arm'} or np.shape(polygon)[-1:] != (2,)
                    or len(polygon) < 3 or not np.isfinite(polygon).all()):
                continue
            points = np.rint(polygon * grid_size / [width, height]).astype('int32')
            mask = cv2.fillPoly(np.zeros(grid[::-1], 'uint8'), [points], 1)
            if flip:
                mask = cv2.flip(mask, 1)
            coverage = mask.mean()
            if label == 'hand' and .27 < coverage < .83:
                hands.append((float(confidence), mask))
            elif label == 'arm' and .10 < coverage < .58:
                arms.append((float(confidence), mask))
        if not hands:
            return None
        views.append(hands)
    matches = []
    for score_a, a in views[0]:
        for score_b, b in views[1]:
            iou = (a & b).sum() / max(1, (a | b).sum())
            if iou >= .65:
                matches.append((iou * min(score_a, score_b), iou, max(score_a, score_b), a, b))
    if not matches:
        return None
    _, overlap, score, a, b = max(matches, key=lambda m: m[0])
    common = a & b
    arm_offsets = []
    for prob, arm in arms:
        shared = arm & common
        if shared.sum() < .70 * arm.sum() or not .17 < shared.sum()/common.sum() < .72:
            continue
        center = np.column_stack(np.where(shared)[::-1]).mean(0)
        arm_offsets.append((prob, center - np.column_stack(np.where(common)[::-1]).mean(0)))
    return a, b, overlap, score, max(arm_offsets, key=lambda pair: pair[0])[1] if arm_offsets else None


def _hand_surface(image, depth, a, b):
    """Refine the two masks on the original colors and verify a real depth discontinuity."""
    import cv2
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
    seeds = np.full(a.shape, cv2.GC_PR_BGD, 'uint8')
    union = a | b
    seeds[union != 0] = cv2.GC_PR_FGD
    seeds[cv2.dilate(union, kernel) == 0] = cv2.GC_BGD
    seeds[cv2.erode(a & b, kernel) != 0] = cv2.GC_FGD
    if not np.any(seeds == cv2.GC_FGD) or not np.any(seeds == cv2.GC_BGD):
        return None
    cv2.grabCut(image, seeds, None, np.zeros((1,65)), np.zeros((1,65)), 2, cv2.GC_INIT_WITH_MASK)
    mask = _largest(seeds % 2).astype('uint8')
    h, w = mask.shape
    yy, xx = np.where(mask)
    if not len(xx) or max(np.ptp(xx)/w, np.ptp(yy)/h) < .85:
        return None
    # Compare just inside and outside the *visible* contour, excluding the crop edge.
    valid = np.isfinite(depth) & (depth > 0)
    if valid.mean() < .90:
        return None
    local = np.ones((15, 15), 'uint8')
    z = cv2.medianBlur(np.float32(depth), 3)
    inner = cv2.erode(np.where((mask != 0) & valid, z, np.float32(1e20)), local)
    outer = cv2.dilate(np.where((mask == 0) & valid, z, np.float32(0)), local)
    edge = (mask > cv2.erode(mask, np.ones((3, 3), 'uint8'))) & (inner < 1e19) & (outer > 0)
    if edge.sum() < .30*max(w,h):
        return None
    support = float(np.mean(outer[edge] > 1.018*inner[edge]))
    return (mask, support) if support >= .45 else None


def _wrist_profile(mask, towards_arm):
    """A wrist constriction has opposing inward bends between palm and forearm."""
    import cv2
    cloud = np.column_stack(np.where(mask)[::-1])
    if len(cloud) < 12:
        return None
    values, axes = np.linalg.eigh(np.cov(cloud.T))
    if values[1] < 1.8 * values[0]:
        return None
    axis = axes[:,1]
    axis *= 1 if axis @ towards_arm >= 0 else -1
    normal = np.array([-axis[1], axis[0]])
    along, across = cloud @ axis, cloud @ normal
    low, high = np.quantile(along, [.01,.99])
    length = high-low

    def center(position):
        section = across[np.abs(along-position) < 2.5]
        return axis*position + normal*np.mean(np.quantile(section, [.02,.98]))

    axis_points = np.stack([center(high-.06*length), center(low+.20*length)])
    contour = max(cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0],key=cv2.contourArea)
    hull = cv2.convexHull(contour, returnPoints=False)
    if hull is None or len(hull)<4 or len(contour)<4:
        return None
    try:
        defects = cv2.convexityDefects(contour, hull)
    except cv2.error:
        return None
    if defects is None:
        return None
    notches = []
    for _, _, k, magnitude in defects[:,0]:
        point = contour[k,0]
        t = point @ axis
        if magnitude/256 < .035*length or not low+.20*length < t < high-.20*length:
            continue
        side = (point-center(t)) @ normal
        notches.append((point, side))
    if not notches:
        return None
    # Start each polygon at its proximal boundary and resample by arc length.
    ring = contour[:,0]
    ring = np.roll(ring, -np.argmin(np.linalg.norm(ring-axis_points[0], axis=1)), axis=0)
    closed = np.vstack((ring, ring[:1]))
    distance = np.r_[0., np.linalg.norm(np.diff(closed,axis=0),axis=1).cumsum()]
    samples = np.linspace(0, distance[-1], 96, endpoint=False)
    outline = np.column_stack([np.interp(samples,distance,closed[:,i]) for i in (0,1)])
    return axis_points, outline, notches


def _wrist_track(profiles, grid):
    """Anchor the wrist to the persistent notch; reject a moving or occluded opposite edge."""
    radius = .055*max(grid)
    axes = np.array([profile[0] for profile in profiles])
    # Express the edge in the moving local coordinate system before voting across exposures.
    centers = axes.mean(axis=1)
    relative = [[(point-center, direction) for point,direction in marks]
                for (_, _, marks),center in zip(profiles, centers)]
    candidates = np.array([p for marks in relative for p,_ in marks])
    def support(anchor):
        return sum(any(np.linalg.norm(p-anchor) <= radius for p,_ in marks) for marks in relative)
    anchor = max(candidates, key=support)
    if support(anchor) < .80 * len(profiles):
        return None
    anchored, offsets = [], []
    for marks in relative:
        point, side = min(marks, key=lambda row: np.linalg.norm(row[0]-anchor))
        if np.linalg.norm(point-anchor) > 1.8*radius:
            return None
        anchored.append(point)
        opposite = [p for p,s in marks if side*s < 0 and np.linalg.norm(p-point) > 2*radius]
        if opposite:
            offsets.append(min(opposite,key=lambda p:np.linalg.norm(p-point))-point)
    if len(offsets) < .70*len(profiles):
        return None
    offsets = np.asarray(offsets)
    # A second hand or a held object can transiently join the lower contour.
    # Measure the chord from the recurrent opposite edge, not its occluder.
    best = max(offsets, key=lambda d: np.sum(np.linalg.norm(offsets-d,axis=1) < radius))
    consistent = offsets[np.linalg.norm(offsets-best,axis=1) < radius]
    chord = np.median(consistent,axis=0)
    if len(consistent) < .35*len(profiles) or not .09*max(grid) < np.linalg.norm(chord) < .60*max(grid):
        return None
    return centers + np.asarray(anchored) + .5*chord


def _track_wrist_pixels(wrists, grays, masks):
    """Use motion observed on visible wrist skin to stabilize the local contour estimate."""
    import cv2
    displacement = np.zeros_like(wrists)
    runs = np.zeros(len(wrists), int)
    radius = round(.19*max(grays[0].shape))
    for i in range(1,len(wrists)):
        region = cv2.circle(np.zeros_like(masks[i-1]), tuple(np.rint(wrists[i-1]).astype(int)),radius,1,-1)
        previous = grays[i-1]
        points = cv2.goodFeaturesToTrack(previous, 55, .012, 3, mask=region & masks[i-1])
        motion = None
        if points is not None and len(points) >= 4:
            moved, valid, _ = cv2.calcOpticalFlowPyrLK(previous, grays[i], points, None)
            if moved is not None:
                back, reverse, _ = cv2.calcOpticalFlowPyrLK(grays[i], previous, moved, None)
                if back is not None:
                    xy = np.rint(moved[:,0]).astype(int)
                    in_frame = ((xy >= 0) & (xy < np.array(previous.shape[::-1]))).all(axis=1)
                    inside = np.zeros(len(xy),bool)
                    inside[in_frame] = masks[i][xy[in_frame,1],xy[in_frame,0]] != 0
                    keep = (valid[:,0].astype(bool) & reverse[:,0].astype(bool) & inside
                            & (np.linalg.norm((points-back)[:,0],axis=1)<1.5))
                    if keep.sum() >= 4:
                        delta = (moved-points)[keep,0]
                        median = np.median(delta,axis=0)
                        if np.median(np.linalg.norm(delta-median,axis=1)) < .035*radius:
                            motion=median
        runs[i] = runs[i-1] + int(motion is None)
        if motion is not None:
            displacement[i] = displacement[i-1]+motion
    positions = np.arange(len(wrists))
    warped = wrists-displacement
    return np.array([np.median(warped[(runs==runs[i]) & (abs(positions-i)<=3)],axis=0)+displacement[i]
                     for i in positions])


def _flow_masks(grays, start, mask, stop):
    import cv2
    h,w = mask.shape
    xy = np.stack(np.meshgrid(np.arange(w),np.arange(h)),axis=-1).astype('float32')
    step = 1 if stop > start else -1
    moving = {start:mask}
    for i in range(start+step,stop+step,step):
        previous = grays[i-step]
        now = grays[i]
        back = cv2.calcOpticalFlowFarneback(now,previous,None,.5,3,15,2,5,1.1,0)
        uv = xy+back
        projected = cv2.remap(moving[i-step],uv,None,cv2.INTER_NEAREST,borderMode=cv2.BORDER_REPLICATE)
        warped = cv2.remap(previous,uv,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        residual = cv2.absdiff(now,warped)[projected != 0]
        if not len(residual) or np.mean(residual < 22) < .78:
            return {}
        moving[i]=projected
    return moving


def _joined_masks(direct, grays, fps):
    """Bridge only short, doubly anchored gaps whose forward and reverse flow agree."""
    periods = []
    for i, row in sorted(direct.items()):
        anchor = (i,row,True)
        if not periods or (i-periods[-1][-1][0]) > max(1,.14*fps):
            periods.append([anchor])
            continue
        prev, before, _ = periods[-1][-1]
        mask, other = before[0],row[0]
        interval = i-prev
        if interval==1:
            valid = (mask & other).sum() >= .76*(mask | other).sum()
            between = []
        else:
            forward = _flow_masks(grays,prev,mask,i)
            reverse = _flow_masks(grays,i,other,prev)
            valid = bool(forward and reverse)
            between = []
            if valid:
                for frame in range(prev,i+1):
                    a,b = forward[frame],reverse[frame]
                    if (a & b).sum() < .8*(a | b).sum():
                        valid=False
                        break
                    if prev < frame < i:
                        nearer = a if frame-prev <= i-frame else b
                        between.append((frame,(nearer,min(row[1],before[1]),0.,
                                                  min(row[3],before[3]),None),False))
        if valid:
            periods[-1].extend(between+[anchor])
        else:
            periods.append([anchor])
    return periods


def _limb_window(model, source, depth, start, stop, sample_indices, fps, cancel):
    import cv2
    ticks, bank = depth
    direct, grays = {}, {}
    for i in range(start,stop):
        cancel()
        ok, image = source.read()
        if not ok:
            break
        h,w=image.shape[:2]
        factor = min(384/max(w,h),1.)
        grid = (round(w*factor),round(h*factor))
        if min(grid)<72:
            return []
        frame = cv2.resize(image,grid,interpolation=cv2.INTER_AREA)
        grays[i] = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
        if i not in sample_indices and i not in (start,stop-1):
            continue
        views = _hand_views(model,image,grid)
        if views is None:
            continue
        a,b,overlap,score,offset = views
        hi = min(len(ticks)-1,int(np.searchsorted(ticks,i)))
        lo = max(0,hi-1)
        t = np.clip((i-ticks[lo])/max(1,ticks[hi]-ticks[lo]),0.,1.)
        z = cv2.resize((1.-t)*bank[lo]+t*bank[hi],grid)
        surface = _hand_surface(frame,z,a,b)
        if surface is not None:
            mask, edge = surface
            direct[i] = (mask,overlap,score,edge,offset)
    pieces = []
    for period in _joined_masks(direct,grays,fps):
        measured = [r for _,r,seen in period if seen]
        if len(measured)<4 or len(period)/fps < .18:
            continue
        directions = [r[4]/np.linalg.norm(r[4]) for r in measured
                      if r[4] is not None and np.linalg.norm(r[4]) > .07*max(grid)]
        if (np.median([r[2] for r in measured]) < .030 or np.median([r[3] for r in measured]) < .58
                or len(directions)<.65*len(measured)):
            continue
        direction = np.median(directions,axis=0)
        if np.linalg.norm(direction)<.65 or np.mean(np.asarray(directions) @ direction > .45) < .70:
            continue
        masks = [r[0] for _,r,_ in period]
        profiles = [_wrist_profile(mask,direction) for mask in masks]
        if any(p is None for p in profiles):
            continue
        wrists = _wrist_track(profiles,grid)
        if wrists is None:
            continue
        wrists = _track_wrist_pixels(wrists,[grays[i] for i,_,_ in period],masks)
        if np.max(np.linalg.norm(np.diff(wrists,axis=0),axis=1)) > .095*max(grid):
            continue
        ratio=np.array([w,h])/grid
        rows = [(i,np.float32(outline*ratio),np.float32(axis*ratio),np.float32(wrist*ratio),
                 overlap,score,edge,seen)
                for (i,(_,overlap,score,edge,_),seen),(axis,outline,_),wrist in zip(period,profiles,wrists)]
        pieces.append(rows)
    return pieces


def _untracked_limb_samples(video, ticks, bank, count, cancel):
    """Find a visible foreground boundary before loading the optional segmentation model."""
    import cv2
    source = cv2.VideoCapture(str(video))
    candidates = []
    try:
        for k in np.unique(np.rint(np.linspace(0,len(ticks)-1,min(5,len(ticks)))).astype(int)):
            cancel()
            i = int(ticks[k])
            if not 0<=i<count:
                continue
            z=cv2.resize(np.float32(bank[k]),(160,96),interpolation=cv2.INTER_AREA)
            valid=np.isfinite(z) & (z>0)
            if valid.mean()<.92:
                continue
            lo,hi=np.quantile(z[valid],[.12,.88])
            if hi<1.08*lo:
                continue
            source.set(cv2.CAP_PROP_POS_FRAMES,i)
            ok,image=source.read()
            if not ok:
                continue
            gray=cv2.cvtColor(cv2.resize(image,(160,96),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY)
            def gradient(field):
                return cv2.magnitude(cv2.Sobel(field,cv2.CV_32F,1,0),cv2.Sobel(field,cv2.CV_32F,0,1))
            depth_edge=gradient(np.log(np.where(valid,z,lo)))
            color_edge=cv2.dilate(gradient(gray),np.ones((3,3),'uint8'))
            seen=(depth_edge>max(.022,np.quantile(depth_edge,.87))) & (color_edge>19)
            yy,xx=np.where(seen)
            if seen.mean()>.025 and max(np.ptp(xx)/160,np.ptp(yy)/96)>.56:
                candidates.append(i)
    finally:
        source.release()
    return candidates


def visible_limb(video, depth, count, fps, output, cancel, *, untracked=False):
    """Frame-filling palm/forearm. Return a contiguous, source-supported visibility interval."""
    import cv2
    try:
        from . import previs_footwear
    except ImportError:
        import previs_footwear
    if not np.isfinite(fps) or fps<=0 or count < 4 or 'depth' not in depth or 'indices' not in depth:
        return None
    ticks, bank = np.asarray(depth['indices']), np.asarray(depth['depth'])
    if (bank.ndim!=3 or min(bank.shape)<1 or ticks.shape!=(len(bank),) or len(ticks)<3
            or not np.isfinite(ticks).all() or np.any(np.diff(ticks)<=0)):
        return None
    if count/fps < .18:
        return None
    probes=[]
    if untracked:
        probes=_untracked_limb_samples(video,ticks,bank,count,cancel)
        if not probes:
            return None
    # The optional model/codec may be absent or incompatible. Cancellation always propagates.
    try:
        model = previs_footwear._model({'hand','arm','leg','foot','shoe','shoulder'})
    except (ImportError,OSError,ValueError,RuntimeError,IndexError,KeyError,AttributeError):
        return None
    if model is None:
        return None
    source = cv2.VideoCapture(str(video))
    try:
        width,height = (round(source.get(prop)) for prop in (cv2.CAP_PROP_FRAME_WIDTH,cv2.CAP_PROP_FRAME_HEIGHT))
        if min(width,height)<1:
            return None
        if probes:
            factor=min(384/max(width,height),1.)
            grid=round(width*factor),round(height*factor)
            if min(grid)<72:
                return None
            # Only promote a completely untracked shot to dense processing after a
            # direct hand observation. Check a handful of separated exposures.
            for i in probes:
                cancel()
                source.set(cv2.CAP_PROP_POS_FRAMES,i)
                ok,image=source.read()
                if ok and _hand_views(model,image,grid) is not None:
                    break
            else:
                return None
            source.set(cv2.CAP_PROP_POS_FRAMES,0)
        # Bound peak memory by keeping a few seconds of small gray frames and masks.
        # Source fps controls sampling. Each retained native exposure receives its own geometry.
        hz = min(fps, max(12.,min(24.,96/(count/fps))))
        sample_indices = set(np.rint(np.arange(0,count,fps/hz)).astype(int))
        windows = max(1,int(np.ceil(count/min(180,max(60,3*fps)))))
        boundaries = np.rint(np.linspace(0,count,windows+1)).astype(int)
        pieces=[]
        for start,stop in zip(boundaries,boundaries[1:]):
            try:
                spans = _limb_window(model,source,(ticks,bank),start,stop,sample_indices,fps,cancel)
            except (cv2.error, np.linalg.LinAlgError):
                return None
            for span in spans:
                if pieces and span[0][0]==pieces[-1][-1][0]+1:
                    previous = pieces[-1][-1]
                    d0,d1 = previous[2][1]-previous[2][0], span[0][2][1]-span[0][2][0]
                    if d0@d1>.8*np.linalg.norm(d0)*np.linalg.norm(d1) and np.linalg.norm(previous[3]-span[0][3])<.095*max(width,height):
                        pieces[-1].extend(span)
                        continue
                pieces.append(span)
    finally:
        source.release()
    if not pieces:
        return None
    # The native actor currently has one visibility interval. Retain the longest
    # verified one; crossing a long occlusion would animate into unsupported frames.
    rows = max(pieces,key=len)
    indices,outline,axis,wrist,overlap,scores,edges,direct = zip(*rows)
    np.savez_compressed(output,schema='octap.visible_limb_contour.v1',indices=indices,
                        outline_uv=outline,axis_uv=axis,wrist_uv=wrist,size=[width,height],
                        confidence=np.float32(np.minimum(overlap,edges)),direct_observation=np.array(direct,bool),
                        hand_scores=np.float32(scores),view_iou=np.float32(overlap),
                        depth_edge_support=np.float32(edges),model_sha256=previs_footwear.MODEL_SHA)
    return str(output)
