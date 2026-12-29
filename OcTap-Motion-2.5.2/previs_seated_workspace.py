"""Observe seated interactions with a low work surface in a moving crop.

A repeated seat, two active wrists, a sustained hand transfer and a
supporting image contour are required together. No sports category is
deduced from a caption about an item lying on the performer's lap.
"""
import re

import numpy as np

if __package__:
    from .previs_prop_fit import smooth
else:
    from previs_prop_fit import smooth


def _candidate(info):
    if not info:
        return False
    tags = [s.get('posture') for s in info.get('subjects',())]
    tags.extend(p.get('posture') for t in info.get('temporal_observations',())
                for p in t.get('people',()))
    if sum(tag in ('seated','sitting','坐姿') for tag in tags)<max(2,.6*len(tags)):
        return False
    text = str([info.get(k) for k in ('subjects','entities','layout')]).lower()
    return bool(re.search(r'\b(?:instrument|instruments|device|equipment|keyboard|desk|table|console|workbench|mixing|controls|typing)\b|设备|乐器|键盘|操作台|桌',text))


def _pose(pose,h,fps):
    """Normalize by shoulder width, preserving the source exposure clock."""
    n = len(pose)
    if pose.ndim!=3 or pose.shape[1]<15 or pose.shape[2]<3 or n<max(12,1.2*fps) or not np.isfinite(pose).all():
        return
    if (pose[:,:13,2]>.40).mean(0).min()<.68:
        return
    pts = np.empty((n,13,2))
    for j in range(13):
        keep = np.flatnonzero(pose[:,j,2]>.40)
        for d in range(2):
            pts[:,j,d] = np.interp(np.arange(n),keep,pose[keep,j,d])
    pts = smooth(pts,.028*fps)
    width = pts[:,5,0]-pts[:,6,0]
    span = np.median(width)
    if not .145*h<span<.60*h or np.quantile(width,.08)<.60*span:
        return
    hip = pts[:,11:13].mean(1)
    unit = smooth(np.maximum(width,.70*span),.17*fps)
    rel = (pts-hip[:,None,:])/unit[:,None,None]
    knees = (pose[:,13:15,1]-hip[:,1,None])/unit[:,None]
    if ((pose[:,13:15,2]>.43)&(knees>-.13)&(knees<.87)).any(1).mean()<.64:
        return
    # A seated upper-body strum and a low console need different elbow planes.
    hands = rel[:,9:11]
    supported = (hands[:,:,1]>.12)&(hands[:,:,1]<.95)&(hands[:,:,1]-rel[:,7:9,1]>.15)
    if supported.all(1).mean()<.43 or (hands[:,0,0]-hands[:,1,0]>.31).mean()<.85:
        return
    gap = hands[:,0,0]-hands[:,1,0]
    if np.quantile(gap,.85)-np.quantile(gap,.15)<.48:
        return
    # The hand which travels across the work area defines its orientation.
    outer = np.array([np.quantile(hands[:,0,0],.88),-np.quantile(hands[:,1,0],.12)])
    sign = (1,-1)[int(np.argmax(outer))]
    if outer.max()<.75 or outer.min()<.14:
        return
    return pts,rel,hip,unit,sign


def _shift(before,after,mid,width):
    import cv2
    h,w = before.shape
    mask = np.full_like(before,255)
    mask[:,max(0,int(mid[0]-width*1.6)):min(w,int(mid[0]+width*1.6))] = 0
    features = cv2.goodFeaturesToTrack(before,120,.012,max(3.,h*.023),mask=mask)
    if features is None or len(features)<8:
        return np.eye(3)
    flow,ok,error = cv2.calcOpticalFlowPyrLK(before,after,features,None)
    good = (ok[:,0]>0)&(error[:,0]<30)
    if good.sum()<8:
        return np.eye(3)
    affine,valid = cv2.estimateAffinePartial2D(features[good],flow[good],ransacReprojThreshold=h*.009)
    if (affine is None or valid.sum()<6 or not .92<np.linalg.det(affine[:,:2])<1.08
            or np.linalg.norm(affine[:,2])>.13*h):
        return np.eye(3)
    return np.vstack((affine,[0.,0.,1.]))


def _surface(gray,hip,unit,sign):
    """Check for a horizontal shelf and a broad curved rim below the hands."""
    import cv2
    gx,gy = np.meshgrid(np.linspace(-1.6,1.8,220),np.linspace(.10,1.68,100))
    local = cv2.remap(gray,(hip[0]+gx*sign*unit).astype('float32'),
                      (hip[1]+gy*unit).astype('float32'),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    edges = cv2.Canny(local,48,116)
    lines = cv2.HoughLinesP(edges,1,np.pi/180,20,minLineLength=.15*edges.shape[1],maxLineGap=5)
    flat = lines is not None and any(abs(y-b)<.10*abs(x-a) and y>.18*len(edges)
                                    for x,y,a,b in lines[:,0])
    # Detect the curved lower contour without a color or luminance prior.
    distance = cv2.distanceTransform(255-edges,cv2.DIST_L2,3)
    angle = np.linspace(.17,np.pi-.17,40)
    cx,cy,radius = np.meshgrid(np.linspace(-.86,-.3,8),np.linspace(.65,1.05,6),np.linspace(.48,.72,5))
    x = cx.ravel()[:,None]+radius.ravel()[:,None]*np.cos(angle)
    y = cy.ravel()[:,None]+.74*radius.ravel()[:,None]*np.sin(angle)
    u = np.rint((x-gx.min())/np.ptp(gx)*(gx.shape[1]-1)).astype(int)
    v = np.rint((y-gy.min())/np.ptp(gy)*(gy.shape[0]-1)).astype(int)
    curved = (distance[v,u]<1.5).mean(1).max()
    # Repeated divisions at the working row support individual key blocks.
    patch = local[gy[:,0]>.46][:48,28:-30].astype(float)
    divided = (np.abs(np.diff(patch,axis=1))>42).sum(1)
    return flat,curved,np.quantile(divided,.80)


def _measure(data,shot,cancel,coords):
    import cv2
    if __package__:
        from .previs_prop_observation import _images
        from .previs_string_instrument import _bar
    else:
        from previs_prop_observation import _images
        from previs_string_instrument import _bar
    pts,rel,hips,width,sign = coords
    fps = data['fps']
    n = len(pts)
    step = max(1,round(fps/9))
    sample = set(range(0,n,step))|{n-1}
    previous = None
    warp = np.eye(3)
    camera,desk,rail = [],[],[]
    pivot = np.r_[np.median(hips[:step],0),1.]
    scale = min(1.,480./data['height'])
    for j,frame in _images(data,shot['first'],sample,cancel):
        if scale<1.:
            frame = cv2.resize(frame,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
        hip,unit = hips[j]*scale,width[j]*scale
        if previous is not None:
            warp = _shift(previous,gray,hip,unit)@warp
        projected = warp@np.array([pivot[0]*scale,pivot[1]*scale,1.])
        camera.append([j,projected[0]/scale,projected[1]/scale,np.linalg.norm(warp[:2,0])])
        previous = gray
        if len(camera)%3==1:
            desk.append(_surface(gray,hip,unit,sign))
            hit = _bar(frame,unit,hip+[sign*.55*unit,0.],sign*.16,.31)
            if hit and hit[0]>.33 and abs(hit[1]-hip[1])<.23*unit:
                rail.append(hit[2]*sign)
    if len(camera)<.8*len(sample) or len(desk)<3:
        return
    flat,rim,keys = np.array(desk,dtype=float).T
    if flat.mean()<.38:
        return
    times,*values = np.array(camera).T
    view = smooth(np.column_stack([np.interp(np.arange(n),times,v) for v in values]),fps*.06)
    # Discard a drifting estimate rather than moving the player with the camera.
    miss = np.linalg.norm(view[:,:2]-hips,axis=1)
    if np.quantile(miss,.85)>.42*np.median(width):
        view[:,:2] = smooth(hips,fps*.15)
        view[:,2] = 1.
    return view,dict(surface=float(flat.mean()),round_rim=float(np.median(rim)),
                     divisions=float(np.median(keys)),rail_fraction=len(rail)/len(desk),
                     rail_slope=float(np.median(rail)) if rail else 0.)


def _performance(coords,view,fps):
    pts,rel,hips,width,sign = coords
    nose = rel[:,0]
    ear = rel[:,3:5].mean(1)
    ear_width = np.maximum(.32,rel[:,3,0]-rel[:,4,0])
    yaw = np.clip(2.6*(nose[:,0]-ear[:,0])/ear_width,-1.,1.)
    nod = np.clip(2.1*(nose[:,1]-ear[:,1])/ear_width-.12,-.16,1.05)
    head_drop = nose[:,1]-rel[:,5:7,1].mean(1)
    lean = np.clip(.14+.60*(head_drop+.65),.10,.75)
    roll = np.clip((rel[:,3,1]-rel[:,4,1])/ear_width,-.30,.30)
    spine = smooth(np.column_stack([lean,yaw,nod,roll]),fps*.063)
    channels = [view,spine]
    for side in range(2):
        wrist = rel[:,9+side]
        elbow = rel[:,7+side]
        x = .34*wrist[:,0]+.08*(wrist[:,0]-elbow[:,0])
        height = wrist[:,1]
        release = np.clip((.28-height)/.42,0.,1.)
        # Keep the observed brief lift on a transfer even when forward motion
        # at the wrist leaves the hand below the hips on both sides of it.
        travel = np.abs(np.gradient(x))*fps
        flutter = np.maximum(0.,smooth(height,.16*fps)-height)
        lift = np.clip(.095*release+.068*np.clip(travel-.075,0.,1.)+.42*flutter,0.,.22)
        # Distinguish resting in the lap from lifting the hand again.
        lift += .62*np.maximum(0.,smooth(height,.35*fps)-height-.025)*release
        channels.append(smooth(np.column_stack([x,lift,release,elbow]),fps*.036))
    return np.column_stack(channels)


def prepare(data,shot,info,cancel):
    if (not _candidate(info) or len(shot.get('actors',()))!=1 or shot.get('held_props')
            or data.get('held_prop_mode')!='AUTO' or data.get('motion_profile')!='SIMPLIFIED'
            or data.get('block_model')!='REFERENCE' or any(data.get('cast_signature') or ())):
        return False
    row = ((shot.get('stage_roles') or {}).get('actors') or [{}])[0]
    first,end = int(shot['first'])+1,int(shot['end'])
    if row.get('role')!='principal' or row.get('first')!=first or row.get('last')!=end:
        return False
    if __package__:
        from .previs_source_joints import observations
    else:
        from previs_source_joints import observations
    fps = data['fps']
    actor = shot['actors'][0]
    pose = observations(shot,actor,(data['width'],data['height']),fps)
    coords = _pose(pose,data['height'],fps)
    if coords is None:
        return False
    measured = _measure(data,shot,cancel,coords)
    if measured is None:
        return False
    view,evidence = measured
    samples = _performance(coords,view,fps)
    # Contact changes, fastest rise, upright turn and return, with
    # near-duplicates suppressed on the source time scale.
    review = []
    velocity = np.gradient(samples[:,3])
    events = (np.argmax(samples[:,8]),np.argmax(samples[:,13]),np.argmin(velocity),
              np.argmax(velocity),np.argmin(samples[:,5]),np.argmin(samples[:,3]),np.argmax(samples[:,3]),
              np.argmin(samples[:,4]),np.argmax(samples[:,4]),0,len(samples)-1)
    for event in events:
        if all(abs(event-j)>.27*fps for j in review):
            review.append(int(event))
    shot['seated_workspace'] = dict(actor=str(actor['id']),sign=coords[-1],
            span=float(np.median(coords[-2])),evidence=evidence,
            samples=samples.round(5).tolist(),review_frames=sorted(first+x for x in review))
    return True


def install(scene,shot,actors,cam,w,h,fps):
    from . import previs_seated_workspace_scene as stage
    return stage.install(scene,shot,actors,cam,w,h,fps)
