"""Jointly recover a missed bearer, inversion and deck angle in a short shot."""
from pathlib import Path
import numpy as np


def _vanishing_point(image):
    import cv2
    hsv = cv2.cvtColor(image,cv2.COLOR_BGR2HSV)
    band = np.uint8((hsv[:,:,0]<29)&(hsv[:,:,1]>65)&(hsv[:,:,2]>55))*255
    h,w=band.shape
    band[:h//10]=0
    band[-h//10:]=0
    lines=cv2.HoughLinesP(band,1,np.pi/360,42,minLineLength=.18*w,maxLineGap=.04*w)
    if lines is None:
        return
    sloped=[]
    for x,y,u,v in lines[:,0]:
        if abs(u-x)<w*.18:
            continue
        slope=(v-y)/(u-x)
        if .12<abs(slope)<.75:
            sloped.append((slope,y+slope*(w/2-x)))
    votes=[]
    for m,b in sloped:
        for s,t in sloped:
            if m*s<=0 or not .09<abs(s)-abs(m)<.23 or not .12*h<t-b<.35*h:
                continue
            x=(t-b)/(m-s)
            y=m*x+b
            if .44*w<abs(x)<1.62*w and -.45*h<y<.20*h:
                votes.append([x,y-h/2])
    if len(votes)>=3:
        return np.median(votes,axis=0)


def _evidence(folder,n,edge,who,data,cancel):
    import cv2
    try:
        from .previs_returning_crop import _samples
    except ImportError:
        from previs_returning_crop import _samples
    tracks=_samples(folder,n)
    if len(tracks)!=2 or who not in tracks:
        return
    alt=next(v for k,v in tracks.items() if k!=who)
    if min(alt)<edge or max(alt)<n-2 or len(alt)<2:
        return
    size=np.array([data['width'],data['height']])
    w=640
    h=round(w*size[1]/size[0])
    scale=np.array([w,h])/size
    box=np.median(list(alt.values()),axis=0)*np.tile(scale,2)
    x,y,u,v=box
    if not (.34*h<v-y<.71*h and .30<(u-x)/(v-y)<.84 and .68*h<v<.94*h):
        return
    middle=(x+u)/2
    # An independent, persistent torso below the rotating body must be
    # present before the second detector ID starts, not just at the cut.
    span=v-y
    low,high=np.rint([v-.58*span,v-.35*span]).astype(int)
    rad=int((u-x)*.18)
    left,right=int(middle)-rad,int(middle)+rad
    if left<3*rad or right>w-3*rad:
        return
    path=[];convergences=[];supported=[]
    cap=cv2.VideoCapture(str(folder/'input.mp4'))
    try:
        if abs(cap.get(cv2.CAP_PROP_FPS)-data['fps'])>.05:
            return
        for i in range(n):
            cancel()
            ok,image=cap.read()
            if not ok:
                return
            small=cv2.resize(image,(w,h),interpolation=cv2.INTER_AREA)
            if i%max(1,n//5)==0:
                vanishing=_vanishing_point(small)
                if vanishing is not None:
                    convergences.append(vanishing)
            gray=cv2.cvtColor(small,cv2.COLOR_BGR2GRAY)
            mask=np.uint8(gray<12)
            mid=mask[low:high,left:right].mean()
            adjacent=np.mean([mask[low:high,left-3*rad:left-rad].mean(),
                              mask[low:high,right+rad:right+3*rad].mean()])
            supported.append(mid>.48 and mid-adjacent>.2)
            if i<edge//2:
                continue
            # Track the inverted lower-body silhouette, which moves more
            # rapidly than texture near the shoulders during a turnover.
            first=max(0,int(middle-span))
            last=min(w,int(middle+span))
            top=np.flatnonzero((gray>5).mean(axis=1)>.45)
            if not len(top):
                return
            start=int(top[0])+2
            lower=int(v-.77*span)
            if lower<start+16:
                return
            roi=mask[start:lower,first:last]
            roi=cv2.morphologyEx(roi,cv2.MORPH_OPEN,np.ones((5,5),np.uint8))
            count,_,stats,centers=cv2.connectedComponentsWithStats(roi)
            if count<=1:
                return
            k=1+np.argmax(stats[1:,4])
            if stats[k,4]<.025*span**2:
                return
            path.append(centers[k]+[first,start])
    finally:
        cap.release()
    if np.mean(supported)<.80 or len(convergences)<3:
        return
    horizon=np.median(convergences,axis=0)
    if np.median(np.abs(np.asarray(convergences)[:,1]-horizon[1]))>.18*h:
        return
    pivot=np.array([middle,v-.75*span])
    angles=np.unwrap(np.arctan2(np.array(path)[:,0]-middle,pivot[1]-np.array(path)[:,1]))
    if not .55<abs(angles[-1]-angles[0])<2.9 or np.max(np.abs(np.diff(angles)))>.55:
        return
    return horizon/scale,box/np.tile(scale,2),angles


def _solve(shot, actor, camera, pose, evidence, body):
    from scipy.spatial.transform import Rotation
    try:
        from .previs_geometry import PARENTS, MODEL_TO_BODY
        from .previs_returning_crop import _aim
    except ImportError:
        from previs_geometry import PARENTS, MODEL_TO_BODY
        from previs_returning_crop import _aim
    horizon,box,angles=evidence
    views=camera['camera_to_world']
    f=camera['intrinsics'][0,0]
    cx,cy=camera['intrinsics'][:2,2]
    pitch=np.arctan2(-horizon[1],f)
    if not .21<pitch<.65 or np.max(abs(views[:,2,2]))>.10:
        return
    tilt=Rotation.from_rotvec(-pitch*views[0,:3,0]).as_matrix()
    views[:,:3]=tilt@views[:,:3]
    n=len(views)
    x,y,u,v=box
    span=v-y
    mid=(x+u)*.5
    axis=v-.73*span
    depth=1.50*(f*np.cos(pitch)-(axis-cy)*np.sin(pitch))/(v-axis)
    if not 3.6<depth<8.5:
        return
    basis=views[:,:3,:3]@np.diag([1.,-1.,-1.])
    floor=views[0,:3,3]+basis[0]@np.array([(mid-cx)/f,(v-cy)/f,1.])*depth
    rest=body@MODEL_TO_BODY
    bearer=np.broadcast_to(Rotation.from_euler('z',-np.sign(angles[-1])*.52).as_matrix()@MODEL_TO_BODY,
                           (24,3,3)).copy()
    side=np.sign(angles[-1])
    for s,leg,arm in ((1,1,16),(-1,2,17)):
        _aim(bearer,rest,leg,leg+3,[s*.34,-.27,-1.],1.)
        _aim(bearer,rest,leg+3,leg+6,[s*.35,.24,-1.],1.)
        _aim(bearer,rest,arm,arm+2,[s*.16-.08*side,-.87,.72],1.)
        _aim(bearer,rest,arm+2,arm+4,[.16*side,-.32,1.],1.)
    _aim(bearer,rest,3,6,[-.14*side,-.15,1.],1.)
    _aim(bearer,rest,6,9,[-.14*side,-.16,1.],1.)
    stance=np.broadcast_to(bearer,(n,24,3,3)).copy()
    for i,orientation in enumerate(stance):
        progress=i/(n-1)
        # Follow the measured direction of travel with the bearing forearms.
        for s,arm in ((1,16),(-1,17)):
            if s*side<0:
                continue
            _aim(orientation,rest,arm+2,arm+4,
                 [(.13+.42*progress)*side-.11*s,-.38,1.-.15*progress],1.)
    stable=np.broadcast_to(floor+[0.,0.,.87],(n,3)).copy()
    partner=dict(indices=pose['indices'],root_positions=stable,world_rotations=stance,block_rotations=stance)
    angles=np.r_[np.zeros(n-len(angles)),angles]
    strength=np.clip(np.linspace(-1.,1.,n)*2.2,0.,1.)
    target=np.c_[mid+.47*span*np.sin(angles),axis-.42*span*np.cos(angles)]
    roots=pose['root_positions']
    current=(basis.transpose(0,2,1)@(roots@tilt.T-views[:,:3,3])[:,:,None])[...,0]
    xy=current[:,:2]/current[:,2:]*f+[cx,cy]
    xy+=(target-xy)*strength[:,None]
    # The stabilised partner stays grounded. Inverted legs never vote for
    # support height. Use the measured arc to register the late lower body.
    ray=np.c_[(xy-[cx,cy])/f,np.ones(n)]
    roots[:]=views[:,:3,3]+(basis@ray[:,:,None])[...,0]*(depth-1.45)
    for key in ('world_rotations','block_rotations'):
        if key not in pose:
            continue
        r=pose[key]
        r[:]=tilt@r
        offset=np.zeros_like(roots)
        for j in (3,6,9,12,15):
            parent=PARENTS[j]
            offset-=r[:,parent]@(rest[j]-rest[parent])
        projected=(basis.transpose(0,2,1)@offset[:,:,None])[...,0]
        source=np.arctan2(projected[:,0],-projected[:,1])
        spin=np.clip(angles+2.5*np.gradient(angles)-source,-1.65,1.65)*strength
        r[:]=Rotation.from_rotvec(spin[:,None]*basis[:,:,2]).as_matrix()[:,None]@r
    return partner,float(floor[2]),float(pitch)


def recover(shot,folder,data,output,cancel):
    actors=shot['actors']
    n=shot['end']-shot['first']
    if (len(actors)!=1 or not 7<=n<=data['fps']*1.35 or shot.get('contact_groups')
            or shot.get('held_props') or shot.get('unrefined_camera') or shot.get('detail_proxy')):
        return
    actor=actors[0]
    if actor.get('schematic') or not actor.get('raw') or actor.get('presence'):
        return
    ids=actor.get('source_person_ids',[])
    if len(ids)!=1:
        return
    try:
        from . import previs_inverted_tail,previs_geometry
    except ImportError:
        import previs_inverted_tail,previs_geometry
    with np.load(actor['data'],allow_pickle=False) as archive:
        indices=archive['indices']
    if len(indices)<6 or not 1<=n-1-indices[-1]<=.2*data['fps']:
        return
    edge=int(indices[-1])
    evidence=_evidence(Path(folder),n,edge,str(ids[0]),data,cancel)
    if evidence is None:
        return
    previs_inverted_tail.recover(shot,folder,data,output,cancel)
    trace=actor.get('presence',{}).get('inverted_tail')
    if not trace:
        return
    with np.load(shot['camera'],allow_pickle=False) as archive:
        camera=dict(archive)
    with np.load(actor['data'],allow_pickle=False) as archive:
        pose=dict(archive)
    with np.load(Path(previs_geometry.__file__).with_name('base-bodies.npz'),allow_pickle=False) as archive:
        body=archive['joints'][int(actor['kind']=='BASE_2')]
    solved=_solve(shot,actor,camera,pose,evidence,body)
    if solved is None:
        return
    partner,ground,pitch=solved
    slot=max([0]+[int(a['id']) for s in data['shots'] for a in s['actors'] if str(a['id']).isdigit()])+1
    color=str(slot)
    for junction in (shot['end'],shot['first']):
        neighbors=[s for s in data['shots'] if s is not shot and junction in (s['first'],s['end']) and len(s['actors'])==2]
        if neighbors:
            pair={str(a.get('display_color_id',a.get('color_id',a['id']))) for a in neighbors[0]['actors']}
            match=str(actor.get('display_color_id',actor.get('color_id',actor['id'])))
            if len(pair)==2 and match in pair:
                color=next(iter(pair-{match}))
                break
    # Keep the camera one level below the job's shot folder. Source-joint,
    # floor and depth readers all use this relationship to locate evidence.
    target=Path(folder)/'borne-turn'
    target.mkdir(parents=True,exist_ok=True)
    for name,values in [('camera',camera),('flight',pose),('support',partner)]:
        np.savez_compressed(target/(name+'.npz'),**values)
    shot['unrefined_camera']=shot['camera']
    shot['camera']=str(target/'camera.npz')
    shot['ground_z']=ground
    shot['borne_turn']=dict(pitch=pitch,direction=[float(evidence[0][0]),float(np.hypot(evidence[0][1],camera['intrinsics'][0,0]))],horizon=evidence[0].tolist(),support_box=evidence[1].tolist(),
                             lower_turn=evidence[2].tolist(),flight_source=actor['data'])
    actor['data']=str(target/'flight.npz')
    actors.append(dict(id=str(slot),kind=actor['kind'],height_scale=1.,data=str(target/'support.npz'),
                       schematic=True,source_person_ids=[],color_id=str(slot),display_color_id=color,
                       quality=dict(mode='schematic_bearer',inferred_frames=n)))
