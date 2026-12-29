"""Estimate a high-angle stance from sparse joint observations and fixed supports.

The distant camera needs independent image evidence. A portrait aspect or a
change of scale alone says nothing about the location of a subject.
"""
import json
from pathlib import Path

import numpy as np


def _runs(mask):
    v = np.diff(np.pad(mask.astype('i4'),1))
    return zip(np.flatnonzero(v==1),np.flatnonzero(v==-1))


def _roof(im):
    """A rising, textured solid against sky with a lip supporting small figures."""
    import cv2
    H,W = im.shape[:2]
    if H < 110 or W < 90:
        return
    gray = cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
    spans = list(_runs((gray>19).mean(0)>.70))
    if not spans:
        return
    x,r = max(spans,key=lambda b:b[1]-b[0])
    if not .32*H < r-x < 1.2*H or abs((x+r)*.5-W*.5)>.10*W:
        return
    frame = im[:,x:r]
    hsv = cv2.cvtColor(frame,cv2.COLOR_BGR2HSV)
    sky = cv2.inRange(hsv,(85,54,103),(132,255,255))
    if (sky[:H//6]>0).mean()<.54:
        return
    # Different chroma and height from the upper sky. Ignore white clouds.
    mat = ((sky==0)&(hsv[:,:,1]>44)&(hsv[:,:,2]>48)).astype('uint8')
    _,labels,stats,_ = cv2.connectedComponentsWithStats(mat)
    if len(stats)<2:
        return
    j = stats[1:,4].argmax()+1
    left,top,width,height,area = stats[j]
    obj = labels==j
    if (not .08*H<top<.55*H or height+top<.96*H
            or area<.22*H*(r-x) or width<.53*(r-x)):
        return
    def extent(offset):
        idx = np.where(obj[int(top+offset*height)])[0]
        return (idx[0],idx[-1]+1) if len(idx) else (0,0)
    l,u = extent(.22)
    b,e = extent(.83)
    if u-l < .4*(r-x) or e-b < (u-l)*1.07 or e-b>2.0*(u-l):
        return
    # A sustained thin horizontal ledge with localised shadow silhouettes above it.
    g = gray[:,x:r].astype(float)
    k = max(2,round(H*.012))
    best = None
    for y in range(top+int(.095*height),top+int(.54*height)):
        score = g[y]-.5*(g[y-k]+g[y+k])
        m = cv2.morphologyEx((score>19).astype('uint8')[None,:],cv2.MORPH_CLOSE,
                             np.ones((1,k+2),'uint8'))[0]
        for a,c in _runs(m):
            if (not .14*(u-l)<c-a<.64*(u-l) or a<l or c>u
                    or abs((a+c-l-u)*.5)>.24*(u-l)):
                continue
            patch = g[y-4*k:y-1,a:c]
            if not patch.size:
                continue
            dark = (patch<np.median(patch)-48)
            clusters = [(a+t,a+v) for t,v in _runs(dark.sum(0)>=max(2,k-1)) if v-t>=2]
            if not clusters or len(clusters)>3 or dark.mean()>.38:
                continue
            rank = float(np.maximum(score[a:c],0).sum())
            if best is None or rank>best[0]:
                best = (rank,a,c,y,clusters)
    if best is None:
        return
    rank,a,c,y,clusters = best
    return np.array([x+l,x+u,top,x+a,x+c,y,x+b,x+e],float)/H, [
        float((x+.5*(t+v))/H) for t,v in clusters]


def _tower(data,shot,images,cancel):
    total = shot['end']-shot['first']
    ticks = set(np.linspace(total*.38,total-1,6,dtype=int))
    hits = []
    for i,im in images(data,shot['first'],ticks,cancel):
        hit = _roof(im)
        if hit:
            hits.append(hit)
    if len(hits)<3:
        return
    loc = np.array([z[0] for z in hits])
    if np.ptp(loc,0).max()>.062:
        return
    center = np.median(loc,0)
    people = [x for _,points in hits for x in points]
    confirmed = []
    for x in sorted(people):
        cluster = [v for v in people if abs(v-x)<.012]
        if len(cluster)>=3 and (not confirmed or x-confirmed[-1]>.019):
            confirmed.append(float(np.median(cluster)))
    if not confirmed or len(confirmed)>3:
        return
    return dict(kind='tower', facade=center.tolist(), people=confirmed,
                samples=len(hits),review_frames=[shot['first']+int(k)+1 for k in sorted(ticks)])


def _support(im):
    """Measure taut high-visibility line segments, even with occluding hands."""
    import cv2
    H,W = im.shape[:2]
    mask = cv2.inRange(cv2.cvtColor(im,cv2.COLOR_BGR2HSV),(17,126,139),(40,255,255))
    segments = cv2.HoughLinesP(mask,1,np.pi/180,max(9,int(H*.10)),
                              minLineLength=.29*H,maxLineGap=.039*H)
    if segments is None or np.count_nonzero(mask)>.12*W*H:
        return
    lines=segments[:,0].astype(float)
    lines = lines[abs(lines[:,2]-lines[:,0])>.28*H]
    if not len(lines):
        return
    line=lines[np.argmax(abs(lines[:,2]-lines[:,0]))]
    if line[0]>line[2]:
        line=line[[2,3,0,1]]
    return list(line/H)


def _same_torso(a,b):
    """Use shared, measured shoulders and hips, never joined detection boxes."""
    visible=(a[:,:,2]>.4)&(b[:,:,2]>.4)
    distance=np.linalg.norm(a[:,:,:2]-b[:,:,:2],axis=2)
    trunk=[5,6,11,12]
    joint=visible[:,trunk]
    if np.count_nonzero(joint.sum(1)>=3)<5:
        return False
    shared=distance[:,trunk][joint]
    faces=distance[:,:3][visible[:,:3]]
    return bool(np.median(shared)<.025 and np.quantile(shared,.90)<.055
                and (len(faces)<4 or np.quantile(faces,.85)<.05))


def _joints(shot,w,h):
    source = Path(shot.get('pose_observations') or '')
    if not source.is_file():
        return
    n = shot['end']-shot['first']
    obs = json.loads(source.read_bytes())
    scores = []
    tracks = []
    for actor in shot.get('actors',()):
        track = np.zeros((n,17,3))
        for row in obs.get('tracks',()):
            if str(row['track']) not in map(str,actor.get('source_person_ids',())):
                continue
            p = Path(row.get('path') or '')
            if not p.is_file() or p.suffix!='.npz' or p.parent!=source.parent.parent:
                continue
            with np.load(p,allow_pickle=False) as f:
                if 'keypoints' not in f:
                    continue
                k = f['keypoints'].astype(float)
                if k.shape!=track.shape or not np.isfinite(k).all():
                    continue
                if 'observation_kind' in f:
                    k[f['observation_kind']!=1]=0.
                better = k[:,[5,6,11,12],2].sum(1)>track[:,[5,6,11,12],2].sum(1)
                track[better]=k[better]
        track[:,:,:2]/=h
        tracks.append((actor,track))
        overlap = ((track[:,[5,6,11,12],2]>.38).sum(1)>=3)
        span = np.linalg.norm(track[:,5:7,:2].mean(1)-track[:,11:13,:2].mean(1),axis=1)
        count = np.sum(overlap&(span>.24))
        if count>max(5,.21*n):
            scores.append((count,actor,track))
    if scores:
        _,actor,main=max(scores,key=lambda r:r[0])
        joined=main.copy()
        duplicates=[]
        for peer,row in tracks:
            if peer is actor or not _same_torso(main,row):
                continue
            duplicates.append(str(peer['id']))
            # Retain one complete measured pose at each exposure. A merging
            # track must never graft the closer operator's arm onto the lead.
            trunk=[5,6,11,12]
            gap=(joined[:,trunk,2]>.38).sum(1)<2
            available=gap&((row[:,trunk,2]>.38).sum(1)>=2)
            joined[available]=row[available]
        return actor,joined,duplicates


def _basis(yaw,pitch,roll):
    cs,sn = np.cos(yaw),np.sin(yaw)
    z = np.array([-sn*np.cos(pitch),-cs*np.cos(pitch),np.sin(pitch)])
    x = np.array([cs,-sn,0.])
    y = np.cross(z,x)
    return np.column_stack((x*np.cos(roll)+y*np.sin(roll),y*np.cos(roll)-x*np.sin(roll),z))


def _fit(track,aspect,fps):
    """Fit a moving perspective camera about the pelvis. Do not fit the rope
    or any bystanders as additional body joints."""
    from scipy.optimize import least_squares
    from scipy.ndimage import gaussian_filter1d
    ref = np.array([[.10,0,.712],[0,.20,.48],[0,-.20,.48],
                    [0,.095,0],[0,-.095,0],[0,.145,-.82],[0,-.145,-.82]])
    center = np.array([aspect*.5,.5])
    focal = aspect*.59
    rows = []
    ticks = []
    prior = np.array([.38,.82,-.6,1.28,aspect*.57,.59])
    weight = np.array([.086,.11,.104,.070,.038,.038])
    for i,row in enumerate(track):
        pts = row[[0,5,6,11,12,15,16]]
        if (pts[:,2]>.42).sum()<3 or max(pts[3:5,2])<.38:
            continue
        def error(v):
            yaw,pitch,roll,d,u,y=v
            xyz = ref@_basis(yaw,pitch,roll)
            uv = (xyz[:,:2]*[focal,-focal]+(np.array([u,y])-center)*d)/np.maximum(.2,d-xyz[:,2:])+center
            return np.r_[((uv-pts[:,:2])*np.clip((pts[:,2:]-.21)*2,0.,1.)).ravel(),
                         (v-prior)*weight,.052*(yaw-.69),.077*(pitch-.8)]
        fit=least_squares(error,prior,loss='soft_l1',f_scale=.055,max_nfev=14,
                          bounds=([-.18,.32,-1.35,.78,-.36,-.36],[1.91,1.4,.65,3.2,aspect+.36,1.36]))
        if np.median(abs(fit.fun[:14]))>.118:
            continue
        prior=fit.x
        rows.append(prior)
        ticks.append(i)
    if len(ticks)<max(5,.21*len(track)):
        return
    def smooth(t,r):
        m = np.array([np.interp(np.arange(len(track)),t,a)for a in np.asarray(r).T]).T
        return gaussian_filter1d(m,max(.84,.087*fps),axis=0,mode='nearest')
    cam=smooth(ticks,rows)
    if np.median(cam[:,1])<.54:
        return
    arm = track[:,10]
    good = np.where(arm[:,2]>.5)[0]
    if len(good)<4:
        return
    return cam,smooth(good,arm[good,:2]),focal



def _hands(im,wrist):
    """Observations of a second forearm entering the view from below."""
    import cv2
    h,w=im.shape[:2]
    mask=cv2.inRange(cv2.cvtColor(im,cv2.COLOR_BGR2HSV),(2,62,120),(20,205,255))
    k=max(3,int(.019*h))
    m=cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((k,k),'uint8'))
    boxes=cv2.connectedComponentsWithStats(m)[2]
    contact=[]
    for x,y,s,b,area in boxes[1:]:
        if (x<.51*w or b<.15*h or b<.7*s or area<.007*w*h
                or y+b<.73*h or y<.06*h):
            continue
        contact.append([x+.18*s,y+.06*b])
    if contact:
        point=np.array(max(contact,key=lambda p:p[1]))/h
        return point.tolist(),bool(np.linalg.norm(point-wrist)<.155)


def _samples(data,shot,images,cancel):
    n=shot['end']-shot['first']
    for i,im in images(data,shot['first'],set(range(n)),cancel):
        if im.shape[0]>360:
            import cv2
            im=cv2.resize(im,(round(im.shape[1]*360/im.shape[0]),360),interpolation=cv2.INTER_AREA)
        yield i,im


def _appearance(im,row):
    import cv2
    if min(row[5,2],row[6,2],row[11,2],row[12,2])<.36:
        return
    h,w=im.shape[:2]
    x,y=np.rint(row[[5,6,11,12],:2].mean(0)*h).astype(int)
    r=max(2,int(h*.054))
    if y<r or y>=h-r or x<r or x>=w-r:
        return
    return cv2.cvtColor(im[y-r:y+r,x-r:x+r],cv2.COLOR_BGR2LAB).mean((0,1))


def _near(data,shot,images,cancel,neighbour=None):
    w,h,fps=data['width'],data['height'],data['fps']
    obs=_joints(shot,w,h)
    if obs is None:
        return
    actor,track,duplicates=obs
    n=len(track)
    lines,arms,shirt=[],[],[]
    for i,im in _samples(data,shot,images,cancel):
        app=_appearance(im,track[i])
        if app is not None:
            shirt.append(app)
        line=_support(im)
        if line and line[2]-line[0]>.50:
            lines.append([i,*line])
        found=_hands(im,track[i,10,:2])
        if found:
            arms.append([i,*found[0],found[1]])
    if len(shirt)<4:
        return
    garment=np.median(shirt,0)
    if lines:
        # Short highlights on gloves and trim must not extend a line through an occlusion.
        groups=np.split(np.array(lines),np.where(np.diff(np.array(lines)[:,0])>max(2,.12*fps))[0]+1)
        lines=max(groups,key=len)
    supported=(len(lines)>=max(7,n*.19)
               and np.mean(np.subtract(np.array(lines)[:,3],np.array(lines)[:,1]))>.49)
    if not supported and (neighbour is None or np.linalg.norm(garment-neighbour)>38.):
        return
    fit=_fit(track,w/h,fps)
    if fit is None:
        return
    path,wrist,focal=fit
    import scipy.ndimage as ndi
    # In first person, hand-sized observations often produce phantom distant people.
    # Decline the reconstruction if another sustained face was measured.
    roles=shot['stage_roles'].get('actors',())
    for r in roles:
        if str(r['actor'])==str(actor['id']) or str(r['actor']) in duplicates:
            continue
        ev=r.get('evidence') or {}
        if (ev.get('witness') or len(ev.get('face_frames') or ())>=2
                or ev.get('face_ratio',0)>.24
                or (ev.get('feet_ratio',0)>.25 and r.get('confidence',0)>.5)):
            return
    valid = (track[:,[0,5,6,11,12],2]>.37).sum(1)>=3
    ticks = np.where(valid)[0]
    frames=[int(ticks[0]),int(ticks[-1])]
    rope=None
    if supported:
        t,*coords=np.array(lines).T
        uv=np.array([np.interp(np.arange(n),t,d)for d in coords]).T
        uv=ndi.gaussian_filter1d(uv,max(1.,fps*.064),axis=0)
        rope=dict(start=int(t[0]),end=int(t[-1]),line=uv.round(5).tolist())
        frames.extend((int(t[0]),int(t[-1])))
    hold=[p[0]for p in arms if p[3]]
    if len(hold)>max(fps*.22,n*.07):
        # Discard isolated coincidences far from the sustained interaction.
        runs=np.split(hold,np.where(np.diff(hold)>fps*.16)[0]+1)
        run=max(runs,key=len)
        hold=[int(run[0]),int(run[-1])] if len(run)>fps*.16 else []
    else:
        hold=[]
    pull=[p for p in arms if rope and rope['start']<=p[0]<=rope['end'] and (not hold or p[0]>hold[1])
          and abs(p[2]-rope['line'][p[0]][3])<.21]
    tug=[]
    if len(pull)>=fps*.15:
        run=max(np.split(np.array(pull),np.where(np.diff(np.array(pull)[:,0])>fps*.15)[0]+1),key=len)
        if len(run)>fps*.14:
            tug=[int(run[0,0]),int(run[-1,0])]
    frames+=hold+tug
    return dict(kind='ledge',joined_tracks=duplicates,actor=str(actor['id']),path=path.round(5).tolist(),focal=focal,
                wrist=wrist.round(5).tolist(),rope=rope,contact=hold,pull=tug,
                review_frames=[shot['first']+1+i for i in frames]),garment


def _eligible(shot):
    stage=shot.get('stage_roles') or {}
    return (stage.get('kind')=='unknown' and not stage.get('catwalk') and not stage.get('court')
            and not any(shot.get(k) for k in ('detail_view','held_props','vehicle_view',
                                              'vertical_view',)))


def prepare_all(data,cancel):
    """Link cuts by a persistent rope, a matched upper garment and a high platform."""
    if not all(data.get(k) for k in ('source','fps','width','height')):
        return
    if __package__:
        from .previs_prop_observation import _images
    else:
        from previs_prop_observation import _images
    shots=data.get('shots') or ()
    for i,shot in enumerate(shots):
        if ('first' not in shot or 'end' not in shot or not _eligible(shot)
                or not 12<=shot['end']-shot['first']<=data['fps']*20):
            continue
        roles=shot['stage_roles'].get('actors',())
        if shot.get('actors') and (not roles or any(
                r.get('last',shot['end'])>shot['first']+.26*(shot['end']-shot['first']) for r in roles)):
            continue
        tower=_tower(data,shot,_images,cancel)
        if not tower:
            continue
        # The exterior is observed independently, even when the previous
        # shot does not have enough trustworthy joints for a close-up.
        shot['vertical_view']=tower
        if not i:
            continue
        near=shots[i-1]
        if ('first' not in near or 'end' not in near or not _eligible(near) or not near.get('actors')
                or not 10<=near['end']-near['first']<=data['fps']*20):
            continue
        plan=_near(data,near,_images,cancel)
        if not plan:
            continue
        near['vertical_view']=plan[0]
        if i>=2:
            before=shots[i-2]
            if (before.get('actors') and _eligible(before)
                    and 9<=before['end']-before['first']<data['fps']*14):
                lead=_near(data,before,_images,cancel,plan[1])
                if lead:
                    before['vertical_view']=lead[0]


def install(scene,shot,actors,cam,w,h,fps):
    from . import previs_vertical_view_scene as playback
    return playback.install(scene,shot,actors,cam,w,h,fps)
