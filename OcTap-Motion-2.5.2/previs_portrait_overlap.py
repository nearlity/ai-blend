"""Measurement of interacting portraits with shared silhouette and clipped arm tracks."""
from pathlib import Path

import numpy as np


def _edge(image, head, toward):
    """Contrast across a garment edge reaching the jaw; reject isolated dark patches."""
    import cv2
    x, y, size = head[:3]
    h, w = image.shape[:2]
    if size < .38*h or y+.35*size>h:
        return None
    yy, xx = np.ogrid[:h,:w]
    side = (xx-x)*toward/size
    v = (yy-y)/size
    b,g,r = cv2.split(image.astype('f'))
    tone = .30*r + .59*g + .11*b
    face = tone[(abs(side)<.32) & (v>.03) & (v<.3)]
    if not len(face):
        return None
    dark = ((tone < np.median(face)*.80) & (abs(r-b) < 9.+.42*tone)
            & (side<.78) & (side>-.36) & (v>.07))
    mask = cv2.morphologyEx(dark.astype('uint8'),cv2.MORPH_OPEN,np.ones((5,5),'uint8'))
    top = []
    for i in np.flatnonzero((side[0]>-.10) & (side[0]<.68)):
        ramp = np.flatnonzero(np.diff(mask[:,i].astype(int))==1)+1
        for j in ramp:
            if j<6 or v[j,0]<.14 or v[j,0]>1.35:
                continue
            length = mask[j:j+int(.28*size),i]
            if len(length)<.04*size or length.mean()<.88:
                continue
            if np.mean(tone[j-6:j,i])-np.mean(tone[j:j+6,i])<10:
                continue
            top.append((i,j))
            break
    if len(top)<size*.16:
        return None
    pts=np.asarray(top)
    pts=pts[pts[:,1] < np.quantile(pts[:,1],.23)+.12*size]
    if len(pts)<.12*size:
        return None
    return np.median(pts,axis=0)
def _across(image, rear, front):
    """Find the interrupted sleeve edge closest to a second, lighter jacket."""
    import cv2
    x,y,d=rear[:3]
    h,w = image.shape[:2]
    side=np.sign(front[0]-x)
    if not side or front[1]>y+.25*d:
        return
    b,g,r=cv2.split(image.astype('f'))
    value = .30*r+.59*g+.11*b
    yy,xx=np.ogrid[:h,:w]
    u=(xx-x)*side/d
    v=(yy-y)/d
    sample=value[(np.abs(u)<.38)&(v<.35)&(v>0)]
    if not sample.size:return
    mask=((value<np.quantile(sample,.75)*.90)&(abs(r-b)<9.+.42*value)).astype('uint8')
    band = np.flatnonzero((v[:,0]>.76)&(v[:,0]<1.95))
    dim=max(3,round(.175*d))
    edge=[]
    pixels=np.flatnonzero((u[0]>-1.4)&(u[0]<1.60))[::int(side)]
    for row in band:
        dark=mask[row,pixels]
        ix=np.flatnonzero(np.diff(dark.astype(int))==1)+1
        for i in ix:
            if dim < i < len(pixels)-3*dim and dark[i-dim:i].mean()<.30 and dark[i:i+3*dim].mean()>.82:
                edge.append([pixels[i],row])
                break
    if len(edge)>dim:
        pos=np.asarray(edge)
        pos=pos[(pos[:,0]-x)*side<-.22*d]
        if len(pos)<dim*1.6:
            return
        start=np.median(pos,axis=0)
        if np.std(pos[:,0])<.33*d:
            return start

def _trace(records,n,fps,default=None):
    from scipy.ndimage import gaussian_filter1d, median_filter
    if not records:
        return np.broadcast_to(default,(n,len(default))).copy()
    ticks=sorted(records)
    raw=median_filter([records[i] for i in ticks],size=(3,1),mode='nearest')
    value=np.stack([np.interp(np.arange(n),ticks,col) for col in raw.T],axis=1)
    return gaussian_filter1d(value,.075*fps,axis=0,mode='nearest')


def _longest(valid, fps):
    """Discard isolated confirmations, including the tails of unrelated cuts."""
    ticks=np.flatnonzero(valid)
    result=np.zeros_like(valid,dtype=bool)
    if ticks.size:
        run=max(np.split(ticks,np.flatnonzero(np.diff(ticks)>.42*fps)+1),key=len)
        if len(run)>=max(3,.13*fps) and np.ptp(run)>=.38*fps:
            result[run[0]:run[-1]+1]=True
    return result


def measurements(tracks,obs,images,faces,fps):
    from scipy.ndimage import gaussian_filter1d
    rear,front=tracks
    n=len(rear)
    h,w=next(iter(images.values())).shape[:2]
    tilted=np.abs(front[:,3])>1.10
    sideways=tilted.mean()>.54
    cue=[{},{}]
    inverted=np.zeros(n,bool)
    for i,rows in faces.items():
        if not rows:
            continue
        for role,p in enumerate((rear[i],front[i])):
            near=[np.asarray(r) for r in rows if np.linalg.norm(r[:2]-p[:2])<.56*r[2]
                  and r[5]>.73 and r[2]>.16*h]
            if not near:
                continue
            sense=p[3] if role and sideways and tilted[i] else 0.
            direct=next((r for r in near if abs(r[3]-sense)<.86),None)
            reverse=next((r for r in near if abs(r[3]-np.pi)<.65),None)
            if (role and not sideways and reverse is not None and reverse[1]>.50*h
                    and reverse[5]>.805 and (direct is None or reverse[5]>direct[5]+.025)):
                inverted[i]=True
                direct=reverse
            if direct is not None:
                cue[role][i]=direct[:5]
    if any(len(row)<max(4,n*.075)for row in cue):
        return
    turned=_longest(inverted,fps)
    if not turned.any():
        cue[1]={i:p for i,p in cue[1].items() if not inverted[i]}
    if not cue[1]:
        return
    # Resolve roll before smoothing. At a turnover the shoulder line leaves
    # the crop during the transition. Interpolate only between tracked faces.
    if turned.any():
        sign=-np.sign(np.median(front[:,0]-rear[:,0]))
        for i,p in list(cue[1].items()):
            if inverted[i] and turned[i]:
                p=p.copy()
                p[3]=sign*np.pi+(p[3]-np.pi)
                cue[1][i]=p
            elif inverted[i] or turned[i]:
                del cue[1][i]
    far,near=[_trace(row,n,fps) for row in cue]
    if sideways:
        near[:,3]=front[:,3]
    if turned.any():
        near[:,3]=gaussian_filter1d(near[:,3],.19*fps,mode='nearest')
    arm=_longest((tilted if sideways else turned),fps) if (sideways or turned.any()) else turned
    jaw=near[:,:2]+.43*near[:,2,None]*np.stack([-np.sin(near[:,3]),np.cos(near[:,3])],axis=1)
    # The guiding elbow and hand must belong to a single tracked arm.
    wrist=obs[0,:,9:11]
    credible=(wrist[:,:,2]>.54)&(np.linalg.norm(wrist[:,:,:2]-jaw[:,None],axis=2)<near[:,None,2]*.77)
    support=credible & arm[:,None] & (obs[0,:,7:9,2]>.42)
    lead=int(support.sum(0).argmax())
    hooked=support[:,lead].sum()>=.20*fps
    edge={}
    across={}
    for i,im in images.items():
        if arm[i]:
            continue
        side=np.sign(rear[i,0]-front[i,0])
        pt=_edge(im,near[i],side)
        if pt is not None:
            edge[i]=pt
        pt=_across(im,rear[i],front[i])
        if pt is not None:
            across[i]=pt
    def extent(obs):
        return _longest(np.isin(np.arange(n),list(obs)),fps)
    occluded=extent(edge)
    crossed=extent(across)
    held=hooked and (sideways or turned.any())
    close=(occluded.sum()>.57*n and np.median(near[:,2])>.44*h
           and np.median(far[:,2])>.31*h and not np.any(arm)
           and np.mean(obs[1,:,9:11,2]>.5)<.12)
    if not held and not close:
        return
    if close:
        crossed[:]=False
    else:
        occluded[:]=False
    near[:,0:2]=np.where(turned[:,None],near[:,0:2],front[:,:2])
    far[:,:2]=rear[:,:2]
    if not close:
        near[:,2]=np.maximum(front[:,2],np.minimum(near[:,2],h*.47))
        far[:,2]=np.minimum(.86*near[:,2],np.maximum(rear[:,2],far[:,2]))
    else:
        near[:,2]=np.minimum(near[:,2],h*.61)
        far[:,2]=np.minimum(far[:,2],near[:,2]*.80)
    for pose in (near,far):
        pose[:,2]=gaussian_filter1d(pose[:,2],.21*fps,mode='nearest')
        pose[:,4]=gaussian_filter1d(pose[:,4],.15*fps,mode='nearest')
    edgepos=_trace(edge,n,fps,[0.,0.])
    crosspos=_trace(across,n,fps,[0.,0.])
    if close:
        lead=int(np.sum(wrist[:,:,2]>.52,axis=0).argmax())
    mask=wrist[:,lead,2]>.52
    if close and mask.sum()<.15*n:
        return
    el=obs[0,:,7+lead]
    ok=(el[:,2]>.47)
    elbow=_trace({i:el[i,:2] for i in np.flatnonzero(ok)},n,fps,[0.,0.])
    endpoint=_trace({i:wrist[i,lead,:2]for i in np.flatnonzero(mask if close else (mask & credible[:,lead]))},
                    n,fps,[0.,0.])
    if not close:
        endpoint=np.where(arm[:,None],.55*jaw+.45*endpoint,endpoint)
    def weight(x):
        return gaussian_filter1d(x.astype(float),.105*fps,mode='nearest')
    return dict(far=far,near=near,arm=weight(arm),occluded=weight(occluded),
                crossed=weight(crossed),edge=edgepos,across=crosspos,
                lead=np.full(n,lead),elbow=elbow,endpoint=endpoint,
                close=np.full(n,close))

def _entry(result, shot, location, images, factor, fps):
    """Keep a measured arrival before a name swap, even if the close faces merge."""
    if __package__:
        from .previs_frame_continuity import _observations
    else:
        from previs_frame_continuity import _observations
    from scipy.ndimage import gaussian_filter1d
    near,far=result['near'],result['far']
    h,w=next(iter(images.values())).shape[:2]
    size=near[0,2]
    if min(near[0,0],w-near[0,0])>size*.75 or abs(near[0,3])>.40:
        return
    raw=_observations(location,shot.get('continuity_fragments',()),len(near),fps)
    rows=[s for s in raw if s['reliable'][0] and np.linalg.norm(s['center'][0]/factor-near[0,:2])<.65*size]
    if len(rows)!=1:
        return
    src=rows[0]
    centers=src['center']/factor
    breaks=np.flatnonzero((np.linalg.norm(np.diff(centers,axis=0),axis=1)>.85*size)|~src['reliable'][1:])
    if not len(breaks):
        return
    last=int(breaks[0])
    if (not .28*fps<last<1.75*fps or abs(centers[last,0]-centers[0,0])<1.4*size
            or centers[last,1]<.58*h or centers[last,1]-centers[last-2,1]<.27*size):
        return
    side=np.sign(centers[last,0]-centers[0,0])
    # A dark cropped torso is still visible at the bottom. Use its contour
    # for the gap only when the same person reappears below the second face.
    end=next((i for i in sorted(images) if i>last+fps*.36 and near[i,1]>h*.50
              and abs(near[i,3])>1.25),None)
    if end is None or end-last>1.15*fps:
        return
    border={}
    for i,im in images.items():
        if not last<i<end:
            continue
        band=im[h//2:,w//5:4*w//5,:].astype(float)
        dark=(band.max(2)<62.)&(np.ptp(band,axis=2)<22.)
        lines=np.flatnonzero(dark.mean(1)>.41)
        if len(lines)>=.045*h:
            border[i]=max(h*.96,h//2+lines[0]+.48*size)
    if len(border)<2:
        return
    end=min(len(near)-1,end+round(.20*fps))
    ticks=np.arange(last+1)
    points=src['body'][ticks,:,:2]/factor
    eyes=points[:,1]-points[:,2]
    path=near[:end+1,:2].copy()
    path[ticks]=centers[ticks]
    # A visible ear and foreshortened eyes locate the skull centre in
    # profile more accurately than the centroid of the frontal landmarks.
    ears=src['body'][ticks,3:5]
    for i in ticks:
        if (ears[i,:,2].max()>.56 and ears[i,:,2].min()<.47 and abs(eyes[i,0])<.34*size):
            ear=ears[i,ears[i,:,2].argmax(),:2]/factor
            if .38*size<(centers[i,0]-ear[0])*side<1.35*size:
                path[i,0]=.5*(ear[0]+points[i,0,0])
    gap=np.arange(last+1,end)
    path[gap,0]=np.interp(gap,[last,end],path[[last,end],0])
    path[gap,1]=np.interp(gap,[last,*border,end],[path[last,1],*border.values(),path[end,1]])
    near[:end,:2]=gaussian_filter1d(path,.055*fps,axis=0,mode='nearest')[:-1]
    roll=np.clip(np.arctan2(eyes[:,1],eyes[:,0]),-.75,.75)
    turn=np.interp(np.arange(end+1),[0,*ticks[1:],last+3,end],[0.,*roll[1:],side*1.27,near[end,3]])
    near[:end,3]=gaussian_filter1d(turn,.075*fps,mode='nearest')[:-1]
    near[:last,4]=np.clip((points[:-1,0,0]-centers[:last,0])*2.0/size,-.7,.7)
    result['arm'][:end]=np.clip((np.arange(end)-end+.33*fps)/(.33*fps),0.,1.)

    separate=[s for s in raw if s is not src and s['reliable'][0]
              and np.linalg.norm(s['center'][0]/factor-far[0,:2])<size*.65]
    if len(separate)==1:
        other=separate[0]
        points=other['center'][:last+1]/factor
        ids=np.flatnonzero(other['reliable'][:last+1] & ((points[:,0]-centers[ticks,0])*side>.40*size))
        if len(ids)>=.25*fps:
            bounds=other['boxes'][:last+1]/factor
            boxes=.5*(bounds[:,0]+bounds[:,2])
            points[:,0]=.44*points[:,0]+.56*boxes
            lane=np.stack([np.interp(ticks,ids,p[ids])for p in points.T],axis=1)
            # Until the foreground head clears, the same landmark cannot
            # also move the rear actor. Hold its last independent bearing.
            release=min(end,last+max(3,round(.36*fps)))
            far[ticks,:2]=lane
            if release>last:
                alpha=np.linspace(0.,1.,release-last,endpoint=False)[:,None]
                alpha=alpha**2*(3.-2.*alpha)
                far[last:release,:2]=(1.-alpha)*lane[-1]+alpha*far[last:release,:2]
    source=src['body'][:last+1]
    wrists=source[:,9:11,:2]/factor
    merged=np.linalg.norm(wrists[:,0]-wrists[:,1],axis=1)<.10*size
    merged&=source[:,9:11,2].min(1)>.37
    bridge={}
    for i in np.flatnonzero(merged):
        p=wrists[i].mean(0)
        delta=(p-centers[i])/size
        if not -.95<side*delta[0]<-.24 or abs(delta[1])>.80:
            continue
        elbow=source[i,7:9]
        elbow=elbow[elbow[:,2].argmax(),:2]/factor
        x,y=np.rint((p+elbow)*.5).astype(int)
        image=images[min(images,key=lambda t:abs(t-i))]
        if 5<x<w-5 and 5<y<h-5 and np.median(image[y-5:y+5,x-5:x+5])>43:
            bridge[i]=np.r_[p,elbow]
    if len(bridge)>=.13*fps and np.ptp(list(bridge))>=.25*fps:
        trail=_trace(bridge,len(near),fps)
        active=(np.arange(len(near))>=min(bridge)) & (np.arange(len(near))<=max(bridge))
        result['bridge']=gaussian_filter1d(active.astype(float),.065*fps)
        result['catch']=trail

def _reverse_grip(obs, far, near, lead, fps):
    """A turning shoulder line and two measured wrists must agree."""
    a,b=obs
    side=1 if np.median(near[:,0]-far[:,0])>0 else 0
    hands=a[:,9+lead]
    other=b[:,9+side]
    scale=far[:,2]
    sight=(a[:,1:3,2].min(1)>.52) & (np.linalg.norm(a[:,1,:2]-a[:,2,:2],axis=1)<.13*scale)
    turn=(a[:,5:7,2].min(1)>.48) & (a[:,6,0]-a[:,5,0]>.62*scale)
    match=(hands[:,2]>.49) & (other[:,2]>.48)
    match&=np.linalg.norm(hands[:,:2]-other[:,:2],axis=1)<.95*scale
    match&=np.linalg.norm(hands[:,:2]-near[:,:2],axis=1)<2.25*scale
    span=np.flatnonzero(sight & match)
    if len(span)<.16*fps or np.ptp(span)>.95*fps or np.sum(turn[span])<2:
        return {}
    from scipy.ndimage import gaussian_filter1d
    grip=np.zeros(len(a))
    grip[span[0]:span[-1]+1]=1.
    mask=(np.arange(len(a))>=span[0]-3)&(np.arange(len(a))<=span[-1]+3)
    anchors={i:np.r_[hands[i,:2],other[i,:2],a[i,7+lead,:2],b[i,7+side,:2]]
             for i in np.flatnonzero(mask & match)}
    return dict(back=gaussian_filter1d(grip,.094*fps,mode='nearest'),hold=_trace(anchors,len(a),fps))

def _handoff(result, shot, location, factor, fps):
    if __package__:
        from .previs_frame_continuity import _observations
    else:
        from previs_frame_continuity import _observations
    n=len(result['arm'])
    tracks=_observations(location,shot.get('continuity_fragments',()),n,fps)
    x,y=result['far'],result['near']
    spread=np.linalg.norm(y[:,:2]-x[:,:2],axis=1)/x[:,2]
    overlap=(result['arm']<.25)&((result['crossed']<.95)|(spread>1.76))
    if not overlap.any():
        return
    paths=[]
    for a in tracks:
        for b in tracks:
            if a is b:
                continue
            visible=overlap & a['reliable'] & b['reliable']
            seen=np.linalg.norm(a['center']/factor-x[:,:2],axis=1)<.76*x[:,2]
            seen&=np.linalg.norm(b['center']/factor-y[:,:2],axis=1)<1.10*y[:,2]
            if np.sum(seen & visible)<.18*fps:
                continue
            pair=np.stack([a['body'],b['body']])
            pair[..., :2]/=factor
            pair[:,~(visible&seen)]=0.
            cues=_reverse_grip(pair,x,y,int(result['lead'][0]),fps)
            if cues:
                paths.append(cues)
    if len(paths)==1:
        result.update(paths[0])

def observe(shot, location, out, w, h, fps, cancel, wardrobe):
    """Additional CPU witnesses for a resolved portrait pair only."""
    import cv2
    if __package__:
        from . import previs_dim_faces as fd, previs_source_joints as src
    else:
        import previs_dim_faces as fd, previs_source_joints as src
    actors=shot.get('actors',())
    if (len(actors)!=2 or shot.get('held_props') or shot.get('grasp_segments')
            or any(g.get('construction_ranges') for g in shot.get('contact_groups',()))
            or any((r.get('continuity_subject') or {}).get('kind')!='portrait_pair' for r in actors)):
        return
    pair=sorted(actors,key=lambda r:str(r.get('display_color_id'))!=str(wardrobe.get('light')))
    if [str(r.get('display_color_id')) for r in pair]!=[str(wardrobe.get(t)) for t in ('light','dark')]:
        return
    n=shot['end']-shot['first']
    if n<.65*fps or n>14*fps or w<=0 or h<=0:
        return
    factor=w/384.
    tracks=[]
    for actor in pair:
        with np.load(actor['continuity_subject']['path']) as saved:
            target=saved['targets'][:,:4].copy()
        if len(target)!=n or target.shape!=(n,4) or not np.isfinite(target).all():
            return
        target[:,:3]/=factor
        tracks.append(target)
    obs=np.stack([src.observations(shot,actor,(w,h),fps) for actor in pair])
    if np.mean(obs[:,:,13:17,2]>.55)>.015 or np.sum(obs[0,:,9:11,2]>.52)<.15*fps:
        return
    obs[...,:2]/=factor
    detector=fd._face_detector()
    if detector is None:
        return
    faces={}
    images={}
    cap=cv2.VideoCapture(str(location/'input.mp4'))
    try:
        for i in range(n):
            if i%12==0:
                cancel()
            if not cap.grab():
                return
            if i%max(1,round(fps/8)) and i!=n-1:
                continue
            ok,frame=cap.retrieve()
            if not ok:
                return
            im=cv2.resize(frame,(384,round(h/factor)),interpolation=cv2.INTER_AREA)
            images[i]=im
            turns=[0]
            if pair[1]['continuity_subject'].get('sideways'):
                turns.append(int(np.sign(tracks[1][i,3])) or 1)
            elif tracks[1][i,1]>.40*len(im):
                turns.append(2)
            rows=[]
            for t in turns:
                for r in fd._detect(detector,np.ascontiguousarray(np.rot90(im,t))):
                    x,y=r[:2]
                    if t==1:
                        r[:2]=[im.shape[1]-y,x]
                    elif t==-1:
                        r[:2]=[y,len(im)-x]
                    elif t==2:
                        r[:2]=[im.shape[1]-x,len(im)-y]
                    r[3]+=t*np.pi/2
                    rows.append(r)
            faces[i]=sorted(rows,key=lambda r:-r[5])
    finally:
        cap.release()
    result=measurements(tracks,obs,images,faces,fps)
    if result is None:
        return
    sideways=bool(pair[1]['continuity_subject'].get('sideways'))
    if sideways:
        _entry(result,shot,location,images,factor,fps)
    elif np.any(result['arm']) and np.any(result['crossed']):
        _handoff(result,shot,location,factor,fps)
    path=out/'portrait-overlap.npz'
    np.savez_compressed(path,**result)
    for i,actor in enumerate(pair):
        actor['continuity_subject']['overlap']=dict(path=str(path),front=bool(i),factor=factor,sideways=sideways)

def _grip_window(data, fps):
    """A single foreground arrival with a common wrist and a visible rising sleeve."""
    if 'bridge' not in data or 'catch' not in data or 'hold' in data or np.any(data['close']):
        return
    bridge=data['bridge']
    lead=data['lead']
    if (not len(lead) or lead[0] not in (0,1) or np.any(lead!=lead[0])
            or not np.isfinite(bridge).all() or np.any((bridge<0)|(bridge>1))):
        return
    measured=np.flatnonzero(bridge>.80)
    if len(measured)<max(3,.16*fps) or np.any(np.diff(measured)!=1):
        return
    near=data['near'][measured]
    sleeve=data['catch'][measured]
    if not np.isfinite(sleeve).all() or np.any(near[:,2]<=0.):
        return
    delta=(sleeve[:,:2]-near[:,:2])/near[:,2:3]
    arm=(sleeve[:,2:4]-sleeve[:,:2])/near[:,2:3]
    side=2*lead[0]-1
    if (not np.isfinite(delta).all() or np.median(abs(delta[:,1]))>.82
            or np.median(side*delta[:,0])>-.18 or np.median(side*arm[:,0])<.10
            or np.median(arm[:,1])<.25):
        return
    # Roll the collar into the action before flexion. Keep it turned until the
    # forearm clears the other actor. Never overlap a separate observed hold.
    span=max(1,round(.26*fps))
    extended=np.pad(bridge,span,mode='edge')
    engage=np.maximum.reduce([extended[i:i+len(lead)] for i in range(span+2)])
    engage=np.convolve(np.pad(engage,2,mode='edge'),[1/16,4/16,6/16,4/16,1/16],'valid')
    active=engage>.001
    if np.any((data['arm']+data['crossed']+data['occluded'])[active]>.01):
        return
    return engage, side*(1.-np.maximum(0.,1.-engage)**1.8)


def _grip_clear(rig, rest, front, rear, data, window, cameras, K, factor):
    """Keep the reach only if the real block hand clears both actors and meets the cue."""
    from .previs_contact_gap import _bounds
    from .previs_deck_contact import _positions, _skin
    from .previs_detail_hand import _rig_points, _hand_shape
    from .previs_exchange_clearance import _clearance
    _,v,w=_rig_points({'armature':rig,'objects':rig.children})
    side=int(data['lead'][0])
    sh,el=16+side,18+side
    labels=w.argmax(1)
    labels[np.isin(labels,(3,6,9))]=0
    tags=sorted(set(labels))
    if tags!=[0,1,2,4,5,15,16,17,18,19]:
        return False
    template=dict(vertices=v,weights=np.eye(w.shape[1])[labels])
    checked=np.flatnonzero(window[0]>.001)
    visible=data['bridge'][checked]>.80
    def shells(take):
        pose,root=take
        joints=_positions(pose[checked],root[checked],rest)
        mesh=_skin(pose[checked],joints,rest,(v,w))
        return joints,_bounds(mesh,template)
    _,(c,a,h)=shells(front)
    joints,(x,b,g)=shells(rear)
    head=tags.index(15)
    upper,lower=tags.index(sh),tags.index(el)
    own=[i for i in range(len(tags)) if i not in (upper,lower)]
    distances=[]
    for i in range(len(checked)):
        gaps=_clearance(x[i:i+1],b[i:i+1],g,c[i],a[i],h)[0]
        # Both heads are spheres. Their bounding boxes overlap first.
        gaps[:,head]=np.linalg.norm(np.maximum(abs(np.einsum('nij,nj->ni',b[i],c[i,head]-x[i]))-g,0.),axis=1)-h[head,0]
        gaps[head,:]=np.linalg.norm(np.maximum(abs(np.einsum('nij,nj->ni',a[i],x[i,head]-c[i]))-h,0.),axis=1)-g[head,0]
        gaps[head,head]=np.linalg.norm(x[i,head]-c[i,head])-g[head,0]-h[head,0]
        if not np.isfinite(gaps).all() or np.min(gaps)<.001:
            return False
        # Exclude only the mounting end of the upper arm against its own chest.
        centers=x[i:i+1,[upper,lower]].copy()
        axes=b[i:i+1,[upper,lower]]
        radius=g[[upper,lower]].copy()
        hit=_clearance(centers,axes,radius,x[i,own],b[i,own],g[own])[0]
        reach=centers[0,0]-joints[i,sh]
        trim=min(.11,.40*np.linalg.norm(joints[i,el]-joints[i,sh]))
        part=.5*np.clip(trim+radius[0,0]-np.linalg.norm(reach),0.,radius[0,0])
        centers[0,0]+=part*_unit(reach)
        radius[0,0]-=part
        hit[0,0]=_clearance(centers[:,:1],axes[:,:1],radius[:1],x[i,:1],b[i,:1],g[:1])[0,0,0]
        if not np.isfinite(hit).all() or hit.min()<0.:
            return False
        distances.append(gaps[lower,0])
    if np.median(np.asarray(distances)[visible])>.025:
        return False
    witness=checked[visible]
    end=_hand_shape(rest,v,w,side)['end']
    tips=joints[visible,el]+rear[0][witness,el]@(end-rest[el])
    camera=cameras[witness]
    xyz=np.einsum('nji,nj->ni',camera[:,:3,:3],tips-camera[:,:3,3])*[1.,-1.,-1.]
    if np.min(xyz[:,2])<=0.:
        return False
    image=(xyz[:,:2]/xyz[:,2:]*K[witness][:,[0,1],[0,1]]+K[witness,:2,2])/factor
    err=np.linalg.norm(image-data['catch'][witness,:2],axis=1)/data['near'][witness,2]
    return bool(np.max(err)<.45 and np.median(err)<.24
                and np.all(xyz[:,2]<np.linalg.norm(c[visible,head]-camera[:,:3,3],axis=1)))


def _transport(poses, local, valid):
    """Parallel-transport the roll through rapid bends and recover the old exit frame."""
    rows=np.flatnonzero(valid)
    if not rows.size:
        return
    first=max(0,rows[0]-1)
    last=min(len(poses)-1,rows[-1]+1)
    previous=poses[first]
    axes=poses@_unit(local)
    end=poses[last]
    trace=[]
    for i in range(first+1,last+1):
        a,b=axes[i-1:i+1]
        if a@b<-.90:
            return
        x,y,z=np.cross(a,b)
        k=np.array([[0.,-z,y],[z,0.,-x],[-y,x,0.]])
        previous=(np.eye(3)+k+k@k/(1.+a@b))@previous
        trace.append(previous)
    align=end@previous.T
    normal=np.array([align[2,1]-align[1,2],align[0,2]-align[2,0],align[1,0]-align[0,1]])
    angle=np.arctan2(normal@axes[last],np.trace(align)-1.)
    for i,frame in enumerate(trace,first+1):
        x,y,z=axes[i]
        k=np.array([[0.,-z,y],[z,0.,-x],[-y,x,0.]])
        theta=angle*(i-first)/(last-first)
        poses[i]=(np.eye(3)+np.sin(theta)*k+(1.-np.cos(theta))*k@k)@frame


def _rim(side, level, base, top, upper, lower, shoulder, endpoint, joint, vertical):
    """Swing in front of the chest before folding the forearm across it."""
    level=1.-(1.-level)**2.1
    along=1.-(1.-level)**2
    bend=level
    aim=base@np.array([side*.020,-.21,.977])
    start=_unit(joint-shoulder)+top[:,0]*(0.16*side)
    first=(1.-along)*start+along*aim
    elbow=shoulder+upper*_unit(first)
    toward=_unit(endpoint-elbow)
    start=_unit(vertical-joint)
    mid=base@np.array([side*.54,-.33,.78])
    second=(1.-bend)**2*start+2.*bend*(1.-bend)*mid+bend**2*toward
    return elbow,elbow+lower*_unit(second)


def _unit(point):
    return point/max(1.e-9,np.linalg.norm(point))


def _turn(roll, yaw):
    s,c=np.sin(roll),np.cos(roll)
    a,b=np.sin(yaw),np.cos(yaw)
    return np.array([[c*b,s,c*a],[-s*b,c,-s*a],[-a,0.,b]])



def fit(rig, actor, indices, matrices, roots, cameras, K, rest, fps):
    info=actor['continuity_subject']['overlap']
    with np.load(info['path']) as z:
        data={key:z[key][indices] for key in z.files}
    role=info['front']
    def take(front, window=None, turn=0.):
        return _solve(rig,front,info,data,indices,matrices,cameras,K,rest,window,turn)
    if not role and info['sideways'] and 'bridge' in data:
        window=_grip_window(data,fps)
        if window is not None:
            front=take(True)
            # Keep the smallest shoulder turn that clears the complete approach.
            for turn in np.deg2rad((55.,60.,65.,70.)):
                rear=take(False,window,turn)
                if _grip_clear(rig,rest,front,rear,data,window,cameras,K,info['factor']):
                    return rear
    return take(role)


def _solve(rig, role, info, data, indices, matrices, cameras, K, rest, window, twist):
    from . import base_bodies
    from .previs_deck_contact import _positions
    from .previs_detail_hand import _axes, _align, _elbow, _hand_shape, _rig_points
    from .previs_portrait_framing import frame_roots
    near=data['near']
    far=data['far']
    face=(near if role else far).copy()
    width=rig.get('octap_previs_head_width',.215)
    center=np.asarray(rig['octap_previs_head_center'])@base_bodies.MODEL_TO_BODY
    factor=info['factor']
    direction=np.sign(np.median(far[:,0]-near[:,0]))
    arm,cover,cross=data['arm'],data['occluded'],data['crossed']
    lens=K[:,0,0]*width/factor
    depth= np.maximum(.60,lens/near[:,2])
    tilted=np.clip((2.4-np.abs(near[:,3]))/.60,0.,1.)*arm
    spread=np.linalg.norm(near[:,:2]-far[:,:2],axis=1)/far[:,2]
    crossed=np.clip((2.-spread)*3.,0.,1.)*cross
    cross=np.minimum(cross,crossed)
    gap=.23+tilted*.13+cover*.025+cross*.115
    if info['sideways']:
        gap+=.19*(1.-arm)
    actual=depth if role else np.maximum(depth+gap,lens/far[:,2])
    back=data.get('back',np.zeros(len(indices)))
    if 'bridge' in data:
        actual+=.045*data['bridge'] if role else -.10*data['bridge']
    face[:,2]=K[:,0,0]*width/actual
    face[:,:2]*=factor
    basis=cameras[:,:3,:3]
    along=face[:,3].copy()
    yaw=face[:,4].copy()
    if role:
        along+=np.sign(along)*arm*(2.18-np.abs(along))*.48
        along=(1.-tilted)*along+tilted*np.sign(along)*1.30
        along+=direction*(.64*cross+.15*cover)
        yaw=direction*(.35*cross+.22*cover)-np.sign(along)*tilted*1.03
    else:
        along-=np.clip((near[:,0]-far[:,0])/far[:,2],-1.,1.)*.25*arm
        yaw=(2*data["lead"]-1)*(.80+.61*np.clip(np.abs(near[:,0]-far[:,0])/far[:,2]-.9,0.,1.))*arm-direction*(.16*cross+.12*cover)
    if not role:
        turn=1.94*(2*data['lead']-1)*back
        yaw=yaw*(1.-back)+.68*turn
        face[:,4]=face[:,4]*(1.-back)+turn
        if window is not None:
            engage,follow=window
            # Protract the lead shoulder and rotate the chest into the hold.
            yaw+=follow*twist
            along-=follow*.55
        elif 'bridge' in data:
            yaw+=(2*data['lead']-1)*data['bridge']*.45
    body= basis@np.array([_turn(r,t) for r,t in zip(along,yaw)])
    pose=np.broadcast_to(body[:,None],matrices.shape).copy()
    if np.any(data['close']):
        pose=(body@matrices[:,9].transpose(0,2,1))[:,None]@matrices
        pose[:,[0,3,6,9,12,13,14]]=body[:,None]
    if window is not None:
        slot=13+int(data['lead'][0])
        pose[:,slot]=body@np.array([_turn(0.,0.48*t) for t in follow])
    pose[:,15]=basis@np.array([_turn(p[3],1.1*p[4]) for p in face])
    position=frame_roots(pose,rest,center,width,face,cameras,K)
    world=_positions(pose,position,rest)
    _,vertices,weights=_rig_points({'armature':rig,'objects':rig.children})
    if window is not None:
        # Place the arm centre in front of the chest using actual shell depths.
        # The leading singular direction is the forearm length, not its depth.
        tag=weights.argmax(1)
        chest=vertices[np.isin(tag,(0,3,6,9))]
        sleeve=vertices[tag==18+int(data['lead'][0])]
        axes=np.linalg.svd(sleeve-sleeve.mean(0),full_matrices=False)[2]
        clearance=.5*(np.ptp(chest[:,2])+np.ptp(sleeve@axes[1]))+.025*width
        rim=depth+.045*data['bridge']-clearance
    for side in range(2):
        sh,el=16+side,18+side
        ax=1.-2*side
        end=_hand_shape(rest,vertices,weights,side)['end']
        upper=rest[el]-rest[sh]
        lower=end-rest[el]
        l1,l2=np.linalg.norm(upper),np.linalg.norm(lower)
        for i,cam in enumerate(cameras):
            mat=body[i]
            shoulder=world[i,sh]
            elbow=shoulder+mat@np.array([.084*ax,-.296,.030])
            wrist=elbow+mat@np.array([.042*ax,-.37,.050])
            def lift(uv,z):
                xy=(uv*factor-K[i,:2,2])/K[i,[0,1],[0,1]]
                return cam[:3,3]+basis[i]@(np.array([xy[0],-xy[1],-1])*z)
            def aim(p,z,pole=None,t=1.):
                nonlocal elbow,wrist
                if t>0:
                    wrist=wrist*(1.-t)+t*lift(p,z)
                    if pole is not None:
                        elbow=elbow*(1.-t)+t*pole
            near_z=depth[i]-.22+cover[i]*.03
            if role and ax==direction:
                aim(data['edge'][i]+np.array([-.06*direction,.02])*near[i,2],near_z,
                    shoulder+basis[i]@np.array([direction*.16,-.31,.07]),cover[i])
                aim(data['across'][i],near_z,
                    shoulder+basis[i]@np.array([-.21*direction,-.27,.27]),cross[i])
            if not role and side==data['lead'][i]:
                point=data['endpoint'][i]
                pole=lift(data['elbow'][i],(1-tilted[i])*(actual[i]-.17)+tilted[i]*(depth[i]-.46))
                if 'bridge' in data:
                    p=data['catch'][i]
                    if window is None:
                        aim(p[:2],near_z,lift(p[2:],near_z+.05),data['bridge'][i])
                    elif data['bridge'][i]>0.:
                        joint,vertical=_elbow(shoulder,wrist,elbow,l1,l2)
                        elbow,wrist=_rim(ax,data['bridge'][i],basis[i],mat,l1,l2,shoulder,
                                         lift(p[:2],rim[i]),joint,vertical)
                aim(point,near_z,pole,arm[i])
                aim(point,actual[i]-.26,pole,cover[i])
                aim(data['across'][i]+np.array([-direction*.34,-.29])*far[i,2],depth[i]-.035,shoulder+basis[i]@np.array([direction*.17,-.29,.03]),cross[i])
                elbow=elbow*(1.-tilted[i])+tilted[i]*(shoulder+basis[i]@np.array([ax*.24,-.165,.15]))
            active=ax==direction if role else side==data['lead'][i]
            changing=0.
            if active:
                if 'hold' in data:
                    hold=data['hold'][i]
                    anchor=hold[2:4] if role else hold[:2]
                    bend=hold[6:8] if role else hold[4:6]
                    aim(anchor,depth[i]-(.21 if role else .035),lift(bend,depth[i]),back[i])
                changing=cross[i] if role else max(arm[i],cross[i])
                if window is None and not role and 'bridge' in data:
                    changing=max(changing,data['bridge'][i])
                changing=max(changing,back[i])
            if 0<changing<1:
                arc=4*changing*(1.-changing)
                elbow+=mat@np.array([.34*ax,-.04,.12])*arc
                wrist+=mat@np.array([.10*ax,0.,.25])*arc
            delta=wrist-shoulder
            margin=.325*(l1+l2)
            if np.linalg.norm(delta)<margin:
                wrist=shoulder+delta*(margin/max(1.e-7,np.linalg.norm(delta)))
            elbow,wrist=_elbow(shoulder,wrist,elbow,l1,l2)
            # The upper arm is a box with a recessed pivot. When reaching
            # past the chest, its inside edge must clear the clavicle first.
            if active and 'hold' in data:
                u=mat.T@(elbow-shoulder)/l1
                limit=.44*min(1.,4.*changing)
                if ax*u[0]<limit:
                    u[0]=ax*limit
                    u[1:]*=np.sqrt(1.-u[0]**2)/max(1.e-7,np.linalg.norm(u[1:]))
                    elbow=shoulder+mat@(u*l1)
                    lower_direction=wrist-elbow
                    wrist=elbow+l2*lower_direction/max(1.e-7,np.linalg.norm(lower_direction))
            pose[i,sh]=mat@_align(upper,mat.T@(elbow-shoulder),np.array([0.,0.,1.]))
            pose[i,el]=mat@_align(lower,mat.T@(wrist-elbow),np.array([1.,0.,0.]))
            if window is not None and side==data['lead'][i] and data['bridge'][i]>.01:
                frame=_axes(elbow-shoulder,wrist-elbow)
                pose[i,sh]=frame@_axes(upper,np.array([0.,0.,1.])).T
            pose[i,[20+side,22+side]]=pose[i,el]
        if window is not None and side==data['lead'][0]:
            _transport(pose[:,el],lower,engage>.01)
            pose[:,20+side]=pose[:,22+side]=pose[:,el]
    return pose,position

def displaced(before, after, width):
    """Reject a ground *edit* if it breaks a cropped head/arm interaction."""
    visible=before['present']
    if not visible.any() or before['visible_ankles'][visible].any() or before['seen'][visible].any():
        return False
    # In close-ups, travel along the viewing ray matters as much as lateral
    # travel. It changes head scale and can bring a forearm through the lens.
    motion=after['joints'][visible,1]-before['joints'][visible,1]
    return bool(np.sum(np.linalg.norm(motion,axis=1)>.46*width)>=3)
