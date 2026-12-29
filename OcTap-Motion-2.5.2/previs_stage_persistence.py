"""Complete missing endpoints of unambiguous stage observations.

Work only in a shot. Follow the visible head patch in both directions with
sparse CPU flow. A stable spectator must persist to the shot boundary. A
moving subject may instead disappear behind a measured nearer body. A lost
track inside the picture is never held through the rest of the shot.
"""
from pathlib import Path
import numpy as np


def _eligible(a,cast,shot,fps,height):
    ev = a.get('evidence') or {}
    if (a.get('role')!='background' or a.get('support')!='ground' or
            a.get('covered_by') is not None or a.get('exit') or a.get('bridge') or
            a.get('persistence') or a.get('seat_start') or not ev.get('face_frames') or
            ev.get('face_ratio',0)<.55 or ev.get('feet_ratio',0)>.16 or
            len(a.get('keys',()))<3 or a['last']-a['first']+1<max(7,.40*fps)):
        return False
    if not (shot['first']<a['first']<=a['last']<=shot['end']):
        return False
    actors=shot.get('actors') or ()
    segment=a.get('segment')
    if not isinstance(segment,int) or not 0<=segment<len(actors):
        return False
    source=actors[segment]
    if (str(source.get('id'))!=a.get('actor') or source.get('presence') or
            source.get('role_type') or source.get('support') or source.get('schematic')):
        return False
    keys=np.asarray(a['keys'],dtype=float)
    if (keys.ndim!=2 or keys.shape[1]!=5 or not np.isfinite(keys).all() or
            keys[0,0]!=a['first'] or keys[-1,0]!=a['last'] or (np.diff(keys[:,0])<=0).any()):
        return False
    if any(item.get('segment')==a['segment'] or str(item.get('actor'))==a['actor']
           for item in shot.get('held_props',())):
        return False
    if any(other is not a and
           (a['actor']==other.get('actor') or
            (a.get('color') and a['color']==other.get('color')) or
            set(a.get('tracks',())).intersection(other.get('tracks',()))) for other in cast):
        return False
    d=float(np.median([k[3] for k in a['keys']]))
    return .024*height<=d<=.145*height


def _frames(source,needed,width,cancel,cv2):
    cap=cv2.VideoCapture(str(Path(source)/'input.mp4'))
    result={}
    try:
        h,w=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        if not cap.isOpened() or w!=width or h<1:
            return {},1.
        scale=min(1.,960./w)
        shape=(round(scale*w),round(scale*h))
        if len(needed)*shape[0]*shape[1]>110_000_000:
            return {},1.
        lift=(np.sqrt(np.arange(256))*15.97).astype(np.uint8)
        for f in range(max(needed)+1):
            if not f%12:
                cancel()
            if not cap.grab():
                break
            if f not in needed:
                continue
            ok,image=cap.retrieve()
            if not ok or image.shape[:2]!=(h,w):
                break
            gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
            result[f]=cv2.LUT(cv2.resize(gray,shape,interpolation=cv2.INTER_AREA),lift)
    finally:
        cap.release()
    return result,scale


def _sample(image,p,d,cv2):
    n=2*round(d*.5)+1
    return cv2.getRectSubPix(image,(n,n),tuple(map(float,p)))


def _match(image,template,p,span,cv2):
    area=_sample(image,p,len(template)-1+2*span,cv2)
    result=cv2.matchTemplate(area,template,cv2.TM_CCOEFF_NORMED)
    _,score,_,at=cv2.minMaxLoc(result)
    return p+np.asarray(at)-span,score


def _track(images,frames,p,d,cv2):
    """Follow interior features, using an outer ring for local camera motion."""
    ref=_sample(images[frames[0]],p,d,cv2)
    if float(ref.std())<5. or d<12:
        return []
    inner=np.mgrid[-.30:.31:.15,-.30:.31:.15].reshape(2,-1).T
    angle=np.arange(16)*np.pi/8
    rays=np.column_stack((np.cos(angle),np.sin(angle)))
    grid=d*np.vstack((inner,1.42*rays,2.47*rays))
    kw=dict(winSize=(max(11,int(.60*d)|1),)*2,maxLevel=2,minEigThreshold=5e-6)
    samples=[]
    h,w=images[frames[0]].shape
    for f,g in zip(frames,frames[1:]):
        cur,other=images[f],images[g]
        pts=(p+grid).astype('float32')
        fw,ok,_=cv2.calcOpticalFlowPyrLK(cur,other,pts,None,**kw)
        if fw is None:
            break
        back,valid,_=cv2.calcOpticalFlowPyrLK(other,cur,fw,None,**kw)
        if back is None:
            break
        error=np.linalg.norm(back-pts,axis=1)
        keep=(ok.ravel()>0)&(valid.ravel()>0)&(error<max(1.2,d*.06))
        delta=fw-pts
        face=delta[:len(inner)][keep[:len(inner)]]
        outer=delta[len(inner):][keep[len(inner):]]
        if len(face)<12:
            break
        velocity=np.median(face,axis=0)
        if not np.isfinite(velocity).all() or np.linalg.norm(velocity)>d*.86:
            break
        spread=np.median(np.linalg.norm(face-velocity,axis=1))
        if spread>.14*d:
            break
        prop=p+velocity
        if min(*prop,w-prop[0],h-prop[1])<d*.65:
            break
        close,ncc=_match(other,_sample(cur,p,d,cv2),prop,round(d*.17),cv2)
        absolute,match=_match(other,ref,prop,round(d*.18),cv2)
        if ncc<.76 or match<.62:
            break
        next_p=.25*close+.75*prop
        if np.linalg.norm(absolute-next_p)<d*.15:
            next_p=.72*next_p+.28*absolute
        camera=np.median(outer,axis=0) if len(outer)>=8 else None
        samples.append((g,next_p,match,camera))
        p=next_p
    return samples


def _at(a,f):
    values=np.asarray(a['keys'],dtype=float)
    return np.array([np.interp(f,values[:,0],col) for col in values[:,1:4].T])


def _stationary(trace,p,d):
    if any(sample[3] is None for sample in trace):
        return False
    xy=np.array([s[1] for s in trace])
    camera=np.cumsum([s[3] for s in trace],axis=0)
    residual=np.linalg.norm(xy-p-camera,axis=1)
    return (np.median([s[2] for s in trace])>.80 and max(residual)<.75*d and
            residual[-1]<.52*d)


def _behind(trace,scale,d,step,limit,cast,fps,view):
    """A short unseen tail is allowed only into a nearer, sustained occlusion."""
    if view!='overhead' or len(trace)<6 or len(trace)*abs(step)<.48*fps:
        return None
    if min(u[2] for u in trace[-4:])<.72:
        return None
    last=trace[-1][0]
    xy=np.array([s[1]/scale for s in trace[-4:]])
    vel=np.diff(xy,axis=0)/abs(step)
    slope=np.median(vel,axis=0)
    speed=np.linalg.norm(slope)
    if (speed*fps<2.8*d or speed*fps>10*d or
            max(np.linalg.norm(vel-slope,axis=1))>.45*speed):
        return None
    direction=1 if step>0 else -1
    hits=[]
    for other in cast:
        if (other.get('support')!='deck' or other.get('role') not in ('supporting','principal','partner')
                or other.get('covered_by') is not None or not other.get('keys') or
                other['evidence'].get('face_ratio',0)<.55):
            continue
        for gap in range(1,min(abs(last-limit),round(.58*fps))+1):
            at=last+direction*gap
            if not other['first']<=at<=other['last']:
                continue
            x,y,size=_at(other,at)
            if size<1.42*d:
                continue
            target=np.array([x,y+1.13*size])
            predicted=xy[-1]+gap*slope
            delta=np.linalg.norm(predicted-target)
            if delta<.54*size:
                hits.append((delta/size,at,other['segment'],target))
    if len({v[2] for v in hits})!=1:
        return None
    return min(hits,key=lambda v:v[0])[1:]


def _conflict(a,added,cast):
    """Avoid duplicating the same person under a competing track."""
    for other in cast:
        if (other is a or other.get('covered_by') is not None or
                other.get('support')!='ground' or not other.get('keys')):
            continue
        for f,x,y,d,_ in added:
            if other['first']<=f<=other['last']:
                u,v,z=_at(other,f)
                if np.hypot(x-u,y-v)<.57*(d+z):
                    return True
    return False


def _extend(a,key,seq,images,scale,cast,fps,view,cv2):
    endpoint,x,y,d,yaw=key
    ref=np.array([x,y])*scale
    if any(f not in images for f in seq):
        return
    trace=_track(images,seq,ref,d*scale,cv2)
    if not trace:
        return
    step=seq[1]-seq[0]
    record=dict(anchor=endpoint,through=trace[-1][0],samples=len(trace),
                min_match=round(min(t[2] for t in trace),3))
    added=[[f,*np.round(p/scale,3).tolist(),d,yaw] for f,p,_,_ in trace]
    if trace[-1][0]==seq[-1] and _stationary(trace,ref,d*scale):
        if min(abs(f-endpoint) for f in a['evidence']['face_frames'])>.35*fps:
            return
        record.update(reason='persistent_local_patch')
    else:
        tail=_behind(trace,scale,d,step,seq[-1],cast,fps,view)
        if tail is None:
            return
        start,blocker,point=tail
        added.append([start,*np.round(point,3).tolist(),d,yaw])
        record.update(reason='tracked_into_occlusion',blocker=blocker,hidden_boundary=start)
    if _conflict(a,added,cast):
        return
    # Preserve the measured keys exactly. Sparse new samples are in the
    # same source frame and pixel convention as the original worker output.
    keep=max(1,round(fps/(7*abs(step))))
    reduced=added[::keep]
    if reduced[-1][0]!=added[-1][0]:
        reduced.append(added[-1])
    a['keys']=sorted(a['keys']+reduced)
    a['first'],a['last']=a['keys'][0][0],a['keys'][-1][0]
    a.setdefault('persistence',[]).append(record)


def recover_seat(shot,faces,width,height,fps):
    """Continue a cropped seated lead only along an unambiguous face chain.

    Face scans cover the whole cut, even where foreground arms stop the body
    tracker. Keep the stock pose and use measured head bearings in the stage
    solve. Never rewrite the original actor span or transfer a guest's rig.
    """
    stage=shot.get('stage_roles',{})
    if (stage.get('status')!='ok' or stage.get('kind') not in ('ring','platform')
            or stage.get('view') not in ('deck','portrait') or not faces or fps<=0):
        return
    cast=stage['actors']
    leads=[a for a in cast if a['role']=='principal']
    if len(leads)!=1:
        return
    lead=leads[0]
    stop=shot['end']
    last=lead['last']
    evidence=lead['evidence']
    if (lead.get('support')!='seat' or lead.get('seat_start') is None
            or last-lead['seat_start']<.35*fps or not 1<=stop-last<=fps
            or any(k in lead for k in ('covered_by','bridge','persistence','exit'))
            or not lead.get('keys') or len(evidence.get('face_frames',()))<2
            or last-evidence['face_frames'][-1]>.32*fps
            or evidence.get('feet_ratio',1)>.16):
        return
    actor=shot['actors'][lead['segment']]
    if (str(actor['id'])!=lead['actor'] or actor.get('presence') or actor.get('schematic')
            or actor.get('role_type') or actor.get('support')
            or any(a is not lead and a['actor']==lead['actor'] for a in cast)):
        return
    frame,x,y,d,yaw=lead['keys'][-1]
    if frame!=last or d<.12*height or min(x,width-x,y,height-y)<.55*d:
        return
    additions=[]
    # Match each sampled exposure through the final frame. Abort the entire
    # extension on a missed detection, a competing face, or an actual exit.
    for i in sorted(faces):
        f=shot['first']+1+i
        if f<=last:
            continue
        if f>stop or f-frame>max(1,round(fps/5)):
            return
        matches=[]
        for u,v,size,_,turn,score in faces[i]:
            v+=.05*size
            if (score>=.75 and .55*d<size<1.32*d and abs(turn-yaw)<.48
                    and min(u,width-u,v,height-v)>.55*size
                    and np.hypot(u-x,v-y)<d*(.36+2.7*(f-frame)/fps)):
                matches.append((u,v,size,turn))
        if len(matches)!=1:
            return
        x,y,size,yaw=matches[0]
        for other in cast:
            if (other is lead or other['role']=='occluder' or not other.get('keys')
                    or not other['first']<=f<=other['last']):
                continue
            u,v,z=_at(other,f)
            if np.hypot(u-x,v-y)<.45*(z+size):
                return
        d=.7*d+.3*size*(1.19 if stage['view']=='deck' else 1.14)
        additions.append([f,*np.round([x,y,d,yaw],3).tolist()])
        frame=f
    if len(additions)<2 or frame!=stop:
        return
    lead['keys'].extend(additions)
    lead['last']=stop
    lead['persistence']=[dict(anchor=last,through=stop,samples=len(additions),
                              reason='continuous_seated_face')]


def extend(shot,source,width,height,fps,cancel):
    """After stage roles are measured, extend only auto-generated shot spans."""
    stage=shot.get('stage_roles') or {}
    if (stage.get('status')!='ok' or stage.get('view') not in ('audience','overhead','boundary')
            or stage.get('kind') not in ('ring','platform') or not fps):
        return
    cast=stage.get('actors',())
    start,stop=shot['first']+1,shot['end']
    stride=max(1,round(fps/12))
    jobs=[]
    for a in cast:
        if not _eligible(a,cast,shot,fps,height):
            continue
        for key,target,step in ((a['keys'][0],start,-stride),(a['keys'][-1],stop,stride)):
            length=abs(key[0]-target)
            if not 1<=length<=3.5*fps:
                continue
            seq=list(range(key[0],target,step))+[target]
            jobs.append((a,key,seq))
    if not jobs:
        return
    try:
        import cv2
    except ImportError:
        return
    try:
        needed={f-start for _,_,seq in jobs for f in seq}
        frames,scale=_frames(source,needed,width,cancel,cv2)
        images={k+start:im for k,im in frames.items()}
    except (cv2.error,OSError):
        return
    for a,key,seq in jobs:
        cancel()
        try:
            _extend(a,key,seq,images,scale,cast,fps,stage['view'],cv2)
        except cv2.error:
            continue


def _reserve(anchor,others,clearance):
    # Choose a single ground point outside the neighbouring trajectories.
    # The automatic stage faces +Y. Prefer a deeper row to a lateral offset.
    if not others:
        return anchor
    xy=np.asarray(others)
    choices=[]
    for dx in np.linspace(-.34,.34,35):
        x=anchor[0]+dx
        distance=np.abs(xy[:,0]-x)
        near=distance<clearance
        y=anchor[1]
        if near.any():
            y=max(y,float((xy[near,1]+np.sqrt(clearance**2-distance[near]**2)).max()))
        dy=y-anchor[1]
        if dy<1.05:
            choices.append((dx*dx+.22*dy*dy,x,y))
    return np.array(min(choices)[1:]) if choices else None


def reserve_ground(eligible,samples,updates,view,fps):
    """Hold planted spectators on the lower floor, clear of a crossing.

    Use world hips after camera compensation. Leave the moving subject, deck
    actors, vertical support, materials and existing pose channels unchanged.
    """
    crowd={rig:r for rig,r in eligible if rig in updates and r['support']=='ground'}
    for rig,row in crowd.items():
        measured=row.get('persistence') or ()
        if (row.get('role')!='background' or not measured or
                any(v['reason']!='persistent_local_patch' for v in measured)):
            continue
        times,_,offset=updates[rig]
        xy=np.asarray(samples[rig])[:,4:6]+offset[:,:2]
        turn=.29*fps
        if len(measured)==2:
            turn=min(turn,abs(measured[0]['anchor']-measured[1]['anchor'])*.45)
        for note in measured:
            anchor,end=note['anchor'],note['through']
            active=(times>=min(anchor,end)) & (times<=max(anchor,end))
            if view=='overhead':
                if len(xy)<4 or np.max(np.ptp(xy,axis=0))>.78:
                    continue
                target=np.median(xy,axis=0)
                weight=np.ones(len(times))
            else:
                if not active.any():
                    continue
                target=np.array([np.interp(anchor,times,col) for col in xy.T])
                if np.max(np.linalg.norm(xy[active]-target,axis=1))>1.8:
                    continue
                blend=np.clip(1-np.abs(times-anchor)/max(1,turn),0.,1.)
                weight=np.where(active,1.,blend*blend*(3.-2.*blend))
            if not (weight>.5).any():
                continue
            neighbours=[]
            for other in crowd:
                if other==rig:
                    continue
                stamps,_,delta=updates[other]
                path=np.asarray(samples[other])[:,4:6]+delta[:,:2]
                overlap=(stamps>=times[weight>.5][0]) & (stamps<=times[weight>.5][-1])
                neighbours.extend(path[overlap])
            goal=_reserve(target,neighbours,.67 if view=='overhead' else .64)
            if goal is not None:
                offset[:,:2]+=weight[:,None]*(goal-xy)
            if view=='overhead':
                break
