"""Plant both witnessed stationary heels while entering a fixed seat."""
import numpy as np
from .previs_seated_motion import _positions,unit,swing,smooth,uv
from .previs_sitting_surface import _low


def _project(rows):
    u,_,v=np.linalg.svd(rows)
    if np.min(np.linalg.det(u@v))<=0:return
    return u@v


def _weight(a,b,count):
    f=np.clip((np.arange(count)-a)/max(1.,b-a),0.,1.)
    return f*f*(3.-2.*f)


def approach(r,t,body,cams,forward,w,fps,inputs,floor):
    measured=inputs[0]
    start=int(np.flatnonzero(w>0)[0]-1)
    stop=int(np.flatnonzero(w>=1.)[0])
    if start<.5*fps or not .4*fps<=stop-start<=1.1*fps:return
    rest=body[0]
    q=_positions(r,t,rest)
    hold=slice(stop,stop+max(2,round(.22*fps)))
    axis=unit(q[:,7:9]-q[:,1:3])
    down=unit(np.median(axis[:max(2,start//2)],axis=0))
    if np.max(down[:,2])>-.91:return
    pole=unit(forward-(down@forward)[:,None]*down)
    stand=[unit(down+.045*pole),unit(down-.055*pole)]
    duration=stop-start
    thigh=unit(measured[:,4:6]-measured[:,1:3])
    shin=unit(measured[:,7:9]-measured[:,4:6])
    flex=np.degrees(np.arccos(np.clip((thigh*shin).sum(2),-1.,1.))).mean(1)
    upright=np.median(flex[:start//2])
    excursion=np.median(flex[hold])-upright
    if excursion<45. or upright>23.:return
    incoming=np.clip(.6*(flex[start]-upright)/excursion,.10,.27)
    order=_weight(start-incoming*duration,stop,len(w))
    amt=_weight(start-.06*duration,stop-.06*duration,len(w))
    seats=_weight(stop-.15*duration,stop,len(w))
    rot=r.copy()
    for k,(i,j) in enumerate(((1,4),(4,7))):
        block=q[:,j:j+2]-q[:,i:i+2]
        target=unit(np.median(block[hold],axis=0))
        d=unit(stand[k]+order[:,None,None]*(target-stand[k]))
        d=unit(d+seats[:,None,None]*(unit(block)-d))
        roll=swing(block.reshape(-1,3),d.reshape(-1,3)).reshape(len(q),2,3,3)@r[:,i:i+2]
        rot[:,i:i+2]=roll
    # Ease the measured axial twist into the two-leg contact.
    for i in (1,2,4,5):
        prior=rot[:,i]
        f=smooth(prior.reshape(len(q),9),round(.16*fps)).reshape(prior.shape)
        keep=_weight(stop-.16*duration,stop,len(q))
        f=_project(f+(prior-f)*keep[:,None,None])
        if f is None:return
        rot[:stop,i]=f[:stop]
    new=_positions(rot,t,rest)
    gap=_low(rot,new,*body,(4,5))-floor
    pos=t.copy()
    pos[:stop,2]+=.004-gap[:stop].min(1)
    ankles=new[:,7:9,:2].mean(1)
    first=np.median(q[:max(2,start//2),7:9,:2].mean(1),0)
    last=np.median(q[hold,7:9,:2].mean(1),0)
    target=first+amt[:,None]*(last-first)
    delta=target-ankles
    pos[:stop,:2]+=delta[:stop]*(1.-seats[:stop,None])
    soften_lift(rot,pos,body,cams,forward,w,fps,inputs)
    return rot,pos


def lean_start(w,cams,forward,measured,fps):
    if np.median(abs(cams[:,:3,2]@forward))>.9:return w
    diff=measured[:,15]-measured[:,0]
    theta=np.degrees(np.arctan2(diff@forward,diff[:,2]))
    k=np.flatnonzero((theta>14.)&(w<.2))
    if len(k)<.12*fps or np.max(theta[k])<23.:return w
    return np.maximum(w,_weight(k[0]-.23*fps,k[-1]+.12*fps,len(w))*.92)


def soften_lift(r,t,body,cams,forward,w,fps,inputs):
    from .previs_seated_motion import _phase,edges,clearance
    raw,K,src=inputs
    event=_phase(src,raw,body,cams,K,forward,w,fps)
    if event is None:return
    side,_,_,start=event
    active=np.arange(len(r))>=start-round(.35*fps)
    joints=_positions(r,t,body[0])
    for width in (.15,.12,.09):
        trial=r.copy()
        for i in (1+side,4+side,7+side,10+side):
            rot=_project(smooth(r[:,i].reshape(len(r),9),round(width*fps)).reshape(-1,3,3))
            if rot is None:return
            trial[active,i]=rot[active]
        pos=_positions(trial,t,body[0])
        gap=min(np.min(clearance(edges(body,trial,pos,j),edges(body,trial,pos,k))[active])
               for j in (1+side,4+side) for k in (2-side,5-side))
        if gap<.002:continue
        err=np.linalg.norm(uv(pos[:,7+side],cams,K)-src[:,15+side,:2],axis=1)
        before=np.linalg.norm(uv(joints[:,7+side],cams,K)-src[:,15+side,:2],axis=1)
        if err[active].mean()>before[active].mean()+.7:continue
        r[:]=trial
        return width

def _stationary(src,start,stop,fps):
    # With only a monocular track, a hidden ankle or even a short step on
    # approach must not be converted to a foot planting constraint.
    if start<.5*fps or not .4*fps<=stop-start<=1.1*fps:return False
    lower=src[:start,13:17]
    seen=(lower[:,:2,2]>.65)&(lower[:,2:,2]>.65)
    if seen.mean(0).min()<.90:return False
    xy=lower[:,2:,:2]
    shin=np.linalg.norm(xy-lower[:,:2,:2],axis=2)
    if np.min(np.median(shin,0))<12:return False
    error=np.linalg.norm(xy-np.median(xy,0),axis=2)/shin.clip(1.)
    return bool(np.percentile(error[seen],92)<.24 and np.max(error[seen])<.43)


def fit(body,r,t,cams,forward,w,fps,inputs,floor,indices,event,spec):
    """An optional complete approach, rejected before any scene objects are created."""
    from . import previs_seated_motion as motion,previs_sitting_surface as surface
    from .previs_seat_lap import _converge
    raw,K,src=inputs
    start,stop=event['transition_range']
    if not _stationary(src,start,stop,fps):return
    # Restrict recovery to a measured post-contact gesture. Never continue
    # a hidden support foot or invent a crossed leg from a single ankle.
    if np.median(np.abs(cams[:,:3,2]@forward))>.92:
        if _converge(src,stop,fps) is None:return
    elif motion._phase(src,raw,body,cams,K,forward,w,fps) is None:
        return
    lean=lean_start(w,cams,forward,raw,fps)
    trial=motion.restore(r,t,body,cams,forward,w,fps,inputs,lean=lean)
    if trial is None:return
    q=_positions(trial,t,body[0])
    surface._clear_arms(trial,q,body,cams,spec,indices,event,fps)
    motion.ease_swings(trial,r,fps,w)
    result=approach(trial,t,body,cams,forward,w,fps,inputs,floor)
    if not result:return
    rotated,placed=result
    if (np.max(np.linalg.norm(placed-t,axis=1))>.17 or
            np.max(np.abs(np.linalg.det(rotated)-1.))>.001):return
    new=_positions(rotated,placed,body[0])
    stance=_low(rotated,new,*body,(4,5))-floor
    if np.min(stance)<.001 or np.max(stance[:start])>.018:return
    if np.max(np.linalg.norm(new[:start,7:9]-np.median(new[:start,7:9],0),axis=2))>.035:return
    old=_positions(r,t,body[0])
    for k,ref in ((15,0),(7,15),(8,16)):
        seen=src[:stop,ref,2]>.65
        if seen.mean()<.8:return
        def distance(joints):
            xy=uv(joints[:,k],cams,K)[:stop]
            return np.linalg.norm(xy-src[:stop,ref,:2],axis=1)[seen]
        if np.mean(distance(new))>np.mean(distance(old))+1.8:return
    blocks={j:motion.edges(body,rotated,new,j)for j in (1,2,4,5)}
    if min(motion.clearance(blocks[a],blocks[b]).min() for a in (1,4) for b in (2,5))<.001:return
    support=dict(spec)
    if motion.support_height(body,rotated,placed,support,w>=1.) is None:return
    support['planted_approach']=True
    return rotated,placed,support
