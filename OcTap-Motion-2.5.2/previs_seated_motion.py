"""Measured head/hip direction and unilateral foot recovery for a witnessed sit."""
import numpy as np
from .previs_deck_contact import _positions


def pitch(weights,r,t,body,measured,forward,factor=1.0):
    rest,verts,g=body
    up=np.array([0.,0.,1.])
    axis=np.cross(up,forward)
    q=_positions(r,t,rest)
    target=measured[:,15]-measured[:,0]
    angle=np.arctan2(target@forward,target[:,2])
    length=np.linalg.norm((q[:,15]-q[:,3])[:,[0,1,2]],axis=1)
    initial=q[:,15]-q[:,3]
    pivot=q[:,3]-q[:,0]
    perp=(pivot@forward)*np.cos(angle)-pivot[:,2]*np.sin(angle)
    correction=angle-np.arctan2(initial@forward,initial[:,2])-np.arcsin((perp/length).clip(-1,1))
    theta=weights*correction.clip(-np.pi*.4,np.pi*.4)*factor
    C=np.cos(theta)[:,None,None]
    S=np.sin(theta)[:,None,None]
    K=np.cross(axis,np.eye(3)).T
    delta=C*np.eye(3)+S*K+(1-C)*np.outer(axis,axis)
    changed=r.copy()
    joints=[3,6,9,12,13,14]
    changed[:,joints]=delta[:,None]@r[:,joints]
    return changed
def unit(value):
    return value/np.linalg.norm(value,axis=-1,keepdims=True).clip(1.e-8)


def swing(a,b):
    a,b=unit(a),unit(b)
    cross=np.cross(a,b)
    skew=np.cross(cross[:,None,:],np.eye(3)).transpose(0,2,1)
    return np.eye(3)+skew+(skew@skew)/(1.+np.sum(a*b,1)).clip(1.e-6)[:,None,None]


def smooth(value,width):
    w=max(1,int(width))
    rows=np.pad(value,((w,w),(0,0)),mode='edge')
    filt=np.hanning(2*w+3)[1:-1]
    return np.stack([np.convolve(c,filt/filt.sum(),'valid')for c in rows.T],1)


def uv(points,C,K):
    q=(points-C[:,:3,3])[:,None,:]@C[:,:3,:3]
    return q[:,0,:2]/(-q[:,0,2:]).clip(.01)*K[:,[0,1],[0,1]]*[1,-1]+K[:,:2,2]


def ray_adjust(parent,segment,src,C,K,amount,fps):
    end=parent+segment
    depth=-(C[:,:3,2]*(end-C[:,:3,3])).sum(1)
    good=src[:,2]>.60
    offset=(src[:,:2]-uv(end,C,K))*[1.,-1.] /K[:,[0,1],[0,1]] *depth[:,None]
    delta=(C[:,:3,:2]@offset[:,:,None])[:,:,0]
    movement=smooth(np.where(good[:,None],delta,0.),round(.15*fps))
    movement*=np.minimum(1.,.12/np.linalg.norm(movement,axis=1,keepdims=True).clip(1.e-7))
    return unit(segment+amount*movement)*np.linalg.norm(segment,axis=1,keepdims=True)


def arms(r,t,weight,measured,body,C,K,src,fps):
    rest=body[0]
    q=_positions(r,t,rest)
    out=r.copy()
    for side in range(2):
        shoulder,elbow,wrist=16+side,18+side,20+side
        parent=q[:,shoulder]
        for j,child,ref in [(shoulder,elbow,7+side),(elbow,wrist,9+side)]:
            before=q[:,child]-q[:,j]
            guide=unit(measured[:,child]-measured[:,j])*np.linalg.norm(before,axis=1,keepdims=True)
            goal=ray_adjust(parent,guide,src[:,ref],C,K,.80,fps)
            addr=unit(unit(before)+smooth((unit(goal)-unit(before))*weight[:,None],round(.14*fps)))
            if np.min((unit(before)*addr).sum(1))<.0:return
            delta=swing(before,addr)
            out[:,j]=delta@r[:,j]
            parent=parent+(delta@before[:,:,None])[:,:,0]
    out[weight==0]=r[weight==0]
    return out

def edges(body,r,q,j):
    rest,verts,g=body
    return q[:,j,None,:]+(verts[g==j]-rest[j])@r[:,j].transpose(0,2,1)


def clearance(A,B):
    def basis(C):
        return unit(C[:,[1,2,4]]-C[:,:1])
    a,b=basis(A),basis(B)
    axes=np.concatenate([a,b,unit(np.cross(a[:,:,None],b[:,None]).reshape(len(A),9,3))],1)
    ax=A@axes.transpose(0,2,1)
    bx=B@axes.transpose(0,2,1)
    score=np.maximum(ax.min(1)-bx.max(1),bx.min(1)-ax.max(1))
    score[np.linalg.norm(axes,axis=2)<.5]=-1.
    return score.max(1)


def _phase(src,measured,body,C,K,forward,weight,fps):
    # Require a single sustained unilateral lift in both native motion and
    # observed image trajectories. Do not infer a hidden support foot.
    rest,verts,g=body
    active=weight>.999
    if not active.any():return
    rays=-C[:,:3,2]
    if np.median(np.abs(rays@forward))>.91:return
    tests=[]
    for side in range(2):
        j,k=15+side,16-side
        valid=(src[:,[j,j-2,k,k-2],2]>.65).all(1)&active
        pixel=(src[:,k,1]-src[:,j,1])
        shin=np.linalg.norm(src[:,j,:2]-src[:,j-2,:2],axis=1)
        world=measured[:,7+side,2]-measured[:,8-side,2]
        ok=valid&(pixel>.45*shin)&(world>.125)
        runs=np.flatnonzero(ok)
        if len(runs)<max(2,.18*fps) or np.max(np.diff(runs))>.10*fps:continue
        start,end=runs[0],runs[-1]
        lead=valid&(np.arange(len(src))<start)
        if lead.sum()<.3*fps or end-start<.2*fps:continue
        if np.median(np.abs(pixel[lead]))>.22*np.median(shin[lead]):continue
        remain=active&(np.arange(len(src))>=start)
        if np.min(src[remain,j,2])<.65 or np.mean(src[remain,j-2,2]>.65)<.90:continue
        if np.min(world[remain])<.035:continue
        ref=np.median(src[lead,k,:2],axis=0)
        if np.max(np.linalg.norm(src[valid,k,:2]-ref,axis=1))>.38*np.median(shin[lead]):continue
        phase=np.clip((np.arange(len(src))-start+.08*fps)/(.28*fps),0.,1.)
        tests.append((side,phase*phase*(3.-2.*phase),valid,start))
    if len(tests)==1:return tests[0]


def sweep_leg(r,t,body,C,K,src,forward,fps,phase,side,pad,high,ank):
    rest=body[0]
    q=_positions(r,t,rest)
    a,b=1+side,4+side
    k=b+3
    other=5-side
    lat=(1.-2.*side)*np.cross([0,0,1],forward)
    delta=q[:,b]-q[:,other]
    local=delta@lat
    lift=delta[:,2]
    off=np.minimum(0.,pad-local)[:,None]*lat
    off[:,2]=np.maximum(high-lift,0.)
    seg=q[:,b]-q[:,a]
    upper=unit(seg+off*phase[:,None])*np.linalg.norm(seg,axis=1,keepdims=True)
    c=r.copy()
    c[:,a]=swing(seg,upper)@r[:,a]
    knee=q[:,a]+upper
    lower=q[:,k]-q[:,b]
    base=q[:,other+3]
    raw=q[:,k]-base
    duv=(src[:,15+side,:2]-uv(q[:,k],C,K))*[1.,-1.]
    depth=-((q[:,k]-C[:,:3,3])*C[:,:3,2]).sum(1)
    duv=duv/K[:,[0,1],[0,1]]*depth[:,None]
    dx=smooth((C[:,:3,:2]@duv[:,:,None])[:,:,0],round(.15*fps))
    target=raw+dx*.5
    target+=((np.maximum(ank,target@lat)-target@lat)[:,None])*lat
    goal=base+target
    seg=unit(lower+(goal-knee-lower)*phase[:,None])*np.linalg.norm(lower,axis=1,keepdims=True)
    c[:,b]=swing(lower,seg)@r[:,b]
    return c


def fold(r,t,body,C,K,src,forward,weight,fps,measured):
    e=_phase(src,measured,body,C,K,forward,weight,fps)
    if not e:return
    side,phase,valid,start=e
    rest,verts,g=body
    width=np.ptp(verts[g==1+side,0])
    s=4+side
    a,b=13+side,15+side
    def err(q):
        values=[]
        for j,h in ((s,a),(s+3,b)):
            mask=(src[:,h,2]>.65)&(phase>.1)
            values.append(np.mean(np.linalg.norm(uv(q[:,j],C,K)-src[:,h,:2],axis=1)[mask]))
        return np.asarray(values)
    start_err=err(_positions(r,t,rest))
    best=None
    for extent in (1.,1.04,1.1):
        for lift in (.65,.80,.95,1.1):
            c=sweep_leg(r,t,body,C,K,src,forward,fps,phase,side,width*extent,width*lift,width*1.38)
            q=_positions(c,t,rest)
            error=err(q)
            if error[0]>.83*start_err[0] or error[1]>start_err[1]+1.5:continue
            v={j:edges(body,c,q,j)for j in (1,2,4,5)}
            gap=min(clearance(v[j],v[k])[phase>0].min()for j in (1,4)for k in (2,5))
            if gap<.0035:continue
            if best is None or error.sum()<best[0]:best=(error.sum(),c,gap,error)
    if best is not None:return best[1]

def ease_swings(r,prior,fps,weight):
    ids=[16,17,18,19]
    original=r[:,ids].copy()
    offset=original@prior[:,ids].transpose(0,1,3,2)
    gentle=smooth(offset.reshape(len(r),-1),round(.12*fps)).reshape(offset.shape)
    amt=np.minimum(1.,weight*3.)[:,None,None,None]
    u,_,v=np.linalg.svd(offset+(gentle-offset)*amt)
    if np.min(np.linalg.det(u@v))>0:
        r[:,ids]=(u@v)@prior[:,ids]


def _eligible(actor,shot,indices,fps):
    event=actor.get('seat_event') or {}
    if (len(shot.get('actors',()))!=1 or len(actor.get('source_person_ids',()))!=1
            or actor.get('kind') not in ('BASE_1','BASE_2') or event.get('transition')!='sit'
            or event.get('kind')!='SEATED' or event.get('seat_evidence')!='landmark'
            or not .5*fps<=len(indices)<=min(12*fps,600)
            or not np.array_equal(indices,np.arange(shot['end']-shot['first']))
            or any(actor.get(k) for k in ('support','seat_view','hand_supports','presence','schematic',
                       'seated_profile','continuity_subject','raw_segments','continuity_segments'))
            or any(shot.get(k) for k in ('near_seats','fixed_support','mobile_support','hand_detail',
                         'vehicle_view','foot_contact_mode','held_props','contact_groups','object_tracks',
                         'stack_contact','detail_view','step_seat','seat_crop'))):
        return False
    span=event.get('transition_range')
    return (isinstance(span,(tuple,list)) and len(span)==2 and span[1]==event.get('first')
            and 0<=span[0]<span[1]<=len(indices)-.8*fps and event.get('last')==len(indices)-1)


def evidence(actor,shot,indices,cameras,fps):
    from . import base_bodies, previs_source_joints
    from zipfile import BadZipFile
    if not _eligible(actor,shot,indices,fps):return
    count=len(indices)
    if (np.shape(cameras)!=(count,4,4) or not np.isfinite(cameras).all()
            or np.ptp(cameras,axis=0).max()>.025):return
    try:
        with np.load(shot['camera'],allow_pickle=False) as cam:
            K=cam['intrinsics_frames']
        if (K.shape!=(count,3,3) or not np.isfinite(K).all() or np.ptp(K,0).max()>.001
                or np.min(K[:,[0,1],[0,1]])<1.):return
        # Only centered, fixed intrinsics; observations read the same detector size.
        wh=2*K[0,:2,2]
        if np.min(wh)<128 or not np.allclose(wh,wh.round(),atol=.001):return
        with np.load(actor['data'],allow_pickle=False) as pose:
            if not np.array_equal(pose['indices'],indices):return
            R,T=pose['world_rotations'],pose['root_positions']
        if (R.shape!=(count,24,3,3) or T.shape!=(count,3)
                or not np.isfinite(R).all() or not np.isfinite(T).all()):return
        raw=base_bodies.data()['joints'][int(actor['kind']=='BASE_2')]@base_bodies.MODEL_TO_BODY
        measured=_positions(R,T,raw)
        src=previs_source_joints.observations(shot,actor,tuple(wh.round().astype(int)),fps)
    except (OSError,ValueError,KeyError,TypeError,BadZipFile,EOFError):
        return
    if src is None or src.shape!=(count,17,3) or not np.isfinite(src).all():return
    hold=indices>=actor['seat_event']['first']
    visible=(src[:,:,2]>=.65)&((src[:,:,:2]>0)&(src[:,:,:2]<wh)).all(2)
    if (visible[hold,0].mean()<.9 or visible[hold,5:9].mean(0).min()<.72
            or visible[hold,9:11].mean(0).min()<.48 or visible[hold,11:13].mean(0).min()<.6
            or visible[hold,13:17].mean(0).min()<.58):return
    return measured,K,src


def _angle(joints,forward):
    delta=joints[:,15]-joints[:,0]
    return np.degrees(np.arctan2(delta@forward,delta[:,2]))


def _score(q,C,K,src,active):
    projected=np.stack([uv(q[:,j],C,K) for j in (15,16,17,18,19,20,21)],1)
    ref=src[:,[0,5,6,7,8,9,10]]
    seen=(ref[:,:,2]>=.65)&active[:,None]
    errors=np.linalg.norm(projected-ref[:,:,:2],axis=-1)
    return np.sum(errors[:,0]*seen[:,0])/max(1,seen[:,0].sum()), np.sum(errors*seen)/max(1,seen.sum())


def restore(r,t,body,C,forward,w,fps,inputs,*,lean=None):
    """Restore the measured head-hip direction only for a spurious backward lean."""
    if not inputs:return
    measured,K,src=inputs
    hold=w>.999
    if not hold.any() or not np.isfinite(r).all() or not np.isfinite(t).all():return
    prior=_positions(r,t,body[0])
    count=max(4,round(.4*fps))
    a=_angle(measured,forward)
    b=_angle(prior,forward)
    if (not hold[-count:].all() or np.median(b[-count:])> -18. or
            not -6.<np.median(a[-count:])<24. or np.median(a[-count:]-b[-count:])<25.
            or np.max(a[hold])>68. or np.min(a[hold])< -15. or np.ptp(a[w>.4])<20.):return
    if lean is None:lean=w
    c=pitch(lean,r,t,body,measured,forward)
    leg=fold(c,t,body,C,K,src,forward,w,fps,measured)
    if leg is not None:c=leg
    # A frontal camera gives little information about arm extension in depth.
    gain=np.clip((1.-abs(np.median(C[:,:3,2]@forward)))/.4,.4,1.)
    c=arms(c,t,lean*gain,measured,body,C,K,src,fps)
    if c is None or not np.isfinite(c).all():return
    q=_positions(c,t,body[0])
    before,original=_score(prior,C,K,src,w>.35)
    after,changed=_score(q,C,K,src,w>.35)
    if (after>.75*before or changed>=original or not np.allclose(q[:,1:3],prior[:,1:3])):return
    return c


def support_height(body,r,t,spec,hold):
    """Use load points inside the pad. A low knee outside its front edge cannot bear weight."""
    rest,verts,groups=body
    q=_positions(r,t,rest)
    width,depth=spec['width'],spec['reach']
    forward=spec['forward']
    side=np.cross([0.,0.,1.],forward)
    center=spec['center']
    # For each convex thigh, these segments include all its actual edges.
    # Ignoring the side and rear planes yields a conservative clearance bound.
    lower=[]
    inside=[]
    for j in (1,2):
        cloud=edges(body,r,q,j)-center
        if cloud.shape[1]!=8:return
        front=cloud@forward-.5*depth
        z=cloud[:,:,2]
        i,k=np.triu_indices(cloud.shape[1],1)
        hit=(front[:,i]>0)!=(front[:,k]>0)
        frac=front[:,i]/np.where(hit,front[:,i]-front[:,k],1.)
        edge_z=z[:,i]+frac*(z[:,k]-z[:,i])
        lower.append(np.minimum(np.min(np.where(front<=0.,z,np.inf),1),np.min(np.where(hit,edge_z,np.inf),1)))
        valid=(np.abs(cloud@side)<.5*width-.028)&(np.abs(cloud@forward)<.5*depth-.028)
        inside.append(np.min(np.where(valid,z,np.inf),1))
    gap=np.min(lower,0)
    observed=np.min(inside,0)
    if not (hold.any() and np.isfinite(gap[hold]).all() and np.isfinite(observed[hold]).all()):return
    rise=float(gap.min()-.004)
    if (not .012<rise<.065 or np.max(observed[hold]-rise)>.013
            or spec['height']+rise>.6):return
    # Reject potential interference even during descent. The torso's lower ring
    # follows the pelvis. The upper rings are above this narrow seat band.
    for j in (0,4,5,15,16,17,18,19):
        cloud=edges(body,r,q,j)-center
        if not cloud.shape[1]:return
        x=cloud@side
        y=cloud@forward
        risk=((x.min(1)<.5*width)&(x.max(1)>-.5*width)&(y.min(1)<.5*depth)&
              (y.max(1)>-.5*depth)&(cloud[:,:,2].min(1)<rise+.003))
        if risk.any():
            corners=np.array([a*side+b*forward+[0.,0.,z] for a in (-width*.5,width*.5)
                              for b in (-depth*.5,depth*.5) for z in (-.086,rise+.003)])
            corners=np.broadcast_to(corners,(int(risk.sum()),8,3))
            if cloud.shape[1]!=8 or np.min(clearance(cloud[risk],corners))<.003:return
    spec['center']=center+np.array([0.,0.,rise])
    spec['height']+=rise
    return rise
