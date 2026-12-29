"""Trial deltas for a tracked exchange. Does not write the rig or the project.

Inputs use the shot clock. Geometry starts at 'start' and must include the full
window and its two neighbours. The caller must test both trial Actions together.
"""
import numpy as np

from . import previs_contact_gap as gap
from .previs_block_motion import align
from .previs_limb_ground import solve_chain
from .previs_exchange_shoulder import _norm, _pixels, _unit, _window, _shells
from .previs_exchange_hold import rotation, solve_arm, cross_gap, _clearance


def _yaw(observations, joints, proj, active, onset, fps):
    """Estimate a common twist from actual shoulder separations on distinct exposures."""
    n=len(joints)
    shoulders=observations[:,5:7]
    valid=active & (np.arange(n)>=onset) & (shoulders[:,:,2].min(1)>.68)
    measured=shoulders[:,1,:2]-shoulders[:,0,:2]
    use=np.flatnonzero(valid)
    if (len(use)<max(.5*fps,.45*active[onset:].sum()) or
            np.any(measured[use,0]<=0.) or np.median(abs(measured[use,1]))>.30*np.median(measured[use,0])):
        return
    angles=np.linspace(-24.,24.,29)
    loss=[]
    for value in angles:
        R=rotation(np.repeat([[0.,0.,1.]],n,0),np.repeat(value,n))
        goal=(joints[:,0,16:18]-joints[:,0,:1])@R.transpose(0,2,1)+joints[:,0,:1]
        px=np.stack([_pixels(proj[k],goal[k]) for k in use])
        loss.append(abs(px[:,1,0]-px[:,0,0]-measured[use,0]))
    penalty=np.median(loss,axis=1)+.2*abs(angles)
    k=np.argmin(penalty)
    zero=len(angles)//2
    # Skip a frontal or ambiguous turn. The positive direction on this
    # supported side has to win against both zero and its mirror.
    if (angles[k]<=0. or penalty[zero]<=1.4*penalty[k] or
            penalty[:zero].min()<=1.15*penalty[k] or
            np.mean(loss[k]<loss[zero])<.75):
        return
    clock=active.cumsum()-1
    t=np.clip((clock-clock[onset]+1.)/(.48*fps),0.,1.)
    return angles[k]*(t*t*(3.-2.*t))


def _reorient(degrees, joints, meshes, labels):
    """Turn the carrier at the hips. Retain both original wrist positions and gaze.

    A rigid swing of each full leg preserves knee flexion. Reject any meaningful
    ankle or sole drift instead of imposing a new floor.
    """
    n=len(joints)
    yaw=rotation(np.repeat([[0.,0.,1.]],n,axis=0),degrees)
    root=joints[:,0,0]
    mt=meshes.copy()
    jt=joints.copy()
    jt[:,0]=(joints[:,0]-root[:,None])@yaw.transpose(0,2,1)+root[:,None]
    mt[:,0]=(meshes[:,0]-root[:,None])@yaw.transpose(0,2,1)+root[:,None]
    delta=np.broadcast_to(yaw[:,None],(n,24,3,3)).copy()
    for side in (0,1):
        chain=[16+side,18+side,20+side]
        new=jt[:,0,chain]
        old=joints[:,0,chain]
        for i in range(n):
            solved=solve_chain(*new[i],old[i,2],old[i,1],-np.inf)
            if solved is None:
                return
            new[i,1:]=solved
            for j,bone in enumerate(chain[:2]):
                r=align(old[i,j+1]-old[i,j],new[i,j+1]-new[i,j])
                delta[i,bone]=r
                mt[i,0,labels==bone]=(meshes[i,0,labels==bone]-old[i,j])@r.T+new[i,j]
        jt[:,0,chain]=new
        chain=[1+side,4+side,7+side]
        new=jt[:,0,chain]
        old=joints[:,0,chain]
        for i in range(n):
            r=align(old[i,2]-old[i,0],old[i,2]-new[i,0])
            new[i,1:]=(old[i,1:]-old[i,0])@r.T+new[i,0]
            for j,bone in enumerate(chain[:2]):
                delta[i,bone]=r
                mt[i,0,labels==bone]=(meshes[i,0,labels==bone]-old[i,j])@r.T+new[i,j]
        jt[:,0,chain]=new
    delta[:,12]=np.eye(3)
    delta[:,15]=np.eye(3)
    jt[:,0,15]=joints[:,0,15]+jt[:,0,12]-joints[:,0,12]
    mt[:,0,labels==15]=meshes[:,0,labels==15]+(jt[:,0,12]-joints[:,0,12])[:,None]
    diff=_norm(jt[:,0]-joints[:,0])
    if (np.max(diff[:,[20,21]])>.0001 or np.max(diff[:,[7,8]])>.001
            or not _preserves_support(mt[:,0],meshes[:,0],labels)):
        return
    return mt,jt,delta


def _preserves_support(after,before,labels):
    """Retain the support envelope and prevent lifting either foot.

    All keyed frames must also be checked against their actual scene ground.
    """
    feet=[np.stack([m[:,labels==k,2].min(1) for k in (4,5)],1) for m in (before,after)]
    old,new=feet
    lower=old.min(1)
    return (np.max(abs(new.min(1)-lower))<.001 and np.max(new-old)<.001 and
            np.max(abs(new-old))<.005 and np.min(new-lower[:,None])>-.001)


def _swivel(bounds,joints,i,values):
    """Rotate a bent arm around the shoulder to wrist axis. Keep the hand and bones intact."""
    center,axes,half=bounds
    pivot=joints[i,0,17]
    R=rotation(np.tile(joints[i,0,21]-pivot,(len(values),1)),values)
    pos=(center[i,[7,9]]-pivot)@R.transpose(0,2,1)+pivot
    axis=axes[i,[7,9]]@R[:,None].transpose(0,1,3,2)
    size=half[[7,9]]
    h=_norm(center[i,7]-pivot)
    part=np.clip((.114-h+size[0,0])/(2.*size[0,0]),0.,.45)
    cropped=pos[:,0]+part*size[0,0]*_unit(pos[:,0]-pivot)
    box=size[0].copy()
    box[0]*=1.-part
    def distance(x,u,b):
        face=_clearance(x[:,None],u[:,None],b[None],center[i,:1],axes[i,:1],half[:1])[:,0,0]
        return np.maximum(face,cross_gap(x,u,b,center[i,0],axes[i,0],half[0]))
    upper=distance(cropped,axis[:,0],box)
    seam=distance(pos[:,0],axis[:,0],size[0])
    forearm=distance(pos[:,1],axis[:,1],size[1])
    return R,(upper>.010)&(seam<.002)&(forearm>.002)


def _clear_elbow(proposal,template,joints,meshes,labels,onset,active):
    mt,jt,turn=proposal
    bounds=gap._bounds(mt[:,0],template)
    angles=np.arange(-18.,18.1,1.)
    desired=np.zeros(len(jt))
    for i in range(onset,len(jt)):
        _,keep=_swivel(bounds,jt,i,angles)
        if not keep.any():
            return False
        desired[i]=angles[np.argmin(np.where(keep,abs(angles),np.inf))]
    # A common direction is required. Never interpolate across an elbow flip.
    if np.any(desired<0.) and np.any(desired>0.):
        return False
    clock=active.cumsum()-1
    select=np.max if np.any(desired>0.) else np.min
    raw=np.array([select(desired[clock==j]) for j in range(active.sum())])
    anchor=np.pad(raw,5)
    smooth=anchor.copy()
    for _ in range(14):
        t=np.convolve(smooth,[.22,.56,.22],'same')
        smooth=np.where(anchor<0.,np.minimum(t,anchor),np.where(anchor>0.,np.maximum(t,anchor),t))
    phi=smooth[5:-5][clock]
    phi[:onset]=0.
    for i in range(onset,len(jt)):
        if not phi[i]:
            continue
        R,ok=_swivel(bounds,jt,i,phi[i:i+1])
        if not ok[0]:
            return False
        pivot=jt[i,0,17]
        jt[i,0,19]=R[0]@(jt[i,0,19]-pivot)+pivot
        for bone in (17,19):
            turn[i,bone]=R[0]@turn[i,bone]
            mt[i,0,labels==bone]=(meshes[i,0,labels==bone]-joints[i,0,bone])@turn[i,bone].T+jt[i,0,bone]
    return True


def _neck_tilt(rim, centers, cameras, project, pivots, size, fps, start, sign, repeats, radius_m):
    """A small camera-plane roll of the inferred neck, keeping the pelvis and depth untouched."""
    n=len(centers)
    raw=np.zeros(n)
    for i in np.flatnonzero(rim>0):
        _,back=centers[i]
        p=np.c_[centers[i],np.ones(2)]@project[i].T
        dx=sign*(p[1,0]/p[1,2]-p[0,0]/p[0,2])
        fy=np.linalg.norm(project[i,0,:3]-size[0]*.5*project[i,2,:3])
        lever=(back-pivots[i])@cameras[i,:3,1]
        if lever<.07 or dx<-.01*size[1]:
            continue
        edge=fy*radius_m*(1./p[0,2]-1./p[1,2])
        wish=max(0.,rim[i]+edge-dx)
        raw[i]=np.clip(wish*p[1,2]/(lever*fy),0.,np.deg2rad(20.))
    active=raw[start:].copy()
    radius=max(2,int(round(.13*fps)))
    if len(active)<2*radius+1:
        return np.zeros(n)
    kernel=np.bartlett(2*radius+3)[1:-1]
    t=np.clip((np.arange(len(active))+1)/max(2,round(.23*fps)),0,1)
    raw[start:]=np.convolve(active,kernel/kernel.sum(),mode='same')*t*t*(3.-2.*t)
    for i in range(start,n):
        if i in repeats:
            raw[i]=raw[i-1]
    return raw*sign



def _head(mesh,labels,trace,cameras,projection,neck,size,fps,repeats,start,first):
    seen=np.flatnonzero(trace>0)
    if (len(np.setdiff1d(seen,repeats))<max(3,round(.12*fps)) or seen[0]!=first
            or (np.diff(seen)!=1).any() or len(seen)>fps or np.max(trace)>.12*size[1]):
        return
    ticks=np.arange(start,start+len(mesh))
    ticks=ticks[~np.isin(ticks,repeats)]
    end=int(seen[-1]+round(.16*fps))
    if np.sum(ticks>=end)<2:
        return
    heads=mesh[:,:,labels==15]
    radius=.5*np.median(np.ptp(heads[:,1],axis=1))
    depth=np.einsum('nki,ni->nk',cameras[:,None,:3,3]-heads.mean(2),cameras[:,:3,2])
    live=ticks[(ticks>=first)&(ticks<end)]-start
    if (not .07<radius<.23 or np.any(depth[live,0]<.5)
            or np.any(depth[live,1]-depth[live,0]<.08)):
        return
    angles=_neck_tilt(trace[start:],heads.mean(2),cameras,projection,neck,
                      size,fps,first-start,1.,{k-start for k in repeats},radius)
    if np.max(abs(angles[live]))<np.deg2rad(1.):
        return
    c,s=np.cos(angles),np.sin(angles)
    local=np.broadcast_to(np.eye(3),(len(mesh),3,3)).copy()
    local[:,0,0],local[:,1,1],local[:,0,1],local[:,1,0]=c,c,s,-s
    basis=cameras[:,:3,:3]
    tilt=basis@local@basis.transpose(0,2,1)
    head=np.broadcast_to(np.eye(3),local.shape).copy()
    for i in range(first-start,end-start):
        head[i]=tilt[live[np.searchsorted(live,i,side='right')-1]]
    return head


def _project(points,proj):
    return np.stack([_pixels(p,x) for p,x in zip(proj,points)])


def _accept_projection(before,after,reference,stats,contact,prior):
    """All pixels are normalized to one image height. Do not optimize an exposure count."""
    s=stats[contact:]
    if (np.any(s[:,3]<=0.) or np.any(s[:,3]>=8.) or np.median(s[:,8])<=0.
            or not np.isfinite(after).all()):
        return False
    start,end=[np.median(_norm(z[contact:]-reference[contact:]),0)for z in (before,after)]
    if np.any(end[1:]>=start[1:]) or end[0]>start[0]+1.:
        return False
    # Include two unchanged boundary samples. Check the fully observed hold
    # separately so the previous jump at entry cannot hide a late regression.
    for windows in ([np.concatenate((prior,z),0) for z in (before,after)],
                    [z[contact-2:] for z in (before,after)]):
        for order in (1,2):
            old,new=[_norm(np.diff(z[:,:2],n=order,axis=0)).max(0) for z in windows]
            if np.any(new>old+.25):
                return False
    return True


def propose(actor,hands,rim,template,meshes,joints,cameras,projection,targets,
            observations,size,fps,repeats,start,cancel=lambda: None):
    """Optional confirmed reference-pair pass, never a write.

    Meshes and joints use [frame, (front, rear), vertex/bone, xyz].
    'observations' are the front partner's COCO joints on the shot clock.
    Input and output frame indices are zero-based and local to this shot.
    Restricted to the observed left arm on camera right. Unsupported mirrored
    configurations, hands already clasped, and weak evidence decline.
    """
    count=len(targets)
    n=count-start
    subject=actor.get('continuity_subject') or {}
    if (subject.get('kind')!='exchange' or not subject.get('overlap_pair')
            or any(actor.get(k) for k in ('support','hand_supports','manual','seat_event'))
            or not 20.<=fps<=60. or not 0<=start<count or min(size)<96
            or np.shape(hands)!=(count,8) or np.shape(rim)!=(count,)
            or np.shape(observations)!=(count,17,3) or np.shape(targets)!=(count,12)
            or np.shape(joints)!=(n,2,24,3) or np.shape(cameras)!=(n,4,4)
            or np.shape(projection)!=(n,3,4) or start in repeats):
        return
    window=_window(actor,targets,np.asarray(size),fps,repeats)
    if not window or window[1:]!=(0,1.):
        return
    first=window[0]
    labels=template['weights'].argmax(1)
    if (set(labels)!={0,1,2,4,5,15,16,17,18,19} or not (template['weights'].max(1)==1.).all()
            or np.shape(meshes)!=(n,2,len(labels),3)
            or not all(np.isfinite(x).all() for x in (hands,rim,meshes,joints,cameras,projection,observations))):
        return
    seen=np.flatnonzero(hands[:,7]>0.)
    if (not len(seen) or seen[0]<start+2 or seen[0] in repeats
            or not .25*fps<=first-seen[0]<=.75*fps
            or np.any(hands[seen[0]:,7]<=0.) or np.any(rim<0.)
            or np.any(targets[seen,9]!=0.) or np.any(targets[seen,10]<.95)
            or np.any(targets[seen,5]<=targets[seen,7])
            or np.max(_norm(np.diff(hands[seen,:2]-targets[seen,7:9],axis=0)))>.042*size[1]
            or np.median(targets[first:,6]-hands[first:,1])<.02*size[1]):
        return
    onset=int(seen[0])-start
    active=~np.isin(np.arange(n)+start,repeats)
    if (np.any(_norm(joints[onset:,0,20:22]-joints[onset:,1,20:21])<.15)
            or np.any(_norm(np.diff(joints[onset:,1,[16,18,20]],axis=1))<.12)):
        return
    # Normalize pixel losses. Input resolution and image aspect are unrestricted.
    scale=size[1]/256.
    proj=projection.copy()
    proj[:,:2]/=scale
    points=observations[start:].copy()
    points[:,:,:2]/=scale
    tails=targets[start:].copy()
    tails[:,5:9]/=scale
    width=hands[start:].copy()
    width[:,:5]/=scale
    head=_head(meshes,labels,rim,cameras,projection,joints[:,1,12],size,fps,repeats,start,first)
    if head is None:
        return
    turn=_yaw(points,joints,proj,active,onset,fps)
    if turn is None:
        return
    proposal=_reorient(turn,joints,meshes.astype(float),labels)
    if proposal is None or not _clear_elbow(proposal,template,joints,meshes,labels,onset,active):
        return
    mt,jt,lead=proposal
    neck=joints[:,1,12,None]
    mt[:,1,labels==15]=(mt[:,1,labels==15]-neck)@head.transpose(0,2,1)+neck
    old,new=[_project(row[:,0,16:22],proj)for row in (joints,jt)]
    mask=points[:,5:11,2]>.70
    mask[:onset]=False
    error=[_norm(z-points[:,5:11,:2]) for z in (old,new)]
    if error[1][mask].mean()>=error[0][mask].mean():
        return
    for order in (1,2):
        peaks=[_norm(np.diff(z[onset-2:,2:4],n=order,axis=0)).max(0) for z in (old,new)]
        if np.any(peaks[1]>peaks[0]+.25):
            return
    pose=joints[:,1,[13,16,18,20]].astype(float)
    ref=_shells(meshes,template,0)
    facing=np.einsum('ij,ij->i',ref[4][:,0,1],cameras[:,:3,2])
    if np.min(facing[onset:])<.60:
        return
    result=solve_arm(mt,pose,template,cameras,proj,tails,width,onset,start,repeats,fps,cancel)
    if result is None:
        return
    turns,states,stats,after=result
    tip=ref[0][:,1]+ref[1][:,1,0]*ref[2][1,0]
    source=_project(np.concatenate((pose[:,2:],tip[:,None]),axis=1),proj)
    goal=np.concatenate((tails[:,5:9].reshape(-1,2,2),width[:,None,:2]),axis=1)[onset:]
    if not _accept_projection(source[onset:],after,goal,stats,first-int(seen[0]),source[onset-2:onset]):
        return
    return dict(indices=seen,lead=lead[onset:],head=head[onset:],turns=turns,
                states=states,stats=stats,lead_mesh=mt[onset:,0],points=after*scale,
                degrees=float(turn[-1]),side=0)
