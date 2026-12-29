"""Recover an independently observed arm swing that collapsed onto the other wrist."""
import numpy as np
from .previs_custom_reach import turn, _positions, _project


def _unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1.e-9)


def _lift(delta, base, rotations, view, focal, floor):
    length = np.linalg.norm(base,axis=1)
    ray = _unit(view)
    axis = delta[:,0,None]*rotations[:,:3,0]-delta[:,1,None]*rotations[:,:3,1]
    axis = _unit(axis-(axis*ray).sum(1)[:,None]*ray)
    axial = np.linalg.norm(delta,axis=1)/np.maximum(length*focal,1.e-7)
    out = np.clip(np.sqrt(np.maximum(0.,1.-axial**2)),floor,.78)
    end = axis*np.sqrt(1.-out[:,None]**2) + ray*out[:,None]
    return end*length[:,None]


def _turns(before, after, envelope):
    a,b=_unit(before),_unit(after)
    axis=np.cross(a,b)
    angles=np.arctan2(np.linalg.norm(axis,axis=1),np.sum(a*b,axis=1))
    return turn(_unit(axis),angles*envelope)


def _segment(arm, torso, camera, K, observed, height, fps):
    # Side views with the far upper arm lost against the trunk. Keep the
    # hand on that side of the body, away from the spine, through the swing.
    side=_unit(arm[:,0]-torso)
    far=-camera[:,:3,2]
    if np.quantile(np.sum(side*far,axis=1),.15)<.53:
        return
    source=observed.copy()
    pixels=_project(arm,camera,K)
    direction=_unit(arm[:,0]-camera[:,:3,3])
    optic=((arm[:,0]-camera[:,:3,3])*far).sum(1)
    focal=K[:,0,0]/np.maximum(optic,.1)
    # Distribute the shoulder reprojection residual between the two links.
    target=source[:,1]-pixels[:,0]-.25*(source[:,0]-pixels[:,0])
    upper=_lift(target,arm[:,1]-arm[:,0],camera,direction,focal,.74)
    offset=_project((arm[:,0]+upper)[:,None],camera,K)[:,0]
    lower=_lift(source[:,2]-offset,arm[:,2]-arm[:,1],camera,direction,focal,.05)
    n=len(arm)
    t=np.minimum(np.arange(n),np.arange(n)[::-1])
    weight=np.minimum(1.,t/max(3,min(n//2,round(fps*.20))))
    weight=weight*(2.-weight)
    delta=[]
    for j,goal in enumerate((upper,lower)):
        goal=np.pad(goal,((1,1),(0,0)),mode='edge')
        goal=.2*goal[:-2]+.6*goal[1:-1]+.2*goal[2:]
        delta.append(_turns(arm[:,j+1]-arm[:,j],goal,weight))
    # Let the hand follow the forearm without discarding its own articulation.
    delta.append(_turns(arm[:,2]-arm[:,1],goal,.70*weight))
    return np.stack(delta,axis=1)



def _plans(arm, other, side, cameras, intrinsics, points, size, fps, hands, repeat):
    h=size[1]
    joints=points[:,[5+side,7+side,9+side]]
    valid=(joints[:,:,2]>.55)&np.all((joints[:,:,:2]>0)&(joints[:,:,:2]<size),axis=2)
    observed=valid.all(1)
    # Bridge only a single lost wrist between independently measured elbows.
    run=observed.copy()
    run[1:-1]|=observed[2:]&observed[:-2]&valid[1:-1,:2].all(1)
    changes=np.flatnonzero(np.diff(np.r_[False,run,False]))
    pixels=_project(arm,cameras,intrinsics)
    peer=_project(other,cameras,intrinsics)[:,2]
    opposite=points[:,10-side]
    wrist=joints[:,2,:2]
    dist=lambda a,b:np.linalg.norm(a-b,axis=1)
    err=dist(wrist,pixels[:,2])
    lost=(observed & (opposite[:,2]>.55) & (err>.25*h)
          & (dist(wrist,opposite[:,:2])>.28*h)
          & (dist(peer,pixels[:,2])<.17*h) & (dist(peer,opposite[:,:2])<.12*h)
          & ((wrist[:,0]-joints[:,0,0])*(pixels[:,2,0]-pixels[:,0,0])<0))
    group=np.cumsum(~repeat)
    edge=max(1,round(fps*.065))
    for lo,hi in changes.reshape(-1,2):
        if not max(8,.38*fps)<=hi-lo<=1.5*fps:
            continue
        region=slice(lo,hi)
        if len(np.unique(group[region][lost[region]]))<max(3,round(.12*fps)):
            continue
        if any(len(np.unique(group[region][hands[region,j]]))<3 for j in (0,1)):
            continue
        start=max(0,lo-edge)
        while start and repeat[start]:
            start-=1
        end=min(len(arm),hi+edge)
        while end<len(arm) and repeat[end]:
            end+=1
        frames=np.arange(start,end)
        ix=frames[~repeat[frames]]
        owner=group[frames]-group[start]
        target=joints[ix,:,:2].astype(float)
        # Interpolate image-space offsets, never use a missing joint at the origin.
        for j in range(3):
            good=ix[valid[ix,j]&run[ix]]
            if not len(good):
                break
            for k in range(2):
                diff=joints[good,j,k]-pixels[good,j,k]
                target[:,j,k]=pixels[ix,j,k]+np.interp(ix,good,diff)
        else:
            delta=_segment(arm[ix],other[ix,0],cameras[ix],intrinsics[ix],target,h,fps)
            if delta is None:
                continue
            links=(delta[:,:2]@np.diff(arm[ix],axis=1)[...,None])[...,0]
            solved=arm[ix,:1]+links.cumsum(1)
            new=_project(solved,cameras[ix],intrinsics[ix])
            active=lost[ix]
            if not np.any(active) or not np.isfinite(new).all():
                continue
            if dist(new[:,1],target[:,2])[active].mean()>.6*err[ix][active].mean():
                continue
            if np.max(dist(new[1:,1],new[:-1,1]))>h*3.6/fps:
                continue
            if np.max(dist(new[active,0],target[active,1]))>.22*h:
                continue
            yield frames,delta[owner]


def restore(rotations, roots, rest, cameras, intrinsics, points, size, fps, samples, indices, repeats):
    """Correct only the far arm with separate hand tracks and a reversed screen swing."""
    n=len(indices)
    if n<8 or points.shape!=(n,17,3) or not 0<fps<np.inf:
        return rotations
    seen=np.zeros((n,2),bool)
    for tick,side,confidence,xy,_ in samples:
        i=int(tick)-int(indices[0])
        if not 0<=i<n or side not in (0,1) or confidence<.55:
            continue
        joint=points[i,9+side]
        if joint[2]>.55 and np.linalg.norm(joint[:2]-xy)<.08*size[1]:
            seen[i,side]=True
    if np.min(seen.sum(0))<3:
        return rotations
    repeat=np.isin(indices,repeats)
    repeat[0]=False
    xyz=_positions(rotations,roots,rest)
    arms=[xyz[:,[16+j,18+j,20+j]] for j in (0,1)]
    result=rotations
    used=np.zeros((n,2),bool)
    for side in (0,1):
        for frames,delta in _plans(arms[side],arms[1-side],side,cameras,intrinsics,
                                   points,size,fps,seen,repeat):
            if used[frames].any():
                continue
            if result is rotations:
                result=rotations.copy()
            for index,part in enumerate((16,18,20,22)):
                result[frames,part+side]=delta[:,min(index,2)]@rotations[frames,part+side]
            used[frames,side]=True
    return result
