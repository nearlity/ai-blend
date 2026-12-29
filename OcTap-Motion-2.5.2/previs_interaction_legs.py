"""Reconstruct two rigid leg chains from independent knee and ankle rays on an inverted body."""
import numpy as np

from . import base_bodies, previs_deck_contact


def _observations(points, masks, size, fps):
    """Use the tracked limb outline for short transfers; preserve losses and discontinuities."""
    result=points.copy()
    bounds={}
    for f,mask in enumerate(masks):
        y,x=np.where(mask)
        if len(x)>=12:
            lo=np.percentile([x,y],2,axis=1)
            hi=np.percentile([x,y],98,axis=1)
            bounds[f]=(lo,hi-lo)
    scale=np.asarray(size)/np.array(masks.shape[:0:-1])
    for f in bounds:
        for side in (0,1):
            knee,ankle=side,side+2
            opposite=points[f,(side^1)+2]
            if points[f,knee,2]<.45 or points[f,ankle,2]>.32 or opposite[2]<.45:
                continue
            pivot=points[f,knee,:2]/scale
            direction=pivot-opposite[:2]/scale
            distance=np.linalg.norm(direction)
            if distance<.035*masks.shape[1]:
                continue
            direction/=distance
            y,x=np.where(masks[f]);coords=np.column_stack((x,y))
            along=(coords-pivot)@direction
            lateral=abs((coords[:,0]-pivot[0])*direction[1]-(coords[:,1]-pivot[1])*direction[0])
            tail=coords[(along>np.percentile(along,91))&(lateral<.11*masks.shape[1])]
            if len(tail)<3 or np.linalg.norm(np.ptp(tail,axis=0))>.17*masks.shape[1]:
                continue
            tip=np.median(tail,axis=0)
            length=(tip-pivot)@direction
            if .065*masks.shape[1]<length<.35*masks.shape[1]:
                result[f,ankle,:2]=(tip-.04*masks.shape[1]*direction)*scale
                result[f,ankle,2]=.36
    seeds=result.copy()
    for side in (0,1):
        pair=[side,side+2]
        anchors=np.flatnonzero((seeds[:,pair,2]>.32).all(1))
        for f,(lo,span) in bounds.items():
            if f in anchors or (span<2).any():
                continue
            prev=anchors[anchors<f];after=anchors[anchors>f]
            if len(prev) and len(after) and after[0]-prev[-1]<=max(3,round(.23*fps)):
                a,b=prev[-1],after[0]
                u=(f-a)/(b-a)
                result[f,pair,:2]=(1-u)*seeds[a,pair,:2]+u*seeds[b,pair,:2]
                result[f,pair,2]=.4
                continue
            nearby=[g for g in anchors if g in bounds and abs(g-f)<=max(2,round(.12*fps))]
            proposals=[];weights=[]
            for g in nearby:
                start,extent=bounds[g]
                if (extent<2).any() or np.any((span/extent<.48)|(span/extent>1.85)):
                    continue
                if np.linalg.norm(lo+.5*span-start-.5*extent)>1.25*np.linalg.norm(extent):
                    continue
                uv=(seeds[g,pair,:2]/scale-start)/extent
                mapped=lo+uv*span
                x,y=np.rint(mapped).astype(int).T
                h,w=masks[f].shape
                if not all(masks[f,max(0,b-2):min(h,b+3),max(0,a-2):min(w,a+3)].any() for a,b in zip(x,y)):
                    continue
                proposals.append(mapped*scale);weights.append(1/abs(g-f))
            if proposals and (len(proposals)==1 or np.max(np.ptp(proposals,axis=0)/size)<.08):
                result[f,pair,:2]=np.average(proposals,axis=0,weights=weights)
                result[f,pair,2]=.4
    return result


def _chain(hip, knee, ankle, goal, confidence, K):
    """Keep both FK lengths, searching knee directions and both feasible ankle depths."""
    upper=knee-hip;lower=ankle-knee
    l1,l2=np.linalg.norm(upper),np.linalg.norm(lower)
    if min(l1,l2)<.04 or hip[2]>-.1:
        return None
    def project(p):
        return p[...,:2]/np.maximum(.05,-p[...,2:])*[1,-1]*K[[0,1],[0,1]]+K[:2,2]
    from .previs_profile_crop import _ray_sphere
    uv=(goal-K[:2,2])/K[[0,1],[0,1]]
    rays=np.column_stack((uv[:,0],-uv[:,1],-np.ones(2)))
    rays/=np.linalg.norm(rays,axis=1)[:,None]
    n=480
    i=np.arange(n)+.5;z=1-2*i/n
    r=np.sqrt(1-z*z);phi=i*(np.pi*(3-np.sqrt(5.)))
    mids=hip+l1*np.column_stack((r*np.cos(phi),r*np.sin(phi),z))
    mids=np.vstack((mids,knee,_ray_sphere(np.zeros(3),rays[0],hip,l1)))
    axial=np.maximum(.05,mids@rays[1])
    nearest=axial[:,None]*rays[1];off=nearest-mids
    distance=np.linalg.norm(off,axis=1)
    near=distance<l2
    step=np.sqrt(np.maximum(0,l2*l2-distance**2))[:,None]*rays[1]
    clipped=mids+l2*off/np.maximum(1.e-6,distance[:,None])
    tips=np.concatenate([np.where(near[:,None],nearest+sign*step,clipped) for sign in (-1,1)])
    mids=np.tile(mids,(2,1))
    # Compare errors at their physical scale to avoid favouring a distant pose.
    metric=-hip[2]/K[0,0]
    error=metric*(confidence[0]*np.linalg.norm(project(mids)-goal[0],axis=1)
                 +1.2*confidence[1]*np.linalg.norm(project(tips)-goal[1],axis=1))
    error+=.018*np.linalg.norm(mids-knee,axis=1)+.012*np.linalg.norm(tips-ankle,axis=1)
    best=int(np.argmin(error))
    return mids[best],tips[best],float(error[best])


def fit(rig, rotations, roots, indices, cameras, intrinsics, record, fps):
    with np.load(record['path'],allow_pickle=False) as archive:
        if not {'lower_limb_points','lower_mask','lower_mask_size'}<=set(archive.files):
            return
        raw=archive['lower_limb_points'];masks=archive['lower_mask'];size=archive['lower_mask_size']
    if raw.ndim!=3 or raw.shape[1:]!=(4,3) or masks.ndim!=3 or len(masks)!=len(raw):
        return
    if not np.isfinite(raw).all() or sum((raw[:,:,2]>.32).sum(1)>=2)<2:
        return
    evidence=_observations(raw,masks,size,fps)[indices]
    rest=np.array([rig.data.bones[n].head_local[:] for n in base_bodies.NAMES])@base_bodies.MODEL_TO_BODY
    world=previs_deck_contact._positions(rotations,roots,rest)
    local=np.einsum('tvi,tij->tvj',world-cameras[:,None,:3,3],cameras[:,:3,:3])
    # The measured left/right labels refer to the current person. Keep the same
    # assignment throughout a camera take, including while one ankle is hidden.
    choices=[[],[]];cost=np.zeros(2);count=np.zeros(2)
    for flip in (0,1):
        for i,data in enumerate(evidence):
            for side in (0,1):
                group=data[[side^flip,(side^flip)+2]]
                if group[:,2].min()<=.32:
                    continue
                hip,knee,ankle=1+side,4+side,7+side
                h,k,a=local[i,[hip,knee,ankle]]
                row=_chain(h,k,a,group[:,:2],group[:,2],intrinsics[i])
                if row is None:
                    continue
                mid,end,loss=row
                choices[flip].append((i,side,mid,end))
                if (raw[indices[i],[side^flip,(side^flip)+2],2]>.32).all():
                    cost[flip]+=loss;count[flip]+=1
    cost/=np.maximum(1,count)
    selected=int(count.min()>0 and cost[1]+.008<.85*cost[0])
    corrected={}
    for i,side,mid,end in choices[selected]:
        hip,knee,ankle=1+side,4+side,7+side
        h,k,a=local[i,[hip,knee,ankle]]
        cam=cameras[i,:3,:3]
        upper=cam@previs_deck_contact._rotate(k-h,mid-h,np.pi)@cam.T
        lower=cam@previs_deck_contact._rotate(a-k,end-mid,np.pi)@cam.T
        corrected[i,side]=[upper,lower]
    from mathutils import Matrix, Quaternion
    identity=Quaternion((1.,0.,0.,0.))
    for side in (0,1):
        times=[i for i,s in corrected if s==side]
        if not times:
            continue
        for i in range(len(indices)):
            near=min(times,key=lambda t:abs(indices[t]-indices[i]))
            gap=abs(indices[near]-indices[i])
            mix=max(0.,1-gap/max(2.,.20*fps))
            if mix<=0:
                continue
            transforms=corrected[near,side]
            if gap:
                transforms=[np.asarray(identity.slerp(Matrix(x.tolist()).to_quaternion(),mix).to_matrix())
                            for x in transforms]
            hip,knee,ankle=1+side,4+side,7+side
            rotations[i,hip]=transforms[0]@rotations[i,hip]
            joints=[knee,ankle,10+side]
            rotations[i,joints]=transforms[1]@rotations[i,joints]
