"""Keep a rear face visible when two independently observed people share an image rectangle."""
import numpy as np
from .agent_screen_pose import Head, Projection


def fit(scene,camera,rig,other_rig,shot,actor,guides,evidence,first,size,initial,current):
    from .compat import action_curves
    from .previs_actor_alignment import _placement_locked
    from .previs_pose_constraints import CHAINS, _measure, _restore, _velocity_error

    ad=rig.animation_data
    if (_placement_locked(camera,rig,shot,actor) or ad is None or ad.action is None
            or ad.action_slot is None or any(c.data_path=='delta_location' for c in ad.drivers)
            or any(c.data_path=='delta_location' for c in action_curves(ad.action,ad.action_slot,require_slot=True))):
        return current,None
    count=len(guides)
    usable=np.isfinite(guides[:,0])
    if usable.sum()<24:return current,None
    try:
        rear_head,front_head=Head(scene,rig),Head(scene,other_rig)
    except (ValueError,KeyError):
        return current,None
    valid=np.isfinite(current).all(axis=2)
    measured=evidence[:,:,:2]
    originals=measured+current
    depth=np.ones(valid.shape)
    projected=np.full((count,2),np.nan)
    head_depth=np.ones(count)
    directions=np.zeros((count,2));coeff=np.zeros((count,3))
    bones={j:rig.pose.bones[n] for ids,names in CHAINS for j,n in zip(ids,names)}
    for i in range(count):
        scene.frame_set(first+i)
        if scene.camera!=camera or rig.hide_render or other_rig.hide_render:
            usable[i]=False;continue
        pr=Projection(scene,camera)
        try:
            rear,_,_,z=rear_head.measure(rig,pr)
            front,_,_,foreground_z=front_head.measure(other_rig,pr)
        except ValueError:
            usable[i]=False;continue
        # Preserve the existing order. A larger box alone cannot establish depth.
        if z<1.15*foreground_z:
            usable[i]=False;continue
        projected[i]=[rear[0]*size[0],front[0]*size[0]]
        head_depth[i]=z
        axis=pr.world.col[0].to_3d();axis.z=0
        if axis.length<.5:
            usable[i]=False;continue
        axis.normalize();directions[i]=[axis.x,axis.y]
        v=pr.view.to_3x3()@axis
        coeff[i]=[size[0]*(pr.unit*v.x+pr.left*v.z)/pr.span_x,
                  -size[1]*(pr.unit*v.y+pr.top*v.z)/pr.span_y,-v.z]
        model_view=pr.view@rig.matrix_world
        for j in np.flatnonzero(valid[i]):depth[i,j]=-(model_view@bones[j].head).z
    indices=np.flatnonzero(usable)
    if len(indices)<24:return current,None
    held=np.zeros(count,bool);held[indices[1::3]]=True
    train=usable & ~held
    train_ix=np.flatnonzero(train)
    source_gap=guides[:,0]-guides[:,2];model_gap=projected[:,0]-projected[:,1]
    # Reject alternating identities or shots with no visible placement problem.
    sign=np.sign(np.nanmedian(source_gap[train]))
    if (not sign or np.mean(sign*source_gap[train]>0)<.94
            or np.median(sign*(source_gap[train]-model_gap[train]))<.14*np.median(guides[train,4])):
        return current,None
    requested=.55*(guides[:,0]-projected[:,0])+.45*(source_gap-model_gap)
    requested=np.where(sign*requested>0,requested,0.)
    slope=(coeff[:,0]-projected[:,0]*coeff[:,2])/head_depth
    if np.any(slope[train]<1):return current,None
    correction=np.clip(requested[train]/slope[train],-.42,.42)
    # Holdout frames and short gaps use their neighbours. Long unmeasured
    # intervals fade the placement back to the existing animation.
    axis=np.arange(count)
    base=np.interp(axis,train_ix,correction)
    nearest=np.minimum(abs(axis-train_ix[np.maximum(0,np.searchsorted(train_ix,axis)-1)]),
                       abs(axis-train_ix[np.minimum(len(train_ix)-1,np.searchsorted(train_ix,axis))]))
    base*=np.clip((11-nearest)/6,0,1)
    base=np.convolve(np.pad(base,(3,3),mode='edge'),np.ones(7)/7,mode='valid')
    base[~np.isfinite(projected[:,0])]=0
    # Every adjacent candidate must be reachable inside the frame-to-frame
    # travel budget, including on close-ups that require the largest offset.
    levels=max(17,int(np.ceil(np.max(abs(base))/.009))+1)
    weights=np.linspace(0.,1.,levels)
    amounts=base[:,None]*weights
    shift=amounts[:,:,None]*coeff[:,None,:]
    z=depth[:,None,:]+shift[:,:,2:3]
    pred=((originals[:,None,:,:]*depth[:,None,:,None]+shift[:,:,None,:2])
          /np.maximum(z[:,:,:,None],.0001)-measured[:,None,:,:])
    err=np.linalg.norm(pred,axis=3);old=np.linalg.norm(current,axis=2);tol=max(3.,size[1]*.02)
    feasible=(~np.any((err>old[:,None,:]+.75)&valid[:,None,:],axis=2)
              & ~np.any((old[:,None,:]<=tol)&(err>tol)&valid[:,None,:],axis=2))
    feasible[:,0]=True
    head=(projected[:,0,None]*head_depth[:,None]+shift[:,:,0])/(head_depth[:,None]+shift[:,:,2])
    travel=head-projected[:,0,None]
    desired=np.interp(axis,train_ix,requested[train])
    reward=np.maximum(0.,abs(desired[:,None])-abs(desired[:,None]-np.nan_to_num(travel)))
    reward*=np.clip((11-nearest)/6,0,1)[:,None]
    allowance=max(1.5,size[1]*.005)
    old_speed=_velocity_error(initial)
    scores=np.where(feasible[0],reward[0],-np.inf);parents=[]
    for i in range(1,count):
        delta=abs(amounts[i,:,None]-amounts[i-1,None,:])
        okay=delta<=.018
        common=valid[i]&valid[i-1]
        if common.any():
            step=pred[i][:,None,common,:]-pred[i-1][None,:,common,:]
            okay &= np.all(np.linalg.norm(step,axis=3)<=old_speed[i-1,common]+.90*allowance,axis=2)
        # A zero-to-zero edge retains the existing accepted action.
        okay[0,0]=True
        costs=np.where(okay,scores[None,:]-.35*delta*max(1.,np.nan_to_num(slope[i])),-np.inf)
        best=costs.argmax(axis=1);parents.append(best)
        scores=np.where(feasible[i],costs[np.arange(len(weights)),best]+reward[i],-np.inf)
    path=[int(np.argmax(scores))]
    for parent in reversed(parents):path.append(int(parent[path[-1]]))
    path=np.asarray(path[::-1]);chosen=amounts[axis,path]
    if np.max(abs(chosen))<.01:return current,None
    moved=head[axis,path]
    old_abs=abs(projected[:,0]-guides[:,0]);new_abs=abs(moved-guides[:,0])
    old_gap=abs(model_gap-source_gap);new_gap=abs(moved-projected[:,1]-source_gap)
    if (np.median(new_gap[held])>=np.median(old_gap[held])-.025*np.median(guides[held,4])
            or np.median(new_abs[held])>=np.median(old_abs[held])):return current,None
    ad=rig.animation_data;original=ad.action;slot=ad.action_slot
    if original is None or slot is None:return current,None
    slot_index=list(original.slots).index(slot);candidate=original.copy();offset=rig.delta_location.copy();keep=False
    try:
        ad.action=candidate;ad.action_slot=candidate.slots[slot_index]
        moves=chosen[:,None]*directions
        for f,move in enumerate(moves,first):
            for j in (0,1):
                rig.delta_location[j]=offset[j]+move[j]
                rig.keyframe_insert(data_path='delta_location',index=j,frame=f)
        for curve in action_curves(candidate,ad.action_slot,require_slot=True):
            if curve.data_path=='delta_location':
                for key in curve.keyframe_points:key.interpolation='LINEAR'
        final,_,_=_measure(scene,camera,rig,evidence,first,size,solve=False)
        dist=np.linalg.norm(final,axis=2)
        keep=(np.array_equal(np.isfinite(dist),valid) and
              np.all(dist[valid]<=old[valid]+.8) and not np.any((old<=tol)&(dist>tol)) and
              not np.any(_velocity_error(final)>old_speed+allowance))
        if keep:
            final_gap=[]
            final_abs=[]
            for i in np.flatnonzero(held):
                scene.frame_set(first+int(i))
                pr=Projection(scene,camera)
                try:
                    rear,_,_,z=rear_head.measure(rig,pr)
                    front,_,_,front_z=front_head.measure(other_rig,pr)
                except ValueError:
                    keep=False
                    break
                if z<1.15*front_z:
                    keep=False
                    break
                final_gap.append(abs((rear[0]-front[0])*size[0]-source_gap[i]))
                final_abs.append(abs(rear[0]*size[0]-guides[i,0]))
            keep=(keep and np.median(final_gap)<np.median(old_gap[held])-.025*np.median(guides[held,4])
                  and np.median(final_abs)<np.median(old_abs[held]))
        if keep:
            candidate.name=rig.name+' · 双人前后景';original.use_fake_user=True
            return final,dict(guide_frames=len(indices),held_out_frames=int(held.sum()),
                              peak_world_offset_m=float(np.max(abs(chosen))),
                              held_gap_median_before_px=float(np.median(old_gap[held])),
                              held_gap_median_after_px=float(np.median(final_gap)),
                              held_face_median_before_px=float(np.median(old_abs[held])),
                              held_face_median_after_px=float(np.median(final_abs)))
        return current,None
    finally:
        if not keep:
            _restore(rig,original,candidate,slot_index);rig.delta_location=offset
