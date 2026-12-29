"""Small rotations of a witnessed sleeve around its fixed elbow after upper-body clearance."""
import numpy as np
from .previs_seated_motion import unit,swing,uv,smooth,clearance
from .previs_seat_clearance import _curve

def _move(v,x,r):
    return x[:,None]+(v-x[:,None])@r.transpose(0,2,1)


def separate(blocks,elbows,hands,axis,active,fps):
    n=len(active)
    lower=np.zeros((n,2))
    for side in range(2):
        fore=blocks[18+side]
        vector=hands[:,side]-elbows[:,side]
        direction=(1.-2.*side)*axis
        gap=lambda moved:np.minimum.reduce([clearance(moved,blocks[k])for k in (1,2,4,5)])
        initial=gap(fore)
        danger=active&(initial<.003)
        if not danger.any():continue
        for amount in np.arange(.005,.071,.005):
            change=swing(vector,vector+amount*direction)
            fits=gap(_move(fore,elbows[:,side],change))>=.008
            lower[danger&fits,side]=amount
            danger &= ~fits
            if not danger.any():break
        if danger.any():return
    motion=_curve(lower,fps)
    turns=[]
    for side in range(2):
        vector=hands[:,side]-elbows[:,side]
        change=swing(vector,vector+motion[:,side,None]*(1.-2.*side)*axis)
        turns.append(change)
    return np.stack(turns,1)


def _converge(src,first,fps):
    count=max(5,round(.34*fps))
    seen=(np.arange(len(src))>=first)&(src[:,[5,6,7,8,9,10,13,14],2]>.65).all(1)
    if not seen[-count:].all():return
    span=src[:,9,0]-src[:,10,0]
    shoulders=src[:,5,0]-src[:,6,0]
    near=np.max(np.abs(src[:,9:11,1]-src[:,13:15,1]),axis=1)
    hold=seen&(span>.12*shoulders)&(span<.57*shoulders)&(near<.60*shoulders)
    if not hold[-count:].all():return
    start=len(src)-count
    while start>0 and hold[start-1]:start-=1
    if np.max(span[seen])<=1.35*np.median(span[-count:]):return
    a=start-round(.23*fps)
    if a<first or not seen[a:].all():return
    t=np.clip((np.arange(len(src))-a)/max(1.,.43*fps),0.,1.)
    return t*t*(3.-2.*t)


def meet(blocks,elbows,hands,axis,C,K,src,first,fps):
    phase=_converge(src,first,fps)
    if phase is None or np.median(np.abs(C[:,:3,0]@axis))<.92:return
    active=phase>0
    old=np.stack([uv(hands[:,j],C,K)for j in range(2)],1)
    raw=src[:,9:11,:2]
    error=np.linalg.norm(old-raw,axis=2)
    if (np.median(error[active],axis=0)<.015*K[0,1,2]).any():return
    # Keep the approach on the same side of the torso and above both actual legs.
    by_side=[]
    up=np.array([0.,0.,1.])
    for side in range(2):
        h=hands[:,side]
        e=elbows[:,side]
        delta=h-e
        depth=-np.sum((h-C[:,:3,3])*C[:,:3,2],axis=1)
        correction=(raw[:,side,0]-old[:,side,0])*depth/K[:,0,0]
        sideward=smooth(correction[:,None],round(.12*fps))
        possible=[]
        for amount in (.40,.55,.70,.85,1.,1.15,1.3,1.45,1.6):
            for height in (-.015,0.,.015,.03,.045):
                aim=delta+(axis*sideward*amount+up*height)*phase[:,None]
                turn=swing(delta,aim)
                moved=_move(blocks[18+side],e,turn)
                wrist=e+(turn@delta[:,:,None])[:,:,0]
                if np.max(np.linalg.norm(wrist-h,axis=1))>.115:continue
                if min(clearance(moved,blocks[k])[active].min()for k in (0,1,2,4,5,17-side))<.006:continue
                projected=uv(wrist,C,K)
                loss=np.linalg.norm(projected-raw[:,side],axis=1)
                if loss[active].mean()>=error[active,side].mean():continue
                cost=loss[active].mean()+.45*np.mean(np.abs(projected[active,0]-raw[active,side,0]))
                possible.append((cost,turn,moved))
        if not possible:return
        by_side.append(possible)
    best=None
    for i,a in enumerate(by_side[0]):
        for j,b in enumerate(by_side[1]):
            cost=a[0]+b[0]
            if best and cost>=best[0]:continue
            gap=clearance(a[2],b[2])[active].min()
            if gap<.008:continue
            best=cost,np.stack((a[1],b[1]),1)
    if best:return best[1]


def propose(blocks,elbows,hands,axis,C,K,src,first,fps):
    active=np.arange(len(src))>=first
    turns=separate(blocks,elbows,hands,axis,active,fps)
    if turns is None:return
    updated=dict(blocks)
    for side in range(2):
        updated[18+side]=_move(blocks[18+side],elbows[:,side],turns[:,side])
    new=elbows+(turns@(hands-elbows)[...,None])[...,0]
    close=meet(updated,elbows,new,axis,C,K,src,first,fps)
    if close is not None:turns=close@turns
    return turns

def _run(context,cast,data,collision):
    if len(cast)!=1 or collision.get('rolled_back'):return
    from . import previs_finish_collision as scan, previs_seated_motion,previs_seated_contact
    from .previs_finish_ground_smoothing import _hinge_failures
    from .previs_finish_ground import _mesh_samples
    from .agent_restore_animation import _ContactExposure
    from .previs_pose_constraints import _save_curve_samples,_restore
    from .previs_sole_guard import _local_quaternions
    from .previs_seat_clearance import _other_contacts
    camera,rig,shot,actor=cast[0]
    event=actor.get('seat_event') or {}
    fps=data['fps']
    if (not rig.get('octap_planted_approach') or rig.get('octap_sitting_transition')!='sit' or not rig.get('octap_seated_contact_id')
            or rig.get('octap_block_preset')!='REFERENCE' or not scan._editable(rig)
            or not rig.animation_data or not rig.animation_data.action_slot):return
    first=int(shot['first'])
    frames=list(range(first+1,shot['end']+1))
    indices=np.arange(len(frames))
    if not previs_seated_motion._eligible(actor,shot,indices,fps):return
    planes=list(_mesh_samples(rig))
    if len(planes)!=1:return
    mesh=planes[0][0]
    _,_,groups=previs_seated_contact._body(rig)
    bones=[[rig.pose.bones[side+'_'+part]for part in ('forearm','hand')]for side in ('left','right')]
    if any(b.constraints or b.rotation_mode!='QUATERNION' for row in bones for b in row):return
    cut=str(shot['id'])
    old_report=collision.get('shots',{}).get(cut)
    if not old_report or old_report.get('contacts') or old_report.get('unmeasured'):return
    before=_other_contacts(context,mesh,frames)
    if (not before or any(frame<=first+event['first'] for frame,_,_ in before)):return
    vertices=[]
    transforms=[]
    camera_matrices=[]
    for f in frames:
        context.scene.frame_set(f)
        if rig.hide_render:return
        event_geometry=_ContactExposure(context)
        surface=event_geometry.evaluated_surface(mesh)
        if not surface or len(surface[1])!=len(groups):return
        vertices.append(np.asarray(surface[1]))
        transforms.append([[np.asarray(rig.matrix_world@b.matrix)for b in row]for row in bones])
        camera_matrices.append(np.asarray(camera.matrix_world))
    C=np.stack(camera_matrices)
    inputs=previs_seated_motion.evidence(actor,shot,indices,C,fps)
    if not inputs:return
    raw,K,src=inputs
    pose=np.asarray(transforms)
    e,h=pose[:,:,0,:3,3],pose[:,:,1,:3,3]
    v=np.stack(vertices)
    blocks={j:v[:,groups==j]for j in (0,1,2,4,5,16,17,18,19)}
    mid=np.median((blocks[1].mean(1)-blocks[2].mean(1))[event['first']:event['first']+round(.25*fps)],0)
    mid[2]=0.
    if np.linalg.norm(mid)<.1:return
    axis=unit(mid)
    turns=propose(blocks,e,h,axis,C,K,src,event['first'],fps)
    if turns is None:return
    # Ease only a small variation of the elbow, keeping both upper arms fixed.
    rot=pose[:,:,0,:3,:3]
    rot=rot/np.linalg.norm(rot,axis=2,keepdims=True)
    after=turns@rot
    low=smooth(after.reshape(len(v),-1),round(.10*fps)).reshape(after.shape)
    use=(indices>=event['transition_range'][0])
    U,_,V=np.linalg.svd(.45*after+.55*low)
    target=U@V@rot.transpose(0,1,3,2)
    if np.min(np.linalg.det(target))<.999:return
    turns[use]=target[use]
    rows={}
    for i,f in enumerate(frames):
        context.scene.frame_set(f)
        for i_side in range(2):
            turn=turns[i,i_side]
            if np.max(np.abs(turn-np.eye(3)))<1e-5:continue
            for b,quat in zip(bones[i_side],_local_quaternions(rig,bones[i_side],[turn])):
                rows.setdefault(b.name,{})[f]=(tuple(b.rotation_quaternion),tuple(quat))
    if not rows:return
    windows={(cut,rig.name):frames}
    prior=scan._source_errors(context.scene,cast,windows,data)
    if not prior:return
    hinge=_hinge_failures(context.scene,cast[0],fps)
    action=_save_curve_samples(rig,rows)
    accepted=False
    try:
        after=_other_contacts(context,mesh,frames)
        report=scan.scan(context,cast,data)[cut]
        if report.get('unmeasured') or report.get('contacts') or after is None or after:return
        if not _hinge_failures(context.scene,cast[0],fps)<=hinge:return
        current=scan._source_errors(context.scene,cast,windows,data)
        if not scan._projection_passes(prior,current,data['height'],fps):return
        if any(current.get(k,np.inf)>v+.015*data['height'] for k,v in prior.items()):return
        # The support is intentionally excluded from adjustable stage pieces.
        # A successful cast-only scan cannot prove clearance against its pad.
        for f in frames:
            context.scene.frame_set(f)
            exposure=_ContactExposure(context)
            actor_mesh=exposure.evaluated_surface(mesh)
            if not actor_mesh:return
            for obj in exposure.visible:
                if not obj.get('octap_previs_seat_actor'):continue
                part=exposure.evaluated_surface(obj)
                if not part or exposure.overlap(actor_mesh[0],part[0]):return
        accepted=True
        return dict(shot=cut,objects=[rig.name],method='seated_forearm_clearance',
                    first=frames[0],last=frames[-1],prior_pairs=len(before))
    finally:
        if not accepted:_restore(rig,*action)


def finish(context,cast,data,collision):
    f,sub=context.scene.frame_current,context.scene.frame_subframe
    try:
        return _run(context,cast,data,collision)
    except (ValueError,IndexError,KeyError,OSError,np.linalg.LinAlgError):
        return None
    finally:
        context.scene.frame_set(f,subframe=sub)
