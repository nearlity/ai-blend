"""Couple a witnessed clasp and waist handoff on exchange rigs without changing the camera."""
import numpy as np

from .previs_exchange_clearance import _filter
from .previs_exchange_shoulder import _shells, _evaluate, _norm, _unit, _pixels


def _ease(x):
    a = np.clip(x, 0., 1.)
    return a*a*(3.-2.*a)


def _smooth(x, radius):
    return _filter(x.reshape(len(x), -1), max(2, round(radius))).reshape(x.shape)


def _clue(raw, gap, height, fps):
    lo, hi = gap
    if not (.9*fps <= lo < hi < len(raw)-.8*fps and .3*fps < hi-lo < 3.*fps):
        return
    # The opposite wrists must be independently observed before either identity vanishes.
    candidates = []
    for side in (0, 1):
        a, b = raw[:lo, 0, 9+side], raw[:lo, 1, 10-side]
        seen = ((a[:,2]>.68)&(b[:,2]>.68)&(_norm(a[:,:2]-b[:,:2])<.085*height))
        dates = np.flatnonzero(seen)
        if len(dates) > .68*fps and dates[-1] > lo-.45*fps:
            candidates.append((side,dates))
    if len(candidates)!=1:
        return
    side, dates = candidates[0]
    # The open arm visibly changes from hanging to a cross-body waist hold.
    e, w = raw[:,0,8-side], raw[:,0,10-side]
    valid = ((e[:,2]>.6)&(w[:,2]>.6))
    lead = np.flatnonzero(valid[:lo])
    exit_ = np.flatnonzero(valid[hi:])+hi
    if not len(lead) or not len(exit_) or lead[-1]<lo-.35*fps or exit_[0]>hi+.35*fps:
        return
    other = np.r_[lead[-max(2,round(.25*fps)):], exit_[:max(2,round(.25*fps))]]
    sign = 1.-2.*side
    if np.median((w[other,0]-e[other,0])*sign) < height*.085:
        return
    raised = np.flatnonzero(valid[:lo] & ((w[:lo,0]-e[:lo,0])*sign>height*.045))
    hanging = valid[:lo] & ((w[:lo,1]-e[:lo,1])>.075*height) & ((w[:lo,0]-e[:lo,0])*sign<0.)
    if (len(raised)<.15*fps or not np.any(hanging)
            or np.count_nonzero(hanging[:raised[0]])<.2*fps):
        return
    return side, dates, int(raised[-1]), other


def _offset(mesh, joints, template, view, camera, projection, gap, clue, fps):
    side, dates, start, other = clue
    lo, hi = gap
    ticks = np.arange(len(mesh))
    weight = _ease((ticks-lo+.73*fps)/(.73*fps))*_ease((hi+1.44*fps-ticks)/(1.*fps))
    depth = np.sum((joints[:,0,9]-joints[:,1,9])*view[:,2],1)
    # Bring the more distant shoulder within reach only while both soles are out of view.
    lateral = (2.*side-1.)*.362
    gap_weight = _ease((ticks-(lo+hi)*.5)/max(1.,(hi-lo)*.5))
    motion = -(np.clip(depth-.345,0.,.32)+.218*gap_weight)[:,None]*view[:,2] + lateral*view[:,0]
    pre = _ease((ticks-dates[-1]+1.24*fps)/(.42*fps))*_ease((lo-ticks)/(.75*fps))
    reach = np.clip(depth-.31,0.,.218)*pre
    shift=motion*weight[:,None]-reach[:,None]*view[:,2]
    return _smooth(shift[:,:2],fps*.21)

def _score(points, fore, axis, shell, i, goal, pole, directions, current, weight, kind, sign, projection, height):
    """Score the end face, not the wrist (the wrist sits inside the block)."""
    center = fore + np.sign((axis[:,0]*directions[:,1]).sum(1))[:,None]*axis[:,0]*shell[2][1,0]
    gap = _norm(center-goal)
    e = _norm(points[:,0]-pole)
    loss = (gap/.055)**2 + (3.5 if kind=='shoulder' else 1.6)*(e/.085)**2
    if kind=='wrap':
        across = (directions[:,1] @ _unit(projection[0,:3]-projection[2,:3]*np.dot(projection[0,:3],projection[2,:3])))*sign
        loss += weight**2*1000.*np.maximum(0.,.53-across)**2
        loss += np.maximum(0.,(center-goal)@projection[2,:3])**2/.034**2
    if kind=='clasp':
        pred=_pixels(projection,points[:,0])
        elbow=_pixels(projection,pole)
        loss += ((_norm((pred-elbow)*[1.,1.7])) / (.022*height))**2*weight**2
        loss += 4.*(_norm(_pixels(projection,center)-_pixels(projection,goal)) / (.035*height))**2
    bend = np.sum(directions[:,0]*directions[:,1],axis=1)
    loss += np.maximum(0.,abs(bend)-.84)**2/.024**2
    loss += ((directions-current)**2).sum((1,2))*(.8+25.*(1-weight)**2)
    return loss,center


def _fit_arm(mesh, joints, template, view, projection, who, side, goals, poles, weight, kind, fps, height, skip=()):
    shell = _shells(mesh[:,[1-who,who]], template, side)
    arm = joints[:,who][:,[16+side,18+side,20+side]]
    current = _unit(np.diff(arm,axis=1))
    tip_length = _norm(shell[0][:,1]-arm[:,1])+shell[2][1,0]
    labels = sorted(set(template['weights'].argmax(1)))
    tick = np.flatnonzero(weight>0.)
    if not len(tick):
        return
    dates=np.arange(tick[0],tick[-1]+1)
    sign=2.*side-1. if kind=="wrap" else 1.-2.*side
    # Pose lattice in the camera frame. Use a local refinement around the best few states.
    xyz = np.array(np.meshgrid(np.linspace(-.17,.17,4),[-.09,0.,.09],np.linspace(-.22,.22,5))).reshape(3,-1).T
    hooks = np.deg2rad(np.array([-110.,-68.,-38.,-18.,0.,18.,38.,68.,110.]))
    beam=[];links=[];prior=None
    def eval_arm(i, dirs):
        turns, tips, gap, fore, axes = _evaluate(arm[i],shell,i,dirs)
        for tag in skip:
            if weight[i]>.4 or kind=='clasp':
                gap[:,:,labels.index(tag)] = np.inf
        if kind=='clasp':
            gap[:,0,shell[6]]-=.015
        clear=gap.min((1,2))
        if kind=='clasp' and not skip:
            gap[:,1,labels.index(19-side)]+=.0025
            clear=gap.min((1,2))
        cost,cap=_score(tips,fore,axes,shell,i,goals[i],poles[i],dirs,current[i],weight[i],kind,sign,projection[i],height)
        loss = cost + np.maximum(0.,.008-clear)**2/.003**2 + (clear<.003)*1.e4
        if kind=='clasp' and not skip:
            from .previs_exchange_hold import cross_gap
            idx=labels.index(19-side)
            contact=np.maximum(gap[:,1,idx]-.0025,cross_gap(fore,axes,shell[2][1],shell[3][i,idx],shell[4][i,idx],shell[5][idx]))
            loss+=weight[i]**4*np.maximum(0.,contact-.002)**2/.0035**2
        return loss,clear,cap,turns,tips
    for i in dates:
        # Solve two links around a pole on the witnessed side of the elbow.
        base=arm[i,0];u=_norm(arm[i,1]-base);v=tip_length[i]
        reach=goals[i]+xyz@view[i]-base
        axis=_unit(reach)
        dist=np.clip(_norm(reach),abs(v-u)+.09,u+v-.009)
        a=(dist**2+u*u-v*v)/(2.*dist)
        b=np.sqrt(np.maximum(1.e-9,u*u-a*a))
        cross=_unit(np.cross(axis,poles[i]-base))
        perp=np.cross(cross,axis)
        elbow=(axis*a[:,None])[:,None,:]+b[:,None,None]*(perp[:,None]*np.cos(hooks)[None,:,None]+cross[:,None]*np.sin(hooks)[None,:,None])
        dirs=_unit(np.stack([elbow,(axis*dist[:,None])[:,None,:]-elbow],axis=2).reshape(-1,2,3))
        dirs=np.concatenate((current[i:i+1],dirs))
        if kind=='wrap':
            u=np.array(np.meshgrid([-.65,-.3,0.,.24],[.32,.66,.87],[-1.,-.5])).reshape(3,-1).T
            v=np.array(np.meshgrid([.42,.88],[.1,.37,.7],[-1.,-.5,0.,.4])).reshape(3,-1).T
            u[:,0]*=-sign;v[:,0]*=-sign
            grid=_unit(np.stack([np.repeat(u,len(v),0),np.tile(v,(len(u),1))],1)@view[i])
            dirs=np.concatenate((dirs,grid))
        if prior is not None:
            dirs=np.concatenate((dirs,prior,_unit(prior+current[i])))
        loss,clear,caps,turns,tips=eval_arm(i,dirs)
        keep=np.argsort(loss)[:56]
        local=loss[keep]
        states=dirs[keep]
        if prior is not None:
            distance=np.sum((prior[:,None]-states[None])**2,axis=(2,3))
            cross=total[:,None]+distance*180.+np.maximum(0.,distance-.075)*5000.
            links.append(cross.argmin(0))
            local=local+cross.min(0)
        total=local
        prior=states
        beam.append(states)
    j=total.argmin()
    seq=[beam[-1][j]]
    for i,link in reversed(list(enumerate(links))):
        j=link[j];seq.append(beam[i][j])
    select=np.array(seq[::-1])
    ref=current.copy()
    ref[dates]=select
    rng=np.random.default_rng(11)
    local=np.vstack((np.eye(6),-np.eye(6),rng.uniform(-1.,1.,(26,6)))).reshape(-1,2,3)
    for sweep in range(6):
        for i in (dates if sweep%2==0 else dates[::-1]):
            prev=ref[max(0,i-1)];nxt=ref[min(len(ref)-1,i+1)]
            avg=.5*(prev+nxt)
            rate=.125*(.72**sweep)
            dirs=_unit(np.vstack((ref[i:i+1],avg[None],avg[None]+rate*local,ref[i][None]+rate*local)))
            loss,clear,_,_,_=eval_arm(i,dirs)
            smooth=((dirs-avg)**2).sum((1,2))
            bend=np.maximum(0.,((dirs-prev)**2).sum((1,2))-.07)+np.maximum(0.,((dirs-nxt)**2).sum((1,2))-.07)
            ref[i]=dirs[np.argmin(loss+450.*smooth+2000.*bend)]
    turns=np.tile(np.eye(3),(len(arm),2,1,1))
    caps=np.zeros_like(arm[:,0])
    groups=template['weights'].argmax(1)
    for i in range(len(arm)):
        _,clear,cap,rot,tips=eval_arm(i,ref[i:i+1])
        caps[i]=cap[0]
        if weight[i]<=0.:continue
        turns[i]=rot[0]
        for j,g in enumerate([16+side,18+side]):
            origin=arm[i,j]
            dest=origin if j==0 else tips[0,0]
            select=groups==g
            mesh[i,who,select]=(mesh[i,who,select]-origin)@turns[i,j].T+dest
    return turns,caps


def _blend(mesh,template,who,side,joints,weight,goal,elbow):
    labels=template['weights'].argmax(1)
    start=mesh[:,who,labels==18+side]
    tip=start[:,::2].mean(1)
    old=joints[:,who,18+side]
    return tip+(goal-tip)*weight[:,None],old+(elbow-old)*weight[:,None]


def _solve(mesh,joints,template,view,camera,projection,raw,gap,height,fps):
    clue=_clue(raw,gap,height,fps)
    if clue is None:return
    side,dates,start,other=clue
    lo,hi=gap
    n=len(mesh);ticks=np.arange(n)
    root=_offset(mesh,joints,template,view,camera,projection,gap,clue,fps)
    mesh[:,0,:,:2]+=root[:,None]
    joints[:,0,:,:2]+=root[:,None]
    sign=1.-2.*side
    right=view[:,0]*sign;down=view[:,1];forward=view[:,2]
    turns={}
    # Protract the circling clavicle, preserving shoulder width and the same bone length.
    from .previs_exchange_clearance import _rotation
    collar=13+1-side
    axis=np.broadcast_to(np.array([0.,0.,1.]),(n,3))
    t=_ease((ticks-lo+1.1*fps)/fps)*_ease((hi+1.46*fps-ticks)/(.71*fps))
    R=_rotation(view[:,2],-sign*np.deg2rad(29.)*t)@_rotation(axis,sign*np.deg2rad(20.)*t)
    pivot=joints[:,0,collar]
    child=joints[:,0,17-side]
    lower=_ease((ticks-(lo+hi)*.5)/(.5*fps))*_ease((hi+1.26*fps-ticks)/(.66*fps))
    a=_unit(child-pivot)
    b=_unit(np.einsum('ijc,ic->ij',R,a)+lower[:,None]*(.72*down-.18*forward))
    axis_dir=np.cross(a,b)
    idle=_norm(axis_dir)<1.e-6
    axis_dir[idle]=view[idle,0]
    R=_rotation(axis_dir,np.where(idle,0.,np.arccos(np.clip(np.sum(a*b,axis=1),-1.,1.))))
    keep=np.isin(template['weights'].argmax(1),[17-side,19-side])
    for arr,idx in ((mesh,keep),(joints,[17-side,19-side,21-side])):
        arr[:,0,idx]=(arr[:,0,idx]-pivot[:,None])@R.transpose(0,2,1)+pivot[:,None]
    turns[0,2]=R
    R=_rotation(view[:,2],sign*np.deg2rad(25.)*t)
    pivot=joints[:,1,13+side]
    keep=np.isin(template['weights'].argmax(1),[16+side,18+side])
    for arr,idx in ((mesh,keep),(joints,[16+side,18+side,20+side])):
        arr[:,1,idx]=(arr[:,1,idx]-pivot[:,None])@R.transpose(0,2,1)+pivot[:,None]
    turns[1,2]=R
    # The partner places a hand on the far shoulder.
    weight=_ease((ticks-lo+1.1*fps)/(.85*fps))*_ease((hi+1.42*fps-ticks)/(.77*fps))
    pole=joints[:,1,16+side]-.26*right-.081*down+.082*forward
    aim=joints[:,0,17-side]-.098*right-.06*down+.20*forward
    goal,elbow=_blend(mesh,template,1,side,joints,weight,aim,pole)
    turns[1,side],_= _fit_arm(mesh,joints,template,view,projection,1,side,goal,elbow,weight,'shoulder',fps,height,(17-side,19-side))
    # A low return arm must remain on the camera side of the waist.
    weight=_ease((ticks-lo+1.05*fps)/(.95*fps))*_ease((hi+1.89*fps-ticks)/(.8*fps))
    core=joints[:,1,6]
    aim=core+.045*right+.028*down-.21*forward
    pole=core-.337*right-.04*down-.206*forward
    goal,elbow=_blend(mesh,template,0,1-side,joints,weight,aim,pole)
    turns[0,1-side],_= _fit_arm(mesh,joints,template,view,projection,0,1-side,goal,elbow,weight,'wrap',fps,height)
    turns.update(_grip(mesh,joints,template,view,camera,projection,raw,gap,height,fps,clue))
    return turns,root

def _grip(mesh,joints,template,view,camera,projection,raw,gap,height,fps,clue):
    side,dates,_,_=clue
    lo,hi=gap
    n=len(mesh);ticks=np.arange(n)
    a=raw[:,0,9+side]
    b=raw[:,1,10-side]
    # The visible hand on the partner is allowed to carry the clasp only up to first contact.
    pre=np.flatnonzero((ticks<dates[0])&(b[:,2]>.65))
    seen=np.r_[pre,dates]
    anchor=np.vstack((b[pre,:2],.5*(a[dates,:2]+b[dates,:2])))
    xy=np.stack([np.interp(ticks,seen,x)for x in anchor.T],axis=1)
    center=np.stack([_pixels(p,j[1,15])for p,j in zip(projection,joints)])
    sidevec=(1.-2.*side)
    pos=xy[dates[-1]]-center[dates[-1]]
    pos[0]=sidevec*max(sidevec*pos[0],.19*height)
    xy[lo:]=center[lo:]+pos
    xy=_smooth(xy,fps*.16)
    depth=((.5*(joints[:,0,16+side]+joints[:,1,17-side])-camera)*view[:,2]).sum(1)
    xyz=np.linalg.solve(projection[:,:,:3],(np.c_[xy,np.ones(n)]*depth[:,None]-projection[:,:,3])[:,:,None])[:,:,0]
    right=view[:,0]*sidevec;down=view[:,1];front=view[:,2]
    weight=_ease((hi+.74*fps-ticks)/(.9*fps))
    weight*=_ease((ticks-seen[0]+.35*fps)/(.35*fps))
    turns={}
    pole=xyz+.045*right+.244*down+.035*front
    arm=xyz+.059*front-.116*front*_ease((lo-ticks)/(.5*fps))[:,None]
    goal,elbow=_blend(mesh,template,0,side,joints,weight,arm,pole)
    turns[0,side],tip=_fit_arm(mesh,joints,template,view,projection,0,side,goal,elbow,weight,'clasp',fps,height,(17-side,19-side))
    pole=xyz-.142*right+.27*down-.215*front
    aim=tip-.116*front
    observed=raw[:,1,8-side]
    usable=dates[observed[dates,2]>.62]
    if len(usable)>.5*fps:
        pos=np.stack([np.interp(ticks,usable,c)for c in observed[usable,:2].T],1)
        depth=((pole-camera)*front).sum(1)
        match=np.linalg.solve(projection[:,:,:3],(np.c_[pos,np.ones(n)]*depth[:,None]-projection[:,:,3])[:,:,None])[:,:,0]
        pole+=(match-pole)*_ease((lo-ticks)/(.25*fps))[:,None]
    goal,elbow=_blend(mesh,template,1,1-side,joints,weight,aim,pole)
    turns[1,1-side],near=_fit_arm(mesh,joints,template,view,projection,1,1-side,goal,elbow,weight,'clasp',fps,height)
    return turns

def _sample(context, frames, sequence, objects, cam, width, height, length):
    from .previs_exchange_install import _joints
    from .previs_exchange_clearance import _read_surface
    mesh, joints, project, basis, centers=[],[],[],[],[]
    scene=context.scene
    for frame, pair in zip(frames,sequence):
        scene.frame_set(frame)
        if scene.camera != cam or not all(r.visible_get() and not r.hide_render for r in pair):
            raise ValueError('Exchange no longer has one live pair')
        graph=context.evaluated_depsgraph_get()
        view=np.asarray(cam.calc_matrix_camera(graph,x=width,y=height,
                        scale_x=scene.render.pixel_aspect_x,scale_y=scene.render.pixel_aspect_y)
                        @ cam.matrix_world.inverted())
        project.append([(view[3]+view[0])*(width/2.),(view[3]-view[1])*(height/2.),view[3]])
        world=np.asarray(cam.matrix_world)
        basis.append(world[:3,:3].T*np.array([[1.],[-1.],[-1.]]))
        centers.append(world[:3,3])
        mesh.append([_read_surface(objects[r],graph,length) for r in pair])
        joints.append(_joints(pair))
    return (np.asarray(mesh),np.asarray(joints),np.asarray(basis),np.asarray(centers),np.asarray(project))


def _keys(scene, frames, sequence, side, turns, root):
    from .previs_sole_guard import _local_quaternions
    from .base_bodies import NAMES
    edits={}; offsets={}
    for i,(frame,pair) in enumerate(zip(frames,sequence)):
        scene.frame_set(frame)
        for who,rig in enumerate(pair):
            for arm in (0,1):
                idx=[16+arm,18+arm]
                rot=turns[who,arm][i]
                if arm==(side if who else 1-side):
                    collar=turns[who,2][i]
                    rot=np.concatenate((collar[None],rot@collar))
                    idx.insert(0,13+arm)
                if np.max(np.abs(rot-np.eye(3)))<1.e-6:
                    continue
                bones=[rig.pose.bones[NAMES[j]]for j in idx]
                for bone,q in zip(bones,_local_quaternions(rig,bones,rot)):
                    sampled=edits.setdefault(rig,{}).setdefault(bone.name,{})
                    if frame-1 in sampled:
                        q.make_compatible(sampled[frame-1][1])
                    sampled[frame]=None,q
            if not who and _norm(root[i])>1.e-7:
                offsets.setdefault(rig,np.zeros_like(root))[i]=root[i]
    return edits,offsets


def _prepare(context, cast, data, cut):
    from pathlib import Path
    from . import previs_contact_gap as gaplib, previs_frame_continuity as continuity
    from .previs_exchange_install import _ready
    from .previs_exchange_clearance import _roles
    members=[(cam,r,sh,a)for cam,r,sh,a in cast if str(sh['id'])==cut
             and (a.get('continuity_subject')or{}).get('overlap_pair')]
    if len(members)!=3 or len({t[0] for t in members})!=1 or not all(_ready(t[1])for t in members):
        return
    cam,_,shot,_=members[0]
    if any(shot.get(key)for key in ('held_props','contact_groups','grasp_segments')):
        return
    n=shot['end']-shot['first']
    actors=[m[3]for m in members]
    roles=_roles(actors,n)
    if not roles or any(a.get(k) for a in actors for k in ('support','seat_event','manual','hand_supports')):
        return
    gap=actors[0]['continuity_subject'].get('gap')
    if len(gap or ())!=2 or not 0 < gap[0] < gap[1] < n or any(
            a['continuity_subject'].get('gap')!=gap for a in actors):
        return
    w,h,fps=data['width'],data['height'],data['fps']
    observed=actors[0]['continuity_subject'].get('observed_arm')
    if (not observed or observed[0] <= gap[1]+2.*fps or
            not (12.<=fps<=60. and n<=1200)):
        return
    subjects=continuity._observations(Path(shot['camera']).parent.parent,actors,n,fps)
    if len(subjects)!=len(members):
        return
    sequence=np.empty((n,2),object)
    raw=np.zeros((n,2,17,3))
    for sub in subjects:
        i=sub['index']
        actor=actors[i]
        k=roles[0].index(str(actor['id']))
        ids=sub['ids']
        if any(r is not None for r in sequence[ids,k]):
            return
        sequence[ids,k]=members[i][1]
        raw[ids,k]=sub['body'][ids]
    if any(r is None for r in sequence.ravel()):
        return
    clue=_clue(raw,gap,h,fps)
    if not clue or clue[0]!=roles[1]:
        return
    template=gaplib._resources(Path(gaplib.__file__).parent)[1]
    length=len(template['vertices'])
    objects={}
    for _,r,_,_ in members:
        mesh=[t for t in r.children_recursive if t.type=='MESH' and t.find_armature()==r]
        if len(mesh)!=1 or len(mesh[0].data.vertices)!=length:
            return
        objects[r]=mesh[0]
    first=shot['first']+1
    frames=range(first,first+n)
    mesh,joints,view,camera,projection=_sample(context,frames,sequence,objects,cam,w,h,length)
    lo,hi=gap
    labels=template['weights'].argmax(1)
    for i in range(max(0,clue[1][-1]-round(fps*1.65)),min(n,hi+round(fps*1.75))):
        # No changes to a visible planted step.
        if any(_pixels(projection[i],mesh[i,0,labels==part])[:,1].max()<=h*1.04 for part in (4,5)):
            return
    original=mesh.copy()
    turns,root=_solve(mesh,joints,template,view,camera,projection,raw,gap,h,fps)
    side,dates,_,_=clue
    def separation(surface):
        tip_a=surface[:,0,labels==18+side][:,::2].mean(1)
        tip_b=surface[:,1,labels==19-side][:,::2].mean(1)
        return np.median(_norm(tip_a[dates]-tip_b[dates]))
    if (not np.isfinite(mesh).all() or
            not separation(mesh)<min(.19,.73*separation(original))):
        return
    edits,offsets=_keys(context.scene,frames,sequence,clue[0],turns,root)
    return edits,offsets,frames,sequence,objects,original,mesh,projection,clue,gap,labels


def attempt(context,cast,data,cut,before):
    """Install the mutually observed handoff only if both actions pass the same trial."""
    from . import previs_finish_collision as finish
    from .previs_pose_constraints import _save_curve_samples, _restore
    from .previs_exchange_clearance import _read_surface
    scene=context.scene
    old=scene.frame_current,scene.frame_subframe
    backups=[]
    note=dict(shot=cut,method='observed_exchange_grip')
    try:
        samples=_prepare(context,cast,data,cut)
        if samples is None:
            return before,None
        edits,offsets,frames,sequence,objects,original,mesh,projection,clue,gap,labels=samples
        for rig,values in edits.items():
            backups.append((rig,*_save_curve_samples(rig,values)))
            if rig in offsets:
                finish._position_keys(scene,rig,frames[0],offsets[rig])
        touched={f for rows in edits.values()for keys in rows.values()for f in keys}
        for frame in sorted(touched):
            scene.frame_set(frame)
            i=frame-frames[0]
            graph=context.evaluated_depsgraph_get()
            actual=np.stack([_read_surface(objects[r],graph,len(labels))for r in sequence[i]])
            if np.max(_norm(actual-mesh[i]))>.002:
                return before,dict(note,rollback='unexpected_transform')
        span={cut:touched}
        after=finish.scan(context,cast,data,frames_by_shot=span)
        prior=finish._contacts_at(before,span)
        if (any(k not in prior or v>prior[k]+.0001 for k,v in finish._contacts_at(after,span).items())
                or not finish._missing_at(after,span)<=finish._missing_at(before,span)):
            return before,dict(note,rollback='clearance')
        result=finish._replace_checked(before,after,span)
        backups.clear()
        return result,dict(note,objects=[r.name for r in edits],first=min(touched),last=max(touched))
    except (KeyError,ValueError,RuntimeError,IndexError,TypeError,OSError,np.linalg.LinAlgError) as exc:
        return before,dict(note,rollback=type(exc).__name__)
    finally:
        for item in reversed(backups):
            _restore(*item)
        scene.frame_set(old[0],subframe=old[1])
