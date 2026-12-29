"""Protect a measured high leg in a paired lateral exchange from ground fitting."""
from pathlib import Path
import numpy as np

if __package__:
    from .previs_block_motion import align
    from .previs_deck_contact import _positions
else:
    from previs_block_motion import align
    from previs_deck_contact import _positions


def _smooth(x, good, fps):
    ids = np.flatnonzero(good)
    dense = np.column_stack([np.interp(np.arange(len(x)),ids,v[ids]) for v in x.T])
    for _ in range(max(1,round(fps*.055))):
        p = np.pad(dense,((1,1),(0,0)),mode='edge')
        dense = .2*(p[:-2]+p[2:])+.6*dense
    return dense


def _witness(body, other, size, fps):
    """Joint confidence alone is insufficient for an ankle overlapping a bystander."""
    h = size[1]
    n = len(body)
    if not .42*fps<=n<=8*fps or not np.isfinite(body).all() or not np.isfinite(other).all():
        return
    c = body[:,:,2]
    xy = body[:,:,:2]
    shoulders = xy[:,5:7].mean(1)
    hips = xy[:,11:13].mean(1)
    torso = np.linalg.norm(hips-shoulders,axis=1)
    trunk = ((c[:,5:7].min(1)>.37)&(c[:,11:13].mean(1)>.45)&(c[:,0]>.55)
             &(hips[:,1]-shoulders[:,1]>.36*torso)&(torso>.05*h)&(torso<.44*h))
    if trunk.sum()<.49*n:
        return
    scale = np.median(torso[trunk])
    facing = other[:,0,:2]-hips
    for side in range(2):
        knee = xy[:,13+side]-xy[:,11+side]
        foot = xy[:,15+side]-xy[:,11+side]
        shin = foot-knee
        # A sustained, outstretched chain towards an independently seen partner,
        # and a lower leg earlier or later in the same shot.
        dist = np.linalg.norm(facing-foot,axis=1)
        good = (trunk&(c[:,13+side]>.5)&(c[:,15+side]>.5)&(other[:,0,2]>.40)
                &(np.abs(foot[:,0])>.80*scale)&(foot[:,1]<.23*scale)&(knee[:,1]<.18*scale)
                &(np.sign(foot[:,0])*facing[:,0]>.91*scale)&(dist<1.7*scale)
                &(np.sign(foot[:,0])*knee[:,0]>.19*scale)&(np.sign(foot[:,0])*shin[:,0]>.20*scale)
                &(np.linalg.norm(foot,axis=1)<2.45*scale))
        high = np.flatnonzero(good)
        if (len(high)<max(3,round(.10*fps)) or np.ptp(high)>.80*fps
                or len(set(np.sign(foot[high,0])))>1 or np.min(np.diff(high))!=1
                or (trunk&(c[:,13+side]>.52)&(knee[:,1]>.34*scale)).sum()<max(3,.12*fps)):
            continue
        return side,high,trunk,scale


def _project(x,p,size):
    v = np.einsum('tij,tj->ti',p[:,:,:3],x)+p[:,:,3]
    return ((v[:,:2]*[1.,-1.])/v[:,3:4]+1.)*np.asarray(size)/2


def _solve(body,proof,cams,proj,r,t,model,size,fps,depth):
    """Keep the original person, camera, arm animation and every bone length."""
    rest,vertices,groups = model
    side,high,trunk,scale = proof
    p = _positions(r,t,rest)
    old = _project(p[:,7+side],proj,size)
    if np.median(old[high,1]-body[high,15+side,1]) < .50*scale:
        return
    n = len(r)
    h = body[:,11:13,:2].mean(1)
    sh = body[:,5:7,:2].mean(1)
    hips = _smooth(h,trunk,fps)
    shoulder = _smooth(sh,trunk,fps)
    joint = _project(p[:,1:3].mean(1),proj,size)
    up = np.array([0.,0.,1.])
    ppm = joint[:,1]-_project(p[:,1:3].mean(1)+up,proj,size)[:,1]
    if (ppm<scale).any() or (ppm>4*scale).any():
        return
    # Independent vertical travel of the pelvis and the support foot. A
    # cropped support foot does not license lifting a grounded performer.
    rise = np.clip((joint[:,1]-hips[:,1])/ppm,0.,.84)
    support = body[:,16-side]
    baseline = _project(p[:,8-side],proj,size)
    air = (rise>.21)&(support[:,2]>.52)&(baseline[:,1]-support[:,1]>.60*scale)
    a,b = high[0],high[-1]
    airborne = air[a:b+1].sum()>=max(2,.08*fps)
    # Include a visible follow-through when left/right labels swap under
    # foreshortening. Only accept the continuing ankle on the same side
    # of the performer, and only while it remains clear of the ground.
    sign = np.sign(body[a,15+side,0]-h[a,0])
    foot = body[:,15+side].copy()
    if airborne:
        while b+1<n and b-high[-1]<.25*fps and rise[b+1]>.20:
            b += 1
    else:
        for j in range(b+1,min(n,b+1+round(.20*fps))):
            candidates = [pt for pt in body[j,15:17] if pt[2]>.58 and
                          (pt[0]-hips[j,0])*sign>.52*scale and pt[1]<hips[j,1]+.35*scale]
            if not candidates:
                break
            foot[j] = min(candidates,key=lambda x:np.linalg.norm(x[:2]-foot[j-1,:2]))
            b = j
    weight = np.clip(1.-np.maximum(a-np.arange(n),np.arange(n)-b)/max(3,.22*fps),0.,1.)
    weight = weight**2*(3.-2.*weight)
    active = weight>0
    right = cams[:,:3,0]
    forward = -cams[:,:3,2]
    R,T = r.copy(),t.copy()
    if airborne:
        T[:,2] += weight*rise
        # Preserve a measured change in the lean instead of a torso tilted
        # away from its own raised leg, keeping every arm in its local pose.
        axis = shoulder-hips
        prior = _project(p[:,16:18].mean(1),proj,size)-joint
        turn = np.arctan2(axis[:,0],-axis[:,1])-np.arctan2(prior[:,0],-prior[:,1])
        for i in np.flatnonzero(active):
            angle = np.clip(turn[i],-.82,.82)*weight[i]
            move = align(up.copy(),np.cos(angle)*up+np.sin(angle)*right[i])
            R[i] = move@R[i]
    for leg in (side,1-side):
        if leg!=side and not airborne:
            break
        hi,kn,an = 1+leg,4+leg,7+leg
        knee = body[:,13+leg]
        ankle = foot if leg==side else body[:,15+leg]
        # Interpolate a lost joint only between nearby reliable observations.
        allowed = active&(knee[:,2]>.50)&(body[:,11+leg,2]>.36)
        trusted = active&(ankle[:,2]>.5)
        if leg==side:
            allowed &= (knee[:,0]-hips[:,0])*sign>.16*scale
            trusted &= (ankle[:,0]-hips[:,0])*sign>.42*scale
        if not allowed.any() or not trusted.any():
            continue
        bend = _smooth(knee[:,:2],allowed,fps)
        tip = _smooth(ankle[:,:2],trusted,fps)
        hip = _smooth(body[:,11+leg,:2],trunk,fps)
        if leg==side and not airborne:
            projected = .5*(hip+tip)
            bend = np.where((np.arange(n)>high[-1])[:,None],projected,bend)
        for start,end,line in ((hi,kn,bend-hip),(kn,an,tip-bend)):
            for i in np.flatnonzero(active):
                observed = right[i]*line[i,0]-up*line[i,1]
                z = max(.35,np.linalg.norm(observed)/scale)
                dest = observed+forward[i]*scale*z*(depth if leg==side else -depth)
                old_axis = R[i,start]@(rest[end]-rest[start])
                target = (1.-weight[i])*old_axis+weight[i]*dest*np.linalg.norm(old_axis)/max(np.linalg.norm(dest),1.e-6)
                R[i,start] = align(old_axis,target)@R[i,start]
        if not airborne:
            # Correct the perspective error of the raised ankle without
            # changing either bone length or the planted support.
            shifted = _positions(R,T,rest)
            origin = _project(shifted[:,hi],proj,size)
            def elevation(v):
                return np.arctan2(origin[:,1]-v[:,1],sign*(v[:,0]-origin[:,0]))
            target = elevation(tip)
            bearing = elevation(_project(shifted[:,an],proj,size))
            for i in np.flatnonzero(active):
                angle = np.clip(target[i]-bearing[i],-.26,.26)*weight[i]
                axis = sign*right[i]
                turn = align(axis.copy(),np.cos(angle)*axis+np.sin(angle)*up)
                R[i,[hi,kn]] = turn@R[i,[hi,kn]]
    skin = np.flatnonzero((groups==4)|(groups==5))
    def floor(rot,roots):
        pos = _positions(rot,roots,rest)
        idx = groups[skin]
        return (pos[:,idx,2]+np.einsum('tij,ij->ti',rot[:,idx,2],vertices[skin]-rest[idx])).min(1)
    T[:,2] += np.maximum(0.,floor(r,t)-floor(R,T))
    return R,T

def _gaps(r,t,model):
    from .previs_observer_arms import _separation
    rest,vertices,groups = model
    p = _positions(r,t,rest)
    boxes = {}
    for j in np.unique(groups):
        v = vertices[groups==j]-rest[j]
        lo,hi = v.min(0),v.max(0)
        if j in (1,2):
            # Exclude the articulated hip seam, not the distal thigh.
            hi[1] = min(hi[1],-.19)
        boxes[j] = (p[:,j]+r[:,j]@((hi+lo)/2),r[:,j].swapaxes(1,2),(hi-lo)/2)
    return np.stack([_separation(boxes[i],boxes[j])
                     for i in (1,2,4,5)
                     for j in (0,15,16,17,18,19)+((2,5) if i in (1,4) else ())],axis=1)


def _plan(body,proof,sample,model,size,fps):
    _,p,r,t = sample
    side,high,_,scale = proof
    joint = 7+side
    def error(rot,root):
        dest = _positions(rot,root,model[0])[:,joint]
        return np.median(np.linalg.norm(_project(dest,p,size)[high]-body[high,15+side,:2],axis=1))/scale
    initial = error(r,t)
    if initial<.55:
        return
    best = None
    limit = min(.85,initial*.72)
    baseline = np.minimum(0.,_gaps(r,t,model))
    for depth in (.10,-.10,.31,-.31,.48,-.48,.62,-.62):
        pose = _solve(body,proof,*sample,model,size,fps,depth)
        if pose is None:
            return
        gap = _gaps(*pose,model)
        excess = np.maximum(0.,baseline-gap-.006)
        loss = error(*pose)+4.*np.max(excess)+.03*abs(depth)
        if loss<limit and excess.max()<.045:
            best,limit = pose,loss
    return best


def _uncross(sample,model,fps):
    """Move the swinging leg out of a brief collision, leaving the planted one fixed."""
    _,_,r,t=sample
    p=_positions(r,t,model[0])
    baseline=_gaps(r,t,model)
    # Opposite shin, distal thigh and calf tests, in _gaps traversal order.
    couples=[6,7,20,21]
    clashes=np.flatnonzero(np.min(baseline[:,couples],axis=1)<-.018)
    if not len(clashes) or len(clashes)>.3*len(r):return
    result=r.copy()
    changed=False
    length=max(2,int(round(.14*fps)))
    for run in np.split(clashes,np.flatnonzero(np.diff(clashes)>1)+1):
        if len(run)>max(4,.22*fps):continue
        ids=np.arange(max(0,run[0]-length+1),min(len(r),run[-1]+length))
        arch=p[ids,7,2]-p[ids,8,2]
        side=int(np.max(-arch)>np.max(arch))
        if np.max(arch*(1-2*side))<.055:continue
        # A support transition is not permission to turn both legs.
        if np.min(arch*(1-2*side))<-.09:continue
        distance=np.min(np.abs(ids[:,None]-run),axis=1)
        fade=.5+.5*np.cos(np.pi*distance/length)
        lateral=p[ids,1+side,:2]-p[ids,2-side,:2]
        if np.min(np.linalg.norm(lateral,axis=1))<.075:continue
        angle=np.median(np.unwrap(np.arctan2(lateral[:,1],lateral[:,0])))
        use=[i+side for i in (1,4,7,10)]
        start=result[ids]
        local=run-ids[0]
        best=None
        for offset in (0.,-.56,.56,-1.,1.):
            axis=np.array([np.sin(angle+offset),-np.cos(angle+offset),0.])
            x,y,z=axis
            skew=np.array([[0.,-z,y],[z,0.,-x],[-y,x,0.]])
            angles=np.deg2rad(np.arange(3.,25.,1.))[:,None,None,None]*fade[None,:,None,None]
            turns=np.eye(3)+np.sin(angles)*skew+(1-np.cos(angles))*(skew@skew)
            candidate=np.broadcast_to(start,(len(angles),)+start.shape).copy()
            candidate[:,:,use]=turns[:,:,None]@start[None,:,use]
            gap=_gaps(candidate.reshape(-1,24,3,3),np.tile(t[ids],(len(angles),1)),model)
            gap=gap.reshape(len(angles),len(ids),-1)
            ok=np.min(gap[:,local][:,:,couples],axis=(1,2))>.0025
            ok&=np.min(gap-np.minimum(baseline[ids],0.),axis=(1,2))>-.003
            if not ok.any():continue
            # Reject a new floor dip. Never change support height.
            for index in np.flatnonzero(ok):
                q=_positions(candidate[index],t[ids],model[0])
                if np.min(q[:,7+side,2]-np.minimum(p[ids,7+side,2],p[ids,8-side,2]))<-.005:continue
                loss=index+2*abs(offset)
                if best is None or loss<best[0]:best=loss,candidate[index]
                break
        if best is not None:
            result[ids]=best[1]
            changed=True
    if changed:return result


def _sample(scene,cam,rig,frames,size):
    import bpy
    from .base_bodies import MODEL_TO_BODY, NAMES
    bones = [rig.pose.bones[name] for name in NAMES]
    inverse = [bone.bone.matrix_local.inverted() for bone in bones]
    rows = []
    for f in frames:
        scene.frame_set(f)
        if rig.hide_render or not np.allclose(np.array(rig.matrix_world)[:3,:3],np.eye(3),atol=.001):
            return
        graph = bpy.context.evaluated_depsgraph_get()
        p = cam.calc_matrix_camera(graph,x=size[0],y=size[1])@cam.matrix_world.inverted()
        r = np.array([(b.matrix@m).to_3x3() for b,m in zip(bones,inverse)])@MODEL_TO_BODY
        rows.append((np.array(cam.matrix_world),np.array(p),r,np.array(rig.matrix_world@bones[0].head)))
    return tuple(np.asarray(a) for a in zip(*rows))


def install(context,data,retake=None):
    from . import previs_acro_support as ac,previs_frame_continuity as continuity,previs_finish_collision
    from .base_bodies import MODEL_TO_BODY, NAMES
    from .previs_acceptance import current_cast
    from .previs_finish_ground import _GroundActionTrials
    from .previs_prop_scene import _locked
    from .previs_seated_contact import _body
    if data.get('motion_profile')!='SIMPLIFIED' or data.get('block_model')!='REFERENCE' or any(data.get('cast_signature',())):
        return
    size = data['width'],data['height']
    fps = data['fps']
    scene = context.scene
    original = scene.frame_current
    changed = []
    casts = current_cast(scene,data)
    try:
        for sh in data['shots']:
            n = sh['end']-sh['first']
            if (len(sh.get('actors',()))!=2 or not .42*fps<=n<=8*fps or not sh.get('camera')
                    or any(sh.get(k) for k in ('contact_groups','held_props','vehicle_view','continuity_fragments',
                                                'partial_report','floor_motion','detail_view','acro_support'))
                    or (retake and str(sh['id'])!=str(retake))):
                continue
            cast = [row for row in casts if row[2] is sh]
            if len(cast)!=2 or any(_locked(r) or r.parent or r.constraints or not r.animation_data
                                    or not r.animation_data.action or r.get('octap_block_preset')!='REFERENCE'
                                    or r.get('octap_custom_character') or len(a.get('source_person_ids',()))!=1
                                    for _,r,_,a in cast):
                continue
            try:
                people = continuity._observations(Path(sh['camera']).parent.parent,[a for _,_,_,a in cast],n,fps)
            except (OSError,ValueError,IndexError,KeyError,TypeError):
                continue
            if len(people)!=2 or not all(np.array_equal(x['ids'],np.arange(n)) for x in people):
                continue
            for j,(cam,rig,_,actor) in enumerate(cast):
                u = people[j]['body']
                proof = _witness(u,people[1-j]['body'],size,fps)
                if proof is None:
                    continue
                frames = list(range(sh['first']+1,sh['end']+1))
                sample = _sample(scene,cam,rig,frames,size)
                if not sample:
                    continue
                plan = _plan(u,proof,sample,_body(rig),size,fps)
                if not plan:
                    continue
                poses = [(t,{NAMES[i]:r[i]@MODEL_TO_BODY.T for i in (0,1,2,4,5)}) for r,t in zip(*plan)]
                with _GroundActionTrials(scene,rig,list(rig.pose.bones)) as trial:
                    action = trial.copy(trial.original)
                    trial.bind(action)
                    if not ac._bind(scene,rig,poses,frames,group='高抬腿'):
                        continue
                    report = previs_finish_collision.scan(context,cast,dict(data,shots=[sh])).get(str(sh['id']))
                    if not report or report.get('unmeasured') or any(
                            row.get('kind')!='self' for row in report.get('contacts',())):
                        continue
                    trial.commit(action)
                changed.append(str(sh['id']))
                # A raised leg can occlude the partner's landing. Resolve
                # the partner independently so its support never moves.
                partner=cast[1-j][1]
                prior=_sample(scene,cam,partner,frames,size)
                if prior is None:break
                adjusted=_uncross(prior,_body(partner),fps)
                if adjusted is None:break
                keys=[(None,{NAMES[k]:q[k]@MODEL_TO_BODY.T for k in (1,2,4,5)}) for q in adjusted]
                with _GroundActionTrials(scene,partner,list(partner.pose.bones)) as trial:
                    action=trial.copy(trial.original)
                    trial.bind(action)
                    if not ac._bind(scene,partner,keys,frames,move_root=False):break
                    audit=previs_finish_collision.scan(context,cast,dict(data,shots=[sh])).get(str(sh['id']))
                    if (not audit or audit.get('unmeasured') or any(hit['kind']!='self' for hit in audit['contacts'])
                            or len(audit['contacts'])>len(report['contacts'])):
                        break
                    trial.commit(action)
                break
    finally:
        scene.frame_set(original)
    return changed
