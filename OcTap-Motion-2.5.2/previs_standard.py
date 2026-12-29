"""Evidence-gated refinements of standard FK bodies, leaving raw/block data intact."""
import copy,json
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
try:
    from . import previs_geometry as g,previs_support as support,previs_standard_observe as observation
except ImportError:
    import previs_geometry as g,previs_support as support,previs_standard_observe as observation

LEGS=(1,2,4,5,7,8,10,11)

def local_rotations(world):
    local=world.copy()
    for j in range(1,24):local[:,j]=world[:,g.PARENTS[j]].transpose(0,2,1)@world[:,j]
    return local

def world_rotations(local):
    world=local.copy()
    for j in range(1,24):world[:,j]=world[:,g.PARENTS[j]]@local[:,j]
    return world

def leg_evidence(kp,bounds):
    torso=np.linalg.norm(kp[:,5:7,:2].mean(1)-kp[:,11:13,:2].mean(1),axis=1)
    calf=np.linalg.norm(kp[:,13:15,:2]-kp[:,15:17,:2],axis=2)
    visible=(kp[:,13:17,2]>.4).all(1)&(kp[:,15:17,1]<bounds[:,1,None]-12).all(1)
    return visible&(calf.min(1)>np.maximum(15,torso*.38))

def hidden_legs(world,kp,bounds,fps):
    """Only bridge unsupported cropped lower limbs to this shot's visible pose."""
    reliable=leg_evidence(kp,bounds);local=local_rotations(world)
    torso=np.linalg.norm(kp[:,5:7,:2].mean(1)-kp[:,11:13,:2].mean(1),axis=1)
    calf=np.linalg.norm(kp[:,13:15,:2]-kp[:,15:17,:2],axis=2)
    cropped=(kp[:,11:13,1].mean(1)>bounds[:,1]-torso*.8)&~reliable
    cropped|=(kp[:,13:17,2]<.25).sum(1)>=3
    # A long occlusion is not evidence that the later standing pose applied
    # throughout it (e.g. a seated foreground observer who eventually rises).
    edges=np.flatnonzero(np.diff(np.r_[False,cropped,False].astype(int)))
    for first,end in edges.reshape(-1,2):
        if end-first>fps*3:cropped[first:end]=False
    if reliable.sum()<max(4,fps*.2) or not cropped.any():return world,0
    good=np.flatnonzero(reliable);blend=gaussian_filter1d(cropped.astype(float),max(.7,fps*.05))
    blend[cropped]=1.
    for j in LEGS:
        prior=g.sample_rotations(good,local[good,j],np.arange(len(world)))
        delta=Rotation.from_matrix(local[:,j].transpose(0,2,1)@prior).as_rotvec()
        local[:,j]=local[:,j]@Rotation.from_rotvec(delta*blend[:,None]).as_matrix()
    return world_rotations(local),int(cropped.sum())

def refit_roots(world,roots,kp,cameras,Ks,rest):
    """Own-crop anchors replace contaminated full-image positions; depth bounded."""
    positions=support.joint_positions(world,np.zeros_like(roots),rest)
    result=roots.copy();errors=[]
    for f in range(len(roots)):
        C=cameras[f];K=Ks[f];basis=C[:3,:3]@np.diag([1.,-1.,-1.])
        xyz=positions[f]@basis;old=(roots[f]-C[:3,3])@basis
        obs=kp[f,g.COCO];valid=obs[:,2]>.5
        # Head centre is also useful for a cropped back view. Never let a
        # weak hallucinated offscreen hip overrule the visible head.
        face=kp[f,:5];facemask=face[:,2]>.4
        anchors=xyz[g.SMPL][valid];xy=obs[valid,:2];weights=obs[valid,2]
        if facemask.sum()>=2:
            anchors=np.r_[anchors,xyz[15:16]];xy=np.r_[xy,np.mean(face[facemask,:2],axis=0)[None]];weights=np.r_[weights,1.5]
        if len(anchors)<2:errors.append(None);continue
        initial_error=float(np.median(np.linalg.norm(g.project(anchors+old,K)-xy,axis=1)))
        if initial_error<18:errors.append(initial_error);continue
        # Keep the source depth; image-only close-ups cannot determine metric
        # forward movement. Correct camera-plane translation, not scale.
        def residual(t):return np.r_[((g.project(anchors+np.r_[t,old[2]],K)-xy)*weights[:,None]).ravel(),(t-old[:2])*12]
        fit=least_squares(residual,old[:2],loss='soft_l1',f_scale=18,max_nfev=20).x
        offset=np.r_[fit-old[:2],0.];limit=1.2
        offset*=min(1.,limit/max(np.linalg.norm(offset),1e-8))
        result[f]=roots[f]+basis@offset
        errors.append(initial_error)
    delta=gaussian_filter1d(result-roots,.7,axis=0,mode='nearest')
    return roots+delta,errors

def visible_limbs(world,roots,kp,cameras,Ks,rest):
    """Bounded screen-direction correction; retain the model's depth and twist."""
    result=world.copy();count=0
    for joint,child,a,b in [(16,18,5,7),(17,19,6,8),(18,20,7,9),(19,21,8,10)]:
        points=support.joint_positions(result,roots,rest);deltas=[]
        for f in range(len(world)):
            delta=np.zeros(3);C=cameras[f];basis=C[:3,:3]@np.diag([1.,-1.,-1.]);pc=(points[f]-C[:3,3])@basis
            length=np.linalg.norm(rest[child]-rest[joint]);observed=kp[f,b,:2]-kp[f,a,:2]
            if min(kp[f,a,2],kp[f,b,2])>.55 and np.linalg.norm(observed)>20 and pc[joint,2]>.2:
                projected=g.project(pc[[joint,child]],Ks[f]);error=np.linalg.norm((projected[1]-projected[0])-observed)
                if error>18:
                    old=pc[child]-pc[joint];target=np.r_[observed*pc[joint,2]/Ks[f,0,0],old[2]];target*=length/max(np.linalg.norm(target),1e-8)
                    u=old/max(np.linalg.norm(old),1e-8);v=target/max(np.linalg.norm(target),1e-8);axis=np.cross(u,v);norm=np.linalg.norm(axis)
                    if norm>1e-6:delta=basis@(axis/norm*min(.5,np.arctan2(norm,u@v)))
            deltas.append(delta)
        deltas=gaussian_filter1d(np.array(deltas),.65,axis=0,mode='nearest');count+=int((np.linalg.norm(deltas,axis=1)>.03).sum())
        D=Rotation.from_rotvec(deltas).as_matrix();descendants=[joint]
        for j in range(joint+1,24):
            if g.PARENTS[j] in descendants:descendants.append(j)
        result[:,descendants]=D[:,None]@result[:,descendants]
    return result,count

def extend_edges(pose,kp,fps):
    """Short cut-edge holes only, backed by fresh visible face/limb evidence."""
    ix=pose['indices'];first=int(ix[0]);last=int(ix[-1]);limit=max(1,round(fps*.22))
    credible=(kp[:,:5,2]>.65).sum(1)>=3
    credible|=(kp[:,5:11,2]>.6).sum(1)>=4
    # A two-frame cut-edge blur can precede a clear face. Require the same
    # nearby face in the owned crop, rather than dropping a visible person.
    face_visible=(kp[:,:5,2]>.35).sum(1)>=3
    face_clear=(kp[:,:5,2]>.6).sum(1)>=3
    centers=kp[:,:5,:2].mean(1)
    for f in range(max(0,first-2),first):
        candidates=np.flatnonzero(face_clear[f:min(len(kp),first+3)])+f
        if face_visible[f] and len(candidates):
            nearby=candidates[np.argmin(np.abs(candidates-f))]
            face_span=max(20.,np.linalg.norm(np.ptp(kp[nearby,:5,:2],axis=0)))
            if np.linalg.norm(centers[f]-centers[nearby])<face_span*1.5:
                credible[f]=True
    start=first;end=last
    while start>0 and first-start<limit and credible[start-1]:start-=1
    while end+1<len(kp) and end-last<limit and credible[end+1]:end+=1
    if start==first and end==last:return pose,0
    query=np.arange(start,end+1);result=dict(pose,indices=query)
    for key in ('world_rotations','block_rotations'):
        if key in pose:result[key]=g.sample_rotations(ix,pose[key],query)
    for key in ('root_positions','block_root_positions'):
        if key in pose:result[key]=g.sample_vectors(ix,pose[key],query)
    return result,len(query)-len(ix)

def supported_feet(world):
    """Partial-body IK must not force flat feet while twisting the shin."""
    local=local_rotations(world)
    for j in (7,8):
        rotation=Rotation.from_matrix(local[:,j]).as_rotvec()
        limits=np.radians([40.,12.,15.]);rotation=np.clip(rotation,-limits,limits)
        local[:,j]=Rotation.from_rotvec(gaussian_filter1d(rotation,.65,axis=0,mode='nearest')).as_matrix()
    for j in (10,11):
        rotation=Rotation.from_matrix(local[:,j]).as_rotvec();rotation=np.clip(rotation,-np.radians(18),np.radians(18))
        local[:,j]=Rotation.from_rotvec(rotation).as_matrix()
    return world_rotations(local)

def refine(data,output,cancel=lambda:None,progress=None,*,context_shots=None):
    if data.get('motion_profile')!='STANDARD':return data
    result=copy.deepcopy(data);output=Path(output);output.mkdir(parents=True,exist_ok=True)
    raw_path=output/'unrefined-previs.json'
    if not raw_path.exists():raw_path.write_text(json.dumps(data,ensure_ascii=False,indent=2),'utf8')
    bodies=np.load(Path(__file__).with_name('base-bodies.npz'));report=[];priors={}
    for si,shot in enumerate(result['shots']):
        cancel();folder=Path(shot['camera']).parent.parent;n=shot['end']-shot['first'];fps=data['fps'];out=output/f'shot-{int(shot["id"]):02d}'
        neighbours=data
        position=si
        if context_shots is not None:
            position=next(i for i,s in enumerate(context_shots) if s['id']==shot['id'])
            neighbours=dict(data,shots=[*context_shots[:position],shot,*context_shots[position+1:]])
            for previous in reversed(context_shots[:position]):
                for actor in previous['actors']:
                    identity=int(actor.get('color_id',actor['id']))
                    if identity not in priors and Path(actor['data']).is_file():
                        with np.load(actor['data']) as pose:priors[identity]=pose['world_rotations'][-1]
        if (shot.get('omitted_body_runs') or shot.get('limb_detail_pending')) and not shot['actors']:
            report.append(dict(shot=shot['id'],actors=[],mode='camera only; insufficient body evidence'))
            if progress:progress(si+1,len(result['shots']))
            continue
        obs,meta=observation.observe(folder,out,n,fps,cancel)
        if progress:progress(si+1,len(result['shots']))
        if not obs:continue
        obs,meta=observation.joined_observations(obs,meta,shot['actors'])
        cam=np.load(shot['camera']);C=cam['camera_to_world'];Ks=cam['intrinsics_frames'] if 'intrinsics_frames' in cam else np.tile(cam['intrinsics'],(n,1,1))
        quality=json.loads(Path(shot['quality']).read_text('utf8'));rows=[]
        for actor in shot['actors']:
            name=Path(actor['data']).stem
            if not name.startswith('actor-'):continue
            track=name.split('-')[1]
            if track not in meta['track_ids']:continue
            ti=meta['track_ids'].index(track);original=dict(np.load(actor['data']));pose,edge_frames=extend_edges(dict(original),obs['kp'][ti],fps);ix=pose['indices'];kp=obs['kp'][ti,ix];rest=bodies['joints'][0 if actor['kind']=='BASE_1' else 1]@g.MODEL_TO_BODY
            wr,hidden=(pose['world_rotations'],0) if actor.get('support') else hidden_legs(pose['world_rotations'],kp,obs['bounds'][ix],fps)
            # This character's recovery already used its own rectangular crop.
            # Re-solving translation against human limb proportions can shift the
            # whole subject sideways on alternating frames of a stylized pose.
            roots=pose['root_positions']
            if actor.get('role_type')!='anthropomorphic':
                roots,_=refit_roots(wr,roots,kp,C[ix],Ks[ix],rest)
            if actor.get('support'):
                anchor=actor['support'];distance=np.maximum(anchor['first']-ix,ix-anchor['last']).clip(0)
                weight=np.clip(distance/(fps*.5),0,1);weight=weight*weight*(3-2*weight)
                roots=pose['root_positions']+(roots-pose['root_positions'])*weight[:,None]
            locked=False
            wr,limbs=visible_limbs(wr,roots,kp,C[ix],Ks[ix],rest)
            try:from . import previs_standard_contact as contact
            except ImportError:import previs_standard_contact as contact
            body_index=0 if actor['kind']=='BASE_1' else 1
            face=bodies['vertices'][body_index][[332,2800,6260,583,4071]]@g.MODEL_TO_BODY
            roots,insert_fit=contact.cropped_translation(wr,roots,kp,C[ix],Ks[ix],rest,face,fps)
            wr,head_fit=contact.visible_head(wr,roots,kp,C[ix],Ks[ix],rest,face,fps)
            if head_fit:insert_fit['head_fit']=head_fit
            pose.update(world_rotations=wr,root_positions=roots)
            path=out/(name+'.npz');np.savez_compressed(path,**pose)
            actor['unrefined_data']=actor['data'];actor['data']=str(path)
            rows.append(dict(identity=actor.get('color_id',actor['id']),hidden_leg_frames=hidden,stationary_pan=locked,visible_arm_samples=limbs,edge_frames=edge_frames,insert_fit=insert_fit,root_correction=float(np.max(np.linalg.norm(roots-g.sample_vectors(original['indices'],original['root_positions'],ix),axis=1)))))
        # Foot inserts may already contain unreliable full-body estimates;
        # their presence must not suppress complete-body partial recovery.
        if (len(shot['actors'])>=2 and all(not a.get('complete_partial') and a.get('unrefined_data') for a in shot['actors'])
                and np.median(obs['kp'][:,:,:5,2])<.22 and np.median(obs['kp'][:,:,13:,2])>.3):
            try:from . import previs_partial
            except ImportError:import previs_partial
            sorted_actors=sorted(shot['actors'],key=lambda a:np.median(obs['boxes'][meta['track_ids'].index(Path(a['unrefined_data']).stem.split('-')[1]),:,0]))
            order=[meta['track_ids'].index(Path(a['unrefined_data']).stem.split('-')[1]) for a in sorted_actors]
            partial_report=dict(color_ids=[int(a.get('color_id',a['id'])) for a in sorted_actors])
            completed=previs_partial.complete({'kp':obs['kp'][order]},partial_report,C,cam['intrinsics'],shot.get('ground_z',0.),bodies['joints'][0]@g.MODEL_TO_BODY,priors)
            for actor,p in zip(sorted_actors,completed):
                np.savez_compressed(actor['data'],indices=p['indices'],world_rotations=supported_feet(p['world_rotations']),root_positions=p['root_positions'])
                actor.update(complete_partial=True);actor['quality']['standard_completion']='observed legs; adjacent upper-body prior'
            shot['ground_z']=float(shot.get('ground_z',0.))
            shot['partial_points']=np.concatenate([p['points'].reshape(-1,3) for p in completed]).tolist()
            shot['limitations'].append('standard foot insert: hidden torso completed from adjacent pose')
            rows.append(dict(complete_partial=len(completed),frames=n))
        try:from .previs_standard_partial import recover_fragment
        except ImportError:from previs_standard_partial import recover_fragment
        recovered=recover_fragment(neighbours,position,shot,obs,meta,out,bodies,cancel)
        if recovered:rows.append(recovered)
        try:from .previs_standard_camera import stabilize
        except ImportError:from previs_standard_camera import stabilize
        stabilized=stabilize(shot,obs,meta,bodies,fps,out)
        if stabilized:rows.append(stabilized)
        try:from .previs_standard_motion import refine_shot
        except ImportError:from previs_standard_motion import refine_shot
        rows.extend(refine_shot(shot,obs,meta,bodies,fps,out/'contact-support',cancel))
        for a in shot['actors']:
            p=np.load(a['data']);priors[int(a.get('color_id',a['id']))]=p['world_rotations'][-1]
        report.append(dict(shot=shot['id'],actors=rows));print('STANDARD_REFINED',shot['id'],rows,flush=True)
    result['standard_refinement']=dict(algorithm='owned-observation-contact-support-v2',original=str(raw_path),report=str(output/'refinement.json'))
    (output/'refinement.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),'utf8')
    return result
