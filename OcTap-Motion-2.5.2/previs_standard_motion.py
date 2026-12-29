"""Bounded, evidence-gated standard-body articulation and support corrections.

All inputs are immutable. These corrections are approximate constraints, not
observations of hidden joints, and are never used by the simplified profile.
"""
import numpy as np
from pathlib import Path
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
try:
    from . import previs_geometry as g, previs_support as support
except ImportError:
    import previs_geometry as g, previs_support as support


def descendants(joint):
    items=[joint]
    for j in range(joint+1,24):
        if g.PARENTS[j] in items:items.append(j)
    return items


def align(a,b):
    a=a/max(np.linalg.norm(a),1e-8);b=b/max(np.linalg.norm(b),1e-8)
    v=np.cross(a,b);s=np.linalg.norm(v);c=float(np.clip(a@b,-1,1))
    if s<1e-8:return np.eye(3)
    return Rotation.from_rotvec(v/s*np.arctan2(s,c)).as_matrix()


def leg_targets(world,roots,rest,targets,limit=55.):
    """Fixed-length two-bone solve, retaining the original bend side and feet."""
    result=world.copy();P=support.joint_positions(world,roots,rest)
    for side,(hip,knee,ankle) in enumerate(((1,4,7),(2,5,8))):
        l1=np.linalg.norm(rest[knee]-rest[hip]);l2=np.linalg.norm(rest[ankle]-rest[knee])
        for f in range(len(world)):
            h=P[f,hip];axis=targets[f,side]-h;distance=np.linalg.norm(axis)
            if distance<.03:continue
            axis/=distance;distance=np.clip(distance,abs(l1-l2)+.001,l1+l2-.001)
            bend=P[f,knee]-h;bend-=axis*(bend@axis)
            if np.linalg.norm(bend)<.003:
                bend=world[f,hip]@np.array([0.,0.,1.]);bend-=axis*(bend@axis)
            if np.linalg.norm(bend)<1e-6:continue
            bend/=np.linalg.norm(bend);along=(l1*l1-l2*l2+distance*distance)/(2*distance)
            k=h+axis*along+bend*np.sqrt(max(0,l1*l1-along*along));a=h+axis*distance
            H=align(P[f,knee]-h,k-h);S=align(P[f,ankle]-P[f,knee],a-k)
            if max(Rotation.from_matrix(H).magnitude(),Rotation.from_matrix(S).magnitude())>np.radians(limit):continue
            result[f,hip]=H@world[f,hip];result[f,knee]=S@world[f,knee]
    return result


def occluded_torso(world,roots,kp,cameras,Ks,rest,face,fps):
    """Resolve an implausible neck/chest bend with a visible face in a short cut.

    Fit visible facial orientation independently of hidden torso joints. Only a
    persistent extreme mismatch permits a common, capped chest pitch. Lower
    limbs are solved back to their original ankle targets; no foot is planted
    merely because a face is visible.
    """
    n=len(world)
    if not 4<=n<=fps*2 or np.median(kp[:,[5,6,11,12],2])>.4:return world,roots,{}
    P=support.joint_positions(world,roots,rest);torso=P[:,12]-P[:,0]
    lean=np.degrees(np.arccos(np.clip(torso[:,2]/np.maximum(np.linalg.norm(torso,axis=1),1e-8),-1,1)))
    if np.median(lean)<65:return world,roots,{}
    pitches=[];good=[];heads=[];errors=[]
    for f,(C,K) in enumerate(zip(cameras,Ks)):
        valid=kp[f,:5,2]>.4
        if valid.sum()<3 or np.linalg.norm(np.ptp(kp[f,:5,:2][valid],axis=0))<25:continue
        basis=C[:3,:3]@np.diag([1.,-1.,-1.]);old=(P[f,15]-C[:3,3])@basis
        if old[2]<.3:continue
        xyz=face[valid]-rest[15];xy=kp[f,:5,:2][valid];weight=kp[f,:5,2][valid]
        def residual(v):
            rotation=Rotation.from_rotvec(v[:3]).as_matrix()@world[f,15]
            return np.r_[((g.project(xyz@rotation.T@basis+v[3:],K)-xy)*weight[:,None]).ravel(),v[:3]*1.5,(v[3:]-old)*[.4,.4,1.]]
        fit=least_squares(residual,np.r_[np.zeros(3),old],bounds=([-1.8]*3+[-50,-50,.2],[1.8]*3+[50,50,50]),loss='soft_l1',f_scale=5,max_nfev=70).x
        error=float(np.linalg.norm(residual(fit)[:2*valid.sum()])/np.sqrt(valid.sum()))
        head=Rotation.from_rotvec(fit[:3]).as_matrix()@world[f,15]
        forward=world[f,9].T@head[:,2];pitch=np.arctan2(-forward[1],forward[2])
        if error>8 or abs(pitch)<np.radians(65):continue
        pitches.append(pitch);heads.append(head);good.append(f);errors.append(error)
    if len(good)<max(3,n*.2):return world,roots,{}
    sign=np.sign(np.median(pitches))
    if np.mean(np.sign(pitches)==sign)<.8:return world,roots,{}
    correction=float(np.clip(np.median(pitches)-sign*np.radians(50),-np.radians(40),np.radians(40)))
    if abs(correction)<np.radians(10):return world,roots,{}
    result=world.copy();upper=descendants(3)
    D=Rotation.from_rotvec(world[:,9,:,0]*correction).as_matrix()
    result[:,upper]=D[:,None]@world[:,upper]
    # Preserve the estimated head trajectory, changing torso articulation,
    # rather than turning an occlusion correction into a jump of the actor.
    Q=support.joint_positions(result,roots,rest);shift=P[:,15]-Q[:,15]
    if np.max(np.linalg.norm(shift,axis=1))>.38:return world,roots,{}
    new_roots=roots+shift
    result=leg_targets(result,new_roots,rest,P[:,[7,8]],limit=65)
    known=np.array(good)
    fitted=g.sample_rotations(known,np.array(heads),np.arange(n))
    delta=Rotation.from_matrix(result[:,15].transpose(0,2,1)@fitted).as_rotvec()
    delta=gaussian_filter1d(median_filter(delta,size=(3,1),mode='nearest'),.7,axis=0,mode='nearest')
    # Smooth the fitted correction and fade through short unseen intervals;
    # a binary observation threshold would create a new neck jerk.
    for f in range(n):
        weight=float(np.clip((6-min(abs(known-f)))/3.,0,1))
        result[f,15]=result[f,15]@Rotation.from_rotvec(delta[f]*weight).as_matrix()
    Q=support.joint_positions(result,new_roots,rest)
    ankle_error=np.linalg.norm(Q[:,[7,8]]-P[:,[7,8]],axis=2)
    if np.max(ankle_error)>.035:return world,roots,{}
    return result,new_roots,dict(observed_frames=len(good),chest_pitch_degrees=float(np.degrees(correction)),face_residual_px=float(np.median(errors)),ankle_displacement_max=float(ankle_error.max()),policy='visible face and bounded neck/chest prior; hidden torso approximate')


def visible_arms(world,roots,kp,cameras,Ks,rest,fps):
    """Fit connected shoulder/elbow/wrist chains, without damping fast gestures."""
    result=world.copy();P=support.joint_positions(world,roots,rest);rows=[]
    for joint,elbow,wrist,a,b,c in ((16,18,20,5,7,9),(17,19,21,6,8,10)):
        values=np.zeros((len(world),6));observed=np.zeros(len(world),bool);errors=[]
        for f,(C,K) in enumerate(zip(cameras,Ks)):
            confidence=kp[f,[a,b,c],2]
            if confidence[0]<.45 or confidence[1]<.45 or confidence[2]<.45:continue
            basis=C[:3,:3]@np.diag([1.,-1.,-1.]);points=(P[f]-C[:3,3])@basis
            if min(points[[joint,elbow,wrist],2])<.2:continue
            xy=kp[f,[b,c],:2];start=points[joint]
            # Compare relative to the same shoulder; root/composition errors
            # must not become extreme upper-arm corrections.
            xy=xy-kp[f,a,:2]+g.project(start,K)
            current=g.project(points[[elbow,wrist]],K);before=float(np.mean(np.linalg.norm(current-xy,axis=1)))
            if before<8:observed[f]=True;continue
            u=points[elbow]-start;v=points[wrist]-points[elbow]
            if np.linalg.norm(xy[0]-g.project(start,K))>np.linalg.norm(u)*K[0,0]/start[2]*1.8:continue
            def positions(d):
                e=start+Rotation.from_rotvec(d[:3]).apply(u)
                w=e+Rotation.from_rotvec(d[3:]).apply(v)
                return np.array([e,w])
            def residual(d):
                q=positions(d)
                return np.r_[((g.project(q,K)-xy)*confidence[1:,None]).ravel(),d*12.,(q[:,2]-points[[elbow,wrist],2])*35.]
            fit=least_squares(residual,np.zeros(6),bounds=(-1.,1.),loss='soft_l1',f_scale=12,max_nfev=35).x
            for block in (slice(0,3),slice(3,6)):
                fit[block]*=min(1.,np.radians(60)/max(np.linalg.norm(fit[block]),1e-8))
            after=float(np.mean(np.linalg.norm(g.project(positions(fit),K)-xy,axis=1)))
            if after>before*.85:continue
            values[f,:3]=basis@fit[:3];values[f,3:]=basis@fit[3:];observed[f]=True;errors.append((before,after))
        if not errors:continue
        known=np.flatnonzero(observed)
        for left,right in zip(known[:-1],known[1:]):
            if 1<right-left<=3:
                for f in range(left+1,right):values[f]=values[left]+(values[right]-values[left])*(f-left)/(right-left)
        values=gaussian_filter1d(values,.45,axis=0,mode='nearest')
        upper=Rotation.from_rotvec(values[:,:3]).as_matrix();lower=Rotation.from_rotvec(values[:,3:]).as_matrix()
        result[:,joint]=upper@world[:,joint]
        for j in descendants(elbow):result[:,j]=lower@world[:,j]
        rows.append(dict(joint=joint,frames=len(errors),before_px=float(np.median(np.array(errors)[:,0])),after_px=float(np.median(np.array(errors)[:,1]))))
    return result,rows


def planted_feet(world,roots,kp,rest,fps):
    """Anchor only low, slow, observed stance phases; retain lifts and travel."""
    if len(world)<6:return world,{}
    P=support.joint_positions(world,roots,rest);feet=P[:,[7,8]];targets=feet.copy();phases=[]
    floor=float(np.percentile(feet[:,:,2].min(1),15))
    for side in (0,1):
        filtered=gaussian_filter1d(feet[:,side],.7,axis=0,mode='nearest')
        speed=np.linalg.norm(np.gradient(filtered,axis=0),axis=1)*fps
        good=(speed<.42)&(feet[:,side,2]<floor+.13)&(kp[:,15+side,2]>.42)
        edges=np.flatnonzero(np.diff(np.r_[False,good,False].astype(int)))
        for first,end in edges.reshape(-1,2):
            if end-first<max(4,int(fps*.16)):continue
            segment=feet[first:end,side];anchor=np.median(segment,axis=0)
            delta=anchor-segment
            if np.max(np.linalg.norm(delta,axis=1))>.09:continue
            blend=np.ones(end-first)
            if first>0:blend[:2]=[.35,.8]
            if end<len(world):blend[-2:]=[.8,.35]
            targets[first:end,side]=segment+delta*blend[:,None]
            phases.append(dict(side=side,first=int(first),end=int(end),travel_before=float(np.linalg.norm(np.diff(segment,axis=0),axis=1).sum())))
    if not phases:return world,{}
    result=leg_targets(world,roots,rest,targets,limit=35)
    Q=support.joint_positions(result,roots,rest)
    for row in phases:
        segment=Q[row['first']:row['end'],7+row['side']]
        row['travel_after']=float(np.linalg.norm(np.diff(segment,axis=0),axis=1).sum())
    return result,dict(phases=phases,policy='observed low-speed foot phases; no unconditional floor snap')


def stabilize_limbs(world, keypoints, indices, fps):
    """Remove brief local FK reversals when the visible limb does not corroborate them."""
    try:
        from .previs_standard import local_rotations, world_rotations
    except ImportError:
        from previs_standard import local_rotations, world_rotations

    # Compare consecutive observations. Skipping every other frame would miss
    # an alternating estimate entirely in high-frame-rate footage.
    if len(world) < 3:
        return world, {}
    indices = np.asarray(indices)
    center = np.arange(1, len(world) - 1)
    contiguous = (np.diff(indices)[:-1] == 1) & (np.diff(indices)[1:] == 1)
    minimum_peak = np.radians(.6 * min(1., 30. / fps))
    local = local_rotations(world)
    changed = {}
    for joint, start, end in ((16, 5, 7), (17, 6, 8), (18, 7, 9), (19, 8, 10),
                              (1, 11, 13), (2, 12, 14), (4, 13, 15), (5, 14, 16),
                              (7, 13, 15), (8, 14, 16), (20, 7, 9), (21, 8, 10)):
        rotation = Rotation.from_matrix(local[:, joint])
        current = rotation[center]
        left = (current.inv() * rotation[:-2]).as_rotvec()
        right = (current.inv() * rotation[2:]).as_rotvec()
        lengths = np.column_stack((np.linalg.norm(left, axis=1), np.linalg.norm(right, axis=1)))
        peak = lengths.min(axis=1)
        agreement = (left * right).sum(axis=1) / np.maximum(lengths.prod(axis=1), 1e-10)
        # Same-side neighbours in tangent space mean an out-and-back turn.
        # Asymmetric or steadily moving trajectories have little or no weight.
        weight = (np.clip((agreement - .2) / .65, 0, 1)
                  * np.clip(peak / np.maximum(lengths.max(axis=1), 1e-8) * 2, 0, 1)
                  * contiguous * (peak > minimum_peak))
        segment = keypoints[:, end, :2] - keypoints[:, start, :2]
        confidence = keypoints[:, [start, end], 2].min(axis=1)
        reliable = np.minimum.reduce([confidence[:-2], confidence[center], confidence[2:]]) > .50
        observed_turn = np.linalg.norm(segment[center] - (segment[:-2] + segment[2:]) * .5,
                                       axis=1)
        # Centering on the proximal joint discounts image translation. A crisp
        # wrist/knee turn in the source protects the matching fast performance.
        tolerance = np.maximum(2., np.linalg.norm(segment[center], axis=1) * .035)
        keep = np.clip((observed_turn / tolerance - 1.) / 1.5, 0, 1)
        weight *= np.where(reliable, 1. - keep, .55)
        # COCO has no toe or fingertip observation to disambiguate axial roll.
        distal = joint in (7, 8, 20, 21)
        limit = np.radians(4. if distal else 13.)
        correction = (left + right) * .5
        size = np.linalg.norm(correction, axis=1)
        # A series of alternating estimates needs less than a full midpoint
        # correction; moving consecutive peaks too far merely swaps their signs.
        neighbors = np.zeros_like(weight, dtype=bool)
        turns = weight > .15
        neighbors[1:] |= turns[:-1]
        neighbors[:-1] |= turns[1:]
        weight *= np.minimum(np.where(neighbors, .55, .82), limit / np.maximum(size, 1e-8))
        active = weight * size > np.radians(.2)
        if active.any():
            target = center[active]
            local[target, joint] = (rotation[target] *
                                    Rotation.from_rotvec(correction[active] * weight[active, None])).as_matrix()
            changed[str(joint)] = int(active.sum())
    return (world_rotations(local), changed) if changed else (world, {})


def refine_shot(shot,obs,meta,bodies,fps,out,cancel=lambda:None):
    """Derive standard-only results, keeping every prior pose/camera on disk."""
    try:from . import previs_standard_support as standing
    except ImportError:import previs_standard_support as standing
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    cam=np.load(shot['camera']);C=cam['camera_to_world']
    Ks=cam['intrinsics_frames'] if 'intrinsics_frames' in cam else np.tile(cam['intrinsics'],(len(C),1,1))
    rows=[]
    for actor in shot['actors']:
        cancel();source=Path(actor['data']);name=source.stem
        if not name.startswith('actor-') or name.split('-')[1] not in meta['track_ids']:continue
        pose=dict(np.load(source));ix=pose['indices'];kp=obs['kp'][meta['track_ids'].index(name.split('-')[1]),ix]
        index=0 if actor['kind']=='BASE_1' else 1
        rest=bodies['joints'][index]@g.MODEL_TO_BODY
        face=bodies['vertices'][index][[332,2800,6260,583,4071]]@g.MODEL_TO_BODY
        R,roots,torso=occluded_torso(pose['world_rotations'],pose['root_positions'],kp,C[ix],Ks[ix],rest,face,fps)
        R,arms=visible_arms(R,roots,kp,C[ix],Ks[ix],rest,fps)
        reversals = {}
        arm_chain_changes = {}
        if actor.get('role_type') != 'anthropomorphic' and not any(
                actor.get(tag) for tag in ('support', 'schematic', 'complete_partial')):
            R,reversals=stabilize_limbs(R,kp,ix,fps)
            try:from . import previs_standard_arms
            except ImportError:import previs_standard_arms
            R,arm_chain_changes=previs_standard_arms.stabilize(R,roots,rest,kp,ix,C[ix],Ks[ix],fps)
        R,feet=planted_feet(R,roots,kp,rest,fps)
        target=out/source.name
        if target.resolve()==source.resolve():raise ValueError('动作修正需要独立输出目录')
        pose.update(world_rotations=R,root_positions=roots)
        np.savez_compressed(target,**pose)
        actor.setdefault('contact_original_data',str(source));actor['data']=str(target)
        rows.append(dict(actor=actor['id'],identity=actor.get('color_id'),torso=torso,arms=arms,
                         feet=feet,stabilized_limb_samples=reversals,
                         stabilized_arm_chain_samples=arm_chain_changes))
    cancel();crowd=standing.crowd(shot,obs,meta,bodies,fps,out/'support')
    if crowd:rows.append(dict(crowd=crowd))
    return rows
