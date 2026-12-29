"""Bounded planted-foot refinement for a shared-camera SMPL pair.

No camera/root relocation or upper-body changes. Contacts are geometric
estimates, not observations of hidden feet. Work on copies; retain the input.
"""
import numpy as np
from scipy.ndimage import binary_closing, gaussian_filter1d
from scipy.spatial.transform import Rotation


PARENTS = np.array([-1,0,0,0,1,2,3,4,5,6,7,8,9,9,9,12,13,14,16,17,18,19,20,21])


def fk(rotations, rest, translation):
    world = np.array(rotations, dtype=float, copy=True)
    joints = np.empty(world.shape[:-2]+(3,))
    joints[...,0,:] = rest[...,0,:]+translation
    for j in range(1,24):
        parent = PARENTS[j]
        joints[...,j,:] = joints[...,parent,:]+np.einsum('...ij,...j->...i',world[...,parent,:,:],rest[...,j,:]-rest[...,parent,:])
        world[...,j,:,:] = world[...,parent,:,:]@world[...,j,:,:]
    return joints, world


def spans(mask):
    change = np.diff(np.r_[False,mask,False].astype(int))
    return list(zip(np.flatnonzero(change==1),np.flatnonzero(change==-1)))


def align(a,b):
    a=a/np.linalg.norm(a); b=b/np.linalg.norm(b)
    axis=np.cross(a,b); sine=np.linalg.norm(axis); cosine=np.clip(a@b,-1,1)
    if sine<1e-8:
        return np.eye(3)
    return Rotation.from_rotvec(axis/sine*np.arctan2(sine,cosine)).as_matrix()


def refine(rotations, translation, rest, fps, max_offset=.08, max_angle=15.):
    if fps<=0 or not np.isfinite(rotations).all() or not np.isfinite(translation).all():
        raise ValueError('Invalid foot trajectory')
    original=np.asarray(rotations); output=original.copy(); n=len(output)
    if n<8: return output, {'contacts':[], 'status':'too_short'}
    joints,world=fk(original,rest,translation)
    records=[]; correction=np.zeros((n,2,2,3)); weights=np.zeros((n,2,2))
    # The camera's +Y points downward. Use each person's lower foot, so a
    # biased global height does not manufacture an airborne support interval.
    toes=joints[:,:,[10,11]]
    ground=np.max(toes[...,1],axis=2)
    for p in range(2):
        for side,(hip,knee,ankle,toe) in enumerate(((1,4,7,10),(2,5,8,11))):
            point=joints[:,p,ankle]; toe_point=joints[:,p,toe]
            speed=np.linalg.norm(np.gradient(point,axis=0)*fps,axis=-1)
            relative=point-joints[:,p,0]
            relative_speed=np.linalg.norm(np.gradient(relative,axis=0)*fps,axis=-1)
            low=ground[:,p]-toe_point[:,1]<.035
            candidate=low&((speed<.22)|(relative_speed<.08))
            # Fill only short, bounded noise holes. Never extend contact across
            # an actual lifted foot or past either end of the input.
            candidate=binary_closing(candidate,structure=np.ones(max(1,round(fps*.1))))&low
            for a,b in spans(candidate):
                if b-a<max(8,round(fps*.35)):continue
                if np.ptp(toe_point[a:b,1])>.065:continue
                anchor=np.median(point[a:b],axis=0)
                delta=anchor-point[a:b]
                # Vertical pose and ground clearance are kept. This stage only
                # addresses horizontal slipping, without straightening knees.
                delta[:,1]=0
                norm=np.linalg.norm(delta,axis=-1)
                delta*=np.minimum(1,max_offset/np.maximum(norm,1e-9))[:,None]
                ramp=max(2,round(fps*.25))
                t=np.minimum(np.minimum((np.arange(b-a)+1)/ramp,(b-a-np.arange(b-a))/ramp),1)
                t=t*t*(3-2*t)
                correction[a:b,p,side]=delta*t[:,None]
                weights[a:b,p,side]=t
                records.append(dict(person=p+1,side=side,first=int(a),end=int(b),anchor=anchor.tolist()))
    correction=gaussian_filter1d(correction,max(.5,fps*.045),axis=0,mode='nearest')
    limited=0
    for f in range(n):
        for p in range(2):
            for side,(hip,knee,ankle,toe) in enumerate(((1,4,7,10),(2,5,8,11))):
                change=correction[f,p,side]
                if np.linalg.norm(change)<1e-7:continue
                h,k,a=joints[f,p,[hip,knee,ankle]]; goal=a+change
                l1=np.linalg.norm(k-h); l2=np.linalg.norm(a-k)
                axis=goal-h; distance=np.linalg.norm(axis); axis/=distance
                reach=np.clip(distance,abs(l1-l2)+1e-6,l1+l2-1e-6)
                bend=k-h-axis*np.dot(k-h,axis)
                if np.linalg.norm(bend)<1e-7:continue
                bend/=np.linalg.norm(bend)
                along=(l1*l1+reach*reach-l2*l2)/(2*reach)
                nk=h+axis*along+bend*np.sqrt(max(0,l1*l1-along*along))
                na=h+axis*reach
                hip_world=align(k-h,nk-h)@world[f,p,hip]
                knee_world=align(a-k,na-nk)@world[f,p,knee]
                proposed=[world[f,p,0].T@hip_world,hip_world.T@knee_world,knee_world.T@world[f,p,ankle]]
                indices=[hip,knee,ankle]
                difference=Rotation.from_matrix(np.array(proposed)@original[f,p,indices].swapaxes(-1,-2)).as_rotvec()
                maximum=np.degrees(np.linalg.norm(difference,axis=-1)).max()
                if maximum>max_angle:
                    # Scale the entire chain together, rather than clamping
                    # individual joints into a discontinuous straight leg.
                    proposed=Rotation.from_rotvec(difference*(max_angle/maximum)).as_matrix()@original[f,p,indices]
                    limited+=1
                output[f,p,indices]=proposed
    # Near-straight knees have an ill-conditioned bend direction. Smooth only
    # the bounded corrective rotation, leaving the underlying action intact.
    legs=[1,2,4,5,7,8]
    delta=Rotation.from_matrix((output[:,:,legs]@original[:,:,legs].swapaxes(-1,-2)).reshape(-1,3,3)).as_rotvec().reshape(n,2,6,3)
    delta=gaussian_filter1d(delta,max(.75,fps*.06),axis=0,mode='nearest')
    angle=np.linalg.norm(delta,axis=-1)
    delta*=np.minimum(1,np.radians(max_angle)/np.maximum(angle,1e-9))[...,None]
    output[:,:,legs]=Rotation.from_rotvec(delta.reshape(-1,3)).as_matrix().reshape(n,2,6,3,3)@original[:,:,legs]
    after,_=fk(output,rest,translation)
    for r in records:
        a,b,p,side=r['first'],r['end'],r['person']-1,r['side'];joint=(7,8)[side]
        interior=slice(a+max(1,round(fps*.25)),b-max(1,round(fps*.25)))
        if interior.stop-interior.start<2:interior=slice(a,b)
        def metric(x):
            v=x[interior,p,joint][:,[0,2]]
            return dict(path_m=float(np.linalg.norm(np.diff(v,axis=0),axis=-1).sum()),speed_p95_m_s=float(np.percentile(np.linalg.norm(np.diff(v,axis=0),axis=-1)*fps,95)))
        r['before']=metric(joints);r['after']=metric(after)
    upper=[i for i in range(24) if i not in legs]
    assert np.array_equal(output[:,:,upper],original[:,:,upper])
    return output,dict(version=1,contacts=records,limited_frames=limited,max_offset_m=max_offset,max_joint_adjustment_degrees=max_angle,
                       root_unchanged=True,upper_body_unchanged=True,estimated_contacts=True)
