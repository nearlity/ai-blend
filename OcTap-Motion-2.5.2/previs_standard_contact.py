"""Conservative short-insert corrections from the current owned observations.

Depth remains an estimate. We refit only cropped, short shots with measurable
face/limb spread, retaining both the source pose and the correction report.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
try:
    from . import previs_geometry as g,previs_support as support
except ImportError:
    import previs_geometry as g,previs_support as support


def cropped_translation(world,roots,kp,cameras,Ks,rest,face,fps):
    if len(world)>fps*2 or len(world)<4:return roots,{}
    # A mostly facial / upper-body insert has no reliable scene-depth anchor.
    visible_face=(kp[:,:5,2]>.45).sum(1)>=3
    visible_feet=(kp[:,15:17,2]>.5).all(1)
    if visible_face.sum()<3 or visible_feet.mean()>.65:return roots,{}
    P=support.joint_positions(world,np.zeros_like(roots),rest)
    F=P[:,15,None]+np.einsum('tij,kj->tki',world[:,15],face-rest[15])
    landmarks=np.concatenate([F,P[:,g.SMPL]],1)
    origins=[];fits=[];errors=[];keep=[]
    for f,(C,K) in enumerate(zip(cameras,Ks)):
        basis=C[:3,:3]@np.diag([1.,-1.,-1.]);xyz=landmarks[f]@basis;old=(roots[f]-C[:3,3])@basis
        valid=kp[f,:,2]>.45;valid[11:]=kp[f,11:,2]>.65
        points=xyz[valid];xy=kp[f,valid,:2];weight=kp[f,valid,2]
        origins.append(old)
        if len(points)<3 or np.linalg.norm(np.ptp(xy,axis=0))<30 or old[2]<.3:
            fits.append(old);errors.append(None);keep.append(False);continue
        def residual(t):return np.r_[((g.project(points+t,K)-xy)*weight[:,None]).ravel(),(t-old)*[1,1,2]]
        low=max(.25,-points[:,2].min()+.15,old[2]*.3)
        # A failed cropped pose can put landmarks behind the camera. Do not
        # feed an infeasible seed into the bounded solver or invent depth.
        if low>=old[2] or np.any(np.abs(old[:2])>=50):
            fits.append(old);errors.append(None);keep.append(False);continue
        fitted=least_squares(residual,old,bounds=([-50,-50,low],[50,50,max(low+.1,old[2]*2.2)]),loss='soft_l1',f_scale=12,max_nfev=40).x
        a=float(np.median(np.linalg.norm(g.project(points+old,K)-xy,axis=1)))
        b=float(np.median(np.linalg.norm(g.project(points+fitted,K)-xy,axis=1)))
        credible=b<a*.8 and a>25
        fits.append(fitted);errors.append((a,b));keep.append(credible)
    origins=np.array(origins);fits=np.array(fits);keep=np.array(keep)&visible_face
    if keep.sum()<max(3,len(world)*.25):return roots,{}
    # Keep a common scale correction across the insert; noisy cropped hips
    # must not turn a camera cut into forward/backward swimming.
    factor=float(np.clip(np.median(fits[keep,2]/origins[keep,2]),.3,2.2))
    if abs(np.log(factor))<.12:return roots,{}
    result=[];final_errors=[]
    for f,(C,K) in enumerate(zip(cameras,Ks)):
        basis=C[:3,:3]@np.diag([1.,-1.,-1.]);xyz=landmarks[f]@basis;old=origins[f];z=old[2]*factor
        valid=kp[f,:,2]>.45;valid[11:]=kp[f,11:,2]>.65
        points=xyz[valid];xy=kp[f,valid,:2];weight=kp[f,valid,2]
        z=max(z,.15-float(xyz[:,2].min()))
        t=old[:2]*factor
        if len(points)>=2:
            t=least_squares(lambda t:((g.project(points+np.r_[t,z],K)-xy)*weight[:,None]).ravel(),t,loss='soft_l1',f_scale=12,max_nfev=25).x
            final_errors.append(float(np.median(np.linalg.norm(g.project(points+np.r_[t,z],K)-xy,axis=1))))
        result.append(C[:3,3]+basis@np.r_[t,z])
    result=np.array(result);result=roots+gaussian_filter1d(result-roots,.65,axis=0,mode='nearest')
    # Validate the final common scale and smoothed translation on the same
    # observations, not only the few frames that nominated the scale. A small
    # credible subset must not move a partially occluded bystander in depth.
    before=[];after=[]
    for f,(C,K) in enumerate(zip(cameras,Ks)):
        valid=kp[f,:,2]>.45;valid[11:]=kp[f,11:,2]>.65
        if valid.sum()<3:continue
        basis=C[:3,:3]@np.diag([1.,-1.,-1.]);points=landmarks[f,valid];xy=kp[f,valid,:2]
        before.append(float(np.median(np.linalg.norm(g.project((points+roots[f]-C[:3,3])@basis,K)-xy,axis=1))))
        after.append(float(np.median(np.linalg.norm(g.project((points+result[f]-C[:3,3])@basis,K)-xy,axis=1))))
    if not before or np.median(after)>=np.median(before)*.95 or np.percentile(after,75)>np.percentile(before,75)*1.1:return roots,{}
    return result,dict(depth_factor=factor,observed_frames=int(keep.sum()),before_px=float(np.median(before)),after_px=float(np.median(after)),policy='constant insert scale; final same-frame reprojection acceptance')


def visible_head(world,roots,kp,cameras,Ks,rest,face,fps):
    """Use the five visible facial landmarks for a bounded head correction."""
    if len(world)>fps*2:return world,{}
    P=support.joint_positions(world,roots,rest);deltas=[];errors=[];observed=[]
    for f,(C,K) in enumerate(zip(cameras,Ks)):
        valid=kp[f,:5,2]>.45;delta=np.zeros(3)
        reliable=valid.sum()>=3 and np.linalg.norm(np.ptp(kp[f,:5,:2][valid],axis=0))>25
        observed.append(reliable)
        if reliable:
            basis=C[:3,:3]@np.diag([1.,-1.,-1.]);points=face[valid]-rest[15];xy=kp[f,:5,:2][valid];weight=kp[f,:5,2][valid]
            def projected(d):
                rotation=Rotation.from_rotvec(d).as_matrix()@world[f,15]
                return g.project((P[f,15]+points@rotation.T-C[:3,3])@basis,K)
            before=float(np.median(np.linalg.norm(projected(delta)-xy,axis=1)))
            fit=least_squares(lambda d:np.r_[((projected(d)-xy)*weight[:,None]).ravel(),d*9],delta,bounds=(-1.,1.),loss='soft_l1',f_scale=8,max_nfev=25).x
            fit*=min(1.,np.radians(55)/max(np.linalg.norm(fit),1e-8))
            after=float(np.median(np.linalg.norm(projected(fit)-xy,axis=1)))
            if before>8 and after<before*.8:delta=fit;errors.append((before,after))
        deltas.append(delta)
    if not errors:return world,{}
    deltas=np.array(deltas);known=np.flatnonzero(observed)
    # A one-frame blur must not snap the correction back to zero. Only bridge
    # short gaps; longer unseen intervals retain the estimator's head pose.
    if len(known)>1:
        for f in np.flatnonzero(~np.array(observed)):
            if min(abs(known-f))<=3:
                deltas[f]=[np.interp(f,known,deltas[known,j]) for j in range(3)]
    result=world.copy();D=Rotation.from_rotvec(gaussian_filter1d(deltas,.65,axis=0,mode='nearest')).as_matrix()
    result[:,15]=D@result[:,15]
    return result,dict(frames=len(errors),before_px=float(np.median(np.array(errors)[:,0])),after_px=float(np.median(np.array(errors)[:,1])),limit_degrees=55)

