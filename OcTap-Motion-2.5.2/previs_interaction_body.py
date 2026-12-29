"""Fit a separated performer's visible body while retaining rigid limb lengths."""
import numpy as np

from . import base_bodies, previs_deck_contact
from .previs_geometry import PARENTS, SMPL


def _descendants(joint):
    result={joint}
    for i,parent in enumerate(PARENTS):
        if parent in result:
            result.add(i)
    return sorted(result)


def _turn(vector):
    angle=np.linalg.norm(vector)
    if angle<1e-9:
        return np.eye(3)
    x,y,z=vector/angle
    skew=np.array([[0.,-z,y],[z,0.,-x],[-y,x,0.]])
    return np.eye(3)+np.sin(angle)*skew+(1-np.cos(angle))*skew@skew


def fit(rig, rotations, roots, cameras, intrinsics, pose, targets, cropped, active):
    """Joint screen residuals resolve foreshortening and distance under a known plate head."""
    rest=np.array([rig.data.bones[name].head_local[:] for name in base_bodies.NAMES])@base_bodies.MODEL_TO_BODY
    mesh=next(o for o in rig.children if o.type=='MESH')
    head=mesh.vertex_groups['head'].index
    skull=np.mean([v.co[:] for v in mesh.data.vertices if any(g.group==head and g.weight>.9 for g in v.groups)],axis=0)
    offset=skull@base_bodies.MODEL_TO_BODY-rest[15]
    pivots=[0,3,1,2,4,5,16,17,18,19]
    chains=[_descendants(p) for p in pivots]
    points_index=np.r_[SMPL,15]
    movable=np.array([[(v!=p and v in chain) for v in points_index] for p,chain in zip(pivots,chains)])
    count=3+3*len(pivots)
    # Tikhonov regularization penalizes changes to the original FK solution, in metres
    # for root offsets and equivalent metric lever arms for angular corrections.
    prior=np.repeat([.09,.17,.12,.09,.09,.08,.08,.09,.09,.07,.07],3)
    base=np.diag(prior**2)
    last=-2;previous=np.zeros(count)
    for i in np.flatnonzero(active):
        joints=pose[i,5:]
        trust=np.clip((joints[:,2]-.35)/.40,0.,1.)
        if np.count_nonzero(trust>.25)<6 or np.count_nonzero(trust[[0,1,6,7]]>.25)<3:
            continue
        seen=np.vstack([joints[:,:2],targets[i,:2]])
        cam=cameras[i,:3,:3];origin=cameras[i,:3,3];K=intrinsics[i]
        xy=(seen-K[:2,2])/K[[0,1],[0,1]]
        weight=np.repeat(np.r_[trust*[1.,1.,.65,.65,.65,.65,1.1,1.1,.60,.60,1.5,1.5],5.],2).reshape(-1,2)
        if cropped[i]:
            weight[-1,0]=0.
        params=np.zeros(count)
        prev=previous if i==last+1 else params.copy()
        for _ in range(7):
            rot=rotations[i]
            pos=previs_deck_contact._positions(rot[None],roots[None,i],rest)[0]
            joint=pos[points_index].copy()
            joint[-1]+=rot[15]@offset
            local=(joint-origin)@cam
            depth=np.maximum(.1,-local[:,2])
            u=local[:,:2]*[1,-1]/depth[:,None]
            residual=(xy-u)*depth[:,None]
            weights=weight.copy()
            if cropped[i] and residual[-1,1]>=0:
                weights[-1,1]=0.
            # A low-confidence isolated wrist can land on the opponent. Bound
            # the influence of large individual residuals using a Huber loss.
            weights[:-1]*=np.minimum(1.,.25/np.maximum(.001,np.linalg.norm(residual[:-1],axis=1)))[:,None]
            projection=np.zeros((len(joint),2,3))
            projection[:,0,0]=1.;projection[:,1,1]=-1.;projection[:,:,2]=u
            jac=np.zeros((len(joint),2,count));jac[:,:,:3]=projection
            for c,(p,move) in enumerate(zip(pivots,movable)):
                levers=(joint[move]-pos[p])@cam
                dx=np.cross(np.eye(3)[None],levers[:,None,:])
                jac[move,:,3+3*c:6+3*c]=projection[move]@dx.transpose(0,2,1)
            jac=(jac*weights[:,:,None]).reshape(-1,count)
            rhs=(weights*residual).ravel()
            step=np.linalg.solve(jac.T@jac+1.35*base,jac.T@rhs-prior**2*(params+.35*(params-prev)))
            step=step.reshape(-1,3)
            step*=np.minimum(1.,.16/np.maximum(.001,np.linalg.norm(step,axis=1)))[:,None]
            new=params.reshape(-1,3)+step
            new*=np.minimum(1.,.78/np.maximum(.001,np.linalg.norm(new,axis=1)))[:,None]
            step=new-params.reshape(-1,3)
            roots[i]+=cam@step[0]
            for change,chain in zip(step[1:],chains):
                rot[chain]=(cam@_turn(change)@cam.T)@rot[chain]
            params=new.ravel()
            if np.linalg.norm(step)<.001:
                break
        previous=params;last=i
