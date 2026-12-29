"""Rigid block-body retargeting and bounded arm clearance for schematic previs."""
import numpy as np
try:from .previs_geometry import MODEL_TO_BODY as M
except ImportError:from previs_geometry import MODEL_TO_BODY as M


def align(a,b):
    a=np.asarray(a,float);b=np.asarray(b,float);a/=max(np.linalg.norm(a),1e-9);b/=max(np.linalg.norm(b),1e-9)
    v=np.cross(a,b);c=float(np.dot(a,b));s=float(np.linalg.norm(v))
    if s<1e-8:
        if c>0:return np.eye(3)
        axis=np.cross(a,[1.,0,0] if abs(a[0])<.8 else [0.,1,0]);axis/=np.linalg.norm(axis)
        return 2*np.outer(axis,axis)-np.eye(3)
    k=np.array([[0,-v[2],v[1]],[v[2],0,-v[0]],[-v[1],v[0],0]])
    return np.eye(3)+k+k@k*((1-c)/(s*s))


def match_rest_directions(rotations, rest, source_rest, *, available=None):
    result = np.asarray(rotations).copy()
    for parent, child in ((1,4), (2,5), (4,7), (5,8), (7,10), (8,11),
                          (16,18), (17,19), (18,20), (19,21)):
        if available is not None and not (available[parent] and available[child]):
            continue
        target = M.T @ (rest[child] - rest[parent])
        source = M.T @ (source_rest[child] - source_rest[parent])
        if min(np.linalg.norm(target), np.linalg.norm(source)) > 1e-8:
            result[:, parent] = result[:, parent] @ align(target, source)
    return result


def retarget(rotations,rest,vertices,weights,source_rest):
    """Keep the supplied rigid torso intact and avoid threading arms through it.

    This is a derived pose, not a replacement for raw body inference. It drives
    the simplified FK rig only; it is not a Rigify controller conversion.
    """
    return retarget_rigid(rotations, rest, vertices[weights[:,0]>.9],
                          vertices[weights[:,15]>.9], source_rest)


def fit_torso(rotations, roots, rest, source_rotations, source_rest, evidence, size, fps):
    """Fit a folded torso while retaining the original two hip attachment points."""
    from .previs_deck_contact import _positions
    from .previs_floor_contact import observed_points

    anchors = [1, 2, 16, 17, 12]
    reference = rest[anchors] - rest[anchors].mean(0)
    source = _positions(source_rotations,np.zeros_like(roots),source_rest)[:,anchors]
    source -= source.mean(axis=1,keepdims=True)
    left, _, right = np.linalg.svd(source.transpose(0,2,1) @ reference)
    left[:,:,-1] *= np.linalg.det(left @ right)[:,None]
    target = (left @ right)[:,:,1]

    # Hip anchors can move only about their connecting line. Retain their
    # midpoint as well, so knees and ankles keep their original trajectories.
    axis = rotations[:,0] @ (rest[1]-rest[2])
    axis /= np.linalg.norm(axis,axis=1,keepdims=True).clip(1.e-9)
    current = rotations[:,9,:,1]
    signed = np.einsum('ij,ij->i',axis,np.cross(current,target))
    linear = np.einsum('ij,ij->i',current,target)
    linear -= np.einsum('ij,ij->i',current,axis)*np.einsum('ij,ij->i',target,axis)
    angles = np.arctan2(signed,linear).clip(-np.pi/3,np.pi/3)
    tilt = np.arccos(target[:,2].clip(-1.,1.))
    weight = np.clip((tilt-np.deg2rad(40))/np.deg2rad(20),0.,1.)
    credible = observed_points(evidence[:,[5,6,11,12]],*size,confidence=.65,margin=0.)
    folded = source_rotations[:,9,2,1] < np.cos(np.deg2rad(40))
    observed = (credible.sum(1)>=3) & credible[:,:2].any(1)
    good = observed & folded & (weight>0.)
    # The later joint fit accepts an Action as a whole. A brief bend in an
    # otherwise upright track can change its decisions far from the bend.
    if np.count_nonzero(good)*2 <= np.count_nonzero(observed):
        return rotations,roots,0
    angles *= weight*weight*(3.-2.*weight) * good
    angles = np.convolve(np.pad(angles,(2,2),mode='edge'),np.array([1.,4.,6.,4.,1.])/16,'valid')
    # A missing witness breaks the fit. Taper corrections on either side
    # while leaving the unsupported frames and the shot edges untouched.
    ticks = np.arange(len(angles))
    fade = max(2,round(.10*fps))
    prior_gap = np.maximum.accumulate(np.where(good,-fade,ticks))
    next_gap = np.minimum.accumulate(np.where(good,len(ticks)+fade,ticks)[::-1])[::-1]
    envelope = np.minimum(ticks-prior_gap,next_gap-ticks).clip(0,fade)/fade
    angles *= envelope*envelope*(3.-2.*envelope)
    if not np.any(abs(angles)>1.e-5):
        return rotations,roots,0

    cosine, sine = np.cos(angles), np.sin(angles)
    cross = np.cross(axis[:,None,:],np.eye(3)[None,:,:]).transpose(0,2,1)
    delta = (cosine[:,None,None]*np.eye(3)+sine[:,None,None]*cross
             +(1.-cosine)[:,None,None]*axis[:,:,None]*axis[:,None,:])
    changed = rotations.copy()
    torso = [0,3,6,9,12,13,14]
    changed[:,torso] = delta[:,None] @ rotations[:,torso]
    hip_center = (rest[1]+rest[2])*.5-rest[0]
    pinned = roots + (rotations[:,0]-changed[:,0]) @ hip_center
    return changed,pinned,int(np.count_nonzero(abs(angles)>1.e-5))


def retarget_rigid(rotations, rest, torso, head, source_rest):
    R = match_rest_directions(rotations, rest, source_rest)
    # The actual torso mesh is one rigid piece assigned to the hips. Its
    # shoulder/neck anchors must follow that piece, not bend independently.
    for j in (3,6,9,12,13,14):R[:,j]=R[:,0]
    root=rest[0];body=torso-root
    if not len(body) or not len(head):return R,dict(adapted=False)
    low=body.min(0);high=body.max(0)
    hc=head.mean(0)-root;radius=np.max(np.linalg.norm(head-head.mean(0),axis=1))*.94
    previous={};worst_before=0.;worst_after=0.;changed=0
    upper_samples=np.array([.2,.4,.6,.8,1.])[:,None]
    fore_samples=np.array([0.,.25,.5,.75,1.])[:,None]
    angles=np.linspace(-np.pi,np.pi,25)[:,None]
    cosines,sines=np.cos(angles),np.sin(angles)
    def collision(shoulder,elbow,wrist,head_center):
        # A leading candidate dimension leaves the original ten arm probes
        # contiguous, so each independent reduction has the same inputs.
        a=shoulder+(elbow-shoulder)[...,None,:]*upper_samples
        b=elbow[...,None,:]+(wrist-elbow)[...,None,:]*fore_samples
        p=np.concatenate([a,b],axis=-2);margin=.035
        inside=np.minimum(p-(low-margin),(high+margin)-p).min(-1).clip(0)
        h=(radius+.035-np.linalg.norm(p-head_center,axis=-1)).clip(0)
        return np.sum(inside**2,axis=-1)+np.sum(h**2,axis=-1),np.maximum(inside.max(-1),h.max(-1))
    for f in range(len(R)):
        L=R[f,0]@M.T
        hrot=L.T@R[f,15]@M.T;head_center=(rest[15]-root)+hrot@(hc-(rest[15]-root))
        for upper,fore,hand,side in ((16,18,20,1),(17,19,21,-1)):
            s=rest[upper]-root;u=rest[fore]-rest[upper];v=rest[hand]-rest[fore];l1=np.linalg.norm(u);l2=np.linalg.norm(v)
            ru=L.T@R[f,upper]@M.T;rf=L.T@R[f,fore]@M.T;e=s+ru@u;w=e+rf@v
            before,penetration=collision(s,e,w,head_center);worst_before=max(worst_before,penetration)
            if before<1e-7:
                previous[upper]=(e,w);continue
            best=None
            # Bounded local wrist alternatives retain the intended gesture.
            offsets=[np.zeros(3),[side*.08,0,0],[side*.16,0,0],[0,-.10,0],[0,-.20,0],[side*.1,-.1,0],[0,-.1,.1],[side*.1,0,.1]]
            for offset in offsets:
                target=w+offset;axis=target-s;d=np.linalg.norm(axis);axis/=max(d,1e-8);d=np.clip(d,abs(l1-l2)+.001,l1+l2-.001);target=s+axis*d
                x=(l1*l1-l2*l2+d*d)/(2*d);r=np.sqrt(max(0,l1*l1-x*x));c=s+axis*x
                radial=e-c-axis*np.dot(e-c,axis)
                if np.linalg.norm(radial)<1e-6:radial=np.cross(axis,[0.,0,1.])
                if np.linalg.norm(radial)<1e-6:radial=np.cross(axis,[0.,1.,0])
                radial/=np.linalg.norm(radial);ortho=np.cross(axis,radial)
                elbows=c+r*(cosines*radial+sines*ortho)
                penalty,depth=collision(s,elbows,target,head_center)
                scores=120*penalty+np.sum((target-w)**2)+.5*np.sum((elbows-e)**2,axis=1)
                if upper in previous:
                    scores+=.8*np.sum((elbows-previous[upper][0])**2,axis=1)+.35*np.sum((target-previous[upper][1])**2)
                choice=np.argmin(scores)
                if best is None or scores[choice]<best[0]:
                    best=(scores[choice],elbows[choice],target,depth[choice])
            _,elbow,target,depth=best;worst_after=max(worst_after,depth);changed+=1
            ru=align(ru@u,elbow-s)@ru;rf=align(rf@v,target-elbow)@rf
            R[f,upper]=L@ru@M;R[f,fore]=L@rf@M
            R[f,hand]=R[f,fore];R[f,hand+2]=R[f,fore];previous[upper]=(elbow,target)
    if len(R)>4:
        padded=np.pad(R,((2,2),(0,0),(0,0),(0,0)),mode='edge')
        mean=sum(weight*padded[i:i+len(R)] for i,weight in enumerate([1/16,4/16,6/16,4/16,1/16]))
        u,_,vt=np.linalg.svd(mean);sign=np.linalg.det(u@vt);u[:,:,:,-1]*=sign[:,:,None];R=u@vt
    return R,dict(adapted=True,arm_frames=changed,clearance_before=float(worst_before),clearance_after_before_smoothing=float(worst_after),scope='bounded arm/torso/head approximation, filtered transitions; inter-person collisions not solved')
