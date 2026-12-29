"""Register a newly baked actor to source torso observations on the ground plane."""
import numpy as np

from .agent_screen_pose import Projection
from . import previs_paired_heads


def _placement_locked(camera, rig, shot, actor):
    # A seated actor, a hand on a support, or a rig driven by another object
    # already has a world-space anchor. Keep that placement.
    pair = shot.get('paired_head_framing')
    return (rig.parent or rig.constraints or camera.data.type != 'PERSP'
            or (rig.get('octap_driving_interior_role') == 'outside' and rig.get('octap_window_face_observations'))
            or any(shot.get(k) for k in ('near_seats','cabin_partition','pavement_support'))
            or (pair and actor['id'] in previs_paired_heads.members(pair, shot['actors']))
            or any(actor.get(k) for k in ('seated_profile','foreground_pass','occluded_faces','deck_contact'))
            or (actor.get('presence') or {}).get('occluded_exchange'))


def fit(scene, camera, rig, shot, actor, evidence, first, size, initial, current):
    from .previs_pose_constraints import CHAINS, _measure, _velocity_error

    if _placement_locked(camera, rig, shot, actor):
        return current, None
    valid=np.isfinite(current).all(axis=2)
    anchor=np.zeros_like(valid)
    torso=[5,6,11,12]
    anchor[:,torso]=valid[:,torso]
    frames=np.flatnonzero(anchor.sum(axis=1)>=2)
    if len(frames)<12:
        return current, None
    training=np.zeros(len(evidence),dtype=bool)
    training[frames]=True
    training[frames[1::3]]=False
    holdout=anchor & (~training)[:,None] & (anchor.sum(axis=1)>=2)[:,None]
    tolerance=max(3.,size[1]*.02)
    old=np.linalg.norm(current,axis=2)
    if np.median(old[holdout])<=tolerance:
        return current,None

    # For a constant world-space XY translation the pixel numerator and depth
    # are affine. Evaluate several bounded proposals from the *same* animation.
    depth=np.ones_like(old)
    coefficients=np.zeros((len(evidence),3,2))
    bones={j:rig.pose.bones[n] for ids,names in CHAINS for j,n in zip(ids,names)}
    for i in np.flatnonzero(valid.any(axis=1)):
        scene.frame_set(first+int(i))
        p=Projection(scene,camera)
        view=np.asarray(p.view)[:3,:2]
        coefficients[i]=[size[0]*(p.unit*view[0]+p.left*view[2])/p.span_x,
                         -size[1]*(p.unit*view[1]+p.top*view[2])/p.span_y,-view[2]]
        model_view=p.view@rig.matrix_world
        for j in np.flatnonzero(valid[i]):
            depth[i,j]=-(model_view@bones[j].head).z
    expected=evidence[:,:,:2]
    rows,cols=np.nonzero(anchor & training[:,None])
    mat=coefficients[rows]
    design=(mat[:,:2]-expected[rows,cols,:,None]*mat[:,2:3])/depth[rows,cols,None,None]
    delta=-current[rows,cols]
    weights=evidence[rows,cols,2].copy()
    for _ in range(5):
        w=np.sqrt(weights)
        xy=np.linalg.lstsq((design*w[:,None,None]).reshape(-1,2),(delta*w[:,None]).ravel(),rcond=.02)[0]
        weights=evidence[rows,cols,2]/np.maximum(1.,np.linalg.norm(design@xy-delta,axis=1)/tolerance)
    length=np.linalg.norm(xy)
    if not np.isfinite(length) or length<.003:
        return current,None
    xy*=min(1.,.35/length)
    speed=_velocity_error(initial)
    allowance=max(1.5,size[1]*.005)
    before_count=np.count_nonzero(old[valid]>tolerance)
    def acceptable(residual):
        distances=np.linalg.norm(residual,axis=2)
        return (np.array_equal(np.isfinite(distances),valid)
                and np.mean(distances[valid])<np.mean(old[valid])
                and np.median(distances[holdout])<np.median(old[holdout])
                and np.count_nonzero((old<=tolerance)&(distances>tolerance))<=.025*valid.sum()
                and not np.any(_velocity_error(residual)>speed+allowance))
    best=None
    best_count=before_count
    for amount in (1.,.75,.5,.25):
        trial=amount*xy
        shift=coefficients@trial
        z=depth+shift[:,2:3]
        if np.any(z[valid]<=camera.data.clip_start):
            continue
        pred=((expected+current)*depth[:,:,None]+shift[:,None,:2])/np.maximum(z[:,:,None],1.e-6)-expected
        count=np.count_nonzero(np.linalg.norm(pred[valid],axis=1)>tolerance)
        if count<best_count and acceptable(pred):
            best,best_count=trial,count
    if best is None:
        return current,None
    previous=rig.delta_location.copy()
    keep=False
    try:
        rig.delta_location.x+=best[0]
        rig.delta_location.y+=best[1]
        final,_,_=_measure(scene,camera,rig,evidence,first,size,solve=False)
        count=np.count_nonzero(np.linalg.norm(final[valid],axis=1)>tolerance)
        keep=count<before_count and acceptable(final)
        if keep:
            return final,dict(world_offset_xy=best.tolist(),outside_before=int(before_count),outside_after=int(count))
        return current,None
    finally:
        if not keep:rig.delta_location=previous


def fit_cropped_upper_body(scene, camera, rig, shot, actor, evidence, first, size, initial, current):
    """Fit shot-wide placement from a face and a partial arm when the hips are offscreen."""
    from .agent_screen_pose import Head
    from .previs_pose_constraints import CHAINS, _measure, _velocity_error

    valid = np.isfinite(current).all(axis=2)
    if not valid.any() or valid[:, 11:].any() or _placement_locked(camera, rig, shot, actor):
        return current, None
    face_valid = evidence[:, :5, 2] >= .65
    paired = (valid[:, 5:7].any(axis=1) & valid[:, 7:11].any(axis=1)
              & (face_valid.sum(axis=1) >= 2))
    frames = np.flatnonzero(paired)
    if len(frames) < 18 or np.count_nonzero(valid[:, 5:7].all(axis=1)) >= 12:
        return current, None
    held = np.zeros(len(evidence), bool)
    held[frames[1::3]] = True
    train = paired & ~held
    try:
        head = Head(scene, rig)
    except (KeyError, ValueError):
        return current,None
    bones = {j:rig.pose.bones[n] for ids,names in CHAINS for j,n in zip(ids,names)}
    target = evidence[:, :, :2].copy()
    baseline = current.copy()
    depth = np.ones(valid.shape)
    coefficients = np.zeros((len(evidence), 3, 2))
    for i in np.flatnonzero(valid.any(axis=1) | (face_valid.sum(axis=1)>=2)):
        scene.frame_set(first + int(i))
        if rig.hide_render or scene.camera!=camera:
            continue
        p = Projection(scene, camera)
        model_view = p.view @ rig.matrix_world
        view = np.asarray(p.view)[:, :2]
        coefficients[i] = [size[0]*(p.unit*view[0]+p.left*view[2])/p.span_x,
                           -size[1]*(p.unit*view[1]+p.top*view[2])/p.span_y, -view[2]]
        for j in np.flatnonzero(valid[i]):
            depth[i,j] = -(model_view @ bones[j].head).z
        if face_valid[i].sum() >= 2:
            world = rig.matrix_world @ rig.pose.bones['head'].matrix @ head.center
            depth[i,0] = -(p.view @ world).z
            if depth[i,0] > p.near:
                target[i,0] = np.median(evidence[i,:5,:2][face_valid[i]],axis=0)
                baseline[i,0] = np.asarray(p.project(world)[0])*size-target[i,0]
    tolerance = max(3., size[1]*.02)
    allowance = max(1.5, size[1]*.005)
    dist = np.linalg.norm(baseline,axis=2)
    if np.median(dist[valid & held[:,None]]) <= tolerance:
        return current,None
    groups = [np.isfinite(dist[:,j]) for j in (0,5,6,7,8,9,10)]
    def score(err, mask):
        subset = err[mask[:,None] & valid]
        return (int(np.count_nonzero(subset>tolerance)), float(np.mean(subset)))
    base_train, base_test = score(dist,train), score(dist,held)
    speed = _velocity_error(initial)
    best, ranking = None, base_train
    for x in np.linspace(-.35,.35,11):
        for y in np.linspace(-.35,.35,11):
            if x*x+y*y > .35**2+1.e-8 or abs(x)+abs(y)<1.e-6:continue
            shift=coefficients @ (x,y)
            z=depth+shift[:,2:3]
            if np.any(z[np.isfinite(dist)]<=camera.data.clip_start):continue
            predicted=((target+baseline)*depth[:,:,None]+shift[:,None,:2])/np.maximum(z[:,:,None],1.e-6)-target
            err=np.linalg.norm(predicted,axis=2)
            trial=score(err,train)
            if trial>=ranking or trial[1]>=base_train[1] or trial[0]>=base_train[0]:continue
            # The mesh head centre approximates the face landmarks. It is only
            # a guard against displacing the face to fit a mismatched shoulder.
            if any(mask.any() and np.median(err[mask,j])>np.median(dist[mask,j])+2
                   for j,mask in zip((0,5,6,7,8,9,10),groups)):continue
            check=score(err,held)
            if check[0]>=base_test[0] or check[1]>=base_test[1]:continue
            if np.any(_velocity_error(predicted[:,5:])>speed[:,5:]+allowance):continue
            if np.count_nonzero((dist<=tolerance)&(err>tolerance)&valid)>.025*valid.sum():continue
            best,ranking=(float(x),float(y)),trial
    if best is None:return current,None
    prior=rig.delta_location.copy()
    keep=False
    try:
        rig.delta_location.x+=best[0]
        rig.delta_location.y+=best[1]
        final,_,_=_measure(scene,camera,rig,evidence,first,size,solve=False)
        err=np.linalg.norm(final,axis=2)
        keep=(np.array_equal(np.isfinite(err),valid) and score(err,held)<base_test
              and np.mean(err[valid])<np.mean(dist[valid])
              and np.count_nonzero(err[valid]>tolerance)<np.count_nonzero(dist[valid]>tolerance)
              and not np.any(_velocity_error(final)>speed+allowance))
        if keep:return final,dict(world_offset_xy=list(best),held_out_frames=int(held.sum()))
        return current,None
    finally:
        if not keep:rig.delta_location=prior
