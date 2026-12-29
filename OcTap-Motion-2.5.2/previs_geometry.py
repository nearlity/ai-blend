"""Camera-space composition for film previs; raw estimator outputs stay immutable.

OpenCV cameras use +X right, +Y down, +Z forward. Stored camera_to_world and
joint rotations use Blender Z-up metres. Each shot has an independent gauge;
no cross-cut metric alignment is inferred without shared background evidence.
"""
import numpy as np

CAMERA_TO_BLENDER=np.array([[1.,0.,0.],[0.,0.,1.],[0.,-1.,0.]])
MODEL_TO_BODY=np.array([[1.,0.,0.],[0.,0.,-1.],[0.,1.,0.]])
PARENTS=np.array([-1,0,0,0,1,2,3,4,5,6,7,8,9,9,9,12,13,14,16,17,18,19,20,21])
COCO=np.arange(5,17)
SMPL=np.array([16,17,18,19,20,21,1,2,4,5,7,8])


def project(points,K):
    p=np.asarray(points)@np.asarray(K).T
    return p[...,:2]/np.maximum(p[...,2:],1e-8)


def fk(local,rest,root):
    rotations=np.asarray(local).copy();positions=np.zeros(rotations.shape[:-2]+(3,))
    positions[:,0]=root
    for j in range(1,len(rest)):
        parent=PARENTS[j]
        rotations[:,j]=rotations[:,parent]@local[:,j]
        positions[:,j]=positions[:,parent]+np.einsum('tij,j->ti',rotations[:,parent],rest[j]-rest[parent])
    return rotations,positions


def stable_depth(values,fps=30):
    """Reject isolated scale spikes, retaining sustained approach/retreat."""
    from scipy.ndimage import median_filter,gaussian_filter1d
    z=np.log(np.maximum(values,.2))
    if len(z)<3:return np.exp(z)
    window=min(int(round(fps*.45))|1, len(z) if len(z)%2 else len(z)-1)
    z=median_filter(z,size=max(3,window),mode='nearest')
    z=gaussian_filter1d(z,max(1.,fps*.12),mode='nearest')
    # Two-sided speed bound prevents a single end-frame outlier from pulling
    # an otherwise static close-up towards the lens. 60% / second remains
    # available for intentional forward movement.
    for order in (range(1,len(z)),range(len(z)-2,-1,-1)):
        for i in order:
            previous=i-1 if order.step==1 else i+1
            z[i]=np.clip(z[i],z[previous]-.6/fps,z[previous]+.6/fps)
    return np.exp(z)


def _crop_edge_depth(values, keypoints, width, height, fps=30):
    """Use the nearest measured torso scale for a briefly cropped entrance or exit."""
    torso = keypoints[:, [5, 6, 11, 12]]
    x, y, confidence = torso.transpose(2, 0, 1)
    interior = ((x > .025*width) & (x < .975*width) &
                (y > .01*height) & (y < .99*height) & (confidence >= .55))
    # A shoulder and hip on the same side give a scale baseline. Several
    # points from just a hand at the frame edge cannot establish body depth.
    seen = np.any(interior[:, :2] & interior[:, 2:] &
                  (np.abs(y[:, :2]-y[:, 2:]) > .09*height), axis=1)
    near_edge = ((np.median(x, axis=1) < .10*width) |
                 (np.median(x, axis=1) > .90*width))
    count = len(values)
    confirm = max(3, round(.15*fps))
    if count < 2*confirm:
        return values, []
    ranges = []
    output = values.copy()
    for reverse in (False, True):
        order = slice(None, None, -1 if reverse else 1)
        observed = np.convolve(seen[order].astype(int), np.ones(confirm, int), 'valid')
        starts = np.flatnonzero(observed == confirm)
        if not len(starts):
            continue
        start = int(starts[0])
        if not 3 <= start <= fps or np.mean(near_edge[order][:start]) < .8:
            continue
        sequence = values[order]
        anchor = sequence[start:start+confirm]
        depth = np.median(anchor)
        if np.ptp(anchor) > .22*depth:
            continue
        if abs(np.log(np.median(sequence[:max(3, start//2)]) / depth)) < .23:
            continue
        output[order][:start] = depth
        ranges.append([count-start, count] if reverse else [0, start])
    return output, ranges


def steady_scene_depth(depth, run, first, start, count, width, height, fps):
    """Check relative DA3 depth inside the tracked box at onset and at the pose anchor."""
    values = [[], []]
    boxes = run.get('boxes', ())
    ph, pw = depth['processed_hw']
    sample_grid = np.array([(x, y) for y in (.30, .42, .54, .66) for x in (.35, .50, .65)])
    for image, index in enumerate(depth['indices']):
        source = round(float(index) / fps * 30)
        local = source - first
        if not 0 <= local < start + count:
            continue
        box_index = source - run['first']
        if not 0 <= box_index < len(boxes):
            continue
        bounds = np.asarray(boxes[box_index], dtype=float)
        if bounds.shape != (4,) or not np.all(np.isfinite(bounds)):
            continue
        span = bounds[2:] - bounds[:2]
        if np.any(span <= 0):
            continue
        xy = (bounds[:2] + sample_grid*span) * [pw/width, ph/height]
        xy = xy.astype(int).clip([0, 0], [pw-1, ph-1])
        samples = depth['depth'][image, xy[:, 1], xy[:, 0]]
        samples = samples[np.isfinite(samples) & (samples > 0)]
        if len(samples) >= 8:
            values[int(local >= start)].append(float(np.median(samples)))
    if not all(values):
        return False
    med = np.median(values[1])
    return all(abs(np.log(z / med)) < .22 for group in values for z in group)


def _edge_portrait_depth(values, points, focal_y, width, height, fps=30):
    """Transport measured facial scale through a side crop where the legs are hidden."""
    from scipy.ndimage import median_filter
    confirm = max(4, round(.16 * fps))
    if len(values) < 2 * confirm:
        return values, []
    x, y, confidence = points.transpose(2, 0, 1)
    visible = ((confidence >= .65) & (x > 2) & (x < width-2) &
               (y > 2) & (y < height-2))
    gap = y[:, :1] - y[:, 1:3]
    eyes = visible[:, 1:3] & (gap > .025*height) & (gap < .14*height)
    scale = (np.where(eyes, gap, 0).sum(1) / np.maximum(eyes.sum(1), 1))
    face = visible[:, 0] & eyes.any(1)
    shoulder = visible[:, 5:7].any(1)
    legs = visible[:, 13:17].any(1)
    output = values.copy()
    ranges = []
    for reverse in (False, True):
        order = slice(None, None, -1 if reverse else 1)
        # A crop that only reveals more of the same face is not a dolly-in.
        # Once enough of it and a shoulder are clear of that edge, its
        # nose-to-eye height relative to focal length carries motion in Z.
        edge = x[:, 0] if x[order][0, 0] < width/2 else width-x[:, 0]
        distance = edge[order] / np.maximum(scale[order], 1)
        if not face[order][0] or distance[0] > 2.5 or legs[order][0]:
            continue
        sequence = values[order]
        angular = scale[order] / focal_y[order]
        for start in range(3, min(round(fps), len(values)-confirm)+1):
            end = start+confirm
            if (not face[order][:end].all() or legs[order][:start].any() or
                    np.any(distance[start:end] < 4.5) or
                    shoulder[order][start:end].sum() < (confirm+1)//2):
                continue
            window = slice(start, end)
            calibration = sequence[window] * angular[window]
            size = np.median(calibration)
            if np.ptp(calibration) > .20*size:
                continue
            depths = size / median_filter(angular[:end], size=3, mode='nearest')
            if abs(np.log(sequence[0]/depths[0])) < .40:
                break
            output[order][:start] = depths[:start]
            ranges.append([len(values)-start, len(values)] if reverse else [0, start])
            break
    return output, ranges


def _cut_start_depth(values, keypoints, prior, width, height, scene_steady):
    """Avoid speed-limiting from a distant, unobserved first-frame fit."""
    if scene_steady is None or len(values) < 7 or values[0] < 2.5*prior[0]:
        return values, 0
    x, y, confidence = keypoints.transpose(2, 0, 1)
    visible = ((confidence > .50) & (x > 2) & (x < width-2) & (y > 2) & (y < height-2))
    counts = visible.sum(axis=1)
    if counts[0] >= 3:
        return values, 0
    enough = (counts >= 3) & np.any(visible[:, 5:7], axis=1)
    # The input body estimator works at 30 Hz. Confirm a continuous four-sample
    # baseline within half a second with both the HMR camera and scene depth.
    for start in range(2, min(15, len(values)-3)):
        window = slice(start, start+4)
        anchor = values[window]
        z = np.median(anchor)
        if (not np.all(enough[window]) or np.sum(counts[window] >= 5) < 2 or
                np.ptp(anchor) > .22*z or np.any(np.abs(np.log(anchor/prior[window])) > .25) or
                np.any(np.abs(np.log(prior[:start+4]/z)) > .30)):
            continue
        if scene_steady(start, 4):
            result = values.copy()
            result[:start] = z
            return result, start
    return values, 0


def smooth_local_rotations(local,fps=30,keypoints=None):
    """Reduce small alternating pose noise while preserving rapid gestures."""
    from scipy.spatial.transform import Rotation
    from scipy.ndimage import gaussian_filter1d
    result=np.asarray(local).copy()
    if len(result)<5:return result
    for joint in range(result.shape[1]):
        q=Rotation.from_matrix(result[:,joint]).as_quat()
        for i in range(1,len(q)):
            if q[i]@q[i-1]<0:q[i]*=-1
        filtered=gaussian_filter1d(q,max(.6,fps*.065),axis=0,mode='nearest');filtered/=np.linalg.norm(filtered,axis=1,keepdims=True)
        angle=2*np.arccos(np.clip(abs(np.sum(q*filtered,axis=1)),0,1))
        blend=np.clip(.12/np.maximum(angle,.12),0,1)*.8
        mixed=q*(1-blend[:,None])+filtered*blend[:,None];mixed/=np.linalg.norm(mixed,axis=1,keepdims=True)
        # A dark/occluded hand is not evidence for a rapid elbow reversal.
        # Let nearby observed poses carry more weight, without smoothing a
        # clearly measured fast gesture more than the normal bounded pass.
        arms={16:(5,7),17:(6,8),18:(7,9),19:(8,10)}
        if keypoints is not None and joint in arms:
            confidence=np.min(np.asarray(keypoints)[:,arms[joint],2],axis=1)
            reliability=np.clip((confidence-.25)/.40,0.,1.)
            weights=.12+.88*reliability
            coherent=gaussian_filter1d(q*weights[:,None],max(1.,fps*.12),axis=0,mode='nearest')
            coherent/=np.linalg.norm(coherent,axis=1,keepdims=True).clip(1e-8)
            amount=.85*(1-reliability)
            mixed=mixed*(1-amount[:,None])+coherent*amount[:,None]
            mixed/=np.linalg.norm(mixed,axis=1,keepdims=True).clip(1e-8)
        result[:,joint]=Rotation.from_quat(mixed).as_matrix()
    return result


def supported_depth(values, keypoints, errors, width, height, fps=30):
    """Unobserved HMR depth must not drag neighboring measured poses away."""
    xy=keypoints[:,:,:2]
    seen=(keypoints[:,:,2]>.55)&(xy[:,:,0]>2)&(xy[:,:,0]<width-2)&(xy[:,:,1]>2)&(xy[:,:,1]<height-2)
    error=np.array([np.inf if e is None else e for e in errors])
    good=(seen[:,5:].sum(1)>=5)&(error<max(8.,.04*height))
    # Confirm a temporal cluster, rather than trusting one isolated joint peak.
    confirmed=good & (np.convolve(good.astype(int),np.ones(min(5,len(good)),int),'same')>=3)
    anchors=np.flatnonzero(confirmed)
    if len(anchors)<4:return np.array(values,copy=True),0
    result=np.array(values,copy=True)
    candidates=np.flatnonzero(~good)
    at=np.searchsorted(anchors,candidates)
    distance=np.minimum(abs(candidates-anchors[np.maximum(0,at-1)]),abs(candidates-anchors[np.minimum(len(anchors)-1,at)]))
    candidates=candidates[distance<=fps]
    result[candidates]=np.exp(np.interp(candidates,anchors,np.log(np.maximum(.2,np.asarray(values)[anchors]))))
    return result,len(candidates)


def reframe_body(local,rest,root,old_K,new_K,keypoints,width,height,face_vertices=None,scene_steady=None,*,body_scale=1.,crowd=None):
    """Fit translation to the target rig, checking inverted legs against visible joints.

    Missing/offscreen observations never constrain unseen feet to screen edges.
    """
    try:from .previs_height import clamp
    except ImportError:from previs_height import clamp
    body_scale=clamp(body_scale)
    if body_scale!=1.:
        rest=np.asarray(rest)*body_scale
        root=np.asarray(root)*body_scale
        if face_vertices is not None:
            face_vertices=np.asarray(face_vertices)*body_scale
    from scipy.optimize import least_squares
    from scipy.ndimage import gaussian_filter1d
    try:from .previs_leg_evidence import restore
    except ImportError:from previs_leg_evidence import restore
    local,leg_repairs=restore(local,rest,root,old_K,keypoints,width,height)
    rotations,relative=fk(local,rest,np.zeros_like(root))
    landmarks=relative[:,SMPL]
    coco=COCO
    if face_vertices is not None:
        face=relative[:,15,None]+np.einsum('tij,kj->tki',rotations[:,15],np.asarray(face_vertices)-rest[15])
        landmarks=np.concatenate([face,landmarks],1);coco=np.arange(17)
    fitted=[];errors=[];counts=[]
    camera_matrices=np.broadcast_to(new_K,(len(root),3,3)) if np.asarray(new_K).ndim==2 else np.asarray(new_K)
    for i,p in enumerate(root):
        new_K=camera_matrices[i]
        uv=project(p,old_K[i]);z=max(.25,p[2]*new_K[0,0]/old_K[i,0,0])
        initial=np.array([(uv[0]-new_K[0,2])*z/new_K[0,0],(uv[1]-new_K[1,2])*z/new_K[1,1],z])
        obs=keypoints[i,coco];valid=(obs[:,2]>.35)&(obs[:,0]>2)&(obs[:,0]<width-2)&(obs[:,1]>2)&(obs[:,1]<height-2)
        xyz=landmarks[i][valid];xy=obs[valid,:2];weight=obs[valid,2]**.5
        # A partial close-up still permits composition when shoulders/arms are
        # visible. Fewer than 3 joints is explicitly retained as unverified.
        if valid.sum()>=3:
            def residual(t):
                data=(project(xyz+t,new_K)-xy)*weight[:,None]
                prior=(t-initial)*np.array([.5,.5,1.])
                return np.r_[data.ravel(),prior]
            fit=least_squares(residual,initial,bounds=([-50,-50,.2],[50,50,100]),loss='soft_l1',f_scale=12,max_nfev=35).x
            error=float(np.median(np.linalg.norm(project(xyz+fit,new_K)-xy,axis=-1)))
        else:fit=initial;error=None
        fitted.append(fit);errors.append(error);counts.append(int(valid.sum()))
    fitted=np.asarray(fitted);raw_fitted=fitted.copy();cropped_depth=[];portrait_depth=[];cut_start=0;unsupported_depth=0
    near_review = []
    if len(fitted)>2:
        measured,unsupported_depth=supported_depth(fitted[:,2],keypoints,errors,width,height)
        measured,cropped_depth=_crop_edge_depth(measured,keypoints,width,height)
        measured,portrait_depth=_edge_portrait_depth(measured,keypoints,camera_matrices[:,1,1],width,height)
        if scene_steady is not None:
            prior=np.maximum(.25,root[:,2]*camera_matrices[:,0,0]/old_K[:,0,0])
            measured,cut_start=_cut_start_depth(measured,keypoints,prior,width,height,scene_steady)
        fitted[:,2]=stable_depth(measured)
        if crowd is not None and not (cropped_depth or portrait_depth or cut_start):
            try:from . import previs_crowd_depth
            except ImportError:import previs_crowd_depth
            fitted[:,2],near_review = previs_crowd_depth.restore(
                fitted[:,2], raw_fitted[:,2], keypoints, camera_matrices[:,1,1], width, height, crowd)
        portrait_crop=np.zeros(len(fitted),dtype=bool)
        for start,end in portrait_depth:
            portrait_crop[start:end]=True
        # Refit screen position at the stabilized depth, rather than letting
        # a z correction drag the actor sideways in close-ups.
        for i in range(len(fitted)):
            new_K=camera_matrices[i]
            obs=keypoints[i,coco];valid=(obs[:,2]>.35)&(obs[:,0]>2)&(obs[:,0]<width-2)&(obs[:,1]>2)&(obs[:,1]<height-2)
            if portrait_crop[i]:
                # Weak joints folded against the crop can move the complete
                # rig sideways even after the facial scale is recovered.
                trusted=valid & (obs[:,2]>=.65)
                if trusted.sum()>=3:valid=trusted
            if valid.sum()<3:
                fitted[i,:2]*=fitted[i,2]/raw_fitted[i,2];continue
            xyz=landmarks[i][valid];xy=obs[valid,:2];weight=obs[valid,2]**.5
            z=fitted[i,2]
            def residual_xy(t):return ((project(xyz+np.r_[t,z],new_K)-xy)*weight[:,None]).ravel()
            fitted[i,:2]=least_squares(residual_xy,fitted[i,:2],loss='soft_l1',f_scale=12,max_nfev=25).x
        fitted[:,:2]=gaussian_filter1d(fitted[:,:2],1.2,axis=0,mode='nearest')
    for i in range(len(fitted)):
        new_K=camera_matrices[i]
        obs=keypoints[i,coco];valid=(obs[:,2]>.35)&(obs[:,0]>2)&(obs[:,0]<width-2)&(obs[:,1]>2)&(obs[:,1]<height-2)
        if valid.sum()>=3:errors[i]=float(np.median(np.linalg.norm(project(landmarks[i,valid]+fitted[i],new_K)-obs[valid,:2],axis=-1)))
    report=dict(median_error_px=errors,visible_joints=counts,pose_modified=bool(leg_repairs),leg_repairs=leg_repairs,depth_policy='observed temporal scale; screen position refit',unsupported_depth_frames=unsupported_depth,cropped_depth_ranges=cropped_depth,portrait_depth_ranges=portrait_depth,cut_start_depth_frames=cut_start,raw_depth=raw_fitted[:,2].tolist(),stable_depth=fitted[:,2].tolist())
    if near_review:
        report['crowd_foreground_depth'] = near_review
    return rotations,fitted,report


def world_from_camera(rotations,positions,world_to_camera):
    """Apply one inverse extrinsic to both bodies and cameras."""
    E=np.asarray(world_to_camera);R=E[:,:3,:3];t=E[:,:3,3]
    Q=CAMERA_TO_BLENDER
    world_R=(Q@R.transpose(0,2,1))[:,None]@rotations
    world_p=np.einsum('ij,tjk,tk->ti',Q,R.transpose(0,2,1),positions-t)
    c2w=np.tile(np.eye(4),(len(E),1,1))
    # Blender camera looks -Z, +Y up; the extrinsics are OpenCV.
    c2w[:,:3,:3]=Q@R.transpose(0,2,1)@np.diag([1.,-1.,-1.])
    c2w[:,:3,3]=-np.einsum('ij,tjk,tk->ti',Q,R.transpose(0,2,1),t)
    return world_R,world_p,c2w


def sample_rotations(times,rotations,target_times):
    from scipy.spatial.transform import Rotation,Slerp
    times=np.asarray(times);query=np.clip(target_times,times[0],times[-1])
    if len(times)==1:return np.repeat(rotations[:1],len(query),axis=0)
    if rotations.ndim==3:return Slerp(times,Rotation.from_matrix(rotations))(query).as_matrix()
    return np.stack([Slerp(times,Rotation.from_matrix(rotations[:,j]))(query).as_matrix() for j in range(rotations.shape[1])],1)


def sample_vectors(times,values,target_times):
    shape=values.shape[1:];flat=values.reshape(len(values),-1)
    return np.stack([np.interp(target_times,times,flat[:,i]) for i in range(flat.shape[1])],-1).reshape((len(target_times),)+shape)
