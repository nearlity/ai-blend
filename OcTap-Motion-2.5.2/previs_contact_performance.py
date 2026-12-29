"""Validate stationary camera and torso placement for source-tracked contacts."""
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

try:
    from . import people_contact_groups, previs_geometry, previs_stance_support, previs_support
except ImportError:
    import people_contact_groups
    import previs_geometry
    import previs_stance_support
    import previs_support


_TORSO_SOURCE = (5,6,11,12)
_TORSO_JOINTS = (16,17,1,2)
_TORSO_ROTATION = (0,3,6,9)
_PROBE = (0,*_TORSO_SOURCE)
_PROBE_JOINTS = (15,*_TORSO_JOINTS)


_source_clock = people_contact_groups.source_clock


def _poses(manifest,group,observations,count,fps):
    provided = {str(key):np.asarray(value) for key,value in observations.get('poses',{}).items()}
    adopted_visibility = {str(key):np.asarray(value) for key,value in observations.get('visibility',{}).items()}
    tracks = {str(row['id']):row for row in manifest.get('tracks',())}
    identities = [str(i) for i in group.get('tracks',group['members'])]
    from_clock = _source_clock(manifest,count,fps)
    detector_size = np.asarray([manifest['width'],manifest['height']],float)
    source_size = np.asarray([observations.get('width',manifest['width']),
                              observations.get('height',manifest['height'])],float)
    scale = source_size/np.maximum(1.,detector_size)
    compatible = abs(scale[0]-scale[1])*min(detector_size)<=2*max(scale)
    rows = int(manifest.get('frames',0))
    native = from_clock >= 0
    boxes = {who:people_contact_groups._track_arrays(tracks[who],rows)
             for who in identities if who in tracks}
    result = []
    for who in identities:
        if who in provided and provided[who].shape == (count,17,3):
            pose = provided[who].astype(float,copy=True)
            visibility = adopted_visibility.get(who)
            if visibility is not None and visibility.shape == pose.shape[:2]:
                pose[...,2] = np.where(visibility==1,pose[...,2],0.)
            result.append(pose)
            continue
        pose = np.zeros((count,17,3))
        sidecar = tracks.get(who,{}).get('pose_observations')
        if not sidecar or not native.any() or not compatible:
            result.append(pose)
            continue
        try:
            with np.load(Path(sidecar),allow_pickle=False) as z:
                raw = z['keypoints'].copy()
            if raw.shape != (rows,17,3):
                raise ValueError('pose dimensions do not match track clock')
            own,observed = boxes[who]
            rivals = [box for ident,(box,_) in boxes.items() if ident!=who]
            # Before a checked per-person visibility channel, an overlapping
            # crop must supply joints outside every competing actor box.
            contested = np.flatnonzero(observed & np.logical_or.reduce(
                [people_contact_groups._overlap(own,other)>.20 for other in rivals])) if rivals else []
            state = people_contact_groups.visibility(raw,own,True,contested,rivals)
            raw[...,2] = np.where(observed[:,None] & (state==1),raw[...,2],0.)
            pose[native] = raw[from_clock[native]]
            pose[...,:2] *= scale
            visibility = adopted_visibility.get(who)
            if visibility is not None and visibility.shape == pose.shape[:2]:
                pose[...,2] = np.where(visibility==1,pose[...,2],0.)
        except (OSError,ValueError,KeyError,TypeError):
            pass
        result.append(pose)
    return np.stack(result,axis=1)


def _observed(points,size):
    return (np.isfinite(points).all(-1)&(points[...,2]>=.55)&(points[...,:2]>1).all(-1)
            &(points[...,:2]<size-1).all(-1))


def _runs(mask):
    return np.flatnonzero(np.diff(np.r_[False,mask,False])).reshape(-1,2)


def _motion_has_steps(joints,rotations,fps):
    if len(joints)<round(fps):
        return False
    hips = joints[:,0]
    relative = joints[:,[7,8]]-hips[:,None]
    local = np.einsum('fji,fkj->fki',rotations[:,0],relative)
    front = previs_geometry.MODEL_TO_BODY.T @ np.array([0.,-1.,0.])
    stride = gaussian_filter1d((local[:,0]-local[:,1])@front,max(1.,fps*.08),mode='nearest')
    signs = []
    for sign in (-1,1):
        sections = _runs(sign*stride>.095)
        signs.extend((a,sign) for a,b in sections if b-a>=max(2,round(fps*.13)))
    phases = [sign for _,sign in sorted(signs)]
    # Static depth drift and an isolated detector flip do not qualify as gait.
    return sum(a!=b for a,b in zip(phases,phases[1:]))>=2


def _standing(points,verified,indices,joints,rotations,fps,observations):
    n,actors = verified.shape[:2]
    temporal = [item for item in observations.get('temporal',())
                if type(item.get('frame')) is int
                and indices[0]<=item['frame']-1-observations.get('shot_first',0)<=indices[-1]]
    sitting_or_standing = [item for item in temporal
                           if len(item.get('people',()))==actors
                           and all(p.get('posture') in {'standing','sitting'} for p in item['people'])]
    no_gait = [not _motion_has_steps(joints[:,j],rotations[:,j],fps) for j in range(actors)]
    support = []
    for j in range(actors):
        both_ankles = verified[:,j,15:17].all(1)
        usable = max(_runs(both_ankles),key=lambda run:run[1]-run[0],default=(0,0))
        start,end = usable
        samples = int(both_ankles.sum())
        mode = 'insufficient_foot_evidence'
        okay = False
        if samples >= max(4,round(fps*.5)):
            video = observations.get('video')
            if video and end-start >= .5*fps:
                ticks = np.arange(start,end,max(1,round(fps/12)))
                if previs_stance_support._planted_motion(video,indices[ticks],points[ticks,j,15:17],lambda:None):
                    mode = 'visible_feet_stationary_against_background'
                    okay = True
                else:
                    mode = 'source_feet_move_against_background'
        elif samples < .2*n and len(sitting_or_standing)>=2 and len(sitting_or_standing)==len(temporal):
            # Scope the sparse semantic support to the part bracketed by its
            # observations. The caller can then keep the legacy lead and tail.
            frames = [row['frame']-1-observations.get('shot_first',0) for row in sitting_or_standing]
            if frames[0]-indices[0]<=1.25*fps and indices[-1]-frames[-1]<=1.25*fps:
                mode = 'cropped_feet_contact_span_and_semantic_posture'
                okay = True
        if not no_gait[j]:
            mode,okay = 'alternating_gait_in_pose',False
        support.append(dict(mode=mode,supported=okay,visible_standing_ankle_exposures=samples))
    return support


def _projection(points,rotation,intrinsic,center):
    local = (points-center) @ rotation
    depth = -local[:,2]
    divisor = np.maximum(.05,depth)
    return np.column_stack((intrinsic[0,2]+intrinsic[0,0]*local[:,0]/divisor,
                            intrinsic[1,2]-intrinsic[1,1]*local[:,1]/divisor)),depth


def _median_rotation(matrices,samples,fps):
    observed = Rotation.from_matrix(matrices[samples])
    initial = observed.mean()
    deviations = (observed*initial.inv()).magnitude()
    median = np.median(deviations)
    spread = np.median(np.abs(deviations-median))
    core = deviations <= median+max(np.deg2rad(5.),2.5*spread)
    prefix = observed[core].mean()
    vectors = (Rotation.from_matrix(matrices)*prefix.inv()).as_rotvec()
    magnitude = np.linalg.norm(vectors,axis=1)
    # The slow component describes torso sway, bounded independently of
    # errors in a single detector orientation during close occlusion.
    vectors *= np.minimum(1.,np.deg2rad(12.)/np.maximum(.01,magnitude))[:,None]
    slow = gaussian_filter1d(vectors,max(1.,.35*fps),axis=0,mode='nearest')
    return (Rotation.from_rotvec(slow)*prefix).as_matrix()


def _envelope(count,first,end,fps):
    n = end-first
    fade = max(1,int(np.ceil(.25*fps)))
    ticks = np.arange(n)
    weight = np.ones(n)
    if first:
        weight = np.minimum(weight,(ticks+1)/fade)
    if end<count:
        weight = np.minimum(weight,(n-ticks)/fade)
    return weight*weight*(3.-2.*weight)


def _plan(roots,rotations,rest,shared,fps,weight):
    midpoint = roots.mean(1)
    first = np.flatnonzero(shared)[0]
    reference = np.median(midpoint[first:first+max(1,round(.5*fps))],axis=0)
    relative = roots-midpoint[:,None]
    stable = np.median(relative[shared],axis=0)
    swing = gaussian_filter1d(np.clip(relative-stable,-.035,.035),max(1.,.40*fps),axis=0,mode='nearest')
    fixed = reference+stable[None]+swing-swing.mean(1,keepdims=True)
    targets = roots+(fixed-roots)*weight[:,None,None]
    result = rotations.copy()
    for j in range(len(rest)):
        for bone in _TORSO_ROTATION:
            before = Rotation.from_matrix(rotations[:,j,bone])
            after = Rotation.from_matrix(_median_rotation(rotations[:,j,bone],shared,fps))
            delta = (after*before.inv()).as_rotvec()*weight[:,None]
            result[:,j,bone] = (Rotation.from_rotvec(delta)*before).as_matrix()
    joints = np.stack([previs_support.joint_positions(result[:,i],targets[:,i],body)
                       for i,body in enumerate(rest)],axis=1)
    return targets,result,joints


def _solve_camera(cameras,intrinsics,targets,pixels,visible,learn,fps,weight):
    centers = cameras[:,:3,3]
    offsets = np.zeros_like(centers)
    measured = []
    for i in np.flatnonzero(learn):
        spatial = targets[i][visible[i]]
        expected = pixels[i][visible[i]]
        def residual(position):
            uv,depth = _projection(spatial,cameras[i,:3,:3],intrinsics[i],position)
            return np.r_[(uv-expected).ravel(),np.maximum(0.,.12-depth)*100.,
                         (position-centers[i])*2.]
        solved = least_squares(residual,centers[i],loss='soft_l1',f_scale=10,max_nfev=45)
        if solved.success and np.isfinite(solved.x).all():
            _,depth = _projection(spatial,cameras[i,:3,:3],intrinsics[i],solved.x)
            if np.min(depth)>.12:
                offsets[i] = solved.x-centers[i]
                measured.append(i)
    if len(measured)<3:
        return None,measured
    ticks = np.arange(len(cameras))
    distance = np.min(np.abs(ticks[:,None]-np.asarray(measured)),axis=1)
    if distance.max()>.25*fps:
        return None,measured
    for k in range(3):
        offsets[:,k] = np.interp(ticks,measured,offsets[measured,k])
    offsets = gaussian_filter1d(offsets,max(.5,.18*fps/2.355),axis=0,mode='nearest')
    return centers+offsets*weight[:,None],measured


def _errors(cameras,intrinsics,centers,joints,points,seen,held):
    errors = []
    for j in range(joints.shape[1]):
        values = []
        for i in np.flatnonzero(held):
            use = seen[i,j]
            if not use.any():
                continue
            pixels,depth = _projection(joints[i,j,use],cameras[i,:3,:3],intrinsics[i],centers[i])
            if np.min(depth)<=.12:
                return None
            values.extend(np.linalg.norm(pixels-points[i,j,use],axis=1))
        if not values:
            return None
        errors.append(dict(median_px=float(np.median(values)),p90_px=float(np.percentile(values,90)),samples=len(values)))
    return errors


def _contact_metrics(roots,identities,group,first,end):
    centroid = roots.mean(1)
    path = float(np.linalg.norm(np.diff(centroid,axis=0),axis=1).sum())
    members = [str(member) for member in group['members']]
    positions = dict(zip(identities,range(len(identities))))
    edges = []
    for edge in group.get('edges',()):
        a,b = [str(member) for member in edge['members']]
        if a not in members or b not in members:
            continue
        x,y = positions[identities[members.index(a)]],positions[identities[members.index(b)]]
        dist = np.linalg.norm(roots[:,x]-roots[:,y],axis=1)
        for lo,hi in edge.get('ranges',[(first,end)]):
            left,right = max(lo,first)-first,min(hi,end)-first
            if 0<=left<right<=len(roots):
                edges.append(dict(members=[a,b],range=[first+left,first+right],pelvis_distance_std_m=float(np.std(dist[left:right]))))
    return dict(midpoint_path_m=path,edges=edges)


def _span(world,cameras,intrinsics,poses,group,indices,identities,frames,fps,bodies,observations,size):
    first,end = int(frames[0]),int(frames[-1]+1)
    row = dict(range=[first,end],adopted=False)
    tracks = [world[ix] for ix in indices]
    lookup = [np.searchsorted(track['indices'],frames) for track in tracks]
    if any(len(track['indices'])==0 or ix[-1]>=len(track['indices'])
           or not np.array_equal(np.asarray(track['indices'])[ix],frames)
           for track,ix in zip(tracks,lookup)):
        return None,dict(row,reason='actors_not_present_throughout_contact')
    roots = np.stack([p['root_positions'][ix] for p,ix in zip(tracks,lookup)],axis=1)
    rotations = np.stack([p['world_rotations'][ix] for p,ix in zip(tracks,lookup)],axis=1)
    rest = [bodies['joints'][track['kind']] @ previs_geometry.MODEL_TO_BODY for track in tracks]
    joints = np.stack([previs_support.joint_positions(rotations[:,i],roots[:,i],body)
                       for i,body in enumerate(rest)],axis=1)
    points = poses[frames]
    observed = _observed(points,size)
    torso = observed[:,:,_TORSO_SOURCE]
    shared = (torso[:,:,:2].any(2)&torso[:,:,2:].any(2)).all(1)
    held = shared&(frames%3==1)
    learn = shared&~held
    row.update(shared_torso_exposures=int(shared.sum()),holdout_exposures=int(held.sum()),
               observed_torso_points=torso.sum(axis=(0,2)).astype(int).tolist())
    support = _standing(points,observed,frames,joints,rotations,fps,observations)
    row['standing_support'] = support
    if np.sum(learn)<max(3,round(.30*fps)) or np.sum(held)<max(3,round(.12*fps)):
        return None,dict(row,reason='insufficient_shared_shoulder_hip_evidence')
    if not all(item['supported'] for item in support):
        return None,dict(row,reason='stationary_support_not_proven')
    camera = cameras[frames]
    lens = intrinsics[frames]
    weight = _envelope(len(cameras),first,end,fps)
    positions,rotation,candidate = _plan(roots,rotations,rest,shared,fps,weight)
    centers,fitted = _solve_camera(camera,lens,candidate[:,:,_TORSO_JOINTS],points[:,:,_TORSO_SOURCE,:2],
                                   torso,learn,fps,weight)
    row['fitted_exposures'] = len(fitted)
    if centers is None:
        return None,dict(row,reason='camera_pose_witness_gaps')
    base = _errors(camera,lens,camera[:,:3,3],joints[:,:,_PROBE_JOINTS],points[:,:,_PROBE,:2],
                   observed[:,:,_PROBE],held)
    trial = _errors(camera,lens,centers,candidate[:,:,_PROBE_JOINTS],points[:,:,_PROBE,:2],
                    observed[:,:,_PROBE],held)
    row['original_holdout'],row['candidate_holdout'] = base,trial
    if base is None or trial is None or any(candidate['median_px']>old['median_px']+.01*size[1]
            or candidate['p90_px']>old['p90_px']+.015*size[1] for old,candidate in zip(base,trial)):
        return None,dict(row,reason='held_out_projection_regressed')
    offsets = centers-camera[:,:3,3]
    boundary = np.vstack((np.zeros((int(first>0),3)),offsets,np.zeros((int(end<len(cameras)),3))))
    row['maximum_camera_correction_step_m'] = float(np.linalg.norm(np.diff(boundary,axis=0),axis=1).max())
    row['contact_before'] = _contact_metrics(roots,identities,group,first,end)
    row['contact_candidate'] = _contact_metrics(positions,identities,group,first,end)
    if row['maximum_camera_correction_step_m']>.30:
        return None,dict(row,reason='camera_transition_jump')
    result = row['contact_candidate']
    if result['midpoint_path_m']>=.50 or any(edge['pelvis_distance_std_m']>=.05 for edge in result['edges']):
        return None,dict(row,reason='contact_group_motion_exceeds_limits')
    row['adopted'] = True
    return (centers,positions,rotation,lookup),row


def solve(world,cameras,intrinsics,bodies,fps,manifest,groups,observations=None):
    """Return a candidate shot without mutating arrays on automatic fallback."""
    observations = observations or {}
    if not groups:
        return cameras,world,groups,dict(groups=[],adopted=0)
    n = len(cameras)
    lens = np.broadcast_to(intrinsics,(n,3,3))
    size = np.array([observations.get('width',manifest['width']),observations.get('height',manifest['height'])])
    output = np.asarray(cameras).copy()
    result = [dict(row) for row in world]
    lookup = {}
    for i,row in enumerate(world):
        lookup.setdefault(str(row['person_id']),[]).append(i)
    accepted = np.zeros(n,bool)
    report,output_groups = [],[]
    for group in groups:
        ranges = []
        configured = dict(group,adopted_ranges=ranges,camera_ranges=[])
        output_groups.append(configured)
        ident = [str(track) for track in group.get('tracks',group['members'])]
        feature = dict(id=group['id'],members=group['members'],ranges=[])
        report.append(feature)
        if len(ident)<2 or len(set(ident))!=len(ident) or any(len(lookup.get(who,()))!=1 for who in ident):
            feature['reason'] = 'missing_distinct_world_tracks'
            continue
        slots = [lookup[who][0] for who in ident]
        poses = _poses(manifest,group,observations,n,fps)
        intervals = group.get('contact_ranges') or ([group['hold_range']] if group.get('hold_range') else ())
        for first,end in intervals:
            if not (0<=first<end<=n) or end-first<max(5,round(.5*fps)):
                feature['ranges'].append(dict(range=[first,end],adopted=False,reason='invalid_contact_span'))
                continue
            frames = np.arange(first,end)
            if accepted[frames].any():
                feature['ranges'].append(dict(range=[first,end],adopted=False,reason='camera_owned_by_another_group'))
                continue
            change,checks = _span(result,output,lens,poses,group,slots,ident,frames,fps,bodies,observations,size)
            feature['ranges'].append(checks)
            if change is None:
                continue
            centers,roots,rotations,samples = change
            delta = centers-output[frames,:3,3]
            output[frames,:3,3] = centers
            for i,row in enumerate(result):
                if i in slots:
                    j = slots.index(i)
                    row['root_positions'] = row['root_positions'].copy()
                    row['world_rotations'] = row['world_rotations'].copy()
                    row['root_positions'][samples[j]] = roots[:,j]
                    row['world_rotations'][samples[j]] = rotations[:,j]
                else:
                    ix = np.asarray(row['indices'])
                    active = np.flatnonzero((first<=ix)&(ix<end))
                    if len(active):
                        row['root_positions'] = row['root_positions'].copy()
                        row['root_positions'][active] += delta[ix[active]-first]
            accepted[frames] = True
            ranges.append([first,end])
            configured['camera_ranges'].append([first,end])
    if not accepted.any():
        return cameras,world,output_groups,dict(groups=report,adopted=0)
    return output,result,output_groups,dict(groups=report,adopted=int(accepted.sum()))

