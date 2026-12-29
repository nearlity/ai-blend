"""Use visible source faces to frame cropped people on their original cameras."""
from pathlib import Path
import numpy as np


def _tracks(shot, folder):
    import json

    people = json.loads((folder/'people-result.json').read_text('utf-8-sig'))
    spans = []
    for actor in shot['actors']:
        ids = actor.get('source_person_ids', [])
        if len(ids) != 1 or not actor.get('raw') or actor.get('schematic'):
            continue
        if any(actor.get(k) for k in ('support','hand_supports','interaction_heads','seated_profile',
                                       'low_light_pose','occluded_faces','foreground_pass')):
            continue
        rows = [row for row in people.get('results', []) if row.get('person_id') == ids[0]
                and row.get('review_data_path')]
        if len(rows) != 1:
            continue
        path = Path(rows[0]['review_data_path'])/'projection-data.npz'
        if not path.is_file():
            continue
        with np.load(path, allow_pickle=False) as data:
            points = data['keypoints']
        if points.ndim == 3 and points.shape[1:] == (17, 3):
            spans.append((actor, rows[0]['first'], points))
    return spans


def _actor_count(shot):
    count = np.zeros(shot['end'] - shot['first'], dtype=int)
    for actor in shot['actors']:
        span = actor.get('presence', {}).get('visible_range')
        if span is None:
            with np.load(actor['data'], allow_pickle=False) as data:
                ids = data['indices']
                if not len(ids):
                    continue
                span = (int(ids[0]), int(ids[-1]) + 1)
        count[max(0, span[0]):min(len(count), span[1])] += 1
    return count


def _paired(detector, image, faces, cv2):
    raw = faces._detect(detector, image)
    lifted = faces._detect(detector, cv2.LUT(image, faces.LIFT))
    return [a for a in raw if a[-1] >= .68 and any(
        b[-1] >= .68 and np.linalg.norm(a[:2] - b[:2]) < .22*a[2]
        and .70 < a[2]/b[2] < 1.43 for b in lifted)]


def _eye_crop(detector, pixels, eyes, faces, cv2):
    center = eyes.mean(0)
    eye_axis = eyes[0] - eyes[1]
    span = np.linalg.norm(eye_axis)
    angle = np.degrees(np.arctan2(eye_axis[1], eye_axis[0]))
    scale = 30. / span
    warp = cv2.getRotationMatrix2D(tuple(center.astype(float)), angle, scale)
    warp[:, 2] += [112-center[0], 92-center[1]]
    crop = cv2.warpAffine(pixels, warp, (224, 224))
    back = cv2.invertAffineTransform(warp)
    hits = []
    for row in _paired(detector, crop, faces, cv2):
        global_row = row.copy()
        global_row[:2] = cv2.transform(np.float32([[row[:2]]]), back)[0, 0]
        global_row[2] /= scale
        hits.append(global_row)
    return hits


def _matched(faces, eyes, between, height):
    return [x for x in faces if .15*height < x[2] < .68*height
            and .16*x[2] < between < .63*x[2]
            and np.linalg.norm(x[:2] - eyes.mean(0)) < .36*x[2]]


def _track_center(before, after, center, scale, cv2):
    mask = np.zeros(before.shape, np.uint8)
    cv2.circle(mask, tuple(np.rint(center).astype(int)), max(4, round(.46*scale)), 255, -1)
    points = cv2.goodFeaturesToTrack(before, 45, .005, 2., mask=mask)
    if points is None or len(points) < 6:
        return None
    kw = dict(winSize=(17,17), maxLevel=2)
    moved, valid, _ = cv2.calcOpticalFlowPyrLK(before, after, points, None, **kw)
    if moved is None:
        return None
    back, returned, _ = cv2.calcOpticalFlowPyrLK(after, before, moved, None, **kw)
    if back is None:
        return None
    ok = (valid[:,0] > 0) & (returned[:,0] > 0) & (np.linalg.norm(points[:,0] - back[:,0],axis=1) < 1.15)
    offsets = (moved-points)[:,0][ok]
    if len(offsets)<6:
        return None
    shift = np.median(offsets,axis=0)
    agree = np.linalg.norm(offsets-shift,axis=1) < max(1.7,.055*scale)
    return center+np.median(offsets[agree],axis=0) if agree.sum()>=max(5,len(offsets)//2) else None


def _bridge(video, left, right, active, poses, first, shot_start, fps, track_fps, cancel, cv2):
    lo,hi=left[0],right[0]
    if hi-lo > .52*fps or hi-lo < 2 or (active[lo:hi+1] != 1).any():
        return []
    video.set(cv2.CAP_PROP_POS_FRAMES,shot_start+lo)
    images,eyes=[],[]
    for f in range(lo,hi+1):
        cancel()
        k = round(f*track_fps/fps)-first
        if not 0 <= k < len(poses):
            return []
        kp=poses[k]
        if kp[:3,2].min()<.32 or kp[13:,2].max()>.55:
            return []
        ok,im=video.read()
        if not ok:
            return []
        images.append(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY))
        eyes.append(kp[1:3,:2].mean(0))
    diameter = np.linspace(left[3],right[3],len(images))
    def trace(start,order):
        path=[np.asarray(start,dtype=float)]
        for a,b in zip(order,order[1:]):
            point=_track_center(images[a],images[b],path[-1],diameter[a],cv2)
            if point is None or np.linalg.norm(point-eyes[b]) > .43*diameter[b]:
                return None
            path.append(point)
        return np.asarray(path)
    seq=list(range(len(images)))
    fwd=trace(left[1:3],seq);bwd=trace(right[1:3],seq[::-1])
    if fwd is None or bwd is None:
        return []
    bwd=bwd[::-1]
    if np.any(np.linalg.norm(fwd-bwd,axis=1)>.29*diameter):
        return []
    weight=np.linspace(0,1,len(images))[:,None]
    xy=(1-weight)*fwd+weight*bwd
    return [[f,*np.round(xy[j],3).tolist(),round(diameter[j],3)] for j,f in enumerate(range(lo,hi+1)) if lo<f<hi]


def _short_tracks(shot, folder, source, fps, cancel, faces, cv2):
    """Associate visible image faces with complete detector tracks in a short, cropped take."""
    try:
        from . import previs_interaction_heads, previs_short_face, previs_source_joints, previs_repeat_exposure
    except ImportError:
        import previs_interaction_heads, previs_short_face, previs_source_joints, previs_repeat_exposure
    import json

    count = shot['end'] - shot['first']
    if (not 3 <= count < fps or count - len(set(shot.get('repeated_exposures', ()))) < 3
            or shot.get('paired_head_framing') or not faces.MODEL.is_file() or not hasattr(cv2, 'FaceDetectorYN')):
        return
    manifest = json.loads((folder/'people.json').read_text('utf-8-sig'))
    w, h = manifest['width'], manifest['height']
    if min(w,h)<2 or manifest['fps']<=0:return
    ticks = np.rint(np.arange(count)*manifest['fps']/fps).astype(int)
    if len(np.unique(ticks)) != count:
        return
    rows = []
    tracked=previs_interaction_heads._tracks(shot, folder, fps)
    for row in tracked:
        actor, k, box = row['actor'], row['k'], row['boxes']
        raw = [t for t in manifest.get('tracks',()) if t['id'] in actor['source_person_ids']]
        if (len(raw)!=1 or len(raw[0].get('runs',()))!=1
                or np.asarray(raw[0]['runs'][0].get('observed',())).dtype!=np.bool_):
            continue
        if (not row['observed'].all() or not actor.get('raw') or actor.get('raw_segments')
                or any(actor.get(key) for key in ('hand_supports', 'interaction_heads', 'seated_profile', 'confirmed_cropped_faces',
                                                  'low_light_pose', 'occluded_faces', 'foreground_pass'))):
            continue
        if (k[:, :3, 2].min() < .55 or (k[:, :3, :2] < box[:, None, :2]).any()
                or (k[:, :3, :2] > box[:, None, 2:]).any()):
            continue
        owned = previs_source_joints.observations(shot, actor, (w, h), fps)
        shoulder_span=np.linalg.norm(k[:,5,:2]-k[:,6,:2],axis=1)
        full = ((owned[:, :7, 2] >= .60).all()
                and (np.linalg.norm(owned[:,:7,:2]-k[:,:7,:2],axis=2)<.06*shoulder_span[:,None]).all() and (owned[:, 15:, 2] < .55).all()
                and (box[:, 1] < .065*h).all() and (box[:, 3] > .85*h).all()
                and (shoulder_span > .10*w).all())
        partial = ((k[:, 5:7, 2] < .5).all() and ((box[:, 0] < .025*w) | (box[:, 2] > .975*w)).all())
        if full or partial:
            rows.append((row, full))
    if not any(full for _, full in rows):
        return
    video = cv2.VideoCapture(str(source))
    try:
        rate = video.get(cv2.CAP_PROP_FPS)
        times = np.rint((shot['first']+np.arange(count))*rate/fps).astype(int)
        if (not video.isOpened() or rate <= 0 or len(np.unique(times)) != count
                or (int(video.get(cv2.CAP_PROP_FRAME_WIDTH)),int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))) != (w,h)):
            return
        detector = faces._face_detector()
        paths = [[] for row in rows]
        direct = [[] for row in rows]
        previous = None
        distinct = []
        if not video.set(cv2.CAP_PROP_POS_FRAMES,int(times[0])) and times[0]:return
        cursor = times[0]
        for i, tick in enumerate(times):
            cancel()
            while cursor < tick:
                if not video.grab():return
                cursor += 1
            ok,image = video.read()
            if not ok:return
            cursor += 1
            if len(distinct)<3 and i not in shot.get('repeated_exposures', ()):
                if all(not np.array_equal(image,prior) and not previs_repeat_exposure._compressed_hold(prior,image) for prior in distinct):
                    distinct.append(image)
            gray = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
            hits = faces._detect(detector,image) if i % max(1,round(.12*fps)) == 0 or i == count-1 else []
            claims = []
            for row, _ in rows:
                k = row['k'][i]; eyes=k[1:3,:2]; mid=eyes.mean(0); span=np.linalg.norm(eyes[0]-eyes[1])
                claims.append([j for j,face in enumerate(hits) if .16*face[2]<span<.63*face[2]
                               and np.linalg.norm(face[:2]-mid)<.40*face[2]])
            for j,(row, _) in enumerate(rows):
                path = paths[j]; matches=claims[j]
                if len(matches)>1 or (matches and any(matches[0] in other for k,other in enumerate(claims) if k!=j)):
                    return
                if matches:
                    face = hits[matches[0]][:4]
                    direct[j].append(i)
                elif path and i-direct[j][-1] <= .25*fps:
                    face = previs_short_face._follow(previous,gray,path[-1])
                    back = None if face is None else previs_short_face._follow(gray,previous,face)
                    if back is None or np.linalg.norm(back[:2]-path[-1][:2])>.12*path[-1][2]:return
                else:
                    return
                if (np.linalg.norm(face[:2]-row['k'][i,1:3,:2].mean(0))>.45*face[2]
                        or (path and np.linalg.norm(face[:2]-path[-1][:2])>.42*face[2])):
                    return
                for rival in tracked:
                    if rival is row or not rival['observed'][i]:continue
                    witness=rival['k'][i,:3]
                    if (witness[:,2].min()>=.55 and np.linalg.norm(witness[1:,:2].mean(0)-face[:2])<.40*face[2]):
                        return
                path.append(face)
            previous = gray
    except (cv2.error, OSError):
        return
    finally:
        video.release()
    if len(distinct)<3:return
    for (row, full),path,detected in zip(rows,paths,direct):
        xy=np.asarray(path)[:,:2]; k=row['k']
        actor=row['actor']
        actor['short_face_alignment'] = dict(face=xy.round(3).tolist(), direct=detected,
                shoulders=k[:,5:7,:2].round(3).tolist() if full else [],
                width=(2.45*np.linalg.norm(k[:,1,:2]-k[:,2,:2],axis=1)).round(3).tolist(),
                source_person_id=actor['source_person_ids'][0], source_ticks=ticks.tolist())



def refine(shot, folder, source, fps, cancel):
    import cv2
    try:
        from . import people_low_light,previs_dim_faces
    except ImportError:
        import people_low_light,previs_dim_faces

    for actor in shot.get('actors',()):
        actor.pop('short_face_alignment',None)
    if not (folder/'people-result.json').is_file() or not (folder/'people.json').is_file():
        return
    if 3 <= shot['end'] - shot['first'] < fps:
        try:
            _short_tracks(shot,folder,source,fps,cancel,previs_dim_faces,cv2)
        except (KeyError, TypeError, ValueError, OSError, IndexError, EOFError):
            pass
    prepared = cv2.VideoCapture(str(folder/'input.mp4'))
    try:
        n = int(prepared.get(cv2.CAP_PROP_FRAME_COUNT))
        track_fps = prepared.get(cv2.CAP_PROP_FPS)
        if n < 4 or people_low_light.exposure(prepared,n) is None:
            return
    finally:
        prepared.release()
    spans = _tracks(shot, folder)
    if not spans or track_fps <= 0:
        return
    video = cv2.VideoCapture(str(source))
    try:
        width = video.get(cv2.CAP_PROP_FRAME_WIDTH)
        height = video.get(cv2.CAP_PROP_FRAME_HEIGHT)
        if min(width, height) <= 0:
            return
        active = _actor_count(shot)
        detector = None
        step = max(2, round(fps / 12))
        cache = {}
        for actor, first, poses in spans:
            observed=[]
            start=max(0,int(np.ceil(first*fps/track_fps)))
            end=min(shot['end']-shot['first'],int((first+len(poses))*fps/track_fps))
            for f in range(start, end, step):
                cancel()
                idx = round(f*track_fps/fps)-first
                if not 0 <= idx < len(poses) or active[f] != 1:
                    continue
                kp = poses[idx]
                eyes = kp[1:3,:2];between=np.linalg.norm(eyes[1]-eyes[0])
                if kp[:3,2].min() < .48 or between < .052*height or kp[13:,2].max() > .55:
                    continue
                if f not in cache:
                    video.set(cv2.CAP_PROP_POS_FRAMES,shot['first']+f)
                    ok,pixels=video.read()
                    if not ok:
                        return
                    if detector is None:
                        detector=previs_dim_faces._face_detector()
                    cache[f] = _paired(detector, pixels, previs_dim_faces, cv2)
                candidates = _matched(cache[f], eyes, between, height)
                if not candidates:
                    video.set(cv2.CAP_PROP_POS_FRAMES, shot['first'] + f)
                    ok,pixels=video.read()
                    if not ok:
                        return
                    cropped = _eye_crop(detector, pixels, eyes, previs_dim_faces, cv2)
                    candidates = _matched(cropped, eyes, between, height)
                if len(candidates)!=1:
                    continue
                face=candidates[0]
                rivals=[]
                for other,base,points in spans:
                    if other is actor:continue
                    j=round(f*track_fps/fps)-base
                    if 0<=j<len(points) and (points[j,:3,2]>.38).sum()>=2:
                        rivals.append(np.linalg.norm(np.median(points[j,:3,:2],axis=0)-face[:2]))
                if any(dist < .70*face[2] for dist in rivals):
                    continue
                observed.append([int(f), *np.round(face[:3],3).tolist()])
            groups=[]
            for row in observed:
                if (not groups or row[0]-groups[-1][-1][0] > .16*fps
                        or np.any(active[groups[-1][-1][0]:row[0]+1] != 1)):
                    groups.append([])
                groups[-1].append(row)
            accepted=[g for g in groups if len(g)>=3 and g[-1][0]-g[0][0]>=.17*fps]
            if accepted:
                direct_groups = accepted
                accepted = [direct_groups[0][:]]
                flow_frames = []
                for group in direct_groups[1:]:
                    extra = _bridge(video, accepted[-1][-1], group[0], active, poses, first,
                                    shot['first'], fps, track_fps, cancel, cv2)
                    if extra:
                        flow_frames.extend(row[0] for row in extra)
                        accepted[-1].extend(extra + group)
                    else:
                        accepted.append(group[:])
                actor['confirmed_cropped_faces']=accepted
                actor['cropped_face_direct_frames']=[row[0] for group in direct_groups for row in group]
                actor['cropped_face_flow_frames']=flow_frames
                limits = []
                for group in accepted:
                    left,right = group[0][0],group[-1][0]
                    for _ in range(max(3, round(.40 * fps))):
                        if left > 0 and active[left-1] == 1:
                            left -= 1
                        if right+1 < len(active) and active[right+1] == 1:
                            right += 1
                    limits.append((left,right))
                actor['confirmed_cropped_face_limits']=limits
    finally:
        video.release()


def fit(rig,actor,indices,rotations,roots,cameras,ks):
    from .previs_closeup import head_camera_points

    vertices=head_camera_points(rig,rotations,roots,cameras)
    if vertices is None:
        return roots
    zs=-vertices[:,:,2]
    if np.min(zs)<=.05:
        return roots
    px=ks[:,None,0,0]*vertices[:,:,0]/zs+ks[:,None,0,2]
    py=ks[:,None,1,2]-ks[:,None,1,1]*vertices[:,:,1]/zs
    center=np.column_stack(((px.min(1)+px.max(1))*.5,(py.min(1)+py.max(1))*.5))
    shift = np.zeros_like(roots)
    weights = np.zeros(len(indices))
    for group, bounds in zip(actor['confirmed_cropped_faces'], actor['confirmed_cropped_face_limits']):
        arr=np.asarray(group)
        ff=arr[:,0];target=np.column_stack([np.interp(indices,ff,arr[:,i]) for i in (1,2)])
        size=np.interp(indices,ff,arr[:,3]);target[:,1]-=.075*size
        # Smooth detector scale/crop variation on this continuous, verified
        # face track only. The source pose and the other actors remain intact.
        radius = max(1, min(3, round(np.median(np.diff(ff)))))
        window = np.hanning(2*radius+3)[1:-1]
        window /= window.sum()
        target = np.column_stack([np.convolve(np.pad(col,(radius,radius),mode='edge'),window,mode='valid')
                                  for col in target.T])
        in_range=(indices>=ff[0]) & (indices<=ff[-1])
        delta=target-center
        if not in_range.any() or np.median(delta[in_range,1]) < .32*np.median(size[in_range]):
            continue
        # Preserve the observed subject's depth, apparent size, rotation and camera.
        # Ease to zero just outside the first and last native observations.
        left = max(1, ff[0] - bounds[0])
        right = max(1, bounds[1] - ff[-1])
        ease = np.clip(np.minimum((indices-bounds[0])/left, (bounds[1]-indices)/right), 0., 1.)
        ease[in_range] = 1.
        ease = ease**2 * (3 - 2 * ease)
        # Continue the last measured screen correction relative to the body's
        # original motion when the face is briefly unmeasurable.
        selected = np.flatnonzero(in_range)
        delta[indices < ff[0]] = delta[selected[0]]
        delta[indices > ff[-1]] = delta[selected[-1]]
        local=np.zeros_like(roots)
        local[:,0]=delta[:,0]*np.median(zs,axis=1)/ks[:,0,0]
        local[:,1]=-delta[:,1]*np.median(zs,axis=1)/ks[:,1,1]
        update = ease > weights
        shift[update] = np.einsum('tij,tj->ti',cameras[update,:3,:3],local[update])*ease[update,None]
        weights[update] = ease[update]
    return roots + shift



def _adds_world_jump(roots, fitted, face, width, physical_width):
    """Reject a new one-exposure world-space excursion without corresponding image motion."""
    added = np.diff(fitted - roots, axis=0)
    lengths = np.linalg.norm(added, axis=1)
    reversal = (added[:-1]*added[1:]).sum(1) < -.5*lengths[:-1]*lengths[1:]
    excursion = np.minimum(lengths[:-1],lengths[1:]) > .5*physical_width
    def curvature(values):
        return np.linalg.norm(values[1:-1] - .5*(values[:-2]+values[2:]), axis=1)
    return np.any(reversal & excursion & (curvature(fitted) > curvature(roots)+.5*physical_width)
                  & (curvature(face) < .25*width[1:-1]))


def fit_short(rig, actor, indices, rotations, roots, cameras, ks):
    """Fit a complete short rig to its own observed face and, where available, shoulder line."""
    from . import base_bodies, previs_portrait_framing
    from .previs_close_face_scale import _joint_offset, _pixels
    from mathutils import Matrix

    record = actor['short_face_alignment']
    face = np.asarray(record['face']);width = np.asarray(record['width'])
    if (list(actor.get('source_person_ids', ())) != [record['source_person_id']]
            or not np.array_equal(indices,np.arange(len(face))) or len(face)<3):
        return rotations, roots
    rest=np.array([rig.data.bones[n].head_local[:] for n in base_bodies.NAMES])@base_bodies.MODEL_TO_BODY
    center=np.asarray(rig['octap_previs_head_center'])@base_bodies.MODEL_TO_BODY
    def head(rot):
        return roots+previs_portrait_framing._head_offset(rot,rest,center)
    before=head(rotations)
    depth=-np.einsum('ij,ij->i',before-cameras[:,:3,3],cameras[:,:3,2])
    if np.min(depth)<=.1:return rotations,roots
    model_width=rig['octap_previs_head_width']*ks[:,0,0]/depth
    old_face=_pixels(before,cameras,ks)
    if not (face[:,1]-old_face[:,1]>.25*model_width).all():return rotations,roots
    shoulders=np.asarray(record['shoulders'])
    if not len(shoulders):
        if not ((model_width>.5*width)&(model_width<.85*width)).all():return rotations,roots
        fitted=previs_portrait_framing.frame_roots(rotations,rest,center,rig['octap_previs_head_width'],
                                                  np.column_stack((face,width)),cameras,ks)
        return rotations,(roots if _adds_world_jump(roots,fitted,face,width,rig['octap_previs_head_width']) else fitted)
    if not (old_face[:,1]<.5*model_width).all():return rotations,roots
    def joints(rot,xyz):
        return np.stack([_pixels(xyz+_joint_offset(rot,rest,j),cameras,ks) for j in (16,17)],axis=1)
    model=joints(rotations,roots)
    A=model[:,0]-model[:,1];B=shoulders[:,0]-shoulders[:,1]
    span=np.linalg.norm(B,axis=1);ratio=np.linalg.norm(A,axis=1)/np.maximum(1.,span)
    angle=np.arctan2(A[:,1]*B[:,0]-A[:,0]*B[:,1], (A*B).sum(axis=1))
    if (not ((ratio>.75)&(ratio<1.25)).all() or np.max(abs(angle))>np.radians(20.)
            or np.max(abs(np.diff(angle)))>np.radians(12.)):
        return rotations,roots
    turns=np.stack([np.asarray(Matrix.Rotation(v,3,'Z')) for v in angle])
    axis=cameras[:,:3,:3];rot=(axis@turns@axis.transpose(0,2,1))[:,None]@rotations
    # A measured shoulder tilt does not measure the independent orientation of the head.
    rot[:,15]=rotations[:,15]
    h=head(rot);z=-np.einsum('ij,ij->i',h-cameras[:,:3,3],axis[:,:,2])
    xy=(face-_pixels(h,cameras,ks))*z[:,None]/ks[:,[0,1],[0,1]]*[1.,-1.]
    fitted=roots+np.einsum('tij,tj->ti',axis[:,:,:2],xy)
    error=np.linalg.norm(joints(rot,fitted)-shoulders,axis=2)
    before_error=np.linalg.norm(model-shoulders,axis=2)
    if ((error>.22*span[:,None]).any() or not (error.mean(1)<before_error.mean(1)).all()
            or _adds_world_jump(roots,fitted,face,width,rig['octap_previs_head_width'])):
        return rotations,roots
    return rot,fitted

