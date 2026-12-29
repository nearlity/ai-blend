"""Validate a reviewer's face region against source pixels in a bounded shot retake."""
import math
from functools import lru_cache
from pathlib import Path


def normalize(hints, shot, fps):
    """Convert inclusive Blender frame numbers to local seconds for the 30 Hz worker."""
    if not isinstance(hints, list) or not 1 <= len(hints) <= 4:
        raise ValueError('每次重算可指定 1 到 4 个人脸区域')
    output = []
    for item in hints:
        if (not isinstance(item, dict) or set(item)-{'frame','first','last','face_box','roll_degrees','source_track'}
                or not {'frame','first','last','face_box'} <= set(item)):
            raise ValueError('人物提示需要种子帧、首尾帧和归一化脸框')
        seed, first, last = (item[k] for k in ('frame', 'first', 'last'))
        if (any(type(n) is not int for n in (seed, first, last))
                or not shot['first'] < first <= seed <= last <= shot['end']
                or last - first > 30 * fps):
            raise ValueError('人物提示须在同一镜头的 30 秒内')
        box = item['face_box']
        if (not isinstance(box, list) or len(box) != 4
                or any(type(x) not in (float, int) or not math.isfinite(x) or not 0 <= x <= 1 for x in box)
                or box[2] <= box[0] or box[3] <= box[1]):
            raise ValueError('脸框需使用从左上角开始的 0 至 1 坐标')
        angle=item.get('roll_degrees',0)
        if type(angle) not in (int,float) or not math.isfinite(angle) or abs(angle)>180:
            raise ValueError('脸部倾角应在负 180 至 180 度之间')
        review=dict(face_box=[float(x) for x in box],roll_degrees=angle,source_fps=fps,
                    times=[(n - 1 - shot['first']) / fps for n in (seed, first, last)])
        if 'source_track' in item:
            ident=item['source_track']
            if type(ident) is not int or not 1<=ident<=10000:raise ValueError('原人物轨迹编号无效')
            review['source_track']=ident
        output.append(review)
    return output


def _measure(frame, box, pose):
    """Require the eyes and nose to agree under independently sized body crops."""
    import numpy as np
    h, w = frame.shape[:2]
    x, y, right, bottom = box
    bw, bh = right-x, bottom-y
    cx = (x+right)/2
    crops = [[cx-a*bw,y-t*bh,cx+a*bw,y+b*bh]
             for a,t,b in ((.95,.20,1.70),(1.50,.38,3.25),(2.00,.50,5.00))]
    points, scores = pose(frame, bboxes=crops)
    candidates = []
    for xy, score in zip(points, scores):
        face = xy[:3]
        conf = score[:3]
        span = np.linalg.norm(face[1]-face[2])
        eye = face[1:].mean(axis=0)
        if (conf.min() < .36 or span < max(4, .10*bw) or span > .69*bw
                or face[1,0]-face[2,0] < .57*span
                or not -.27*span < face[0,1]-eye[1] < 1.55*span
                or np.linalg.norm(face[0]-eye) > 1.67*span
                or np.any(face < np.maximum([x-.09*bw, y-.09*bh], [1., 1.]))
                or np.any(face > np.minimum([right+.09*bw, bottom+.09*bh], [w-1., h-1.]))):
            continue
        candidates.append((face.copy(), xy, score))
    pairs = [(min(a[2][:3].mean(), b[2][:3].mean()),a,b) for i,a in enumerate(candidates)
             for b in candidates[i+1:] if np.linalg.norm(a[0]-b[0],axis=1).max() < max(3.5,.17*bw)]
    if not pairs:
        return None
    quality, a, b = max(pairs, key=lambda record:record[0])
    if quality < .43:
        return None
    pts = np.zeros((17,3),np.float32)
    inside = np.all((a[1] >= [1,1]) & (a[1] < [w-1,h-1]),axis=1)
    matched = np.linalg.norm(a[1]-b[1],axis=1) < max(.18*bw,3.5)
    good = inside[:5] & matched[:5] & (np.minimum(a[2],b[2])[:5] >= .33)
    pts[:5,:2] = (a[1][:5]+b[1][:5])/2
    pts[:5,2] = np.where(good,np.minimum(a[2],b[2])[:5],0)
    return pts, float(quality)


def _motion(before, after, box):
    import cv2
    import numpy as np
    mask = np.zeros_like(before)
    h,w = before.shape
    x,y,r,b = np.rint(box).astype(int)
    mask[max(0,y):min(b,h),max(0,x):min(r,w)] = 255
    pts = cv2.goodFeaturesToTrack(before,40,.015,3,mask=mask)
    if pts is None or len(pts)<4:
        return np.zeros(2), False
    nxt,good,_ = cv2.calcOpticalFlowPyrLK(before,after,pts,None)
    if nxt is None:
        return np.zeros(2), False
    prv,back,_ = cv2.calcOpticalFlowPyrLK(after,before,nxt,None)
    if prv is None:
        return np.zeros(2), False
    valid = good.ravel().astype(bool) & back.ravel().astype(bool) & (np.linalg.norm(prv-pts,axis=2).ravel()<1.9)
    if valid.sum()<4:
        return np.zeros(2), False
    offsets=(nxt-pts)[valid,0]
    delta=np.median(offsets,axis=0)
    return delta, bool(np.median(np.linalg.norm(offsets-delta,axis=1)) < max(2.5,.12*(r-x)))


def _measure_rolled(frame, box, pose, angle):
    if not angle:
        return _measure(frame,box,pose)
    import cv2
    import numpy as np
    center=(box[:2]+box[2:])/2
    size=box[2:]-box[:2]
    extent=min(1024,max(128,round(5*max(size))))
    canvas_center=np.array([extent*.5,extent*.4])
    matrix=cv2.getRotationMatrix2D(tuple(center),angle,1.)
    matrix[:,2]+=canvas_center-center
    patch=cv2.warpAffine(frame,matrix,(extent,extent))
    result=_measure(patch,np.r_[canvas_center-size/2,canvas_center+size/2],pose)
    if result is None:return None
    points,confidence=result
    points[:5,:2]=cv2.transform(points[None,:5,:2],cv2.invertAffineTransform(matrix))[0]
    h,w=frame.shape[:2]
    inside=np.all((points[:5,:2]>[1,1]) & (points[:5,:2]<[w-1,h-1]),axis=1)
    if not inside[:3].all():return None
    points[:5,2]*=inside
    return points,confidence


def observe(prepared, hint, pose, cancel):
    """Track outward from one verified anchor and stop on a lost face or a cut."""
    import cv2
    import numpy as np
    cap = cv2.VideoCapture(str(prepared))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        seed,first,last = [min(count-1,max(0,round(t*fps))) for t in hint['times']]
        w,h = [int(cap.get(k)) for k in (cv2.CAP_PROP_FRAME_WIDTH,cv2.CAP_PROP_FRAME_HEIGHT)]
        original = np.asarray(hint['face_box'])*[w,h,w,h]
        if min(original[2:]-original[:2])<10:
            return {}
        cap.set(cv2.CAP_PROP_POS_FRAMES,seed)
        ok,seed_frame=cap.read()
        if not ok:
            raise ValueError('人物提示种子帧读取失败')
        x,y,r,b=np.rint(original).astype(int)
        gray=cv2.cvtColor(seed_frame,cv2.COLOR_BGR2GRAY)
        gamma=.50 if np.percentile(gray[max(0,y):b,max(0,x):r],65)<70 else 1.
        lut=np.uint8(255*(np.arange(256)/255.)**gamma)
        seed_frame=cv2.LUT(seed_frame,lut)
        angle=hint.get('roll_degrees',0.)
        measured=_measure_rolled(seed_frame,original,pose,angle)
        if measured is None:
            return {}
        rows={seed:(original.copy(),*measured)}
        for step,stop in ((1,last),(-1,first)):
            previous=cv2.cvtColor(seed_frame,cv2.COLOR_BGR2GRAY)
            box=original.copy()
            head,quality=measured
            missing=0
            for f in range(seed+step,stop+step,step):
                cancel()
                if step<0 or f==seed+1:
                    cap.set(cv2.CAP_PROP_POS_FRAMES,f)
                ok,frame=cap.read()
                if not ok:
                    raise ValueError('人物提示范围读取失败')
                image=cv2.LUT(frame,lut)
                gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
                delta,linked=_motion(previous,gray,box)
                if not linked or np.linalg.norm(delta) > .85*(box[2]-box[0]):
                    break
                box=box+np.tile(delta,2)
                candidate=_measure_rolled(image,box,pose,angle)
                if candidate is None:
                    missing+=1
                    if missing>=3:break
                else:
                    new,confidence=candidate
                    eyes=head[1:3,:2];new_eyes=new[1:3,:2]
                    span=np.linalg.norm(eyes[0]-eyes[1]);new_span=np.linalg.norm(new_eyes[0]-new_eyes[1])
                    error=new_eyes.mean(0)-eyes.mean(0)-delta
                    if not missing and np.linalg.norm(error) > .33*(box[2]-box[0]):break
                    size=(box[2:]-box[:2])*np.clip(new_span/span,.9,1.1)
                    size=np.clip(size,(original[2:]-original[:2])*.55,(original[2:]-original[:2])*1.85)
                    center=(box[:2]+box[2:])/2+np.clip(error,-.15*size,.15*size)
                    box=np.r_[center-size/2,center+size/2]
                    rows[f]=(box.copy(),new,confidence);head=new;missing=0
                previous=gray
        distinct={round(f*hint.get('source_fps',fps)/fps) for f in rows}
        return rows if len(distinct)>=5 else {}
    finally:
        cap.release()


def _existing(people, rows, count):
    """Match an existing measured face, or leave an established body track intact."""
    import numpy as np
    low = []
    native = []
    for track in people:
        trials = [(f, run['boxes'][f-run['first']]) for run in track['runs'] for f in rows
                  if run['first'] <= f < run['end']]
        if len(trials)<3:
            continue
        file = track.get('pose_observations') if track.get('role_type')=='low_light_human' else None
        if file:
            with np.load(file,allow_pickle=False) as archive:
                poses=archive['keypoints']
            if poses.shape != (count,17,3):continue
            close=0; valid=0
            for f,_ in trials:
                a=poses[f,:3]
                if a[:,2].min()<.25:continue
                valid+=1
                span=np.linalg.norm(rows[f][1][1,:2]-rows[f][1][2,:2])
                close+=int(np.linalg.norm(a[:,:2]-rows[f][1][:3,:2],axis=1).mean()<max(4,.65*span))
            if close>=3 and close>=.65*valid:low.append(track)
        else:
            hits=0
            for f,box in trials:
                xy=rows[f][1][:3,:2].mean(0)
                hits+=int(box[0]<=xy[0]<=box[2] and box[1]<=xy[1]<=box[1]+.58*(box[3]-box[1]))
            if hits>=max(3,.7*len(trials)):native.append(track)
    return low,native


def _native_face_frames(track, rows):
    """Verify an explicitly selected body using observed boxes, eyes and nose."""
    import numpy as np
    measured = []
    matched = []
    for run in track['runs']:
        for offset, flag in enumerate(run.get('observed') or ()):
            frame = run['first'] + offset
            if not flag or frame not in rows:
                continue
            measured.append(frame)
            points = rows[frame][1][:3]
            box = np.asarray(run['boxes'][offset])
            size = box[2:] - box[:2]
            if np.any(size <= 0) or np.min(points[:, 2]) < .25:
                continue
            x, y = (points[:, :2].mean(axis=0) - box[:2]) / size
            eye_width = np.linalg.norm(points[1, :2] - points[2, :2]) / size[0]
            if .20 <= x <= .80 and .03 <= y <= .45 and .045 <= eye_width <= .45:
                matched.append(frame)
    if len(matched) >= max(6, .80 * len(measured), .5 * len(rows)) and matched[-1] - matched[0] >= 6:
        return matched
    return []


def extend_edges(prepared, track, keypoints, found, pose, width, height, source_fps, cancel):
    """Refine an automatic face track's two boundaries using actual adjacent frames."""
    import numpy as np
    wh=np.array([width,height])
    count=len(found)
    for run in track['runs']:
        for direction in (-1,1):
            edge=run['first'] if direction<0 else run['end']-1
            options=np.arange(edge,edge-direction*5,-direction)
            options=options[(options>=run['first']) & (options<run['end'])]
            options=options[keypoints[options,:3,2].min(axis=1)>.43]
            if not len(options):continue
            seed=int(options[0]);eyes=keypoints[seed,1:3,:2]
            span=np.linalg.norm(eyes[0]-eyes[1]);center=eyes.mean(0)
            face=np.r_[np.clip((center-span*np.array([1.35,1.03]))/wh,0,1),
                       np.clip((center+span*np.array([1.35,1.9]))/wh,0,1)]
            low=max(0,edge-8 if direction<0 else seed-3)
            high=min(count-1,seed+3 if direction<0 else edge+8)
            rows=observe(prepared,dict(face_box=face,times=[seed/30,low/30,high/30],source_fps=source_fps),pose,cancel)
            changes=[]
            for f in range(edge+direction,edge+direction*9,direction):
                if f not in rows or any(other['first']<=f<other['end'] for other in track['runs']):
                    break
                # Stop at a competing observed face. Do not borrow a nearby
                # performer's crop to lengthen a track at a crossing.
                if any(str(r['id'])!=track['id'] and
                       np.all(rows[f][1][0,:2] >= r['box'][:2]) and
                       np.all(rows[f][1][0,:2] <= r['box'][2:]) for r in found[f]):
                    break
                changes.append(f)
            if not changes:continue
            old=np.asarray(run['boxes'][0 if direction<0 else -1])
            boxes=[]
            for f in sorted(changes):
                delta=rows[f][1][1:3,:2].mean(0)-center
                box=np.clip(old+np.tile(delta,2),0,np.tile(wh,2)).tolist()
                keypoints[f]=rows[f][1];boxes.append(box)
                found[f].append(dict(id=int(track['id']),box=box,confidence=rows[f][2]))
            if direction<0:
                run['first']=min(changes);run['boxes'][:0]=boxes;run['observed'][:0]=[True]*len(boxes)
            else:
                run['end']=max(changes)+1;run['boxes'].extend(boxes);run['observed'].extend([True]*len(boxes))
    track.update(first=track['runs'][0]['first'],end=track['runs'][-1]['end'],
                 observed_frames=sum(sum(r['observed']) for r in track['runs']))


def _adjacent_face(source, track, rows):
    """Check a requested continuation against the nearest independently observed face."""
    import cv2
    import numpy as np
    if track.get('role_type')!='low_light_human':return False
    with np.load(track['pose_observations'],allow_pickle=False) as archive:
        points=archive['keypoints']
    ids=np.flatnonzero(points[:,:3,2].min(axis=1)>.33)
    if not len(ids):return False
    left,right=min(((int(i),f) for f in rows for i in ids),key=lambda p:abs(p[0]-p[1]))
    if abs(left-right)>29:return False
    cap=cv2.VideoCapture(str(source))
    try:
        def appearance(f,pose):
            cap.set(cv2.CAP_PROP_POS_FRAMES,f)
            ok,image=cap.read()
            if not ok:return None
            eyes=pose[1:3,:2];span=np.linalg.norm(eyes[0]-eyes[1]);c=eyes.mean(axis=0)
            h,w=image.shape[:2]
            x0,y0=np.maximum(0,np.rint(c-[.91*span,.48*span]).astype(int))
            x1,y1=np.minimum([w,h],np.rint(c+[.91*span,1.34*span]).astype(int))
            if x1-x0<5 or y1-y0<5:return None
            crop=cv2.cvtColor(image[y0:y1,x0:x1],cv2.COLOR_BGR2HSV)
            chroma=cv2.calcHist([crop],[0,1],None,[12,4],[0,180,0,256])
            return c,span,cv2.normalize(chroma,None,alpha=1,norm_type=cv2.NORM_L1)
        a=appearance(left,points[left]);b=appearance(right,rows[right][1])
        return (a is not None and b is not None and .36<a[1]/b[1]<2.8
                and np.linalg.norm(a[0]-b[0])<max(20.,4.5*max(a[1],b[1]))
                and cv2.compareHist(a[2],b[2],cv2.HISTCMP_BHATTACHARYYA)<.52)
    finally:
        cap.release()


def _save_face_samples(folder, native_id, rows, frames):
    """Persist only observations that passed this hint's identity check."""
    import hashlib
    import os
    import tempfile
    import numpy as np

    indices = np.array(sorted(set(frames)), dtype=np.int32)
    measured = [rows[int(f)][1] for f in indices]
    if not len(indices) or any(np.shape(k)[0] < 5 for k in measured):
        return {}
    points = np.array([k[:5] for k in measured], dtype=np.float32)
    fd, name = tempfile.mkstemp(prefix='.guided-face-', suffix='.npz', dir=folder)
    temporary = Path(name)
    try:
        with os.fdopen(fd, 'wb') as stream:
            np.savez_compressed(stream, indices=indices, points=points)
        digest = hashlib.sha256(temporary.read_bytes()).hexdigest()
        target = folder / f'guided-{native_id}-faces-{digest[:20]}.npz'
        temporary.replace(target)
        return {'face_observations':target.name, 'face_observations_sha256':digest}
    finally:
        temporary.unlink(missing_ok=True)


def apply(prepared, hints, people, history, runtime, cancel):
    import cv2
    import numpy as np
    import person_tracking
    from rtmlib import RTMPose
    source=Path(prepared)
    pose=RTMPose(str(Path(runtime)/'models/checkpoints/rtmpose/rtmpose-m.onnx'),device='cpu')
    cap=cv2.VideoCapture(str(source))
    wh=np.array([cap.get(cv2.CAP_PROP_FRAME_WIDTH),cap.get(cv2.CAP_PROP_FRAME_HEIGHT)])
    cap.release()
    evidence=[]
    original=sorted(people,key=lambda p:(bool(p.get('dark_gap_confirmed')),p['first'],int(p['id'])))
    for hint in hints:
        rows=observe(source,hint,pose,cancel)
        if not rows:
            evidence.append(dict(status='unconfirmed',hint=hint))
            continue
        matched,protected=_existing(people,rows,len(history))
        if hint.get('source_track'):
            index=hint['source_track']-1
            proposed=original[index] if index<len(original) else None
            if len(protected)==1 and protected[0] is proposed and not matched:
                frames=_native_face_frames(proposed,rows)
                if frames:
                    # Reuse the measured body in the cast. Its original boxes,
                    # landmarks and other people survive this guided retake.
                    proposed['region_confirmed']=True
                    samples = _save_face_samples(source.parent, proposed['id'], rows, frames)
                    evidence.append(dict(status='confirmed',hint=hint,native_id=int(proposed['id']),
                                         existing_body=True,first=frames[0],last=frames[-1],observed=len(frames),
                                         **samples))
                    continue
            if proposed is None or protected or len(matched)>1 or (matched and proposed not in matched) or (
                    not matched and not _adjacent_face(source,proposed,rows)):
                evidence.append(dict(status='identity_unconfirmed',hint=hint))
                continue
            matched=[proposed]
        if protected or len(matched)>1:
            evidence.append(dict(status='already_tracked' if protected else 'ambiguous',hint=hint))
            continue
        if matched:
            track=matched[0];ident=int(track['id'])
            with np.load(track['pose_observations'],allow_pickle=False) as archive:
                points=archive['keypoints']
            bounds={run['first']+i:box for run in track['runs'] for i,box in enumerate(run['boxes'])}
            old_flags={run['first']+i:flag for run in track['runs'] for i,flag in enumerate(run['observed'])}
        else:
            ids=[int(p['id']) for p in people]+[int(row['id']) for frame in history for row in frame]
            ident=max(ids,default=0)+1
            track=dict(id=str(ident),role_type='low_light_human',source_ids=[ident])
            points=np.zeros((len(history),17,3),np.float32)
            bounds={}
            old_flags={}
        for f,(face,measured,confidence) in rows.items():
            # Input box supports the HMR crop only. The joint record contains
            # solely landmarks verified against the source, never synthetic limbs.
            width,height=face[2:]-face[:2]
            crop=np.r_[np.clip(face[:2]-[.65*width,.18*height],0,wh),
                       np.clip(face[2:]+[.65*width,1.3*height],0,wh)].tolist()
            if f not in bounds:
                bounds[f]=crop
            if measured[:3,2].min()>points[f,:3,2].min():
                points[f,:5]=measured[:5]
        runs=person_tracking.visible_runs(bounds,max_gap=3,min_frames=5)
        for run in runs:
            run['observed']=[bool(flag and (f in rows or old_flags.get(f,True)))
                             for f,flag in enumerate(run['observed'],run['first'])]
        if not runs:
            evidence.append(dict(status='too_short',hint=hint))
            continue
        if not matched:people.append(track)
        target=source.parent/f'guided-{ident}-pose.npz'
        temporary=target.with_suffix('.tmp.npz')
        np.savez_compressed(temporary,keypoints=points)
        temporary.replace(target)
        track.update(runs=runs,first=runs[0]['first'],end=runs[-1]['end'],
                     observed_frames=sum(sum(run['observed']) for run in runs),
                     pose_observations=str(target.resolve()),region_confirmed=True)
        for f,(_,_,confidence) in rows.items():
            if not any(int(r['id'])==ident for r in history[f]):
                history[f].append(dict(id=ident,box=bounds[f],confidence=confidence))
        samples = _save_face_samples(source.parent, ident, rows, rows)
        evidence.append(dict(status='confirmed',hint=hint,native_id=ident,
                             first=min(rows),last=max(rows),observed=len(rows),**samples))
    return evidence


def _guided_points(folder, event, track, worker_count, same_native_events):
    import hashlib
    import numpy as np

    first,last = event['first'],event['last']
    if not (0 <= first <= last < worker_count):
        raise ValueError('invalid_review_interval')
    sidecar = event.get('face_observations')
    if sidecar:
        digest = event.get('face_observations_sha256','')
        if (not isinstance(digest,str) or len(digest)!=64 or Path(sidecar).name != sidecar
                or sidecar!=f"guided-{event['native_id']}-faces-{digest[:20]}.npz"):
            raise ValueError('invalid_face_observation_path')
        path = folder / sidecar
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError('face_observation_digest_mismatch')
        with np.load(path, allow_pickle=False) as saved:
            indices,points = saved['indices'],saved['points']
        if (indices.ndim != 1 or indices.dtype.kind not in 'iu'
                or points.shape != (len(indices),5,3) or len(indices) != event['observed']
                or not len(indices) or indices[0]!=first or indices[-1]!=last or np.any(np.diff(indices)<=0)):
            raise ValueError('invalid_face_observations')
    else:
        # Older confirmed body tracks intentionally retained their ordinary motion.
        # An unrelated per-person pose file cannot reproduce the reviewer's observation.
        if event.get('existing_body') or same_native_events != 1:
            raise ValueError('original_guided_face_observations_unavailable')
        name = f"guided-{event['native_id']}-pose.npz"
        if Path(track.get('pose_observations','')).name != name:
            raise ValueError('guided_pose_identity_unconfirmed')
        with np.load(folder / name, allow_pickle=False) as saved:
            dense = saved['keypoints']
        if dense.shape != (worker_count,17,3):
            raise ValueError('invalid_guided_pose_dimensions')
        if np.any(dense[:first,:,2]>0) or np.any(dense[last+1:,:,2]>0) or np.any(dense[:,5:,2]>0):
            # Legacy face-only creations wrote exactly the five measured landmarks.
            # On an extended body, the dense file can also contain older observations.
            raise ValueError('legacy_guided_frames_ambiguous')
        candidates = np.arange(first,last+1)
        observed = {i for run in track['runs'] for i,flag in enumerate(run['observed'],run['first']) if flag}
        indices = np.array([i for i in candidates if i in observed and np.min(dense[i,:3,2]) >= .25], dtype=int)
        if len(indices) != event['observed'] or not len(indices) or indices[0]!=first or indices[-1]!=last:
            raise ValueError('legacy_guided_frames_ambiguous')
        points = dense[indices,:5]
    return indices,points


def _completed_body_runs(result, public_id):
    import numpy as np
    import zipfile

    runs = []
    for record in result.get('results',[]):
        if str(record.get('person_id'))!=public_id or not record.get('ok') or record.get('state')!='completed':
            continue
        path = Path(record.get('skeleton') or '')
        if not path.is_file():
            continue
        try:
            with np.load(path,allow_pickle=False) as motion:
                joints = motion['joints_3d']
            if joints.ndim!=3 or joints.shape[1]<5 or joints.shape[2]!=3 or not np.isfinite(joints).all():
                continue
            first = int(record['first'])
            end = min(int(record['end']),first+len(joints))
            if 0<=first<end:
                runs.append({'first':first,'end':end,'skeleton':str(path)})
        except (KeyError,OSError,TypeError,ValueError,zipfile.BadZipFile):
            continue
    return runs


@lru_cache(maxsize=32)
def _media_digest(path, size, mtime):
    import hashlib
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):
            digest.update(block)
    return digest.hexdigest()


def read_confirmed_faces(shot_folder, *, source_count, source_fps, source_offset=0):
    """Read verified guided faces paired with a completed body from an ordinary worker shot.

    Only confirmed/matched review events are returned. A ready row has points keyed
    by zero-based source exposure relative to the shot. Coordinates use the worker's
    width/height and top-left origin. Landmarks are COCO nose, left/right eye and
    left/right ear, each [x,y,confidence]. A zero confidence means unobserved.
    Body runs use half-open worker sample indices. Missing or ambiguous evidence
    returns an unavailable row with no points. No models or writes are involved.
    """
    import json
    import os
    import zipfile
    import numpy as np
    try:
        from .previs_presence_clock import source_samples
    except ImportError:
        from octap_motion2imgvid.previs_presence_clock import source_samples

    directory = Path(shot_folder)
    if (type(source_count) is not int or source_count<1 or type(source_offset) is not int or source_offset<0
            or type(source_fps) not in (int,float) or not math.isfinite(source_fps) or source_fps<=0):
        raise ValueError('invalid_source_clock')
    def read(name, default):
        path = directory/name
        try:
            return json.loads(path.read_text('utf-8-sig'))
        except (OSError, ValueError):
            return default

    events = read('person-region-review.json',[])
    confirmed = [(i,v) for i,v in enumerate(events) if v.get('status') in ('confirmed','matched')]
    if not confirmed:
        return []
    people = read('people.json',{})
    media_ok = True
    for key in ('source','prepared'):
        try:
            path = Path(people[key]).resolve()
            stat = path.stat()
            media_ok &= _media_digest(path,stat.st_size,stat.st_mtime_ns)==people.get(key+'_sha256')
        except (KeyError,OSError,TypeError):
            media_ok = False
    identity = read('people-identities.json',{}).get('public_ids',{})
    result = read('people-result.json',{})
    aligned_result = (Path(result.get('manifest') or '').resolve()==(directory/'people.json').resolve()
                      and result.get('source')==people.get('source')
                      and result.get('frames')==people.get('frames') and result.get('fps')==people.get('fps'))
    mapping = None
    output = []
    for index,event in confirmed:
        native = event.get('native_id')
        row = dict(hint_index=index,native_id=native,public_id=None,
                   requested_source_track=event.get('hint',{}).get('source_track'),
                   existing_body=bool(event.get('existing_body')),width=people.get('width'),
                   height=people.get('height'),measured_fps=people.get('fps'),source_fps=source_fps,
                   source_sha256=people.get('source_sha256'),prepared_sha256=people.get('prepared_sha256'),
                   timing_method=None,body_runs=[],points={},status='unavailable',reason=None)
        output.append(row)
        if not media_ok:
            row['reason']='worker_media_digest_unverified'
            continue
        matches = [track for track in people.get('tracks',[])
                   if str(native) in {str(i) for i in track.get('source_ids',[])}]
        if len(matches)!=1:
            row['reason']='ambiguous_source_track' if matches else 'source_track_unavailable'
            continue
        track = matches[0]
        public_id = str(track['id'])
        mapped = [key for key,raw_ids in identity.items() if str(native) in set(map(str,raw_ids))]
        if identity and (mapped!=[public_id] or set(map(str,identity.get(public_id,[])))!=set(map(str,track['source_ids']))):
            row['reason']='identity_ledgers_disagree'
            continue
        row['public_id']=public_id
        row['body_runs']=_completed_body_runs(result,public_id) if aligned_result else []
        if not row['body_runs']:
            row['reason']='completed_3d_body_unavailable'
            continue
        try:
            count = int(people['frames'])
            same = sum(str(v.get('native_id'))==str(native) for _,v in confirmed)
            indices,points = _guided_points(directory,event,track,count,same)
            if mapping is None:
                # Legacy PTS verification locates FFmpeg via storage.data_root().
                # Never create its optional application directory from a read-only query.
                home = os.environ.get('OCTAP_MOTION_HOME')
                if not home:
                    home = Path(os.environ.get('LOCALAPPDATA',Path.home()/'.local'/'share'))/'OcTap'/'Motion2ImgVid'
                mapping,method=source_samples(people,source_count,source_fps,source_offset,
                                              verify_legacy=Path(home).is_dir())
            row['timing_method']=method
            usable = {}
            inconsistent = set()
            width,height = row['width'],row['height']
            for raw,landmarks in zip(indices,points):
                source_index = int(mapping[raw])
                if not 0<=source_index<source_count or not any(b['first']<=raw<b['end'] for b in row['body_runs']):
                    continue
                sample = np.asarray(landmarks,dtype=float).copy()
                visible = (np.isfinite(sample).all(axis=1) & (sample[:,0]>=0) & (sample[:,0]<width)
                           & (sample[:,1]>=0) & (sample[:,1]<height) & (sample[:,2]>0) & (sample[:,2]<=1))
                sample[~visible]=0
                if sample[:3,2].min() < .25:
                    continue
                old = usable.get(source_index)
                if old is not None:
                    eye_span = np.linalg.norm(old[1,:2]-old[2,:2])
                    if np.linalg.norm(old[:3,:2]-sample[:3,:2],axis=1).max()>max(3.5,.5*eye_span):
                        inconsistent.add(source_index)
                if old is None or sample[:3,2].min() > old[:3,2].min():
                    usable[source_index]=sample
            for source_index in inconsistent:
                usable.pop(source_index,None)
            if not usable:
                raise ValueError('no_source_exposure_with_3d_and_confirmed_face')
            row.update(status='ready',points={f:pt.tolist() for f,pt in usable.items()})
        except FileNotFoundError:
            row['reason']='face_observation_file_missing'
        except (ValueError,KeyError,IndexError,TypeError,OSError,zipfile.BadZipFile) as exc:
            row['reason']=str(exc)
    return output
