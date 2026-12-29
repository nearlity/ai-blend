"""Separate an inverted performer from a co-visible actor whose pose was sampled twice."""
from collections.abc import Mapping
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

try:
    from .previs_paired_heads import members
except ImportError:
    from previs_paired_heads import members


def _tracks(shot, folder, fps):
    try:
        from .storage import read_json
        from .previs_within_shot import _window
    except ImportError:
        from storage import read_json
        from previs_within_shot import _window
    manifest = read_json(folder/'people.json', {}) or {}
    results = (read_json(folder/'people-result.json', {}) or {}).get('results', [])
    n = shot['end'] - shot['first']
    source_frames = np.floor(np.arange(n)*manifest.get('fps', fps)/fps + .5).astype(int)
    rows = []
    for segment, actor in enumerate(shot['actors']):
        ids = actor.get('source_person_ids', [])
        if len(ids) != 1 or actor.get('schematic') or actor.get('support'):
            continue
        tracks = [t for t in manifest.get('tracks', []) if t['id'] == ids[0]]
        matches = [r for r in results if r.get('person_id') == ids[0] and r.get('review_data_path')]
        if len(tracks) != 1 or len(tracks[0]['runs']) != 1 or len(matches) != 1:
            continue
        run, result = tracks[0]['runs'][0], matches[0]
        path = Path(result['review_data_path'])/'projection-data.npz'
        if not path.is_file():
            continue
        try:
            with np.load(path, allow_pickle=False) as archive:
                k = archive['keypoints']
        except (OSError, ValueError, KeyError, BadZipFile):
            continue
        if k.ndim != 3 or k.shape[1:] != (17, 3) or not len(k):
            continue
        boxes = np.asarray(run['boxes'], float)
        if boxes.shape != (run['end']-run['first'], 4) or not len(boxes) or not np.isfinite(boxes).all():
            continue
        observed = np.asarray(run.get('observed', np.ones(len(boxes))), bool)
        if observed.shape != (len(boxes),):
            continue
        a, b = _window(actor)
        ti = source_frames - run['first']
        ri = source_frames - result['first']
        active = (np.arange(n) >= a) & (np.arange(n) < b)
        valid = (ti >= 0) & (ti < len(boxes)) & (ri >= 0) & (ri < len(k)) & active
        rows.append(dict(segment=segment, actor=actor, window=(a,b), valid=valid,
                         observed=valid & observed[ti.clip(0,len(boxes)-1)],
                         boxes=boxes[ti.clip(0,len(boxes)-1)], k=k[ri.clip(0,len(k)-1)]))
    return rows


def _borrowed(rows, fps):
    """Require an independently detected second box and repeated matching face/torso samples."""
    pairs = []
    for long in rows:
        for short in rows:
            if long is short or long['valid'].sum() < 1.4*short['valid'].sum():
                continue
            overlap = long['valid'] & short['valid']
            if overlap.sum() < max(6, .43*fps) or overlap.sum() < .75*short['valid'].sum():
                continue
            a,b = long['k'],short['k']
            wh = np.minimum(long['boxes'][:,2:] - long['boxes'][:,:2],
                            short['boxes'][:,2:] - short['boxes'][:,:2])
            joints = [0,5,6,11,12]
            trusted = np.minimum(a[:,joints,2],b[:,joints,2]) > .38
            close = np.linalg.norm(a[:,joints,:2]-b[:,joints,:2],axis=2) < .095*wh[:,1,None]
            copied = (trusted & close).sum(1) >= 3
            separate = np.linalg.norm(long['boxes']-short['boxes'],axis=1) > .22*wh[:,1]
            independent = separate & long['observed'] & short['observed']
            if (copied[overlap].mean() >= .58 and np.count_nonzero(overlap & independent) >= 3):
                pairs.append((long,short))
    return pairs[0] if len(pairs)==1 else None


def _same_body_detail(primary, fragment, detections, fps):
    """Check whether the apparent second face is a feature fixed on the first torso."""
    if len(detections) < 3 or not (primary['window'][0] <= fragment['window'][0]
                                  and primary['window'][1] >= fragment['window'][1]):
        return False
    both = primary['observed'] & fragment['observed']
    a, b = primary['k'][both], fragment['k'][both]
    if len(a) < max(8, .32*fps):
        return False
    height = np.minimum(primary['boxes'][both,3]-primary['boxes'][both,1],
                        fragment['boxes'][both,3]-fragment['boxes'][both,1])
    distance = np.linalg.norm(a[:,:,:2] - b[:,:,:2], axis=2) / np.maximum(1.,height[:,None])
    visible = np.minimum(a[:,:,2],b[:,:,2]) > .5
    for joints in ([0,1,2,3,4], [5,6,11,12]):
        shared = visible[:,joints].sum(1) >= 3
        same = ((distance[:,joints] < .09) & visible[:,joints]).sum(1) >= 3
        if shared.sum() < .7*len(a) or same[shared].mean() < .9:
            return False
    if ((distance[:,7:11] > .22) & visible[:,7:11]).sum() > .10*visible[:,7:11].sum():
        return False
    offsets = []
    for f, point in detections.items():
        joints = primary['k'][f]
        if joints[[5,6,11,12],2].min() < .45:
            return False
        shoulders = joints[[5,6],:2].mean(0)
        basis = np.column_stack((joints[5,:2]-joints[6,:2],joints[[11,12],:2].mean(0)-shoulders))
        if abs(np.linalg.det(basis)) < 1:
            return False
        offsets.append(np.linalg.solve(basis,point-shoulders))
    offsets = np.array(offsets)
    return bool(np.all(abs(offsets[:,0]) < .30) and np.all((offsets[:,1] > -.03) & (offsets[:,1] < .65))
                and np.ptp(offsets[:,0]) < .16 and np.ptp(offsets[:,1]) < .25)


def _later_2d_tracks(shot, fps):
    """A recovered person's measured crop can still identify earlier clothing."""
    try:
        from .storage import read_json, file_hash
    except ImportError:
        from storage import read_json, file_hash
    count = shot['end'] - shot['first']
    rows = []
    for segment, actor in enumerate(shot['actors']):
        ids = actor.get('source_person_ids', [])
        if not actor.get('body_fallback') or len(ids) != 1 or not actor.get('raw'):
            continue
        source = Path(actor['raw'])
        spec = read_json(source.with_suffix('.json'), {}) or {}
        tracks = spec.get('track_ids', [])
        window = actor.get('presence', {}).get('visible_range', [])
        if (len(window)!=2 or not 0 <= window[0] < window[1] <= count or tracks.count(ids[0]) != 1
                or spec.get('frames') != count or abs(spec.get('fps',0)-fps) > .01
                or not source.is_file() or file_hash(source) != actor.get('raw_sha256')):
            continue
        try:
            with np.load(source, allow_pickle=False) as cache:
                i = tracks.index(ids[0])
                k, boxes = cache['kp'][i], cache['boxes'][i]
        except (OSError, ValueError, KeyError, IndexError, BadZipFile):
            continue
        if k.shape != (count,17,3) or boxes.shape != (count,4):
            continue
        valid = (np.arange(count)>=window[0]) & (np.arange(count)<window[1])
        valid &= (k[:,11:13,2].min(axis=1)>.4) & (k[:,13:17,2].max(axis=1)>.6)
        rows.append(dict(segment=segment, actor=actor, window=window, valid=valid,
                         observed=valid, boxes=boxes, k=k))
    return rows


def _coco_head(k):
    # Estimate the skull behind the visible facial features. The upper head may be outside the plate.
    face = k[:5]
    weights = np.maximum(.01,face[:,2])**2
    middle = np.average(face[:,:2],axis=0,weights=weights)
    ears = k[3:5,:2].mean(0)
    eyes = k[1:3,:2].mean(0)
    return .60*middle+.40*ears+.65*(eyes-k[0,:2])


def _follow_face(before,after,face):
    """Follow a face patch through rotation using features that return to the original pixels."""
    import cv2
    cx,cy,width,roll=face
    radius=max(7,round(.64*width));h,w=before.shape
    x,y=max(0,round(cx)-radius),max(0,round(cy)-radius)
    patch=before[y:min(h,round(cy)+radius+1),x:min(w,round(cx)+radius+1)]
    if min(patch.shape)<12:
        return None
    points=cv2.goodFeaturesToTrack(patch,48,.004,max(2,width*.08))
    if points is None or len(points)<5:
        return None
    points+=np.float32([x,y])
    args=dict(winSize=(21,21),maxLevel=3)
    new,ok,_=cv2.calcOpticalFlowPyrLK(before,after,points,None,**args)
    if new is None:
        return None
    back,ok2,_=cv2.calcOpticalFlowPyrLK(after,before,new,None,**args)
    if back is None:
        return None
    good=(ok[:,0]>0)&(ok2[:,0]>0)&(np.linalg.norm(back[:,0]-points[:,0],axis=1)<max(1.,.055*width))
    a,b=points[good,0],new[good,0]
    if len(a)<5:
        return None
    mat,keep=cv2.estimateAffinePartial2D(a,b,method=cv2.RANSAC,ransacReprojThreshold=max(1.5,.07*width))
    if mat is None:
        return None
    inliers=a[keep[:,0]>0]
    if len(inliers)<max(5,.55*len(a)) or min(np.ptp(inliers,axis=0))<.24*width:
        return None
    center=mat@np.array([cx,cy,1.]);factor=np.linalg.norm(mat[:,0]);angle=np.arctan2(mat[1,0],mat[0,0])
    if not .70<factor<1.42 or abs(angle)>.72 or np.linalg.norm(center-face[:2])>1.2*width:
        return None
    return np.r_[center,width*factor,roll+angle]


def _face_samples(images, boxes, borrowed_head, fps, scale, cancel, direct_centers):
    import cv2
    try:
        from . import previs_dim_faces, previs_short_face
    except ImportError:
        import previs_dim_faces, previs_short_face
    if not hasattr(cv2,'FaceDetectorYN') or not previs_dim_faces.MODEL.is_file():
        return {}
    detector = previs_dim_faces._face_detector()
    detector.setScoreThreshold(.46)
    direct = {}
    for f,image in images.items():
        cancel()
        if f%4 == 0:
            continue
        h,w = image.shape[:2]
        box = boxes[f]*scale
        margin = .10*max(box[2:]-box[:2])
        x,y = np.maximum(0, np.floor(box[:2]-margin)).astype(int)
        r,b = np.minimum([w,h],np.ceil(box[2:]+margin)).astype(int)
        if min(r-x,b-y)<16:
            continue
        candidates = []
        raw=image[y:b,x:r]
        for extent, gamma in ((640,1.),(800,.60)):
            factor=min(2.,extent/max(raw.shape[:2]))
            patch=cv2.resize(raw,None,fx=factor,fy=factor,interpolation=cv2.INTER_AREA)
            if gamma!=1:
                patch=cv2.LUT(patch,np.uint8(255*(np.arange(256)/255)**gamma))
            hh,ww=patch.shape[:2]
            side=int(np.ceil(np.hypot(ww,hh)/32))*32
            center=np.array([ww,hh])/2
            mat=cv2.getRotationMatrix2D(tuple(center),180.,1.)
            mat[:,2]+=side/2-center
            detector.setInputSize((side,side))
            hits=detector.detect(cv2.warpAffine(patch,mat,(side,side)))[1]
            if hits is None:
                continue
            inv=cv2.invertAffineTransform(mat)
            for hit in hits:
                fx,fy,fw,fh=hit[:4]
                points=hit[4:14].reshape(5,2)
                eye=points[1]-points[0]
                if (not .15*fw < np.linalg.norm(eye) < .8*fw or
                        points[3:,1].mean()-points[:2,1].mean()<.13*fh):
                    continue
                xy=(inv@np.array([fx+.5*fw,fy+.39*fh,1.]))/factor+[x,y]
                width=fw/factor
                if (np.any(xy<box[:2]-width) or np.any(xy>box[2:]+width)
                        or np.linalg.norm(xy-borrowed_head[f]*scale)<2.0*width):
                    continue
                candidates.append(np.r_[xy,width,np.arctan2(-eye[1],-eye[0]),hit[-1]])
        if candidates:
            best=max(candidates,key=lambda row:row[4])
            if all(np.linalg.norm(best[:2]-c[:2])<.7*best[2] for c in candidates):
                direct[f]=best
    # One upside-down pattern on a shoe or the background is insufficient. Each
    # anchor has to be re-detected at nearby exposures at compatible position and size.
    seeds = {f:v for f,v in direct.items() if any(0<abs(g-f)<=max(3,.18*fps)
             and max(v[4],q[4])>=.60 and .55<v[2]/q[2]<1.8
             and np.linalg.norm(v[:2]-q[:2])<(.65+.52*abs(g-f))*max(v[2],q[2])
             for g,q in direct.items())}
    if len(seeds)<2:
        return {}
    for f, sample in seeds.items():
        direct_centers[f] = sample[:2]/scale
    gray = {f:cv2.cvtColor(image,cv2.COLOR_BGR2GRAY) for f,image in images.items()}
    guided = {}
    for f,v in seeds.items():
        guided.setdefault(f,[]).append((0,v[:4]))
        for direction in (-1,1):
            prev=v[:4]
            for distance in range(1,max(3,round(.42*fps))+1):
                g=f+direction*distance
                if g not in gray:
                    break
                new=_follow_face(gray[g-direction],gray[g],prev)
                if new is None:
                    new=previs_short_face._follow(gray[g-direction],gray[g],prev)
                if new is None:
                    break
                inverse=_follow_face(gray[g],gray[g-direction],new)
                if inverse is None or np.linalg.norm(inverse[:2]-prev[:2])>.24*prev[2]:
                    break
                guided.setdefault(g,[]).append((distance,new))
                prev=new
    result={}
    for f,estimates in guided.items():
        dist=min(e[0] for e in estimates)
        near=[e[1] for e in estimates if e[0]<=dist+2]
        q=min(estimates,key=lambda e:e[0])[1].copy()
        q[:3]=np.median(np.asarray(near)[:,:3],axis=0)/scale
        result[f]=q
    return result


def _pants(image, pose, scale):
    """Compare cloth below both hips, away from the face (which the tracks can share)."""
    colors=[]
    for hip,knee in ((11,13),(12,14)):
        a,b=pose[[hip,knee]]
        if min(a[2],b[2])<.42:
            continue
        p=(.58*a[:2]+.42*b[:2])*scale
        rad=max(2,round(.07*np.linalg.norm(a[:2]-b[:2])*scale))
        x,y=np.rint(p).astype(int)
        if x-rad<0 or y-rad<0 or x+rad>=image.shape[1] or y+rad>=image.shape[0]:
            continue
        colors.append(np.median(image[y-rad:y+rad+1,x-rad:x+rad+1],axis=(0,1)))
    return np.median(colors,axis=0) if colors else None


def _occluded_center(k, other, point):
    """A face hidden under the partner's forearm is bounded by the ducking actor's own sleeve."""
    shoulder=k[5:7,:2].mean(0)
    hip=k[11:13,:2].mean(0)
    span=np.linalg.norm(shoulder-hip)
    if span<1 or k[:5,2].mean()>.53 or k[7:9,2].max()<.40:
        return point
    wrists=other[9:11]
    nearby=(wrists[:,2]>.42)&(np.linalg.norm(wrists[:,:2]-shoulder,axis=1)<1.12*span)
    toward=other[11:13,0].mean()-hip[0]
    if not nearby.any() or (shoulder[0]-hip[0])*np.sign(toward)<.22*span:
        return point
    sleeve=.58*k[7:9,:2].mean(0)+.42*k[9:11,:2].mean(0)
    if (sleeve[1]<shoulder[1] or sleeve[1]>hip[1]+.48*span
            or np.linalg.norm(sleeve-shoulder)>1.3*span):
        return point
    return .37*point+.63*sleeve


class _Frames(Mapping):
    """Decode individual source frames on demand when uncompressed HD frames exceed the memory budget."""
    def __init__(self, buffers, indices=None):
        self.buffers=buffers
        self.indices=buffers.keys() if indices is None else tuple(indices)

    def __iter__(self):
        return iter(self.indices)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, frame):
        import cv2
        image=self.buffers[frame]
        return cv2.imdecode(image,cv2.IMREAD_COLOR) if image.ndim==1 else image

    def subset(self, indices):
        return _Frames(self.buffers,indices)


def _read_frames(source, wanted, fps, width, cancel):
    import cv2
    cap=cv2.VideoCapture(str(source))
    frames={}
    try:
        rate=cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or not np.isfinite(rate) or rate<=0 or abs(cap.get(cv2.CAP_PROP_FRAME_WIDTH)-width)>1:
            return {},1.
        scale=min(1.,1920/width)
        cursor=-1
        for f in sorted(wanted):
            cancel()
            target=round(f*rate/fps)
            while cursor<target:
                if not cap.grab():
                    return {},scale
                cursor+=1
            ok,image=cap.retrieve()
            if not ok:
                return {},scale
            if scale<1:
                image=cv2.resize(image,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
            if image.nbytes*len(wanted)>160*1024**2:
                ok,buffer=cv2.imencode('.png',image,[cv2.IMWRITE_PNG_COMPRESSION,1])
                if not ok:
                    return {},scale
                frames[f]=buffer
            else:
                frames[f]=image
        return _Frames(frames),scale
    finally:
        cap.release()


def refine(shot, folder, data, output, cancel=lambda:None):
    """Use a second face with independent, inverted eyes and mouth to disambiguate a borrowed pose."""
    actors=shot['actors']
    if not 2<=len(actors)<=4:
        return
    protected=members(shot.get('paired_head_framing'),actors)
    if protected and sum(actor.get('id') not in protected for actor in actors)<2:
        return
    fps=data['fps'];width,height=data['width'],data['height']
    rows=[row for row in _tracks(shot,Path(folder),fps) if row['actor'].get('id') not in protected]
    pair=_borrowed(rows,fps)
    if not pair:
        return
    long,short=pair
    rows.extend(row for row in _later_2d_tracks(shot,fps) if row['actor'].get('id') not in protected)
    common=np.flatnonzero(long['valid'] & short['valid'])
    total=len(long['k'])
    # A later, separately detected person can resolve which fragment carried the
    # upright clothing. Without that witness, keep the primary track as observed.
    following=[r for r in rows if r is not long and r is not short and
               r['window'][0]>=short['window'][1]-.15*fps and
               r['window'][0]<=short['window'][1]+.9*fps and
               np.count_nonzero(r['valid'] & long['valid'])>=.55*fps]
    partner=following[0] if len(following)==1 else None
    early=range(max(0,common[0]-round(.26*fps)),min(total,common[-1]+1))
    late=np.flatnonzero(long['valid'] & partner['valid']) if partner else []
    # Bound memory on long clips. Detector ROIs are only used while both bodies
    # are spatially close, and cloth comparison needs a small number of samples.
    if len(early)>5*fps or len(late)>8*fps:
        return
    images,scale=_read_frames(Path(folder)/'input.mp4',set(early)|set(late),fps,width,cancel)
    if not images:
        return
    boxes=np.column_stack((np.minimum(long['boxes'][:,:2],short['boxes'][:,:2]),
                           np.maximum(long['boxes'][:,2:],short['boxes'][:,2:])))
    own=np.array([_coco_head(k) for k in long['k']])
    direct_inverted = {}
    faces=_face_samples(images.subset(early),boxes,own,fps,scale,cancel,direct_inverted)
    if not faces:
        return
    if partner is None and _same_body_detail(long, short, direct_inverted, fps):
        if data.get('people_focus')=='ALL':
            return
        shot['actors'].pop(short['segment'])
        shot['duplicate_source_track'] = dict(kept=long['actor']['source_person_ids'],
                                              removed=short['actor']['source_person_ids'])
        return
    flip=short;stand=long
    switched=False
    if partner:
        colors=[[],[],[]]
        for index,frames,row in [(0,common,long),(1,late,long),(2,late,partner)]:
            for f in frames:
                if index and np.linalg.norm(long['k'][f,11:13,:2].mean(0)-
                        partner['k'][f,11:13,:2].mean(0))<.12*height:
                    continue
                c=_pants(images[f],row['k'][f],scale)
                if c is not None:
                    colors[index].append(c)
        if all(len(c)>=4 for c in colors):
            early_color,left,right=[np.median(c,axis=0) for c in colors]
            dist=np.array([np.linalg.norm(early_color-x) for x in [left,right]])
            votes=np.linalg.norm(colors[0]-left,axis=1)-np.linalg.norm(colors[0]-right,axis=1)
            if (dist[0]-dist[1]>max(8.,.09*np.linalg.norm(left-right))
                    and np.mean(votes>0)>=.67 and dist[1]<.82*dist[0]):
                flip,stand=long,short
                switched=True
    target={r['segment']:np.full((total,7),np.nan) for r in rows}
    confirmed={idx:np.full((total,2),np.nan) for idx in target}
    cropped={idx:np.zeros(total,dtype=bool) for idx in target}
    separate={idx:np.zeros(total,dtype=bool) for idx in target}
    flip_target=target[flip['segment']];stand_target=target[stand['segment']]
    for f,face in faces.items():
        if not short['valid'][f] or not long['valid'][f]:
            continue
        k=long['k'][f]
        if f in direct_inverted:
            confirmed[flip['segment']][f]=direct_inverted[f]
        shoulder=k[5:7,:2].mean(0)
        hip=k[11:13,:2].mean(0)
        # The inverted head is behind the upright body. Its trunk extends back
        # into the shared body region; absolute depths of its hidden limbs remain unknown.
        body=(boxes[f,:2]+boxes[f,2:])/2
        upright_width=.52*np.linalg.norm(k[5,:2]-k[6,:2])
        depth_ratio=np.clip(upright_width/(1.65*face[2]),1.,1.18)
        flip_target[f,:]=[*face[:2],*(face[:2]-body),np.nan,1.,depth_ratio]
        stand_target[f,:]=[*own[f],*(shoulder-hip),
                           np.mean(k[15:17,1]) if np.min(k[15:17,2])>.48 else np.nan,1.,1.]
    if np.isfinite(flip_target[:,0]).sum()<3:
        return
    if partner and len(late):
        late_boxes=np.column_stack((np.minimum(long['boxes'][:,:2],partner['boxes'][:,:2]),
                                   np.maximum(long['boxes'][:,2:],partner['boxes'][:,2:])))
        try:
            from .previs_interaction_crop import head_centres
        except ImportError:
            from previs_interaction_crop import head_centres
        direct=np.full((total,2,2),np.nan)
        measured=head_centres(images.subset(late),late_boxes,long['k'],partner['k'],fps,scale,cancel,direct=direct)
        for who,row in enumerate((long,partner)):
            arr=target[row['segment']]
            track=row['k']
            past_edge=(track[:,0,1]<.018*height)&(np.min(track[:,5:7,1],axis=1)<.04*height)
            for f in late:
                k=row['k'][f]
                other=(partner if who==0 else long)['k'][f]
                if np.linalg.norm(k[11:13,:2].mean(0)-other[11:13,:2].mean(0))<.12*height:
                    continue
                point=measured[f,who]
                if np.isfinite(point).all():
                    weight=1.
                    confirmed[row['segment']][f]=direct[f,who]
                else:
                    # Allow a genuine top crop. Estimate the obscured head only
                    # while this actor's own shoulders and lower body are tracked.
                    if k[5:7,2].min()<.42 or k[11:13,2].min()<.45:
                        continue
                    point=_occluded_center(k,other,_coco_head(k))
                    shoulder=k[5:7,:2].mean(0)
                    if k[5:7,1].min()<.04*height and row['boxes'][f,1]<.025*height:
                        vicinity=past_edge[max(0,f-round(.33*fps)):min(total,f+round(.33*fps)+1)]
                        if k[1:3,1].max()<0 or vicinity.mean()>.50:
                            torso=np.linalg.norm(shoulder-k[11:13,:2].mean(0))
                            point[1]=min(point[1],shoulder[1]-max(.13*height,.44*torso))
                            cropped[row['segment']][f]=point[1]<0
                    weight=.8
                arr[f,:]=[*point,*(k[5:7,:2].mean(0)-k[11:13,:2].mean(0)),
                          np.mean(k[15:17,1]) if k[15:17,2].min()>.48 else np.nan,weight,1.]
                separate[row['segment']][f]=True
    directory=Path(output)/f"shot-{int(shot['id']):02d}"/'interaction'
    directory.mkdir(parents=True,exist_ok=True)
    lower={}
    if switched and partner:
        try:
            from .previs_interaction_limb_source import read_lower_limbs
        except ImportError:
            from previs_interaction_limb_source import read_lower_limbs
        inverted=np.full((total,2),np.nan)
        upright=np.full((total,2),np.nan)
        for f in faces:
            if short['valid'][f] and long['valid'][f]:
                inverted[f]=flip_target[f,:2]
                if (long['k'][f,:5,2]>.50).sum()>=3:
                    upright[f]=own[f]
        independent=separate[long['segment']]&separate[partner['segment']]
        lower=read_lower_limbs(Path(folder)/'input.mp4',fps,(width,height),
                               [long['k'],partner['k']],independent,inverted,directory,cancel,other_faces=upright,
                               garment=(flip_target[:,:2],confirmed[flip['segment']],cropped[partner['segment']]))
    for row in rows:
        values=target[row['segment']]
        good=np.flatnonzero(np.isfinite(values[:,0]))
        if len(good)<3:
            continue
        path=directory/f"actor-{row['segment']}.npz"
        limbs=lower if row is flip and lower else {}
        np.savez_compressed(path,targets=values,confirmed_face_px=confirmed[row['segment']],
                            outside_top=cropped[row['segment']],source_joints=row['k'],
                            independent_body=separate[row['segment']],**limbs)
        row['actor']['interaction_heads']=dict(path=str(path),samples=len(good))
        if 'garment_frames' in limbs:
            row['actor']['interaction_heads']['garment_witnesses']=len(limbs['garment_frames'])
    if switched and str(stand['actor']['id'])==str(long['actor']['id']):
        stand['actor']['id']=partner['actor']['id']
        stand['actor']['color_id']=partner['actor'].get('color_id',partner['actor']['id'])
        stand['actor']['display_color_id']=partner['actor'].get('display_color_id',stand['actor']['color_id'])
    shot['interaction_head_evidence']=dict(inverted_source=flip['actor']['source_person_ids'],
        face_frames=sorted(faces),clothing_continuation=switched)


def fit(rig, rotations, roots, indices, cameras, intrinsics, evidence, fps):
    """Frame the actual head mesh, keeping the observed ankle line where both feet are measurable."""
    from . import base_bodies,previs_closeup,previs_deck_contact
    with np.load(evidence['path'],allow_pickle=False) as archive:
        target=archive['targets'][indices]
        cropped=archive['outside_top'][indices] if 'outside_top' in archive else None
        source=archive['source_joints'][indices] if 'source_joints' in archive else None
        separate=archive['independent_body'][indices] if 'independent_body' in archive else None
    observations=np.flatnonzero(np.isfinite(target[:,0]))
    if not len(observations):
        return rotations,roots
    # Ease in and out of a measured track over a short loss, preserving its
    # original pose in the wholly unobserved middle of longer intervals.
    frame=np.arange(len(target))
    left=np.searchsorted(observations,frame)
    distance=np.minimum(abs(frame-observations[np.maximum(0,left-1)]),
                        abs(frame-observations[np.minimum(left,len(observations)-1)]))
    fade=np.clip(1.-distance/max(2.,.26*fps),0.,1.)
    fade=fade*fade*(3.-2.*fade)
    valid=fade>0
    for col in (0,1,2,3,5,6):
        target[:,col]=np.interp(frame,observations,target[observations,col])
    rest=np.array([rig.data.bones[name].head_local[:] for name in base_bodies.NAMES])@base_bodies.MODEL_TO_BODY
    rotation=rotations.copy()
    joint=previs_deck_contact._positions(rotations,roots,rest)
    camera_rotation=cameras[:,:3,:3]
    upright=(joint[:,15]-joint[:,0])[:,None,:]@camera_rotation
    screen=upright[:,0,:2]*[1,-1]
    desired=target[:,2:4]
    angles=np.arctan2(screen[:,0]*desired[:,1]-screen[:,1]*desired[:,0],(screen*desired).sum(1))
    for i in np.flatnonzero(valid):
        # Rotate around the view axis only. All FK offsets and segment lengths survive.
        angle=-angles[i]*target[i,5]*fade[i]
        c,s=np.cos(angle),np.sin(angle)
        turn=camera_rotation[i]@np.array([[c,-s,0],[s,c,0],[0,0,1]])@camera_rotation[i].T
        rotation[i]=turn@rotation[i]
    vertices=previs_closeup.head_camera_points(rig,rotation,roots,cameras)
    if vertices is None:
        return rotations,roots
    center=vertices.mean(1)
    original_depth=-center[:,2]
    valid &= original_depth>.05
    depth=original_depth*target[:,6]
    joints=previs_deck_contact._positions(rotation,roots,rest)
    ankles=np.einsum('ti,tij->tj',joints[:,[7,8]].mean(1)-cameras[:,:3,3],camera_rotation)
    for i in np.flatnonzero(valid & np.isfinite(target[:,4])):
        delta=ankles[i]-center[i];K=intrinsics[i];foot=target[i,4]
        if foot-target[i,1] > .12*K[1,2]:
            measured=((foot-K[1,2])*delta[2]-K[1,1]*delta[1])/(foot-target[i,1])
            depth[i]=np.clip(measured,.75*depth[i],1.35*depth[i])
    delta=np.zeros_like(roots)
    for i in np.flatnonzero(valid):
        K=intrinsics[i]
        bearing=(target[i,:2]-K[:2,2])/K[[0,1],[0,1]]
        desired_center=np.r_[bearing,[1.]]*[1,-1,-1]*depth[i]
        delta[i]=fade[i]*(camera_rotation[i]@(desired_center-center[i]))
    fitted=roots+delta
    if source is not None and np.any(cropped):
        from .previs_profile_crop import fit_arms
        # Once a head is out of shot, its inferred x no longer constrains the
        # pelvis. Keep the visible pelvis under its own observed source hips.
        pos=previs_deck_contact._positions(rotation,fitted,rest)
        hip=np.einsum('ti,tij->tj',pos[:,[1,2]].mean(1)-cameras[:,:3,3],camera_rotation)
        goal_x=(source[:,11:13,0].mean(1)-intrinsics[:,0,2])/intrinsics[:,0,0]
        allowed=cropped&(source[:,11:13,2].min(1)>.5)
        fitted[allowed]+=camera_rotation[allowed,:,0]*(-hip[allowed,2]*goal_x[allowed]-hip[allowed,0])[:,None]
        for side in (0,1):
            obs=source[:,[7+side,9+side]]
            good=cropped&(obs[:,:,2].min(1)>.45)
            if good.any():
                subset=rotation[good].copy()
                fit_arms(rig,subset,fitted[good],rest,cameras[good],intrinsics[good],
                         [(side,None,obs[good,:,:2])],use_rays=True,behind=True)
                rotation[good]=subset
    if separate is not None and np.any(separate):
        from . import previs_interaction_body
        previs_interaction_body.fit(rig,rotation,fitted,cameras,intrinsics,source,target,cropped,separate)
    from . import previs_interaction_legs,previs_interaction_arms
    previs_interaction_legs.fit(rig,rotation,fitted,indices,cameras,intrinsics,evidence,fps)
    previs_interaction_arms.fit(rig,rotation,fitted,indices,cameras,intrinsics,evidence,fps)
    return rotation,fitted


def _camera_mesh(rig, rotation, roots, cameras):
    from . import base_bodies, previs_deck_contact
    mesh=next(o for o in rig.children if o.type=='MESH')
    rest=np.array([rig.data.bones[n].head_local[:] for n in base_bodies.NAMES])@base_bodies.MODEL_TO_BODY
    verts=np.array([v.co[:] for v in mesh.data.vertices])@base_bodies.MODEL_TO_BODY
    groups={g.index:base_bodies.NAMES.index(g.name) for g in mesh.vertex_groups if g.name in base_bodies.NAMES}
    weights=np.zeros((len(verts),len(rest)))
    for v in mesh.data.vertices:
        for g in v.groups:
            if g.group in groups:
                weights[v.index,groups[g.group]]=g.weight
    pos=previs_deck_contact._positions(rotation,roots,rest)
    world=previs_deck_contact._skin(rotation,pos,rest,(verts,weights))
    points=np.einsum('tvi,tij->tvj',world-cameras[:,None,:3,3],cameras[:,:3,:3])
    return points,[list(p.vertices) for p in mesh.data.polygons],weights[:,15]>.9


def _clear_forearms(rig, rot, roots, cameras, local, foreground):
    """Test small FK corrections on the occluding sleeve while retaining the hips and planted feet."""
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    from . import base_bodies,previs_deck_contact
    mesh=next(o for o in rig.children if o.type=='MESH')
    points,polys,_=_camera_mesh(rig,rot[local],roots[local],cameras[local])
    rest=np.array([rig.data.bones[n].head_local[:] for n in base_bodies.NAMES])@base_bodies.MODEL_TO_BODY
    joints=previs_deck_contact._positions(rot[local],roots[local],rest)
    joints=np.einsum('tvi,tij->tvj',joints-cameras[local,None,:3,3],cameras[local,:3,:3])
    owner=np.array([mesh.vertex_groups[max(v.groups,key=lambda g:g.weight).group].name for v in mesh.data.vertices])
    def rotate(angle):
        c,s=np.cos(angle),np.sin(angle)
        return np.array([[c,-s,0.],[s,c,0.],[0.,0.,1.]])
    previous=np.zeros((2,2))
    for j,i in enumerate(local):
        center=foreground[j].mean(0)
        span=np.ptp(foreground[j],axis=0)
        dirs=[Vector(center+span*[x,y,0.]).normalized() for x in (-.30,0.,.30) for y in (-.30,0.,.30)]
        def blockers(vertices):
            tree=BVHTree.FromPolygons(vertices.tolist(),polys)
            hits=[tree.ray_cast(Vector((0.,0.,0.)),direction) for direction in dirs]
            return [poly for pt,_,poly,_ in hits if pt is not None and pt.z>center[2]]
        current=points[j]
        blocked=blockers(current)
        if len(blocked)<=1:
            previous*=.5
            continue
        for side,prefix in enumerate(('left_','right_')):
            shoulder,elbow=16+side,18+side
            distal=np.isin(owner,[prefix+'forearm',prefix+'hand',prefix+'palm'])
            arm=distal|(owner==prefix+'upper_arm')
            if sum(np.all(arm[polys[p]]) for p in blocked)<2:
                continue
            best=len(blocked);choice=(0.,0.)
            best_points=current
            for a in np.radians([0,-12,12,-24,24,-36,36,-48,48]):
                upper=rotate(a);pivot=joints[j,shoulder]
                candidate=current.copy()
                candidate[arm]=(current[arm]-pivot)@upper.T+pivot
                hinge=(joints[j,elbow]-pivot)@upper.T+pivot
                for e in np.radians([0,-15,15,-30,30,-45,45]):
                    proposed=candidate.copy()
                    proposed[distal]=(candidate[distal]-hinge)@rotate(e).T+hinge
                    loss=len(blockers(proposed))+1.8*abs(a)+.9*abs(e)+.6*np.linalg.norm([a-previous[side,0],e-previous[side,1]])
                    if loss<best:
                        best,choice,best_points=loss,(a,e),proposed
            a,e=choice
            current=best_points
            blocked=blockers(current)
            previous[side]=choice
            cam=cameras[i,:3,:3]
            upper=cam@rotate(a)@cam.T
            lower=cam@rotate(a+e)@cam.T
            rot[i,shoulder]=upper@rot[i,shoulder]
            children=[elbow,20+side,22+side]
            rot[i,children]=lower@rot[i,children]


def restore_face_visibility(cast, fps):
    """Move an occluding cropped body back along its head ray if another face is visible on the plate."""
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    evidence=[]
    for _,indices,_,_,_,record in cast:
        with np.load(record['path'],allow_pickle=False) as source:
            if not {'confirmed_face_px','outside_top'}<=set(source.files):
                return
            evidence.append((source['confirmed_face_px'][indices],source['outside_top'][indices]))
    for a,(front_rig,src_index,front_rot,front_roots,front_cam,_) in enumerate(cast):
        for b,(rig,indices,rot,roots,cameras,_) in enumerate(cast):
            if a==b:
                continue
            _,front,back=np.intersect1d(src_index,indices,return_indices=True)
            direct=np.isfinite(evidence[a][0][front]).all(1)&evidence[b][1][back]
            if direct.sum()<2:
                continue
            distance=np.min(abs(src_index[front,None]-src_index[front[direct]]),axis=1)
            mask=evidence[b][1][back]&(distance<=max(2,.23*fps))
            front,back=front[mask],back[mask]
            foreground,_,head=_camera_mesh(front_rig,front_rot[front],front_roots[front],front_cam[front])
            _clear_forearms(rig,rot,roots,cameras,back,foreground[:,head])
            body,polys,_=_camera_mesh(rig,rot[back],roots[back],cameras[back])
            displacements=[]
            for face,obstacle in zip(foreground[:,head],body):
                center=face.mean(0)
                tree=BVHTree.FromPolygons(obstacle.tolist(),polys)
                depths=[]
                for x,y in ((0,0),(-.25,0),(.25,0),(0,-.25),(0,.25)):
                    offset=np.ptp(face,axis=0)*[x,y,0.]
                    hit=tree.ray_cast(Vector((0.,0.,0.)),Vector(center+offset).normalized())[0]
                    if hit is not None:
                        depths.append(-hit.z)
                gap=max(0.,-center[2]-min(depths)) if depths else 0.
                if gap>0:
                    gap+=.5*np.ptp(face[:,2])
                displacements.append(gap)
            # Reconstruct only between nearby direct measurements and ease out
            # through the uncertain shoulders at the ends of the event.
            frame=indices
            anchors=indices[back]
            distance=np.min(abs(frame[:,None]-anchors),axis=1)
            weight=np.clip(1-distance/max(2.,.30*fps),0,1)
            for lo,hi in zip(anchors,anchors[1:]):
                if hi-lo<=max(2,.25*fps):
                    weight[(frame>=lo)&(frame<=hi)]=1.
            shift=np.interp(frame,anchors,displacements)*weight
            if not np.any(shift>.001):
                continue
            from .previs_closeup import head_camera_points
            back_center=head_camera_points(rig,rot,roots,cameras).mean(1)
            # Preserve the plate's ankle line. A residual hidden behind the
            # trunk is preferable to lifting the planted person out of contact.
            shift=np.minimum(shift,.012*np.maximum(.05,-back_center[:,2]))
            direction=back_center/np.maximum(.05,-back_center[:,2:])
            roots+=np.einsum('tij,tj->ti',cameras[:,:3,:3],direction*shift[:,None])
