"""Measure visible wrists in the source image using the optional CPU hand runtime."""
import itertools
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np


def _forearms(guides):
    arms = {}
    for row in guides:
        if row.get('role_type') == 'anthropomorphic' or row.get('schematic'):
            continue
        for joint in (9, 10):
            models = [np.asarray(row[name], float)[[joint-2, joint]] for name in ('rtm', 'vit')]
            if any(m.shape != (2, 3) or not np.isfinite(m).all() or m[:, 2].min() < .26 for m in models):
                continue
            length = min(np.linalg.norm(m[1, :2]-m[0, :2]) for m in models)
            if length < 10:
                continue
            key = (str(row['id']), int(row.get('run', 0)), joint)
            arms[key] = models
    return arms


def _uncertain(models):
    a, b = models
    extent = min(np.linalg.norm(m[1, :2]-m[0, :2]) for m in models)
    return min(a[1, 2], b[1, 2]) < .55 or np.linalg.norm(a[1, :2]-b[1, :2]) > max(5., .05*extent)


def _tiles(width, height, arms):
    yield 0, 0, width, height
    side = max(1, round(.62 * min(width, height)))
    for y in np.linspace(0, height-side, max(2, round(height/(.72*side))), dtype=int):
        for x in np.linspace(0, width-side, max(2, round(width/(.72*side))), dtype=int):
            if any(np.all(m[1, :2] > [x-.2*side, y-.2*side]) and
                   np.all(m[1, :2] < [x+1.2*side, y+1.2*side]) for pair in arms for m in pair):
                yield int(x), int(y), int(x+side), int(y+side)


def _palm(points):
    return np.mean(points[[5, 9, 13, 17]], axis=0)-points[0]


def _detect(image, detector, mp, arms):
    import cv2
    height, width = image.shape[:2]
    gamma = np.uint8(255*(np.arange(256)/255.)**.55)
    hits = []
    for tile, (x, y, r, b) in enumerate(_tiles(width, height, arms)):
        patch = image[y:b, x:r]
        gray = cv2.cvtColor(cv2.resize(patch, (32, 32)), cv2.COLOR_BGR2GRAY)
        views = [patch]
        if np.median(gray) < 50:
            views.append(cv2.LUT(patch, gamma))
        for img in views:
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            detected = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
            for hand, label in zip(detected.hand_landmarks, detected.handedness):
                pts = np.array([[p.x*(r-x)+x, p.y*(b-y)+y] for p in hand])
                scale = np.linalg.norm(_palm(pts))
                if scale < 7 or label[0].score < .60:
                    continue
                hits.append((tile, pts, label[0].score))
    return hits


def _clusters(hits):
    # Require independent spatial crops. Gamma and raw detections from a single
    # crop can agree on the same spurious wrist, or double-count one hand.
    groups = []
    for tile, points, score in sorted(hits, key=lambda h: -h[2]):
        for group in groups:
            reference = group[0][1]
            u, v = _palm(points), _palm(reference)
            scale = min(np.linalg.norm(u), np.linalg.norm(v))
            if (np.linalg.norm(points[0]-reference[0]) <= max(6., .42*scale)
                    and u @ v >= .70*np.linalg.norm(u)*np.linalg.norm(v)
                    and np.median(np.linalg.norm(points[[5,9,13,17]]-reference[[5,9,13,17]], axis=1)) < .48*scale):
                if tile not in {t for t, _, _ in group}:
                    group.append((tile, points, score))
                break
        else:
            groups.append([(tile, points, score)])
    for group in groups:
        if len(group) >= 2:
            points = np.median([p for _, p, _ in group], axis=0)
            spread = max(np.linalg.norm(p[0]-points[0]) for _, p, _ in group)
            yield points, len(group), float(spread)


def _cost(points, models):
    wrist, palm = points[0], _palm(points)
    size = np.linalg.norm(palm)
    distances = []
    for pose in models:
        elbow, expected = pose[:, :2]
        arm = expected-elbow
        length = np.linalg.norm(arm)
        if (palm @ (wrist-elbow) < -.25*size*np.linalg.norm(wrist-elbow)
                or arm @ (wrist-elbow) < .65*length*np.linalg.norm(wrist-elbow)):
            return None
        error = np.linalg.norm(wrist-expected) / max(12., 1.6*size, .32*length)
        if error >= 1:
            return None
        distances.append(error)
    return max(distances)


def _ownership(groups, arms, actor_boxes=None, *, check_open=False):
    choices = {}
    for points, votes, spread in groups:
        possible = []
        for key, models in arms.items():
            cost = _cost(points, models)
            if cost is not None:
                possible.append((cost, key))
        possible.sort()
        if not possible or (len(possible) > 1 and possible[1][0]-possible[0][0] < .20):
            continue
        cost, owner = possible[0]
        palm_points = points[[0, 5, 9, 13, 17]]
        for ident, box in (actor_boxes or {}).items():
            if ident == owner[0]:
                continue
            inside = ((palm_points >= box[:2]) & (palm_points <= box[2:])).all(axis=1)
            if inside[0] and inside[1:].sum() >= 3:
                break
        else:
            if check_open or _uncertain(arms[owner]):
                choices.setdefault(owner, []).append((cost, points, votes, spread))
    # Two possible palms for the same wrist (folded/occluding hands) are ambiguous.
    return {key: options[0] for key, options in choices.items() if len(options) == 1}


def _shot_boxes(video, width, height, fps, frames):
    # The weak-pose pass need not consume GPU for every visible actor. Protect
    # co-visible actors omitted from that pass using the shot's native track file.
    source = Path(video)
    manifest = source.with_name('people.json')
    if not fps or not manifest.is_file():
        return {}
    data = json.loads(manifest.read_text('utf-8-sig'))
    tracked = Path(data.get('source', ''))
    if tracked.resolve() != source.resolve() and not (
            tracked.name == 'input-padded.mp4' and tracked.parent.resolve() == source.parent.resolve()):
        return {}
    factor = np.array([width, height, width, height])/np.tile([data['width'], data['height']], 2)
    result = {}
    for frame in frames:
        index = round(frame*data['fps']/fps)
        for person in data['tracks']:
            for run in person['runs']:
                if run['first'] <= index < run['end']:
                    box = run['boxes'][index-run['first']]
                    result.setdefault(frame, {})[str(person['id'])] = factor*box
                    break
    return result


def _link(a, b, first, second, scale, *, check_open=False):
    import cv2
    # A cropped wrist can be outside active picture. For an open gesture
    # require both palm and fingertip flow. Do not relax wrist verification.
    joints = [5, 9, 13, 17, 8, 12, 16, 20] if check_open else [0, 5, 9, 13, 17]
    p = np.asarray(first[joints]*scale, np.float32).reshape(-1,1,2)
    dest, ok, _ = cv2.calcOpticalFlowPyrLK(a, b, p, None)
    if dest is None:
        return None
    back, good, _ = cv2.calcOpticalFlowPyrLK(b, a, dest, None)
    if back is None:
        return None
    valid = ok.ravel().astype(bool) & good.ravel().astype(bool)
    valid &= np.linalg.norm(back[:,0]-p[:,0], axis=1) < 1.6
    drift = np.linalg.norm(dest[:,0]/scale-second[joints], axis=1)
    limit = max(3., .23*min(np.linalg.norm(_palm(first)), np.linalg.norm(_palm(second))))
    if check_open:
        agreement = valid & (drift < limit)
        if min(agreement[:4].sum(),agreement[4:].sum()) < 3:
            return None
    elif valid.sum() < 3 or np.median(drift[valid]) > limit or not valid[0] or drift[0] > 1.7*limit:
        return None
    return round(float(np.median(drift[valid])), 2)


def _run(video, guides, model):
    import cv2
    import mediapipe as mp
    from dataclasses import replace
    from finger_worker import hand_landmarker_options, hand_model_buffer, offline
    from hand_runtime import MEDIAPIPE_VERSION
    if mp.__version__ != MEDIAPIPE_VERSION:
        return []
    cv2.setNumThreads(2)
    cap = cv2.VideoCapture(str(video))
    w, h = int(cap.get(3)), int(cap.get(4))
    scale = min(1., 960/max(w, h, 1))
    last_frame, previous, prev_gray = None, {}, None
    records, links = {}, {}
    try:
        shot_boxes = _shot_boxes(video, w, h, cap.get(cv2.CAP_PROP_FPS), {g['frame'] for g in guides})
        options = replace(hand_landmarker_options(mp, hand_model_buffer(model)), num_hands=3)
        with offline(), mp.tasks.vision.HandLandmarker.create_from_options(options) as detector:
            for frame, group in itertools.groupby(sorted(guides, key=lambda g:g['frame']), key=lambda g:g['frame']):
                group = list(group)
                check_open = len(group)==1 and 'palm_joint' in group[0]
                if check_open:
                    row=group[0]
                    joint=int(row['palm_joint'])
                    measured=np.asarray(row['palm_pose'],float)[[joint-2,joint]]
                    arms={(str(row['id']),0,joint):[measured]}
                else:
                    arms = _forearms(group)
                weak = [models for models in arms.values() if check_open or _uncertain(models)]
                if not weak:
                    continue
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
                ok, image = cap.read()
                if not ok:
                    continue
                boxes = {str(g['id']):np.asarray(g['box']) for g in group}
                boxes.update(shot_boxes.get(frame, {}))
                current = _ownership(_clusters(_detect(image, detector, mp, weak)), arms, boxes, check_open=check_open)
                gray = cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), None, fx=scale, fy=scale,
                                  interpolation=cv2.INTER_AREA)
                for key, (cost, pts, votes, spread) in current.items():
                    mark = (frame, *key)
                    records[mark] = dict(frame=int(frame), track_id=key[0], run=key[1], joint=key[2],
                        xy=pts[0].tolist(), landmarks=pts.round(3).tolist(),
                        width=w, height=h, method='mediapipe_palm', crop_votes=votes,
                        crop_wrist_spread_px=round(spread, 2), body_guides=['source_pose'] if check_open else ['rtmpose', 'vitpose_h'],
                        body_wrist_confidences=[round(float(m[1, 2]), 3) for m in arms[key]],
                        max_normalized_body_distance=round(cost, 3))
                    if key in previous and 0 < frame-last_frame <= 4:
                        error = _link(prev_gray, gray, previous[key][1], pts, scale, check_open=check_open)
                        if error is not None:
                            other = (last_frame, *key)
                            links.setdefault(other, []).append((mark, error))
                            links.setdefault(mark, []).append((other, error))
                last_frame, previous, prev_gray = frame, current, gray
    finally:
        cap.release()
    result = []
    for key, neighbors in links.items():
        # Every returned position is directly measured, even near a run boundary.
        if len(neighbors) < 2 and not any(len(links[k]) >= 2 for k, _ in neighbors):
            continue
        row = records[key]
        row['flow_neighbors'] = [int(k[0]) for k, _ in neighbors]
        row['flow_errors_px'] = [error for _, error in neighbors]
        result.append(row)
    return sorted(result, key=lambda r: (r['frame'], r['track_id'], r['run'], r['joint']))


def measure(video, guides, directory, cancel=lambda: None):
    """Return directly observed wrist pixels on the video's zero-based native timeline."""
    try:
        from . import hand_runtime
        from .storage import atomic_json
    except ImportError:
        import hand_runtime
        from storage import atomic_json
    if not guides or not hand_runtime.python_path().is_file() or not hand_runtime.model_path().is_file():
        return []
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='wrist-observations-', dir=out) as temporary:
        job = Path(temporary)/'job.json'
        result = Path(temporary)/'observations.json'
        atomic_json(job, dict(video=str(video), model=str(hand_runtime.model_path()), guides=guides))
        with (out/'hand-observations.log').open('ab') as log:
            process = subprocess.Popen([str(hand_runtime.python_path()), '-E', '-s', '-B', str(Path(__file__).resolve()),
                str(job), str(result)], cwd=temporary, stdout=log, stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            try:
                while process.poll() is None:
                    cancel()
                    try:
                        process.wait(timeout=.3)
                    except subprocess.TimeoutExpired:
                        pass
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait()
        if process.returncode or not result.is_file():
            return []
        rows = json.loads(result.read_text('utf8'))
        atomic_json(out/'verified-hand-observations.json', dict(model_sha256=hand_runtime.HAND_MODEL_SHA256,
                    index_base=0, timebase='source_video', observations=rows))
        return rows


def _crop_handedness(net, image, polygon, wrist, endpoints):
    """Check that two mirrored model views describe the visible primary palm, not a held prop."""
    import cv2
    height,width=image.shape[:2]
    extent=max(width,height)
    direction=endpoints[1]-endpoints[0]
    span=np.linalg.norm(endpoints[1]-wrist)
    if span < .12*extent:
        return []
    direction=direction/max(1.,np.linalg.norm(direction))
    votes=[]
    seeds=[(1.10,.25,0.,1),(1.,.25,0.,1),(1.10,.34,-20.,0),(1.10,.34,20.,0)]
    views=list(dict.fromkeys([*seeds,*itertools.product((1.,1.10,1.22),(.25,.34),(-20.,0.,20.),(0,1))]))
    for i,(size,advance,angle,border) in enumerate(views):
        if i==len(seeds) and not votes:
            break
        radians=np.deg2rad(angle)
        co,si=np.cos(radians),np.sin(radians)
        up=np.array([co*direction[0]-si*direction[1],si*direction[0]+co*direction[1]])
        right=np.array([-up[1],up[0]])
        linear=np.stack((right,-up))*(224/(size*extent))
        center=wrist+advance*size*extent*up
        matrix=np.column_stack((linear,[112.,112.]-linear@center))
        crop=cv2.warpAffine(image,matrix,(224,224),borderMode=(cv2.BORDER_REPLICATE if border else cv2.BORDER_CONSTANT),
                            borderValue=(60,60,60))
        predictions=[]
        inverse=cv2.invertAffineTransform(matrix)
        for mirror in (False,True):
            view=cv2.flip(crop,1) if mirror else crop
            net.setInput(cv2.dnn.blobFromImage(view,1./255.,(224,224),swapRB=True))
            presence,label,points=net.forward(['Identity_1','Identity_2','Identity'])
            uv=points.reshape(21,3)[:,:2].copy()
            if mirror:
                uv[:,0]=223-uv[:,0]
            predictions.append((float(presence.item()),float(label.item()),uv@inverse[:,:2].T+inverse[:,2]))
        (p,s,a),(q,t,b)=predictions
        if (min(p,q)<.15 or np.sqrt(p*q)<.30 or (s>.5)==(t>.5) or min(max(s,1-s),max(t,1-t))<.72):
            continue
        palm=np.mean(a[[5,9,13,17]],axis=0)-a[0]
        if palm@direction<.5*np.linalg.norm(palm) or max(np.linalg.norm(a[0]-wrist),np.linalg.norm(b[0]-wrist))>.47*span:
            continue
        in_frame=((np.minimum(a,b)>0) & (np.maximum(a,b)<[width,height])).all(axis=1)
        inside=[j for j in (0,1,2,3,4,5,9,13,17) if in_frame[j] and all(
                cv2.pointPolygonTest(polygon,tuple(map(float,xy[j])),True)>-.018*extent for xy in (a,b))]
        if not {1,2}.issubset(inside) or not set(inside)&{5,9,13,17}:
            continue
        if np.median(np.linalg.norm(a[inside]-b[inside],axis=1))>.15*span:
            continue
        votes.append((int(s>.5),size,border,min(max(s,1-s),max(t,1-t))))
    return votes


def closeup_side(video, observations, cancel):
    """Use the released hand landmark model directly on the independently traced wrist ROI."""
    import cv2
    import io
    import zipfile
    try:
        from . import hand_runtime
        from .finger_worker import hand_model_buffer
    except ImportError:
        import hand_runtime
        from finger_worker import hand_model_buffer
    path=hand_runtime.model_path()
    if not path.is_file() or not hasattr(cv2.dnn,'readNetFromTFLite'):
        return {}
    try:
        with zipfile.ZipFile(io.BytesIO(hand_model_buffer(path))) as bundle:
            net=cv2.dnn.readNetFromTFLite(bundle.read('hand_landmarks_detector.tflite'))
    except (OSError,ValueError,KeyError,cv2.error,zipfile.BadZipFile):
        return {}
    try:
        with np.load(observations,allow_pickle=False) as data:
            indices,axes,wrists,rings=[data[k] for k in ('indices','axis_uv','wrist_uv','outline_uv')]
        if not len(indices) or axes.shape!=(len(indices),2,2) or wrists.shape!=(len(indices),2) or len(rings)!=len(indices):
            return {}
    except (OSError,ValueError,IndexError,KeyError,EOFError):
        return {}
    cap=cv2.VideoCapture(str(video))
    measured=[]
    try:
        for j in np.unique(np.rint(np.linspace(0,len(indices)-1,min(10,len(indices)))).astype(int)):
            cancel()
            cap.set(cv2.CAP_PROP_POS_FRAMES,int(indices[j]))
            ok,image=cap.read()
            if not ok:
                continue
            try:
                votes=_crop_handedness(net,image,np.float32(rings[j]),wrists[j],axes[j])
            except (cv2.error,ValueError,IndexError):
                continue
            if len(votes)<2:
                continue
            sides=[v[0] for v in votes]
            side=int(np.mean(sides)>.5)
            if np.mean(np.array(sides)==side)<.90:
                return {}
            measured.append((int(indices[j]),side,votes))
    finally:
        cap.release()
    if len(measured)<3 or len({side for _,side,_ in measured})!=1:
        return {}
    side=measured[0][1]
    support=[v for _,_,votes in measured for v in votes if v[0]==side]
    # The binary output of this pinned head is high on anatomical right in a
    # non-selfie source (calibrated with both right hands of the official test image).
    if len({v[1] for v in support})<2 or len({v[2] for v in support})<2 or np.median([v[3] for v in support])<.82:
        return {}
    return dict(side=side,side_source='source_thumb_and_palm',side_evidence=dict(
        method='verified cropped hand landmarks; bilateral image and horizontal-mirror agreement',
        source_local_frames=[f for f,_,_ in measured],agreeing_views=len(support),
        median_side_score=round(float(np.median([v[3] for v in support])),3),model_sha256=hand_runtime.HAND_MODEL_SHA256))


def _skin_views(video,observations):
    import cv2
    with np.load(observations,allow_pickle=False) as data:
        indices,axes,wrists,rings=[data[k] for k in ('indices','axis_uv','wrist_uv','outline_uv')]
    cap=cv2.VideoCapture(str(video)); views=[]
    try:
        for j in np.unique(np.rint(np.linspace(.10,.90,3)*(len(indices)-1)).astype(int)):
            cap.set(cv2.CAP_PROP_POS_FRAMES,int(indices[j]));ok,image=cap.read()
            if not ok:
                continue
            # Wrist texture is compared on a 360px canvas; bound the mask and its pixel coordinates for UHD clips.
            scale=min(1.,1280/max(image.shape[:2]))
            axis,wrist,ring=axes[j],wrists[j],rings[j]
            if scale<1.:
                image=cv2.resize(image,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
                axis,wrist,ring=axis*scale,wrist*scale,ring*scale
            d=axis[1]-axis[0];d=d/max(1.,np.linalg.norm(d));normal=np.array([-d[1],d[0]])
            mask=cv2.fillPoly(np.zeros(image.shape[:2],'uint8'),[ring.round().astype(int)],255)
            yy,xx=np.where(mask!=0);delta=np.column_stack([xx,yy])-wrist;section=delta[np.abs(delta@d)<3]@normal
            if len(section)<8 or np.ptp(section)<12:
                continue
            linear=np.stack([d,normal])*(115/np.ptp(section))
            M=np.column_stack((linear,[178.,134.]-linear@wrist))
            gray=cv2.cvtColor(cv2.warpAffine(image,M,(360,260)),cv2.COLOR_BGR2GRAY)
            gray=cv2.createCLAHE(2.,(6,6)).apply(gray).astype('float32')
            high=cv2.GaussianBlur(gray,(3,3),.6)-cv2.GaussianBlur(gray,(0,0),6)
            views.append((int(indices[j]),cv2.warpAffine(mask,M,(360,260)),high))
    finally:
        cap.release()
    return views


def _skin_match(a,b):
    """Compare spatially distributed, high-pass skin patches at a common scale/rotation."""
    import cv2
    _,am,ag=a;_,bm,bg=b
    best=(0.,0.,0)
    for scale,rotation in itertools.product((.65,.80,.95,1.10,1.25,1.40),(-12.,0.,12.)):
        warp=cv2.getRotationMatrix2D((178.,134.),rotation,scale)
        positive=cv2.warpAffine(ag,warp,(360,260));mask=cv2.warpAffine(am,warp,(360,260))
        matches=[]
        for y in range(78,185,16):
            for x in range(46,272,18):
                # Use only patches fully inside the limb. Glow, background, and the
                # cropped boundary cannot be identity correspondences on their own.
                region=np.s_[y-15:y+16,x-15:x+16]; patch=positive[region]
                if mask[region].min()<250 or patch.std()<3.:
                    continue
                sx,sy=max(0,x-63),max(0,y-57)
                scores=cv2.matchTemplate(bg[sy:y+58,sx:x+64],patch,cv2.TM_CCOEFF_NORMED)
                _,score,_,(u,v)=cv2.minMaxLoc(scores);u+=sx+15;v+=sy+15
                if score>=.48 and bm[v-15:v+16,u-15:u+16].min()>=230:
                    matches.append((u-x,v-y,score,x,y))
        if len(matches)<4:
            continue
        pts=np.array(matches); offsets=pts[:,:2]
        neighbors=np.linalg.norm(offsets[:,None]-offsets[None],axis=2)<6.
        agree=pts[neighbors[np.argmax(neighbors@pts[:,2])]]
        if np.linalg.norm(np.median(agree[:,:2],axis=0))>27.:
            continue
        cells=len({(int(x)//32,int(y)//28) for x,y in agree[:,3:]})
        median=float(np.median(agree[:,2]));spread=np.ptp(agree[:,3:],axis=0)
        support=cells*median*min(1.,float(spread.min())/35.)
        if support>best[0]:
            best=support,median,cells
    return best


def matching_wrist(previous_video,previous_obs,current_video,current_obs,cancel):
    """Transfer a measured side only for recurrent texture on the very same physical wrist."""
    import cv2
    try:
        first=_skin_views(previous_video,previous_obs)
        next_views=_skin_views(current_video,current_obs)
    except (cv2.error,OSError,ValueError,IndexError,KeyError):
        return None
    reflection=np.float32([[1,0,0],[0,-1,268]])
    matches=[]
    for source in first:
        for target in next_views:
            cancel()
            score,texture,cells=_skin_match(source,target)
            if score<4.4 or texture<.67 or cells<5:
                continue
            flipped=(target[0],*(cv2.warpAffine(v,reflection,(360,260)) for v in target[1:]))
            opposing,_,_=_skin_match(source,flipped)
            if score>1.42*max(1.,opposing):
                matches.append((source[0],target[0],round(score,2),round(opposing,2),round(texture,3),cells))
    if (len(matches)<3 or min(len({v[k] for v in matches}) for k in (0,1))<2):
        return None
    return dict(method='same skin texture across multiple source exposures; reflected alternative rejected',
                frame_pairs=matches)


if __name__ == '__main__':
    from storage import atomic_json
    job = json.loads(Path(sys.argv[1]).read_text('utf-8-sig'))
    atomic_json(sys.argv[2], _run(job['video'], job['guides'], job['model']))
