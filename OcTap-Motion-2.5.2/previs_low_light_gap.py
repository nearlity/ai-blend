"""Recover source-visible faces next to a known, partial dark-shot actor."""
from pathlib import Path

import cv2
import numpy as np


def _modules():
    try:
        from . import previs_dim_faces as faces
        from .previs_short_face import _follow
        from .runtime import runtime_root
    except ImportError:
        import previs_dim_faces as faces
        from previs_short_face import _follow
        from runtime import runtime_root
    return faces, _follow, runtime_root


def _votes(image, center, width, detector, faces):
    h, w = image.shape[:2]
    views = [(image, 0, 0, 1.)]
    for extent in (2.1, 3.6):
        lo = np.maximum(np.floor(center - width*extent).astype(int), 0)
        hi = np.minimum(np.ceil(center + width*extent).astype(int), [w,h])
        crop = image[lo[1]:hi[1], lo[0]:hi[0]]
        if not crop.size:
            continue
        scale = 294/max(crop.shape[:2])
        views.append((cv2.resize(crop, None, fx=scale, fy=scale,
                                 interpolation=cv2.INTER_CUBIC), *lo, scale))
    bands = ([], [])
    for crop, x, y, scale in views:
        for found, look in zip(bands, (crop, cv2.LUT(crop, faces.LIFT))):
            for row in faces._detect(detector, look):
                face = row.copy()
                face[:2] = face[:2]/scale + [x,y]
                face[2] /= scale
                if (.40*width < face[2] < 2.5*width and
                        np.linalg.norm(face[:2]-center) < 2.8*width):
                    found.append(face)
    joined = []
    for a in bands[0]:
        if a[-1] < .63:
            continue
        matches = [b for b in bands[1] if b[-1] >= .62 and
                   np.linalg.norm(b[:2]-a[:2]) < .24*a[2] and .71 < b[2]/a[2] < 1.39]
        if matches:
            joined.append((min(a[-1],max(b[-1] for b in matches)),a))
    ordered = []
    for _, face in sorted(joined, key=lambda row: -row[0]):
        if all(np.linalg.norm(face[:2]-other[:2]) > .4*face[2] for other in ordered):
            ordered.append(face)
    return ordered[0] if len(ordered) == 1 else None


def _round_trip(before, after, face, follow):
    nxt = follow(before, after, face[:4])
    if nxt is None:
        return None
    back = follow(after, before, nxt)
    if (back is None or np.linalg.norm(back[:2]-face[:2]) > .18*face[2] or
            abs(np.log(back[2]/face[2])) > .19):
        return None
    row = face.copy()
    row[:4] = nxt
    return row


def _linked_faces(a, b, proposals, grays, follow):
    for start, stop in ((a,b),(b,a)):
        row = proposals[start][0]
        target = proposals[stop][0]
        step = 1 if stop > start else -1
        for frame in range(start+step,stop+step,step):
            row = _round_trip(grays[frame-step], grays[frame], row, follow)
            if row is None:
                break
        if (row is not None and np.linalg.norm(row[:2]-target[:2]) < .32*target[2]
                and abs(np.log(row[2]/target[2])) < .48):
            return True
    return False


def _attached_faces(proposals, verified, grays, follow, fps):
    attached = set(verified)
    frontier = set(verified)
    while frontier:
        new = set()
        for f in proposals.keys()-attached:
            if any(abs(f-k) <= max(2, round(.22*fps))
                   and _linked_faces(k,f,proposals,grays,follow) for k in frontier):
                new.add(f)
        attached.update(new)
        frontier = new
    return attached


def _posed(points):
    return (points is not None and (points[:5,2] > .28).sum() >= 2
            and (points[5:13,2] > .28).sum() >= 2)


def _face_supported(points):
    return points is not None and np.count_nonzero(points[:5,2] >= .30) >= 4


def _independent_exposures(group, samples, grays):
    distinct = []
    for f in group:
        face, points, _ = samples[f]
        if not (_posed(points) or _face_supported(points)):
            continue
        if not distinct:
            distinct.append(f)
            continue
        previous = distinct[-1]
        other=samples[previous][0]
        # Transcodes may repeat a source exposure with slightly different codec noise.
        x, y = np.rint(face[:2]).astype(int)
        r = max(5,round(.6*face[2]))
        a = grays[f][max(0,y-r):y+r+1,max(0,x-r):x+r+1]
        b = grays[previous][max(0,y-r):y+r+1,max(0,x-r):x+r+1]
        if a.size and a.shape == b.shape and (np.abs(a.astype(float)-b).mean()>=1.25 or
                                              np.linalg.norm(face[:2]-other[:2])>=.09*face[2]):
            distinct.append(f)
    return distinct


def _windows(active):
    edge = np.diff(np.r_[False,~active,False].astype(int))
    return zip(np.flatnonzero(edge == 1), np.flatnonzero(edge == -1))


def _nearby_windows(active, known, fps):
    nearby = np.zeros(len(active), dtype=bool)
    radius = round(.55*fps)
    for f in known:
        nearby[max(0,f-radius):min(len(active),f+radius+1)] = True
    return _windows(active | ~nearby)


def _source_anchors(actors, count, fps):
    active = np.zeros(count, bool)
    known = {}
    for actor in actors:
        with np.load(actor['data'], allow_pickle=False) as data:
            ticks = data['indices']
        with np.load(actor['low_light_pose'], allow_pickle=False) as raw:
            keypoints = raw['keypoints']
        if (ticks.ndim != 1 or not np.issubdtype(ticks.dtype, np.integer)
                or keypoints.ndim != 3 or keypoints.shape[1:] != (17,3)):
            return None
        for f in ticks:
            if not 0 <= f < count:
                return None
            active[f] = True
            prepared_index = round(f*30/fps)
            if not 0 <= prepared_index < len(keypoints):
                continue
            face = keypoints[prepared_index,:5]
            good = face[:,2] > .33
            eyes = face[1:3]
            if good.sum() < 2 or eyes[:,2].min() < .30:
                continue
            width = 2.6*np.linalg.norm(eyes[0,:2]-eyes[1,:2])
            if width >= 12:
                known[int(f)] = (np.median(face[good,:2],axis=0), width)
    return active, known


def recover(shot, folder, out, source, fps, cancel):
    actors = shot['actors']
    if (not actors or any(not a.get('low_light_pose') or a.get('schematic') for a in actors)
            or len({(a['id'],a.get('color_id')) for a in actors}) != 1):
        return []
    if (not np.isfinite(fps) or fps <= 0 or shot['end'] <= shot['first']
            or any(not Path(a['low_light_pose']).is_file() for a in actors)):
        return []
    count = shot['end'] - shot['first']
    anchors = _source_anchors(actors, count, fps)
    if anchors is None:
        return []
    active, known = anchors
    if len(known) < max(3, round(.15*fps)) or active.all():
        return []
    faces, follow, runtime_root = _modules()
    model = runtime_root()/'models/checkpoints/rtmpose/rtmpose-m.onnx'
    if not model.is_file() or not faces.MODEL.is_file() or not hasattr(cv2,'FaceDetectorYN'):
        return []
    from rtmlib import RTMPose
    detector = faces._face_detector()
    pose = RTMPose(str(model),device='cpu')
    cap = cv2.VideoCapture(str(source))
    output = []
    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if min(width,height) <= 0:
            return []
        # People preparation preserves source pixel dimensions, rounding odd sides down to even.
        # Limit the decoded working window and put every accepted measurement back into source pixels.
        scale = min(1.,960/max(width,height))
        known = {f:(center*scale,span*scale) for f,(center,span) in known.items()}
        for left, right in _nearby_windows(active, known, fps):
            lo = max(left, min(known)-round(.5*fps))
            hi = min(right, max(known)+round(.5*fps)+1)
            if hi <= lo:
                continue
            # Include original, independently solved exposures at either edge to establish identity.
            begin = max(0,lo-round(.25*fps))
            end = min(count,hi+round(.25*fps))
            images = {}
            cap.set(cv2.CAP_PROP_POS_FRAMES, shot['first']+begin)
            for f in range(begin,end):
                cancel()
                ok,im = cap.read()
                if not ok:
                    break
                images[f] = im if scale == 1. else cv2.resize(im,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
            if len(images) != end-begin:
                continue
            grays = {f:cv2.cvtColor(im,cv2.COLOR_BGR2GRAY) for f,im in images.items()}
            proposals = {}
            step = max(1,round(fps/15))
            native = set(known).intersection(range(begin,end))
            verified = set()
            for f in range(begin,end):
                if (f-lo)%step and f not in (lo-1,hi):
                    continue
                nearest = min(known, key=lambda x:abs(x-f))
                if abs(nearest-f) > .55*fps:
                    continue
                center, width = known[nearest]
                face = _votes(images[f],center,width,detector,faces)
                if face is None:
                    continue
                body = faces._sample_body(images[f],face,pose)
                if active[f] and (f not in native or np.linalg.norm(face[:2]-known[f][0]) > .55*face[2]):
                    continue
                proposals[f] = (face,body,'direct')
                if f in native:
                    verified.add(f)
            if not verified:
                continue
            # Walk from an established identity, or a nearby directly detected face
            # that agrees with that identity. Never count duplicate video exposures as votes.
            samples = {}
            for f in sorted(proposals):
                face,body,_ = proposals[f]
                near = min(verified,key=lambda x:abs(x-f))
                anchor = proposals[near][0]
                if (abs(f-near) > .52*fps or np.linalg.norm(face[:2]-anchor[:2]) > 1.65*max(anchor[2],face[2])):
                    continue
                if active[f] or _posed(body):
                    samples[f] = proposals[f]
            attached = _attached_faces(samples, verified, grays, follow, fps)
            samples = {f:sample for f,sample in samples.items() if f in attached}
            direct_keys = list(samples)
            for start in direct_keys:
                seed,_,_ = samples[start]
                for direction in (-1,1):
                    current = seed
                    for dist in range(1,max(3,round(.32*fps))+1):
                        f = start+direction*dist
                        prev = f-direction
                        if f not in images:
                            break
                        face = _round_trip(grays[prev],grays[f],current,follow)
                        if face is None:
                            break
                        current = face
                        candidate = proposals.get(f)
                        if candidate:
                            if np.linalg.norm(candidate[0][:2]-face[:2]) > .38*face[2]:
                                break
                            current = candidate[0]
                        if f in samples:
                            continue
                        if active[f] or not lo <= f < hi:
                            continue
                        body = candidate[1] if candidate else faces._sample_body(images[f],face,pose)
                        if not (_posed(body) or (active[start] and _face_supported(body))):
                            continue
                        samples[f] = (current,body,'direct' if candidate else 'flow')
            # Interpolate only between nearby exposures of the same verified face.
            result = sorted(f for f in samples if lo<=f<hi)
            groups=[]
            for f in result:
                if not groups or f-groups[-1][-1] > max(2,round(.10*fps)):
                    groups.append([])
                groups[-1].append(f)
            for group in groups:
                if len(_independent_exposures(group, samples, grays)) < 2:
                    continue
                output.append((group,{f:samples[f] for f in group}))
        if not output:
            return []
        with np.load(Path(__file__).with_name('base-bodies.npz'), allow_pickle=False) as data:
            bodies={k:data[k] for k in ('joints','vertices')}
        with np.load(shot['camera'],allow_pickle=False) as data:
            cams=data['camera_to_world']
            ks=(data['intrinsics_frames'] if 'intrinsics_frames' in data else
                np.broadcast_to(data['intrinsics'],(count,3,3)))
        out.mkdir(parents=True,exist_ok=True)
        recovered=[]
        for serial,(ticks,samples) in enumerate(output):
            item = {'track': [], 'samples': []}
            for f in ticks:
                face, points, _ = samples[f]
                face = face.copy()
                face[:3] /= scale
                item['track'].append((f, face))
                if points is not None:
                    points = points.copy()
                    points[:,:2] /= scale
                    item['samples'].append((f, points))
            actor=faces._bake(out,item,serial,int(actors[0].get('color_id',actors[0]['id'])),bodies,cams,ks,fps)
            actor['id']=actors[0]['id']
            actor['low_light_gap']=True
            actor['quality'].update(source='visible face beside existing low-light track',
                                    source_face_frames=sum(samples[f][2]=='direct' for f in ticks),
                                    confirmed_exposures=[int(f) for f in ticks if samples[f][2]=='direct'],
                                    flow_exposures=[int(f) for f in ticks if samples[f][2]=='flow'])
            recovered.append(actor)
        return recovered
    finally:
        cap.release()

