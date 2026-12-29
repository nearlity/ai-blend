"""Find image-supported people missed by upright tracking, including prone bodies.

Language observations request inspection; only detector/pose evidence creates a
track. Work on each uncovered image region, not just completely empty frames.
"""
from pathlib import Path
import numpy as np


def unrotate(points, turn, width, height):
    result = np.asarray(points).copy()
    x, y = result[..., 0].copy(), result[..., 1].copy()
    if turn == 1:
        result[..., 0], result[..., 1] = y, height - 1 - x
    elif turn == -1:
        result[..., 0], result[..., 1] = width - 1 - y, x
    return result


def source_box(box, turn, width, height):
    corners = unrotate(np.array([box[:2], box[2:]]), turn, width, height)
    return np.r_[corners.min(0), corners.max(0)]


def overlap(a, b):
    area = np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])).prod()
    return area / max(1., min(np.subtract(a[2:], a[:2]).prod(), np.subtract(b[2:], b[:2]).prod()))


def supported(points, box):
    """A face is optional for a back-facing/prone person; connected limbs are not."""
    p = np.asarray(points)
    good = (p[:, 2] >= .48) & np.isfinite(p).all(1)
    good &= (p[:, :2] >= box[:2]).all(1) & (p[:, :2] <= box[2:]).all(1)
    chains = ((5, 7, 9), (6, 8, 10), (5, 11, 13), (6, 12, 14), (11, 13, 15), (12, 14, 16))
    count = sum(good[list(chain)].all() for chain in chains)
    extent = max(np.subtract(box[2:], box[:2]))
    spread = np.linalg.norm(np.ptp(p[good, :2], axis=0)) if good.any() else 0.
    return bool(good[5:].sum() >= 5 and count >= 2 and spread > .22 * extent)


def _edge_entry(boxes, width, height):
    """Accept two measured boxes moving coherently from a screen edge."""
    corners=np.asarray(boxes,dtype=float)
    spans=corners[:,2:]-corners[:,:2]
    if not np.isfinite(corners).all() or (spans<20).any():
        return False
    areas=np.prod(spans,axis=1)
    ratios=areas[1:]/areas[:-1]
    if not ((ratios>=.65)&(ratios<=1.55)).all():
        return False
    if min(overlap(a,b) for a,b in zip(corners,corners[1:])) < .42:
        return False
    movement=np.diff((corners[:,:2]+corners[:,2:])*.5,axis=0)
    size=np.array([width,height])
    axis=int(np.argmax(abs(movement.sum(axis=0)/size)))
    shift=movement[:,axis]
    if not ((abs(shift)>=.08*spans[:-1,axis])&(abs(shift)<=.68*spans[:-1,axis])).all():
        return False
    return bool((shift>0).all() and corners[0,axis]<=.04*size[axis] or
                (shift<0).all() and corners[0,2+axis]>=.96*size[axis])


def _recover_entries(prepared, history, detector, device, cancel):
    import cv2

    first={}
    for f,rows in enumerate(history):
        for row in rows:
            first.setdefault(row['id'],(f,row))
    starts=[(f,row) for f,row in first.values() if f>=2 and f+1<len(history)
            and row.get('recovery')=='confirmed_boundary' and not (history[f-1] or history[f-2])
            and any(r['id']==row['id'] and not r.get('recovery') and r['confidence']>=.55 for r in history[f+1])]
    if not starts:
        return []
    cap=cv2.VideoCapture(str(prepared))
    width,height=[int(cap.get(k)) for k in (cv2.CAP_PROP_FRAME_WIDTH,cv2.CAP_PROP_FRAME_HEIGHT)]
    accepted=[]
    try:
        for f,anchor in starts:
            if history[f-1] or history[f-2]:
                continue
            images=[]
            for frame in (f-2,f-1):
                cancel()
                cap.set(cv2.CAP_PROP_POS_FRAMES,frame)
                ok,image=cap.read()
                if not ok:raise ValueError('人物入画复查解码不完整')
                images.append(image)
            shots=detector.predict(images,classes=[0],conf=.18,device=device,half=device==0,verbose=False)
            samples=[list(zip(r.boxes.xyxy.cpu().numpy(),r.boxes.conf.cpu().numpy())) for r in shots]
            paths=[(a,b) for a in samples[0] for b in samples[1]
                   if _edge_entry([a[0],b[0],anchor['box']],width,height)]
            if len(paths)!=1:
                continue
            for t,(box,score) in enumerate(paths[0],f-2):
                history[t].append(dict(id=anchor['id'],box=box.tolist(),confidence=.51,
                                       recovery='confirmed_edge_entry',raw_confidence=float(score)))
            accepted.append(dict(target=anchor['id'],first=f-2,end=f,observed=[f-2,f-1],boundary=True))
    finally:
        cap.release()
    return accepted


def _ambiguous_crowd_body(observed, boxes, poses, history):
    """A sliver of another head is not proof of a second full-body path.

    Only reject weak proposals when the predicted torso itself is shared
    with an established, independently observed neighbour. Sparse sampling
    alone is expected for the discovery sweep, e.g. a prone body.
    """
    if len(observed) < 5:
        return False
    confidence = np.array([poses[f]['detector_confidence'] for f in observed])
    if confidence.max() >= .55 or np.median(confidence) >= .42:
        return False
    ambiguous = 0
    for f in observed:
        established = [r['box'] for r in history[f] if not r.get('recovery') and r['confidence'] >= .50]
        if len(established) < 3:
            continue
        candidate = np.asarray(boxes[f], float)
        w, h = candidate[2:]-candidate[:2]
        if h < 1.6*w or w <= 0:
            continue
        xy = np.asarray(poses[f]['points'])[[5, 6, 11, 12]]
        for neighbour in established:
            other = np.asarray(neighbour, float)
            if not (.70*h < other[3]-other[1] < 1.45*h and overlap(candidate, other) > .30):
                continue
            shared = ((xy[:, :2] >= other[:2]) & (xy[:, :2] <= other[2:])).all(1)
            if np.sum(shared & (xy[:, 2] >= .48)) >= 2:
                ambiguous += 1
                break
    return ambiguous >= .65*len(observed)


def recover(prepared, history, detector, device, runtime, cancel, *, semantic=None):
    import cv2
    from rtmlib import RTMPose
    from person_tracking import visible_runs
    from storage import atomic_json
    model_path = Path(runtime) / 'models/checkpoints/rtmpose/rtmpose-m.onnx'
    if not model_path.is_file() or len(history) < 15:
        return {}
    # Reuse the local detector after its tracking generator has finished.
    detector.predictor = None
    detector.reset_callbacks()
    pose = RTMPose(str(model_path), device='cuda' if device == 0 else 'cpu')
    cap = cv2.VideoCapture(str(prepared))
    width, height = [int(cap.get(k)) for k in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT)]
    n = len(history)
    from person_tracking import build_tracks
    known = [[row['box'] for row in rows] for rows in history]
    # Detection gaps already bounded by a continuous track are occupied.
    # Rediscovering the same body there would create an overlapping third actor.
    for person in build_tracks(history, width, height):
        for run in person['runs']:
            for offset, box in enumerate(run['boxes']):
                known[run['first']+offset].append(box)
    count = np.array([len(rows) for rows in history])
    # Short gaps and losses beside another actor deserve the same inspection.
    from scipy.ndimage import maximum_filter1d
    deficit = count < maximum_filter1d(count, size=181, mode='nearest')
    lying = any('lying' in str(e).lower() or 'fall' in str(e).lower()
                for e in [(semantic or {}).get('entities', []), (semantic or {}).get('temporal_observations', [])])
    next_id = max((int(r['id']) for rows in history for r in rows), default=0) + 1
    proposals, active = {}, {}
    measured = {}
    checks = 0
    try:
        for f in range(0, n, 3):
            cancel()
            # A sparse discovery sweep also finds a cropped entrance with no
            # existing identity. Densify only where the source count dropped.
            if not deficit[f] and not lying and f % 15:
                continue
            cap.set(cv2.CAP_PROP_POS_FRAMES, f)
            ok, im = cap.read()
            if not ok:
                raise ValueError('补查人物时视频解码不完整')
            views = [im, cv2.rotate(im, cv2.ROTATE_90_CLOCKWISE), cv2.rotate(im, cv2.ROTATE_90_COUNTERCLOCKWISE)]
            results = detector.predict(views, classes=[0], conf=.18, device=device, half=device == 0, verbose=False)
            candidates = []
            detections = []
            for turn, view, result in zip((0, 1, -1), views, results):
                for box, confidence in zip(result.boxes.xyxy.cpu().numpy(), result.boxes.conf.cpu().numpy()):
                    original = source_box(box, turn, width, height)
                    original[[0, 2]] = original[[0, 2]].clip(0, width)
                    original[[1, 3]] = original[[1, 3]].clip(0, height)
                    if any(overlap(original, box) > .65 for box in known[f]):
                        continue
                    detections.append((turn, view, box, original, float(confidence)))
            for turn, view, box, original, confidence in detections:
                    witnesses = [d for d in detections if d[0] != turn and overlap(original,d[3]) > .78
                                 and .65 < np.prod(original[2:]-original[:2])/max(1.,np.prod(d[3][2:]-d[3][:2])) < 1.54]
                    xy, score = pose(view, bboxes=[box])
                    points = np.c_[unrotate(xy[0], turn, width, height), score[0]]
                    checks += 1
                    # Person presence and an articulable skeleton are different
                    # observations. A back-facing or cropped body must not vanish
                    # just because this pose estimator cannot resolve its joints.
                    if supported(points, original) or confidence >= .70 or witnesses:
                        candidates.append((float(score[0, 5:].mean()), original, points, float(confidence), turn))
            kept = []
            for candidate in sorted(candidates, key=lambda c: -c[0]):
                if all(overlap(candidate[1], other[1]) < .55 for other in kept):
                    kept.append(candidate)
            used = set()
            for quality, box, points, confidence, turn in kept:
                links = []
                for ident, (last, previous) in active.items():
                    if ident in used or f - last > 18:
                        continue
                    common = overlap(box, previous)
                    distance = np.linalg.norm((box[:2]+box[2:]-previous[:2]-previous[2:])/2)
                    span = max(np.linalg.norm(box[2:]-box[:2]), np.linalg.norm(previous[2:]-previous[:2]))
                    if common > .25 and distance < .5*span:
                        links.append((common-distance/max(1,span), ident))
                ident = max(links)[1] if links else next_id
                if not links:
                    next_id += 1
                used.add(ident); active[ident] = (f, box)
                proposals.setdefault(ident, {})[f] = box.tolist()
                measured.setdefault(ident, {})[f] = dict(points=points.tolist(), detector_confidence=confidence, turn=turn)
    finally:
        cap.release()
    accepted = []
    uncertain = []
    used_observations = set()
    for ident, frames in proposals.items():
        runs = visible_runs(frames, max_gap=15, min_frames=15)
        for run in runs:
            observed = [f for f in frames if run['first'] <= f < run['end']]
            # At least five independent source frames, not one hallucinated box.
            if len(observed) < 5:
                continue
            attachments = set()
            for f in (observed[0],observed[-1]):
                box = frames[f]
                for k in range(max(0,f-9),min(n,f+10)):
                    for row in history[k]:
                        other=np.asarray(row['box'])
                        ratio=np.prod(np.subtract(box[2:],box[:2]))/max(1.,np.prod(other[2:]-other[:2]))
                        if row['confidence'] >= .5 and .65 < ratio < 1.54 and overlap(box,other) > .78:
                            attachments.add(int(row['id']))
            target = next(iter(attachments)) if len(attachments)==1 else ident
            if target == ident and _ambiguous_crowd_body(observed, frames, measured[ident], history):
                uncertain.append(dict(id=ident, first=run['first'], end=run['end'], observed=observed,
                                      reason='weak_shared_torso'))
                continue
            for f in observed:
                history[f].append(dict(id=target, box=frames[f], confidence=.51,
                    recovery='detector_and_connected_pose', raw_confidence=measured[ident][f]['detector_confidence']))
                used_observations.add((ident,f))
            accepted.append(dict(id=ident, target=target, first=run['first'], end=run['end'], observed=observed))
    # A strongly detected final exposure can continue a known identity even
    # when there are too few remaining frames to establish a new track.
    for ident, frames in proposals.items():
        for f, box in frames.items():
            if (ident,f) in used_observations or measured[ident][f]['detector_confidence']<.55:continue
            nearby=set()
            for k in range(max(0,f-2),min(n,f+3)):
                if k==f:continue
                for row in history[k]:
                    if row.get('recovery') or row['confidence']<.5:continue
                    ratio=np.prod(np.subtract(box[2:],box[:2]))/max(1.,np.prod(np.subtract(row['box'][2:],row['box'][:2])))
                    if .8<ratio<1.25 and overlap(box,row['box'])>.85:nearby.add(int(row['id']))
            if len(nearby)==1:
                target=next(iter(nearby))
                history[f].append(dict(id=target,box=box,confidence=.51,recovery='confirmed_boundary',raw_confidence=measured[ident][f]['detector_confidence']))
                accepted.append(dict(id=ident,target=target,first=f,end=f+1,observed=[f],boundary=True))
    edge_entries=_recover_entries(prepared,history,detector,device,cancel)
    recorded = {r['id'] for r in accepted + uncertain}
    report = dict(policy='per_region_pose_recovery_v1', pose_checks=checks, accepted=accepted,edge_entries=edge_entries,
                  semantic_requests=bool(semantic), observations={str(k):v for k,v in measured.items() if k in recorded})
    if uncertain:
        report['uncertain'] = uncertain
    atomic_json(Path(prepared).parent/'people-pose-recovery.json', report)
    return {k:v for k,v in report.items() if k != 'observations'}
