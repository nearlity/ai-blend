"""Attach measured frame-edge detections to an existing identity without changing its solved body run."""
import numpy as np


def _iou(a, b):
    a, b = np.asarray(a), np.asarray(b)
    common = np.maximum(0, np.minimum(a[2:], b[2:])-np.maximum(a[:2], b[:2])).prod()
    return float(common / max(1., (a[2:]-a[:2]).prod()+(b[2:]-b[:2]).prod()-common))


def _box(track, frame):
    for run in track['runs']:
        i = frame-run['first']
        if 0 <= i < len(run['boxes']) and run.get('observed', [])[i:i+1] == [True]:
            return np.asarray(run['boxes'][i], float)
    return None


def _edges(people, count, width, height):
    for person in people:
        if len(person['runs']) != 1 or person.get('role_type') or person.get('edge_observations'):
            continue
        run = person['runs'][0]
        if run['end']-run['first'] < .65*count:
            continue
        for anchor, end in ((run['first'], 0), (run['end']-1, count-1)):
            if not 3 <= abs(anchor-end) <= 19:
                continue
            box = _box(person, anchor)
            if box is None or not (box[1] < .045*height and box[3]-box[1] > .45*height
                    and box[2]-box[0] > .30*width and (box[0] < .07*width or box[2] > .93*width)):
                continue
            rivals = [p for p in people if p is not person]
            positions = []
            for p in rivals:
                b = _box(p, anchor)
                if b is not None and b[3]-b[1] >= .40*height:
                    positions.append((b[0]+b[2])*.5)
            if not positions:
                continue
            cx = (box[0]+box[2])*.5
            rival_x = min(positions, key=lambda x: abs(cx-x))
            if abs(cx-rival_x) >= .12*width:
                yield person, anchor, end, box, rival_x, rivals


def match(detections, silhouette, rivals):
    """A second box must fit the tracked silhouette and remain distinct from all represented rivals."""
    try:from .people_low_light import _overlap_smaller
    except ImportError:from people_low_light import _overlap_smaller
    best = None
    for box, confidence in detections:
        agreement = _iou(box, silhouette)
        if confidence < .40 or agreement < .70:
            continue
        if any(_iou(b, box) >= .31 or _overlap_smaller(b, silhouette) >= .58 for b in rivals):
            continue
        if best is None or (agreement, confidence) > (best[0], best[1]):
            best = agreement, confidence, box
    return best


def supplement(prepared, people, history, detector, device, width, height, cancel, native_fps=30):
    import cv2
    try:from .previs_crop_continuity import _trace
    except ImportError:from previs_crop_continuity import _trace
    count = len(history)
    if count < 30 or len(people) < 2:
        return []
    known = {str(i) for p in people for i in p.get('source_ids', [p['id']])}
    cap = None
    ready_detector = False
    proposals = []
    try:
        for person, anchor, end, box, rival_x, rivals in _edges(people, count, width, height):
            cancel()
            traced = _trace(prepared, anchor, end, box, rival_x, 30, (width, height), cancel)
            if traced is None:
                continue
            centers, bounds = traced
            step = 1 if end > anchor else -1
            hits = []
            for i, contour in enumerate(bounds[1:], 1):
                cancel()
                f = anchor+step*i
                other = [b for p in rivals if (b := _box(p, f)) is not None]
                if not other:
                    continue
                original = [(r['box'], r.get('confidence', 0.)) for r in history[f] if str(r['id']) not in known]
                hit = match(original, contour, other)
                method = 'tracker_fragment'
                if hit is None:
                    if cap is None:cap = cv2.VideoCapture(str(prepared))
                    cap.set(cv2.CAP_PROP_POS_FRAMES, f)
                    ok, img = cap.read()
                    if not ok:continue
                    if not ready_detector:
                        detector.reset_callbacks()
                        detector.predictor = None
                        ready_detector = True
                    left = 0 if (contour[0]+contour[2])*.5 < width*.5 else round(.32*width)
                    stop = min(width, left+round(.68*width))
                    det = detector.predict(img[:,left:stop], classes=[0], conf=.35, device=device,
                                           half=device == 0, verbose=False)[0].boxes
                    options = [(np.asarray(b)+[left,0,left,0], c)
                               for b,c in zip(det.xyxy.cpu().tolist(), det.conf.cpu().tolist())]
                    hit = match(options, contour, other)
                    method = 'overlapping_source_crop'
                if hit is not None:
                    agreement, confidence, measured = hit
                    hits.append(dict(frame=int(f), box=np.asarray(measured).round(3).tolist(),
                                     confidence=round(float(confidence),4), contour_iou=round(agreement,4), method=method))
            if len({round(h['frame']*native_fps/30) for h in hits}) < 3:
                continue
            # The continuous texture path must connect all matched exposures to this exact body.
            if max(abs(h['frame']-anchor) for h in hits) < 4:
                continue
            last = max(abs(h['frame']-anchor) for h in hits)+1
            record = dict(anchor=int(anchor), size=[width,height], frames=[int(anchor+step*i) for i in range(last)],
                          centers=np.asarray(centers[:last]).round(3).tolist(), contours=bounds[:last], detections=hits)
            proposals.append((person,record))
    finally:
        if cap is not None:cap.release()
    return _assign(proposals)


def _assign(proposals):
    """Simultaneous claims on the same missing figure are unresolved."""
    claims = {}
    ambiguous = set()
    for i,(person,record) in enumerate(proposals):
        for hit in record['detections']:
            others=claims.setdefault(hit['frame'],[])
            for j,ident,box in others:
                if ident!=person['id'] and _iou(box,hit['box'])>.55:
                    ambiguous.update((i,j))
            others.append((i,person['id'],hit['box']))
    reports=[]
    for i,(person,record) in enumerate(proposals):
        if i not in ambiguous:
            person.setdefault('edge_observations',[]).append(record)
            reports.append(dict(native_id=person['id'],anchor=record['anchor'],
                                source_detections=len(record['detections'])))
    return reports
