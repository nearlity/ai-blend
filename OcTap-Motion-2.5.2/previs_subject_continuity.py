"""Reobserve missing members of an established cast before per-person 3D fitting."""
from pathlib import Path
import numpy as np

if __package__:
    from .people_pose_recovery import overlap, supported
    from .person_tracking import visible_runs, _box_overlap as iou
else:
    from people_pose_recovery import overlap, supported
    from person_tracking import visible_runs, _box_overlap as iou


def _at(person, frame):
    for run in person['runs']:
        if run['first'] <= frame < run['end']:
            return np.asarray(run['boxes'][frame-run['first']], float)
    return None


def _origins(person):
    return set(map(str, person.get('source_ids', [person['id']])))


def _update(person):
    runs = person['runs']
    person.update(first=runs[0]['first'], end=runs[-1]['end'],
                  observed_frames=sum(sum(r['observed']) for r in runs))


def _group_window(people, history, width, height):
    """Spend a second pass only on clustered, small people with rejected tracks."""
    if len(people) < 3:
        return
    represented = set().union(*map(_origins, people))
    boxes, missed, group_frames = [], {}, 0
    for frame, rows in enumerate(history):
        group_frames += sum(str(r['id']) in represented for r in rows) >= 3
        for row in rows:
            if row.get('recovery'):
                continue
            if row['confidence'] >= .5:
                boxes.append(row['box'])
            if str(row['id']) not in represented:
                missed.setdefault(row['id'], set()).add(frame)
    if group_frames < 15 or len(boxes) < 30 or max(map(len, missed.values()), default=0) < 15:
        return
    b = np.asarray(boxes)
    scale = np.median(b[:, 3]-b[:, 1])
    if scale < 22 or np.quantile(b[:, 3]-b[:, 1], .85) > .36*height:
        return
    a, z = np.quantile(b, [.01, .99], axis=0)
    box = [a[0]-.75*scale, a[1]-1.5*scale, z[2]+.75*scale, z[3]+.5*scale]
    x, y, r, t = map(int, np.rint(np.clip(box, 0, [width, height, width, height])))
    if max(r-x, t-y) < .82*max(width, height):
        return x, y, r, t


def _observe(prepared, frames, window, detector, device, pose, cancel, *, brighten=False, occupied=()):
    """Return sparse, independent measurements in the unscaled tracking image."""
    import cv2
    x, y, r, t = window
    gamma = np.uint8(255*(np.arange(256)/255.)**.5)
    scale = 1 if brighten else min(3, max(1, round(768/max(r-x, t-y))))
    detector.reset_callbacks()
    detector.predictor = None
    cap = cv2.VideoCapture(str(prepared))
    result = {}
    try:
        previous = -1
        for f in frames:
            cancel()
            if f-previous > 6:
                cap.set(cv2.CAP_PROP_POS_FRAMES, f)
            else:
                for _ in range(previous+1, f):
                    if not cap.grab():
                        raise ValueError('人物遮挡复查解码不完整')
            ok, image = cap.read()
            if not ok:
                raise ValueError('人物遮挡复查解码不完整')
            previous = f
            image = image[y:t, x:r]
            if brighten:
                image = cv2.LUT(image, gamma)
            det = detector.predict(image, classes=[0], conf=.14, device=device,
                                   half=device == 0, verbose=False)[0].boxes
            if not len(det):
                continue
            boxes, scores = det.xyxy.cpu().numpy(), det.conf.cpu().numpy()
            if occupied:
                known = [b for p in occupied if (b := _at(p,f)) is not None]
                keep = [i for i,b in enumerate(boxes+[x,y,x,y]) if all(overlap(b,a) <= .55 for a in known)]
                if not keep:
                    continue
                boxes, scores = boxes[keep], scores[keep]
            enlarged = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            xy, confidence = pose(enlarged, bboxes=boxes*scale)
            result[f] = [dict(box=b.tolist(), confidence=float(s), pose=np.c_[p, c])
                         for b, s, p, c in zip(boxes+[x, y, x, y], scores, xy/scale+[x, y], confidence)]
    finally:
        cap.release()
    return result


def _paths(measured, people):
    """Associate in a single view, rejecting shared boxes and ambiguous continuations."""
    paths = []
    for f, rows in sorted(measured.items()):
        occupied = [box for p in people if (box := _at(p, f)) is not None]
        options = []
        for row in rows:
            box = np.asarray(row['box'])
            if (min(box[2:]-box[:2]) < 8 or box[3]-box[1] < 20
                    or any(overlap(box, b) > .55 for b in occupied)):
                continue
            strong = supported(np.asarray(row['pose']), box)
            options.append(dict(row, strong=strong))
        keep = []
        for row in sorted(options, key=lambda v: (v['strong'], v['confidence']), reverse=True):
            if all(overlap(row['box'], other['box']) < .60 for other in keep):
                keep.append(row)
        links = []
        for i, path in enumerate(paths):
            tick = next(reversed(path))
            if f-tick > 12:
                continue
            a = np.asarray(path[tick]['box'])
            for j, row in enumerate(keep):
                b = np.asarray(row['box'])
                scale = min(a[3]-a[1], b[3]-b[1])
                distance = np.linalg.norm((a[:2]+a[2:]-b[:2]-b[2:])*.5)/scale
                if (distance < .52 and .52 < (b[3]-b[1])/(a[3]-a[1]) < 1.92
                        and overlap(a, b) > .36):
                    links.append((iou(a,b)-.35*distance-.012*(f-tick), i, j))
        for j, row in enumerate(keep):
            matches = [(score, i) for score, i, k in links if j == k]
            if not matches:
                paths.append({f: row})
                continue
            best, i = max(matches)
            if all(best > score+.07 for score, a, b in links if (i == a) != (j == b)):
                paths[i][f] = row
    return paths


def _merge(person, additions):
    """Preserve measured flags and any existing per-frame boxes outside the gap."""
    samples = {run['first']+i: b for run in person['runs']
               for i, b in enumerate(run['boxes']) if run['observed'][i]}
    samples.update({f: v['box'] for f, v in additions.items()})
    run, = visible_runs(samples, max_gap=max(samples)-min(samples), min_frames=4)
    for previous in person['runs']:
        start = previous['first']-run['first']
        run['boxes'][start:start+len(previous['boxes'])] = previous['boxes']
    person['runs'] = [run]
    _update(person)


def _append(history, target, samples, reason):
    for f, row in samples.items():
        history[f].append(dict(id=int(target), box=row['box'], confidence=row['confidence'], recovery=reason))


def _prefixes(paths, people, history, clock):
    """Link a sparse fragment only to a single, near-identical entry."""
    proposals = []
    for path in paths:
        last = max(path)
        targets = [p for p in people if len(p['runs']) == 1 and 0 < p['first']-last <= 4
                   and iou(path[last]['box'], p['runs'][0]['boxes'][0]) > .68]
        if len(targets) != 1:
            continue
        person, = targets
        own = _origins(person)
        conflict = -1
        for f in range(min(path),last+1):
            positions = [r['box'] for r in history[f] if str(r['id']) in own]
            if positions:
                nearest = f if f in path else min(path, key=lambda t: abs(t-f))
                if any(iou(b,path[nearest]['box']) < .35 for b in positions):
                    conflict = f
        part = {f:r for f,r in path.items() if f > conflict}
        matches, same = set(), set()
        for f, row in part.items():
            for raw in history[f]:
                if iou(raw['box'], row['box']) > .65:
                    matches.add(clock[f])
                    if str(raw['id']) in own:
                        same.add(clock[f])
        if (len({clock[f] for f in part}) < 7 or len(matches) < 4 and len(same) < 2
                or sum(r['confidence'] >= .4 for r in part.values()) < 4
                or len(same) < 2 and not any(r['confidence'] >= .35 for f,r in part.items() if last-f <= 9)):
            continue
        proposals.append((person, part))
    accepted = []
    for person, samples in proposals:
        if sum(p is person for p,_ in proposals) != 1:
            continue
        first = person['first']
        run, = visible_runs({f:r['box'] for f,r in samples.items()}, max_gap=12, min_frames=4)
        if any(overlap(b, other) > .75 or iou(b, other) > .42 for f,b in enumerate(run['boxes'], run['first'])
               for p in people if (other := _at(p,f)) is not None):
            continue
        _merge(person, samples)
        new = {f:r for f,r in samples.items() if not any(str(d['id']) in _origins(person) for d in history[f])}
        _append(history, person['id'], new, 'group_entry')
        accepted.append(dict(native_id=person['id'], first=person['first'], end=first, frames=len(samples)))
    return accepted


def _crowd(people, history, measured, clock):
    report = []
    paths = _paths(measured, people)
    prefixes = _prefixes(paths, people, history, clock)
    next_id = max([int(p['id']) for p in people] + [int(r['id']) for rows in history for r in rows])+1
    used = set().union(*map(_origins, people))
    for path in sorted(paths, key=len, reverse=True):
        start, stop = min(path), max(path)+1
        if stop-start < 21 or len({clock[f] for f in path}) < 7:
            continue
        anchors = {clock[f] for f, row in path.items() if row['strong']}
        boxes = np.array([v['box'] for v in path.values()])
        scale = np.median(boxes[:,3]-boxes[:,1])
        # A logo can have a strong score for the entire shot. Require motion,
        # independent anatomical checks and agreement over multiple exposures.
        if (len(anchors) < 4 or sum(row['confidence'] >= .34 for row in path.values()) < 4
                or np.max(np.ptp(np.quantile(boxes, [.1,.9], axis=0), axis=0)) < .12*scale):
            continue
        run, = visible_runs({f:v['box'] for f,v in path.items()}, max_gap=12)
        if any(overlap(b, other) > .60 for f, b in enumerate(run['boxes'], start)
               for p in people if (other := _at(p, f)) is not None):
            continue
        # Reuse a rejected native ID only with several spatially unique matches.
        votes = {}
        for f, row in path.items():
            matches = [r for r in history[f] if str(r['id']) not in used
                       and iou(row['box'],r['box']) > .60]
            if len(matches) == 1:
                votes.setdefault(str(matches[0]['id']), set()).add(f)
        matching = [k for k,v in votes.items() if len({clock[f] for f in v}) >= 3]
        if len(matching) > 1:
            continue
        if matching:
            ident, = matching
        else:
            ident = str(next_id)
            next_id += 1
        used.add(ident)
        extra = {f:v for f,v in path.items() if not any(str(r['id']) == ident for r in history[f])}
        _append(history, ident, extra, 'group_crop')
        person = dict(id=ident, source_ids=[ident], runs=[run])
        _update(person)
        people.append(person)
        report.append(dict(native_id=ident, first=start, end=stop, detector_frames=len(path),
                           anatomical_frames=len(anchors), matched_native=len(votes.get(ident, ()))))
    return dict(entries=prefixes, added=report)


def _shared_intervals(people):
    """Look for the same two IDs before and after a detector collapse."""
    for person in people:
        if len(person['runs']) != 2 or len(_origins(person)) != 1:
            continue
        a, b = person['runs']
        lo, hi = a['end'], b['first']
        if not 16 <= hi-lo <= 45 or min(lo-a['first'], b['end']-hi) < 30:
            continue
        left, right = np.asarray(a['boxes'][-1]), np.asarray(b['boxes'][0])
        if iou(left, right) < .48:
            continue
        rivals = [p for p in people if p is not person and len(p['runs']) == 1
                  and len(_origins(p)) == 1 and p['first'] < lo and p['end'] > hi
                  and overlap(_at(p,lo-1),left) > .72 and overlap(_at(p,hi),right) > .22]
        if len(rivals) == 1:
            yield person, rivals[0], lo, hi


def _legs(row):
    p = np.asarray(row['pose'])[11:17]
    b = np.asarray(row['box'])
    # Upper bodies can be off screen. Verify connected legs on original pixels.
    valid = ((p[:,2] > .30) & (p[:,:2] >= b[:2]).all(1) & (p[:,:2] <= b[2:]).all(1))
    return (valid[2:].all() and valid[:2].any() and p[4:,2].min() > .45
            and p[4:,1].mean()-p[2:4,1].mean() > .14*(b[3]-b[1]))


def _split_pair(person, rival, lo, hi, measured, history, clock):
    """Fill one missing ID. The uninterrupted partner is a witness only."""
    own = _origins(person)
    if any(str(raw['id']) in own for f in range(lo, hi) for raw in history[f]):
        # An excluded fragment of this ID needs independent association first.
        return
    left, right = _at(person, lo-1), _at(person, hi)
    side = np.sign((right-_at(rival,hi))[[0,2]].sum())
    partner, = rival['runs']
    samples = {}
    for f, rows in sorted(measured.items()):
        if not lo <= f < hi or not partner['observed'][f-partner['first']]:
            continue
        common = _at(rival, f)
        expected = left+(right-left)*(f-lo+1)/(hi-lo+1)
        matches = []
        for row in rows:
            a = np.asarray(row['box'])
            if iou(a,expected) < .53 or row['confidence'] < .20 or not _legs(row):
                continue
            for mate in rows:
                b = np.asarray(mate['box'])
                if (mate['confidence'] < .30 or not _legs(mate) or overlap(a,b) > .46
                        or np.sign((a-b)[[0,2]].sum()) != side or overlap(common,b) < .72):
                    continue
                # Overlapping crops can still describe the very same pair of legs.
                feet = np.asarray(row['pose'])[15:17,0].mean()
                other_feet = np.asarray(mate['pose'])[15:17,0].mean()
                if side*(feet-other_feet) < .25*min(a[2]-a[0], b[2]-b[0]):
                    continue
                union = np.r_[np.minimum(a[:2],b[:2]), np.maximum(a[2:],b[2:])]
                if iou(common,union) > .64 or iou(common,b) > .72:
                    matches.append(row)
        if len(matches) == 1:
            samples[f] = matches[0]
    if (len({clock[f] for f in samples}) < 5 or len(samples)*6 < hi-lo
            or max(np.diff([lo-1,*samples,hi])) > 12
            or sum(supported(np.asarray(r['pose']),np.asarray(r['box'])) for r in samples.values()) < 3):
        return
    _merge(person, samples)
    _append(history, person['id'], samples, 'separated_pair')
    return dict(native_id=person['id'], other=rival['id'], first=lo, end=hi, frames=list(samples))


def _tracked_box(before, after, box):
    """Require coherent, reversible image measurements at the last few ticks."""
    import cv2
    x,y,r,t = np.rint(box).astype(int)
    w,h = r-x,t-y
    if min(w,h) < 12 or min(x,y,before.shape[1]-r,before.shape[0]-t) < 4:
        return
    mask = np.zeros_like(before)
    mask[y+2:t-4,x+round(.16*w):r-round(.16*w)] = 255
    points = cv2.goodFeaturesToTrack(before, 30, .03, 3, mask=mask, blockSize=3)
    if points is None or len(points) < 6:
        return
    options = dict(winSize=(9,9),maxLevel=1)
    moved, good, error = cv2.calcOpticalFlowPyrLK(before,after,points,None,**options)
    check, back, _ = cv2.calcOpticalFlowPyrLK(after,before,moved,None,**options)
    reliable = ((good[:,0] > 0) & (back[:,0] > 0) & (error[:,0] < 14)
                & (np.linalg.norm(check-points, axis=2)[:,0] < .7))
    if reliable.sum() < 4:
        return
    flow = (moved-points)[reliable,0]
    delta = np.median(flow, axis=0)
    inliers = np.linalg.norm(flow-delta,axis=1) < 1.5
    region = points[reliable,0][inliers]
    if (len(region) < 4 or np.ptp(region[:,1]) < .20*h or np.ptp(region[:,0]) < .12*w
            or np.linalg.norm(delta) > .25*w):
        return
    result = box+np.tile(delta, 2)
    if min(*result[:2],after.shape[1]-result[2],after.shape[0]-result[3]) < 2:
        return
    return result, len(region)


def _tails(prepared, people, history, cancel):
    import cv2
    n = len(history)
    choices = [p for p in people if len(p['runs']) == 1 and p['observed_frames'] >= 30
               and 0 < n-p['end'] <= 3]
    if not choices:
        return []
    cap = cv2.VideoCapture(str(prepared))
    images = {}
    try:
        start = min(p['end'] for p in choices)-1
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        for f in range(start, n):
            cancel()
            ok, image = cap.read()
            if not ok:
                return []
            images[f] = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    finally:
        cap.release()
    proposals = []
    for p in choices:
        box = _at(p,p['end']-1)
        samples = {}
        for f in range(p['end'], n):
            match = _tracked_box(images[f-1],images[f],box)
            if match is None:
                break
            box, inliers = match
            if any(overlap(box,b) > .50 for other in people if (b := _at(other, f)) is not None):
                break
            samples[f] = dict(box=box.tolist(), confidence=0., points=inliers)
        if n-1 in samples:
            proposals.append((p, samples))
    report = []
    for person, samples in proposals:
        if any(overlap(samples[f]['box'],others[f]['box']) > .50 for p,others in proposals
               if p is not person for f in samples.keys() & others.keys()):
            continue
        _merge(person,samples)
        _append(history,person['id'],samples,'bidirectional_image_track')
        report.append(dict(native_id=person['id'],first=min(samples),end=n,
                           inliers=[v['points'] for v in samples.values()]))
    return report


def supplement(prepared, people, history, width, height, detector, device, runtime, clock, cancel):
    if len(people) < 2 or len(history) < 30 or any(p.get('role_type') or p.get('edge_observations')
                                                or p.get('contact_pair_view') for p in people):
        return {}
    if clock is None or len(clock) != len(history):
        clock = range(len(history))
    window = _group_window(people, history, width, height)
    pairs = list(_shared_intervals(people))
    model_path = Path(runtime)/'models/checkpoints/rtmpose/rtmpose-m.onnx'
    report = {}
    if (window or pairs) and model_path.is_file():
        from rtmlib import RTMPose
        pose = RTMPose(str(model_path), device='cpu')
        if window:
            measured = _observe(prepared, range(0,len(history),3), window, detector,device,pose,cancel,occupied=people)
            report['group'] = dict(window=window, **_crowd(people, history, measured, clock))
        if pairs:
            if __package__:
                from .previs_dim_camera import inner_cuts
            else:
                from previs_dim_camera import inner_cuts
            cuts = inner_cuts(prepared, cancel)
            for person,rival,lo,hi in pairs:
                if any(lo <= cut <= hi for cut in cuts):
                    continue
                # Dense inspection is bounded to a short, already identified gap.
                measured = _observe(prepared, range(lo,hi), (0,0,width,height),
                                    detector,device,pose,cancel,brighten=True)
                event = _split_pair(person,rival,lo,hi,measured,history,clock)
                if event:
                    report.setdefault('separated_pairs', []).append(event)
    if window:
        tails = _tails(prepared,people,history,cancel)
        if tails:
            report['visible_tails'] = tails
    return report
