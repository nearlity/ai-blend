"""Recover short, source-backed foreground tracks crossing a fast camera pan.

The half-second admission rule is useful in ordinary shots. During a pan a
person can cross the whole view in less time. Never join the people on the two
sides of the gap. Reuse the rejected detections and check neighbouring pixels
before handing each independent track to the normal pose and body solvers.
"""
import numpy as np

if __package__:
    from .people_pose_recovery import overlap
    from .person_tracking import visible_runs
else:
    from people_pose_recovery import overlap
    from person_tracking import visible_runs


def pan_crops(boxes, filtered, width, height):
    """Keep measured centres, smoothing crop extent only within the image."""
    center = (boxes[:,:2] + boxes[:,2:])*.5
    radius = (filtered[:,2:] - filtered[:,:2])*.5
    extent = (boxes[:,2:] - boxes[:,:2])*.5
    room = np.minimum(center, np.array([width,height], dtype=boxes.dtype)-center)
    radius = np.minimum(np.clip(radius, .9*extent, 1.1*extent), room)
    return np.column_stack((center-radius, center+radius))


def _windows(people, history, fps):
    count = np.zeros(len(history), int)
    for person in people:
        for run in person['runs']:
            count[run['first']:run['end']] += 1
    reach = round(.5*fps)
    for lo, hi in np.flatnonzero(np.diff(np.r_[False, count == 0, False])).reshape(-1, 2):
        if lo == 0 or hi == len(count) or hi-lo > fps:
            continue
        left = count[max(0, lo-reach):lo]
        right = count[hi:hi+reach]
        if min(np.sum(left >= 3), np.sum(right >= 3)) < max(3, round(.15*fps)):
            continue
        if sum(bool(rows) for rows in history[lo:hi]) >= .5*(hi-lo):
            yield int(lo), int(hi)


def _read(video, start, end, width, height, cancel):
    import cv2
    cap = cv2.VideoCapture(str(video))
    images = {}
    try:
        if start and not cap.set(cv2.CAP_PROP_POS_FRAMES, start):
            return
        for tick in range(start, end):
            cancel()
            ok, image = cap.read()
            if not ok or image.shape[:2] != (height, width):
                return
            scale = min(1., 512/max(width, height))
            images[tick] = (cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                            if scale < 1 else image)
    finally:
        cap.release()
    return images


def _motion(a, b):
    """Reversible upper-image displacement. A cut is not a pan."""
    import cv2
    h, w = a.shape
    x, y = round(.32*w), round(.08*h)

    def locate(source, target):
        patch = source[y:round(.44*h), x:w-x]
        if patch.std() < 7:
            return 0., None
        scores = cv2.matchTemplate(target[:round(.75*h)], patch, cv2.TM_CCOEFF_NORMED)
        _, score, _, pos = cv2.minMaxLoc(scores)
        return score, np.subtract(pos, (x, y))

    q, u = locate(a, b)
    r, v = locate(b, a)
    if min(q, r) >= .53 and np.linalg.norm(u+v) < .055*w:
        return (u-v)*.5


def _track(a, b, box, shift):
    """Check a head/torso template in both directions around the measured pan."""
    import cv2
    h, w = a.shape[:2]
    bw, bh = box[2:]-box[:2]
    start = np.rint(box[:2] + [.17*bw, .055*bh]).astype(int)
    size = np.rint([.66*bw, .54*bh]).astype(int)
    if min(size) < 8:
        return
    margin = np.rint([.12*w, .20*bh]).astype(int)

    def locate(src, dst, at, motion):
        x, y = at
        patch = src[y:y+size[1], x:x+size[0]]
        if np.mean(patch.std(axis=(0,1))) < 8.:
            return
        predicted = at + np.rint(motion).astype(int)
        left, top = np.maximum(0, predicted-margin)
        right, bottom = np.minimum([w,h], predicted+size+margin)
        if right-left < size[0] or bottom-top < size[1]:
            return
        roi = dst[top:bottom, left:right]
        scores = cv2.matchTemplate(roi, patch, cv2.TM_CCOEFF_NORMED)
        _, score, _, pos = cv2.minMaxLoc(scores)
        if score < .62:
            return
        u, v = np.add(pos, (left,top))
        match = dst[v:v+size[1], u:u+size[0]]
        if cv2.absdiff(patch, match).mean() <= 32.:
            return np.array([u,v])

    found = locate(a, b, start, shift)
    if found is None:
        return
    check = locate(b, a, found, -shift)
    if check is None or np.linalg.norm(check-start) > max(2., .08*bw):
        return
    target = box + np.tile(found-start, 2)
    clipped = np.clip(target, 0., [w,h,w,h])
    if clipped[2]-clipped[0] >= .74*bw and clipped[3]-clipped[1] >= .83*bh:
        return clipped


def _paths(history, images, shifts, occupied, origins, scale, lo, hi, fps):
    """Split recycled tracker IDs before checking the short boundary exposures."""
    h, w = images[lo].shape[:2]
    groups = {}
    for f in images:
        for row in history[f]:
            key = str(row['id'])
            if key in origins or row.get('recovery') or row['confidence'] < .45:
                continue
            b = np.clip(np.asarray(row['box'])*scale, 0., [w,h,w,h])
            bw, bh = b[2:]-b[:2]
            if (bh < .26*h or not .12*bh < bw < .9*bh
                    or any(overlap(b, other) > .65 for other in occupied[f])):
                continue
            paths = groups.setdefault(key, [])
            previous = paths[-1].get(f-1) if paths else None
            shift = shifts.get(f)
            if previous is not None and shift is not None:
                step = (b-previous).reshape(2,2).mean(0) - shift
                size = previous[3]-previous[1]
                if .68*size < bh < 1.45*size and abs(step[0]) < .13*w and abs(step[1]) < .24*bh:
                    paths[-1][f] = b
                    continue
            paths.append({f:b})
    for key, paths in groups.items():
        for boxes in paths:
            if len(boxes) < 2 or max(boxes) < lo-2 or min(boxes) > hi+1:
                continue
            direct = sorted(boxes)
            if len(direct) == 2:
                first, last = direct
                check = _track(images[first], images[last], boxes[first], shifts[last])
                if check is None or overlap(boxes[last], check) < .62:
                    continue
            for direction, tick in ((-1, direct[0]), (1, direct[-1])):
                for _ in range(round(.16*fps)):
                    f = tick+direction
                    shift = shifts.get(max(tick, f))
                    if f not in images or shift is None:
                        break
                    box = _track(images[tick], images[f], boxes[tick], direction*shift)
                    if box is None or any(overlap(box, other) > .6 for other in occupied[f]):
                        break
                    same = next((row for row in history[f] if str(row['id']) == key), None)
                    if same is not None:
                        # A recycled ID can belong to another passing body.
                        other = np.asarray(same['box'])*scale
                        if overlap(box, other) < .68:
                            break
                        box = other
                    boxes[f] = box
                    tick = f
            if len(boxes) < 4 or not (min(boxes) < hi and max(boxes) >= lo):
                continue
            path = np.array([boxes[f] for f in sorted(boxes)])
            travel = np.diff(path[:,[0,2]].mean(1))
            if (np.sum(abs(travel) > .018*w) < 2 or abs(travel.sum()) < .20*w
                    or abs(travel.sum()) < .80*abs(travel).sum()):
                continue
            yield key, boxes, direct


def supplement(people, history, width, height, fps, video, cancel):
    if (len(people) < 3 or min(width,height) < 64 or any(
            p.get('role_type') or p.get('contact_pair_view') for p in people)):
        return []
    report = []
    origins = {str(i) for p in people for i in [p['id'], *p.get('source_ids', ())]}
    # Bound decoded frames and the number of extra expensive 3D solves.
    budget = max(1, round(.25*fps))
    inspected = 0
    for lo, hi in list(_windows(people, history, fps)):
        if len(report) >= budget or inspected >= 4*fps:
            break
        start, end = max(0, lo-round(.5*fps)), min(len(history), hi+round(.5*fps))
        images = _read(video, start, end, width, height, cancel)
        inspected += end-start
        if not images:
            continue
        import cv2
        h, w = images[lo].shape[:2]
        scale = np.array([w/width,h/height]*2)
        gray = {f:cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) for f, im in images.items()}
        shifts = {f:_motion(gray[f-1], gray[f]) for f in range(start+1, end)}
        sweep = [shifts[f] for f in range(lo, hi+1)]
        if any(v is None for v in sweep):
            continue
        dx = np.array(sweep)[:,0]
        if abs(dx.sum()) < .2*w or abs(dx.sum()) < .8*np.abs(dx).sum():
            continue
        occupied = {f:[] for f in images}
        for p in people:
            for run in p['runs']:
                for f in range(max(start,run['first']), min(end,run['end'])):
                    occupied[f].append(np.asarray(run['boxes'][f-run['first']])*scale)
        candidates = list(_paths(history, images, shifts, occupied, origins, scale, lo, hi, fps))
        missing = set(range(lo,hi))
        foreground = set(missing)
        while (missing or foreground) and candidates and len(report) < budget:
            cancel()
            def rank(index):
                _, boxes, direct = candidates[index]
                hits = missing.intersection(boxes)
                near = sum(f in foreground and b[3]-b[1] >= .55*h for f,b in boxes.items())
                return (len(hits), near, len(hits.intersection(direct)), len(direct))

            best = max(range(len(candidates)), key=rank)
            if not any(rank(best)[:2]):
                break
            key, boxes, direct = candidates.pop(best)
            if (key in origins or (not missing.intersection(boxes) and len(direct) < 3)
                    or any(overlap(box, other) > .65 for f, box in boxes.items() for other in occupied[f])):
                continue
            samples = {f:np.clip(b/scale, 0., [width,height,width,height]).tolist() for f,b in boxes.items()}
            run, = visible_runs(samples, max_gap=0, min_frames=4)
            run['crowd_pan'] = True
            person = dict(id=key, first=run['first'], end=run['end'], runs=[run],
                          observed_frames=len(samples), source_ids=[key])
            people.append(person)
            origins.add(key)
            missing.difference_update(boxes)
            foreground.difference_update(f for f,b in boxes.items() if b[3]-b[1] >= .55*h)
            for f,b in boxes.items():
                occupied[f].append(b)
                if f not in direct and not any(str(row['id']) == key for row in history[f]):
                    history[f].append(dict(id=int(key), box=samples[f], confidence=0.,
                                           recovery='crowd_bidirectional_template'))
            report.append(dict(native_id=key, first=run['first'], end=run['end'], gap=[lo,hi],
                               detections=direct, image_matches=sorted(set(boxes)-set(direct))))
    return report
