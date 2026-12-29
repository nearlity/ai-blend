"""Verify abrupt reciprocal tracker-ID swaps against the two visible silhouettes."""
from pathlib import Path

import numpy as np

TRACKING_POLICY = 'occlusion-reid-6'


def _iou(a, b):
    intersection = max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))
    area = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1])
    return intersection / max(1., area-intersection)


def _matches(before, after, threshold):
    a, b = before
    c, d = after
    crossed = [_iou(a, d), _iou(b, c)]
    return min(crossed) >= threshold and sum(crossed)-_iou(a, c)-_iou(b, d) > .45


def _pixels(video, frame, before, after):
    import cv2
    capture = cv2.VideoCapture(str(video))
    try:
        capture.set(cv2.CAP_PROP_POS_FRAMES, frame-1)
        gray = []
        for _ in range(4):
            ok, image = capture.read()
            if not ok:
                return False
            h, w = image.shape[:2]
            sw = min(w, 480)
            sh = max(1, round(h*sw/w))
            gray.append(cv2.cvtColor(cv2.resize(image, (sw, sh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY))
    finally:
        capture.release()
    scale = np.array([sw/w, sh/h]*2)
    yy, xx = np.ogrid[:sh, :sw]
    for own, rival, proposed, wrong in zip(before, before[::-1], after[::-1], after):
        l, t, r, b = np.asarray(own)*scale
        L, T, R, B = np.asarray(rival)*scale
        mask = ((xx > l+.12*(r-l)) & (xx < r-.12*(r-l)) & (yy > t+.07*(b-t)) & (yy < b-.07*(b-t))
                & ((xx < L) | (xx > R) | (yy < T) | (yy > B)))
        pts = cv2.goodFeaturesToTrack(gray[0], 64, .018, 5, mask=mask.astype(np.uint8))
        if pts is None or len(pts) < 8:
            return False
        valid = np.ones(len(pts), dtype=bool)
        previous = pts
        for left, right in zip(gray, gray[1:]):
            end, status, _ = cv2.calcOpticalFlowPyrLK(left, right, previous, None)
            if end is None or status is None:
                return False
            back, returned, error = cv2.calcOpticalFlowPyrLK(right, left, end, None)
            if back is None or returned is None or error is None:
                return False
            valid &= (status[:, 0].astype(bool) & returned[:, 0].astype(bool)
                      & (np.linalg.norm(back[:, 0]-previous[:, 0], axis=1) < 1.5) & (error[:, 0] < 24))
            previous = end
        points = previous[:, 0]
        def inside(box):
            bounds = np.asarray(box)*scale
            return ((points >= bounds[:2]) & (points <= bounds[2:])).all(axis=1)
        follows = valid & inside(proposed) & ~inside(wrong)
        if np.count_nonzero(follows) < max(8, .45*len(pts), .75*np.count_nonzero(valid)):
            return False
    return True


def _box_heads(boxes):
    boxes = np.asarray(boxes, float)
    return np.column_stack(((boxes[:, 0]+boxes[:, 2])*.5,
                            boxes[:, 1]+.15*(boxes[:, 3]-boxes[:, 1])))


def _isolated_pairs(window):
    from itertools import combinations
    indexed = [{r['id']: r for r in rows} for rows in window]
    if any(len(m) != len(rows) for m, rows in zip(indexed, window)):
        return []
    candidates = []
    common = set.intersection(*(set(m) for m in indexed))
    for pair in combinations(sorted(common), 2):
        boxes = [[m[i]['box'] for i in pair] for m in indexed]
        established, before, middle, after = boxes
        if not .06 <= _iou(*before) <= .70 or not _matches(established, after, .50):
            continue
        before_heads, middle_heads = _box_heads(before), _box_heads(middle)
        if np.dot(before_heads[1]-before_heads[0], middle_heads[1]-middle_heads[0]) >= 0:
            continue
        if min(indexed[-1][i].get('confidence', 0) for i in pair) < .65:
            continue
        if any(_iou(row['box'], box) > .02 for m, seen in zip(indexed, boxes)
               for key, row in m.items() if key not in pair for box in seen):
            continue
        candidates.append(pair)
    return candidates


def _face_pair(hits, boxes):
    if len(hits) != 2 or min(v[5] for v in hits) < .70:
        return None
    faces = np.asarray(hits)[:, :3]
    if np.linalg.norm(faces[0, :2]-faces[1, :2]) < .70*min(faces[:, 2]):
        return None
    heights = boxes[:, 3]-boxes[:, 1]
    if min(heights) <= 0:
        return None
    cost = np.linalg.norm(_box_heads(boxes)[:, None]-faces[None, :, :2], axis=2)/heights[:, None]
    margin = cost[0, 1]+cost[1, 0]-cost[0, 0]-cost[1, 1]
    order = [0, 1] if margin > 0 else [1, 0]
    if abs(margin) < .09 or max(cost[i, j] for i, j in enumerate(order)) > .25:
        return None
    return faces[order]


def _face_flow(before, after, previous, current):
    import cv2
    for i, (prior, face) in enumerate(zip(previous, current)):
        center, width = prior[:2], min(prior[2], face[2])
        mask = np.zeros(before.shape, np.uint8)
        cv2.circle(mask, tuple(np.rint(center).astype(int)), max(4, round(.25*prior[2])), 255, -1)
        points = cv2.goodFeaturesToTrack(before, 24, .025, 3, mask=mask)
        if points is None or len(points) < 5:
            return False
        end, ok, _ = cv2.calcOpticalFlowPyrLK(before, after, points, None)
        if end is None or ok is None:
            return False
        back, returned, _ = cv2.calcOpticalFlowPyrLK(after, before, end, None)
        if back is None or returned is None:
            return False
        valid = (ok[:, 0].astype(bool) & returned[:, 0].astype(bool)
                 & (np.linalg.norm(back[:, 0]-points[:, 0], axis=1) < 1.5)
                 & (np.linalg.norm(end[:, 0]-face[:2], axis=1) < .45*face[2]))
        if valid.sum() < max(5, .65*len(points)):
            return False
        predicted = center+np.median((end-points)[valid, 0], axis=0)
        error = np.linalg.norm(predicted-face[:2])
        if error > .30*width or np.linalg.norm(predicted-current[1-i, :2]) < error+.35*width:
            return False
    return True


def _face_handoff(history, video, frame, pair, cancel):
    import cv2
    try:
        from . import previs_dim_faces as detector
    except ImportError:
        import previs_dim_faces as detector
    if not hasattr(cv2, 'FaceDetectorYN') or not detector.MODEL.is_file():
        return False
    # The detector history and its prepared video share the same 30 Hz clock.
    offsets = (-16, -12, -8, -4, -1, 0, 2, 5, 9, 15)
    cap = cv2.VideoCapture(str(video))
    try:
        try:
            model = detector._face_detector()
        except OSError:
            return False
        previous = None
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame+offsets[0])
        for offset in range(offsets[0], offsets[-1]+1):
            rows = history[frame+offset]
            members = {r['id']: r['box'] for r in rows if r['id'] in pair}
            if len(members) != 2 or sum(r['id'] in pair for r in rows) != 2:
                return False
            boxes = np.asarray([members[i] for i in pair])
            if any(_iou(r['box'], b) > .02 for r in rows if r['id'] not in pair for b in boxes):
                return False
            if not cap.grab():
                return False
            if offset not in offsets:
                continue
            cancel()
            ok, image = cap.retrieve()
            if not ok:
                return False
            lo = np.maximum(0, boxes[:, :2].min(axis=0)-12).astype(int)
            hi = np.minimum(image.shape[:2][::-1], boxes[:, 2:].max(axis=0)+12).astype(int)
            if np.min(hi-lo) < 32:
                return False
            crop = cv2.LUT(image[lo[1]:hi[1], lo[0]:hi[0]], detector.LIFT)
            hits = detector._detect(model, crop)
            for hit in hits:
                hit[:2] += lo
            faces = _face_pair(hits, boxes)
            if faces is None:
                return False
            if offset >= 0:
                faces = faces[::-1]
            # Independently detected faces must stay continuous on both sides.
            # At the handoff and its two neighbours, also track texture inside
            # each face forward and back, away from the competing face.
            gray = None
            if offset in (-4, -1, 0, 2):
                gray = cv2.LUT(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), detector.LIFT)
            if previous is not None:
                old_gray, centers = previous
                movement = np.linalg.norm(centers[:, :2]-faces[:, :2], axis=1)
                if np.any(movement > .55*np.minimum(centers[:, 2], faces[:, 2])):
                    return False
                if offset in (-1, 0, 2) and not _face_flow(old_gray, gray, centers, faces):
                    return False
            previous = gray, faces
        return True
    except cv2.error:
        return False
    finally:
        cap.release()


def _face_spans(history, frame, pair):
    """Follow the two observed paths only while each exposure has a clear assignment."""
    spans = []
    start = frame
    previous = None
    for t in range(frame, len(history)):
        rows = [r for r in history[t] if r['id'] in pair]
        if len(rows) != 2 or rows[0]['id'] == rows[1]['id']:
            break
        boxes = [r['box'] for r in sorted(rows, key=lambda r: r['id'])]
        heads = _box_heads(boxes)
        if previous is not None:
            old_heads, old_boxes = previous
            separation = np.linalg.norm(old_heads[1]-old_heads[0])
            heights = [b[3]-b[1] for b in old_boxes]
            if separation <= .06*min(heights):
                break
            distance = np.linalg.norm(old_heads[:, None]-heads[None, :], axis=2)
            own, opposite = distance.diagonal(), distance[:, ::-1].diagonal()
            if np.all(opposite+.15*separation < own) and max(opposite) < .45*separation:
                # A native tracker can recover the correct names even after the
                # two people have separated. Each new box must fit the other's
                # immediately preceding observation before changing parity.
                if min(_iou(a, b) for a, b in zip(old_boxes, boxes[::-1])) < .65:
                    break
                if start is None:
                    start = t
                else:
                    spans.append((start, t))
                    start = None
            elif not np.all(own+.15*separation < opposite) or max(own) > .65*separation:
                break
        previous = heads, boxes
    else:
        t = len(history)
    if start is not None:
        spans.append((start, t))
    return spans


def _relabel(history, frame, pair, end=None):
    last = {i: frame for i in pair}
    for t in range(frame, len(history) if end is None else end):
        if all(t-f > 15 for f in last.values()):
            break
        # Apply one permutation to both IDs, including a returning member.
        for row in history[t]:
            current = row['id']
            if current in last:
                row.setdefault('tracker_id', current)
                row['id'] = pair[1-pair.index(current)]
                last[current] = t
    return dict(first=frame, ids=list(pair), last_observed=[last[i] for i in pair])


def _exit_path(index, gap, hidden, passing):
    """A passing body covers another, then its old label remains on the stationary body."""
    first = next((t for t in range(gap+1, min(gap+6, len(index))) if hidden in index[t]), None)
    if first is None:
        return None
    exit_at = next((t for t in range(first+1, min(first+11, len(index))) if hidden not in index[t]), None)
    if exit_at is None or exit_at-first < 3 or exit_at+5 > len(index):
        return None
    if any(passing not in m for m in index[gap-7:exit_at+5]) or any(hidden not in m for m in index[gap-7:gap]):
        return None
    if any(hidden in m for m in index[exit_at:exit_at+5]):
        return None
    def center(t, label):
        box = index[t][label]['box']
        return (box[0]+box[2])*.5
    before, near, last = gap-7, gap-1, exit_at-1
    height = min(m['box'][3]-m['box'][1] for m in (index[near][hidden], index[near][passing]))
    travel = center(near, passing)-center(before, passing)
    direction = np.sign(travel)
    if height <= 0 or abs(travel) < max(.24*height, 2.5*abs(center(near, hidden)-center(before, hidden))):
        return None
    if (_iou(index[near][hidden]['box'], index[near][passing]['box']) < .32
            or direction*(center(before, hidden)-center(before, passing)) < .30*height
            or direction*(center(first-1, passing)-center(near, passing)) < .08*height
            or direction*(center(last, hidden)-center(first, hidden)) < .12*height
            or direction*(center(last, hidden)-center(last, passing)) < .32*height):
        return None
    if any(min(index[t][k].get('confidence', 0) for k in (hidden, passing)) < .55 for t in range(first, exit_at)):
        return None
    end = exit_at
    while end < len(index) and passing in index[end] and hidden not in index[end]:
        box = index[end][passing]['box']
        if _iou(index[end-1][passing]['box'], box) < .30 or any(
                _iou(r['box'], box) > .32 for k, r in index[end].items() if k != passing):
            break
        end += 1
    return (first, exit_at, end, direction) if end >= exit_at+5 else None


def _exit_face_track(index, video, gap, pair, path, cancel):
    """Independently follow one unambiguous visible face through the crossing and edge exit."""
    import cv2
    try:
        from . import previs_dim_faces as detector
    except ImportError:
        import previs_dim_faces as detector
    hidden, passing = pair
    first, exit_at, _, direction = path
    if not hasattr(cv2, 'FaceDetectorYN') or not detector.MODEL.is_file():
        return None
    cap = cv2.VideoCapture(str(video))
    try:
        width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        edge = index[exit_at-1][hidden]['box']
        if width <= 0 or (edge[0] if direction < 0 else width-edge[2]) > .025*width:
            return None
        try:
            model = detector._face_detector()
        except OSError:
            return None
        cap.set(cv2.CAP_PROP_POS_FRAMES, gap-7)
        previous = None
        ticks = []
        pre, post = [], []
        fragments = {}
        for t in range(gap-7, exit_at+1):
            cancel()
            ok, image = cap.read()
            if not ok:
                return None
            members = index[t]
            boxes = [members[k]['box'] for k in pair if k in members]
            if (t < gap or t >= first) and any(_iou(r['box'], b) > .12 for k, r in members.items()
                                                if k not in pair for b in boxes):
                return None
            def upper_body(face, b):
                return b[0] <= face[0] <= b[2] and b[1] <= face[1] <= b[1]+.55*(b[3]-b[1])
            hits = [f for f in detector._detect(model, cv2.LUT(image, detector.LIFT))
                    if f[5] >= .76 and any(upper_body(f, b) and f[2] >= .12*(b[3]-b[1]) for b in boxes)]
            if len(hits) > 1:
                return None
            if not hits:
                continue
            face = hits[0]
            if previous is not None:
                dt = t-ticks[-1]
                if (dt > 4 or not .65 < face[2]/previous[2] < 1.55
                        or np.linalg.norm(face[:2]-previous[:2]) > min(.65, .35*dt)*min(previous[2], face[2])):
                    return None
            previous = face
            ticks.append(t)
            candidates = [(np.linalg.norm(_box_heads([r['box']])[0]-face[:2]), k)
                          for k, r in members.items() if upper_body(face, r['box'])]
            candidates.sort()
            if not candidates or (len(candidates) > 1 and candidates[1][0]-candidates[0][0] < .25*face[2]):
                continue
            owner = candidates[0][1]
            if t < gap-2:
                pre.append(owner == hidden)
            elif t >= first:
                post.append(owner == passing)
            elif gap <= t and owner not in pair:
                fragments[t] = owner
        if (sum(pre) < 3 or sum(post) < 3 or sum(pre) < .75*len(pre) or sum(post) < .75*len(post)
                or not any(gap <= t < first for t in ticks) or ticks[-1] < exit_at-1):
            return None
        return fragments
    except cv2.error:
        return None
    finally:
        cap.release()


def _repair_exits(history, video, cancel):
    index = [{r['id']: r for r in rows} for rows in history]
    repairs = []
    for gap in range(7, len(index)-8):
        vanished = index[gap-1].keys()-index[gap].keys()
        proposals = []
        for hidden in vanished:
            for passing in index[gap-1].keys() & index[gap].keys():
                path = _exit_path(index, gap, hidden, passing)
                if path is not None:
                    proposals.append(((hidden, passing), path))
        if len(proposals) != 1:
            continue
        pair, path = proposals[0]
        first, exit_at, end, _ = path
        if any(len(m) != len(rows) for m, rows in zip(index[gap-7:end], history[gap-7:end])):
            continue
        fragments = _exit_face_track(index, video, gap, pair, path, cancel)
        if fragments is None:
            continue
        # A short new detector tag can belong to the visible face inside the
        # overlap. Require independent ownership on every exposure of that tag.
        joined = []
        for key in set(fragments.values()):
            seen = [t for t, m in enumerate(index) if key in m]
            if len(seen) < 2 or seen[-1]-seen[0]+1 != len(seen) or any(fragments.get(t) != key for t in seen):
                continue
            for t in seen:
                row = index[t][key]
                row.setdefault('tracker_id', key)
                row['id'] = pair[0]
            joined.append(key)
        detail = _relabel(history, first, pair, end)
        repairs.append(dict(detail, evidence='source_face_through_exit', fragment_ids=sorted(joined)))
        for t in range(gap, end):
            index[t] = {r['id']: r for r in history[t]}
    return repairs


def repair(history, video, cancel=lambda: None):
    """Keep original tracker evidence alongside changes. Never invent a detection."""
    repairs = []
    for frame in range(2, len(history)-2):
        if frame % 120 == 0:
            cancel()
        window = history[frame-2:frame+3]
        if any(len(rows) != 2 for rows in window):
            continue
        identities = tuple(sorted(r['id'] for r in window[0]))
        if identities[0] == identities[1] or any(tuple(sorted(r['id'] for r in rows)) != identities for rows in window[1:]):
            continue
        ordered = [sorted(rows, key=lambda r:r['id']) for rows in window]
        boxes = [[r['box'] for r in rows] for rows in ordered]
        before, middle, after = boxes[1], boxes[2], boxes[4]
        # A real crossing normally moves along continuous paths. Only test
        # a simultaneous jump to each other's well-established crop.
        if (not _matches(before, middle, .57) or not _matches(before, after, .74)
                or not _matches(boxes[0], boxes[3], .72)
                or min(r.get('confidence', 1.) for rows in ordered for r in rows) < .65
                or not .06 <= _iou(*before) <= .55):
            continue
        cancel()
        if not _pixels(video, frame, before, after):
            continue
        # A detector may ease its box across the image for two samples as it
        # changes ID. The optical-flow endpoints establish which crop to follow.
        for i in range(2):
            for row, left, right in zip(ordered[i+2], before[::-1], after):
                row.setdefault('tracker_box', row['box'])
                row['box'] = ((np.asarray(left)*(2-i) + np.asarray(right)*(i+1))/3.).tolist()
        repairs.append(_relabel(history, frame, identities))
    # Weaker or gradual jumps need independent faces. A distant third actor
    # does not disqualify that evidence.
    for frame in range(16, len(history)-15):
        if frame % 120 == 0:
            cancel()
        if len(history[frame-1]) < 2:
            continue
        pairs = _isolated_pairs([history[frame+i] for i in (-6, -1, 0, 3)])
        if len(pairs) == 1 and _face_handoff(history, video, frame, pairs[0], cancel):
            for first, end in _face_spans(history, frame, pairs[0]):
                repairs.append(dict(_relabel(history, first, pairs[0], end), evidence='two_source_faces'))
    return repairs + _repair_exits(history, video, cancel)


def relabel_samples(features, history):
    signatures = {}
    for native, samples in features.items():
        for frame, _score, vector in samples:
            row = next((r for r in history[frame] if r.get('tracker_id', r['id']) == int(native)), None)
            if row is not None:
                signatures.setdefault(str(row['id']), []).append(vector)
    return signatures


def refresh_thumbnails(directory, video, history, repairs, thumbnails):
    import cv2
    selected = {i for repair in repairs for i in repair['ids']}
    best = {}
    for frame, rows in enumerate(history):
        for row in rows:
            i = row['id']
            box = np.rint(row['box']).astype(int)
            area = int(np.prod(box[2:]-box[:2]))
            if i in selected and area > best.get(i, (0,))[0]:
                best[i] = area, frame, box
    cap = cv2.VideoCapture(str(video))
    try:
        for i, (area, frame, box) in best.items():
            thumbnails.pop(i, None)
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
            ok, image = cap.read()
            if ok:
                x, y, r, b = np.maximum(box, 0)
                crop = image[y:b, x:r]
                if crop.size:
                    ok, encoded = cv2.imencode('.jpg', crop)
                    if ok:
                        path = Path(directory)/f'person-{i}.jpg'
                        encoded.tofile(str(path))
                        thumbnails[i] = (area, str(path))
    finally:
        cap.release()
