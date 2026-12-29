"""Shot-local screen measurements for editable vehicles, aircraft and machines."""
from collections import Counter
from pathlib import Path

import numpy as np


VOCABULARY = {
    'vehicle': {'car', 'race car', 'sports car', 'muscle car', 'concept car', 'motorcycle',
                'motor vehicle', 'bus', 'truck', 'van', 'pickup truck', 'suv', 'monster truck'},
    'aircraft': {'plane', 'airplane', 'aircraft', 'biplane', 'cargo aircraft', 'drone',
                 'helicopter', 'seaplane', 'airship', 'glider', 'spacecraft'},
    'machine': {'excavator', 'forklift', 'tractor', 'dozer', 'robot', 'wind turbine', 'turbine',
                'steam engine', 'sewing machine', 'industrial robot', 'robot arm'},
}
LABEL_CATEGORY = {label: group for group, labels in VOCABULARY.items() for label in labels}
HEAVY_VEHICLES = {'truck', 'monster truck', 'motor vehicle'}


def _detector():
    try:
        from .previs_footwear import _model
        from .runtime import runtime_root
    except ImportError:
        from previs_footwear import _model
        from runtime import runtime_root
    model = _model(set(LABEL_CATEGORY))
    options = {}
    name = 'YOLOE'
    if model is None:
        path = runtime_root() / 'models/checkpoints/yolo/yolov8x.pt'
        if not path.is_file():
            return None, 'unavailable'
        from ultralytics import YOLO
        model, name = YOLO(str(path)), 'YOLOv8'
        options['classes'] = [i for i, label in model.names.items() if label in LABEL_CATEGORY]

    def detect(image):
        result = model.predict(image, imgsz=640, conf=.36, iou=.48, agnostic_nms=True,
                               verbose=False, max_det=32, **options)[0]
        boxes = result.boxes
        polygons = result.masks.xy if result.masks is not None else []
        proposals = []
        for i, (box, confidence, cls) in enumerate(zip(boxes.xyxy.cpu().numpy(),
                                                      boxes.conf.tolist(), boxes.cls.tolist())):
            label = result.names[int(cls)]
            if label in LABEL_CATEGORY:
                proposals.append(dict(category=LABEL_CATEGORY[label], label=label, box=box,
                                      confidence=confidence, outline=polygons[i] if i < len(polygons) else None))
        return proposals
    return detect, name


def _box(value, shape):
    box = np.asarray(value, dtype=float)
    if box.shape != (4,) or not np.isfinite(box).all():
        return None
    h, w = shape
    box = box.clip(0, [w, h, w, h])
    return box if min(box[2:] - box[:2]) >= 9 else None


def _center(box):
    return (box[:2] + box[2:]) / 2


def _overlap(a, b):
    intersection = np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])).prod()
    return intersection / max(1., (a[2:]-a[:2]).prod() + (b[2:]-b[:2]).prod() - intersection)


def _patch(image, box):
    import cv2
    x, y, u, v = np.rint(box).astype(int)
    crop = image[y:v, x:u]
    return cv2.resize(crop, (24, 24), interpolation=cv2.INTER_AREA).astype(np.float32)


def _corners(box):
    x, y, u, v = box
    return np.float32([[x, y], [u, y], [u, v], [x, v]])


def _aligned_patch(image, corners):
    import cv2
    # Undo cumulative image rotation before checking the marked object's appearance.
    span = np.linalg.norm(corners[[1,3]] - corners[0], axis=1)
    width, height = np.rint(span).clip(24, 128).astype(int)
    inverse = cv2.getAffineTransform(np.float32([[0,0],[width,0],[0,height]]), corners[[0,1,3]].astype(np.float32))
    patch = cv2.warpAffine(image, inverse, (width, height), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    return cv2.resize(patch, (24,24), interpolation=cv2.INTER_AREA).astype(np.float32)


def _similarity(a, b):
    ac, bc = a-a.mean(axis=(0, 1)), b-b.mean(axis=(0, 1))
    norm = np.linalg.norm(ac) * np.linalg.norm(bc)
    color = 1 - np.abs(a.mean(axis=(0, 1)) - b.mean(axis=(0, 1))).mean() / 100
    if norm < 1:
        return float(min(.5, color))
    return float(.75 * np.sum(ac*bc) / norm + .25 * color)


def _affine(previous, current, mask, *, background):
    import cv2
    minimum = 14 if background else 6
    points = cv2.goodFeaturesToTrack(previous, 180 if background else 56, .012,
                                     7 if background else 3, mask=mask)
    if points is None or len(points) < minimum:
        return None
    options = dict(winSize=(17, 17) if background else (11, 11), maxLevel=3,
                   criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, .01))
    dest, found, err = cv2.calcOpticalFlowPyrLK(previous, current, points, None, **options)
    if dest is None:
        return None
    back, returned, _ = cv2.calcOpticalFlowPyrLK(current, previous, dest, None, **options)
    if back is None:
        return None
    old, new = points[:, 0], dest[:, 0]
    valid = found.ravel().astype(bool) & returned.ravel().astype(bool) & (err.ravel() < 22)
    valid &= np.linalg.norm(old-back[:, 0], axis=1) < .9
    if valid.sum() < minimum:
        return None
    old, new = old[valid], new[valid]
    matrix, inliers = cv2.estimateAffinePartial2D(old, new, method=cv2.RANSAC,
                                                  ransacReprojThreshold=1.5, maxIters=300)
    if matrix is None or inliers.sum() < max(minimum, .65*len(old)):
        return None
    old = old[inliers.ravel().astype(bool)]
    if not .84 < np.linalg.norm(matrix[:, 0]) < 1.18:
        return None
    if background and min(np.ptp(old, axis=0)/previous.shape[::-1]) < .40:
        return None
    if not background and min(np.ptp(old, axis=0)) < 4:
        return None
    return matrix


def _predict(track, previous, gray, image):
    import cv2
    mask = np.zeros(previous.shape, np.uint8)
    if track['outline'] is not None:
        cv2.fillPoly(mask, [np.rint(track['outline']).astype(np.int32)], 255)
        mask = cv2.erode(mask, np.ones((3, 3), np.uint8))
    else:
        corners = track['corners']
        interior = corners.mean(axis=0) + .76*(corners-corners.mean(axis=0))
        cv2.fillConvexPoly(mask, np.rint(interior).astype(np.int32), 255)
    matrix = _affine(previous, gray, mask, background=False)
    if matrix is None:
        return None
    corners = track['corners'] @ matrix[:, :2].T + matrix[:, 2]
    predicted = _box(np.r_[corners.min(axis=0), corners.max(axis=0)], gray.shape)
    if predicted is None:
        return None
    patch = _aligned_patch(image, corners)
    if _similarity(track['appearance'], patch) < .42:
        return None
    outline = track['outline']
    if outline is not None:
        outline = outline @ matrix[:, :2].T + matrix[:, 2]
    return predicted, matrix, outline, corners


def _association(live, proposals, predictions, frame):
    """Only accept a mutually clear assignment; leave a gap across ambiguous crossings."""
    scores = np.full((len(live), len(proposals)), -np.inf)
    for i, track in enumerate(live):
        predicted = predictions.get(track['id'])
        box = predicted[0] if predicted is not None else track['box']
        for j, row in enumerate(proposals):
            iou = _overlap(box, row['box'])
            similarity = _similarity(track['appearance'], row['patch'])
            if frame-track['last'] <= 2:
                similarity = max(similarity, _similarity(track['last_patch'], row['patch']))
            # A side view of construction equipment can later look like a truck.
            # Bridge these labels only on the very same well-supported image region.
            if track['category'] != row['category']:
                heavy = (track['category']=='machine' and row['label'] in HEAVY_VEHICLES
                         or row['category']=='machine' and track['labels'][-1] in HEAVY_VEHICLES)
                if not heavy or iou < .55 or similarity < .60:
                    continue
            # Without a continuous pixel path insist on both appearance and location.
            close = (frame-track['last']<=2 and iou>.72 and track['category']==row['category'])
            minimum = .28 if close else .55
            if iou < (.30 if predicted is None else .20) or similarity < (minimum if predicted is None else .18):
                continue
            scores[i, j] = .55*iou + .45*similarity
    matches, ambiguous = {}, set()
    for j in range(len(proposals)):
        candidates = np.flatnonzero(np.isfinite(scores[:, j]))
        if not len(candidates):
            continue
        i = max(candidates, key=lambda index: scores[index, j])
        column = np.sort(scores[candidates, j])[::-1]
        row = np.sort(scores[i, np.isfinite(scores[i])])[::-1]
        if (j != np.argmax(scores[i]) or (len(row)>1 and row[0]-row[1]<.10)
                or (len(column)>1 and column[0]-column[1]<.10)):
            ambiguous.add(j)
        else:
            matches[j] = live[i]
    return matches, ambiguous


def _outline_pixels(outline, ratio, width, height):
    import cv2
    contour = (outline / ratio).clip([0,0], [width-1,height-1]).astype(np.float32)
    if len(contour) < 3:
        return None
    poly = cv2.approxPolyDP(contour, max(1., .003*cv2.arcLength(contour, True)), True)[:,0]
    if len(poly) > 48:
        poly = poly[np.linspace(0, len(poly), 48, endpoint=False, dtype=int)]
    return poly.round(1).tolist() if len(poly) >= 3 else None


def _motion(samples, fps):
    measured = [row for row in samples if row['residual_delta'] is not None]
    if len(measured) < max(3, int(.15*fps)) or len(measured) < .55 * (len(samples)-1):
        return 'uncertain'
    # A single detector box change is not a motion measurement. Integrate coherent
    # pixel flow over short contiguous windows after removing background motion.
    segments = []
    for row in measured:
        if not segments or row['frame'] != segments[-1][-1]['frame']+1:
            segments.append([])
        segments[-1].append(row)
    window = max(3, round(.30*fps))
    relative = []
    for segment in segments:
        count = min(window, len(segment))
        if count < 3:
            continue
        for index in range(len(segment)-count+1):
            rows = segment[index:index+count]
            box = np.asarray(rows[0]['box'])
            travel = np.linalg.norm(np.sum([r['residual_delta'] for r in rows], axis=0))
            turn = abs(sum(r['rotation_delta_deg'] for r in rows))
            relative.append(max(travel/max(4., .08*np.linalg.norm(box[2:]-box[:2])), turn/9.))
    if not relative:
        return 'uncertain'
    if np.max(relative) > 1.25:
        return 'moving'
    return 'static' if np.percentile(relative, 85) < .55 else 'uncertain'


def track_frames(images, fps, detector, *, regions=(), cancel=lambda: None):
    """Read frames once. Frames and boxes in the returned samples refer to the input shot."""
    import cv2
    tracks, previous = [], None
    stride = max(1, round(fps/5))
    for frame, original in enumerate(images):
        cancel()
        height, width = original.shape[:2]
        scale = min(1., 720/max(width, height))
        image = cv2.resize(original, (round(width*scale), round(height*scale)), interpolation=cv2.INTER_AREA) if scale < 1 else original
        ratio = np.asarray(image.shape[1::-1], dtype=float) / [width, height]
        xyxy = np.tile(ratio, 2)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        live = [t for t in tracks if frame - t['last'] <= max(2, round(.55*fps))]
        adjacent = [t for t in live if t['last'] == frame-1]
        predictions, background = {}, None
        if adjacent:
            mask = np.full(gray.shape, 255, np.uint8)
            for t in adjacent:
                margin = np.maximum(4, .08*(t['box'][2:]-t['box'][:2]))
                a, b, c, d = np.rint(np.r_[t['box'][:2]-margin, t['box'][2:]+margin]).astype(int)
                mask[max(0,b):max(0,d), max(0,a):max(0,c)] = 0
                pred = _predict(t, previous, gray, image)
                if pred is not None:
                    predictions[t['id']] = pred
            background = _affine(previous, gray, mask, background=True)
        proposals = []
        for region in regions:
            if int(region['frame']) == frame:
                proposals.append(dict(region, source='region', confidence=1.))
        # Fast passes and severe scale changes can lose pixel flow before the next
        # normal detection exposure. Recheck locally in time, only for an existing subject.
        lost = frame%2==0 and any(not t['region'] and frame-t['last']<=stride and t['id'] not in predictions for t in live)
        if detector is not None and (frame % stride == 0 or lost):
            proposals.extend(dict(row, source='detector') for row in detector(original))
        candidates = []
        for row in proposals:
            box = _box(np.asarray(row['box']) * xyxy, gray.shape)
            if box is None or row['category'] not in VOCABULARY or row['confidence'] < .36:
                continue
            if any(r['category']==row['category'] and _overlap(box, r['box'])>.65 for r in candidates):
                continue
            outline = row.get('outline')
            candidates.append(dict(row, box=box, patch=_patch(image, box),
                                   outline=None if outline is None else np.asarray(outline)*ratio))
        matches, ambiguous = _association(live, candidates, predictions, frame)
        observed = set()

        def record(track, box, confidence, source, outline):
            pred = predictions.get(track['id'])
            delta = residual = turn = None
            if pred is not None and background is not None:
                p = np.r_[_center(track['box']), 1.]
                delta = ((background @ p - p[:2])/ratio).round(3).tolist()
                residual = (((pred[1]-background) @ p)/ratio).round(3).tolist()
                turn = round(float(np.degrees(np.arctan2(pred[1][1,0], pred[1][0,0]) -
                                              np.arctan2(background[1,0], background[0,0]))), 3)
            sample = dict(frame=frame, box=(box/xyxy).round(2).tolist(),
                          confidence=round(float(confidence), 3), source=source,
                          background_delta=delta, residual_delta=residual, rotation_delta_deg=turn)
            if pred is not None:
                # Image axes: X right, Y down. Reset the accumulated screen angle at any
                # missing pixel transformation, even if detection alone retained identity.
                previous_sample = track['samples'][-1]
                sample['angle_origin_frame'] = previous_sample.get('angle_origin_frame', frame-1)
                sample['angle_rad'] = round(previous_sample.get('angle_rad', 0.) +
                                            float(np.arctan2(pred[1][1,0], pred[1][0,0])), 6)
            if outline is not None:
                polygon = _outline_pixels(outline, ratio, width, height)
                if polygon:
                    sample['outline'] = polygon
            track['samples'].append(sample)
            track.update(box=box, last=frame, outline=outline, last_patch=_patch(image, box),
                         corners=pred[3] if source == 'flow' else _corners(box))
            observed.add(track['id'])

        for j, row in enumerate(candidates):
            if j in ambiguous:
                continue
            track = matches.get(j)
            if track is None:
                track = dict(id=len(tracks)+1, category=row['category'], labels=[], anchors=0,
                             region=False, samples=[], appearance=row['patch'])
                tracks.append(track)
            track['region'] |= row['source'] == 'region'
            if row['source'] == 'region':
                track['marked_label'] = row['label']
                track['category'] = row['category']
            track['anchors'] += 1
            track['anchor_frame'] = frame
            track['labels'].append(row['label'])
            track['confidence'] = row['confidence']
            track['appearance'] = row['patch']
            record(track, row['box'], row['confidence'], row['source'], row['outline'])
        for track in adjacent:
            pred = predictions.get(track['id'])
            if (track['id'] in observed or pred is None
                    or (not track['region'] and frame-track['anchor_frame'] > max(2, round(.35*fps)))):
                continue
            if any(_overlap(pred[0], r['box']) > .42 for r in candidates):
                continue
            record(track, pred[0], min(.83, track['confidence']), 'flow', pred[2])
        previous = gray
    results = []
    for track in tracks:
        if len(track['samples']) < 3 or (not track['region'] and track['anchors'] < 2):
            continue
        counts = Counter(track['labels'])
        category = track['category']
        label = track.get('marked_label', counts.most_common(1)[0][0])
        # Conflicting close ground-equipment classes can share an identity without
        # justifying a specific stock truck or a specific machine model.
        if not track['region']:
            machinery = sum(n for key,n in counts.items() if key in VOCABULARY['machine'])
            if machinery and any(key in HEAVY_VEHICLES for key in counts):
                category = 'machine' if machinery >= 2 else 'vehicle'
                label = 'machine' if category == 'machine' else 'motor vehicle'
        ranges = []
        for row in track['samples']:
            frame = row['frame']
            if not ranges or ranges[-1][1] != frame:
                ranges.append([frame, frame+1])
            else:
                ranges[-1][1] = frame+1
        results.append(dict(id=track['id'], category=category, label=label, label_votes=dict(counts), visible_ranges=ranges,
                            motion=_motion(track['samples'], fps), samples=track['samples']))
    return results


def collect(data, folder, cancel, *, retake=None, regions=()):
    """Populate selected shots. A missing detector still permits explicitly marked subjects."""
    import cv2
    try:from .previs_vehicle_insert import refine_shot
    except ImportError:from previs_vehicle_insert import refine_shot
    issues = []
    cancel()
    try:
        detector, name = _detector()
    except InterruptedError:
        raise
    except (OSError, RuntimeError, ImportError, ValueError, MemoryError, cv2.error) as error:
        detector, name = None, 'unavailable'
        issues.append(dict(stage='load', error=f'{type(error).__name__}: {error}'))
    total = 0
    for shot in data['shots']:
        shot_id = int(shot['id'])
        if retake is not None and shot_id != retake:
            continue
        cancel()
        marks = [r for r in regions if int(r['shot']) == shot_id]
        refine_shot(shot, Path(folder)/f'shot-{shot_id:02d}', data['fps'], cancel)
        if detector is None and not marks:
            shot['object_tracks'] = []
            continue
        cap = None
        try:
            cap = cv2.VideoCapture(str(Path(folder)/f'shot-{shot_id:02d}'/'input.mp4'))
            def images():
                for _ in range(shot['end']-shot['first']):
                    ok, image = cap.read()
                    if not ok:
                        raise ValueError('物体跟踪的镜头帧解码不完整')
                    yield image
            shot['object_tracks'] = track_frames(images(), data['fps'], detector, regions=marks, cancel=cancel)
            total += len(shot['object_tracks'])
        except InterruptedError:
            raise
        except (OSError, RuntimeError, ValueError, MemoryError, cv2.error) as error:
            shot['object_tracks'] = []
            issues.append(dict(shot=shot_id, stage='track', error=f'{type(error).__name__}: {error}'))
        finally:
            if cap is not None:
                cap.release()
    state = 'observed' if detector is not None or regions else 'unavailable'
    return dict(model=name, tracks=total, state='partial' if issues and state=='observed' else state, issues=issues)
