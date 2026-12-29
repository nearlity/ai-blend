"""Recover otherwise lost people from temporally consistent, exposure-corrected observations."""
from pathlib import Path

import numpy as np

def exposure(cap, count):
    import cv2
    samples = []
    for index in np.unique(np.linspace(0, count - 1, min(7, count), dtype=int)):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        ok, frame = cap.read()
        if ok:
            h, w = frame.shape[:2]
            center = frame[h//6:h-h//6, w//10:w-w//10]
            gray = cv2.cvtColor(center[::3, ::3], cv2.COLOR_BGR2GRAY)
            samples.append(np.percentile(gray, [50, 95, 99]))
    if not samples:
        return None
    median, upper, peak = np.median(samples, axis=0)
    if median > 28 or upper > 75 or peak < 14:
        return None
    return float(np.clip(155 / max(upper, 1), 1.75, 6.0))


def windows(width, height):
    yield 0, 0, width, height
    if width <= 2.15 * height:
        return
    tile = min(width, round(1.8 * height))
    for left in np.linspace(0, width - tile, 3, dtype=int):
        yield int(left), 0, int(left) + tile, height
    center = min(width, round(2.6 * height))
    if center < width:
        left = (width - center) // 2
        yield left, 0, left + center, height
    if width < 3 * height:
        # Faces behind foreground scenery can occupy only a narrow band even
        # though the input retains its whole original height.
        small_width, small_height = round(1.12 * height), round(.65 * height)
        top = (height-small_height)//2
        for left in np.linspace(0, width-small_width, 3, dtype=int):
            yield int(left), top, int(left)+small_width, top+small_height


def _overlap_smaller(a, b):
    lo = np.maximum(a[:2], b[:2])
    hi = np.minimum(a[2:], b[2:])
    common = np.prod(np.maximum(hi - lo, 0))
    areas = [np.prod(np.subtract(row[2:], row[:2])) for row in (a, b)]
    return common / max(min(areas), 1.)


def _measure_pose(image, model, box):
    h, w = image.shape[:2]
    regions = [box]
    if box[3] > h * .94:
        regions.append([*box[:3], box[1] + 1.55 * (box[3]-box[1])])
    points, scores = model(image, bboxes=regions)
    best = None
    for xy, score in zip(points, scores):
        inside = ((xy[:, 0] > max(3, box[0])) & (xy[:, 0] < min(w-3, box[2]))
                  & (xy[:, 1] > max(3, box[1])) & (xy[:, 1] < min(h-3, box[3])))
        measured = np.where(inside & (score >= .22), score, 0.)
        support = _pose_support(xy, measured, box)
        quality = (support, measured[:11].sum())
        if best is None or quality > best[0]:
            best = quality, np.column_stack((xy, measured)).astype(np.float32)
    return best[0][0], best[1]


def _pose_support(xy, score, box):
    valid = score >= .40
    # Require resolved anatomy inside the actual picture. A crop or a corner
    # watermark cannot furnish its own missing lower body.
    face = xy[:5][valid[:5]]
    face_width = np.ptp(face[:, 0]) if len(face) else 0.
    if len(face) >= 3 and face_width >= max(5., .035 * (box[2]-box[0])) and valid[5:11].any():
        return 2
    eyes = xy[1:3]
    eye_span = np.linalg.norm(eyes[0] - eyes[1])
    nose_drop = xy[0, 1] - eyes[:, 1].mean()
    # A face clipped at the frame bottom may have no visible shoulder. Require
    # separated eyes and nose, a fourth facial observation and plausible spacing.
    face_only = (score[:3].min() > .34 and np.count_nonzero(score[:5] > .32) >= 4
                 and 5 <= eye_span < .65 * (box[2]-box[0]) and -.18*eye_span < nose_drop < 1.5*eye_span)
    if face_only:
        return 2
    shoulders = xy[5:7].mean(axis=0)
    hips = xy[11:13].mean(axis=0)
    if (valid[5:7].all() and valid[11:13].all() and valid[7:11].sum() >= 2
            and np.linalg.norm(hips-shoulders) > .13 * (box[3]-box[1])):
        return 2
    return int(score[:3].min() >= .23 and 5 <= eye_span
               and eye_span < .65 * (box[2]-box[0]) and -.18*eye_span < nose_drop < 1.5*eye_span)


def _mask_unconfirmed_limbs(points):
    score = points[:, 2]
    for shoulder, elbow, wrist, hip, knee, ankle in ((5,7,9,11,13,15), (6,8,10,12,14,16)):
        if score[hip] < .40:
            score[[hip, knee, ankle]] = 0
        elif score[knee] < .40:
            score[[knee, ankle]] = 0
        elif score[ankle] < .40:
            score[ankle] = 0
        if score[shoulder] < .32 and score[elbow] < .45:
            score[elbow] = 0
        if score[wrist] < (.35 if score[elbow] >= .35 else .48):
            score[wrist] = 0
    return points


def recover(prepared, history, detector, device, runtime, cancel, source_fps=30, *, extend_edges=True):
    import cv2
    import anthro_tracking
    from rtmlib import RTMPose
    source = Path(prepared)
    cap = cv2.VideoCapture(str(source))
    try:
        count = len(history)
        gain = exposure(cap, count)
        if gain is None:
            return [], None, {}
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        checkpoint = Path(runtime) / 'models/checkpoints/rtmpose/rtmpose-m.onnx'
        if not checkpoint.is_file():
            return [], None, {}
        detector.reset_callbacks()
        detector.predictor = None
        pose = None
        gamma = np.uint8(255 * (np.arange(256) / 255.) ** .50)
        linear = np.uint8(np.clip(np.arange(256) * gain, 0, 255))
        crops = list(windows(w, h))
        sample_rows = []
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        for f in range(count):
            cancel()
            if not cap.grab():
                raise ValueError('低照度人物检查视频解码不完整')
            if f % 3:
                continue
            ok, frame = cap.retrieve()
            if not ok:
                raise ValueError('低照度人物检查视频解码不完整')
            lifted = cv2.LUT(frame, gamma)
            slices = [lifted] + [cv2.LUT(frame[top:bottom, left:right], linear)
                                 for left, top, right, bottom in crops[1:]]
            candidates = [(r['confidence'], list(r['box'])) for r in history[f] if r.get('confidence', 0) >= .18]
            # The whole picture and overlapping crops use the same shot-wide
            # transfer functions. All reported coordinates are original pixels.
            for (left, top, right, bottom), image in zip(crops, slices):
                result = detector.predict(image, classes=[0], conf=.16, device=device,
                                          half=device == 0, verbose=False)[0].boxes
                for box, score in zip(result.xyxy.cpu().tolist(), result.conf.cpu().tolist()):
                    box[0] += left
                    box[2] += left
                    box[1] += top
                    box[3] += top
                    candidates.append((score, box))
            rows = []
            for score, box in sorted(candidates, key=lambda v: -v[0]):
                area = (box[2]-box[0]) * (box[3]-box[1])
                if area < .015*w*h or any(_overlap_smaller(box, row['box']) > .65 for row in rows):
                    continue
                if pose is None:
                    pose = RTMPose(str(checkpoint), device='cpu')
                support, _ = _measure_pose(lifted, pose, box)
                if support:
                    rows.append(dict(box=box, confidence=float(score), pose_support=support))
            sample_rows.append((f, rows))
        found = [[] for _ in range(count)]
        candidates = anthro_tracking._attach(found, sample_rows, w, h, minimum_area=.015)
        people = []
        for track in candidates:
            kept = []
            for run in track['runs']:
                anchors = [row for f in range(run['first'], run['end'])
                           for row in found[f] if str(row['id']) == track['id']]
                if (len(anchors) >= 5 and sum(a['pose_support'] == 2 for a in anchors) >= 3
                        and sum(a['confidence'] >= .32 for a in anchors) >= 3):
                    kept.append(run)
            if kept:
                track.update(runs=kept, first=kept[0]['first'], end=kept[-1]['end'],
                             observed_frames=sum(sum(r['observed']) for r in kept))
                people.append(track)
        for track in people:
            keypoints = np.zeros((count, 17, 3), dtype=np.float32)
            for run in track['runs']:
                cap.set(cv2.CAP_PROP_POS_FRAMES, run['first'])
                for offset, box in enumerate(run['boxes']):
                    cancel()
                    ok, frame = cap.read()
                    if not ok:
                        raise ValueError('低照度人物姿态视频解码不完整')
                    _, points = _measure_pose(cv2.LUT(frame, gamma), pose, box)
                    keypoints[run['first'] + offset] = _mask_unconfirmed_limbs(points)
            if extend_edges:
                import people_region_hint
                people_region_hint.extend_edges(source,track,keypoints,found,pose,w,h,source_fps,cancel)
            archive = source.parent / ('low-light-' + track['id'] + '-pose.npz')
            temporary = archive.with_suffix('.tmp.npz')
            np.savez_compressed(temporary, keypoints=keypoints)
            temporary.replace(archive)
            track.update(role_type='low_light_human', pose_observations=str(archive.resolve()))
        accepted = {t['id']: t['runs'] for t in people}
        clean = [[row for row in rows if any(r['first'] <= f < r['end']
                  for r in accepted.get(str(row['id']), ()))] for f, rows in enumerate(found)]
        return people, clean, dict(gain=round(gain, 3), sample_stride=3,
                                   observed_frames=sum(bool(row) for row in clean))
    finally:
        cap.release()
