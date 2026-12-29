"""Local, shot-level recovery of biped characters which COCO labels as animals."""
from pathlib import Path

import numpy as np

import person_tracking as tracks

ANIMALS = tuple(range(14, 24)) + (77,)  # COCO animals and teddy bear


def _inside(points, box):
    low, high = np.asarray(box[:2]), np.asarray(box[2:])
    margin = (high - low) * .08
    return np.all((points[:, :2] >= low - margin) & (points[:, :2] <= high + margin), axis=1)


def has_body(points, box):
    """Ask for the topology of a standing biped, not just a detector label."""
    points = np.asarray(points)
    weights = np.where(_inside(points, box), points[:, 2], 0.)
    if weights[5:7].mean() < .30 or weights[11:13].mean() < .28:
        return False
    shoulder = points[5:7, :2].mean(axis=0)
    pelvis = points[11:13, :2].mean(axis=0)
    scale = max(box[2] - box[0], box[3] - box[1])
    trunk = pelvis - shoulder
    leg = (weights[13:17] >= .30) & (points[13:17, 1] > pelvis[1] + .07 * scale)
    return bool(trunk[1] > max(.13 * scale, .60 * abs(trunk[0])) and leg.any())


def has_portrait(points, box):
    """Protect cropped people when the face is visible but the hips are absent."""
    points = np.asarray(points)
    valid = _inside(points, box) & (points[:, 2] >= .35)
    face = points[:5, :2][valid[:5]]
    return bool(len(face) >= 3 and np.ptp(face[:, 0]) > .035 * (box[2] - box[0]))


def wide_detail(box, width, height):
    x, y, right, bottom = box
    return (right - x > .52 * width and right - x > 1.15 * (bottom - y)
            and y < .025 * height and (x < .025 * width or right > .975 * width))


def _attach(history, sampled, width, height, *, minimum_area=.035):
    """Associate detections spatially even when the predicted animal label changes."""
    last = {}
    for frame, rows in sampled:
        rows = [row for row in rows if np.prod(np.subtract(row['box'][2:], row['box'][:2]))
                >= minimum_area * width * height]
        matches = []
        for i, row in enumerate(rows):
            for ident, (previous, box) in last.items():
                if frame - previous <= 15:
                    overlap = tracks._box_overlap(row['box'], box)
                    if overlap >= .32:
                        matches.append((overlap, i, ident))
        owners, used = {}, set()
        for _, i, ident in sorted(matches, reverse=True):
            if i not in owners and ident not in used:
                owners[i] = ident
                used.add(ident)
        for i, row in enumerate(rows):
            ident = owners[i] if i in owners else len(last) + 1
            last[ident] = frame, row['box']
            history[frame].append(dict(row, id=ident))
    return tracks.build_tracks(history, width, height)


def _detect(model, cap, count, device, cancel):
    import cv2
    # Ultralytics keeps tracker callbacks and predictor state on the YOLO object.
    # This worker owns the object and has already finished the native person pass.
    model.reset_callbacks()
    model.predictor = None
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    for frame in range(count):
        cancel()
        if not cap.grab():
            raise ValueError('拟人角色分析视频解码不完整')
        if frame % 3 and frame != count - 1:
            continue
        ok, image = cap.retrieve()
        if not ok:
            raise ValueError('拟人角色分析视频解码不完整')
        result = model.predict(image, classes=[0, *ANIMALS], conf=.1, device=device,
                               half=device == 0, verbose=False)[0].boxes
        rows = [{'box': box, 'confidence': score, 'category': int(category)}
                for box, score, category in zip(result.xyxy.cpu().tolist(),
                                                result.conf.cpu().tolist(), result.cls.cpu().tolist())]
        yield frame, rows


def _activation(root):
    checkpoint = Path(root) / 'models/checkpoints/rtmpose/rtmpose-m.onnx'
    if not checkpoint.is_file():
        return None
    try:
        from rtmlib import RTMPose
    except ImportError:
        return None
    return RTMPose(str(checkpoint), model_input_size=(192, 256), device='cpu', backend='onnxruntime')


def _positions(run, count, limit):
    offsets = np.flatnonzero(run['observed'][:max(0, count - run['first'])])
    if not len(offsets):
        return []
    return offsets[np.linspace(0, len(offsets) - 1, min(limit, len(offsets)), dtype=int)].tolist()


def _pose(cap, model, frame, box):
    import cv2
    if int(cap.get(cv2.CAP_PROP_POS_FRAMES)) != frame:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
    ok, image = cap.read()
    if not ok:
        raise ValueError('拟人姿态视频解码不完整')
    xy, scores = model(image, bboxes=[box])
    return np.column_stack((xy[0], scores[0])).astype(np.float32)


def _duplicate_run(run, samples, poses, accepted):
    """Overlapping labels may identify the same puppet. Compare body joints before dropping a run."""
    for previous, keypoints in accepted:
        for prior in previous['runs']:
            overlap = min(run['end'], prior['end']) - max(run['first'], prior['first'])
            if overlap < .90 * (run['end'] - run['first']):
                continue
            matches = comparable = 0
            for i in samples:
                frame = run['first'] + i
                if not prior['first'] <= frame < prior['end']:
                    continue
                box = run['boxes'][i]
                other_box = prior['boxes'][frame - prior['first']]
                if tracks._box_overlap(box, other_box) < .53:
                    continue
                a, b = poses[frame][5:], keypoints[frame, 5:]
                valid = np.minimum(a[:, 2], b[:, 2]) >= .30
                if valid.sum() < 4:
                    continue
                comparable += 1
                scale = max(box[2] - box[0], box[3] - box[1])
                difference = np.linalg.norm(a[valid, :2] - b[valid, :2], axis=1)
                matches += np.median(difference) <= .055 * scale
            if matches >= max(3, .65 * comparable, .50 * len(samples)):
                return previous['id']
    return None


def resolve(prepared, source, people, frame_count, width, height, detector, device, root,
            previous_anthropomorphic, cancel):
    import cv2
    directory = Path(prepared).parent
    count = frame_count
    # Very short shots are padded for the 3D backend. Repetitions are not observations.
    original = directory / 'input.mp4'
    if Path(source).name == 'input-padded.mp4' and original.is_file():
        reader = cv2.VideoCapture(str(original))
        try:
            fps = reader.get(cv2.CAP_PROP_FPS)
            if fps > 0:
                count = min(frame_count, max(1, round(reader.get(cv2.CAP_PROP_FRAME_COUNT) * 30 / fps)))
        finally:
            reader.release()
    report = {'policy': 'animal-biped-1', 'observed_frames': count, 'suppress_body_proxy': False}
    if people:
        if not previous_anthropomorphic or len(people) != 1:
            return people, dict(report, decision='native_people')
        # Only inspect a new extreme close-up following a confirmed character shot.
        samples = [(run['first'] + i, run['boxes'][i]) for run in people[0]['runs']
                   for i in _positions(run, count, 6)]
        if not samples or not all(wide_detail(box, width, height) for _, box in samples):
            return people, dict(report, decision='native_people')
    cap = cv2.VideoCapture(str(prepared))
    try:
        candidates = []
        if not people:
            history = [[] for _ in range(count)]
            candidates = _attach(history, _detect(detector, cap, count, device, cancel), width, height)
            if not candidates:
                return [], dict(report, decision='no_biped', checks=[])
        model = _activation(root)
        if model is None:
            return people, dict(report, decision='pose_model_unavailable')
        if people:
            if len(samples) < 2:
                return people, dict(report, decision='native_people')
            for frame, box in samples:
                cancel()
                points = _pose(cap, model, frame, box)
                if has_body(points, box) or has_portrait(points, box):
                    return people, dict(report, decision='native_people')
            return [], dict(report, decision='partial_detail', checked=len(samples), suppress_body_proxy=True)
        accepted, checks = [], []
        for candidate in sorted(candidates, key=lambda item: -item['observed_frames']):
            ident = int(candidate['id'])
            keep, cached = [], {}
            for run in candidate['runs']:
                observations = [row for rows in history[run['first']:run['end']] for row in rows
                                if row['id'] == ident and row['category'] in ANIMALS]
                if len(observations) < 3 or max(row['confidence'] for row in observations) < .4:
                    continue
                samples = _positions(run, count, 11)
                body_count = 0
                for i in samples:
                    cancel()
                    frame, box = run['first'] + i, run['boxes'][i]
                    points = cached[frame] = _pose(cap, model, frame, box)
                    body_count += has_body(points, box)
                checks.append(dict(id=ident, first=run['first'], end=run['end'],
                                   samples=len(samples), body_count=body_count))
                if body_count >= max(3, .48 * len(samples)):
                    duplicate = _duplicate_run(run, samples, cached, accepted)
                    if duplicate is None:
                        keep.append(run)
                    else:
                        checks[-1]['duplicate_of'] = duplicate
            if not keep:
                continue
            keypoints = np.zeros((frame_count, 17, 3), dtype=np.float32)
            for run in keep:
                for i, box in enumerate(run['boxes']):
                    cancel()
                    frame = run['first'] + i
                    keypoints[frame] = cached[frame] if frame in cached else _pose(cap, model, frame, box)
            path = directory / f'anthro-{ident}-pose.npz'
            temporary = path.with_suffix('.tmp.npz')
            import anthro_silhouette
            original_shot = directory / 'input.mp4'
            sole = anthro_silhouette.measure(original_shot if original_shot.is_file() else source,
                                             keep, keypoints, cancel)
            np.savez_compressed(temporary, keypoints=keypoints, sole_y=sole)
            temporary.replace(path)
            character = dict(candidate, runs=keep, first=keep[0]['first'], end=keep[-1]['end'],
                             observed_frames=sum(sum(run['observed']) for run in keep),
                             role_type='anthropomorphic', pose_observations=str(path.resolve()))
            accepted.append((character, keypoints))
        verified = [character for character, _ in accepted]
        return verified, dict(report, decision='anthropomorphic' if verified else 'no_biped', checks=checks)
    finally:
        cap.release()
