"""Confirm an isolated hand that a person detector attached to another face."""
from pathlib import Path
import json
import subprocess
import sys

import numpy as np


def face_spill(primary, candidate, boxes, width, height):
    """Protect any independent face or articulated body inside the smaller crop."""
    inside = ((candidate[..., :2] >= boxes[:, None, :2]) &
              (candidate[..., :2] <= boxes[:, None, 2:])).all(axis=2)
    visible = inside & (candidate[..., 2] > .45)
    anchored = visible[:, :5].sum(axis=1) >= 2
    for a, b in ((5, 7), (6, 8), (5, 11), (6, 12), (13, 15), (14, 16)):
        anchored |= visible[:, a] & visible[:, b]
    if (anchored[:-1] & anchored[1:]).any():
        return False
    lead = primary[:, :3]
    other = candidate[:, :3]
    stable_face = (lead[..., 2] >= .70).all(axis=1)
    if stable_face.mean() < .85:
        return False
    separation = np.linalg.norm(lead[..., :2] - other[..., :2], axis=2)
    copied = (~inside[:, :3] & (other[..., 2] >= .48) &
              (separation < .045*np.hypot(width, height))).sum(axis=1) >= 2
    return (copied & stable_face).mean() >= .45


def hand_samples(video, indices, boxes):
    try:
        from . import hand_runtime
    except ImportError:
        import hand_runtime
    py, model = hand_runtime.python_path(), hand_runtime.model_path()
    if not py.is_file() or not model.is_file():
        return []
    args = dict(video=str(video), indices=indices.tolist(), boxes=boxes.tolist(), model=str(model))
    try:
        child = subprocess.run([str(py), '-E', '-s', '-B', str(Path(__file__).resolve())],
            input=json.dumps(args).encode(), stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            timeout=35, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0), check=True)
        return json.loads(child.stdout)
    except (OSError, subprocess.SubprocessError, ValueError):
        return []


def confirmed_run(rows, tracks, read_pose, width, height, video):
    # Both source tracks must persist through the same extreme close-up.
    if len(rows) != 2 or len(tracks) != 2:
        return {}
    size = np.array([width, height])
    for lead, other in ((rows[0], rows[1]), (rows[1], rows[0])):
        first, end = other['first'], other['end']
        if end-first < 10 or lead['first'] > first or lead['end'] < end:
            continue
        segments = []
        for row in (lead, other):
            runs = [r for r in tracks[row['person_id']]['runs'] if r['first']<=first and r['end']>=end]
            if len(runs) != 1:
                break
            run = runs[0]
            sl = slice(first-run['first'], end-run['first'])
            if not run.get('observed') or np.mean(run['observed'][sl]) < .85:
                break
            segments.append(np.asarray(run['boxes'][sl], float))
        if len(segments) < 2:
            continue
        owner, boxes = segments
        primary_size = (owner[:, 2:]-owner[:, :2])/size
        span = (boxes[:, 2:]-boxes[:, :2])/size
        if np.mean((primary_size > [.78, .80]).all(axis=1)) < .85:
            continue
        side = max(np.mean(boxes[:, 0]<.035*width), np.mean(boxes[:, 2]>.965*width))
        bounded = ((span > [.20, .30]) & (span < [.62, .74])).all(axis=1)
        if side < .85 or bounded.mean() < .85:
            continue
        a = read_pose(lead)[first-lead['first']:end-lead['first']]
        b = read_pose(other)[:end-first]
        if len(a)!=len(boxes) or len(b)!=len(boxes) or not face_spill(a, b, boxes, width, height):
            continue
        samples = np.linspace(0, len(b)-1, min(8, len(b))).round().astype(int)
        frames = hand_samples(video, first+samples, boxes[samples])
        if len(frames) >= 5 and len(frames) >= .72*len(samples) and np.ptp(frames) >= .55*(end-first):
            return {(other['person_id'], other['run']): dict(
                reason='visible hand in edge crop; estimated face belongs to another tracked person',
                reference_person_id=lead['person_id'], hand_observations_30fps=frames)}
    return {}


def reconcile_identity(confirmed, shot, nodes, cast, identities, similarity):
    """Retest only this face: the false hand was a competing cast assignment."""
    for (hand, _), evidence in confirmed.items():
        owner = evidence['reference_person_id']
        current, alternative = identities[owner], identities[hand]
        if current == alternative:
            continue
        vectors = next((n['vectors'] for n in nodes if n['shot']==shot and n['track']['id']==owner), [])
        if not len(vectors):
            continue
        others = {}
        for n in nodes:
            key = n['shot'], n['track']['id']
            if n['shot']==shot or not len(n['vectors']):
                continue
            cast_scores = others.setdefault(n['shot'], {})
            ident = cast[key]
            cast_scores[ident] = max(cast_scores.get(ident, 0.), similarity(vectors, n['vectors']))
        votes = []
        for scores in others.values():
            if current not in scores or alternative not in scores or max(scores.values())<.56:
                continue
            separation = scores[alternative] - max(v for k,v in scores.items() if k!=alternative)
            votes.append(separation)
        if len(votes)>=4 and np.median(votes)>.05 and np.mean(np.array(votes)>.025)>=.72:
            identities[owner] = alternative
            evidence.update(previous_face_identity=current, face_identity=alternative,
                            shared_reference_shots=len(votes), median_appearance_margin=round(float(np.median(votes)), 4))


def observe(args):
    import cv2
    import mediapipe as mp
    from finger_worker import hand_landmarker_options, hand_model_buffer
    cv2.setNumThreads(1)
    options = hand_landmarker_options(mp, hand_model_buffer(args['model']))
    capture = cv2.VideoCapture(args['video'])
    hits = []
    seen = set()
    try:
        rate = capture.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(rate) or rate <= 0:
            return []
        with mp.tasks.vision.HandLandmarker.create_from_options(options) as detector:
            for frame, box in zip(args['indices'], args['boxes']):
                native = round(frame*rate/30.)
                if native in seen:
                    continue
                seen.add(native)
                capture.set(cv2.CAP_PROP_POS_FRAMES, native)
                ok, image = capture.read()
                if not ok:
                    continue
                height, width = image.shape[:2]
                x, y, r, b = np.clip(np.round(box), 0, [width, height, width, height]).astype(int)
                if min(r-x, b-y) < 32:
                    continue
                crop = cv2.resize(image[y:b, x:r], (max(1, round(320*(r-x)/max(r-x, b-y))),
                                                     max(1, round(320*(b-y)/max(r-x, b-y)))))
                data = np.ascontiguousarray(crop[:, :, ::-1])
                result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=data))
                if not result.hand_landmarks:
                    continue
                uv = np.array([[k.x, k.y] for k in result.hand_landmarks[0]])
                palm = uv[[0,5,9,13,17]].mean(axis=0)
                if (np.isfinite(uv).all() and ((palm>.04)&(palm<.96)).all() and
                        (np.ptp(uv, axis=0)>[.38, .32]).all()):
                    hits.append(frame)
    finally:
        capture.release()
    return hits


if __name__ == '__main__':
    print(json.dumps(observe(json.load(sys.stdin.buffer))))
