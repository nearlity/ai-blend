"""Per-track ViTPose admission. Never shorten a 30 Hz body input or invent witnesses."""
from collections import Counter
import os

import numpy as np


POLICY = 'source-arm-2d-v1'
KINDS = ('missing', 'measured', 'exact_copy', 'propagated', 'withheld', 'masked')
MISSING, MEASURED, COPY, PROPAGATED, WITHHELD, MASKED = range(len(KINDS))


def mode(job):
    value = str(job.get('pose_sampling') or os.getenv('OCTAP_MOTION_POSE_SAMPLING') or 'DEDUP').upper()
    return value if value in ('FULL', 'DEDUP', 'ADAPTIVE', 'WINDOW') else 'FULL'


def _risk(box, observed, rivals, size):
    a = np.asarray(box, float)
    if not observed or np.any(a[:2] <= 2.) or np.any(a[2:] >= size-2.):
        return True
    for other in rivals:
        if (np.minimum(a[2:], other[2:]) > np.maximum(a[:2], other[:2])).all():
            return True
    return False


def _schedule(images, rows, key):
    """Keep scene changes, edges, overlaps and sharp motion at the original cadence."""
    import cv2
    if len(rows) < 5 or np.diff(list(rows)).max(initial=1) != 1:
        return 'boundary'
    before = last_box = None
    ordinary = False
    for f, (box, direct, rivals) in rows.items():
        image = images[f]
        if _risk(box, direct, rivals, np.array(image.shape[1::-1])):
            return 'entry_or_overlap'
        x,y,r,b = np.rint(box).astype(int)
        if min(r-x,b-y) < 12:
            return 'small_crop'
        patch = cv2.resize(image[y:b,x:r], (48,72), interpolation=cv2.INTER_AREA)
        if before is not None:
            delta = np.abs(np.subtract(patch, before, dtype=np.int16)).max(axis=2)
            local = delta.reshape(12,6,8,6).mean((1,3)).max()
            speed = float(np.max(np.abs(np.asarray(box)-last_box)) / (b-y))
            if local > 22. or speed > .03 or delta.mean() > 11.:
                return 'fast'
            ordinary |= local > 6. or speed > .008 or delta.mean() > 3.
        before, last_box = patch, np.asarray(box)
    return 'moving' if ordinary else 'quiet'


def _holdout(a, b, witness, t, height):
    """Test unseen source pixels before accepting a proposed gap."""
    points = np.stack((a, b, witness))[:,5:]
    valid = points[:,:,2] >= .5
    if not np.isfinite(points).all() or np.any(valid != valid[:1]) or valid[0].sum() < 6:
        return False
    visible = valid[0]
    expected = (1.-t)*points[0,visible,:2]+t*points[1,visible,:2]
    delta = np.linalg.norm(points[2,visible,:2]-expected,axis=1)
    travel = np.linalg.norm(points[1,visible,:2]-points[0,visible,:2],axis=1)
    return delta.max() <= max(2., .012*height) and travel.max() <= max(5., .12*height)


def _fill(points, dense, kind, first, last):
    for f in range(first+1, last):
        t = (f-first)/(last-first)
        dense[f] = (1.-t)*points[first] + t*points[last]
        dense[f,:,2] = np.minimum(points[first,:,2],points[last,:,2])*.85
        kind[f] = PROPAGATED


def sample(cap, count, boxes, own_ids, history, clock, policy, measure, filter_pose, rivals_for, cancel):
    """The input frames remain local to a bounded block. No cache crosses actors or models."""
    adaptive = policy in ('ADAPTIVE','WINDOW')
    arrays = {key: (np.zeros((count,17,3), np.float32), np.zeros((count,17,3), np.float32),
                    np.zeros(count, np.uint8)) for key in boxes}
    collisions = {key:[] for key in boxes}
    withheld = {key:[] for key in boxes}
    costs = {key:Counter() for key in boxes}
    calls = {key:set() for key in boxes}
    previous = {}
    block = 10 if adaptive else 1
    last_image = None
    for start in range(0,count,block):
        images, copies = {}, set()
        for f in range(start,min(count,start+block)):
            cancel()
            ok, image = cap.read()
            if not ok:
                raise ValueError('完整姿态观测解码不完整')
            if policy != 'FULL' and last_image is not None and np.array_equal(image, last_image):
                copies.add(f)
            images[f] = last_image = image
        for key, track in boxes.items():
            rows = {f:(*track[f], rivals_for(history[f],own_ids[key]) if history is not None else ())
                    for f in images if f in track}
            if not rows:
                continue
            points, dense, kind = arrays[key]
            cost = costs[key]
            cost['requested'] += len(rows)
            schedule = _schedule(images, rows, key) if adaptive else 'full'
            step = {'moving':3, 'quiet':9}.get(schedule, 1)
            cost[schedule] += len(rows)
            frames = list(rows)
            anchors = sorted(set(frames[::step]+[frames[-1]]))
            measured = {}

            def evaluate(f):
                if f in measured:
                    return
                cancel()
                box, direct, rivals = rows[f]
                cache = previous.get(key)
                if f in copies and cache and cache[0] == f-1 and np.array_equal(cache[1],box):
                    raw = cache[2]
                    kind[f] = COPY
                else:
                    raw = measure(images[f], box)
                    kind[f] = MEASURED
                    cost['inferred'] += 1
                    calls[key].add(f)
                previous[key] = (f,box,raw)
                if kind[f] == COPY:
                    cost['exact_copy'] += 1
                adopted, overlap = filter_pose(raw,rivals,direct)
                if overlap:
                    collisions[key].append(f)
                if adopted is None:
                    kind[f] = WITHHELD
                    withheld[key].append(f)
                else:
                    points[f] = dense[f] = adopted
                measured[f] = overlap or adopted is None

            for f in anchors:
                evaluate(f)
            for a,b in zip(anchors, anchors[1:]):
                if b-a < 2:
                    continue
                mid = (a+b)//2
                evaluate(mid)
                cost['holdouts'] += 1
                box = rows[mid][0]
                if any(measured[i] for i in (a,mid,b)) or not _holdout(
                        points[a],points[b],points[mid],(mid-a)/(b-a),box[3]-box[1]):
                    cost['expanded_windows'] += 1
                    for f in range(a+1,b):
                        evaluate(f)
                else:
                    _fill(points,dense,kind,a,mid)
                    _fill(points,dense,kind,mid,b)

    report = {}
    for key, (points,dense,kind) in arrays.items():
        distinct = None
        if clock is not None and len(clock)==count:
            distinct = len({clock[i] for i in calls[key] if clock[i]>=0})
        report[key] = dict(costs[key], unique_source_inputs=distinct,
                           propagated=int((kind==PROPAGATED).sum()), withheld=len(withheld[key]),
                           inference_ticks=sorted(calls[key]))
        collisions[key].sort()
        withheld[key].sort()
    return arrays, collisions, withheld, report


def save(path, points, dense, kind, clock, *, masked=None):
    """Only keypoints are raw image evidence. body_input is a separate GVHMR tensor."""
    metadata = dict(keypoints=points, body_input=dense, observation_kind=kind,
                    kind_names=np.asarray(KINDS), measured_joints=(points[...,2] > 0),
                    tracking_seconds=np.arange(len(kind),dtype=np.float64)/30.)
    if clock is not None and len(clock)==len(kind):
        metadata['decoded_source_frames'] = np.asarray(clock, np.int64)
    if masked is not None:
        metadata['masked_frames'] = masked
    np.savez_compressed(path, **metadata)


def image_evidence(track, row, points):
    """Keep inferred rows out of visibility, depth and identity tests."""
    policy = row.get('metadata',{}).get('pose_sampling',{})
    if not policy.get('propagated'):
        return points
    with np.load(track['pose_observations'],allow_pickle=False) as record:
        raw = record['keypoints'][row['first']:row['end']]
    if raw.shape != points.shape:
        raise ValueError('人体动作与原片观测时间轴不一致')
    return raw


def receipt(source, shot, manifest, actors, bodies, analysis, pair):
    """A small, source-clock index. The separate NPZ keeps per-joint scores and solver inputs."""
    if __package__:
        from .storage import file_hash
    else:
        from storage import file_hash
    tracks = []
    for item in manifest['tracks']:
        key = str(item['id'])
        assignments = [a for a in actors if key in map(str,a.get('source_person_ids',()))]
        record = dict(track=key, actor_ids=[str(a['id']) for a in assignments],
                      identities=[str(a.get('color_id',a['id'])) for a in assignments],
                      visibility=[a.get('joint_visibility') for a in assignments])
        tracks.append(record)
        if item.get('nested_wrist_observations'):
            record['nested_wrist_observations'] = item['nested_wrist_observations']
        if item.get('pose_source') != 'vitpose_h_full_frame':
            record['state'] = 'other_detector_or_unavailable'
            continue
        path = item['pose_observations']
        with np.load(path,allow_pickle=False) as raw:
            points = raw['keypoints']
            record.update(state='captured',path=path,sha256=file_hash(path),
                          score_ge_half_by_joint=(points[...,2]>=.5).sum(0).tolist())
            if 'observation_kind' in raw:
                kind = raw['observation_kind']
                record['sources'] = {name:int((kind==i).sum()) for i,name in enumerate(KINDS)}
    first,end = shot['first'],shot['end']
    clock = manifest.get('decoded_source_frames',[])
    return dict(schema='octap-observations-1',shot=shot['id'],source_sha256=source['source_sha256'],
                clock='tracking index to zero-based source exposure',range=[first,end],
                source_pts_s=source.get('source_pts_s',[])[first:end],
                source_exposures=[first+i if 0 <= i < end-first else None for i in clock],
                skeleton='coco17', scores='detector confidence, not identity validation',tracks=tracks,
                sampling=manifest['pose_sampling'],vitpose=analysis.get('source_pose'),
                masked=analysis.get('contact_pose_rebuild'),closeint_windows=pair.get('windows',[]),
                bodies=[dict(track=row['person_id'],run=row['run'],
                         body_seconds=row.get('metadata',{}).get('body_seconds'),
                         inference=row.get('metadata',{}).get('pose_sampling')) for row in bodies])

