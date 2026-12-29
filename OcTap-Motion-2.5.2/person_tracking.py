"""Validated person tracks on a shared, explicit-rate full-image timeline."""
import hashlib
import copy
import json
import math
import numpy as np

SCHEMA = 'octap-people-1'


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def validate_boxes(boxes, count, width, height):
    boxes = np.asarray(boxes, dtype=np.float32)
    if boxes.shape != (count, 4) or not np.isfinite(boxes).all() or count < 4:
        raise ValueError('人物轨迹与视频帧数不一致，请重新分析')
    if (boxes[:, 2:] <= boxes[:, :2]).any():
        raise ValueError('人物框无效，请重新分析')
    if (boxes < 0).any() or (boxes[:, (0, 2)] > width+1).any() or (boxes[:, (1, 3)] > height+1).any():
        raise ValueError('人物框超出视频画面，请重新分析')
    return boxes


def visible_runs(observations, max_gap=None, min_frames=None, *, fps=30):
    max_gap = round(.5 * fps) if max_gap is None else max_gap
    min_frames = max(1, round(.5 * fps)) if min_frames is None else min_frames
    """Interpolate only bounded short holes; never extrapolate entry or exit."""
    ids = sorted(set(int(f) for f in observations))
    groups = []
    for frame in ids:
        if not groups or frame-groups[-1][-1]-1 > max_gap:
            groups.append([])
        groups[-1].append(frame)
    result = []
    for observed in groups:
        first, end = observed[0], observed[-1]+1
        if end-first < min_frames or len(observed) < 4:
            continue
        samples = np.asarray([observations[f] for f in observed], dtype=float)
        frames = np.arange(first, end)
        boxes = np.stack([np.interp(frames, observed, samples[:, i]) for i in range(4)], axis=1)
        result.append({'first': first, 'end': end, 'boxes': boxes.tolist(),
                       'observed': np.isin(frames, observed).tolist()})
    return result


def build_tracks(history, width, height, *, fps=30):
    people = {}
    for frame, detections in enumerate(history):
        for row in detections:
            box = np.asarray(row['box'], dtype=float)
            if box.shape != (4,) or not np.isfinite(box).all():
                continue
            box[[0, 2]] = np.clip(box[[0, 2]], 0, width)
            box[[1, 3]] = np.clip(box[[1, 3]], 0, height)
            if (box[2:] <= box[:2]).any():
                continue
            people.setdefault(int(row['id']), {})[frame] = box.tolist()
    tracks = []
    for ident, observations in sorted(people.items()):
        runs = visible_runs(observations, fps=fps)
        if runs:
            tracks.append({'id': str(ident), 'runs': runs,
                           'first': runs[0]['first'], 'end': runs[-1]['end'],
                           'observed_frames': len(observations)})
    return tracks


def validate_manifest(manifest):
    if manifest.get('schema') != SCHEMA:
        raise ValueError('人物分析版本不兼容，请重新分析')
    fps = manifest.get('fps')
    if isinstance(fps, bool) or not isinstance(fps, (int, float)) or not math.isfinite(fps) or fps <= 0:
        raise ValueError('人物分析帧率无效，请重新分析')
    count, width, height = [int(manifest[k]) for k in ('frames', 'width', 'height')]
    if min(count, width, height) <= 0 or not manifest.get('tracks'):
        raise ValueError('没有可用人物轨迹')
    seen = set()
    for track in manifest['tracks']:
        if track['id'] in seen:
            raise ValueError('人物编号重复')
        seen.add(track['id'])
        end_before = 0
        for run in track['runs']:
            first, end = run['first'], run['end']
            if not (isinstance(first, int) and isinstance(end, int) and end_before <= first < end <= count):
                raise ValueError('人物时间段无效')
            validate_boxes(run['boxes'], end-first, width, height)
            if len(run['observed']) != end-first or not run['observed'][0] or not run['observed'][-1]:
                raise ValueError('人物观察帧无效')
            end_before = end
    return manifest


def merge_tracks(manifest, source_id, target_id):
    """Join explicitly chosen identities without filling an invisible interval."""
    validate_manifest(manifest)
    result=copy.deepcopy(manifest)
    by_id={p['id']:p for p in result['tracks']}
    if source_id==target_id or source_id not in by_id or target_id not in by_id:
        raise ValueError('请选择两个不同的人物编号')
    source,target=by_id[source_id],by_id[target_id]
    if any(max(a['first'],b['first'])<min(a['end'],b['end']) for a in source['runs'] for b in target['runs']):
        raise ValueError('这两个编号同时出现，不能合并')
    target['runs']=sorted(target['runs']+source['runs'],key=lambda r:r['first'])
    target['first']=target['runs'][0]['first'];target['end']=target['runs'][-1]['end']
    target['observed_frames']=sum(sum(r['observed']) for r in target['runs'])
    target['source_ids']=list(dict.fromkeys(target.get('source_ids',[target_id])+source.get('source_ids',[source_id])))
    result['tracks']=[p for p in result['tracks'] if p['id']!=source_id]
    return validate_manifest(result)


def _box_overlap(a, b):
    a,b=np.asarray(a),np.asarray(b)
    intersection=np.maximum(0,np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2])).prod()
    return float(intersection/max(1,(a[2:]-a[:2]).prod()+(b[2:]-b[:2]).prod()-intersection))


def _repair_reused_identity(history, width, height, fps):
    """A returning native ID must not steal an uninterrupted, identical box.

    Change only the returning run, never the earlier simultaneous identity.
    Raw detections stay untouched for diagnosis.
    """
    result=copy.deepcopy(history);repairs=[]
    people=build_tracks(history,width,height,fps=fps)
    for source in people:
        for previous,run in zip(source['runs'],source['runs'][1:]):
            first=run['first']
            if first-previous['end'] < .5 * fps:continue
            candidates=[]
            for target in people:
                if target['id']==source['id'] or target['end']!=first:continue
                if not any(max(a['first'],previous['first'])<min(a['end'],previous['end']) for a in target['runs']):continue
                overlap=_box_overlap(target['runs'][-1]['boxes'][-1],run['boxes'][0])
                confidence=[row.get('confidence',1) for frame,identity in [(first-1,target['id']),(first,source['id'])]
                            for row in history[frame] if str(row['id'])==identity]
                if overlap>=.95 and len(confidence)==2 and min(confidence)>=.55:candidates.append(target['id'])
            if len(candidates)!=1:continue
            target=candidates[0]
            for frame in result[first:run['end']]:
                for row in frame:
                    if str(row['id'])==source['id']:row['id']=int(target)
            repairs.append(dict(source=source['id'],target=target,first=first,end=run['end']))
    return result,repairs


def _covered_absence(history, left, right, excluded):
    """Long reconnects require another tracked body covering the missing area."""
    first,end=left['end'],right['first']
    p,q=np.asarray(left['boxes'][-1]),np.asarray(right['boxes'][0])
    covered=0
    for frame in range(first,end):
        box=p+(q-p)*(frame-first+1)/(end-first+1)
        covered+=any(str(row['id']) not in excluded and _box_overlap(box,row['box'])>=.45
                     for row in history[frame])
    return covered/max(1,end-first)>=.85


def reconcile_tracks(history, width, height, signatures, *, fps=30):
    """Conservatively reconnect native appearance matches, then reject weak noise."""
    history,handoffs=_repair_reused_identity(history,width,height,fps)
    people=build_tracks(history,width,height,fps=fps)
    scores={};observed_scores={}
    for index,frame in enumerate(history):
        for row in frame:
            identity=str(row['id']);confidence=float(row.get('confidence',1))
            scores.setdefault(identity,[]).append(confidence)
            observed_scores[identity,index]=confidence
    vectors={}
    for key,bank in signatures.items():
        values=np.asarray(bank,dtype=float)
        if values.ndim==2 and values.shape[0] and values.shape[1] and np.isfinite(values).all():
            vectors[str(key)]=values
    joins=[]
    while True:
        candidates=[]
        for i,a in enumerate(people):
            for b in people[i+1:]:
                if any(max(x['first'],y['first'])<min(x['end'],y['end']) for x in a['runs'] for y in b['runs']):continue
                distances=[];short_continuation=False;adjacent_continuation=False;covered_continuation=False
                for x in a['runs']:
                    for y in b['runs']:
                        left,right=(x,y) if x['end']<=y['first'] else (y,x)
                        left_id,right_id=(a['id'],b['id']) if left is x else (b['id'],a['id'])
                        gap=right['first']-left['end']
                        if not 0<=gap<=10*fps:continue
                        p,q=np.asarray(left['boxes'][-1]),np.asarray(right['boxes'][0])
                        height_scale=max(1,((p[3]-p[1])+(q[3]-q[1]))/2)
                        distance=np.linalg.norm((p[:2]+p[2:]-q[:2]-q[2:])/2)/height_scale
                        size_ratio=(p[3]-p[1])/max(1,q[3]-q[1])
                        covered=(gap>3*fps and distance<=.25 and .8<=size_ratio<=1.25
                                 and _covered_absence(history,left,right,{a['id'],b['id']}))
                        covered_continuation |= covered
                        if (gap<=3*fps or covered) and distance<=1.25 and .4<=size_ratio<=2.5:distances.append(distance)
                        if gap<=fps and distance<=.25 and .7<=size_ratio<=1.4:short_continuation=True
                        if gap<=1 and distance<=.05 and .9<=size_ratio<=1.1:
                            intersection=np.maximum(0,np.minimum(p[2:],q[2:])-np.maximum(p[:2],q[:2])).prod()
                            union=(p[2:]-p[:2]).prod()+(q[2:]-q[:2]).prod()-intersection
                            endpoints=min(observed_scores.get((left_id,left['end']-1),0),
                                          observed_scores.get((right_id,right['first']),0))
                            # Adjacent, high-confidence boxes can inherit a new
                            # tracker number without any actual disappearance.
                            adjacent_continuation |= intersection/max(1,union)>=.85 and endpoints>=.6
                va,vb=vectors.get(a['id']),vectors.get(b['id'])
                if not distances or va is None or vb is None or va.shape[1]!=vb.shape[1]:continue
                va=va/np.maximum(np.linalg.norm(va,axis=1,keepdims=True),1e-8)
                vb=vb/np.maximum(np.linalg.norm(vb,axis=1,keepdims=True),1e-8)
                similarity=va@vb.T
                # A short fragment must consistently resemble a longer identity;
                # one accidentally similar or occluded frame is insufficient.
                score=float(np.median(np.max(similarity,axis=1 if len(va)<=len(vb) else 0)))
                if len(va)==len(vb):score=min(score,float(np.median(np.max(similarity,axis=0))))
                # Detector features vary with body pose. For a sub-second gap,
                # require tight position/scale continuity plus several appearance
                # samples and a strong best match, rather than lowering the
                # appearance requirement for every long absence.
                qualified=adjacent_continuation or score>=.94 or (covered_continuation and min(len(va),len(vb))>=3
                                        and score>=.6 and float(similarity.max())>=.97) or (short_continuation and min(len(va),len(vb))>=3
                                        and score>=.65 and float(similarity.max())>=.9)
                candidates.append((score,a['id'],b['id'],qualified,adjacent_continuation))
        eligible=[]
        for score,a,b,qualified,adjacent in candidates:
            alternatives=[s for s,c,d,_,_ in candidates if (c,d)!=(a,b) and ({a,b}&{c,d})]
            if qualified and (not alternatives or score-max(alternatives)>=.06):eligible.append((score,a,b,adjacent))
        if not eligible:break
        score,a,b,adjacent=max(eligible)
        first={p['id']:p['first'] for p in people}
        target,source=sorted((a,b),key=lambda k:(first[k],int(k)))
        manifest=dict(schema=SCHEMA,fps=30,frames=len(history),width=width,height=height,tracks=people)
        people=merge_tracks(manifest,source,target)['tracks']
        vectors[target]=np.concatenate((vectors[target],vectors[source]),axis=0)
        joins.append(dict(source=source,target=target,similarity=round(score,5),
                          method='adjacent_boxes' if adjacent else 'appearance_continuity'))
    accepted=[];rejected=[]
    for person in people:
        confidence=[s for identity in person.get('source_ids',[person['id']]) for s in scores.get(identity,[])]
        median=float(np.median(confidence)) if confidence else 0
        if median<.5:
            rejected.append(dict(id=person['id'],reason='low_median_confidence',median=round(median,4)))
        else:accepted.append(person)
    return accepted,dict(joins=joins,rejected=rejected,handoffs=handoffs)
