"""Recover a coherent short court cut without counting its padded tail."""
from copy import copy
from pathlib import Path
import numpy as np

if __package__:
    from .person_tracking import visible_runs, _box_overlap
else:
    from person_tracking import visible_runs, _box_overlap


def _paths(rows, reference):
    from scipy.optimize import linear_sum_assignment
    h0=np.median(reference[:,3]-reference[:,1])
    bottom=reference[:,3]
    tracks=[]
    for frame, detections in enumerate(rows):
        good=[]
        for x,y,u,v,score,_ in detections:
            height=v-y
            if (.66*h0<height<1.26*h0 and bottom.min()-.69*h0<v<bottom.max()+.28*h0
                    and .15<(u-x)/height<1.3):
                good.append([float(x),float(y),float(u),float(v),float(score)])
        active=[p for p in tracks if frame-p[-1][0]<=2]
        cost=np.full((len(active),len(good)),1.e4)
        for j,path in enumerate(active):
            t,(a,b,c,d,_)=path[-1]
            for k,(x,y,u,v,score) in enumerate(good):
                dist=np.hypot((x+u-a-c)*.5,v-d)/(d-b)
                ratio=(v-y)/(d-b)
                if .74<ratio<1.35 and dist<.24*(frame-t):
                    cost[j,k]=dist+.4*abs(ratio-1)-.1*score
        left=set(range(len(good)))
        for j,k in zip(*linear_sum_assignment(cost)):
            if cost[j,k]<1.e3:
                active[j].append((frame,good[k]))
                left.remove(k)
        tracks.extend([[(frame,good[k])] for k in sorted(left)])
    for path in tracks:
        scores=np.array([b[4] for _,b in path])
        if len(path)>=max(4,.60*len(rows)) and (scores>=.5).sum()>=2 and scores.mean()>=.49:
            yield path


def _clock_groups(count,fps,clock,total):
    """Map unique real source exposures to 30 Hz worker ticks, excluding tpad."""
    if not clock:
        if abs(fps-30.)>.01:
            return {}
        clock=range(total)
    if len(clock)!=total or clock[0]!=0 or any(b<a for a,b in zip(clock,clock[1:])):
        return {}
    groups={}
    for t,source in enumerate(clock):
        if source>=count:
            break
        groups.setdefault(source,[]).append(t)
    return groups if 4<=len(groups) and len(groups)<total else {}


def _restore(people,history,rows,reference,groups=None):
    # Only add evidence missing from the source interval. Keep a native
    # track's existing samples and public identity, including across padding.
    ids={int(i):p for p in people for i in p.get('source_ids',[p['id']])}
    fresh=1+max([*ids,*(int(r['id']) for frame in history for r in frame)],default=0)
    changed=[]
    for unique in _paths(rows,reference):
        # Only now replicate boxes on duplicated CFR exposures. A repeated
        # image can never increase a candidate's support or confidence.
        path=unique if groups is None else [(t,b) for j,b in unique for t in groups[j]]
        hits={}
        for t,box in path:
            for old in history[t]:
                if _box_overlap(old['box'],box[:4])>.50:
                    hits.setdefault(int(old['id']),[]).append(t)
        if len(hits)>1:
            continue
        ident=next(iter(hits),fresh)
        prior=ids.get(ident)
        if prior and (len(prior['runs'])!=1 or prior['first']<=path[0][0]):
            continue
        # A nearer dancer or referee may already have a composed trajectory
        # even when its native detector labels are gone.
        if any(p is not prior and any(
                run['first']<=t<run['end'] and _box_overlap(run['boxes'][t-run['first']],b[:4])>.46
                for run in p['runs'] for t,b in path) for p in people):
            continue
        if prior and (prior['first']>path[-1][0] or not hits):
            continue
        samples={t:b[:4] for t,b in path}
        if prior:
            old=prior['runs'][0]
            samples.update({old['first']+j:b for j,b in enumerate(old['boxes']) if old['observed'][j]})
        runs=visible_runs(samples,max_gap=1,min_frames=4)
        if len(runs)!=1 or runs[0]['end']!=max(samples)+1:
            continue
        target=prior if prior else dict(id=str(ident),source_ids=[str(ident)])
        target.update(runs=runs,first=runs[0]['first'],end=runs[0]['end'],observed_frames=len(samples))
        if not prior:
            people.append(target)
            ids[ident]=target
            if ident==fresh:
                fresh+=1
        for t,b in path:
            if not any(int(row['id'])==ident for row in history[t]):
                history[t].append(dict(id=ident,box=b[:4],confidence=b[4],recovery='short_court'))
        changed.append(dict(id=ident,observations=len(unique),extended=bool(prior)))
    return changed


def recover(prepared,people,history,width,height,model,device,job,cancel,*,clock=None):
    count=job.get('pair_frame_count')
    fps=job.get('pair_shot_fps')
    if (not job.get('court_witness') or not isinstance(count,int) or not fps
            or not 4<=count<=fps*.45 or len(people)<3 or len(people)>9
            or Path(job.get('input') or '').name!='input-padded.mp4'):
        return
    import cv2
    import torch
    source=Path(prepared).with_name('input.mp4')
    groups=_clock_groups(count,fps,clock,len(history))
    if not groups or not source.is_file() or model.predictor is None:
        return
    n=len(groups)
    ref=np.asarray([r['box'] for ticks in groups.values() for r in history[ticks[0]]])
    if len(ref)<n*2 or not .12*height<np.median(ref[:,3]-ref[:,1])<.47*height:
        return
    # Use the resident network one image at a time. Avoid triggering the
    # persistent BoT-SORT callbacks or allocating a second detector.
    if device==0 and torch.cuda.mem_get_info(0)[0]<768*1024**2:
        return
    base=model.predictor
    pred=copy(base)
    pred.args=copy(base.args)
    pred.imgsz=[960,960]
    pred.args.iou=.5
    pred.args.conf=.22
    pred._feats=None
    rows=[]
    # Decoding the original avoids losing small jerseys in a second encode.
    # Stay on the unpadded cut when the original reader cannot seek exactly.
    raw=Path(job.get('court_source') or '')
    start=job.get('court_start')
    cap=None
    if raw.is_file() and isinstance(start,int) and start>=0:
        cap=cv2.VideoCapture(str(raw))
        if not (cap.isOpened() and int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))==width
                and int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))==height
                and cap.set(cv2.CAP_PROP_POS_FRAMES,start)
                and abs(cap.get(cv2.CAP_PROP_POS_FRAMES)-start)<.1):
            cap.release()
            cap=None
    if cap is None:
        cap=cv2.VideoCapture(str(source))
    try:
        with torch.inference_mode():
            for index in range(count):
                cancel()
                if index not in groups:
                    if not cap.grab():
                        return
                    continue
                ok,image=cap.read()
                if not ok or image.shape[:2]!=(height,width):
                    return
                data=pred.preprocess([image])
                result=pred.postprocess(pred.inference(data),data,[image])[0]
                rows.append(result.boxes.data.cpu().numpy().tolist())
                del data,result
    except torch.cuda.OutOfMemoryError:
        return
    finally:
        cap.release()
        if hasattr(base,'_feats'):
            base._feats=None
    return _restore(people,history,rows,ref,list(groups.values()))
