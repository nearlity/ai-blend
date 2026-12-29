"""Distinguish a short second performer and a cutaway from ordinary occlusion."""
from pathlib import Path
import numpy as np


def _trailing_candidates(people, history, width, height):
    """A cut can truncate a second walker before the normal half-second minimum."""
    # This recovery runs on people_worker’s fixed 30 Hz tracking clock.
    known = {str(i) for actor in people for i in actor.get('source_ids', [actor['id']])}
    possible = {str(r['id']) for r in history[-1] if str(r['id']) not in known}
    if not possible:
        return []
    others = {key: {} for key in possible}
    for f, detections in enumerate(history):
        for row in detections:
            if str(row['id']) in others:
                others[str(row['id'])][f] = row
    choices = []
    for key, rows in others.items():
        frames = sorted(rows)
        if (not 9 <= len(frames) < 15 or frames[0]+len(frames) != len(history)
                or np.median([r.get('confidence', 0.) for r in rows.values()]) < .70):
            continue
        a = np.asarray([rows[f]['box'] for f in frames], float)
        h = np.median(a[:,3]-a[:,1])
        if not (.28*height < h < .72*height and .12*h < np.median(a[:,2]-a[:,0]) < .55*h):
            continue
        # Require a simultaneous, independently tracked companion. Use only
        # real observations, never a gap interpolated over the new person.
        for person in people:
            if not person.get('runs') or not person['runs'][-1].get('observed'):
                continue
            run = person['runs'][-1]
            if run['first'] >= frames[0] or run['end'] != len(history) or not all(run['observed'][-len(a):]):
                continue
            b = np.asarray(run['boxes'][-len(a):], float)
            if (np.median(abs(b[:,3]-b[:,1]-h)) > .20*h
                    or np.median(abs(a[:,3]-b[:,3])) > .20*h):
                continue
            x,y = (box[:,[0,2]].mean(1) for box in (a,b))
            dx,dy = (np.median(t[-2:])-np.median(t[:2]) for t in (x,y))
            separation = np.sign(dx)*(y-x)
            if (min(abs(dx),abs(dy)) < max(.09*h,.02*width) or dx*dy <= 0
                    or abs(dx-dy) > .08*h or not np.all((separation > .085*h) & (separation < .48*h))):
                continue
            overlap = np.minimum(a[:,2],b[:,2])-np.maximum(a[:,0],b[:,0])
            if np.mean(overlap > 0) >= .5:
                choices.append((key,rows,dict(zip(frames,b))))
    return choices


def short_candidates(people, history, width, height):
    if len(people) >= 2 and len(history) >= 30:
        return _trailing_candidates(people, history, width, height)
    if len(people) != 1 or not 15 <= len(history) <= 60:
        return []
    actor = people[0]
    native = {str(i) for i in actor.get('source_ids', [actor['id']])}
    others = {}
    for frame, detections in enumerate(history):
        for row in detections:
            key = str(row['id'])
            if key not in native:
                others.setdefault(key, {})[frame] = row
    primary = {r['first']+i:box for r in actor['runs'] for i,box in enumerate(r['boxes'])
               if r['observed'][i]}
    result = []
    for key, rows in others.items():
        frames = sorted(rows)
        if not 12 <= len(frames) <= 14 or frames[-1]-frames[0]+1 != len(frames):
            continue
        if any(i not in primary for i in frames):
            continue
        boxes = np.asarray([rows[i]['box'] for i in frames])
        extent = np.median(boxes[:,2:]-boxes[:,:2],axis=0)/[width,height]
        if extent[0] < .22 or extent[1] < .45 or np.median([rows[i]['confidence'] for i in frames]) < .60:
            continue
        result.append((key,rows,primary))
    return result


def independent_subject(points, rival):
    x,y,r,b = rival
    outside = (points[:,0]<x)|(points[:,0]>r)|(points[:,1]<y)|(points[:,1]>b)
    good = (points[:,2]>.40) & outside
    return (np.count_nonzero(good[:5])>=2 and np.count_nonzero(good[5:13])>=2
            and (good[5] or good[6]))


def confirm_short(video, candidate, cancel):
    import cv2
    from rtmlib import RTMPose
    try:from .runtime import runtime_root
    except ImportError:from runtime import runtime_root
    key,rows,rival = candidate
    checkpoint = runtime_root()/'models/checkpoints/rtmpose/rtmpose-m.onnx'
    if not checkpoint.is_file():
        return None
    model = RTMPose(str(checkpoint),device='cpu')
    frames = sorted(rows)
    selected = np.unique(np.rint(np.linspace(frames[0],frames[-1],8)).astype(int))
    capture = cv2.VideoCapture(str(video))
    confirmed = []
    try:
        for f in selected:
            cancel()
            capture.set(cv2.CAP_PROP_POS_FRAMES,int(f))
            ok,img = capture.read()
            if not ok:continue
            x,y,r,b = np.round(rows[f]['box']).astype(int)
            h,w=img.shape[:2]
            x,y,r,b = max(0,x),max(0,y),min(w,r),min(h,b)
            if min(r-x,b-y)<10:continue
            kp,scores = model(img[y:b,x:r],bboxes=[[0,0,r-x,b-y]])
            points = np.column_stack((kp[0]+[x,y],scores[0]))
            pts=points[:,:2]
            points[((pts<=[x+2,y+2])|(pts>=[r-2,b-2])).any(1),2]=0.
            if independent_subject(points,rival[f]):
                confirmed.append(int(f))
    finally:
        capture.release()
    if len(confirmed)<3 or confirmed[-1]-confirmed[0]<3:
        return None
    return dict(native=key,confirmed=confirmed,first=frames[0],end=frames[-1]+1)


def retain_short(people, history, width, height, video, cancel=lambda:None):
    choices = short_candidates(people, history, width, height)
    if len(choices)!=1:
        return people, None
    try:
        report = confirm_short(video,choices[0],cancel)
    except InterruptedError:
        raise
    except (ImportError,OSError,RuntimeError,ValueError):
        return people, None
    if not report:return people,None
    key,rows,_=choices[0]
    first,end=report['first'],report['end']
    run=dict(first=first,end=end,boxes=[rows[i]['box'] for i in range(first,end)],observed=[True]*(end-first))
    return [*people,dict(id=key,source_ids=[key],runs=[run],first=first,end=end,observed_frames=end-first)],report


def cut_at(capture, index):
    import cv2
    capture.set(cv2.CAP_PROP_POS_FRAMES, max(0,index-2))
    samples=[]
    for _ in range(4):
        ok,img=capture.read()
        if not ok:return False
        small=cv2.resize(img,(120,72),interpolation=cv2.INTER_AREA)
        hist=cv2.calcHist([small],[0,1,2],None,[8,8,8],[0,256]*3).ravel()
        samples.append((small.astype(float),hist/hist.sum()))
    changes=[np.abs(a[0]-b[0]).mean() for a,b in zip(samples,samples[1:])]
    hist_gap=.5*np.abs(samples[1][1]-samples[2][1]).sum()
    return changes[1]>=22 and hist_gap>=.25 and changes[1]>=1.8*max(1.,np.mean([changes[0],changes[2]]))


def cutaway_gaps(summary, tracks, width, height, video):
    checks=[]
    for row in summary.get('completion',{}).get('report',[]):
        first,end=row['first'],row['end']
        if row.get('state')!='completed' or not 21<=end-first<=150 or first<2:
            continue
        subject=str(row['person_id'])
        if subject not in tracks:continue
        sizes={}
        for key,track in tracks.items():
            if key==subject:continue
            for run in track['runs']:
                for f in range(max(first,run['first']),min(end,run['end'])):
                    local=f-run['first']
                    if run['observed'][local]:
                        box=np.asarray(run['boxes'][local])
                        sizes.setdefault(f,[]).append((key,(box[2:]-box[:2])/[width,height]))
        # One other consistently measured, frame-filling subject during the gap.
        single=[v[0] for v in sizes.values() if len(v)==1]
        if len(single)<.85*(end-first) or len({v[0] for v in single})!=1:
            continue
        extent=np.median([v[1] for v in single],axis=0)
        if extent[0]>=.60 and extent[1]>=.72:
            checks.append(dict(person_id=subject,first=first,end=end,reason='cutaway to another close subject'))
    if not checks or not Path(video).is_file():return []
    import cv2
    capture=cv2.VideoCapture(str(video))
    try:
        return [c for c in checks if cut_at(capture,c['first']) and cut_at(capture,c['end'])]
    finally:
        capture.release()
