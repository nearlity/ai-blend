"""Independent CPU image observations for standard-body refinement only."""
from pathlib import Path
import json
import numpy as np

def joined_observations(data, meta, actors):
    """Follow a verified detector handoff instead of extrapolating the first crop."""
    joins = [join for actor in actors for join in actor.get('track_handoffs', ())]
    if not joins:
        return data, meta
    ids = list(meta['track_ids'])
    result = dict(data, kp=data['kp'].copy(), boxes=data['boxes'].copy())
    remove = set()
    for join in reversed(joins):
        if join['previous'] not in ids or join['following'] not in ids:
            continue
        previous, following = ids.index(join['previous']), ids.index(join['following'])
        frame = join['switch_frame']
        for key in ('kp', 'boxes'):
            result[key][previous, frame:] = result[key][following, frame:]
        remove.add(following)
    keep = [i for i in range(len(ids)) if i not in remove]
    return (dict(result, kp=result['kp'][keep], boxes=result['boxes'][keep]),
            dict(meta, track_ids=[ids[i] for i in keep]))

def content_bounds(image):
    # Ignore encoded letterbox bars, never infer feet from their border.
    active=np.mean(image.max(2)>18,axis=1)>.15
    rows=np.flatnonzero(active)
    return (int(rows[0]),int(rows[-1])+1) if len(rows)>image.shape[0]*.35 else (0,image.shape[0])

def track_boxes(track,n,fps):
    samples={}
    for run in track['runs']:
        for i,box in enumerate(run['boxes']):samples[run['first']+i]=box
    times=np.array(sorted(samples))/30
    boxes=np.array([samples[k] for k in sorted(samples)])
    t=np.arange(n)/fps
    return np.stack([np.interp(t,times,boxes[:,a]) for a in range(4)],1)

def observe(source,out,n,fps,cancel=lambda:None):
    import cv2
    from rtmlib import RTMPose
    try:from .runtime import runtime_root
    except ImportError:from runtime import runtime_root
    source=Path(source);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    file=out/'observations.npz';meta=out/'observations.json'
    if file.exists() and meta.exists():return dict(np.load(file)),json.loads(meta.read_text('utf8'))
    manifest=json.loads((source/'people.json').read_text('utf8')) if (source/'people.json').exists() else {'tracks':[]}
    tracks=manifest['tracks'];boxes=[track_boxes(t,n,fps) for t in tracks]
    if not tracks:return {},{}
    model=RTMPose(str(runtime_root()/'models/checkpoints/rtmpose/rtmpose-m.onnx'),device='cpu')
    cap=cv2.VideoCapture(str(source/'input.mp4'));points=[];bounds=[]
    try:
        for f in range(n):
            cancel();ok,img=cap.read()
            if not ok:raise ValueError('标准姿态检查视频不完整')
            h,w=img.shape[:2];top,bottom=content_bounds(img);bounds.append([top,bottom]);row=[]
            for box in boxes:
                x,y,r,b=np.round(box[f]).astype(int);x=max(0,x);r=min(w,r);y=max(top,y);b=min(bottom,b)
                crop=img[y:b,x:r]
                if min(crop.shape[:2])<10:row.append(np.zeros((17,3)));continue
                kp,score=model(crop,bboxes=[[0,0,r-x,b-y]])
                q=kp[0]+[x,y];s=score[0].copy()
                s[(q[:,0]<=x+2)|(q[:,0]>=r-2)|(q[:,1]<=top+8)|(q[:,1]>=bottom-8)]=0
                row.append(np.c_[q,s])
            points.append(row)
    finally:cap.release()
    data=dict(kp=np.array(points).transpose(1,0,2,3),boxes=np.array(boxes),bounds=np.array(bounds))
    report=dict(track_ids=[t['id'] for t in tracks],fps=fps,frames=n,method='owned crop RTMPose CPU; letterbox excluded')
    np.savez_compressed(file,**data);meta.write_text(json.dumps(report),'utf8')
    return data,report
