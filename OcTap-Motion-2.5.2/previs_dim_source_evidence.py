"""Independent crop and temporal evidence for an otherwise empty low-light interval."""
import cv2
import numpy as np

def _slices(image):
    h,w=image.shape[:2]
    tile=min(w,round(1.18*h))
    yield 0,w
    if tile<w:
        for x in np.unique(np.linspace(0,w-tile,4).round().astype(int)):
            yield int(x),int(x+tile)

def _read(cap,index):
    cap.set(cv2.CAP_PROP_POS_FRAMES,int(index))
    ok,image=cap.read()
    return image if ok else None

def confirm_face(cap,first,track,model,detect,lift,fps,cancel):
    try:from .previs_dark_performer import _independent_motion
    except ImportError:from previs_dark_performer import _independent_motion
    if len(track)>max(12,round(.8*fps)):return []
    if sum(p[-1]>=.77 for _,p in track)<2 or len(track)<.70*(track[-1][0]-track[0][0]+1):
        return []
    confirmed=[]
    for f,seed in track:
        cancel()
        image=_read(cap,first+f)
        if image is None:return []
        scale=max(1.,min(2.,320./image.shape[0]))
        hits=[]
        for x,right in _slices(image):
            if not x<seed[0]<right:continue
            view=image[:,x:right]
            for band,exposure in enumerate((view,cv2.LUT(view,lift))):
                large=cv2.resize(exposure,None,fx=scale,fy=scale,interpolation=cv2.INTER_CUBIC)
                for p in detect(model,large):
                    p=p.copy()
                    p[:3]/=scale
                    p[0]+=x
                    if .74<p[2]/seed[2]<1.36 and np.linalg.norm(p[:2]-seed[:2])<=.29*seed[2]:
                        hits.append(((x,right),band,p))
        if len({v[0] for v in hits})<2 or len({v[1] for v in hits})<2:continue
        row=np.median([v[2] for v in hits],axis=0)
        row[-1]=max(v[2][-1] for v in hits)
        confirmed.append((f,row))
    return confirmed if len(confirmed)>=3 and _independent_motion(cap,confirmed,first) else []

def _proposals(image,detector,device,overlap):
    groups=[]
    for x,right in _slices(image):
        boxes=detector.predict(image[:,x:right],classes=[0],conf=.12,imgsz=512,device=device,
                               half=device==0,verbose=False)[0].boxes
        for rect,score in zip(boxes.xyxy.cpu().numpy(),boxes.conf.cpu().tolist()):
            bb=rect+np.array([x,0,x,0])
            group=next((g for g in groups if overlap(g[0][2],bb)>=.47),None)
            row=((x,right),score,bb)
            if group is None:groups.append([row])
            else:group.append(row)
    return [np.median([r[2] for r in g],axis=0) for g in groups
            if len({r[0] for r in g})>=2 and max(r[1] for r in g)>=.32]

def empty_body(cap,first,count,fps,detector,device,pose,cancel):
    try:
        from .people_dark_source_seed import _frame
        from .person_tracking import _box_overlap
        from .previs_dark_performer import _independent_motion
    except ImportError:
        from people_dark_source_seed import _frame
        from person_tracking import _box_overlap
        from previs_dark_performer import _independent_motion
    if count<max(8,round(.36*fps)):return None
    stride=max(1,round(.14*fps),int(np.ceil(count/20)))
    groups=[]
    for f in range(0,count,stride):
        cancel()
        image=_read(cap,first+f)
        if image is None:return None
        for box in _proposals(image,detector,device,_box_overlap):
            group=next((g for g in groups if f-g[-1][0]<=2*stride and f!=g[-1][0]
                        and _box_overlap(np.median([p for _,p in g],axis=0),box)>.53),None)
            if group is None:groups.append([(f,box)])
            else:group.append((f,box))
    plausible=[g for g in groups if len(g)>=3]
    if len(plausible)!=1:return None
    group=plausible[0]
    anchor=np.median([p for _,p in group],axis=0)
    lo=max(0,group[0][0]-2*stride)
    hi=min(count,group[-1][0]+2*stride+1)
    if hi-lo>max(12,round(3.*fps)):return None
    track=[]
    samples=[]
    for f in range(lo,hi):
        cancel()
        image=_read(cap,first+f)
        if image is None:return None
        row=_frame(image,anchor,detector,device,pose)
        if not row or row['views']<3:continue
        kp,box=row['points'],row['box']
        good=kp[:5,2]>=.22
        if good.sum()<2 or min(kp[5,2],kp[6,2])<.22:continue
        center=np.median(kp[:5,:2][good],axis=0)
        width=np.clip(.61*np.linalg.norm(kp[5,:2]-kp[6,:2]),.14*(box[2]-box[0]),.40*(box[2]-box[0]))
        track.append((f,np.r_[center,width]))
        if row['support']==2:samples.append((f,kp))
    if (len(samples)<3 or len(track)<max(5,round(.32*fps)) or np.diff([f for f,_ in track]).max()>2
            or not _independent_motion(cap,track,first)):return None
    return track,samples


def recover_empty(request,out,bodies,cameras,intrinsics,fps,cancel):
    """Run only after ordinary, dark and rotating actors have all failed."""
    from pathlib import Path
    try:
        from . import previs_dark_performer
        from .storage import read_json,atomic_json
    except ImportError:
        import previs_dark_performer
        from storage import read_json,atomic_json
    media,first,intervals,signature,weights,checkpoint=request
    if not all(Path(path).is_file() for path in (media,weights,checkpoint)):
        return []
    cache=Path(out)/('empty-source-body-v1-'+signature+'.json')
    proofs=read_json(cache,None)
    if proofs is None:
        proofs=[]
        cap=cv2.VideoCapture(str(media))
        try:
            from ultralytics import YOLO
            from rtmlib import RTMPose
            det=YOLO(str(weights))
            pose=None
            def sample(image,bboxes):
                nonlocal pose
                if pose is None:pose=RTMPose(str(checkpoint),device='cpu')
                return pose(image,bboxes=bboxes)
            for low,high in intervals:
                evidence=empty_body(cap,first+low,high-low,fps,det,'cpu',sample,cancel)
                if evidence is not None:
                    proofs.append([[(low+f,p.tolist()) for f,p in part] for part in evidence])
            atomic_json(cache,proofs)
        finally:cap.release()
    result=[]
    for track,samples in proofs:
        result.append(previs_dark_performer._bake(
            out,[(f,np.asarray(p)) for f,p in track],[(f,np.asarray(k)) for f,k in samples],
            True,bodies,cameras,intrinsics,fps,len(result),0,None,[]))
    return result
