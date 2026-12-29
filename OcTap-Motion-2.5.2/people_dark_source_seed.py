"""Verify a dropped low-light primary against original-brightness source crops."""
from pathlib import Path
import numpy as np


def seeds(history):
    groups={}
    for frame, rows in enumerate(history):
        for row in rows:
            if row.get('confidence',0.) >= .41:
                groups.setdefault(str(row['id']),[]).append((frame,row))
    candidates=[(ident,rows) for ident,rows in groups.items()
                if 2<=len(rows)<=12 and max(r['confidence'] for _,r in rows)>=.5
                and rows[-1][0]-rows[0][0]<=max(10,len(rows)*2)]
    if len(candidates)<2:return candidates
    try:from .person_tracking import _box_overlap
    except ImportError:from person_tracking import _box_overlap
    bounds=[np.median([r['box'] for _,r in rows],axis=0) for _,rows in candidates]
    ambiguous=set()
    for i,(_,rows) in enumerate(candidates):
        for j,(_,other) in enumerate(candidates[:i]):
            if max(rows[0][0],other[0][0])-min(rows[-1][0],other[-1][0])<=18 and _box_overlap(bounds[i],bounds[j])>.35:
                ambiguous.update((i,j))
    return [c for i,c in enumerate(candidates) if i not in ambiguous]


def _views(width,height,box):
    cx=(box[0]+box[2])/2
    crop=min(width,round(1.04*height))
    yield 0,width
    for left in np.unique(np.linspace(0,width-crop,4).round().astype(int)):
        if left+.06*crop<cx<left+.94*crop and crop<width:
            yield int(left),int(left)+crop


def _frame(image,anchor,detector,device,pose):
    try:
        from .person_tracking import _box_overlap
        from .people_low_light import _measure_pose
    except ImportError:
        from person_tracking import _box_overlap
        from people_low_light import _measure_pose
    h,w=image.shape[:2]
    votes=[]
    for left,right in _views(w,h,anchor):
        tile=image[:,left:right]
        for mirrored in (False,True):
            view=np.ascontiguousarray(tile[:,::-1] if mirrored else tile)
            boxes=detector.predict(view,classes=[0],conf=.22,imgsz=640,device=device,
                half=device==0,verbose=False)[0].boxes
            for box,score in zip(boxes.xyxy.cpu().numpy(),boxes.conf.cpu().tolist()):
                x,y,X,Y=box
                if mirrored:x,X=right-left-X,right-left-x
                native=np.array([x+left,y,X+left,Y])
                if _box_overlap(native,anchor)<.36:continue
                support,points=_measure_pose(view,pose,box)
                if mirrored:
                    points=points[[0,2,1,4,3,6,5,8,7,10,9,12,11,14,13,16,15]].copy()
                    points[:,0]=right-left-points[:,0]
                points[:,0]+=left
                votes.append((score,native,support,points,(left,right,mirrored)))
    if not votes:return None
    cluster=[]
    rank=(0,0.)
    for v in votes:
        matching=[other for other in votes if v is other or _box_overlap(v[1],other[1])>.65]
        by_view={}
        for m in sorted(matching,key=lambda row:row[0]):
            by_view[m[-1]]=m
        quality=(len(by_view),max(m[0] for m in matching))
        if quality>rank:
            rank=quality
            cluster=list(by_view.values())
    if len({m[-1][:2] for m in cluster})<2 or max(m[0] for m in cluster)<.32:return None
    top=max(cluster,key=lambda m:(m[2],m[3][:13,2].sum()))
    return dict(box=np.median([v[1] for v in cluster],axis=0),score=max(v[0] for v in cluster),
                support=top[2],points=top[3],views=len(cluster))


def recover(prepared,history,detector,device,runtime,cancel,native_fps=30.,*,pixels=None,offset=0):
    import cv2
    try:
        from .people_low_light import exposure,_mask_unconfirmed_limbs
    except ImportError:
        from people_low_light import exposure,_mask_unconfirmed_limbs
    starts=seeds(history)
    if not starts:return [],None,{}
    source=Path(prepared);cap=cv2.VideoCapture(str(pixels or source));n=len(history)
    fps=cap.get(cv2.CAP_PROP_FPS) or 30
    if (abs(fps-30)>.03 or not cap.isOpened() or offset<0
            or offset+n>int(cap.get(cv2.CAP_PROP_FRAME_COUNT))):
        cap.release();return [],None,{}
    try:
        check=cv2.VideoCapture(str(source))
        try:
            if exposure(check,n) is None:return [],None,{}
            if any(round(check.get(prop))!=round(cap.get(prop)) for prop in (cv2.CAP_PROP_FRAME_HEIGHT,cv2.CAP_PROP_FRAME_WIDTH)):
                return [],None,{}
        finally:check.release()
        from rtmlib import RTMPose
        pose=RTMPose(str(Path(runtime)/'models/checkpoints/rtmpose/rtmpose-m.onnx'),device='cpu')
        clean=[[] for _ in history];people=[];report=[]
        detector.reset_callbacks();detector.predictor=None
        for ident,anchors in starts:
            ref=np.median([r['box'] for _,r in anchors],0)
            frames=sorted(set(range(max(0,anchors[0][0]-18),min(n,anchors[-1][0]+19),2))|{t for t,_ in anchors})
            observed={}
            for f in frames:
                cancel();cap.set(cv2.CAP_PROP_POS_FRAMES,offset+f);ok,image=cap.read()
                if not ok:raise ValueError('暗光原亮度人物复核解码不完整')
                row=_frame(image,ref,detector,device,pose)
                if row is not None:observed[f]=row
            runs=[]
            for f in sorted(observed):
                if not runs or f-runs[-1][-1]>4:runs.append([])
                runs[-1].append(f)
            anchored=[g for g in runs if any(t in g for t,_ in anchors)]
            if len(anchored)!=1:continue
            for group in anchored:
                strong=[f for f in group if observed[f]['support']==2]
                # Three independent source exposures with anatomical evidence,
                # repeated agreement between different detector crops, and the native identity.
                distinct={round(f*native_fps/30) for f in strong}
                if (len(group)<5 or len(distinct)<3 or not any(f in group for f,_ in anchors)
                        or group[-1]-group[0]<8 or len(group)/((group[-1]-group[0]+1)/2)<.58):
                    continue
                lo=max(group[0],strong[0]-4);hi=min(group[-1],strong[-1]+4)+1
                if hi-lo<8:continue
                kept=[f for f in group if lo<=f<hi]
                if not kept or not any(lo<=f<hi for f,_ in anchors):continue
                ns=np.arange(lo,hi);rect=np.stack([observed[f]['box'] for f in kept])
                boxes=np.column_stack([np.interp(ns,kept,rect[:,k]) for k in range(4)])
                keypoints=np.zeros((n,17,3),np.float32)
                for f in kept:
                    keypoints[f]=_mask_unconfirmed_limbs(observed[f]['points'].copy())
                    clean[f].append(dict(id=int(ident),box=observed[f]['box'].tolist(),confidence=observed[f]['score']))
                arc=source.parent/f'low-light-source-seed-{ident}.npz';np.savez_compressed(arc,keypoints=keypoints)
                run=dict(first=lo,end=hi,boxes=boxes.tolist(),observed=np.isin(ns,kept).tolist())
                people.append(dict(id=ident,source_ids=[ident],first=lo,end=hi,runs=[run],observed_frames=len(kept),role_type='low_light_human',pose_observations=str(arc.resolve())))
                report.append(dict(id=ident,first=lo,end=hi,source_model_frames=kept,source_pose_frames=strong,native_frames=[f for f,_ in anchors],views_by_frame={str(f):observed[f]['views'] for f in kept}))
        return people,clean,dict(policy='native dark seed, unmodified luminance multiview',accepted=report)
    finally:cap.release()

