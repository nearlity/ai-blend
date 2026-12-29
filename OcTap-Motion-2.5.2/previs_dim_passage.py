"""Separate an upright dark figure crossing an independently tracked performer."""
import cv2
import numpy as np


def _foreground(frames, transforms, frame, stride):
    gray = frames[frame]
    h,w = gray.shape
    others = [cv2.warpAffine(frames[i],(transforms[frame]@np.linalg.inv(transforms[i]))[:2],(w,h),
                             borderMode=cv2.BORDER_REPLICATE)
              for i in range(0,len(frames),stride) if abs(i-frame)>stride+1]
    if len(others)<5:
        return None
    background = np.uint8(np.quantile(others,.85,axis=0))
    background = cv2.erode(background,np.ones((7,7),np.uint8))
    return cv2.GaussianBlur(cv2.subtract(background,gray),(3,3),0).astype(np.float32)


def observe(cap, first, count, fps, tracks, detector, pose, cancel):
    try:
        from .previs_dim_entry import _registration
        from .previs_short_face import _follow
    except ImportError:
        from previs_dim_entry import _registration
        from previs_short_face import _follow
    rear,front = tracks
    rear_last = rear[-1][0]
    anchor = np.median([p for _,p in front],axis=0)
    x,y,width = anchor
    lift = np.uint8(255*(np.arange(256)/255)**.38)
    cap.set(cv2.CAP_PROP_POS_FRAMES,first)
    raw, gray, transforms = [],[],[np.eye(3)]
    for f in range(count):
        cancel()
        ok,image = cap.read()
        if not ok:return None
        image = cv2.LUT(image,lift)
        raw.append(image)
        gray.append(cv2.cvtColor(image,cv2.COLOR_BGR2GRAY))
        if f:
            transform = _registration(gray[-2],gray[-1])
            if transform is None:return None
            transforms.append(transform@transforms[-1])
    h,w = gray[0].shape
    model,device = detector()
    stride = max(2,round(.12*fps))
    samples,boxes = [],[]
    start = max(0,int(np.ceil((rear_last-.36*fps)/stride))*stride)
    for f in range(start,count,stride):
        cancel()
        shadow = _foreground(gray,transforms,f,stride)
        if shadow is None:return None
        weighted = np.uint8(np.clip(raw[f].astype(np.float32)*1.8+105-shadow[:,:,None]*2.2,0,255))
        silhouette = np.uint8(np.clip(210-shadow*2.8,8,255))
        views = (weighted,cv2.cvtColor(silhouette,cv2.COLOR_GRAY2BGR))
        best = None
        for view in views:
            pred = model.predict(view,classes=[0],imgsz=640,conf=.22,device=device,verbose=False)[0].boxes
            for box,confidence in zip(pred.xyxy.cpu().numpy(),pred.conf.cpu().tolist()):
                a,b,c,d = box
                if abs((a+c)/2-x)>1.65*width or d-y<2.8*width or d-b<2.1*width:continue
                boxes.append((f,(a+c)*.5))
                joints,scores = pose(view,bboxes=[box,box+[-3,-3,3,3]])
                xy = joints.mean(0)
                sc = scores.min(0)*(np.linalg.norm(joints[0]-joints[1],axis=1)<.38*width)
                axis = xy[11:13].mean(0)-xy[5:7].mean(0)
                if (sc[[0,5,6,11,12]].min()<.17 or not axis[1]>.7*width or
                        abs(axis[0])>.64*axis[1] or abs(xy[0,1]-y)>.80*width or
                        abs(xy[0,0]-x)>1.6*width):
                    continue
                score = confidence*sc[[0,5,6,11,12]].mean()
                if best is None or score>best[0]:
                    best=(score,np.c_[xy,sc])
        if best is not None:samples.append((f,best[1]))
    if not samples or len(set(f for f,_ in boxes))<3:
        return None
    # Two independently validated heads may coexist only if the emerging body
    # can be followed back to the other track without jumping a detector gap.
    group = []
    for f in sorted(set(f for f,_ in boxes),reverse=True):
        if not group and f<front[0][0]-.18*fps:return None
        if group and group[-1]-f>.30*fps:break
        group.append(f)
    if len(group)<3 or min(group)>rear_last+stride or max(group)<front[0][0]-stride:
        return None
    # Follow actual image features on the rear head. A short final occlusion is
    # allowed once both performers have been seen simultaneously.
    followed = []
    p = np.r_[rear[-1][1],0.]
    for f in range(rear_last+1,count):
        p = _follow(gray[f-1],gray[f],p)
        if p is None:break
        followed.append((f,p[:3].tolist()))
    if not followed or followed[-1][0]-rear_last<.18*fps:return None
    for f,pt in followed:
        if np.linalg.norm(np.asarray(pt[:2])-anchor[:2])<width: return None
    tail_stop = min(count-1,followed[-1][0]+round(.28*fps))
    if tail_stop>followed[-1][0]:followed.append((tail_stop,followed[-1][1]))
    front_range = [min(group),min(count-1,max(group)+stride-1)]
    body_x = [(int(f),float(np.median([xx for i,xx in boxes if i==f]))) for f in sorted(set(group))]
    return dict(rear=followed,front=front_range,centres=body_x,
                joints=[(int(f),k.tolist()) for f,k in samples])


def merge(cap, first, fps, count, accepted, cuts, detector, pose, cancel, cache, read, write):
    if (cuts or len(accepted)!=2 or not .65*fps<count<2.8*fps or
            cap.get(cv2.CAP_PROP_FRAME_WIDTH)*cap.get(cv2.CAP_PROP_FRAME_HEIGHT)*count>46_000_000):
        return None
    rear,front = sorted(accepted,key=lambda row:row[0][0][0])
    back,near = rear[0],front[0]
    if (not rear[2] or not front[2] or rear[6] or front[6] or rear[7] or front[7] or
            len(back)<.45*fps or not 2<=len(near)<=.22*fps or len(front[1])>2 or
            not 0<near[0][0]-back[-1][0]<.9*fps or count-near[-1][0]>.32*fps):
        return None
    result = read(cache,None)
    if result is None:
        result=observe(cap,first,count,fps,[back,near],detector,pose,cancel) or {}
        write(cache,result)
    if not result:return None
    rear[0] = list(back)+[(f,np.asarray(p)) for f,p in result['rear']]
    rear[4]=0
    frames,centres = np.asarray(result['centres']).T
    start,stop = result['front']
    offset = near[0][1][0]-np.interp(near[0][0],frames,centres)
    p = np.median([point for _,point in near],axis=0)
    # Keep the measured prefix centres in chronological order and the original
    # visible face path once it resolves.
    prefix=[]
    for f in range(start,near[0][0]):
        weight=min(1.,(near[0][0]-f)/max(2,.25*fps))
        xx=near[0][1][0]+weight*np.clip(np.interp(f,frames,centres)+offset-near[0][1][0],-p[2],p[2])
        prefix.append((f,np.array([xx,p[1],p[2]])))
    front[0]=prefix+list(near)
    front[4]=max(0,stop-near[-1][0])
    front[1]=[(f,np.asarray(k)) for f,k in result['joints']]
    return front
