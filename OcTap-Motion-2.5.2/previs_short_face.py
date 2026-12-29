"""Recover a dominant, actually visible face in a very short camera-only insert."""
from pathlib import Path

import numpy as np


def _seed(gray, classifiers):
    import cv2
    h,w = gray.shape
    pad = round(.22*h)
    padded = cv2.copyMakeBorder(gray,pad,pad,pad,pad,cv2.BORDER_REFLECT)
    size = round(max(.44*h,.24*w))
    proposals = []
    for clf in classifiers[:2]:
        proposals.append(clf.detectMultiScale(padded,1.08,3,minSize=(size,size)))
    candidates = []
    for x,y,d,_ in proposals[0]:
        for xx,yy,dd,_ in proposals[1]:
            if abs(d-dd)>.19*d or np.hypot(x+d/2-xx-dd/2,y+d/2-yy-dd/2)>.13*d:
                continue
            x0,y0 = .5*(x+xx)-pad,.5*(y+yy)-pad
            side = .5*(d+dd)
            # Eyes must belong to the real picture, even if the haircut
            # leaves its top edge. Reflected padding may only aid face size.
            left,right = max(0,round(x0+.07*side)),min(w,round(x0+.93*side))
            top,bottom = max(0,round(y0+.12*side)),min(h,round(y0+.68*side))
            if min(right-left,bottom-top)<.24*side:
                continue
            eye_size = max(8,round(.11*side))
            eyes = classifiers[2].detectMultiScale(gray[top:bottom,left:right],1.06,3,minSize=(eye_size,eye_size))
            eyes = [(ex+ew/2+left,ey+eh/2+top) for ex,ey,ew,eh in eyes]
            pairs = [(a,b) for a in eyes for b in eyes if .20*side<b[0]-a[0]<.56*side and abs(b[1]-a[1])<.18*side]
            if pairs:
                a,b=max(pairs,key=lambda p:p[1][0]-p[0][0])
                candidates.append((x0+side*.5,y0+side*.45,side,np.arctan2(b[1]-a[1],b[0]-a[0])))
    if not candidates:
        return None
    largest = max(candidates,key=lambda row:row[2])
    if any(np.hypot(x-largest[0],y-largest[1])>.45*largest[2] and d>.62*largest[2]
           for x,y,d,_ in candidates):
        return None
    return np.asarray(largest)


def _follow(before, after, face):
    import cv2
    cx,cy,width,roll = face
    h,w = before.shape
    radius = max(6,round(width*.07))
    xreach,yreach = round(width*.48)+radius,round(width*.28)+radius
    old,new = [],[]
    for y in range(round(cy-width*.31),round(cy+width*.31),max(3,round(width*.085))):
        for x in range(round(cx-width*.30),round(cx+width*.30),max(3,round(width*.08))):
            if not radius<x<w-radius or not radius<y<h-radius:
                continue
            template = before[y-radius:y+radius+1,x-radius:x+radius+1]
            if template.std()<6:
                continue
            left,top = max(0,x-xreach),max(0,y-yreach)
            roi = after[top:min(h,y+yreach+1),left:min(w,x+xreach+1)]
            corr = cv2.matchTemplate(roi,template,cv2.TM_CCOEFF_NORMED)
            _,score,_,point = cv2.minMaxLoc(corr)
            if score>=.70:
                old.append((x,y))
                new.append((left+point[0]+radius,top+point[1]+radius))
    if len(old)<6:
        return None
    old,new = np.float32(old),np.float32(new)
    fit,keep = cv2.estimateAffinePartial2D(old,new,method=cv2.RANSAC,
            ransacReprojThreshold=max(2.,width*.029),maxIters=750,refineIters=12)
    if fit is None:
        return None
    keep = keep.ravel()>0
    if keep.sum()<max(6,.17*len(old)) or np.min(np.ptp(old[keep],axis=0))<.13*width:
        return None
    scale = np.linalg.norm(fit[:,0])
    x,y = fit@[cx,cy,1.]
    angle = np.arctan2(fit[1,0],fit[0,0])
    if (not .77<scale<1.32 or abs(angle)>.45 or abs(x-cx)>.52*width or
            abs(y-cy)>.32*width or not -.35*width<x<w+.35*width):
        return None
    return np.array([x,y,scale*width,roll+angle])


def observe(video, first, count, fps, size, cancel):
    import cv2
    if not 2<=count<=min(10,np.ceil(.35*fps)):
        return None
    models = []
    for name in ('haarcascade_frontalface_default.xml','haarcascade_frontalface_alt2.xml','haarcascade_eye.xml'):
        # Windows OpenCV may reject a Unicode package directory even when Python can read it.
        try:
            xml = (Path(cv2.data.haarcascades)/name).read_text(encoding='utf-8')
            storage = cv2.FileStorage(xml, cv2.FILE_STORAGE_READ | cv2.FILE_STORAGE_MEMORY)
            try:
                classifier = cv2.CascadeClassifier()
                if not storage.isOpened() or not classifier.read(storage.getFirstTopLevelNode()) or classifier.empty():
                    return None
            finally:
                storage.release()
        except (OSError, UnicodeError, cv2.error):
            return None
        models.append(classifier)
    w = min(512,size[0])
    h = round(w*size[1]/size[0])
    contrast = cv2.createCLAHE(2.,(4,4))
    cap = cv2.VideoCapture(str(video))
    track = []
    gray = None
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES,first)
        for _ in range(count):
            cancel()
            ok,image = cap.read()
            if not ok:
                return None
            previous = gray
            image = cv2.resize(image,(w,h),interpolation=cv2.INTER_LINEAR)
            gray = contrast.apply(cv2.cvtColor(image,cv2.COLOR_BGR2GRAY))
            face = _seed(gray,models) if previous is None else _follow(previous,gray,track[-1])
            if face is None:
                return None
            track.append(face)
    finally:
        cap.release()
    return np.asarray(track)*[size[0]/w,size[1]/h,size[0]/w,1.]


def _single_closeup(video, first, timestamps, cancel, faces):
    """Require the same dominant face in the native and contrast-lifted exposure."""
    import cv2
    try:from .shot_detection import ReferenceFrames
    except ImportError:from shot_detection import ReferenceFrames
    if timestamps is None or not 0 <= first < len(timestamps):
        return None
    reader = ReferenceFrames(video, timestamps, cancel)
    try:
        image = reader.read(first)
    except ValueError:
        return None
    finally:
        reader.release()
    model = faces._face_detector()
    native = faces._detect(model, image, include_eyes=True)
    lifted = faces._detect(model, cv2.LUT(image, faces.LIFT), include_eyes=True)
    if len(native) != 1 or len(lifted) != 1:
        return None
    left, right = native[0], lifted[0]
    width = min(left[2], right[2])
    if (min(left[5], right[5]) < .88 or width < .43 * image.shape[0]
            or abs(left[2] - right[2]) > .12 * width
            or np.linalg.norm(left[:2] - right[:2]) > .05 * width
            or np.linalg.norm(left[6:8] - right[6:8]) > .08 * width):
        return None
    result = .5 * (left + right)
    result[2] *= 1.09
    return result[None, [0,1,2,3,4,6,7]]


def tracked_closeup(video, first, count, fps, history, cancel, *, require_person_box=True, source_pts=None):
    """Fit one visible head from measured facial landmarks in the original shot."""
    import cv2
    try:from . import previs_dim_faces as faces
    except ImportError:import previs_dim_faces as faces
    limit=min(48,1.2*fps) if require_person_box else min(96,3*fps)
    if not faces.MODEL.is_file() or not hasattr(cv2,'FaceDetectorYN'):
        return None
    if count == 1 and not require_person_box:
        return _single_closeup(video, first, source_pts, cancel, faces)
    if not 4<=count<=limit:
        return None
    cap=cv2.VideoCapture(str(video))
    try:
        h,w=cap.get(cv2.CAP_PROP_FRAME_HEIGHT),cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        if not h or not w or (require_person_box and abs(cap.get(cv2.CAP_PROP_FPS)-fps)>.02):
            return None
        boxes={}
        for frame in range(count):
            tick=round(frame*30/fps)
            if tick>=len(history):break
            valid=[r['box'] for r in history[tick] if r.get('confidence',0)>=.60]
            if len(valid)>1:return None
            if valid and valid[0][1]<.12*h and valid[0][3]>.81*h:
                boxes[frame]=valid[0]
        if require_person_box and len(boxes)<max(3,.24*count):
            return None
        model=faces._face_detector()
        def read_face(image):
            return [p for p in faces._detect(model,cv2.LUT(image,faces.LIFT),include_eyes=not require_person_box)
                    if p[5]>=.68 and p[2]>=.24*h]
        # Without a body track, establish a large isolated face on separated
        # source exposures before paying for dense detection. A text label or
        # a solitary eye-like shape cannot seed the character.
        samples={}
        if not require_person_box:
            for frame in sorted({0,count//2,count-1}):
                cancel()
                cap.set(cv2.CAP_PROP_POS_FRAMES,first+frame)
                ok,image=cap.read()
                if not ok:return None
                hits=read_face(image)
                if len(hits)!=1 or hits[0][5]<.80 or hits[0][2]<.43*h:return None
                samples[frame]=hits
        cap.set(cv2.CAP_PROP_POS_FRAMES,first)
        track=[]
        for frame in range(count):
            cancel()
            ok,image=cap.read()
            if not ok:return None
            hits=samples[frame] if frame in samples else read_face(image)
            if len(hits)>1:return None
            if hits:
                point=hits[0]
                if track:
                    tick,previous=track[-1]
                    if (frame-tick>.14*fps or np.linalg.norm(point[:2]-previous[:2])>.44*previous[2]*(frame-tick)
                            or not .72<point[2]/previous[2]<1.36):return None
                track.append((frame,point))
        if len(track)<max(4,.6*count) or np.median([p[5] for _,p in track])<.77:return None
        if not require_person_box and (len(track)<.85*count or np.median([p[2] for _,p in track])<.50*h):
            return None
        agreed=0
        for frame,point in track:
            if frame in boxes:
                x,y,xx,yy=boxes[frame]
                if not (x<point[0]<xx and y<=point[1]<yy and .20*(xx-x)<point[2]<1.1*(xx-x)):
                    return None
                agreed+=1
        if require_person_box and agreed<max(3,.60*len(boxes)):return None
        faces._extend(cap,track,first,0,count,fps)
    finally:cap.release()
    if track[0][0]!=0 or track[-1][0]!=count-1:return None
    ticks=[f for f,_ in track]
    from scipy.ndimage import gaussian_filter1d
    values=np.asarray([p[:5] if require_person_box else np.r_[p[:5],p[6:8]] for f,p in track])
    observed=np.column_stack([np.interp(np.arange(count),ticks,v) for v in values.T])
    observed=gaussian_filter1d(observed,max(.48,.024*fps),axis=0,mode='nearest')
    observed[:,2]*=1.09
    return observed


def portrait(path, observed, cameras, intrinsics, bodies):
    from scipy.spatial.transform import Rotation
    try:from . import previs_portrait_framing as framing, previs_geometry as geom
    except ImportError:import previs_portrait_framing as framing, previs_geometry as geom
    rest = bodies['joints'][0]@geom.MODEL_TO_BODY
    head = bodies['vertices'][0][[332,2800,6260,583,4071]]@geom.MODEL_TO_BODY
    rotations = np.repeat(cameras[:,None,:3,:3],24,axis=1)
    yaw=observed[:,4] if observed.shape[1]>4 else np.zeros(len(observed))
    rotations[:,15] = cameras[:,:3,:3]@Rotation.from_euler('zy',np.c_[-observed[:,3],yaw]).as_matrix()
    for shoulder,elbow in [(16,18),(17,19)]:
        arm = rest[elbow]-rest[shoulder]
        goal = np.array([np.sign(arm[0])*.20,-1.,.05])
        neutral = Rotation.align_vectors([goal/np.linalg.norm(goal)],[arm/np.linalg.norm(arm)])[0].as_matrix()
        for joint in (shoulder,elbow,elbow+2,elbow+4):
            rotations[:,joint] = cameras[:,:3,:3]@neutral
    roots = framing.frame_roots(rotations,rest,head.mean(0),np.ptp(head[:,0])*1.25,observed,cameras,intrinsics)
    eye_anchors={'portrait_eye_centers':observed[:,5:7]} if observed.shape[1]==7 else {}
    np.savez_compressed(path,indices=np.arange(len(observed)),root_positions=roots,world_rotations=rotations,
                        portrait_framing=observed[:,:3],**eye_anchors)
    return dict(id='0',kind='BASE_1',schematic=True,data=str(path),short_face=True,
                quality=dict(median_error_px=None,unobserved_frames=len(observed),mode='face tracked in original short shot'))
