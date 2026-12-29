"""Verify common root motion against visible surfaces during a cropped camera tilt."""
import numpy as np


def _flow(previous, current, box, scale):
    import cv2
    x,y,w,h=box[0],box[1],box[2]-box[0],box[3]-box[1]
    mask=np.zeros_like(previous)
    a=np.floor(np.array([x+.15*w,y+.14*h])*scale).astype(int)
    b=np.ceil(np.array([x+.72*w,y+.80*h])*scale).astype(int)
    cv2.rectangle(mask,tuple(a),tuple(b),255,-1)
    points=cv2.goodFeaturesToTrack(previous,400,.007,5,mask=mask)
    if points is None or len(points)<30:return None
    dst,ok,_=cv2.calcOpticalFlowPyrLK(previous,current,points,None,winSize=(21,21),maxLevel=3)
    if dst is None:return None
    src,back,_=cv2.calcOpticalFlowPyrLK(current,previous,dst,None,winSize=(21,21),maxLevel=3)
    if src is None:return None
    keep=(ok[:,0]>0)&(back[:,0]>0)&(np.linalg.norm(src[:,0]-points[:,0],axis=1)<.65)
    source=points[keep,0]
    if len(source)<30:return None
    delta=(dst[keep,0]-source)/scale;guess=np.median(delta,axis=0)
    agrees=np.linalg.norm(delta-guess,axis=1)<1.4/scale
    if agrees.mean()<.65 or agrees.sum()<25:return None
    covered=np.ptp(source[agrees],axis=0)
    if np.any(covered < (b-a)*.35):return None
    return np.median(delta[agrees],axis=0)


def measured_correction(projected, increments, fps, width):
    """Reject fast common displacement unsupported by coherent local optical motion."""
    from scipy.ndimage import gaussian_filter1d,median_filter
    result=np.zeros_like(projected)
    seen=np.isfinite(increments).all(axis=1)
    intervals=np.flatnonzero(np.diff(np.r_[False,seen,False].astype(int))).reshape(-1,2)
    for start,end in intervals:
        if end-start < .65*fps:continue
        first=max(0,start-1)
        source=np.vstack([np.zeros(2),np.cumsum(increments[start:end],axis=0)]) if first<start else np.cumsum(increments[start:end],axis=0)
        # The low-frequency position and real body travel still come from the rig.
        relative=projected[first:end]-source
        if np.percentile(np.linalg.norm(np.diff(relative,axis=0),axis=1),90)<width*.007:continue
        k=max(1,round(.17*fps))*2+1
        center=median_filter(relative,size=(k,1),mode='nearest')
        delta=gaussian_filter1d(center,max(1.,fps*.16),axis=0,mode='nearest')-relative
        edge=np.minimum(np.arange(len(delta)),np.arange(len(delta))[::-1])
        weight=np.clip(edge/max(2,.3*fps),0,1)
        result[first:end]=delta*(weight*weight*(3-2*weight))[:,None]
    return result


def stabilize(roots,indices,K,observations,run,fps,video,width,height,camera_gaps,cancel):
    """Use only verified camera gaps with sustained missing torso joints and a large near actor."""
    if not camera_gaps or not run or len(roots)<fps:return roots,None
    import cv2
    from scipy.ndimage import uniform_filter1d
    raw_indices=np.rint(indices*30/fps).astype(int)-int(run['first'])
    count=min(len(observations),len(run['boxes']))
    if not count:return roots,None
    observed=(raw_indices>=0)&(raw_indices<count)
    raw_indices=raw_indices.clip(0,count-1)
    boxes=np.asarray(run['boxes'])[raw_indices,:4];torso=observations[raw_indices][:,[5,6,11,12]]
    reliable=(torso[:,:,2]>.5)&(torso[:,:,0]>0)&(torso[:,:,0]<width)&(torso[:,:,1]>0)&(torso[:,:,1]<height)
    cropped=(boxes[:,1]<height*.025)&((boxes[:,2]-boxes[:,0])>.48*width)&((boxes[:,3]-boxes[:,1])>.52*height)
    ambiguous=cropped&(reliable.sum(axis=1)<2)
    selected=uniform_filter1d(ambiguous.astype(float),max(3,round(.5*fps)),mode='nearest')>.55
    covered=np.zeros(len(roots),bool)
    for gap in camera_gaps:
        covered|=(indices>=gap['first'])&(indices<gap['first']+len(gap['rotations']))
    spans=np.flatnonzero(np.diff(np.r_[False,selected&covered&observed,False].astype(int))).reshape(-1,2)
    spans=[(a,b) for a,b in spans if b-a>.7*fps and np.max(np.diff(indices[a:b]))==1]
    if not spans:return roots,None
    steps=np.full((len(roots),2),np.nan);scale=min(640,width)/width
    cap=cv2.VideoCapture(str(video))
    try:
        for a,b in spans:
            cap.set(cv2.CAP_PROP_POS_FRAMES,int(indices[a]));previous=None
            for i in range(a,b):
                cancel();ok,image=cap.read()
                if not ok:break
                gray=cv2.cvtColor(cv2.resize(image,(round(width*scale),round(height*scale))),cv2.COLOR_BGR2GRAY)
                if previous is not None:
                    motion=_flow(previous,gray,boxes[i-1],scale)
                    if motion is not None:steps[i]=motion
                previous=gray
    finally:cap.release()
    intrinsics=K[indices];focal=intrinsics[:,[0,1],[0,1]]
    projected=roots[:,:2]/roots[:,2,None]*focal+intrinsics[:,:2,2]
    shift=measured_correction(projected,steps,fps,width)
    norm=np.linalg.norm(shift,axis=1);active=np.flatnonzero(norm>.5)
    if not len(active):return roots,None
    output=roots.copy()
    output[:,:2]+=shift*roots[:,2,None]/focal
    return output,{'frames':indices[active].tolist(),'max_screen_shift_px':float(norm.max())}
