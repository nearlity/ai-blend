"""Recover underexposed background motion when the existing camera stayed fixed."""

import cv2
import numpy as np
from collections import OrderedDict

if __package__:
    from . import previs_background as background
else:
    import previs_background as background


KEY = 'dark_background_motion_v1'
_CUT_CACHE = OrderedDict()
_EXPOSURE = np.uint8(np.rint(255*(np.arange(256)/255)**.48))


def _dark(video,count):
    capture = cv2.VideoCapture(str(video))
    votes = []
    try:
        for i in np.unique(np.linspace(0,count-1,min(5,count)).astype(int)):
            capture.set(cv2.CAP_PROP_POS_FRAMES,int(i))
            ok,img = capture.read()
            if ok:
                g = cv2.cvtColor(cv2.resize(img,(128,64)),cv2.COLOR_BGR2GRAY)[6:56,11:117]
                median,shoulder,high = np.percentile(g,[50,75,95])
                votes.append(median<=8 and shoulder<28 and 8<high<85)
    finally:
        capture.release()
    return len(votes)>=3 and np.mean(votes)>=.6


def _frame(image,people,index,fps,width,height):
    gray = cv2.cvtColor(cv2.resize(image,(width,height)),cv2.COLOR_BGR2GRAY)
    mask = background.background_mask(people,index,fps,width,height)
    # In underexposed frames subtitles and watermarks can supply almost all
    # SIFT features. Group letter-sized highlights horizontally and reject
    # compact text bands at the margins even if they appear only mid-shot.
    text = cv2.dilate(np.uint8(gray>82),np.ones((3,max(7,width//28)),'uint8'))
    _,_,stats,_ = cv2.connectedComponentsWithStats(text)
    for x,y,w,h,_ in stats[1:]:
        if (y<height*.30 or y+h>height*.77) and h<height*.26 and w>max(.048*width,1.45*h):
            cv2.rectangle(mask,(x-3,y-3),(x+w+3,y+h+3),0,-1)
    mask[gray<3] = 0
    return cv2.LUT(gray,_EXPOSURE),mask


def inner_cuts(video,cancel=lambda:None):
    """Confirmed camera discontinuities in local zero-based frames; shot IDs stay stable."""
    from pathlib import Path
    p=Path(video)
    if not p.is_file():
        return []
    st=p.stat()
    key=(str(p.resolve()),st.st_size,st.st_mtime_ns)
    if key not in _CUT_CACHE:
        _CUT_CACHE[key]=_cut_frames(str(p),cancel)
        if len(_CUT_CACHE)>96:_CUT_CACHE.popitem(last=False)
    return list(_CUT_CACHE[key])


def _cut_frames(path,cancel):
    try:
        from .shot_detection import _inlier_count
    except ImportError:
        from shot_detection import _inlier_count
    cap=cv2.VideoCapture(path)
    try:
        count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));fps=cap.get(cv2.CAP_PROP_FPS)
        if count < 15 or not _dark(path,count):
            return ()
        w,h=map(int,(cap.get(3),cap.get(4)))
        sw=min(320,w);sh=round(h*sw/w);scores=[]
        prev=prev_mask=None
        for t in range(count):
            if t%12==0:cancel()
            ok,img=cap.read()
            if not ok:break
            gray,mask=_frame(img,{},t,fps,sw,sh)
            if prev is None:scores.append(0.)
            else:
                region=(mask|prev_mask)>0
                scores.append(float(np.mean(cv2.absdiff(prev,gray)[region])) if region.any() else 0.)
            prev,prev_mask=gray,mask
        candidates=[t for t in range(3,len(scores)-3) if scores[t]>22 and
                    scores[t]>2.25*max(1.,np.mean(scores[t-3:t]+scores[t+1:t+4]))]
        if not candidates:return ()
        sw=min(512,w);sh=round(h*sw/w)
        sift=cv2.SIFT_create(nfeatures=1500,contrastThreshold=.008);matcher=cv2.BFMatcher()
        cuts=[]
        for t in candidates:
            cancel()
            cap.set(cv2.CAP_PROP_POS_FRAMES,t-2);features=[]
            for j in range(t-2,t+3):
                ok,img=cap.read()
                if not ok:break
                gray,mask=_frame(img,{},j,fps,sw,sh)
                features.append(sift.detectAndCompute(gray,mask))
            if len(features)!=5:continue
            def matched(a,b):
                return _inlier_count(features[a],features[b],matcher)
            # Each side must persist. A temporary hand, a dark occluder or
            # an exposure flash does not meet the bilateral feature tests.
            support=min(matched(0,1),max(matched(2,3),matched(3,4)))
            if support<25:continue
            if max(matched(a,b) for a,b in ((0,2),(1,2),(1,3),(0,4)))<=min(5,max(3,support*.035)):
                cuts.append(t)
        return tuple(cuts)
    finally:
        cap.release()


def _step(old, new, old_mask, new_mask):
    h,w = old.shape
    pts = cv2.goodFeaturesToTrack(old,320,.012,4,mask=old_mask)
    if pts is None or len(pts)<15:
        return None
    nxt,st,_ = cv2.calcOpticalFlowPyrLK(old,new,pts,None,winSize=(19,19),maxLevel=3)
    if nxt is None:
        return None
    back,st2,_ = cv2.calcOpticalFlowPyrLK(new,old,nxt,None,winSize=(19,19),maxLevel=3)
    if back is None:
        return None
    a,b = pts[:,0],nxt[:,0]
    xy = np.rint(b).astype(int).clip([0,0],[w-1,h-1])
    good = st[:,0].astype(bool) & st2[:,0].astype(bool) & (np.linalg.norm(back[:,0]-a,axis=1)<1.2)
    good &= new_mask[xy[:,1],xy[:,0]]>0
    if good.sum()<14:
        return None
    a,b = a[good],b[good]
    selected = background.distributed_support(a,b,(w,h))
    if selected is not None:
        a,b = a[selected],b[selected]
    affine,keep=cv2.estimateAffinePartial2D(a,b,method=cv2.RANSAC,ransacReprojThreshold=1.7)
    if affine is None:
        return None
    pts = a[keep[:,0]>0]
    scale = np.linalg.norm(affine[0,:2])
    if len(pts)<max(13,.48*len(a)) or np.min(np.ptp(pts,axis=0)/[w,h])<.23 or not .92<scale<1.09:
        return None
    # Evaluate against all visible textured patches. A single moving face
    # can satisfy sparse matches but cannot improve separated background
    # patches with an unchanged silhouette.
    warped = cv2.warpAffine(old,affine,(w,h))
    visible = (cv2.warpAffine(old_mask,affine,(w,h))>240) & (old_mask>0) & (new_mask>0)
    edges = cv2.morphologyEx(new,cv2.MORPH_GRADIENT,np.ones((3,3),'uint8'))
    visible &= edges>7
    old_err,new_err = cv2.absdiff(old,new),cv2.absdiff(warped,new)
    support = []
    total_old,total_new = [],[]
    for j in range(3):
        for i in range(4):
            sl = np.s_[j*h//3:(j+1)*h//3,i*w//4:(i+1)*w//4]
            mask=visible[sl]
            if mask.sum()<max(14,.001*w*h):
                continue
            before = np.mean(old_err[sl][mask]);after = np.mean(new_err[sl][mask])
            total_old.append(before);total_new.append(after)
            if before>1.3 and after < .85*before:
                support.append((i,j))
    if len(support)<2 or np.ptp(support,axis=0).sum()<2 or np.mean(total_new)>.85*np.mean(total_old):
        return None
    center = np.array([w,h])*.5
    shift = affine[:,:2]@center+affine[:,2]-center
    return np.array([shift[0]/w,shift[1]/h,np.log(scale),np.arctan2(affine[1,0],affine[0,0])])


def _measure(video,people,count,fps,cancel):
    from scipy.ndimage import gaussian_filter1d,median_filter
    if not _dark(video,count):
        return {}
    cap = cv2.VideoCapture(str(video))
    w = min(480,int(cap.get(3)))
    h = round(cap.get(4)*w/cap.get(3))
    stride = max(1,round(fps/14))
    cuts = np.asarray(inner_cuts(video,cancel),dtype=int)
    ticks = np.unique(np.r_[np.arange(0,count,stride),count-1,cuts,cuts-1])
    observations = []
    try:
        old = None
        for i,t in enumerate(ticks):
            cancel()
            for _ in range(int(t-ticks[i-1]-1) if i else 0):
                cap.grab()
            ok,img = cap.read()
            if not ok:
                return {}
            gray,mask = _frame(img,people,int(t),fps,w,h)
            if old is not None:
                step = None if t in cuts else _step(old,gray,previous_mask,mask)
                observations.append(step if step is not None else [np.nan]*4)
            old,previous_mask = gray,mask
    finally:
        cap.release()
    obs = np.asarray(observations)
    valid = np.isfinite(obs[:,0])
    if valid.sum()<max(7,min(len(valid)*.32,.8*fps)):
        return {}
    # Hold across unsupported intervals. Smooth velocity within supported
    # runs, and retain only motion with consistent multi-step background
    # evidence. Discontinuous images supply neither a pan nor a zoom key.
    changes = np.zeros_like(obs)
    good=np.flatnonzero(valid)
    section=np.searchsorted(cuts,ticks[1:][good],side='right')
    breaks=np.where((np.diff(good)>2)|(np.diff(section)>0))[0]+1
    for group in np.split(good,breaks):
        if len(group)<3:
            continue
        ix=np.arange(group[0],group[-1]+1)
        velocity = obs[group]/np.diff(ticks)[group,None]
        clean = median_filter(velocity,size=(3,1),mode='nearest')
        values = np.column_stack([np.interp(ix,group,axis) for axis in clean.T])
        changes[ix]=gaussian_filter1d(values,.65,axis=0,mode='nearest')*np.diff(ticks)[ix,None]
    trajectory = np.vstack([np.zeros(4),np.cumsum(changes,axis=0)])
    extent=np.ptp(trajectory,axis=0)
    if max(extent[0],extent[1],extent[2])<.055:
        return {}
    return dict(frames=ticks.astype(int).tolist(),increments=changes.tolist(),
                confirmed_steps=int(valid.sum()),tested_steps=len(valid),extent=extent.tolist(),inner_cuts=cuts.tolist())


def recover(video, people, K, E, report, fps, cancel):
    from scipy.ndimage import gaussian_filter1d
    from scipy.spatial.transform import Rotation
    if len(E)<max(12,.75*fps) or 'focal_px' in report:
        return E,None
    # The first part of a shot may have a genuinely fitted translating
    # camera, followed by an extended hold. Preserve the moving part and
    # recover only the optically supported continuation of that hold.
    rel=E@np.linalg.inv(E[-1])
    turn=Rotation.from_matrix(rel[:,:3,:3]).magnitude()*K[0,0]/max(1,K[0,2]*2)
    travel=np.linalg.norm(rel[:,:3,3],axis=1)
    active=np.flatnonzero((turn>.014)|(travel>.012)) if turn.max()>.032 or travel.max()>.018 else []
    start = int(active[-1]+1) if len(active) else 0
    if len(E)-start<max(.35*len(E),.70*fps):
        return E,None
    people = background.camera_input(video, people, len(E), fps)
    signature = people['_camera_evidence']['signature']
    cached=report.get(KEY,{})
    if cached.get('mask_signature')!=signature:
        try:from . import previs_dim_travel
        except ImportError:import previs_dim_travel
        travel=previs_dim_travel.measure(video,people,K,len(E),fps,cancel) if start==0 else {}
        cached={'mask_signature':signature,'travel':travel,
                'evidence':{} if travel else _measure(video,people,len(E),fps,cancel)}
        report[KEY]=cached
    travel=cached.get('travel')
    if travel and start==0:
        ticks=np.asarray(travel['ticks'])
        trace=np.asarray(travel['translation'])
        if ticks[-1]==len(E)-1:
            output=E.copy()
            shifts=np.column_stack([np.interp(np.arange(len(E)),ticks,axis) for axis in trace.T])
            # Keep the original angular fit, with a per-frame world-to-camera
            # translation constrained by the moving background.
            output[:,:3,3]+=shifts
            return output,None
    evidence = cached['evidence']
    if not evidence:
        return E,None
    at = np.asarray(evidence['frames'])
    if at[-1]!=len(E)-1:
        return E,None
    increments = np.array(evidence['increments'],copy=True)
    increments[at[:-1]<start]=0.
    if np.max(np.ptp(np.cumsum(increments[:,:3],axis=0),axis=0))<.055:
        return E,None
    w,h=K[0,2]*2,K[1,2]*2
    f=K[0,0]
    # A confirmed cut changes the shot-local gauge. Give each side its own
    # zero point and filter window; never interpolate across a change of view.
    boundaries=[start,*[t for t in evidence.get('inner_cuts',[]) if t>start],len(E)]
    output=E.copy();focal=np.full(len(E),f,dtype=float)
    for lo,hi in zip(boundaries,boundaries[1:]):
        ix=np.flatnonzero((at[:-1]>=lo)&(at[1:]<hi))
        if not len(ix):continue
        section=increments[ix]
        local_ticks=at[np.r_[ix,ix[-1]+1]]
        ratios=np.exp(np.clip(np.r_[0.,np.cumsum(section[:,2])],np.log(.57),np.log(1.9)))
        # The camera move is an angular/focal proxy of the verified image
        # motion. Monocular flow alone cannot establish a metric dolly.
        angles=np.column_stack([-np.arctan(section[:,1]*h/(f*ratios[:-1])),
                                 np.arctan(section[:,0]*w/(f*ratios[:-1])),
                                 np.zeros(len(section))])
        path=[np.eye(3)]
        for rot in Rotation.from_rotvec(angles).as_matrix():
            path.append(rot@path[-1])
        ticks=np.arange(lo,hi)
        rotvec=Rotation.from_matrix(path).as_rotvec()
        sampled=np.column_stack([np.interp(ticks,local_ticks,axis) for axis in rotvec.T])
        sampled=gaussian_filter1d(sampled,max(.8,fps*.055),axis=0,mode='nearest')
        rot=Rotation.from_rotvec(sampled).as_matrix()
        output[lo:hi,:3,:]=(rot@rot[0].T)@E[lo:hi,:3,:]
        log_f=gaussian_filter1d(np.interp(ticks,local_ticks,np.log(ratios)),max(.8,fps*.055),mode='nearest')
        focal[lo:hi]=f*np.exp(log_f-log_f[0])
    return output,focal
