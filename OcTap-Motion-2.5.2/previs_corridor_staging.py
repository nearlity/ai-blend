"""Recover a rear walk and a cut to a profile from independent source observations."""
from pathlib import Path

import numpy as np


def _inputs(shot, folder, fps):
    import cv2
    import torch
    if len(shot['actors']) != 1 or not .5 * fps <= shot['end'] - shot['first'] <= 2 * fps:
        return None
    actor = shot['actors'][0]
    if not actor.get('raw') or any(actor.get(k) for k in ('support','schematic','low_light_pose','occluded_passer')):
        return None
    path = Path(actor['raw']).parent / 'preprocess' / 'vitpose_raw.pt'
    video = Path(folder) / ('shot-%02d' % int(shot['id'])) / 'input.mp4'
    if not path.is_file() or not video.is_file():
        return None
    with np.load(actor['data'], allow_pickle=False) as pose:
        ids = pose['indices']
    k = torch.load(path, map_location='cpu', weights_only=True).numpy()
    if len(k) != len(ids) or len(ids) < 6 or np.any(np.diff(ids) != 1):
        return None
    cap = cv2.VideoCapture(str(video))
    images = []
    try:
        while len(images) < shot['end'] - shot['first']:
            ok, frame = cap.read()
            if not ok:
                return None
            gray = cv2.cvtColor(cv2.resize(frame, (480, round(480*frame.shape[0]/frame.shape[1]))), cv2.COLOR_BGR2GRAY)
            images.append(gray)
    finally:
        cap.release()
    return ids, k, images


def _features(before, after, target):
    """Transport the measured face through a brief dark interval using its own features."""
    import cv2
    x,y,w = target
    h,l = before.shape
    mask = np.zeros_like(before)
    x1,x2 = np.clip(np.round([x-.47*w,x+.47*w]).astype(int),0,l)
    y1,y2 = np.clip(np.round([y-.55*w,y+.55*w]).astype(int),0,h)
    mask[y1:y2,x1:x2] = 255
    pts = cv2.goodFeaturesToTrack(before,90,.012,3,mask=mask)
    if pts is None or len(pts)<6:
        return None
    options = dict(winSize=(23,23),maxLevel=3)
    dst,s,_ = cv2.calcOpticalFlowPyrLK(before,after,pts,None,**options)
    back,b,_ = cv2.calcOpticalFlowPyrLK(after,before,dst,None,**options)
    good = (s[:,0]>0)&(b[:,0]>0)&(np.linalg.norm((back-pts)[:,0],axis=1)<1.6)
    if good.sum()<6:
        return None
    matrix,inlier = cv2.estimateAffinePartial2D(pts[good],dst[good],method=cv2.RANSAC,ransacReprojThreshold=2.)
    if matrix is None or inlier.sum()<5 or inlier.mean()<.60:
        return None
    ratio = np.linalg.norm(matrix[0,:2])
    center = matrix @ [x,y,1]
    if not .86 < ratio < 1.16 or np.linalg.norm(center-[x,y])>.9*w:
        return None
    return np.r_[center,w*ratio]


def _advance(before, after, target):
    import cv2
    from_flow=_features(before,after,target)
    if from_flow is not None:
        return from_flow
    x,y,width=target
    h,w=before.shape
    left,right=np.clip(np.round([x-.43*width,x+.43*width]).astype(int),0,w)
    top,bottom=np.clip(np.round([y-.5*width,y+.5*width]).astype(int),0,h)
    template=before[top:bottom,left:right]
    if min(template.shape)<10 or np.std(template)<5:
        return None
    pad=round(width*.95)
    x0,x1=max(0,left-pad),min(w,right+pad)
    y0,y1=max(0,top-pad),min(h,bottom+pad)
    area=after[y0:y1,x0:x1]
    candidates=[]
    for scale in (.88,.94,1.,1.06,1.12):
        patch=cv2.resize(template,None,fx=scale,fy=scale)
        if patch.shape[0]>area.shape[0] or patch.shape[1]>area.shape[1]:continue
        _,score,_,(xx,yy)=cv2.minMaxLoc(cv2.matchTemplate(area,patch,cv2.TM_CCOEFF_NORMED))
        candidates.append((score,xx+x0+(x-left)*scale,yy+y0+(y-top)*scale,width*scale))
    if not candidates:return None
    best=max(candidates)
    return np.array(best[1:]) if best[0]>=.47 else None


def _cut_profile(ids,k,images,width,height,fps):
    import cv2
    nose = k[:,0]
    shoulder = k[:,5,0]-k[:,6,0]
    hip = k[:,11,0]-k[:,12,0]
    ankle = k[:,15:17,2].max(1)
    frontal_size = np.abs(k[:,3,0]-k[:,4,0])
    for ear in (k[:,3],k[:,4]):
        dx = ear[:,0]-nose[:,0]
        reliable = (nose[:,2]>.62)&(ear[:,2]>.62)&(abs(dx)>.057*width)&(ankle<.44)
        anchors = np.flatnonzero(reliable)
        if len(anchors)<max(5,.18*fps) or np.any(np.diff(anchors)>4):
            continue
        first = anchors[0]
        sign = np.sign(np.median(dx[anchors]))
        if np.any(dx[anchors]*sign<=0):
            continue
        rear = (shoulder<-.027*width)&(hip<-.015*width)&(ankle>.50)&(frontal_size<.07*width)
        rear_samples = np.flatnonzero(rear[:first])
        if len(rear_samples)<4 or rear_samples[-1] - rear_samples[0]+1!=len(rear_samples):
            continue
        last = rear_samples[-1]
        if not 1<=first-last<=.40*fps:
            continue
        # Suppress exposure-only changes by comparing spatially normalised frames.
        norm = [cv2.resize(im,(128,40)).astype(float) for im in images]
        norm = [(im-im.mean())/(im.std()+.5) for im in norm]
        change = np.array([np.mean(np.abs(a-b)) for a,b in zip(norm,norm[1:])])
        cut = ids[last]+1+int(np.argmax(change[ids[last]:ids[first]]))
        if cut != ids[last]+1 or change[cut-1]<.8 or change[cut-1]<2.0*np.median(change):
            continue
        # Fit a coherent profile on the new side of the cut. Weak or reflected
        # points on the cut itself must never set the close-up size.
        target = np.c_[ear[:,0]-.54*dx,ear[:,1]-.14*1.55*abs(dx),1.55*abs(dx)]
        mapped = {int(ids[i]):target[i] for i in anchors}
        scale = images[0].shape[1]/width
        tracked = [cv2.createCLAHE(clipLimit=3.,tileGridSize=(5,5)).apply(cv2.normalize(im,None,0,255,cv2.NORM_MINMAX)) for im in images]
        equalized = [cv2.equalizeHist(im) for im in images]
        for start,stop,step in ((int(ids[first]),cut,-1),(int(ids[anchors[-1]]),len(images)-1,1)):
            at = start
            while at!=stop:
                next_at=at+step
                previous=mapped[at]*scale
                value=_advance(tracked[at],tracked[next_at],previous)
                if value is None:
                    value=_advance(equalized[at],equalized[next_at],previous)
                if value is None:
                    break
                # A cropped forehead supplies a local translation but not a
                # reliable full-head scale outside this exposure interval.
                if previous[1]-.44*previous[2]<0:
                    value[2]=previous[2]
                mapped[next_at]=value/scale
                at=next_at
        if min(mapped)>cut:
            continue
        known = np.array(sorted(mapped))
        targets = np.array([mapped[i] for i in known])
        frames=np.arange(cut,known[-1]+1)
        values=np.column_stack([np.interp(frames,known,col) for col in targets.T])
        return dict(cut=int(cut),last=int(known[-1]),side=int(-sign),anchors=ids[anchors].tolist(),
                    samples=np.round(values,3).tolist()), rear_samples
    return None


def _back_evidence(k,images,ids,width):
    d=(k[:,5,0]-k[:,6,0]<-.027*width)&(k[:,11,0]-k[:,12,0]<-.015*width)
    d &= k[:,[5,6,11,12],2].min(1)>.40
    def luma(joints,i):
        im=images[ids[i]];xy=k[i,joints,:2].mean(0)*im.shape[1]/width
        x,y=xy.round().astype(int)
        if not (1<=x<im.shape[1]-1 and 1<=y<im.shape[0]-1):
            return 0
        return np.median(im[y-1:y+2,x-1:x+2])
    dark_hair=[luma([5,6,11,12],i)>max(7.,1.5*luma([0,1,2],i)) for i in range(len(k))]
    return d & dark_hair


def observe(data,folder,reports,cancel):
    if data.get('block_model') not in (None,'REFERENCE','RIGIFY') or not data.get('width'):
        return
    shots=data['shots'];fps=data['fps'];width=data['width']
    hall={str(r['shot_id']) for r in reports if isinstance(r.get('structures'),dict)
          and r['structures'].get('kind')=='PERSPECTIVE_CORRIDOR'}
    for i,s in enumerate(shots):
        if not i or s['actors'] and s['actors'][0].get('corridor_staging'):
            continue
        prior=shots[i-1]
        if not ({str(prior['id']),str(s['id'])}|{str(n['id']) for n in shots[i+1:i+2]})&hall:
            continue
        cancel()
        now=_inputs(s,folder,fps)
        if now is None:continue
        ids,k,images=now
        result=_cut_profile(ids,k,images,width,data['height'],fps)
        if result is None:continue
        profile,rear=result
        actor=s['actors'][0];witness=dict(profile=profile)
        if _back_evidence(k[rear],images,ids[rear],width).sum()>=.6*len(rear):
            witness['back']=[int(ids[rear[0]]),int(ids[rear[-1]])]
            old=_inputs(prior,folder,fps)
            if old and prior['actors'][0].get('color_id')==actor.get('color_id'):
                prev,pk,ims=old
                confirmed=_back_evidence(pk,ims,prev,width)
                a=pk[-min(4,len(pk)):,[5,6,11,12],:2].mean((0,1))
                b=k[rear,:][:,[5,6,11,12],:2].mean((0,1))
                if (confirmed.sum()>=max(5,len(pk)*.30) and confirmed[-4:].sum()>=2
                        and np.linalg.norm(a-b)<.13*width and prev[0]<=.12*fps
                        and len(ims)-prev[-1]<=.42*fps):
                    prior['actors'][0]['corridor_staging']=dict(back=[int(prev[0]),int(prev[-1])])
        actor['corridor_staging']=witness


def fit(rig,witness,indices,rot,roots,cameras,intrinsics):
    from . import previs_cropped_dialogue
    rot=rot.copy();roots=roots.copy()
    if 'back' in witness:
        lo,hi=witness['back']
        use=(indices>=lo)&(indices<=hi)
        facing=np.sum(rot[:,9,:,2]*cameras[:,:3,2],axis=1)
        if use.any() and np.median(facing[use])>.25:
            n=cameras[use,:3,2].copy();n[:,2]=0;n/=np.maximum(1e-7,np.linalg.norm(n,axis=1))[:,None]
            mirror=np.eye(3)-2*n[:,:,None]*n[:,None,:]
            opposite=[0,2,1,3,5,4,6,8,7,9,11,10,12,14,13,15,17,16,19,18,21,20,23,22]
            rot[use]=mirror[:,None]@rot[use][:,opposite]@np.diag([-1.,1.,1.])
    profile=witness.get('profile')
    if profile:
        select=(indices>=profile['cut'])&(indices<=profile['last'])
        if select.any():
            cams=cameras[select];old=rot[select]
            basis=previs_cropped_dialogue._basis(cams,.32,.95*profile['side'])
            posed=basis[:,None]@old[:,9,None].transpose(0,1,3,2)@old
            measured=np.asarray(profile['samples'])[indices[select]-profile['cut']]
            rot[select]=posed;roots[select]=previs_cropped_dialogue._frame(rig,posed,cams,intrinsics[select],measured)
    return rot,roots
