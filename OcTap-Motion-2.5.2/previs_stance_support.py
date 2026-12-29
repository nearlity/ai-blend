"""Calibrate vertical camera motion from a full-shot, planted two-foot stance."""
import numpy as np
from scipy.ndimage import gaussian_filter1d

try:
    from . import previs_geometry as geo, previs_support, motion_smplx
except ImportError:
    import previs_geometry as geo, previs_support, motion_smplx


def _planted_motion(video, frames, ankles, cancel):
    """Compare both feet to nearby independently tracked background features."""
    import cv2
    cap = cv2.VideoCapture(str(video))
    previous = None
    supported = 0
    tested = 0
    try:
        for i, frame in enumerate(frames):
            cancel()
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame))
            ok, image = cap.read()
            if not ok:
                return False
            h,w = image.shape[:2]
            scale = min(768,w)/w
            gray = cv2.cvtColor(cv2.resize(image,(round(w*scale),round(h*scale))),cv2.COLOR_BGR2GRAY)
            points = ankles[i,:,:2]*scale
            if previous is not None:
                sides = []
                for side, (x,y) in enumerate(last_points):
                    if min(last_scores[side],ankles[i,side,2]) <= .65:
                        continue
                    mask = np.zeros_like(gray)
                    x,y = round(x),round(y)
                    cv2.rectangle(mask,(x-round(w*scale*.11),y-round(h*scale*.055)),
                                  (x+round(w*scale*.11),y+round(h*scale*.09)),255,-1)
                    cv2.circle(mask,(x,y),round(h*scale*.03),0,-1)
                    src = cv2.goodFeaturesToTrack(previous,160,.005,4,mask=mask,blockSize=5)
                    if src is None or len(src)<8:
                        continue
                    dst,ok,_ = cv2.calcOpticalFlowPyrLK(previous,gray,src,None,winSize=(29,29),maxLevel=3)
                    if dst is None:
                        continue
                    back,ok2,_ = cv2.calcOpticalFlowPyrLK(gray,previous,dst,None,winSize=(29,29),maxLevel=3)
                    if back is None:
                        continue
                    keep = (ok[:,0]>0)&(ok2[:,0]>0)&(np.linalg.norm(back[:,0]-src[:,0],axis=1)<1.)
                    if keep.sum()<8:
                        continue
                    matrix,inliers = cv2.estimateAffinePartial2D(src[keep,0],dst[keep,0],method=cv2.RANSAC,ransacReprojThreshold=1.5)
                    if matrix is not None and inliers.sum()>=8 and np.mean(inliers)>=.5:
                        prediction = np.r_[last_points[side],1.]@matrix.T
                        sides.append(np.linalg.norm(prediction-points[side])/(w*scale))
                if len(sides)==2:
                    tested += 1
                    supported += int(max(sides)<.008)
            previous,last_points,last_scores = gray,points,ankles[i,:,2]
    finally:
        cap.release()
    return supported>=max(4, .55*(len(frames)-1)) and supported>=.80*tested


def _ground_samples(ankles, depth, cameras, matrices, scale, width, height, feet):
    """Compare DA3 ground immediately below both shoes against their world heights."""
    ph,pw = depth['processed_hw']
    agreement = []
    for i,frame in enumerate(depth['indices']):
        left,right = ankles[i]
        if min(left[2],right[2])<=.65:
            continue
        expected = np.mean(feet[frame,:,2])-.04
        heights = []
        for x,y,_ in (left,right):
            u = x + width*np.tile([-.024,0,.024],4)
            v = y + height*np.repeat([.016,.026,.036,.046],3)
            keep = (u>0)&(u<width)&(v>0)&(v<height*.94)
            u,v = u[keep],v[keep]
            distance = depth['depth'][i,(v/height*ph).astype(int),(u/width*pw).astype(int)]*scale
            good = np.isfinite(distance)&(distance>.2)
            if good.sum()<6:
                continue
            K = matrices[frame]
            rays = np.stack([(u-K[0,2])/K[0,0],-(v-K[1,2])/K[1,1],-np.ones(len(u))],axis=1)
            c = cameras[frame]
            heights.append(np.median((rays[good]@c[2,:3])*distance[good]+c[2,3]))
        if len(heights)==2:
            agreement.append(float(np.max(np.abs(np.asarray(heights)-expected))))
    return sum(abs(v)<.14 for v in agreement)


def solve(world, cameras, matrices, bodies, fps, quality, video, depth, scale, width, height, cancel):
    n = len(cameras)
    if not quality.get('rotation_only') or len(world)!=2 or n<4*fps or len(depth['indices'])<6:
        return cameras,None
    if np.ptp(cameras[:,:3,3],axis=0).max()>.02:
        return cameras,None
    feet = [previs_support.joint_positions(p['world_rotations'],p['root_positions'],
            (bodies['joints'][p['kind']]@geo.MODEL_TO_BODY)*p.get('height_scale',1.))[:,[10,11]] for p in world]
    old_floor = np.percentile(np.concatenate([v[:,:,2].ravel() for v in feet]),8)-.04
    for j, row in enumerate(world):
        f = feet[j]
        if (len(f)!=n or not np.array_equal(row['indices'],np.arange(n)) or
                row.get('raw_segments') or row.get('support')):
            continue
        lo = f[:,:,2].min(1)
        excursion = np.percentile(lo,95)-np.percentile(lo,5)
        if not .20<excursion<.85 or np.median(lo[:round(fps)])-old_floor<.25:
            continue
        if np.percentile(np.abs(np.diff(f[:,:,2],axis=1)),85)>.15:
            continue
        kp = motion_smplx.read_cache(row['raw_path'])['kp2d']
        sample = np.rint(np.arange(n)/fps*30).astype(int)
        if sample[-1]>=len(kp):
            continue
        pose = kp[sample]
        ankle = pose[:,[15,16]]
        visible = ((ankle[:,:,2]>.65)&(ankle[:,:,0]>.02*width)&(ankle[:,:,0]<.98*width)&
                   (ankle[:,:,1]>.02*height)&(ankle[:,:,1]<.94*height)).all(1)
        span = np.abs(np.diff(ankle[:,:,0],axis=1)[:,0])
        shoulder = np.abs(pose[:,5,0]-pose[:,6,0])
        if np.mean(visible & (span>1.7*shoulder) & (span>.17*width))<.85:
            continue
        frames = np.asarray(depth['indices'],int)
        matches = _ground_samples(ankle[frames],depth,cameras,matrices,scale,width,height,f)
        if matches<max(5,.65*len(frames)) or not _planted_motion(video,frames,ankle[frames],cancel):
            continue
        level = float(np.median(lo[:round(fps*.5)]))
        shift = level-gaussian_filter1d(lo,max(.8,fps*.12),mode='nearest')
        other = world[1-j]
        # A second measured support plane takes precedence over this hypothesis.
        if other.get('raw_segments') or other.get('support'):
            continue
        oi = other['indices']
        other_kp = motion_smplx.read_cache(other['raw_path'])['kp2d']
        source_frames = np.rint(oi/fps*30).astype(int)-other.get('source_first',0)
        if np.any(source_frames<0) or np.any(source_frames>=len(other_kp)):
            continue
        other_ankles = other_kp[source_frames][:,[15,16]]
        observed = ((other_ankles[:,:,2]>.65)&(other_ankles[:,:,0]>2)&(other_ankles[:,:,0]<width-2)&
                    (other_ankles[:,:,1]>2)&(other_ankles[:,:,1]<height-2))
        too_low = feet[1-j][:,:,2]+shift[oi,None]<level-.12
        if (observed&too_low).any(axis=1).sum()>=max(3,round(fps*.15)):
            continue
        # Use the same vertical translation for every actor and the camera.
        # Their screen coordinates, jumps, and relative motion are preserved.
        cameras = cameras.copy()
        cameras[:,2,3] += shift
        for p in world:
            p['root_positions'] = p['root_positions'].copy()
            p['root_positions'][:,2] += shift[p['indices']]
        return cameras,dict(person_id=row['person_id'],ground_z=level,depth_samples=matches,
                            excursion_m=float(excursion),mode='two feet stationary relative to visible ground')
    return cameras,None
