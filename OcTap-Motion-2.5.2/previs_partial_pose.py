"""Rotation-aware local evidence for very short airborne body inserts."""
import json
from pathlib import Path
import numpy as np


def observe(folder,n,fps,cancel=lambda:None):
    import cv2
    from scipy.ndimage import gaussian_filter1d
    try:from .runtime import runtime_root
    except ImportError:from runtime import runtime_root
    folder=Path(folder);cache=folder/'partial-rotated.npz'
    if cache.exists():return dict(np.load(cache))
    checkpoint=runtime_root()/'models/checkpoints/rtmpose/rtmpose-m.onnx'
    if not checkpoint.is_file() or n/fps>1.2:return None
    from rtmlib import RTMPose
    model=RTMPose(str(checkpoint),device='cpu')
    history=json.loads((folder/'people-detections.json').read_text('utf8'))
    valid=[(f,max(rows,key=lambda r:r.get('confidence',0))) for f,rows in enumerate(history) if rows]
    if len(valid)<2:return None
    cap=cv2.VideoCapture(str(folder/'input.mp4'));allp=[];crops=[]
    try:
        for f in range(n):
            cancel();ok,image=cap.read()
            if not ok:raise ValueError('局部姿态视频解码不完整')
            row=min(valid,key=lambda r:abs(r[0]/30-f/fps))[1]
            x,y,r,b=np.asarray(row['box'],int);x=max(0,x);y=max(0,y)
            crop=image[y:b,x:r];h,w=crop.shape[:2]
            if min(h,w)<10:return None
            points=[];crops.append(crop)
            for turn in range(4):
                cancel();rot=np.rot90(crop,turn).copy();ph,pw=rot.shape[:2]
                p,s=model(rot,bboxes=[[0,0,pw,ph]]);q=p[0]
                if turn==1:q=np.c_[w-1-q[:,1],q[:,0]]
                elif turn==2:q=np.c_[w-1-q[:,0],h-1-q[:,1]]
                elif turn==3:q=np.c_[q[:,1],h-1-q[:,0]]
                points.append(np.c_[q+[x,y],s[0]])
            allp.append(points)
    finally:cap.release()
    P=np.array(allp);scores=P[:,:,5:,2].mean(-1);cost=-scores.copy();prev=np.zeros((n,4),int)
    for f in range(1,n):
        for r in range(4):
            distance=np.minimum(abs(np.arange(4)-r),4-abs(np.arange(4)-r));values=cost[f-1]+.07*distance
            prev[f,r]=values.argmin();cost[f,r]+=values.min()
    chosen=[int(cost[-1].argmin())]
    for f in range(n-1,0,-1):chosen.append(int(prev[f,chosen[-1]]))
    chosen=np.array(chosen[::-1]);kp=P[np.arange(n),chosen]
    if np.mean(scores[np.arange(n),chosen]-scores[:,0])<.08 or np.mean(chosen!=0)<.5:return None
    # Normalise orientation before appearance matching; inverted people are
    # otherwise easily assigned to an occluding person's dark trousers.
    writer=cv2.VideoWriter(str(folder/'partial-upright.avi'),cv2.VideoWriter_fourcc(*'MJPG'),fps,(128,256))
    if not writer.isOpened():raise ValueError('无法保存局部人物核对帧')
    try:
        for crop,turn in zip(crops,chosen):writer.write(cv2.resize(np.rot90(crop,int(turn)).copy(),(128,256)))
    finally:writer.release()
    result=dict(kp=kp,turns=chosen,scores=scores);np.savez_compressed(cache,**result)
    return result


def fit(observed,K,rest,fps):
    from scipy.ndimage import gaussian_filter1d
    from scipy.spatial.transform import Rotation
    try:from .previs_geometry import smooth_local_rotations
    except ImportError:from previs_geometry import smooth_local_rotations
    kp=observed['kp'].copy();n=len(kp)
    for j in range(17):
        good=kp[:,j,2]>.23
        if good.any():
            for a in range(2):kp[:,j,a]=np.interp(np.arange(n),np.flatnonzero(good),kp[good,j,a])
    xy=gaussian_filter1d(kp[:,:,:2],.85,axis=0)
    shoulders=xy[:,5:7].mean(1);hips=xy[:,11:13].mean(1)
    torso=np.linalg.norm(shoulders-hips,axis=1)
    depth=float(np.clip(K[0,0]*np.linalg.norm((rest[16]+rest[17]-rest[1]-rest[2])/2)/max(50,np.median(torso)),1.,12.))
    roots=np.c_[(hips[:,0]-K[0,2])*depth/K[0,0],(hips[:,1]-K[1,2])*depth/K[1,1],np.full(n,depth)]
    world=np.tile(np.eye(3),(n,24,1,1));normal=np.diag([1.,-1.,-1.])
    def aligned(a,b,base):
        a=a/np.linalg.norm(a);b=b/max(np.linalg.norm(b),1e-8)
        v=np.cross(a,b);s=np.linalg.norm(v)
        if s<1e-6:
            if a@b>0:return base
            axis=np.cross(a,[1,0,0] if abs(a[0])<.8 else [0,1,0]);axis/=np.linalg.norm(axis)
            return Rotation.from_rotvec(np.pi*axis).as_matrix()@base
        return Rotation.from_rotvec(v/s*np.arctan2(s,a@b)).as_matrix()@base
    for f in range(n):
        direction=np.r_[shoulders[f]-hips[f],0.]
        root=aligned(normal@np.array([0,1.,0]),direction,normal);world[f]=root
        for j,child,a,b in [(1,4,11,13),(2,5,12,14),(4,7,13,15),(5,8,14,16),(16,18,5,7),(17,19,6,8),(18,20,7,9),(19,21,8,10)]:
            vector=np.r_[xy[f,b]-xy[f,a],0.]
            if np.linalg.norm(vector)>5:world[f,j]=aligned(root@(rest[child]-rest[j]),vector,root)
        roots[f]-=root@((rest[1]+rest[2])/2-rest[0])
    world=smooth_local_rotations(world,fps)
    return dict(indices=np.arange(n),rotations=world,roots=roots,mode='rotation-aware visible joints; approximate planar depth; hidden body completed')
