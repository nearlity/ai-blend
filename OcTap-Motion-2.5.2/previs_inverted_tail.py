"""Continue a short, visibly moving inverted body when the detector loses its last samples."""
from pathlib import Path
import cv2
import numpy as np


def recover(shot,folder,data,output,cancel):
    try:
        from . import previs_cut_continuity as trace, previs_presence
        from .previs_crop_continuity import write_extension
        from .storage import read_json
    except ImportError:
        import previs_cut_continuity as trace, previs_presence
        from previs_crop_continuity import write_extension
        from storage import read_json
    actors=shot['actors'];n=shot['end']-shot['first'];fps=data['fps']
    if len(actors)!=1 or n>1.35*fps or n<7:return
    actor=actors[0];source=actor.get('source_person_ids',[])
    if len(source)!=1 or not actor.get('raw') or actor.get('presence') or actor.get('schematic'):return
    with np.load(actor['data'],allow_pickle=False) as body:ix=body['indices']
    edge=int(ix[-1])
    if len(ix)<6 or ix[0]!=0 or not np.all(np.diff(ix)==1) or not 1<=n-1-edge<=.2*fps:return
    folder=Path(folder);people=read_json(folder/'people.json',{}) or {}
    track=next((r for r in people.get('tracks',[]) if r['id']==source[0]),None)
    if not track or len(track['runs'])!=1:return
    size=np.array([people['width'],people['height']]);rate=people['fps']
    result=(read_json(folder/'people-result.json',{}) or {}).get('results',[])
    inverted=0
    for t in range(edge-4,edge+1):
        k=trace._joint_sample(result,source[0],round(t*rate/fps))
        if k is None:continue
        hips=k[[11,12]];shoulders=k[[5,6]]
        inverted+=int(np.mean(hips[:,2])>.29 and np.mean(shoulders[:,2])>.29 and
                      shoulders[:,1].mean()-hips[:,1].mean()>.065*size[1])
    if inverted<4:return
    bounds=previs_presence.observed_boxes(track,np.array([edge]),rate,fps)[0]
    if not np.all(np.isfinite(bounds)):return
    cap=cv2.VideoCapture(str(folder/'input.mp4'))
    try:
        video_fps=cap.get(cv2.CAP_PROP_FPS)
        if not fps-.05<video_fps<fps+.05:return
        cap.set(cv2.CAP_PROP_POS_FRAMES,edge-2)
        w=min(512,int(size[0]));scale=w/size[0];images=[]
        for _ in range(edge-2,n):
            cancel();ok,im=cap.read()
            if not ok:return
            images.append(cv2.cvtColor(cv2.resize(im,(w,round(size[1]*scale))),cv2.COLOR_BGR2GRAY))
    finally:cap.release()
    box=bounds*scale;lo=np.round(np.maximum(box[:2],0)).astype(int);hi=np.round(np.minimum(box[2:],images[0].shape[::-1])).astype(int)
    if np.min(hi-lo)<18:return
    mask=np.zeros_like(images[0]);mask[lo[1]:hi[1],lo[0]:hi[0]]=255
    motion=cv2.dilate(np.uint8(cv2.absdiff(images[0],images[2])>=8)*255,np.ones((3,3),np.uint8))
    pts=cv2.goodFeaturesToTrack(images[2],120,.002,2.5,mask=mask&motion)
    if pts is None or len(pts)<15:return
    center=(lo+hi)*.5;centers=[center];angles=[0.]
    for a,b in zip(images[2:],images[3:]):
        options=dict(winSize=(15,15),maxLevel=3)
        dst,ok,err=cv2.calcOpticalFlowPyrLK(a,b,pts,None,**options)
        if dst is None:return
        back,valid,_=cv2.calcOpticalFlowPyrLK(b,a,dst,None,**options)
        if back is None:return
        good=(ok[:,0]>0)&(valid[:,0]>0)&(err[:,0]<35)&(np.linalg.norm(pts[:,0]-back[:,0],axis=1)<1.)
        if good.sum()<9:return
        old=pts[good];new=dst[good];aff,inliers=cv2.estimateAffinePartial2D(old,new,ransacReprojThreshold=2.1)
        if aff is None:return
        keep=inliers[:,0]>0;pts=new[keep]
        if (len(pts)<8 or np.any(np.ptp(old[keep,0],axis=0)<.22*(hi-lo))
                or not .82<np.linalg.norm(aff[0,:2])<1.18
                or np.median(np.linalg.norm(old[keep,0]-pts[:,0],axis=1))<.65):return
        center=aff@np.r_[center,1.];centers.append(center)
        angles.append(angles[-1]+np.arctan2(aff[1,0],aff[0,0]))
    centers=np.asarray(centers)/scale
    shifts=centers-centers[0];bb=np.rint(bounds+np.tile(shifts,(1,2))).astype(int)
    rows=np.arange(edge,n);write_extension(actor,shot,output,[(rows,centers,bb.tolist())],[0,edge+1],'inverted_tail')
    if not actor.get('presence',{}).get('inverted_tail'):return
    # Preserve the baked limb angles, transporting the whole measured rig
    # through only the short roll that its own tracked image texture supports.
    from scipy.spatial.transform import Rotation
    with np.load(actor['data'],allow_pickle=False) as z:pose=dict(z)
    with np.load(shot['camera'],allow_pickle=False) as z:axes=-z['camera_to_world'][rows,:3,2]
    delta=Rotation.from_rotvec(axes*np.array(angles)[:,None]).as_matrix()
    for key in ('world_rotations','block_rotations'):
        if key in pose:pose[key][rows]=delta[:,None]@pose[key][rows]
    np.savez_compressed(actor['data'],**pose)
