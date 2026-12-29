"""Frame-aligned review evidence and transparent proxy metrics for body motion.

No neural inference, Blender dependency or internet access is required. Metric
definitions travel with reports: an inferred contact or joint-center proxy is
never presented as manually labeled motion-capture ground truth.
"""
from __future__ import annotations

import json
from pathlib import Path
import subprocess

import numpy as np
from scipy.spatial.transform import Rotation

try:
    from .motion_smplx import WORLD_TO_CANONICAL,canonical_fk,foot_points,_segments
    from .motion_filters import cubic_resample
    from . import motion_asset
except ImportError:
    from motion_smplx import WORLD_TO_CANONICAL,canonical_fk,foot_points,_segments
    from motion_filters import cubic_resample
    import motion_asset


VERSION='2.0.0'
COCO_EDGES=((5,7),(7,9),(6,8),(8,10),(5,6),(5,11),(6,12),(11,12),(11,13),(13,15),(12,14),(14,16),(0,1),(0,2),(1,3),(2,4))
BODY_EDGES=tuple((p,j) for j,p in enumerate(motion_asset.PARENTS[:22]) if p>=0)
ANGLE_PAIRS=((7,8,5,7,'left_upper_arm'),(8,9,7,9,'left_forearm'),(11,12,6,8,'right_upper_arm'),(12,13,8,10,'right_forearm'),
             (14,15,11,13,'left_thigh'),(15,16,13,15,'left_shin'),(18,19,12,14,'right_thigh'),(19,20,14,16,'right_shin'))


def _delta(arrays):
    q=arrays['delta_world_quat'][:,:22]
    return Rotation.from_quat(q[:,:,[1,2,3,0]].reshape(-1,4)).as_matrix().reshape(len(q),22,3,3)


def project_canonical(points,evidence):
    world=np.asarray(points)@WORLD_TO_CANONICAL
    camera=np.einsum('tij,tkj->tki',evidence['camera_rotation'],world)+evidence['camera_translation'][:,None]
    pixels=np.einsum('tij,tkj->tki',evidence['intrinsics'],camera)
    return pixels[...,:2]/np.maximum(pixels[...,2:],1e-6)


def _summary(values):
    data=np.asarray(values,dtype=float)
    if not data.size:return {'samples':0,'mean':None,'median':None,'p95':None,'max':None}
    return {'samples':int(data.size),'mean':float(data.mean()),'median':float(np.median(data)),
            'p95':float(np.percentile(data,95)),'max':float(data.max())}


def metrics(arrays,evidence):
    delta=_delta(arrays);reference=arrays['reference_positions_m'];root=arrays['root_position_m'];times=arrays['timestamps_s']
    joints=canonical_fk(delta,root,reference);pixels=project_canonical(joints,evidence)
    detector=evidence['kp2d'];angle={}
    for a,b,c,d,name in ANGLE_PAIRS:
        u=pixels[:,b]-pixels[:,a];v=detector[:,d,:2]-detector[:,c,:2]
        valid=(detector[:,c,2]>.5)&(detector[:,d,2]>.5)&(np.linalg.norm(u,axis=1)>2)&(np.linalg.norm(v,axis=1)>2)
        dots=np.sum(u*v,axis=1)/(np.maximum(np.linalg.norm(u,axis=1)*np.linalg.norm(v,axis=1),1e-8))
        angle[name]=_summary(np.rad2deg(np.arccos(np.clip(dots[valid],-1,1))))
    # Compare a lateral head direction to the ear line, not head origin to nose.
    axes=np.stack((joints[:,5],joints[:,5]+delta[:,5,:,0]*.15),axis=1)
    axes2d=project_canonical(axes,evidence)
    u=axes2d[:,1]-axes2d[:,0];v=detector[:,3,:2]-detector[:,4,:2]
    valid=(detector[:,3,2]>.5)&(detector[:,4,2]>.5)&(np.linalg.norm(v,axis=1)>3)
    cosine=np.abs(np.sum(u*v,axis=1)/np.maximum(np.linalg.norm(u,axis=1)*np.linalg.norm(v,axis=1),1e-8))
    angle['head_lateral_axis_proxy']=_summary(np.rad2deg(np.arccos(np.clip(cosine[valid],0,1))))
    feet=foot_points(delta,root,reference);mask=evidence['contact_mask'];floor=evidence['floor_m']
    segments=[];displacements=[];jitter=[]
    for side in range(2):
        for marker in range(2):
            for start,stop in _segments(mask[:,side,marker]):
                points=feet[start:stop,side,marker]
                travel=float(np.linalg.norm(np.diff(points[:,:2],axis=0),axis=-1).sum()*100)
                deviation=float(np.linalg.norm(points[:,:2]-points[:1,:2],axis=-1).max()*100)
                displacements.append(travel)
                jitter.extend(np.linalg.norm(np.diff(points,n=2,axis=0),axis=-1)*100)
                segments.append({'side':'left' if side==0 else 'right','marker':'heel_proxy' if marker==0 else 'forefoot_proxy',
                                 'start_frame':start+1,'end_frame':stop,'travel_cm':travel,'max_anchor_offset_cm':deviation})
    contact_height=feet[...,2][mask]-floor if floor is not None else np.array([])
    below=np.maximum(floor-feet[...,2],0) if floor is not None else np.array([])
    lengths=np.stack([np.linalg.norm(joints[:,j]-joints[:,p],axis=-1) for j,p in enumerate(motion_asset.PARENTS[:22]) if p>=0],axis=1)
    jerk=np.linalg.norm(np.diff(root.astype(float),n=3,axis=0),axis=-1)/(np.median(np.diff(times))**3) if len(times)>3 else np.array([])
    return {'projection_angle_degrees':angle,'contact_segments':segments,'contact_segment_count':len(segments),
            'contact_travel_cm':_summary(displacements),'contact_second_difference_cm':_summary(jitter),
            'ground_penetration_cm':_summary(below*100),'ground_penetrating_marker_frames':int(np.count_nonzero(below>.005)),
            'contact_hover_cm':_summary(np.maximum(contact_height,0)*100),'contact_hover_marker_frames':int(np.count_nonzero(contact_height>.02)),
            'bone_length_peak_to_peak_m':float(np.ptp(lengths,axis=0).max()),'root_jerk_m_s3':_summary(jerk),
            'definitions':{'contacts':'same image-supported estimated tags in every variant; no manual ground truth',
                           'limb_angles':'SMPL-centered reference proxies vs COCO17 keypoints; useful relative comparison, not absolute matched-anatomy accuracy',
                           'head_angle':'projected head lateral basis vs 2D ear line; 180-degree yaw ambiguity and anatomy mismatch remain',
                           'floor':'estimated only from observed-contact candidates','feet':'virtual heel/forefoot proxies'}}


def resampling_metrics(arrays):
    times=arrays['timestamps_s'];q=arrays['delta_world_quat'][:,5].astype(float)
    if len(times)<5:return {'status':'too_short'}
    source_times=np.arange(0,times[-1]+1e-8,1/24)
    source=cubic_resample(q,times,source_times,quaternion=True)
    target_times=np.arange(0,source_times[-1]+1e-8,1/30)
    cubic=cubic_resample(source,source_times,target_times,quaternion=True)
    linear=np.column_stack([np.interp(target_times,source_times,source[:,i]) for i in range(4)])
    linear/=np.linalg.norm(linear,axis=1,keepdims=True)
    def measure(a):return _summary(np.linalg.norm(np.diff(a,n=3,axis=0),axis=-1)*30**3)
    dense_times=np.arange(0,source_times[-1]+1e-8,1/240)
    dense_cubic=cubic_resample(source,source_times,dense_times,quaternion=True)
    dense_linear=np.column_stack([np.interp(dense_times,source_times,source[:,i]) for i in range(4)])
    dense_linear/=np.linalg.norm(dense_linear,axis=1,keepdims=True)
    def dense_measure(a):return _summary(np.linalg.norm(np.diff(a,n=3,axis=0),axis=-1)*240**3)
    return {'test':'same head-rotation signal resampled 30→24 then 24→30; not new inference',
            'linear_quaternion_jerk':measure(linear),'c1_quaternion_jerk':measure(cubic),
            'knot_continuity_probe':{'sampling_fps':240,'linear':dense_measure(dense_linear),'c1':dense_measure(dense_cubic),
                'definition':'oversampled identical source knots to measure interpolation velocity discontinuities'},
            'interpretation':'C1 removes knot velocity jumps; it does not denoise source samples or guarantee lower 30fps finite-difference jerk',
            'units':'unit-quaternion third finite difference per second cubed'}


def write_review_streams(video,arrays,evidence,directory):
    """Write projection/keypoint clips plus reusable NPZ for a 2x2 review render."""
    import cv2
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    still=None;cap=None
    if Path(video).suffix.lower() in {'.png','.jpg','.jpeg','.webp','.bmp'}:
        still=cv2.imdecode(np.fromfile(video,dtype=np.uint8),cv2.IMREAD_COLOR)
        if still is None:raise ValueError('Review source image cannot be opened')
        height,width=still.shape[:2];fps=30.
    else:
        cap=cv2.VideoCapture(str(video))
        if not cap.isOpened():raise ValueError('Review source video cannot be opened')
        fps=float(cap.get(cv2.CAP_PROP_FPS));width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH));height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    count=len(arrays['timestamps_s'])
    if fps<=0 or width<2 or height<2:raise ValueError('Invalid review source video')
    if count>1 and abs(fps-1/np.median(np.diff(arrays['timestamps_s'])))>.02:raise ValueError('Review source and motion FPS disagree')
    writers={name:cv2.VideoWriter(str(directory/(name+'.mp4')),cv2.VideoWriter_fourcc(*'mp4v'),fps,(width,height)) for name in ('projection','keypoints')}
    if not all(w.isOpened() for w in writers.values()):raise RuntimeError('Review video writer unavailable')
    positions=canonical_fk(_delta(arrays),arrays['root_position_m'],arrays['reference_positions_m'])
    projected=project_canonical(positions,evidence)
    try:
        for row in range(count):
            ok,frame=(True,still.copy()) if still is not None else cap.read()
            if not ok:raise ValueError('Review source ended before the motion')
            overlay=frame.copy();keypoints=frame.copy()
            for a,b in BODY_EDGES:
                u,v=projected[row,[a,b]]
                if np.isfinite([u,v]).all() and np.max(np.abs([u,v]))<max(width,height)*5:
                    cv2.line(overlay,tuple(np.rint(u).astype(int)),tuple(np.rint(v).astype(int)),(40,230,255),3,cv2.LINE_AA)
            for a,b in COCO_EDGES:
                if min(evidence['kp2d'][row,a,2],evidence['kp2d'][row,b,2])>.5:
                    u,v=evidence['kp2d'][row,[a,b],:2]
                    cv2.line(keypoints,tuple(np.rint(u).astype(int)),tuple(np.rint(v).astype(int)),(100,240,80),3,cv2.LINE_AA)
            for name,image in [('projection',overlay),('keypoints',keypoints)]:
                cv2.putText(image,f'{name}  {row+1}/{count}',(12,25),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),2,cv2.LINE_AA)
                writers[name].write(image)
    finally:
        if cap is not None:cap.release()
        for writer in writers.values():writer.release()
    np.savez_compressed(directory/'projection-data.npz',projected_body=projected.astype(np.float32),
                        keypoints=evidence['kp2d'].astype(np.float32),timestamps_s=arrays['timestamps_s'],
                        camera_rotation=evidence['camera_rotation'].astype(np.float32),
                        camera_translation=evidence['camera_translation'].astype(np.float32),
                        intrinsics=evidence['intrinsics'].astype(np.float32),contact_mask=evidence['contact_mask'])
    doc={'version':VERSION,'frames':count,'fps':fps,'size':[width,height],'projection':'projection.mp4','keypoints':'keypoints.mp4',
         'source_video':str(Path(video).resolve()),'source_start_seconds':0,'camera':'per-frame estimator global/incam correspondence',
         'definition':'canonical reference skeleton projected with recovered camera; no mesh overlay or calibration accuracy claim'}
    (directory/'review.json').write_text(json.dumps(doc,ensure_ascii=False,indent=2),encoding='utf-8')
    return str(directory.resolve())
