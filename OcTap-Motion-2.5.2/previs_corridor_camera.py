"""Recover slow background camera pans on confirmed hallways with an otherwise locked camera."""
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np


def _affine(a,b,visible,next_visible):
    import cv2
    pts=cv2.goodFeaturesToTrack(a,120,.008,4,mask=visible)
    if pts is None or len(pts)<12:
        return None
    options=dict(winSize=(17,17),maxLevel=3)
    moved,ok,_=cv2.calcOpticalFlowPyrLK(a,b,pts,None,**options)
    back,valid,_=cv2.calcOpticalFlowPyrLK(b,a,moved,None,**options)
    x,y=moved[:,0].T
    h,w=a.shape
    good=((ok[:,0]>0)&(valid[:,0]>0)&(np.linalg.norm(pts[:,0]-back[:,0],axis=1)<.85)&
          (x>=0)&(x<w)&(y>=0)&(y<h))
    good&=next_visible[np.rint(y).astype(int).clip(0,h-1),np.rint(x).astype(int).clip(0,w-1)]>0
    if good.sum()<12:
        return None
    p=pts[good,0];q=moved[good,0]
    mat,inliers=cv2.estimateAffine2D(p,q,method=cv2.RANSAC,ransacReprojThreshold=1.25)
    if mat is None:
        return None
    p=p[inliers[:,0]>0]
    if (len(p)<12 or np.ptp(p[:,0])<.17*w or np.ptp(p[:,1])<.18*h or
        np.linalg.norm(mat[:,:2]-np.eye(2))>.16):
        return None
    return np.vstack([mat,[0.,0.,1.]])


def _measure(video,people,fps,n,report,cancel):
    import cv2
    from scipy.ndimage import gaussian_filter1d
    try:
        from .blockout_corridor import _observation
        from .blockout_fit import exclusion
    except ImportError:
        from blockout_corridor import _observation
        from blockout_fit import exclusion
    gw,gh=report['sample_size']
    anchor=int(report['frame']);key=np.asarray(report['vanishing_px'])
    features=[];observed=[];transforms=[np.eye(3)]
    prev=previous_mask=None
    cap=cv2.VideoCapture(str(video))
    try:
        for t in range(n):
            if t%12==0:cancel()
            ok,im=cap.read()
            if not ok:return None
            h,w=im.shape[:2]
            im=cv2.resize(im,(gw,gh),interpolation=cv2.INTER_AREA)
            mask=cv2.resize(exclusion(people,t,fps,w,h),(gw,gh),interpolation=cv2.INTER_NEAREST)
            gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
            if t%max(4,round(fps*.18))==0 or t in (anchor,n-1):
                o=_observation(im,mask>0)
                if o and len(o['panels'])>=3:observed.append((t,o['vp']))
            if prev is not None:
                mat=_affine(prev,gray,previous_mask,mask)
                features.append(mat is not None)
                transforms.append((np.eye(3) if mat is None else mat)@transforms[-1])
            prev,previous_mask=gray,mask
    finally:
        cap.release()
    if len(observed)<4 or np.mean(features)<.85:
        return None
    # A repeated façade resembling a hallway is insufficient. Independently
    # tracked background texture must carry the structural VP along the same path.
    predicted=(np.asarray(transforms)@np.linalg.solve(transforms[anchor],[*key,1.]))[:,:2]
    ids=[row[0] for row in observed]
    errors=np.linalg.norm(predicted[ids]-np.array([row[1] for row in observed]),axis=1)
    if (np.percentile(errors,90)>gw*.028 or
        np.ptp(np.array([row[1] for row in observed])[:,0])<gw*.04):
        return None
    smooth=gaussian_filter1d(predicted,max(1.,fps*.06),axis=0,mode='nearest')
    smooth+=key-smooth[anchor]
    if np.linalg.norm(np.diff(smooth,axis=0),axis=1).max()>.035*gw:
        return None
    return smooth,dict(confirmed_keyframes=ids,flow_coverage=round(float(np.mean(features)),3),
                       independent_flow_p90_px=round(float(np.percentile(errors,90)),3))


def _world_delta(cam,ks,px,anchor):
    from scipy.spatial.transform import Rotation
    rays=np.linalg.solve(ks,np.c_[px,np.ones(len(px))][...,None])[...,0]*[1,-1,-1]
    directions=np.einsum('tij,tj->ti',cam[:,:3,:3],rays)
    azimuth=np.unwrap(np.arctan2(directions[:,1],directions[:,0]))
    elevation=np.arctan2(directions[:,2],np.linalg.norm(directions[:,:2],axis=1))
    yaw=Rotation.from_rotvec(np.c_[np.zeros((len(cam),2)),azimuth[anchor]-azimuth])
    right=np.array([np.sin(azimuth[anchor]),-np.cos(azimuth[anchor]),0.])
    pitch=Rotation.from_rotvec((elevation[anchor]-elevation)[:,None]*right)
    return (pitch*yaw).as_matrix()


def _joints(roots,rot,rest,parents):
    joints=np.zeros((len(roots),24,3))
    joints[:,0]=roots
    for i,parent in enumerate(parents[1:],1):
        joints[:,i]=joints[:,parent]+rot[:,parent]@(rest[i]-rest[parent])
    return joints


def _shot(shot,report,video,people,data,dest,cancel):
    from scipy.spatial.transform import Rotation
    try:from . import previs_geometry as geo
    except ImportError:import previs_geometry as geo
    actors=shot['actors']
    if (len(actors)!=1 or actors[0].get('schematic') or actors[0].get('support') or
        shot.get('detail_proxy') or shot.get('partial_points') or shot.get('corridor_pan') or
        not report.get('ceiling_panels') or actors[0]['kind'] not in ('BASE_1','BASE_2')):
        return
    actor=actors[0]
    with np.load(shot['camera'],allow_pickle=False) as reader:
        camera=dict(reader)
    cams=camera['camera_to_world'].copy()
    n=len(cams)
    if n<max(15,data['fps']*.70) or n>data['fps']*75:
        return
    anchor=report['frame']
    rotation=Rotation.from_matrix(np.swapaxes(cams[anchor:anchor+1,:3,:3],1,2)@cams[:,:3,:3])
    if rotation.magnitude().max()>np.deg2rad(1.3):
        return
    with np.load(actor['data'],allow_pickle=False) as reader:
        pose=dict(reader)
    ids=pose['indices'].astype(int)
    if len(ids)<n*.75 or len(np.unique(ids))!=len(ids) or ids.min()<0 or ids.max()>=n:
        return
    measured=_measure(video,people,data['fps'],n,report,cancel)
    if not measured:
        return
    px,evidence=measured
    K=camera.get('intrinsics_frames',np.broadcast_to(camera['intrinsics'],(n,3,3))).copy()
    K[:,0,:]*=report['sample_size'][0]/data['width']
    K[:,1,:]*=report['sample_size'][1]/data['height']
    delta=_world_delta(cams,K,px,anchor)
    if Rotation.from_matrix(delta).magnitude().max()>np.deg2rad(14):
        return
    centers=cams[:,:3,3].copy()
    def transform(points):
        return centers[ids]+np.einsum('tij,tj->ti',delta[ids],points-centers[ids])
    rest_file=Path(__file__).with_name('base-bodies.npz')
    with np.load(rest_file,allow_pickle=False) as bodies:
        rest=bodies['joints'][0 if actor['kind']=='BASE_1' else 1]@geo.MODEL_TO_BODY
    roots=pose['root_positions'];rot=pose['world_rotations']
    joints=_joints(roots,rot,rest,geo.PARENTS)
    feet=joints[:,[10,11]]
    turned=np.stack([transform(feet[:,j]) for j in range(2)],axis=1)
    # Fix the height of the actual support foot as we transport the body and camera
    # together. No change to ankle contact, limb length, or image-space joint motion.
    lift=feet[:,:,2].min(axis=1)-turned[:,:,2].min(axis=1)
    if np.max(np.abs(np.diff(lift)/np.maximum(1,np.diff(ids))))>.045 or np.ptp(lift)>.8:
        return
    all_lift=np.interp(np.arange(n),ids,lift)
    for key in ('root_positions','block_root_positions'):
        if key in pose:
            moved=transform(pose[key])
            moved[:,2]+=lift
            pose[key]=moved.astype(pose[key].dtype)
    for key in ('world_rotations','block_rotations'):
        if key in pose:
            pose[key]=(delta[ids,None]@pose[key]).astype(pose[key].dtype)
    cams[:,:3,:3]=delta@cams[:,:3,:3]
    cams[:,2,3]+=all_lift
    camera['camera_to_world']=cams
    dest.mkdir(parents=True,exist_ok=True)
    # Native actor/ground adapters resolve the source observations one directory
    # above the camera file's container, just as for a composition-v6 camera.
    folder=Path(tempfile.mkdtemp(prefix='corridor-camera-',dir=dest))
    try:
        np.savez_compressed(folder/'camera.npz',**camera)
        np.savez_compressed(folder/'actor.npz',**pose)
    except Exception:
        shutil.rmtree(folder)
        raise
    actor.setdefault('unrefined_data',actor['data'])
    actor['data']=str(folder/'actor.npz')
    shot.setdefault('unrefined_camera',shot['camera'])
    shot['camera']=str(folder/'camera.npz')
    shot['corridor_pan']=dict(**evidence,anchor=anchor,angular_range_deg=round(float(np.rad2deg(Rotation.from_matrix(delta).magnitude().max())),3),
                              background_displacement_px=np.round(np.ptp(px,axis=0),2).tolist(),
                              reference_size=report['sample_size'])


def refine(data,folder,cancel=lambda:None):
    block=Path(data['blockout'])
    reports=json.loads(block.read_text('utf8')).get('reports',[])
    shots={str(s['id']):s for s in data['shots']}
    for row in reports:
        structure=row.get('structures',{})
        if not isinstance(structure,dict) or structure.get('kind')!='PERSPECTIVE_CORRIDOR':
            continue
        shot=shots.get(str(row.get('shot_id')))
        if not shot:continue
        original=Path(shot.get('unrefined_camera',shot['camera'])).parents[1]
        people=original/'people.json';video=original/'input.mp4'
        if people.is_file() and video.is_file() and original.resolve().parent==Path(folder).resolve():
            _shot(shot,structure,video,json.loads(people.read_text('utf8')),data,original,cancel)
    try:from . import previs_corridor_staging
    except ImportError:import previs_corridor_staging
    previs_corridor_staging.observe(data, folder, reports, cancel)
