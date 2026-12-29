"""Recover a stable pitch from perspective change in a straight, upright walk."""
from pathlib import Path

import numpy as np


def estimate(roots, cameras, points, intrinsics, height):
    if len(roots)<24 or len(points)<24 or len(cameras)<2:
        return
    if not all(np.isfinite(x).all() for x in (roots,cameras,intrinsics)):
        return
    # Independent of camera translation or orbit: the image horizon must
    # agree with the slope of the 3-D path, also at unused observations.
    if (np.max(np.linalg.norm(cameras[:,:3,3]-cameras[0,:3,3],axis=1))>.09 or
            np.max(np.abs(cameras[:,:3,:3]-cameras[0,:3,:3]))>.10 or
            np.max(abs(cameras[:,2,2]))>.10):
        return
    depth=roots[:,1]
    if (depth.min()<.65 or np.ptp(depth)<1.4 or np.ptp(depth)<2*np.ptp(roots[:,0]) or
            np.ptp(roots[:,2])<.25 or abs(depth[-1]-depth[0])<.8*np.ptp(depth)):
        return
    use=np.arange(len(roots))%3!=1
    slope,offset=np.polyfit(depth[use],roots[use,2],1)
    angle=np.arctan(slope)
    if not .075<abs(angle)<.43:
        return
    residual=roots[~use,2]-(slope*depth[~use]+offset)
    if np.percentile(abs(residual),90)>.105:
        return
    # In an upright walk the apparent shoulder width and height of the
    # shoulders, hips and ankles each converge on the same horizon.
    kp=np.asarray(points)
    if kp.ndim!=3 or kp.shape[1]<17 or kp.shape[2]<3:
        return
    usable=(kp[:,[5,6,11,12],2].min(1)>.55)&np.isfinite(kp[:,[5,6,11,12],:3]).all((1,2))
    if usable.sum()<max(15,.55*len(kp)):
        return
    width=np.linalg.norm(kp[:,5,:2]-kp[:,6,:2],axis=1)
    if np.percentile(width[usable],90)<1.65*np.percentile(width[usable],10):
        return
    focal=float(np.median(intrinsics[:,1,1]))
    if focal<.25*height or np.ptp(intrinsics[:,1,1])>.05*focal:
        return
    measured=[]
    for j in (5,11,15):
        ok=usable&(kp[:,j:j+2,2].min(1)>.55)&np.isfinite(kp[:,j:j+2,1]).all(1)
        if ok.sum()<15 or np.ptp(width[ok])<.045*height:
            return
        ys=kp[ok,j:j+2,1].mean(1)
        if np.ptp(ys)<.05*height or abs(np.corrcoef(width[ok],ys)[0,1])<.91:
            return
        measured.append(float(np.polyfit(width[ok],ys,1)[1]))
    horizon=float(np.median(intrinsics[:,1,2]))-slope*focal
    if np.ptp(measured)>.11*height or abs(np.median(measured)-horizon)>.085*height:
        return
    return float(angle)


def align(world,cameras,ks,manifest,layout,height):
    if (len(world)!=1 or not isinstance(layout,dict) or layout.get('camera')!='static'
            or layout.get('framing') in ('detail','closeup')
            or any('stair' in str(s).lower() for s in (layout.get('space'),layout.get('landmarks')))):
        return
    actor=world[0]
    if actor.get('support') or len(actor['indices'])<.75*len(cameras):
        return
    row=next((r for r in manifest.get('tracks',()) if str(r['id'])==str(actor['person_id'])),None)
    if not row or not row.get('pose_observations'):
        return
    path=Path(row['pose_observations'])
    if not path.is_file():
        return
    with np.load(path,allow_pickle=False) as f:
        if 'keypoints' not in f:
            return
        angle=estimate(actor['root_positions'],cameras,f['keypoints'],ks,height)
    if angle is None:
        return
    c,s=np.cos(angle),np.sin(angle)
    rotation=np.array([[1.,0.,0.],[0.,c,s],[0.,-s,c]])
    # Change the world basis for both tracks at once. No individual keys,
    # camera-relative projections or timing change at this stage.
    transform=np.eye(4)
    transform[:3,:3]=rotation
    actor['root_positions']=actor['root_positions']@rotation.T
    actor['world_rotations']=rotation@actor['world_rotations']
    return transform@cameras,dict(method='standing_perspective',rotation_to_world_up=rotation.tolist(),
                                  pitch_deg=float(np.rad2deg(angle)))
