"""Recover the common vertical offset lost by rotation-only camera tracking."""
import numpy as np


def estimate(cameras, tracks, fps):
    """Return a shared, smooth translation and a plane from overlapping bodies."""
    from scipy.ndimage import gaussian_filter1d
    n=len(cameras)
    if (not np.isfinite(fps) or fps<8 or n<5*fps or len(tracks)<2 or
            not np.isfinite(cameras).all() or
            np.ptp(cameras[:,:3,3],axis=0).max()>.035):
        return
    # In a rotating view the world axes may start in any heading.
    forward=cameras[:,:3,2]
    heading=np.unwrap(np.arctan2(forward[:,0],forward[:,1]))
    if np.ptp(heading)<.85 or np.ptp(forward[:,2])<.17:
        return
    soles=np.full((n,len(tracks)),np.nan)
    for col,(indices,joints) in enumerate(tracks):
        if len(indices)<.45*fps or len(indices)!=len(joints):
            continue
        low=joints[:,[7,8,10,11],2].min(1)
        leg=joints[:,0,2]-low
        ok=(leg>.47)&(leg<1.23)&np.isfinite(joints[:,:12]).all((1,2))
        soles[indices[ok],col]=low[ok]-.04
    # Suppress short aerial phases and occluded limbs. Require simultaneous
    # independent witnesses at both heights, not just an abrupt identity change.
    count=np.isfinite(soles).sum(1)
    if (count>=2).sum()<1.5*fps or (count>0).mean()<.65:
        return
    low=np.where(np.isfinite(soles),soles,np.inf).min(1)
    high=np.where(np.isfinite(soles),soles,-np.inf).max(1)
    both=(count>=2)&(high-low<.29)
    t=np.arange(n)
    train=both&(t%4!=2)
    check=both&~train
    if train.sum()<.9*fps or check.sum()<max(.3*fps,8):
        return
    centers=[]
    for tick in range(0,n,max(1,round(fps*.32))):
        keep=train&(abs(t-tick)<fps*.57)
        if keep.sum()>=.13*fps:
            centers.append((float(np.median(t[keep])),float(np.median((low[keep]+high[keep])*.5))))
    if len(centers)<5:
        return
    centers=np.asarray(centers)
    if centers[-1,0]-centers[0,0]<n*.45:
        return
    # A short turn at the end of a long take can expose a different part of
    # the floor. Require at least two sustained intervals, independent of the
    # fraction of the running time occupied by either of them.
    ordered=np.sort(centers[:,1])
    if ordered[-3]-ordered[2]<.32:
        return
    # A flat continuation on either end avoids inventing a camera move
    # beyond the section with witnesses. A trajectory outside these limits
    # is ambiguous and the input camera must be retained.
    path=gaussian_filter1d(np.interp(t,*centers.T),fps*.48,mode='nearest')
    floor=float(np.median(path[train]))
    correction=floor-path
    if (np.max(abs(correction))>.90 or np.max(abs(np.diff(correction)))*fps>.70
            or np.max(abs(np.diff(correction,n=2)))*fps*fps>1.4):
        return
    witness=(low[check]+high[check])*.5
    before,after=[float(np.percentile(abs(witness-model),80)) for model in (floor,path[check])]
    if after>.155 or after>.61*before:
        return
    return correction,dict(mode='rotation_only_vertical_support',ground_z=floor,
                           paired_samples=int(train.sum()),withheld_samples=int(check.sum()),
                           p80_before_m=before,p80_after_m=after,
                           span_m=float(np.ptp(correction)))


def align(world,cameras,bodies,fps,layout):
    if (len(world)<2 or len(world)>16 or any(a.get('support') for a in world)
            or any(x in str(layout).lower() for x in ('stairs','staircase','escalator','elevator','stepped'))):
        return
    try:from . import previs_support
    except ImportError:import previs_support
    tracks=[]
    for a in world:
        rest=bodies['joints'][a['kind']]@previs_support.g.MODEL_TO_BODY*a.get('height_scale',1.)
        joints=previs_support.joint_positions(a['world_rotations'],a['root_positions'],rest)
        tracks.append((a['indices'],joints))
    result=estimate(cameras,tracks,fps)
    if result is None:
        return
    correction,report=result
    moved=cameras.copy()
    moved[:,2,3]+=correction
    for a in world:
        roots=a['root_positions'].copy()
        roots[:,2]+=correction[a['indices']]
        a['root_positions']=roots
    return moved,report
