"""Shared stationary-crowd support; keep uncertain cropped feet out of floor fit."""
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
from itertools import combinations
try:
    from . import previs_geometry as g,previs_support as support
except ImportError:
    import previs_geometry as g,previs_support as support


def support_frame(points):
    """A well-spread, near-planar standing group can constrain floor tilt."""
    points=np.asarray(points)
    if len(points)<6:return np.eye(3),None
    xy=points[:,:2]-points[:,:2].mean(0)
    if np.linalg.svd(xy,compute_uv=False)[-1]<.45:return np.eye(3),None
    X=np.c_[points[:,:2],np.ones(len(points))]
    # A moving foreground person can be individually mislocated. Require a
    # coherent majority instead of letting that single point tilt the floor.
    best=None
    for number,ids in enumerate(combinations(range(len(points)),3)):
        if number>=500:break
        A=X[list(ids)]
        if np.linalg.cond(A)>1e5:continue
        candidate=np.linalg.solve(A,points[list(ids),2])
        if np.linalg.norm(candidate[:2])>.45:continue
        residual=abs(X@candidate-points[:,2]);inside=residual<.08
        score=(int(inside.sum()),-float(np.median(residual)))
        if best is None or score>best[0]:best=(score,inside)
    if best is None or best[1].sum()<max(6,int(np.ceil(len(points)*.8))):return np.eye(3),None
    inside=best[1];A=X[inside];z=points[inside,2]
    if np.linalg.svd(points[inside,:2]-points[inside,:2].mean(0),compute_uv=False)[-1]<.45:return np.eye(3),None
    fit=least_squares(lambda v:A@v-z,np.linalg.lstsq(A,z,rcond=None)[0],loss='soft_l1',f_scale=.05).x
    residual=abs(A@fit-z)
    if np.linalg.norm(fit[:2])>.45 or np.median(residual)>.06 or np.percentile(residual,90)>.15:return np.eye(3),None
    normal=np.r_[-fit[:2],1.];normal/=np.linalg.norm(normal)
    axis=np.cross(normal,[0.,0.,1.]);length=np.linalg.norm(axis)
    Q=Rotation.from_rotvec(axis/max(length,1e-8)*np.arctan2(length,normal[2])).as_matrix()
    return Q,dict(normal=normal.tolist(),median_residual=float(np.median(residual)),inliers=int(inside.sum()),points=len(points),tilt_degrees=float(np.degrees(np.arccos(normal[2]))))


def crowd(shot,obs,meta,bodies,fps,out):
    """Shift the common world/camera gauge, then set an observed support plane.

    Requires at least three separately tracked, near-still standing people.
    Common translation preserves all actor projections, including the active
    foreground character. Only small individual support offsets are permitted.
    """
    rows=[];candidates=[];plane_rows=[];cam=dict(np.load(shot['camera']));C=cam['camera_to_world'];n=len(C)
    for actor in shot['actors']:
        pose=dict(np.load(actor['data']));row=dict(actor=actor,pose=pose);rows.append(row)
        name=Path(actor['data']).stem
        if not name.startswith('actor-') or actor.get('support') or actor.get('schematic'):continue
        track=name.split('-')[1]
        if track not in meta['track_ids']:continue
        ix=pose['indices'];kp=obs['kp'][meta['track_ids'].index(track),ix]
        if len(ix)<max(6,fps*.25):continue
        rest=bodies['joints'][0 if actor['kind']=='BASE_1' else 1]@g.MODEL_TO_BODY
        P=support.joint_positions(pose['world_rotations'],pose['root_positions'],rest)
        torso=P[:,12]-P[:,0];upright=torso[:,2]/np.maximum(np.linalg.norm(torso,axis=1),1e-8)>.75
        good=(kp[:,15:17,2]>.48).all(1)&upright
        # Standing spectators may gesture with their arms; their legs must
        # remain quiet relative to the pelvis. Walking and crouching fail.
        R=pose['world_rotations'];leg_motion=[]
        for j in (1,2,4,5):
            local=R[:,g.PARENTS[j]].transpose(0,2,1)@R[:,j]
            centre=Rotation.from_matrix(local).mean().as_matrix()
            leg_motion.append(float(np.percentile(Rotation.from_matrix(centre.T@local).magnitude(),80)))
        if max(leg_motion)>.24:continue
        feet=P[:,[10,11]].mean(1);ident=str(actor.get('color_id',actor['id']))
        row.update(ix=ix,kp=kp,P=P,good=good,feet=feet,ident=ident,rest=rest)
        # Occluded back-row feet can support a plane hypothesis, but cannot
        # establish it alone: the observed group below remains mandatory.
        if upright.mean()>.8 and np.median(kp[:,[5,6],2])>.35:plane_rows.append(row)
        if good.sum()>=max(5,len(ix)*.45):candidates.append(row)
    if len({r['ident'] for r in candidates})<3:return None
    groups={}
    for row in candidates:
        for t,point in zip(row['ix'][row['good']],row['feet'][row['good']]):groups.setdefault(row['ident'],[]).append((int(t),point))
    # Overlapping tracks of the same identity contribute one robust sample.
    grouped={ident:{f:np.median([p for t,p in samples if t==f],axis=0) for f in {t for t,_ in samples}} for ident,samples in groups.items()}
    support_counts=np.array([sum(f in values for values in grouped.values()) for f in range(n)])
    valid=np.flatnonzero(support_counts>=3)
    if len(valid)<max(5,n*.45):return None
    offsets=np.zeros((n,3));anchors={}
    for _ in range(8):
        for ident,samples in grouped.items():anchors[ident]=np.median([p-offsets[f] for f,p in samples.items()],axis=0)
        for f in valid:offsets[f]=np.median([samples[f]-anchors[ident] for ident,samples in grouped.items() if f in samples],axis=0)
        for j in range(3):offsets[:,j]=np.interp(np.arange(n),valid,offsets[valid,j])
    offsets=gaussian_filter1d(offsets,.9,axis=0,mode='nearest');origin=offsets[0].copy();offsets-=origin
    # The translation must be shared, not independently moving bystanders.
    residuals=[np.linalg.norm((p-offsets[f])-(anchors[ident]+origin)) for ident,samples in grouped.items() for f,p in samples.items()]
    common_span=float(np.linalg.norm(np.ptp(offsets,axis=0)))
    if np.median(residuals)>.28:return None
    if common_span<.08:offsets[:]=0
    plane_points=[np.median(r['feet']-offsets[r['ix']],axis=0) for r in plane_rows]
    Q,plane=support_frame(plane_points)
    # Robust observed foot plane replaces the minimum of hallucinated,
    # offscreen feet. Exclude distinct raised levels rather than flatten stairs.
    heights=np.array([np.median(((r['feet']-offsets[r['ix']])@Q.T)[r['good'],2]) for r in candidates])
    middle=float(np.median(heights));inliers=abs(heights-middle)<.25
    if inliers.sum()<3:return None
    floor=float(np.median(heights[inliers]))-.04
    camera_heights=((C[:,:3,3]-offsets)@Q.T)[:,2]-floor
    # Elevated spectators do not establish a whole-scene ground plane above
    # the viewer. Leave the source intact when its world tilt is unresolved.
    if np.percentile(camera_heights,5)<.08:return None
    for row in rows:
        pose=row['pose'];pose['root_positions']=(pose['root_positions']-offsets[pose['indices']])@Q.T
        pose['world_rotations']=Q@pose['world_rotations']
    C=C.copy();C[:,:3,3]=(C[:,:3,3]-offsets)@Q.T;C[:,:3,:3]=Q@C[:,:3,:3]
    adjustments=[]
    for row,inlier in zip(candidates,inliers):
        if not inlier:continue
        pose=row['pose'];ix=row['ix'];feet=(row['feet']-offsets[ix])@Q.T
        delta=np.zeros_like(feet);delta[:,2]=floor+.04-feet[:,2]
        anchor=np.median(feet[row['good']],axis=0)
        residual=anchor-feet
        # Do not freeze a sustained approach; only small residual sway.
        if np.max(np.linalg.norm(residual[:,:2],axis=1))<.12:delta[:,:2]=residual[:,:2]
        delta=gaussian_filter1d(delta,1.,axis=0,mode='nearest')
        # Outside actually observed support, fade to unchanged articulation.
        distance=np.min(abs(np.arange(len(ix))[:,None]-np.flatnonzero(row['good'])[None]),axis=1)
        weight=np.clip(1-distance/4.,0,1);delta*=weight[:,None]
        pose['root_positions']+=delta
        adjustments.append(dict(identity=row['ident'],max_translation=float(np.max(np.linalg.norm(delta,axis=1))),support_height_before=float(np.median(feet[row['good'],2])),support_height_after=float(np.median((feet+delta)[row['good'],2]))))
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    for row in rows:
        actor=row['actor'];name=Path(actor['data']).name;target=out/name
        if target.resolve()==Path(actor['data']).resolve():raise ValueError('支撑修正需要独立输出目录')
        actor.setdefault('support_original_data',actor['data']);actor['data']=str(target);np.savez_compressed(target,**row['pose'])
    shot.setdefault('unrefined_camera',shot['camera']);path=out/'camera.npz';cam['camera_to_world']=C;np.savez_compressed(path,**cam)
    shot['camera']=str(path);shot['ground_z']=floor
    return dict(people=len(grouped),observed_frames=len(valid),common_translation_max=float(np.linalg.norm(offsets,axis=1).max()),ground_z=floor,ground_frame=Q.tolist(),plane=plane,actors=adjustments,policy='shared stationary support; common camera/actor rigid transform preserves projections')
