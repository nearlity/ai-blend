"""Resolve a large common image roll from independent standing silhouettes."""
from pathlib import Path

import numpy as np


def _normals(top,base):
    normal = np.cross(top,base)
    return normal/np.linalg.norm(normal,axis=1)[:,None].clip(1.e-8)


def _votes(actor,track,cameras,lenses,size,fps):
    path = Path(track.get('pose_observations') or '')
    if not path.is_file() or track.get('role_type'):
        return
    with np.load(path,allow_pickle=False) as archive:
        if 'keypoints' not in archive:
            return
        points = archive['keypoints']
    if points.shape != (len(cameras),17,3):
        return
    frames = actor['indices']
    run = track['runs'][0]
    observed = np.asarray(run.get('observed',()),bool)
    if observed.shape != (run['end']-run['first'],):
        return
    frames = frames[(frames>=run['first']) & (frames<run['end'])]
    frames = frames[observed[frames-run['first']]]
    if len(frames)<18:
        return
    pose = points[frames][:,[5,6,11,12,15,16]]
    keep = np.isfinite(pose).all((1,2)) & (pose[:,:,2].min(1)>.50)
    for axis,limit in enumerate(size):
        keep &= (pose[:,:,axis].min(1)>1) & (pose[:,:,axis].max(1)<limit-1)
    shoulders,hips,feet = pose[:,:,:2].reshape(-1,3,2,2).mean(2).transpose(1,0,2)
    length = np.linalg.norm(feet-shoulders,axis=1)
    bend = np.linalg.norm(feet-hips,axis=1)+np.linalg.norm(hips-shoulders,axis=1)
    keep &= (length>.06*size[1]) & (bend<1.02*length)
    ticks = frames[keep]
    if len(ticks)<max(18,1.2*fps) or np.ptp(ticks)<fps:
        return
    lens = lenses[ticks]
    axes = cameras[ticks,:3,:3]
    def ray(xy):
        uv = (xy[keep]-lens[:,:2,2])/lens[:,[0,1],[0,1]]
        return np.einsum('tij,tj->ti',axes,np.c_[uv,np.ones(len(uv))]*[1.,-1.,-1.])
    top,mid,base = ray(shoulders),ray(hips),ray(feet)
    return dict(full=_normals(top,base),torso=_normals(top,mid),legs=_normals(mid,base),
                direction=top-base,t=ticks,x=np.median(hips[keep,0])/size[0])


def estimate(rows):
    # With only one bearing, synchronized lean and camera roll are ambiguous.
    if len(rows)<3 or np.ptp([r['x'] for r in rows])<.24:
        return
    samples=[]
    for row in rows:
        fit = row['full'][row['t']%3!=1]
        if len(fit)<12 or len(row['full'])-len(fit)<6:
            return
        samples.append(fit/np.sqrt(len(fit)))
    _,rank,axes = np.linalg.svd(np.concatenate(samples),full_matrices=False)
    up = axes[-1]*np.sign(axes[-1,2])
    roll = float(np.degrees(np.arctan2(up[0],up[2])))
    if (rank[1]<.18*rank[0] or rank[2]>.22*rank[1] or abs(up[1])>.32
            or not 18.<abs(roll)<55.):
        return
    checks=[]
    for row in rows:
        held = row['t']%3==1
        if np.mean((row['direction'][held]@up)>0)<.90:
            return
        def error(field,axis):
            angle = np.arcsin(np.clip(np.abs(row[field][held]@axis),0,1))
            return float(np.degrees(np.median(angle)))
        old = error('full',[0.,0.,1.])
        new = error('full',up)
        if old < 10. or new>4. or max(error('torso',up),error('legs',up))>9.:
            return
        checks.append(dict(before_deg=old,after_deg=new,held=int(held.sum())))
    return up,roll,checks


def recover_unplanted(world, cameras, lenses, manifest, fps, report):
    # No stationary feet does not imply a level camera. Never override a
    # measured direction, conflicting witnesses or an untrusted exposure clock.
    if (report.get('state')!='fallback_first_frame_camera'
            or report.get('reason')!='no_visible_planted_standing_actor'):
        return
    result = align(world,cameras,lenses,manifest,fps)
    if result is not None:
        views, evidence = result
        return views,dict(evidence, state='adopted', planted_attempt=report)


def align(world,cameras,lenses,manifest,fps):
    if (len(world)<3 or len(cameras)<2*fps or manifest.get('frames')!=len(cameras)
            or abs(manifest.get('fps',0.)-fps)>.01 or any(a.get('support') for a in world)
            or np.max(abs(cameras[0,:3,0]-[1.,0.,0.]))>.02
            or np.ptp(lenses[:,0,0])>.01*lenses[0,0,0]):
        return
    size = np.array([manifest.get('width',0),manifest.get('height',0)])
    if np.any(size<64) or np.max(abs(lenses[0,:2,2]*2-size))>2.:
        return
    tracks = {str(t['id']):t for t in manifest.get('tracks',())}
    distinct={}
    for actor in world:
        key = str(actor['person_id'])
        track = tracks.get(key)
        if not track or len(track.get('runs',()))!=1:
            continue
        try:
            row = _votes(actor,track,cameras,lenses,size,fps)
        except (OSError,ValueError,EOFError):
            continue
        if row is not None:
            distinct[key]=row
    concurrent = np.zeros(len(cameras),int)
    for row in distinct.values():
        concurrent[row['t']] += 1
    if np.sum(concurrent>=3)<.75*fps:
        return
    result = estimate(list(distinct.values()))
    if result is None:
        return
    up,roll,checks = result
    from scipy.spatial.transform import Rotation
    rotation = Rotation.align_vectors([[0.,0.,1.]],up[None])[0].as_matrix()
    level = np.eye(4)
    level[:3,:3] = rotation
    for actor in world:
        actor['root_positions'] = actor['root_positions']@rotation.T
        actor['world_rotations'] = rotation@actor['world_rotations']
    rejected = _reject_detached_crops(world, tracks, distinct, size[1], fps)
    views=level@cameras
    correction=_shared_vertical(world,distinct,len(cameras),fps) if rejected else None
    if correction is not None:
        views[:,2,3]+=correction
        for actor in world:
            actor['root_positions'][:,2]+=correction[actor['indices']]
    return views,dict(method='standing_roll',rejected_edge_tracks=rejected,rotation_to_world_up=rotation.tolist(),
                              roll_deg=roll,actors=dict(zip(distinct,checks)))


def _bottom_alias(track, height, fps):
    """A cropped wrist assigned to both knees and ankles is not a second body."""
    path = Path(track.get('pose_observations') or '')
    if not path.is_file() or track.get('role_type') or height < 96:
        return
    ticks = []
    detections = []
    for run in track.get('runs', ()):
        for j, (hit, box) in enumerate(zip(run.get('observed', ()), run.get('boxes', ()))):
            if hit:
                ticks.append(run['first']+j)
                detections.append(box[:4])
    if len(ticks) < max(15, .5*fps):
        return
    x,y,u,v = np.asarray(detections).T
    if np.mean((v>.975*height)&(y>.63*height)&(u-x>1.3*(v-y))) < .80:
        return
    try:
        with np.load(path, allow_pickle=False) as archive:
            points = archive['keypoints'][ticks]
    except (OSError, KeyError, ValueError, IndexError, EOFError):
        return
    if points.shape != (len(ticks),17,3) or not np.all(np.isfinite(points)):
        return
    face = points[:,:5,2].max(1)>.48
    trunk = points[:,[5,6,11,12],2].min(1)>.43
    if np.mean(face|trunk)>.06:
        return
    wrists,ankles = points[:,9:11],points[:,15:17]
    near = np.linalg.norm(wrists[:,0,:2]-wrists[:,1,:2],axis=1)<.035*height
    d = np.linalg.norm(ankles[:,:,:2]-wrists[:,:,:2].mean(1)[:,None],axis=2)
    same = ((ankles[:,:,2]>.40)&(d<.033*height)).any(1)
    repeated = near & same & (wrists[:,:,2].min(1)>.40)
    if np.mean(repeated)>.72:
        return dict(samples=len(ticks),coincident=int(repeated.sum()),
                    median_px=float(np.median(d.min(1))),reason='bottom_wrist_ankle_alias')


def _reject_detached_crops(world, tracks, voters, height, fps):
    """Only reject a bottom-edge alias far beneath a verified standing group."""
    if len(voters)<3:
        return {}
    levels = [np.median(row['root_positions'][:,2]) for row in world
              if str(row['person_id']) in voters and len(row['root_positions'])]
    if len(levels)<3 or not np.all(np.isfinite(levels)):
        return {}
    lost = {}
    for row in world:
        key = str(row['person_id'])
        if key in voters or key not in tracks or not len(row['root_positions']):
            continue
        upper = float(np.percentile(row['root_positions'][:,2],95))
        if not upper < min(levels)-2.5:
            continue
        report = _bottom_alias(tracks[key], height, fps)
        if report:
            lost[key] = dict(report, separation_m=float(min(levels)-upper))
    if lost:
        world[:] = [row for row in world if str(row['person_id']) not in lost]
    return lost


def _shared_vertical(world, voters, frames, fps):
    """Estimate common vertical drift only where two separate standing tracks agree."""
    if frames<fps*3.:
        return
    from scipy.ndimage import gaussian_filter1d
    pairs=[]
    for row in world:
        if str(row['person_id']) not in voters:
            continue
        ix=row['indices']
        if (len(ix)<2*fps or not np.all(np.diff(ix)==1)
                or np.mean(row['world_rotations'][:,0,2,1]>.92)<.92):
            continue
        z=np.full(frames,np.nan)
        z[ix]=row['root_positions'][:,2]
        pairs.append(z)
    candidates=[]
    for i,x in enumerate(pairs):
        for y in pairs[:i]:
            ix=np.flatnonzero(np.isfinite(x)&np.isfinite(y))
            if len(ix)<2*fps or (ix[0]>0 and ix[-1]<frames-1):
                continue
            a,b=x[ix],y[ix]
            if (np.median(abs(a-b))>.38 or min(np.ptp(a),np.ptp(b))<.18
                    or np.corrcoef(a,b)[0,1]<.85 or np.std(a-b)>.11):
                continue
            q=(a+b)*.5
            ref=np.median(q)
            delta=gaussian_filter1d(ref-q,.16*fps,mode='nearest')
            # A cut can start or end in mid-motion. Blend to the unaltered
            # camera where its two independent support witnesses separate.
            weight=np.ones(len(ix))
            if ix[0]>0:
                weight*=np.minimum((ix-ix[0])/(.55*fps),1.)
            if ix[-1]+1<frames:
                weight*=np.minimum((ix[-1]-ix)/(.55*fps),1.)
            delta*=weight*weight*(3.-2.*weight)
            if (np.min(delta)<-.42 or np.max(delta)>.42
                    or np.max(np.abs(np.diff(delta)))*fps>1.1):
                continue
            offset=np.zeros(frames)
            offset[ix]=delta
            candidates.append(offset)
    if len(candidates)==1:
        return candidates[0]
