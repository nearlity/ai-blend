"""Continue short, directly tracked dropouts in a coherently walking group."""

from pathlib import Path

import numpy as np


def _paths(shot, tracks, size, fps):
    n = shot['end']-shot['first']
    with np.load(shot['camera'], allow_pickle=False) as archive:
        camera = archive['camera_to_world']
        lens = archive['intrinsics_frames'] if 'intrinsics_frames' in archive else np.broadcast_to(archive['intrinsics'],(n,3,3))
    if (camera.shape!=(n,4,4) or np.max(np.abs(camera[:,:3,3]))>.02
            or camera[:,2,2].min()<.16 or camera[:,2,2].max()>.8
            or np.max(np.abs(camera[:,2,0]))>.05):
        return {}
    axes = camera[:,:3,:3] @ np.diag([1.,-1.,-1.])
    def rays(q):
        return np.einsum('fij,fj->fi',axes,np.c_[(q-lens[:,:2,2])/lens[:,[0,1],[0,1]],np.ones(n)])
    def project(x):
        v = np.einsum('fij,fj->fi',lens@axes.transpose(0,2,1),x)
        return v[:,:2]/v[:,2:].clip(.01)
    tau = np.arange(n)/fps
    design = np.c_[tau,np.ones(n)]
    rows = {}
    rivals = {}
    for key, track in tracks.items():
        path = Path(track.get('pose_observations') or '')
        if not path.is_file() or track.get('role_type') or len(track['runs'])!=1:
            continue
        with np.load(path,allow_pickle=False) as archive:
            pose = archive['keypoints']
        if pose.shape!=(n,17,3) or not np.isfinite(pose).all():
            continue
        mid = pose[:,5:7,:2].mean(1)
        good = (pose[:,5:7,2].min(1)>.4)&(mid>0.).all(1)&(mid<size).all(1)
        rivals[key] = mid,good
        legs = good&(pose[:,15:17,2].max(1)>.4)
        if good.sum()<2*fps or legs.sum()<fps:
            continue
        r = rays(mid)
        if r[good,2].max()>-.10:
            continue
        reference = r/np.maximum(.05,-r[:,2:])
        weights = good.astype(float)
        for _ in range(5):
            line = np.linalg.lstsq(design*weights[:,None],reference*weights[:,None],rcond=None)[0]
            weights = good/np.maximum(1.,np.linalg.norm(design@line-reference,axis=1)/.12)
        span = pose[:,15:17,1].max(1)-mid[:,1]
        scale = np.median(span[legs]/(-lens[legs,0,0]*r[legs,2]))
        deviation = np.linalg.norm(project(design@line)[good]-mid[good],axis=1)
        if not .12<scale<.45 or np.quantile(deviation,.9)>.04*size[1]:
            continue
        rows[str(key)] = line[0],reference,scale,mid,good
    if len(rows)<5:
        return {}
    speed = np.stack([v[0] for v in rows.values()])
    group = np.median(speed,axis=0)
    pace = np.linalg.norm(group)
    if not .15<pace<.8 or np.quantile(np.linalg.norm(speed-group,axis=1),.8)>.22*pace:
        return {}
    paths = {}
    for key,(v,xyz,scale,mid,good) in rows.items():
        edge = int(tracks[key]['end'])-1
        if not 1<=n-1-edge<=fps or np.linalg.norm(v-group)>.18*pace or not good[edge]:
            continue
        recent = np.flatnonzero(good)[-int(fps*1.5):]
        slope = .5*(v+group)
        start = np.median((xyz-tau[:,None]*slope)[recent],axis=0)
        path = project(start+tau[:,None]*slope)
        h = -scale*lens[:,0,0]*rays(path)[:,2]
        if h[edge:].min()<35. or np.min(np.minimum(path[edge:],size-path[edge:])/h[edge:,None])<.55:
            continue
        if any(np.any(valid[edge:]&(np.linalg.norm(other[edge:]-path[edge:],axis=1)<.20*h[edge:]))
                for rival,(other,valid) in rivals.items() if rival!=key):
            continue
        paths[key] = edge,path,h,mid,good
    return paths


def _follow(images, route, cancel):
    """The formation predicts a search path only. Require uninterrupted image motion."""
    import cv2
    edge,path,h,mid,_ = route
    centres = [mid[edge]]
    counts = []
    for t in range(edge+1,len(images)):
        cancel()
        old,new = images[t-1:t+1]
        c = centres[-1]
        low,high = np.rint([c-[.13*h[t],.27*h[t]],c+[.13*h[t],.32*h[t]]]).astype(int)
        mask = np.zeros_like(old)
        mask[low[1]:high[1],low[0]:high[0]] = 255
        points = cv2.goodFeaturesToTrack(old,60,.003,2.,mask=mask)
        if points is None or len(points)<5:
            return
        options = dict(winSize=(9,9),maxLevel=2)
        dst,ok,error = cv2.calcOpticalFlowPyrLK(old,new,points,None,**options)
        if dst is None:
            return
        back,valid,_ = cv2.calcOpticalFlowPyrLK(new,old,dst,None,**options)
        if back is None:
            return
        keep = ((ok[:,0]==1)&(valid[:,0]==1)&(error[:,0]<28.)
                &(np.linalg.norm(points-back,axis=2)[:,0]<.9))
        if keep.sum()<5:
            return
        step = (dst-points)[keep,0]
        delta = np.median(step,axis=0)
        inliers = np.linalg.norm(step-delta,axis=1)<2.
        centre = c+delta
        if (np.linalg.norm(delta)>.12*h[t] or np.linalg.norm(centre-path[t])>.23*h[t]
                or inliers.sum()<max(5,.25*len(points))):
            return
        centres.append(centre)
        counts.append(int(inliers.sum()))
    if np.median(counts)>=8:
        return np.stack(centres),min(counts)


def _cycle(images, route, pose, fps, kind):
    """Use the actor's own compatible gait and independently check torso appearance."""
    import cv2
    edge,path,h,mid,good = route
    rot = pose['world_rotations']
    ids = pose['indices']
    first = ids[0]
    tail = len(images)-1-ids[-1]
    window = max(5,int(.23*fps))
    starts = np.arange(window,len(rot)-max(int(.6*fps),tail))
    if not len(starts) or rot.shape[1:]!=(24,3,3):
        return
    samples = []
    for t,image in enumerate(images):
        centre = mid[t] if good[t] else path[t]+mid[edge]-path[edge]
        if h[t]<10. or not np.isfinite(centre).all():
            return
        patch = cv2.getRectSubPix(image,(int(.78*h[t]),int(.74*h[t])),tuple(np.float32(centre+[0.,.04*h[t]])))
        samples.append(cv2.resize(patch,(18,18),interpolation=cv2.INTER_AREA))
    features = np.stack(samples).astype(float).reshape(len(images),-1)
    features -= features.mean(1)[:,None]
    features /= np.maximum(np.linalg.norm(features,axis=1),1.)[:,None]
    use = first+starts[:,None]+np.arange(tail)
    similarity = (features[-tail:][None]*features[use]).sum(-1).mean(1)
    past = rot[starts[:,None]-np.arange(1,window+1)]
    delta = np.sum(past*rot[-1:-window-1:-1][None],axis=(3,4))
    angles = np.rad2deg(np.arccos(np.clip((delta-1.)*.5,-1.,1.)))
    def error(index):
        return (angles[:,:,index].mean((1,2))+.25*angles[:,0,index].mean(1)
                +.1*angles[:,0,index].max(1))
    legs = error([0,1,2,4,5,7,8])
    torso = error([3,6,9,16,17,18,19])
    # Avoid transferring a narrow crossover to the block's solid lower legs.
    try:
        from . import base_bodies
        from .previs_deck_contact import _positions
    except ImportError:
        import base_bodies
        from previs_deck_contact import _positions
    base = base_bodies.data()
    body = 0 if kind=='BASE_1' else 1
    rest = base['joints'][body]@base_bodies.MODEL_TO_BODY
    joints = _positions(rot,np.zeros((len(rot),3)),rest)
    clear = np.linalg.norm(joints[:,[4,7]]-joints[:,[5,8]],axis=2).min(1)
    gap = clear[starts[:,None]+np.arange(tail)].min(1)
    legs[gap<.09*np.ptp(base['vertices'][body,:,2])] = np.inf
    lo,hi = np.argmin(legs),np.argmin(torso-100.*similarity)
    if legs[lo]>25. or torso[hi]>49. or similarity[hi]<(.30 if tail<=.4*fps else .52):
        return
    return int(starts[lo]),int(starts[hi]),float(similarity[hi])


def _extend(actor,shot,output,pose,route,tracking,cycle,fps):
    from scipy.spatial.transform import Rotation
    try:
        from .previs_crop_continuity import write_extension
    except ImportError:
        from previs_crop_continuity import write_extension
    edge,path,h,mid,good = route
    xy,points = tracking
    lower,upper,similarity = cycle
    idx = pose['indices']
    rows = np.arange(edge,len(h))
    bounds = np.c_[xy-h[rows,None]*[.24,.22],xy+h[rows,None]*[.24,1.1]]
    count = len(h)-1-idx[-1]
    fraction = np.minimum(1., np.arange(1,count+1)/(.32*fps))
    fraction = (fraction*fraction*(3.-2.*fraction))[:,None,None]
    rotations = {}
    for key in ('world_rotations','block_rotations'):
        if key not in pose:
            continue
        series = pose[key]
        addition = series[upper:upper+count].copy()
        legs = [0,1,2,4,5,7,8,10,11]
        addition[:,legs] = series[lower:lower+count,legs]
        relative = addition@series[-1].transpose(0,2,1)
        log = Rotation.from_matrix(relative.reshape(-1,3,3)).as_rotvec().reshape(count,-1,3)
        motions = Rotation.from_rotvec((fraction*log).reshape(-1,3)).as_matrix().reshape(addition.shape)
        blended = motions@series[-1]
        step = np.diff(np.concatenate((series[-1:],blended)),axis=0)
        if not np.isfinite(step).all() or np.max(np.linalg.norm(step,axis=(2,3)))>1.18:
            return
        rotations[key] = np.concatenate((series,blended.astype(series.dtype)))
    candidate = dict(actor)
    candidate.pop('presence',None)
    write_extension(candidate,shot,output,[(rows,xy,bounds.tolist())],
                    [int(idx[0]),int(idx[-1])+1],'formation_tail')
    if 'presence' not in candidate:
        return
    with np.load(candidate['data'],allow_pickle=False) as archive:
        values = dict(archive)
    np.savez_compressed(candidate['data'],**dict(values,**rotations))
    candidate['presence']['formation_tail'].update(min_inliers=points,patch_match=similarity,
            step_reference=int(idx[lower]),torso_reference=int(idx[upper]))
    actor.update(data=candidate['data'],presence=candidate['presence'])


def recover(shot, folder, data, output, cancel):
    n,fps = shot['end']-shot['first'],data['fps']
    if (not 6<=len(shot['actors'])<=18 or not 3*fps<=n<=600 or n*data['width']*data['height']>160_000_000
            or data.get('motion_profile')!='SIMPLIFIED' or data.get('block_model')!='REFERENCE'
            or data.get('people_focus')!='ALL' or any(data.get('cast_signature') or ())
            or shot.get('contact_groups') or shot.get('held_props') or shot.get('detail_view')):
        return
    try:
        from .storage import read_json
    except ImportError:
        from storage import read_json
    import cv2
    settings = read_json(Path(folder)/'people.json',{}) or {}
    if any(settings.get(k)!=data[k] for k in ('width','height','fps')) or settings.get('frames')!=n:
        return
    tracks = {str(t['id']):t for t in settings.get('tracks',())}
    try:
        paths = _paths(shot,tracks,np.array([data['width'],data['height']]),fps)
        if not paths:
            return
        cap = cv2.VideoCapture(str(Path(folder)/'input.mp4'),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
        images = []
        try:
            for _ in range(n):
                cancel()
                ok,image = cap.read()
                if not ok or image.shape[:2]!=(data['height'],data['width']):
                    return
                gray = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
                images.append(gray)
        finally:
            cap.release()
        for actor in shot['actors']:
            ids = actor.get('source_person_ids',())
            if (len(ids)!=1 or str(ids[0]) not in paths or actor.get('presence')
                    or actor.get('raw_segments') or actor.get('support') or actor.get('schematic')
                    or not actor.get('raw') or actor.get('kind') not in ('BASE_1','BASE_2')
                    or any(a is not actor and (a['id']==actor['id'] or ids[0] in a.get('source_person_ids',())
                           or Path(a['data']).name==Path(actor['data']).name) for a in shot['actors'])):
                continue
            route = paths[str(ids[0])]
            with np.load(actor['data'],allow_pickle=False) as archive:
                pose = dict(archive)
            ix = pose['indices']
            if (len(ix)<2*fps or not np.all(np.diff(ix)==1) or not route[0]<=ix[-1]<=route[0]+1
                    or ix[-1]>=n-1):
                continue
            tracked = _follow(images,route,cancel)
            if tracked is None:
                continue
            cycle = _cycle(images,route,pose,fps,actor['kind'])
            if cycle:
                _extend(actor,shot,output,pose,route,tracked,cycle,fps)
    except InterruptedError:
        raise
    except (KeyError,ValueError,IndexError,TypeError,OSError,AttributeError,np.linalg.LinAlgError,cv2.error):
        return
