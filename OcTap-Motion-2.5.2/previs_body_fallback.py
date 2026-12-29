"""Bake shot-local, explicitly planar motion for observed people whose 3D run failed."""
import hashlib
import json
import os
from pathlib import Path
import shutil

import numpy as np

try:
    from . import previs_geometry as geo, previs_partial_pose, previs_standard_observe
    from .storage import atomic_json, file_hash
except ImportError:
    import previs_geometry as geo, previs_partial_pose, previs_standard_observe
    from storage import atomic_json, file_hash


def _spans(mask):
    return np.flatnonzero(np.diff(np.r_[False,mask,False].astype(int))).reshape(-1,2)


def _observations(folder, out, jobs, count, fps, cancel):
    # An unselected extra must not trigger a second inference pass. The
    # normal observer takes a shot folder, so supply a view of just the runs
    # needed here and reuse the exact source bytes.
    tracks = {}
    for person,run_index,run in jobs:
        tracks.setdefault(person,[]).append(run)
    manifest = {'tracks':[{'id':p,'runs':runs} for p,runs in tracks.items()]}
    movie = folder/'input.mp4'
    digest = hashlib.sha256(json.dumps([file_hash(movie),manifest,count,fps],
                                      sort_keys=True).encode()).hexdigest()
    cache = out/('body-2d-'+digest[:20])
    cache.mkdir(exist_ok=True)
    link = cache/'input.mp4'
    if not link.exists():
        try:
            os.link(movie,link)
        except FileExistsError:
            pass
        except OSError:
            shutil.copyfile(movie,link)
    atomic_json(cache/'people.json',manifest)
    data, meta = previs_standard_observe.observe(cache,cache,count,fps,cancel)
    return data,meta,cache/'observations.npz'


def _measured_pose(points, observed, fps, boxes=None, bounds=None):
    kp = np.asarray(points,float).copy()
    weights = np.nan_to_num(kp[:,:,2],nan=0.)
    joints = np.isfinite(kp[:,:,:2]).all(axis=2) & (weights>.40) & observed[:,None]
    # An isolated wrist/elbow overshoot need not make the entire arm swing
    # across the frame. A fast but continuous gesture keeps its observations.
    torso_scale = np.linalg.norm(kp[:,5:7,:2].mean(1)-kp[:,11:13,:2].mean(1),axis=1)
    for j in (7,8,9,10):
        past = kp[1:-1,j,:2]-kp[:-2,j,:2]
        future = kp[2:,j,:2]-kp[1:-1,j,:2]
        threshold = np.maximum(14.,np.nan_to_num(torso_scale[1:-1])*.65*30/fps)
        spike = (joints[:-2,j] & joints[1:-1,j] & joints[2:,j]
                 & (np.linalg.norm(past,axis=1)>threshold) & (np.linalg.norm(future,axis=1)>threshold)
                 & (np.linalg.norm(past+future,axis=1)<.36*threshold))
        joints[np.flatnonzero(spike)+1,j] = False
    kp[~joints] = 0
    shoulders = kp[:,5:7,:2].mean(1)
    hips = kp[:,11:13,:2].mean(1)
    torso = np.linalg.norm(shoulders-hips,axis=1)
    core = [5,6,11,12]
    strong = (observed & joints[:,core].all(1) & (weights[:,core].mean(1)>.53)
              & (joints[:,5:].sum(1)>=6) & (torso>=12))
    if not strong.any():
        return kp,[]
    # Only bridge very brief holes between two measured frames inside a run.
    # No preroll, postroll or cross-person visibility is inferred.
    valid = strong.copy()
    for a,b in _spans(~strong):
        if a>0 and b<len(valid) and b-a<=round(.12*fps):
            valid[a:b] = True
        elif (boxes is not None and bounds is not None and a>0 and b<len(valid)
              and b-a<=round(.55*fps)):
            # A close crop may cut off both shoulders while the same hips,
            # knees and ankle stay measured. Require continuous lower-body
            # evidence and agreement with both sides of the gap.
            sl = slice(a,b)
            height = np.maximum(1.,bounds[sl,1]-bounds[sl,0])
            at_edge = boxes[sl,1] <= bounds[sl,0]+.025*height
            legs = np.maximum(np.minimum(weights[sl,13],weights[sl,15]),
                              np.minimum(weights[sl,14],weights[sl,16]))
            anchored = (observed[sl] & joints[sl,11:13].all(1) & (legs>.60) & at_edge)
            span = np.maximum(24., np.linalg.norm(kp[a-1:b+1,11,:2]-kp[a-1:b+1,12,:2],axis=1))
            steps = np.linalg.norm(np.diff(hips[a-1:b+1],axis=0),axis=1)
            if (anchored.all() and np.median(weights[sl,11:13])>=.55
                    and (steps <= .45*np.maximum(span[:-1],span[1:])*30/fps).all()):
                valid[sl] = True
    return kp,[(int(a),int(b)) for a,b in _spans(valid)
               if strong[a:b].sum()>=max(3,round(.18*fps))]


def _fit(points, matrices, rest, fps):
    key = matrices[len(matrices)//2]
    fitted = previs_partial_pose.fit({'kp':points},key,rest,fps)
    rotations, roots = fitted['rotations'], fitted['roots']
    # The planar solver is allowed to interpolate a hand briefly. Beyond
    # that radius use the parent orientation; a missing elbow or wrist is
    # not a measured screen coordinate (0,0).
    for joint,parent,a,b in [(1,0,11,13),(2,0,12,14),(4,1,13,15),(5,2,14,16),
                             (16,0,5,7),(17,0,6,8),(18,16,7,9),(19,17,8,10)]:
        good = np.flatnonzero((points[:,a,2]>.40)&(points[:,b,2]>.40))
        dist = np.full(len(points),np.inf)
        if len(good):
            t = np.arange(len(points))
            pos = np.searchsorted(good,t)
            dist = np.minimum(abs(t-good[np.maximum(0,pos-1)]),abs(t-good[np.minimum(pos,len(good)-1)]))
        blend = np.clip((dist-.10*fps)/max(1.,.12*fps),0.,1.)
        away = blend>0
        if away.any():
            from scipy.spatial.transform import Rotation
            orig = Rotation.from_matrix(rotations[away,joint])
            turn = Rotation.from_matrix(rotations[away,parent])*orig.inv()
            rotations[away,joint] = (Rotation.from_rotvec(turn.as_rotvec()*blend[away,None])*orig).as_matrix()
    # Keep the measured pixel framing when the existing camera has zoom.
    roots[:,2] *= matrices[:,0,0]/key[0,0]
    return rotations,roots


def recover(folder, out, failures, rows, tracks, identities, aliases, bodies,
            cameras, matrices, fps, existing, selected, cancel):
    folder,out = Path(folder),Path(out)
    report = {'fallback_runs':[],'skipped_runs':[]}
    jobs = []
    completed = {(str(row['person_id']),row['run']) for row in rows}
    seen = set()
    for failure in failures:
        person,run_index = str(failure['person_id']),failure['run']
        key = person,run_index
        if key in seen or key in completed or person not in selected:
            continue
        seen.add(key)
        permitted = failure.get('fallback_allowed')
        if permitted is None:
            text = str(failure.get('message','')).lower()
            # Old workers did not separate GPU-only from system failures.
            permitted = not any(tag in text for tag in ('out of memory','cuda error','permission denied',
                'no space left','no such file','no module named','显存不足','磁盘','权限','缺少模型'))
        if not permitted:
            report['skipped_runs'].append(dict(person_id=person,run=run_index,reason='resource or input failure'))
            continue
        runs = tracks.get(person,{}).get('runs',[])
        if person not in identities or not 0<=run_index<len(runs):
            continue
        jobs.append((person,run_index,runs[run_index]))
    if not jobs:
        return [],report
    cancel()
    try:
        obs,meta,path = _observations(folder,out,jobs,len(cameras),fps,cancel)
    except InterruptedError:
        raise
    except (ImportError,OSError,RuntimeError,ValueError) as exc:
        for p,r,_ in jobs:
            report['skipped_runs'].append(dict(person_id=p,run=r,reason='2D observations unavailable',detail=str(exc)))
        return [],report
    digest = file_hash(path)
    frame = np.rint(np.arange(len(cameras))/fps*30).astype(int)
    occupied = {}
    for a in existing:
        with np.load(a['data'],allow_pickle=False) as pose:
            indices = pose['indices']
        mask = occupied.setdefault(str(a['id']),np.zeros(len(frame),bool))
        # One rig is drawn continuously during its supported range, even
        # when its animation has sparse keys. Do not layer a second rig.
        mask[indices[0]:indices[-1]+1] = True
    actors = []
    for person,run_index,run in jobs:
        cancel()
        identity = str(identities[person])
        kind = (int(identity)-1)%2
        busy = occupied.setdefault(identity,np.zeros(len(frame),bool))
        rel = frame-run['first']
        active = (rel>=0)&(frame<run['end'])&(rel<len(run['boxes']))
        if 'observed' in run:
            active[active] = np.asarray(run['observed'],bool)[rel[active]]
        index = meta['track_ids'].index(person)
        kp,ranges = _measured_pose(obs['kp'][index],active & ~busy,fps,
                                   obs['boxes'][index] if 'boxes' in obs else None, obs.get('bounds'))
        restored = []
        for first,end in ranges:
            # A bridged observation gap must not span an existing 3D rig.
            for lo,hi in _spans(~busy[first:end]):
                ix = np.arange(first+lo,first+hi)
                if len(ix)<max(3,round(.18*fps)):
                    continue
                rotation,root = _fit(kp[ix],matrices[ix],bodies['joints'][kind]@geo.MODEL_TO_BODY,fps)
                turn = cameras[ix,:3,:3]@np.diag([1.,-1.,-1.])
                world = turn[:,None]@rotation
                root = np.einsum('tij,tj->ti',turn,root)+cameras[ix,:3,3]
                pose = out/f'fallback-{int(identity)}-{run_index}-{ix[0]}.npz'
                np.savez_compressed(pose,indices=ix,world_rotations=world,root_positions=root)
                interval = [int(ix[0]),int(ix[-1])+1]
                observed_count = int(np.sum(np.min(kp[ix][:,[5,6,11,12],2],axis=1)>.40))
                actors.append(dict(id=identity,color_id=str(aliases.get(identity,identity)),kind=f'BASE_{kind+1}',
                                   data=str(pose),raw=str(path),raw_sha256=digest,source_person_ids=[person],
                                   body_fallback=True,schematic=True,complete_partial=True,
                                   presence={'visible_range':interval},quality=dict(median_error_px=None,
                                   unobserved_frames=len(ix)-observed_count,mode='observed 2D body; approximate planar depth')))
                restored.append(dict(person_id=person,run=run_index,visible_range=interval,observed_frames=observed_count))
                busy[ix] = True
        report['fallback_runs'].extend(restored)
        if not restored:
            report['skipped_runs'].append(dict(person_id=person,run=run_index,reason='insufficient unobstructed 2D torso evidence'))
    return actors,report
