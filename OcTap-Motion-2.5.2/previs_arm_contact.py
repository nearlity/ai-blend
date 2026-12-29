"""Recognize sustained arm folding in torso coordinates, independent of the person's gait."""
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from .storage import read_json


def activation(points,fps):
    n=len(points)
    shoulder,elbow,wrist,hips=(points[:,s:s+2] for s in (5,7,9,11))
    top=shoulder[:,:,:2].mean(1)
    axis=hips[:,:,:2].mean(1)-top
    span=np.linalg.norm(axis,axis=1).clip(1)
    axis/=span[:,None]
    e,w=elbow[:,:,:2],wrist[:,:,:2]
    level=np.einsum('fsi,fi->fs',w-top[:,None,:],axis)/span[:,None]
    # One hand can cover the other in profile. Its opposing elbow still
    # supplies an independent contact witness and a bounded depth target.
    reach=np.linalg.norm(w-e[:,::-1],axis=2)/span[:,None]
    lift=np.einsum('fsi,fi->fs',e-w,axis)/span[:,None]
    good=((shoulder[:,:,2].min(1)>.45)&(hips[:,:,2].max(1)>.38)
          &(elbow[:,:,2].min(1)>.34)&(wrist[:,:,2].min(1)>.34)
          &(np.maximum(wrist[:,:,2],elbow[:,::-1,2]).min(1)>.46)
          &(reach.max(1)<.41)&(reach.min(1)<.21)&(lift.max(1)>.065)
          &(level.min(1)>.12)&(level.max(1)<.79))
    active=good.copy()
    for a,b in np.flatnonzero(np.diff(np.r_[False,~good,False])).reshape(-1,2):
        if a and b<n and b-a<=round(.23*fps):active[a:b]=True
    for a,b in np.flatnonzero(np.diff(np.r_[False,active,False])).reshape(-1,2):
        if good[a:b].sum()<max(4,round(.30*fps)) or good[a:b].mean()<.43:active[a:b]=False
    radius=max(1,round(.085*fps))
    kernel=np.arange(1,radius+2,dtype=float)
    kernel=np.r_[kernel,kernel[-2::-1]]
    return np.convolve(np.pad(active.astype(float),radius,mode='edge'),kernel/kernel.sum(),'valid')


def contact_weights(shot, actor, indices, fps):
    """Time contact in each observed take. Never carry an arm lock across a track handoff."""
    weights = np.zeros(len(indices))
    ids = set(actor.get('source_person_ids', ()))
    if not ids or len(indices) < max(4, .30 * fps) or actor.get('support') or actor.get('schematic'):
        return weights
    folder = Path(shot['camera']).parent.parent
    people = read_json(folder / 'people.json', {}) or {}
    summary = read_json(folder / 'people-result.json', {}) or {}
    tracks = {track['id']: track for track in people.get('tracks', ()) if track['id'] in ids}
    rate = people.get('fps', 0)
    if rate <= 0:
        return weights
    ticks = np.rint(indices * rate / fps).astype(int)
    # Two source tracks can contribute to the same composed actor. An overlapping
    # time range has ambiguous ownership even if one take looks convincing.
    owners = np.zeros(len(indices), dtype=int)
    for row in summary.get('results', ()):
        track = tracks.get(row.get('person_id'))
        run_id = row.get('run', -1)
        if not track or not (0 <= run_id < len(track['runs'])):
            continue
        run = track['runs'][run_id]
        start, end = max(row['first'], run['first']), min(row['end'], run['end'])
        selected = np.flatnonzero((ticks >= start) & (ticks < end))
        owners[selected] += 1
        if not len(selected) or not row.get('review_data_path'):
            continue
        try:
            with np.load(Path(row['review_data_path']) / 'projection-data.npz', allow_pickle=False) as archive:
                points = archive['keypoints']
            if points.ndim != 3 or points.shape[1:] != (17, 3):
                continue
            selected = selected[ticks[selected] - row['first'] < len(points)]
            samples = points[ticks[selected] - row['first']].copy()
            observed = run.get('observed')
            if observed is not None:
                observed = np.asarray(observed, dtype=bool)
                offsets = ticks[selected] - run['first']
                if len(offsets) and offsets.max() >= len(observed):
                    continue
                samples[~observed[offsets]] = 0
            samples[~np.isfinite(samples).all(axis=2)] = 0
            for block in np.split(np.arange(len(selected)), np.flatnonzero(np.diff(indices[selected]) != 1) + 1):
                if len(block) >= max(4, .30 * fps):
                    weights[selected[block]] = activation(samples[block], fps)
        except (OSError, EOFError, KeyError, ValueError, BadZipFile):
            continue
    weights[owners != 1] = 0
    return weights


def fit(rig,shot,actor,indices,rotations,roots,fps):
    from mathutils import Quaternion,Vector
    from .base_bodies import MODEL_TO_BODY,NAMES
    from .previs_deck_contact import _positions
    from .previs_detail_hand import _elbow
    if rig.get('octap_custom_character') or not len(indices):return rotations
    confidence=contact_weights(shot,actor,indices,fps)
    ids=set(map(str,actor.get('source_person_ids',[])))
    for grasp in shot.get('grasp_segments',[]):
        if str(grasp.get('track')) in ids:
            used=[v['frame'] for v in grasp.get('views',[])]
            if used:confidence[np.isin(indices,used)]=0
    if not np.any(confidence>.5):return rotations
    rest=np.asarray([rig.data.bones[name].head_local[:] for name in NAMES])@MODEL_TO_BODY
    pos=_positions(rotations,roots,rest)
    result=rotations.copy()
    unit=lambda x:x/max(1.e-8,np.linalg.norm(x))
    for i in np.flatnonzero(confidence>.001):
        shoulders=pos[i,16:18]
        width=np.linalg.norm(shoulders[0]-shoulders[1])
        up=unit(pos[i,12]-pos[i,0])
        lateral=unit(shoulders[0]-shoulders[1])
        front=unit(np.cross(up,lateral))
        # Positive model Y is the factory character's front in body space.
        if front@(rotations[i,9]@(np.array([0.,-1.,0.])@MODEL_TO_BODY))<0:front=-front
        for side in (0,1):
            a,b,c,d=[j+side for j in (16,18,20,22)]
            upper=np.linalg.norm(rest[b]-rest[a]);lower=np.linalg.norm(rest[c]-rest[b])
            start=shoulders[side]
            outside=lateral*(1 if side==0 else -1)
            prior=start-up*upper*.88+front*.42*upper+outside*.10*width
            target=shoulders[1-side]-up*(.51+.17*side)*upper+front*(.38+.17*side)*width+outside*.16*width
            mid,tip=_elbow(start,target,prior,upper,lower)
            for j,k,aim in ((a,b,mid-start),(b,c,tip-mid)):
                original=rotations[i,j]@(rest[k]-rest[j])
                turn=Vector(original).rotation_difference(Vector(aim))
                change=np.asarray(Quaternion().slerp(turn,float(confidence[i])).to_matrix())
                result[i,j]=change@rotations[i,j]
            # The native hand follows the same forearm turn without stretching the fingers.
            result[i,[c,d]]=(result[i,b]@rotations[i,b].T)@rotations[i,[c,d]]
    runs=np.flatnonzero(np.diff(np.r_[False,confidence>=.5,False])).reshape(-1,2)
    rig['octap_folded_arm_intervals']=[n for a,b in runs for n in (int(indices[a]),int(indices[b-1])+1)]
    return result
