"""Calibrate a cropped side-on torso independently of a turning head and a supported hand."""
import numpy as np

from .base_bodies import MODEL_TO_BODY, NAMES
from .previs_deck_contact import _positions
from .previs_detail_back import _aim
from .previs_detail_hand import _elbow, _unit


def _profile(shot, actor, indices, points, size, fps):
    people = set(map(str,actor.get('source_person_ids',[])))
    n = len(points)
    if len(people)!=1 or n < fps or actor.get('cropped_walk'):
        return
    for side in (0,1):
        joint = 9+side
        grips = [v['frame'] for g in shot.get('grasp_segments',[])
                 if str(g['track']) in people and g['joint']==joint for v in g['views']]
        grips = np.intersect1d(indices,grips)
        if len(grips)<6 or np.ptp(grips)<.35*n:
            continue
        nose, wrist, shoulder = points[:,0],points[:,joint],points[:,5+side]
        ear = points[:,3:5]
        reliable = (ear[:,:,2].min(1)>.5)&(nose[:,2]>.52)
        contact = (wrist[:,2]>.53)&(shoulder[:,2]>.5)
        if reliable.mean()<.20 or contact.mean()<.55 or (points[:,11:13,2].max(1)>.5).mean()>.22:
            continue
        profile = nose[reliable,0]-ear[reliable,:,0].mean(1)
        towards = np.sign(np.median(profile))
        extension = towards*(wrist[contact,0]-shoulder[contact,0])
        if (np.quantile(towards*profile,.15) < .045*size[0] or np.median(abs(profile)) < .055*size[0]
                or np.quantile(extension,.15)<.24*size[0] or np.median(extension)<.28*size[0]
                or np.ptp(np.quantile(wrist[contact,0],[.1,.9]))>.22*size[0]):
            continue
        return side,towards


def _track(samples, default, fps):
    seen = samples[:,2]>.5
    if seen.sum()<2:
        return default
    ticks = np.arange(len(samples))
    xy = np.column_stack([np.interp(ticks,ticks[seen],s[seen]) for s in samples[:,:2].T])
    radius = max(1,round(.065*fps))
    kernel = np.arange(1,radius+2,dtype=float)
    kernel = np.r_[kernel,kernel[-2::-1]]
    return np.column_stack([np.convolve(np.pad(s,radius,mode='edge'),kernel/kernel.sum(),'valid') for s in xy.T])


def fit(rig,shot,actor,indices,points,rotations,roots,cameras,ks,size,fps,*,measured_profile=None):
    from .previs_closeup_arms import _project
    match = measured_profile or _profile(shot,actor,indices,points,size,fps)
    if match is None:
        return rotations,roots
    side,sign = match
    rest = np.array([rig.data.bones[n].head_local[:] for n in NAMES])@MODEL_TO_BODY
    old = _positions(rotations,roots,rest)
    pixels = _project(old,cameras,ks)
    shoulder = _track(points[:,5+side],pixels[:,16+side],fps)
    elbows = [_track(points[:,7+s],pixels[:,18+s],fps) for s in (0,1)]
    wrists = [_track(points[:,9+s],pixels[:,20+s],fps) for s in (0,1)]
    offsets = [np.linalg.norm(rest[18+s]-rest[16+s])+np.linalg.norm(rest[20+s]-rest[18+s]) for s in (0,1)]
    path = np.linalg.norm(shoulder-elbows[side],axis=1)+np.linalg.norm(elbows[side]-wrists[side],axis=1)
    depth_ratio = .95*offsets[side]/max(1.,np.median(path))
    ear = _track(points[:,3+side],pixels[:,15],fps)
    lean = np.clip(np.median((ear[:,0]-shoulder[:,0])/np.maximum(.12*size[1],shoulder[:,1]-ear[:,1])),-.22,.32)
    result = rotations.copy()
    moved = roots.copy()
    for t,cam in enumerate(cameras):
        right,up,back = cam[:3,:3].T
        forward = sign*right
        lateral = _unit(np.cross(up,forward))
        upright = _unit(up+lean*right)
        body = np.stack((lateral,upright,np.cross(lateral,upright)),axis=1)
        # A single scale across the shot prevents a rolling wrist from moving the seat.
        depth = depth_ratio*ks[t,0,0]
        def ray(xy):
            uv = (xy-ks[t,:2,2])/ks[t,[0,1],[0,1]]
            return right*uv[0]-up*uv[1]-back
        sh = cam[:3,3]+depth*ray(shoulder[t])
        moved[t] = sh-body@(rest[16+side]-rest[0])
        delta = body@rotations[t,0].T
        result[t] = delta@rotations[t]
        result[t,[0,3,6,9,13,14]] = body
        # Keep the observed head turn separate from the steering torso.
        result[t,[12,15]] = rotations[t,[12,15]]
        for s in (0,1):
            arm,el,wr = 16+s,18+s,20+s
            start = moved[t]+body@(rest[arm]-rest[0])
            elbow_ray = ray(elbows[s][t])
            wrist_ray = ray(wrists[s][t])
            reach = offsets[s]
            distance = np.dot(start-cam[:3,3],wrist_ray)/np.dot(wrist_ray,wrist_ray)
            closest = cam[:3,3]+distance*wrist_ray
            # Prefer the shoulder depth when the wrist ray intersects the reach sphere.
            along = np.sqrt(max(0.,(.995*reach)**2-np.sum((start-closest)**2)))/np.linalg.norm(wrist_ray)
            wrist_depth = np.clip((cam[:3,3]-start)@back,distance-along,distance+along)
            goal = cam[:3,3]+wrist_depth*wrist_ray
            prior = cam[:3,3]+wrist_depth*elbow_ray
            elbow,end = _elbow(start,goal,prior,np.linalg.norm(rest[el]-rest[arm]),np.linalg.norm(rest[wr]-rest[el]))
            upper = _aim(body@(rest[el]-rest[arm]),elbow-start)@body
            lower = _aim(upper@(rest[wr]-rest[el]),end-elbow)@upper
            result[t,arm],result[t,el] = upper,lower
            result[t,[wr,22+s]] = lower
    rig['octap_supported_side_profile'] = True
    return result,moved
