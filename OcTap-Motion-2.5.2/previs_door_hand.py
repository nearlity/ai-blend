"""Bounded reach correction for a single observed hand on an animated leaf."""
import numpy as np

from .previs_deck_contact import _positions, _rotate, _smooth


def fit(rotations,roots,rest,frames,contact,fps,block_tip=None):
    if not contact or contact.get('hand') not in {'LEFT','RIGHT'}:
        return rotations
    targets=np.array(contact.get('targets',[]),dtype=float)
    if (targets.ndim!=2 or targets.shape[1]!=4 or not 4<=len(targets)<=120 or
            not np.isfinite(targets).all() or np.any(np.diff(targets[:,0])!=1)):
        return rotations
    frame_ids=np.rint(frames).astype(int)
    active=np.flatnonzero((frame_ids>=targets[0,0])&(frame_ids<=targets[-1,0]))
    if len(active)<4:
        return rotations
    slots=np.searchsorted(targets[:,0],frame_ids[active])
    target=targets[slots,1:]
    shoulder,elbow,wrist,palm=(17,19,21,23) if contact['hand']=='RIGHT' else (16,18,20,22)
    source=_positions(rotations[active],roots[active],rest)
    if block_tip is None:
        tip=source[:,palm]
    else:
        handles=np.asarray(contact.get('handle_points',[]),dtype=float)
        if handles.shape==(len(targets),3) and np.isfinite(handles).all():
            target=.15*target+.85*handles[slots]
        face=np.reshape(block_tip,(-1,3))
        center=face.mean(0)
        aim=target-(source[:,elbow]+rotations[active,elbow]@(center-rest[elbow]))
        local=np.einsum('tji,tj->ti',rotations[active,elbow],aim/np.maximum(.001,np.linalg.norm(aim,axis=1))[:,None])
        # Use one consistent point on the end face. The nearest edge can
        # grasp the handle while its centre is still outside arm's reach.
        score=(face-center)@np.median(local,axis=0)
        weights=np.exp((score-score.max())/.010)
        pivot=(weights@face)/weights.sum()
        tip=source[:,elbow]+rotations[active,elbow]@(pivot-rest[elbow])
    offsets=target-tip
    rays=np.asarray(contact.get('wrist_rays',[]),dtype=float)
    if rays.shape==(len(targets),6) and np.isfinite(rays).all():
        rays=rays[np.searchsorted(targets[:,0],frame_ids[active])]
        origin,direction=rays[:,:3],rays[:,3:]
        wrist_offset=origin+np.sum((source[:,wrist]-origin)*direction,axis=1)[:,None]*direction-source[:,wrist]
        toward=np.sum(offsets*direction,axis=1)[:,None]*direction
        # Let the visible wrist guide screen placement. The door contributes
        # the depth a single video keypoint cannot determine.
        wrist_weight=.78 if block_tip is None else .22
        offsets=toward+wrist_weight*wrist_offset+(1-wrist_weight)*(offsets-toward)
    # A remote prop or an edited replacement character must not pull the arm
    # across the body. Stop at a modest reach, preserving its original bend.
    lengths=np.linalg.norm(offsets,axis=1)
    limit=.21 if block_tip is None else .27
    offsets*=np.minimum(1.,limit/np.maximum(lengths,.00001))[:,None]
    radius=max(1,min(3,round(fps*.06)))
    for axis in range(3):
        offsets[:,axis]=_smooth(offsets[:,axis],radius)
    ramp=max(2,round(.14*fps))
    n=np.arange(len(active))
    weight=np.clip(np.minimum(n+.5,len(active)-.5-n)/ramp,0.,1.)
    weight=weight*weight*(3-2*weight)
    out=rotations.copy()
    for i,f in enumerate(active):
        if lengths[i]>.50 or lengths[i]<.008:
            continue
        sh,el,wr=source[i,[shoulder,elbow,wrist]]
        if block_tip is not None:
            wr=tip[i]
        a,b=el-sh,wr-el;la,lb=np.linalg.norm(a),np.linalg.norm(b)
        goal=wr+weight[i]*offsets[i]
        line=goal-sh; distance=np.linalg.norm(line)
        if min(distance,la,lb)<.001:
            continue
        line/=distance
        distance=float(np.clip(distance,abs(la-lb)+.001,la+lb-.001))
        bend=a-line*(a@line)
        if np.linalg.norm(bend)<.001:
            continue
        bend/=np.linalg.norm(bend)
        along=(la*la-lb*lb+distance*distance)/(2*distance)
        desired=line*along+bend*np.sqrt(max(0.,la*la-along*along))
        u=_rotate(a,desired,np.radians(22. if block_tip is None else 40.)*weight[i])
        lower=_rotate(b,line*distance-u@a,np.radians(30. if block_tip is None else 38.)*weight[i])
        out[f,shoulder]=u@rotations[f,shoulder]
        out[f,elbow]=lower@rotations[f,elbow]
    return out


def rigid_hand_end(rest,hand,preset='CLASSIC'):
    """End face of the actual block forearm, which has no hand mesh."""
    from pathlib import Path
    from .base_bodies import MODEL_TO_BODY
    elbow,wrist=(19,21) if hand=='RIGHT' else (18,20)
    from .previs_characters import block_path
    with np.load(block_path(preset),allow_pickle=False) as block:
        joints=block['joints']@MODEL_TO_BODY
        v=block['vertices'][block['weights'][:,elbow]>.9]@MODEL_TO_BODY
    axis=joints[wrist]-joints[elbow]
    tip=v[np.argsort((v-joints[elbow])@axis)[-4:]]
    scale=np.linalg.norm(rest[wrist]-rest[elbow])/np.linalg.norm(axis)
    return rest[elbow]+scale*(tip-joints[elbow])


def adapt(rig,rotations,roots,frames,contact,fps):
    if not contact or not contact.get('targets'):
        return rotations
    from .base_bodies import MODEL_TO_BODY, NAMES
    rest=np.array([rig.data.bones[name].head_local[:] for name in NAMES])@MODEL_TO_BODY
    tip=rigid_hand_end(rest,contact['hand'],rig.get('octap_block_preset','CLASSIC')) if rig.get('octap_previs_character_family')=='BLOCK' else None
    return fit(rotations,roots,rest,frames,contact,fps,tip)

