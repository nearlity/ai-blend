"""Calibrate an inferred pose against the shipped mannequin's own rigid torso."""
from functools import lru_cache

import numpy as np


@lru_cache(maxsize=2)
def _shell(preset):
    from . import base_bodies, previs_characters
    with np.load(previs_characters.block_path(preset), allow_pickle=False) as source:
        indices, skin = previs_characters._block_torso_skin(source['vertices'],source['joints'],source['weights'])
        points = source['vertices'][indices] @ base_bodies.MODEL_TO_BODY * base_bodies.starter_height()
        return points, skin[indices]


def calibrate(rig, rotations, roots, rest):
    from mathutils import Matrix, Vector
    from .previs_deck_contact import _positions
    from .previs_detail_hand import _elbow
    preset = rig.get('octap_block_preset')
    if preset not in ('CLASSIC','REFERENCE') or rig.get('octap_custom_character'):
        return rotations, roots
    shell, weights = _shell(preset)
    chain = [0,3,6,9]
    joints = _positions(rotations, roots, rest)
    # Subtract the translation before measuring strain, including on far-from-origin takes.
    posed = np.zeros((len(roots), len(shell), 3))
    for j in chain:
        posed += (np.einsum('fij,vj->fvi',rotations[:,j],shell-rest[j])
                  +(joints[:,j]-roots)[:,None]) * weights[None,:,j,None]
    centered = shell-shell.mean(0)
    observed = posed-posed.mean(1,keepdims=True)
    u, _, vt = np.linalg.svd(observed.transpose(0,2,1) @ centered)
    u[:,:,-1] *= np.linalg.det(u @ vt)[:,None]
    rigid = u @ vt
    span = np.linalg.norm(np.ptp(shell,axis=0))
    error = np.max(np.linalg.norm(observed-centered@rigid.transpose(0,2,1),axis=2),axis=1)/span
    # A continuous correction near the tolerance avoids a pop on either side of a cut-off.
    strength = np.clip((error-.012)/.035,0.,1.)
    active = np.flatnonzero(strength>0)
    if not len(active):
        return rotations, roots
    result = rotations.copy()
    aligned = roots.copy()
    for i in active:
        goal = Matrix(rigid[i].tolist()).to_quaternion()
        weight = float(strength[i]**2*(3-2*strength[i]))
        for j in chain:
            prior = Matrix(rotations[i,j].tolist()).to_quaternion()
            result[i,j] = prior.slerp(goal,weight).to_matrix()
    shifted = _positions(result[active],roots[active],rest)
    # Preserve the independently measured head in world space. Preserve wrists
    # and ankles to the reachable extent of the original, fixed-length limbs.
    delta = joints[active,15]-shifted[:,15]
    aligned[active] += delta
    shifted += delta[:,None]
    for n,i in enumerate(active):
        for a,b,c in ((16,18,20),(17,19,21),(1,4,7),(2,5,8)):
            start = shifted[n,a]
            if np.linalg.norm(start-joints[i,a]) < 1e-6:
                continue
            mid,end = _elbow(start,joints[i,c],joints[i,b],np.linalg.norm(rest[b]-rest[a]),
                             np.linalg.norm(rest[c]-rest[b]))
            for j,k,direction in ((a,b,mid-start),(b,c,end-mid)):
                original = rotations[i,j] @ (rest[k]-rest[j])
                if min(np.linalg.norm(original),np.linalg.norm(direction)) > 1e-6:
                    turn = Vector(original).rotation_difference(Vector(direction)).to_matrix()
                    result[i,j] = np.asarray(turn) @ rotations[i,j]
    rig['octap_torso_calibrated_frames'] = len(active)
    rig['octap_torso_input_residual'] = float(error.max())
    return result,aligned


def camera_framing(scene,camera,cast,shot,data):
    """Correct a shared framing error only when separate visible faces agree on the correction."""
    from bpy_extras.object_utils import world_to_camera_view
    from mathutils import Vector
    from . import previs_source_joints
    w,h=data['width'],data['height']
    fps=data['fps']
    records=[]
    for created,actor,indices,*_ in cast:
        rig=created['armature']
        ids=actor.get('source_person_ids',[])
        if (len(ids)!=1 or rig.get('octap_block_preset')!='REFERENCE' or rig.get('octap_custom_character')
                or actor.get('schematic') or not rig.get('octap_previs_head_center')):
            continue
        obs=previs_source_joints.observations(shot,actor,[w,h],fps)
        if len(obs)!=shot['end']-shot['first']:continue
        face=obs[:,:5]
        weights=np.clip((face[:,:,2]-.48)/.24,0,1)
        usable=(weights>0).sum(1)>=3
        center=(face[:,:,:2]*weights[:,:,None]).sum(1)/np.maximum(weights.sum(1)[:,None],1e-6)
        usable &= np.all((center>[.035*w,.065*h])&(center<[.965*w,.90*h]),axis=1)
        inside=np.zeros(len(obs),bool)
        inside[indices]=True
        head=rig.pose.bones['head']
        local=head.bone.matrix_local.inverted() @ Vector(rig['octap_previs_head_center'])
        records.append((ids[0],rig,head,local,center,usable&inside))
    if len({r[0] for r in records})<2:return
    step=max(1,round(fps*.09))
    n=shot['end']-shot['first']
    ticks=np.unique(np.r_[np.arange(0,n,step),n-1])
    offsets=np.zeros((len(ticks),2))
    confirmed=np.zeros(len(ticks),bool)
    for i,t in enumerate(ticks):
        present=[r for r in records if r[-1][t]]
        if len({r[0] for r in present})<2:continue
        scene.frame_set(int(shot['first']+1+t))
        delta=[]
        gross=0
        seen=set()
        for ident,rig,head,local,target,_ in present:
            if rig.hide_render or ident in seen:continue
            p=world_to_camera_view(scene,camera,rig.matrix_world @ head.matrix @ local)
            if p.z<=camera.data.clip_start:continue
            seen.add(ident)
            px=np.array([p.x*w,(1-p.y)*h])
            gross+=int(p.y>1. or p.y<0. or p.x<0. or p.x>1.)
            delta.append(target[t]-px)
        if len(delta)<2:continue
        median=np.median(delta,axis=0)
        if np.linalg.norm(median)<.075*h or np.max(np.linalg.norm(delta-median,axis=1))>.28*h:
            continue
        offsets[i]=median*np.array([-1.,1.])/w
        confirmed[i]=gross>=2
    active=np.linalg.norm(offsets,axis=1)>0
    # Bridge a short detector dropout only between comparable, independently
    # supported camera corrections. Interpolating against zero creates a camera bob.
    gaps=np.flatnonzero(np.diff(np.r_[False,~active,False])).reshape(-1,2)
    for first,end in gaps:
        if first==0 or end==len(active) or (end-first)*step>.45*fps:continue
        if np.linalg.norm(offsets[first-1]-offsets[end])>.22*h/w:continue
        offsets[first:end]=np.linspace(offsets[first-1],offsets[end],end-first+2)[1:-1]
        active[first:end]=True
    changes=np.flatnonzero(np.diff(np.r_[False,active,False])).reshape(-1,2)
    for first,end in changes:
        if confirmed[first:end].sum()<max(2,round(.16*fps/step)):offsets[first:end]=0
    if not np.any(offsets):return
    original=np.array([camera.data.shift_x,camera.data.shift_y])
    kernel=np.array([1.,2.,3.,2.,1.])/9
    smoothed=np.column_stack([np.convolve(np.pad(x,(2,2),mode='edge'),kernel,'valid') for x in offsets.T])
    for t,offset in zip(ticks,smoothed):
        camera.data.shift_x,camera.data.shift_y=original+offset
        for channel in ('shift_x','shift_y'):
            camera.data.keyframe_insert(channel,frame=int(shot['first']+1+t))
    from .compat import action_curves
    for curve in action_curves(camera.data.animation_data.action):
        if curve.data_path in ('shift_x','shift_y'):
            for point in curve.keyframe_points:point.interpolation='LINEAR'
    camera['octap_source_framing_samples']=int(np.sum(np.any(offsets,axis=1)))
