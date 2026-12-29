"""Retain a free-hand beat, a profile glance and two planted feet while fitting a carried item."""
from __future__ import annotations

import math
import numpy as np


def _series(pose, row, fps, bottom=None):
    # Body coordinates are relative to the measured upper arm. No image scale assumption.
    if __package__:
        from .previs_prop_fit import smooth
    else:
        from previs_prop_fit import smooth
    n = len(pose)
    t = np.arange(n)
    first = row['first']
    if len(row['hands'])!=1:
        return None
    j = int(row['hands'][0]=='left')
    upper, elbow, wrist = (pose[:,k+j] for k in (5,7,9))
    dx = np.abs(pose[:,5,0]-pose[:,6,0])
    shaft = elbow[:,:2]-upper[:,:2]
    size = np.maximum(1., np.linalg.norm(shaft,axis=1))
    fore = (wrist[:,:2]-elbow[:,:2])/size[:,None]
    inside = (2*j-1)*fore[:,0]
    ok = ((np.min(pose[:,[5,6,7+j,9+j],2],axis=1)>.52) & (dx>size*.83) &
          (shaft[:,1]>.68*size) & (fore[:,1]<.65) & (fore[:,1]>-.78) &
          (np.linalg.norm(fore,axis=1)<.91) & (inside>-.24))
    if bottom is not None:
        # A detector can confidently pin an off-screen wrist to the last visible
        # row. Foreshortening there is not evidence of a hand reaching forward.
        # Leave the source motion intact, but keep genuinely transverse gestures.
        cropped = ((bottom-wrist[:,1] <= .12*size) & (fore[:,1] > .10) &
                   (np.abs(fore[:,0]) < fore[:,1]))
        ok &= ~cropped
    if ok.sum()<.35*fps:
        return None
    weight = smooth(ok.astype(float),fps*.114)
    if weight.max()<.75:
        return None
    # Match the observed bend, including the hidden depth component when the palm points at us.
    data = np.column_stack([shaft/size[:,None],fore])
    curve = smooth(np.column_stack([np.interp(t,t[ok],x[ok]) for x in data.T]),fps*.07)
    # Retain zero anchors on both sides of a long absence. Otherwise the pose
    # interpolator bridges the last positive weights across a cropped interval.
    times = sorted(set(range(0,n,max(1,round(fps*.072))))|{n-1})
    active = np.flatnonzero(weight[times]>.001)
    if not len(active):
        return None
    times = times[max(0,active[0]-1):active[-1]+2]
    return dict(side=('left','right')[j], keys=[
        [int(first+i),*np.round(curve[i],4).tolist(),round(float(weight[i]),4)]
        for i in times])


def _floor(pose, row, fps):
    if len(pose)<.46*fps:
        return None
    # Both feet must be observed. A stop is a sustained low travel in the
    # actor's own frame, never just low optical flow or a pair of missing knees.
    h = pose[:,11:13,:2].mean(axis=1)
    shoulder = pose[:,5:7,:2].mean(axis=1)
    ankles = pose[:,15:17,:2]
    size = np.maximum(12.,ankles[:,:,1].mean(axis=1)-shoulder[:,1])
    visible = ((np.min(pose[:,[5,6,11,12,15,16],2],axis=1)>.39) &
               (h[:,1]-shoulder[:,1]>.29*size) & (h[:,1]-shoulder[:,1]<.62*size) &
               (np.abs(ankles[:,0,1]-ankles[:,1,1])<.13*size) &
               (np.abs(shoulder[:,0]-h[:,0])<.18*size))
    hits = np.flatnonzero(visible)
    if len(hits)<.46*fps or hits[-1]<len(pose)-1-.14*fps:
        return None
    hits = np.split(hits,np.flatnonzero(np.diff(hits)>fps*.13)+1)[-1]
    motion = (ankles-h[:,None,:])/size[:,None,None]
    if len(hits)<.46*fps or np.ptp(np.percentile(motion[hits],[5,95],axis=0),axis=0).max()>.135:
        return None
    return dict(start=int(row['first']+hits[0]), last=int(row['first']+hits[-1]),
                measured=len(hits), whole=bool(hits[0]<=.1*fps),
                spread=round(float(np.median(abs(ankles[hits,0,0]-ankles[hits,1,0])/size[hits])),4),
                height=round(float(np.median(size[hits])),2),
                hip_x=round(float(np.median(h[hits,0])),2))


def _profile(pose,row,fps):
    tip,eye,ear = pose[:,0],pose[:,1:3],pose[:,3:5]
    width = np.abs(pose[:,5,0]-pose[:,6,0])
    good = (tip[:,2]>.74)&(eye[:,:,2].min(1)>.55)&(ear[:,:,2].max(1)>.75)
    delta = tip[:,0]-ear[:,:,0].mean(1)
    hit = good & (np.abs(eye[:,0,0]-eye[:,1,0])<.111*width) & (abs(delta)>.18*width)
    indices=np.flatnonzero(hit)
    if len(indices)<max(3,.14*fps):
        return None
    return [[int(i+row['first']),int(np.sign(delta[i]))]for i in indices]


def observe(pose, row, fps, *, bottom=None):
    if len(pose)!=row['last']-row['first']+1:
        return {}
    out = {}
    gesture = _series(pose,row,fps,bottom)
    if gesture:
        out['gesture'] = gesture
    for name, func in (('standing',_floor),('profile',_profile)):
        evidence=func(pose,row,fps)
        if evidence:
            out[name]=evidence
    return out


def _ready(rig,names):
    from .previs_prop_posture import _curves
    return all((b:=rig.pose.bones.get(name)) and not b.constraints and b.rotation_mode=='QUATERNION' and
               len(_curves(rig,b))==4 for name in names)


def _gesture(scene,rig,cam,row,ev):
    from mathutils import Vector
    from .previs_prop_fit import observe
    from .previs_prop_posture import _record
    names=[ev['side']+k for k in ('_upper_arm','_forearm')]
    if not _ready(rig,names) or not ev['keys']:
        return
    arms=[rig.pose.bones[k] for k in names]
    frames=list(range(ev['keys'][0][0],ev['keys'][-1][0]+1))
    data=observe(ev['keys'],frames)
    samples=[[],[]]
    for f,(sx,sy,x,y,w) in zip(frames,data):
        scene.frame_set(f)
        rotation=rig.matrix_world.to_quaternion().inverted() @ cam.matrix_world.to_quaternion()
        front=math.sqrt(max(.05,1.-x*x-y*y))
        vectors=(Vector((sx+(-.25 if ev['side']=='right' else .25),-sy,.25)),Vector((x*1.08,-y+.424,front)))
        parent=arms[0].parent.matrix
        for j,(bone,direction) in enumerate(zip(arms,vectors)):
            change=(bone.tail-bone.head).rotation_difference(rotation@direction)
            goal=(change @ bone.matrix.to_quaternion()).to_matrix().to_4x4()
            goal.translation=bone.head
            local=bone.bone.convert_local_to_pose(goal,bone.bone.matrix_local,invert=True,
                    parent_matrix=parent,parent_matrix_local=bone.parent.bone.matrix_local)
            samples[j].append(bone.rotation_quaternion.slerp(local.to_quaternion(),float(w)))
            parent=goal
    for arm,seq in zip(arms,samples):
        _record(rig,arm,frames,seq)


def _profile_turn(scene,rig,cam,row,ev,fps):
    from mathutils import Quaternion
    from .previs_prop_fit import smooth
    from .previs_prop_posture import _local,_record
    if not _ready(rig,['head']):
        return
    head=rig.pose.bones['head']
    frames=list(range(row['first'],row['last']+1))
    sign=np.zeros(len(frames))
    for f,x in ev:
        sign[f-frames[0]]=x
    sign=smooth(sign,.092*fps)
    target=[]
    for f,k in zip(frames,sign):
        scene.frame_set(f)
        q=head.rotation_quaternion.copy()
        if abs(k)>.001:
            aim=cam.matrix_world.to_quaternion() @ Quaternion((1.,0.,0.),-math.pi/2)
            at=aim.inverted() @ (rig.matrix_world @ head.matrix @ head.bone.matrix_local.inverted()).to_quaternion()
            yaw=at.to_euler('XYZ').z
            if k*yaw>0. and abs(yaw)>1.12:
                world=aim @ Quaternion((0.,0.,1.),math.copysign(1.066,k))
                q=q.slerp(_local(head,world,rig),min(1.,1.15*abs(k)))
        target.append(q)
    _record(rig,head,frames,target)

def _stop(scene,rig,row,ev,fps):
    from mathutils import Quaternion
    from .previs_prop_posture import _local,_record
    names=['hips']+[s+'_'+k for s in ('left','right') for k in ('thigh','shin','foot')]
    if not _ready(rig,names):
        return
    hips=rig.pose.bones['hips']
    lo = row['first'] if ev['whole'] else max(row['first'],ev['start']-round(fps*.68))
    frames=list(range(lo,row['last']+1))
    samples={name:[] for name in names}
    quats=[]
    for f in frames:
        scene.frame_set(f)
        world=(rig.matrix_world @ hips.matrix @ hips.bone.matrix_local.inverted()).to_quaternion()
        a=world.to_euler('XYZ').z
        quats.append(a)
    angle=np.unwrap(quats)
    anchor=np.median(angle[-max(1,round(fps*.48)):])
    if ev['whole']:
        anchor=angle[0]
    for f,a in zip(frames,angle):
        scene.frame_set(f)
        t=1. if ev['whole'] else np.clip((f-lo)/max(1,ev['start']-lo),0.,1.)
        weight=float(t*t*(3.-2.*t))
        yaw = anchor if ev['whole'] else a*.33+anchor*.67
        target=Quaternion((0.,0.,1.),float(yaw))
        samples['hips'].append(hips.rotation_quaternion.slerp(_local(hips,target,rig),weight))
        for name in names[1:]:
            b=rig.pose.bones[name]
            roll=.044 if name.endswith('thigh') and name.startswith('left') else -.044 if name.endswith('thigh') else 0.
            # Small fore-aft separation retains a readable pair of feet in profile.
            goal=Quaternion((1.,0.,0.),roll)
            samples[name].append(b.rotation_quaternion.slerp(goal,weight))
    for k in names:
        _record(rig,rig.pose.bones[k],frames,samples[k])


def install(scene,rig,camera,row,fps):
    ev=row.get('posture',{})
    if ev.get('standing'):
        _stop(scene,rig,row,ev['standing'],fps)
    if ev.get('gesture'):
        _gesture(scene,rig,camera,row,ev['gesture'])
    if ev.get('profile'):
        _profile_turn(scene,rig,camera,row,ev['profile'],fps)
