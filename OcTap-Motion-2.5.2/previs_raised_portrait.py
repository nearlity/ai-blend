"""Protect low-angle seated portraits when a raised knee occludes the near arm."""
from pathlib import Path
import numpy as np


def _witness(b,w,h,fps):
    n=len(b)
    if n<.64*fps or np.mean((b[:,15:17,2]>.52).any(1))>.08:
        return
    ears=b[:,3:5]
    center=ears[:,:,:2].mean(1)
    span=np.linalg.norm(ears[:,0,:2]-ears[:,1,:2],axis=1)
    stable=((ears[:,:,2].min(1)>.48)&(span>.205*h)&(span<.52*h)
            &(center[:,1]>.1*h)&(center[:,1]<.54*h)&(b[:,5:7,2].min(1)>.42))
    if stable.mean()<.72 or np.ptp(np.percentile(span[stable],[15,85]))>.17*h:
        return
    for k in (0,1):
        sign=1 if k==0 else -1
        knee=b[:,k+13]
        arm=b[:,10-k]
        onside=(knee[:,0]-center[:,0])*sign
        outside=(arm[:,0]-center[:,0])*sign
        lifted=stable&(knee[:,2]>.55)&(arm[:,2]>.55)&(onside>.12*h)&(onside<.62*h)&(outside<-.15*h)
        lifted&=(knee[:,1]<b[:,k+5,1]+.23*h)&(knee[:,1]>center[:,1]+.14*h)&(arm[:,1]>.58*h)
        lifted&=(b[:,5+k,1]-b[:,6-k,1]>.05*h)&(np.abs(arm[:,0]-.5*w)>.33*w)
        if lifted.mean()<.51:
            continue
        valid=np.flatnonzero(lifted)
        if np.ptp(np.percentile(knee[valid,1],[10,90]))>.18*h:
            continue
        return k,stable,lifted


def evidence(shot,data):
    if (len(shot.get('actors',()))!=1 or data.get('block_model')!='REFERENCE'
            or any(data.get('cast_signature',())) or data.get('motion_profile')!='SIMPLIFIED'
            or shot.get('held_props') or shot.get('vehicle_view') or shot.get('grasp_segments')
            or shot.get('contact_groups') or shot.get('floor_motion') or shot.get('partial_report')
            or not shot.get('camera')):
        return
    a=shot['actors'][0]
    if (len(a.get('source_person_ids',()))!=1 or
        any(a.get(k) for k in ('schematic','continuity_subject','support','complete_partial','role_type','presence'))):
        return
    from . import previs_frame_continuity
    n=shot['end']-shot['first']
    fps=data['fps']
    try:
        rows=previs_frame_continuity._observations(Path(shot['camera']).parent.parent,[a],n,fps)
    except (KeyError,ValueError,TypeError,IndexError,OSError):
        return
    if not rows or not np.array_equal(rows[0]['ids'],np.arange(n)):
        return
    b=rows[0]['body']
    hit=_witness(b,data['width'],data['height'],fps)
    if hit is not None:
        return b,hit


def _series(x,usable,fps):
    from .previs_tiered_portraits import _smooth
    ids=np.flatnonzero(usable)
    return np.column_stack([_smooth(np.interp(np.arange(len(x)),ids,c[ids]),fps) for c in x.T])


def _solve(scene,rig,cam,data,frames,measurement):
    from .previs_tiered_portraits import _root
    from . import previs_acro_support as ac
    from .previs_finish_ground import _GroundActionTrials
    geometry=ac._geometry(rig)
    if not geometry:
        return False
    body,_=geometry
    b,(k,reliable,lifted)=measurement
    fps,w,h=data['fps'],data['width'],data['height']
    center=_series(b[:,3:5,:2].mean(1),reliable,fps)
    ear=_series(b[:,3,:2]-b[:,4,:2],reliable,fps)
    shoulder=_series(b[:,5,:2]-b[:,6,:2],reliable,fps)
    knee=_series(b[:,13+k,:2],lifted,fps)
    wrist=_series(b[:,10-k,:2],reliable&(b[:,10-k,2]>.54),fps)
    size=float(np.median(np.linalg.norm(ear,axis=1)))
    if size<1:
        return False
    width=np.ptp(body.skin['head'][:,0])
    local_head=(body.skin['head'].max(0)+body.skin['head'].min(0))*.5
    poses=[]
    for i,frame in enumerate(frames):
        scene.frame_set(frame)
        if rig.hide_render:
            return False
        mat=np.asarray(cam.matrix_world)
        f=w*cam.data.lens/cam.data.sensor_width
        depth=f*width/(size*1.08)
        right=ac._unit(mat[:3,0]*[1.,1.,0.])
        deep=np.cross([0.,0.,1.],right)
        up=np.array([0.,0.,1.])
        roll=np.clip(np.arctan2(-shoulder[i,1],abs(shoulder[i,0])),-.36,.36)
        lateral=np.cos(roll)*right+np.sin(roll)*up
        vertical=np.cos(roll)*up-np.sin(roll)*right
        lean=.40
        basis=np.stack([lateral,deep*np.cos(lean)+vertical*np.sin(lean),
                        vertical*np.cos(lean)-deep*np.sin(lean)],axis=1)
        headbone=rig.pose.bones['head']
        head=np.array((rig.matrix_world@headbone.matrix@headbone.bone.matrix_local.inverted()).to_3x3())
        point=_root(mat,center[i],depth,f,w,h)
        pivot=point-basis@(body.rest['head']-body.pivot)-head@(local_head-body.rest['head'])
        body.place(pivot,basis)
        body.parts['head']=head
        for j,(side,sign) in enumerate((('left_',1.),('right_',-1.))):
            hip=body.point(side+'thigh')
            foot=hip-.37*deep-.62*up+sign*.08*right
            bend=hip-.4*deep
            if j==k:
                pole=_root(mat,knee[i],depth-.19,f,w,h)-hip
                raised=ac._unit(pole+sign*.055*right)*np.linalg.norm(body.rest[side+'shin']-body.rest[side+'thigh'])
                bend=hip+raised
                foot=bend-.43*up+.09*deep
            body.limb(side,True,foot,bend)
            start=body.point(side+'upper_arm')
            if j==k:
                target=start+.33*sign*lateral-.33*deep-.19*up
                bend=start+.42*sign*lateral-.15*up-.11*deep
            else:
                target=_root(mat,wrist[i],depth-.25,f,w,h)
                bend=start+.30*sign*lateral-.27*up
            body.limb(side,False,target,bend)
        poses.append(body.result())
    with _GroundActionTrials(scene,rig,list(rig.pose.bones)) as trial:
        action=trial.copy(trial.original)
        trial.bind(action)
        if not ac._bind(scene,rig,poses,frames,group='屈膝近景'):
            return False
        trial.commit(action)
    return True


def install(scene,data,retake=None):
    from .previs_acceptance import current_cast
    from .previs_prop_scene import _locked
    previous,sub=scene.frame_current,scene.frame_subframe
    done=[]
    try:
        for cam,rig,shot,actor in current_cast(scene,data):
            if len(shot.get('actors',()))!=1 or retake and str(shot['id'])!=str(retake):
                continue
            if (_locked(rig) or rig.parent or rig.constraints or not rig.animation_data or not rig.animation_data.action
                   or rig.get('octap_block_preset')!='REFERENCE' or rig.get('octap_custom_character')
                   or rig.get('octap_previs_actor_segments')):
                continue
            found=evidence(shot,data)
            if found is None:
                continue
            frames=range(shot['first']+1,shot['end']+1)
            if _solve(scene,rig,cam,data,frames,found):
                done.append(shot['id'])
    finally:
        scene.frame_set(previous,subframe=sub)
    return done
