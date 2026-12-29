"""Confirm open, upright palms in a portrait. Drive the existing block forearm only."""
from pathlib import Path
import numpy as np


def _select(body, height, fps):
    if len(body)<max(9,.58*fps) or np.mean((body[:,11:,2]>.51).any(1))>.10:
        return
    span=np.linalg.norm(body[:,3,:2]-body[:,4,:2],axis=1)
    close=(body[:,:5,2].min(1)>.47)&(span>.19*height)&(span<.55*height)
    options=[]
    for joint in (9,10):
        wrist,elbow=body[:,joint],body[:,joint-2]
        valid=close&(wrist[:,2]>.55)&(elbow[:,2]>.47)&(body[:,19-joint,2]<.45)
        valid&=(wrist[:,1]>.56*height)&(wrist[:,1]<1.02*height)
        valid&=(wrist[:,1]-body[:,0,1]>.09*height)&(np.abs(wrist[:,0]-body[:,0,0])<1.45*span)
        if valid.mean()>.70:
            options.append((joint,valid))
    if len(options)==1:return options[0]


def _confirmed(rows,n,height,fps):
    targets={}
    for r in rows:
        f=int(r['frame'])
        pts=np.asarray(r['landmarks'],float)
        if not 0<=f<n or pts.shape!=(21,2) or not np.isfinite(pts).all():continue
        tips=pts[[8,12,16,20]]
        bases=pts[[5,9,13,17]]
        # Exclude fists, grips and glancing horizontal passes.
        if (np.mean(tips[:,1]<bases[:,1]-.045*height)<.75 or
                np.ptp(tips[:,0])<.07*height or pts[0,1]-np.median(tips[:,1])<.17*height):
            continue
        targets[f]=.73*np.median(tips,axis=0)+.27*pts[0]
    times=np.array(sorted(targets))
    if (len(times)<max(5,.16*n) or times[0]>.15*n or times[-1]<.85*(n-1)
            or np.diff(times).max()>max(4,.26*fps)):
        return
    points=np.array([targets[f] for f in times])
    if np.max(np.linalg.norm(np.diff(points,axis=0),axis=1)/np.diff(times))>.09*height:
        return
    return np.column_stack([np.interp(np.arange(n),times,v) for v in points.T])


def collect(data,folder,cancel,retake=None):
    if data.get('block_model')!='REFERENCE' or data.get('motion_profile')!='SIMPLIFIED' or any(data.get('cast_signature',())):
        return
    if __package__:
        from . import previs_frame_continuity as cf,previs_hand_observations as hands
    else:
        import previs_frame_continuity as cf,previs_hand_observations as hands
    fps,h=data['fps'],data['height']
    for shot in data['shots']:
        if retake and str(shot['id'])!=str(retake):continue
        shot.pop('upright_palm',None)
        actors=shot.get('actors') or []
        if (len(actors)!=1 or not shot.get('camera') or actors[0].get('schematic')
                or any(shot.get(k) for k in ('hand_detail','footwear_detail','vehicle_view','held_props','contact_groups'))):
            continue
        n=shot['end']-shot['first']
        source=Path(shot['camera']).parent.parent
        if not (source/'input.mp4').is_file():continue
        try:rows=cf._observations(source,actors,n,fps)
        except (OSError,ValueError,KeyError,IndexError,TypeError):continue
        if not rows or not np.array_equal(rows[0]['ids'],np.arange(n)):continue
        body=rows[0]['body']
        found=_select(body,h,fps)
        if found is None:continue
        joint,valid=found
        guide=[dict(frame=int(i),id=str(actors[0]['source_person_ids'][0]),box=rows[0]['boxes'][i].tolist(),
                    palm_pose=body[i].tolist(),palm_joint=joint) for i in np.flatnonzero(valid)[::max(1,min(3,round(fps/10)))]]
        try:
            measurements=hands.measure(source/'input.mp4',guide,Path(folder)/'upright'/source.name,cancel)
        except OSError:
            continue
        targets=_confirmed(measurements,n,h,fps)
        if targets is not None:
            shot['upright_palm']=dict(joint=joint,xy=targets.round(2).tolist(),measurements=len(measurements))


def _apply(scene,cam,rig,shot,data):
    from . import previs_acro_support as ac
    from .previs_tiered_portraits import _root,_smooth
    from .previs_finish_ground import _GroundActionTrials
    info=shot['upright_palm']
    side='left_' if info['joint']==9 else 'right_'
    names=(side+'upper_arm',side+'forearm')
    if any(rig.pose.bones[k].constraints for k in names):return False
    geometry=ac._geometry(rig)
    if not geometry:return False
    body,_=geometry
    body.shoulder_fk=False
    frames=range(shot['first']+1,shot['end']+1)
    w,h=data['width'],data['height']
    target=np.column_stack([_smooth(v,data['fps']) for v in np.array(info['xy']).T])
    if len(frames)!=len(target):return False
    poses=[]
    for i,f in enumerate(frames):
        scene.frame_set(f)
        if rig.hide_render:return False
        start=np.array(rig.matrix_world@rig.pose.bones[names[0]].head)
        mat=np.asarray(cam.matrix_world)
        lens=w*cam.data.lens/cam.data.sensor_width
        z=(mat[:3,3]-start)@mat[:3,2]
        if z<.68:return False
        goal=_root(mat,target[i],z-.39,lens,w,h)
        if np.linalg.norm(goal-start)>.61:return False
        sign=1 if side=='left_' else -1
        bend=start-.37*mat[:3,1]+.11*mat[:3,0]*sign
        body.place(start-(body.rest[names[0]]-body.pivot),np.eye(3))
        body.limb(side,False,goal,bend)
        poses.append((None,{k:body.parts[k] for k in names}))
    with _GroundActionTrials(scene,rig,list(rig.pose.bones)) as trial:
        action=trial.copy(trial.original)
        trial.bind(action)
        if not ac._bind(scene,rig,poses,frames,move_root=False):
            return False
        trial.commit(action)
    return True


def install(scene,data,retake=None):
    from .previs_acceptance import current_cast
    from .previs_prop_scene import _locked
    done=[]
    previous,sub=scene.frame_current,scene.frame_subframe
    try:
        for cam,rig,shot,actor in current_cast(scene,data):
            if not shot.get('upright_palm') or retake and str(shot['id'])!=str(retake):continue
            if (len(shot['actors'])!=1 or shot.get('held_props') or shot.get('grasp_segments')
                    or _locked(rig) or rig.parent or rig.constraints or not rig.animation_data
                    or not rig.animation_data.action or rig.get('octap_block_preset')!='REFERENCE'
                    or rig.get('octap_custom_character') or rig.get('octap_previs_actor_segments')):
                continue
            if _apply(scene,cam,rig,shot,data):
                done.append(shot['id'])
    finally:
        scene.frame_set(previous,subframe=sub)
    return done
