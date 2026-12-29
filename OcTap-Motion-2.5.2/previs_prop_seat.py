"""Corroborated, stationary seated portrait in a close two-hand performance."""
import numpy as np


def evidence(data,shot):
    if (data.get('block_model')!='REFERENCE' or data.get('motion_profile')!='SIMPLIFIED'
            or len(shot.get('actors',()))!=1 or shot.get('contact_groups')
            or any(shot.get(k) for k in ('driving','mobile_support','fixed_support','detail_view'))):
        return
    actor=shot['actors'][0]
    if any(actor.get(k) for k in ('seat_event','seated_profile','support','manual','schematic')):
        return
    cast=(shot.get('stage_roles') or {}).get('actors',())
    if (len(cast)!=1 or cast[0].get('support')!='unknown'
            or cast[0].get('evidence',{}).get('feet_ratio',1.)>.04):
        return
    facts=(data.get('scene_continuity') or {}).get('performance_candidates',{}).get('shots',())
    item=next((x for x in facts if str(x.get('shot'))==str(shot['id'])),{})
    seated=('sitting','seated')
    subjects=item.get('subjects') or ()
    if len(subjects)!=1 or subjects[0].get('posture') not in seated:
        return
    votes=[]
    for sample in item.get('temporal_observations') or ():
        people=sample.get('people') or ()
        if len(people)!=1:
            continue
        posture=people[0].get('posture')
        if posture in seated:
            votes.append(sample['frame'])
        elif posture and posture!='unknown':
            return
    if len(set(votes))>=3 and max(votes)-min(votes)>=.56*(shot['end']-shot['first']):
        return votes


def lean(points, projected, rate):
    """The face may look sideways. Ears and shoulders constrain a much smaller trunk lean."""
    from .previs_prop_fit import smooth
    face=points[:,3:5,:2].mean(1)
    upper=points[:,5:7,:2].mean(1)
    size=np.linalg.norm(points[:,3,:2]-points[:,4,:2],axis=1)
    valid=((points[:,3:5,2].min(1)>.25)&(points[:,5:7,2].min(1)>.38)&
           (upper[:,1]-face[:,1]>.28*size)&(size>5))
    ids=np.flatnonzero(valid)
    if len(ids)<max(.42*len(points),rate*.4):
        return None
    side=face[ids,0]-upper[ids,0]
    angle=np.arctan2(side,upper[ids,1]-face[ids,1])
    target=.42*np.clip(angle,-.44,.44)
    current=np.arctan2(projected[ids,0],projected[ids,1])
    correction=np.clip(current-target,-.32,.32)
    if np.median(np.abs(correction))<.07:
        return None
    return smooth(np.interp(np.arange(len(points)),ids,correction),rate*.24)


def install(scene,data,shot,rig,camera,frames,points):
    """Use ordinary FK channels, transfer the spurious body walk to the moving camera."""
    from mathutils import Quaternion, Vector
    from . import previs_stage_scene as stage, previs_stage_support as support
    from . import previs_prop_posture as posture
    votes=evidence(data,shot)
    if (not votes or rig.parent or rig.constraints or camera.get('octap_stage_installed')
            or any(rig.lock_location) or any(camera.lock_location)
            or any(abs(x-1.)>.001 for x in rig.scale)):
        return
    bones=rig.pose.bones
    names=['spine','hips']+[s+'_'+n for s in ('left','right') for n in ('thigh','shin','foot')]
    if any(n not in bones or bones[n].constraints or bones[n].rotation_mode!='QUATERNION'
           or any(bones[n].lock_rotation) for n in names):
        return
    scene.frame_set(frames[len(frames)//2])
    _,floor=stage._ground(scene,str(shot['id']))
    body=next((m for m in rig.children if m.type=='MESH' and m.find_armature()==rig),None)
    if floor is None or body is None:
        return
    spine=bones['spine']
    views=[]
    initial=[]
    for f in frames:
        scene.frame_set(f)
        head=stage._head(rig)
        hip=stage._hip(rig)
        view=camera.matrix_world.to_quaternion()
        views.append(view)
        initial.append([*head,*hip,*rig.delta_location,*camera.delta_location,*(view.inverted()@(head-hip))])
    initial=np.array(initial)
    if not np.isfinite(initial).all() or initial[:,13].min()<.28:
        return
    # With a fixed seat, unobserved pelvic roll must not alternately lift
    # each leg. Counter-rotate the spine to retain the measured performance.
    hip=bones['hips']
    if (spine.parent!=hip or len(posture._curves(rig,hip))!=4
            or len(posture._curves(rig,spine))!=4):
        return
    angles=lean(points,initial[:,12:15],float(data['fps']))
    hips=[]
    rotations=[]
    for i,(f,view) in enumerate(zip(frames,views)):
        scene.frame_set(f)
        angle=0. if angles is None else float(angles[i])
        roll=view@Quaternion((0.,0.,1.),angle)@view.inverted()
        basis=rig.matrix_world.to_quaternion()
        pelvic=hip.matrix.to_quaternion()@hip.bone.matrix_local.to_quaternion().inverted()
        forward=pelvic@Vector((0.,-1.,0.))
        horizontal=Quaternion((0.,0.,1.),float(np.arctan2(forward.x,-forward.y)))
        hips.append(posture._local(hip,basis@horizontal,rig))
        world=basis@spine.matrix.to_quaternion()@spine.bone.matrix_local.to_quaternion().inverted()
        compensate=basis@pelvic@horizontal.inverted()@basis.inverted()
        rotations.append(posture._local(spine,compensate@roll@world,rig))
    posture._record(rig,hip,frames,hips)
    posture._record(rig,spine,frames,rotations)
    adjusted=angles is not None
    stage._seat_pose(scene,rig,dict(first=frames[0],seat_start=frames[0],last=frames[-1]),data['fps'])
    import bpy
    changed=[]
    depths=[]
    for f in frames:
        scene.frame_set(f)
        pivot=stage._hip(rig)
        changed.append([*stage._head(rig),*pivot,support._sole(body,rig)])
        skin=body.evaluated_get(bpy.context.evaluated_depsgraph_get())
        matrix=skin.matrix_world
        local=np.array([(matrix@v.co-pivot)[:] for v in skin.data.vertices])
        above=local[np.linalg.norm(local[:,:2],axis=1)<.20]
        if len(above):
            depths.append(-above[:,2].min())
    changed=np.array(changed)
    # Observe the entire mesh rather than assuming a fixed ankle height.
    x,y=np.median(changed[:,3:5],axis=0)
    height=float(np.max(changed[:,5]-changed[:,6]))
    offset=np.array([x,y,floor+height])-changed[:,3:6]
    support._delta(rig,np.asarray(frames),initial[:,6:9]+offset,.0006)
    support._delta(camera,np.asarray(frames),initial[:,9:12]+offset+changed[:,:3]-initial[:,:3],.00045)
    inset=float(np.clip(max(depths,default=.09),.035,.18))
    top=max(.10,height-inset)
    mat=stage.solid_material('坐凳',(.25,.23,.20,1.))
    stage._new_piece(scene,shot,'坐凳面','stool',(x,y,floor+top-.025),(.40,.40,.05),mat,round_edge=True)
    stage._new_piece(scene,shot,'坐凳支撑','stool_leg',(x,y,floor+(top-.05)*.5),
                     (.10,.10,top-.05),mat,round_edge=True)
    return dict(posture_frames=votes,seat_height=round(top,4),lean=bool(adjusted))
