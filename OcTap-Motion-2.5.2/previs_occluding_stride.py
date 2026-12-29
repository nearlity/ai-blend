"""Recover a foreground stride and a second subject in a short vertical camera tilt."""
from pathlib import Path
import json
import numpy as np


def _identity(data,i):
    prev,shot,nxt=data['shots'][i-1:i+2]
    n=shot['end']-shot['first']
    if (not .40*data['fps']<=n<=data['fps'] or len(shot.get('actors',()))!=1
            or any(shot.get(k) for k in ('vehicle_view','held_props','edge_reach','contact_groups',
                                          'footwear_detail','hand_detail','partial_report'))):
        return
    def roster(item):
        return {str(a.get('display_color_id') or a.get('color_id') or a['id']) for a in item['actors']
                if not a.get('schematic') and not a.get('presence') and not a.get('support')}
    before,current,after=map(roster,(prev,shot,nxt))
    # A colour must be independently visible on both sides of the insert.
    if len(before)==len(after)==2 and len(current)==1 and current<before and before-current<=after:
        return next(iter(before-current))


def _separation(history,tracks,rate,w,h,frames,fps):
    if len(tracks)!=1 or not 0<rate<=240:
        return
    active={str(k) for k in tracks[0].get('source_ids',[tracks[0]['id']])}
    hits={}
    for i,items in enumerate(history[:int(np.ceil(frames*rate/fps))]):
        if len(items)!=2:
            continue
        a,b=sorted(items,key=lambda r:str(r['id']) not in active)
        if (str(a['id']) not in active or str(b['id']) in active or a.get('confidence',0)<.55
                or b.get('confidence',0)<.36):
            continue
        x,y=np.array([a['box'],b['box']])/np.tile([w,h],2)
        if (x[2]-x[0]>.32 and x[3]-x[1]>.58 and .16<y[2]-y[0]<.47 and y[3]-y[1]>.44
                and min(x[2],y[2])-max(x[0],y[0])>.02):
            hits.setdefault(str(b['id']),{})[round(i*fps/rate)]=(.5*(y[0]+y[2]),b['confidence'])
    if len(hits)!=1:
        return
    seq=next(iter(hits.values()))
    if (len(seq)<max(3,.15*fps) or max(seq)-min(seq)>.80*frames or min(seq)>.55*frames
            or max(v[1] for v in seq.values())<.68):
        return
    mean=np.median([v[0] for v in seq.values()])
    if .12<abs(mean-.5)<.42:
        return 1 if mean>.5 else -1


def _path(depth,index,n):
    samples=[]
    for i,plane in zip(index,depth):
        h,w=plane.shape
        mid=plane[round(.22*h):round(.85*h),round(.12*w):round(.88*w)]
        band=np.sort(mid,axis=0)[:max(1,round(.15*h))].mean(0)
        ids=np.flatnonzero(band<np.percentile(band,14))
        if (len(ids)<4 or not np.isfinite(band).all() or np.min(band)<=0
                or np.percentile(band,5)>.96*np.median(band)):
            continue
        samples.append((i,(np.median(ids)+round(.12*w))/w))
    if len(samples)<4:
        return
    t,x=np.array(samples).T
    if np.ptp(x)<.10 or np.ptp(x)>.48 or t[-1]<n-3:
        return
    return _smooth(np.interp(np.arange(n),t,x))


def _smooth(x):
    return np.convolve(np.pad(x,2,mode='edge'),[.08,.23,.38,.23,.08],'valid')


def _tilt(images,sign):
    import cv2
    track=[0.]
    for a,b in zip(images,images[1:]):
        h,w=a.shape
        mask=np.zeros_like(a)
        mask[int(.14*h):int(.86*h),:int(w*.23)]=255
        if sign<0:
            mask=mask[:,::-1].copy()
        pts=cv2.goodFeaturesToTrack(a,250,.004,5)
        if pts is not None:
            xy=np.rint(pts[:,0]).astype(int)
            pts=pts[mask[xy[:,1],xy[:,0]]>0]
        if pts is None or len(pts)<8:
            return
        nxt,status,err=cv2.calcOpticalFlowPyrLK(a,b,pts,None)
        if nxt is None:
            return
        delta=(nxt-pts)[status[:,0]>0,0]/h
        if len(delta)<7:
            return
        dx,dy=np.median(delta,axis=0)
        if (not np.isfinite([dx,dy]).all() or abs(dx)>.13 or abs(dy)>.28
                or np.median(abs(delta[:,1]-dy))>.04):
            return
        track.append(track[-1]-dy)
    t=np.asarray(track)
    if .54<t[-1]<1.7 and np.min(np.diff(t))>-.05 and np.ptp(t[-3:])<.11:
        # The background can settle back a few pixels in a blurred exposure.
        if np.max(np.maximum.accumulate(t)-t)<.03:
            t=np.maximum.accumulate(t)
        return _smooth(t)


def _landmarks(scans,sign,x,w,h):
    n=len(x)
    obs=np.asarray(scans)
    if obs.ndim!=4 or obs.shape[0]!=n or obs.shape[2:]!=(17,3) or not np.isfinite(obs).all():
        return
    obs=obs/np.array([w,h,1.])
    def track(row,joints,side,threshold):
        q=row[:,joints].reshape(-1,3)
        valid=q[(q[:,2]>threshold)&(side*(q[:,0]-.5)>.095)&(q[:,1]>.13)&(q[:,1]<.93)]
        if len(valid):
            return np.median(valid[:,:2],axis=0)
        return np.array([np.nan,np.nan])
    face=np.array([track(r,[0],sign,.48) for r in obs])
    ankles=np.array([track(r,[15,16],sign,.49) for r in obs])
    ok=np.isfinite(face[:,0])&(abs(face[:,0]-x)>.14)
    anchor=np.isfinite(ankles[:,0])&(ankles[:,1]>.55)
    a,b=np.flatnonzero(ok),np.flatnonzero(anchor)
    if (min(len(a),len(b))<max(4,.22*n) or a[0]>.4*n or a[-1]<.35*n
            or b[-1]!=n-1 or b[0]>.8*n or b[0]<.22*n or np.ptp(ankles[b[-3:],0])>.08):
        return
    # Confirm a wide stance with two distinct support feet, excluding a single ankle flip.
    trace=[]
    for i in b:
        p=obs[i,:,15:17].reshape(-1,3)
        d=sign*(ankles[i,0]-p[:,0])
        possible=p[(p[:,2]>.45)&(d>.16)&(d<.37)&(abs(p[:,1]-ankles[i,1])<.11)]
        if len(possible):
            trace.append(np.median(possible[:,0]))
    if len(trace)<3 or np.ptp(trace[-3:])>.09:
        return
    a=a[:np.flatnonzero(np.diff(np.r_[a,n+n])>2)[0]+1]
    if len(a)<4:
        return
    return dict(face=face[a].tolist(),samples=a.tolist(),ankle=np.median(ankles[b[-3:]],0).tolist(),
                other=float(np.median(trace[-3:])),plant=int(b[0]))


def collect(data,cancel,retake=None):
    if (data.get('block_model')!='REFERENCE' or data.get('motion_profile')!='SIMPLIFIED'
            or data.get('people_focus')!='ALL' or any(data.get('cast_signature',()))):
        return
    for i in range(1,len(data['shots'])-1):
        shot=data['shots'][i]
        if retake and str(retake)!=str(shot['id']):
            continue
        shot.pop('tilt_stride',None)
        owner=_identity(data,i)
        if not owner or not shot.get('camera'):
            continue
        folder=Path(shot['camera']).parent.parent
        fps,w,h=data['fps'],data['width'],data['height']
        n=shot['end']-shot['first']
        try:
            info=json.loads((folder/'people.json').read_bytes())
            hist=json.loads((folder/'people-detections.json').read_bytes())
            side=_separation(hist,info['tracks'],info['fps'],w,h,n,fps)
            if not side:
                continue
            with np.load(shot['camera']) as cam:
                path=cam['camera_to_world']
                if np.max(abs(path-path[0]))>.015:
                    continue
            with np.load(folder/'da3-raw.npz') as depth:
                x=_path(depth['depth'],depth['indices'],n)
            if x is None or side*(x[-1]-x[0])>-.10:
                continue
        except (OSError,ValueError,KeyError,TypeError,IndexError):
            continue
        if __package__:
            from .runtime import runtime_root
        else:
            from runtime import runtime_root
        model=runtime_root()/'models/checkpoints/rtmpose/rtmpose-m.onnx'
        if not model.is_file():
            continue
        import cv2
        cap=cv2.VideoCapture(str(folder/'input.mp4'))
        try:
            if abs(cap.get(cv2.CAP_PROP_FPS)-fps)>.02:
                continue
            images=[]
            for _ in range(n):
                cancel()
                ok,im=cap.read()
                if not ok or im.shape[:2]!=(h,w):
                    break
                images.append(cv2.resize(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),(480,round(480*h/w)),interpolation=cv2.INTER_AREA))
            if len(images)!=n:
                continue
            tilt=_tilt(images,side)
            if tilt is None:
                continue
            cap.set(cv2.CAP_PROP_POS_FRAMES,0)
            try:
                from rtmlib import RTMPose
                pose=RTMPose(str(model),device='cpu')
            except (ImportError,OSError,RuntimeError,ValueError):
                continue
            windows=[[(u-.19)*w,v*h,(u+.19)*w,b*h] for u in np.linspace(.5-.18*side,.5+.27*side,5)
                     for v,b in ((.09,.92),(-.2,1.),(-.74,.9))]
            scans=[]
            for _ in range(n):
                cancel()
                ok,im=cap.read()
                if not ok:
                    break
                try:
                    pt,score=pose(im,bboxes=windows)
                    scans.append(np.concatenate((pt,score[:,:,None]),axis=2))
                except (OSError,IndexError,RuntimeError,ValueError,TypeError,cv2.error):
                    break
            if len(scans)==n:
                plan=_landmarks(scans,side,x,w,h)
                if plan:
                    shot['tilt_stride']=dict(plan,owner=owner,side=side,near=x.tolist(),tilt=tilt.tolist(),
                                             source='overlap, depth, face, ankles and background flow')
        finally:
            cap.release()


def _shape(body,hip,feet,heading,lean,arms,floor):
    from .previs_acro_support import _unit
    up=np.array([0.,0.,1.])
    forward=_unit(heading)
    right=np.cross(up,forward)
    basis=np.column_stack((right,-forward*np.cos(lean)+up*np.sin(lean),
                           up*np.cos(lean)+forward*np.sin(lean)))
    body.place(hip,basis)
    for j,side in enumerate(('left_','right_')):
        sign=(1-2*j)
        start=body.point(side+'thigh')
        target=feet[j].copy()
        # A tilted square shin bears on its lowest corner, not the end centre.
        for _ in range(3):
            body.limb(side,True,target,start+forward*.34+sign*.26*right)
            residual=feet[j][2]+.001-body.shapes[side+'shin'][:,2].min()
            if abs(residual)<.0005:
                break
            target[2]+=residual
        shoulder=body.point(side+'upper_arm')
        body.limb(side,False,shoulder+arms[j],shoulder+.36*sign*right-.26*up)
    # Match the hinge plane to the solved flex, without moving the wrist or ankle.
    from .previs_acro_support import _axes
    front=_unit(np.cross(up,body.rest['right_thigh']-body.rest['left_thigh']))
    for side in ('left_','right_'):
        for a,b,c,flex in [('thigh','shin','foot',-1.),('upper_arm','forearm','hand',1.)]:
            upper,lower,end=[side+part for part in (a,b,c)]
            axis=body.rest[lower]-body.rest[upper]
            along=body.parts[upper]@axis
            distal=body.parts[lower]@(body.rest[end]-body.rest[lower])
            plane=distal-_unit(along)*(distal@_unit(along))
            if np.linalg.norm(plane)>.065:
                body.parts[upper]=_axes(along,_unit(plane)*flex)@_axes(axis,front).T
        body.parts[side+'foot']=body.parts[side+'toe']=np.column_stack((right,-forward,up))
    low=min(body.shapes[k][:,2].min() for k in ('left_shin','right_shin'))
    body.move((floor+.001-low)*up)
    return body.result()


def _solve(camera,plan,width,height,focal,floor,bodies):
    view=np.asarray(camera)
    up=np.array([0.,0.,1.])
    forward=-view[:3,2]
    right=view[:3,0]
    if abs(forward[2])>.025 or abs(right[2])>.025:
        return
    forward=forward.copy();forward[2]=0.
    forward=forward/np.linalg.norm(forward)
    right=np.cross(forward,up)
    base=view[:3,3].copy();base[2]=floor
    sign=plan['side']
    lead,y=plan['ankle']
    width_m=abs(lead-plan['other'])*width
    if width_m<.14*width:return
    depth=float(np.clip(.59*focal/width_m,2.05,2.75))
    near_depth=depth*.39
    # Estimate lens height from near and far soles on the same floor.
    camera_z=np.clip((.97-y)*height/(focal*(1./near_depth-1./depth)),.15,.43)
    end_angle=np.arctan2((y-.5)*height+.036*height,focal)-np.arctan2(camera_z-.07,depth)
    flow=np.array(plan['tilt'])
    pitch=end_angle+(flow[-1]-flow)*height/focal
    left,right_x=sorted([plan['other'],lead])
    tracks=np.array([left,right_x])-.5
    stance=tracks*width*depth/focal
    mid=stance.mean()
    n=len(flow)
    face=np.asarray(plan['face'])
    obs=np.asarray(plan['samples'])
    head_h=camera_z+depth*np.tan(pitch[obs]+np.arctan2((.5-face[:,1])*height,focal))
    lean=_smooth(np.interp(np.arange(n),obs,np.clip((1.49-head_h)/.54,0.,1.)))
    near_x=np.asarray(plan['near'])
    leading=(near_x-.5)*width*near_depth/focal
    # A single depth outlier must not lift the moving foot twice.
    change=np.clip((leading-leading[0])/(leading[-1]-leading[0]),0.,1.)
    change=np.minimum.accumulate(change[::-1])[::-1]
    leading=leading[0]+(leading[-1]-leading[0])*change
    lane=leading[0]+sign*.04
    # Aim the pan through the reliable face positions, then settle on support.
    elevation=np.arctan2(1.48-.50*lean[obs]-camera_z,depth-.35*lean[obs])
    residual=elevation-np.arctan2((.50-face[:,1])*height,focal)-pitch[obs]
    pitch+=_smooth(np.interp(np.arange(n),np.r_[obs,n-1],np.r_[np.clip(residual,-.13,.10),0.]))
    lateral_path=_smooth(np.interp(np.arange(n),obs,face[:,0]))
    motions=[]
    for k in range(2):
        pairs=[]
        for i in range(n):
            if k==0:
                # The far face remains separate while its support widens.
                shift=lean[i]
                lateral=sign*np.clip(abs(lateral_path[i]-.5)*depth*width/focal-abs(mid),.05,.42)
                position=base+depth*forward
                endpoints=[position+right*x for x in stance[::-1]]
                axis=-.53*forward+right*1.72*lateral
                hip=position+right*(mid+.32*lateral)+up*(.70-.12*shift)
                goals=[.35*axis-.40*up+.16*side*right for side in (1,-1)]
                pose=_shape(bodies[k],hip,endpoints,axis,.43+.45*shift,goals,floor)
            else:
                # Place the moving near leg at the observed depth edge, keeping the
                # opposite support stationary. Do not infer extra body parts.
                position=base+near_depth*forward
                foot=position+right*lane
                other=position+right*(leading[i]-sign*(.14-.10*change[i]))
                other=other+np.sin(change[i]*np.pi)*(.115*up+.10*forward)
                endpoints=[other,foot] if sign>0 else [foot,other]
                axis=forward+.30*sign*right
                hip=(foot+other)*.5+up*(.81-.086*np.sin(np.pi*change[i]))
                goals=[.31*axis+.36*side*right+.26*up for side in (-1,1)]
                pose=_shape(bodies[k],hip,endpoints,axis,.08,goals,floor)
            pairs.append(pose)
        motions.append(pairs)
    return motions,pitch,camera_z+floor,right


def _floor(scene):
    floors=[obj for obj in scene.objects if obj.type=='MESH' and not obj.hide_render
            and obj.visible_get() and str(obj.get('octap_set_asset','')).endswith('/ground')]
    if len(floors)==1:
        mesh=floors[0]
        return max(((mesh.matrix_world@v.co).z for v in mesh.data.vertices),default=None)


def _apply(context,row,data,frames,floor,original):
    import bpy
    from contextlib import ExitStack
    from mathutils import Quaternion
    from . import previs_acro_support as ac,previs_characters,previs_project
    from . import previs_finish_collision as col
    from .previs_scene import bake,_visibility
    from .previs_finish_ground import _GroundActionTrials
    from .compat import action_curves
    scene=context.scene
    cam,rig,shot,actor=row
    plan=shot['tilt_stride']
    n=len(frames)
    if (len(plan.get('near',[]))!=n or len(plan.get('tilt',[]))!=n or n<3
            or abs(plan['near'][-1]-plan['near'][0])<.10
            or str(actor.get('display_color_id') or actor.get('color_id') or actor['id'])==str(plan.get('owner'))):
        return
    start=np.array(cam.matrix_world)
    if (not np.isfinite(start).all() or not np.allclose(start[:3,:3].T@start[:3,:3],np.eye(3),atol=.001)
            or abs(start[2,3]-floor)>2.8 or start[2,3]<=floor):
        return
    if any(fc.data_path.startswith('delta_') for fc in action_curves(cam.animation_data.action,cam.animation_data.action_slot)):
        return
    for f in frames:
        scene.frame_set(f)
        if scene.camera!=cam or rig.hide_render or not np.allclose(start,np.array(cam.matrix_world),atol=.015):
            return
    owner=plan['owner']
    made=previs_characters.create(context,'BLOCK','BASE_1',owner,preset='REFERENCE')
    extra=made['armature']
    keep=False
    old=cam.delta_rotation_quaternion.copy()
    try:
        extra.name=f"镜头 {shot['id']} · 人物 {owner} · 前景步态"
        extra['octap_previs_actor']=extra['octap_previs_identity']=owner
        extra['octap_previs_character_model']='BASE_1'
        extra['octap_previs_detail_role']='tilt_stride'
        extra[previs_project.PROFILE]=scene[previs_project.PROFILE]
        geo=ac._geometry(extra)
        if not geo:
            return
        bodies,meshes=zip(original,geo)
        solved=_solve(start,plan,data['width'],data['height'],data['width']*cam.data.lens/cam.data.sensor_width,floor,bodies)
        if not solved:
            return
        poses,pitch,z,right=solved
        if not np.isfinite(pitch).all() or np.max(abs(pitch))>1. or np.max(abs(np.diff(pitch)))>.18:
            return
        bake(context,extra,np.tile(np.eye(3),(n,24,1,1)),np.zeros((n,3)),np.array(frames))
        _visibility(made['objects'],frames[0],frames[-1]+1)
        extra.show_in_front=False
        with ExitStack() as stack:
            choices=[]
            for obj in (cam,rig):
                bones=[] if obj==cam else list(rig.pose.bones)
                trial=stack.enter_context(_GroundActionTrials(scene,obj,bones))
                action=trial.copy(trial.original)
                trial.bind(action)
                choices.append((trial,action))
            for obj,motion in zip((rig,extra),poses):
                if not ac._bind(scene,obj,motion,frames,group='遮挡步态'):
                    return
            for f,ang in zip(frames,pitch):
                scene.frame_set(f)
                cam.delta_rotation_quaternion=Quaternion(tuple(right),float(ang))
                cam.delta_location.z=z-start[2,3]
                cam.keyframe_insert('delta_rotation_quaternion',frame=f,group='跟随落脚')
                cam.keyframe_insert('delta_location',frame=f,group='跟随落脚')
            for fc in action_curves(cam.animation_data.action,cam.animation_data.action_slot):
                if fc.data_path.startswith('delta_'):
                    for point in fc.keyframe_points:
                        point.interpolation='LINEAR'
            for group in (meshes,meshes[::-1]):
                proof=ac._verify(scene,frames,group,floor)
                if not proof or proof['overlaps'] or proof['max_ground_gap_m']>.004:
                    return
            other=(cam,extra,shot,dict(actor,id=owner,color_id=owner))
            check=col.scan(context,[row,other],dict(data,shots=[shot])).get(str(shot['id']))
            if not check or check.get('contacts') or check.get('unmeasured'):
                return
            for trial,action in choices:
                trial.commit(action)
        keep=True
        return True
    finally:
        if not keep:
            cam.delta_rotation_quaternion=old
            for obj in reversed(made['objects']):
                if obj.name in bpy.data.objects:
                    bpy.data.objects.remove(obj,do_unlink=True)


def install(context,data,retake=None):
    from .previs_acceptance import current_cast
    from .previs_acro_support import _geometry
    from .previs_prop_scene import _locked
    scene=context.scene
    old,sub=scene.frame_current,scene.frame_subframe
    changed=[]
    try:
        cast=current_cast(scene,data)
        for row in cast:
            cam,rig,shot,actor=row
            key=str(shot['id'])
            if not shot.get('tilt_stride') or retake and key!=str(retake):
                continue
            if (len(shot['actors'])!=1 or shot.get('held_props') or shot.get('vehicle_view') or _locked(rig)
                    or rig.get('octap_block_preset')!='REFERENCE' or rig.get('octap_custom_character')
                    or not cam or cam.data.type!='PERSP' or cam.rotation_mode!='QUATERNION'
                    or cam.delta_rotation_quaternion.angle>.0001 or cam.delta_location.length>.0001
                    or any(o.parent or o.constraints or not o.animation_data or not o.animation_data.action for o in (rig,cam))
                    or any(b.constraints for b in rig.pose.bones)
                    or sum(m.camera==cam for m in scene.timeline_markers)!=1
                    or any(c==cam and sh is not shot for c,_,sh,_ in cast)):
                continue
            frames=list(range(shot['first']+1,shot['end']+1))
            scene.frame_set(frames[0])
            floor=_floor(scene)
            original=_geometry(rig)
            if floor is not None and original and _apply(context,row,data,frames,floor,original):
                changed.append(key)
    finally:
        scene.frame_set(old,subframe=sub)
    return changed
