"""Recover brief side entries and deliberate seat crops from observed joint paths."""
import numpy as np


def _entry(main, other, start, fps, w, h):
    # A side profile comes in across a frontal bystander. The leading track
    # goes missing in the overlap, then both faces split with swapped names.
    limit = min(len(main['valid'])-4, int(fps*.62))
    if limit<6 or not other['valid'][0] or not main['valid'][0]:
        return
    edge=other['boxes'][0]
    side=1 if edge[0]<w*.02 and edge[2]<w*.60 else -1 if edge[2]>w*.98 and edge[0]>w*.4 else 0
    if not side:
        return
    a,b=main['joints'],other['joints']
    missing=~main['valid']
    # Discontinuity must include a matching foreground profile continuing
    # into the recovered track and a second face returning to its origin.
    for k in range(max(4,round(.18*fps)),limit):
        if not missing[k-1] or not main['valid'][k:k+3].all() or not other['valid'][:k+2].all():
            continue
        prev=np.arange(k)
        nose=b[prev,0]
        ear=b[prev,4 if side>0 else 3]
        separation=side*(nose[:,0]-ear[:,0])
        if not ((ear[:,2]>.65)&(nose[:,2]>.65)&(separation>.12*h)).all():
            continue
        x=nose[:,0]
        if not (.15*w<side*(x[-1]-x[0])<.62*w and np.min(side*np.diff(x))>-.035*w):
            continue
        if not (side*(x[-1]-b[k,0,0])>.13*w and abs(a[k,0,0]-x[-1])<.075*w
                and abs(a[0,0,0]-b[k,0,0])<.065*w
                and min(a[k,0,2],a[0,0,2],b[k,0,2])>.75):
            continue
        if not (np.min(a[k:k+3,5:7,2])>.56 and
                np.median(abs(a[k:k+3,3,0]-a[k:k+3,4,0])) >
                1.22*np.median(abs(b[k:k+3,3,0]-b[k:k+3,4,0]))):
            continue
        profile=(ear[:,:2]*.72+nose[:,:2]*.28)
        # Compare against the face that remains behind the entering profile.
        front=(a[0,3:5,:2].mean(0)+a[0,0,:2])*.5
        back=(b[k,3:5,:2].mean(0)+b[k,0,:2])*.5
        if side*(front[0]-profile[0,0])<.04*w or side*(profile[-1,0]-back[0])<.07*w:
            continue
        shoulder=b[prev,5:7,:2].mean(1)
        slope=side*(profile[:,0]-shoulder[:,0])/np.maximum(.15*h,shoulder[:,1]-profile[:,1])
        lean=float(np.clip(np.median(slope)*.42,0.,.32))
        return dict(lean=round(lean,3),support=other['segment'],first=start,side=side,
                    points=np.round(profile,2).tolist(),behind=np.round([front,back],2).tolist())


def observe(shot,members,w,h,fps):
    stage=shot['stage_roles']
    stage.pop('seat_crop',None)
    if w<=0 or h<=0 or fps<=0 or stage.get('view')!='deck' or stage.get('kind') not in ('ring','platform'):
        return
    root=next((r for r in stage['actors'] if r['role']=='principal' and r.get('seat_start')),None)
    start=shot['first']+1
    if not root or root['first']!=start or root['seat_start']-start<fps*.42:
        return
    rows={r['segment']:r for r in members if r is not None}
    main=rows.get(root['segment'])
    if not main or not main['valid'].any() or main['last']<root['seat_start']-start:
        return
    entry=None
    for r in stage['actors']:
        if r['role']=='occluder' and r['first']==start and r['segment'] in rows:
            entry=_entry(main,rows[r['segment']],start,fps,w,h)
            if entry and start+len(entry['points'])+round(.24*fps)>=root['seat_start']:
                entry=None
            if entry:
                break
    j=main['joints']
    sh=j[:,5:7,1].mean(1)
    hip=j[:,11:13,1].mean(1)
    t=np.arange(len(j))+start
    near=(t>=root['seat_start']-.22*fps)&(t<root['seat_start']+1.10*fps)
    valid=(main['valid'] & near & (j[:,5:7,2].min(1)>.62) &
           (j[:,11:13,2].min(1)>.61) & (hip-sh>.42*h) & (hip-sh<.85*h))
    top=valid & (sh<.13*h) & (hip<.86*h)
    camera=[]
    if int(top.sum())>=max(4,round(.20*fps)):
        before=valid & (sh>.37*h) & (t<t[top].min())
        # A torso must actually cross out at the top then return.
        after=main['valid'] & near & (sh>.27*h) & (t>t[top].max()) & (j[:,5:7,2].min(1)>.62)
        if before.sum()>=2 and after.sum()>=2:
            mask=valid & (t>=t[before].max()-fps*.22) & (t<=t[after].min())
            if np.diff(t[mask]).max(initial=0)<=max(2,.13*fps):
                camera=[[int(t[i]),round(float(sh[i]/h),4),round(float(hip[i]/h),4),round(float(j[i,5:7,0].mean()/w),4)] for i in np.flatnonzero(mask)]
    if entry or camera:
        stage['seat_crop']=dict(lead=root['segment'],entry=entry,torso=camera)

def _write(obj,path,frames,values,eps,axes):
    from .previs_stage_scene import _curves,_simple_keys
    curves=[c for c in _curves(obj) if c.data_path==path and c.array_index in axes]
    points=np.column_stack([frames,values])
    selected=_simple_keys(points,eps)
    for c in curves:
        for key in list(c.keyframe_points)[::-1]:
            if frames[0]<=key.co.x<=frames[-1]:
                c.keyframe_points.remove(key,fast=True)
        ai=axes.index(c.array_index)
        for index in selected:
            pt=c.keyframe_points.insert(float(frames[index]),float(values[index,ai]),options={'FAST'})
            pt.interpolation='LINEAR'
        c.update()


def _pose_enter(scene,lead,guest,cam,entry,w,h,fps):
    from .previs_stage_scene import _curves,_head,_hip,_ray,_pixel_focal
    from mathutils import Quaternion
    from bpy_extras.object_utils import world_to_camera_view
    from .previs_stage_support import _blur
    bone=lead.pose.bones['hips']
    path=bone.path_from_id('rotation_quaternion')
    if (bone.rotation_mode!='QUATERNION' or lead.parent or guest.parent or
        len([c for c in _curves(lead) if c.data_path==path])!=4):
        return
    points=np.asarray(entry['points'])
    n=len(points)
    sign=entry['side']
    tail=max(3,round(fps*.20))
    frames=np.arange(n+tail)+entry['first']
    guest_x=np.asarray(entry['behind'])[:,0]
    xy=_blur(points,.74)
    qa=[]; spine_keys=[]; main=[]; behind=[]; cz=[]
    spine=lead.pose.bones.get('spine')
    if spine is None or spine.rotation_mode!='QUATERNION':
        return
    spine_path=spine.path_from_id('rotation_quaternion')
    if len([c for c in _curves(lead) if c.data_path==spine_path])!=4:
        return
    scene.frame_set(int(frames[-1]))
    end_y=_head(lead).y
    scene.frame_set(int(frames[0]))
    start_y=max(end_y-1.,min(end_y-.4,_head(lead).y-1.55))
    for i,f in enumerate(frames):
        scene.frame_set(int(f))
        if lead.hide_render or guest.hide_render:
            return
        old=_head(lead)
        hip=_hip(lead)
        v=world_to_camera_view(scene,cam,old)
        keep=1.-max(0.,(i-n+1)/tail)
        wgt=keep**2*(3.-2.*keep)
        angle=sign*1.05*(1.-np.clip((i/(n+tail-1)-.34)/.55,0.,1.))
        # Turn the stock FK chain about its actual pelvis, preserving contacts.
        turn=Quaternion((0.,0.,1.),float(angle))
        rot=(lead.matrix_world.inverted().to_quaternion() @ turn @ lead.matrix_world.to_quaternion())
        dest=(rot @ bone.matrix.to_quaternion()).to_matrix().to_4x4()
        dest.translation=bone.head
        q=lead.convert_space(pose_bone=bone,matrix=dest,from_space='POSE',to_space='LOCAL').to_quaternion()
        q.make_compatible(bone.rotation_quaternion)
        qa.append(list(q))
        pitch=Quaternion((1.,0.,0.),entry['lean']*wgt)
        dest=(pitch @ spine.matrix.to_quaternion()).to_matrix().to_4x4()
        dest.translation=spine.head
        qs=lead.convert_space(pose_bone=spine,matrix=dest,from_space='POSE',to_space='LOCAL').to_quaternion()
        qs.make_compatible(spine.rotation_quaternion)
        spine_keys.append(list(qs))
        pivot=lead.matrix_world@spine.head
        rotated=hip+turn@(pivot+pitch@(old-pivot)-hip)
        x,y=xy[min(i,n-1)]
        sx=v.x+(x/w-v.x)*wgt
        sy=1.-v.y+(y/h-1.+v.y)*wgt
        ray=_ray(scene,cam,sx,sy)
        if ray.y<.92:
            return
        depth=(start_y+(end_y-start_y)*i/(len(frames)-1)-cam.matrix_world.translation.y)/ray.y
        target=cam.matrix_world.translation+ray*depth
        offset=target-rotated
        main.append([lead.location.x+offset.x,lead.location.y+offset.y])
        cz.append([cam.delta_location.z-np.clip(offset.z,-.25,.25)])
        g=_head(guest)
        gu=world_to_camera_view(scene,cam,g)
        gx=np.interp(min(i,n),[0,n],guest_x)/w
        behind.append([guest.location.x+(gx-gu.x)*w*gu.z/_pixel_focal(scene,cam,w)*wgt])
    _write(lead,spine_path,frames,np.asarray(spine_keys),.002,[0,1,2,3])
    _write(lead,path,frames,np.asarray(qa),.002,[0,1,2,3])
    _write(lead,'location',frames,np.asarray(main),.006,[0,1])
    _write(guest,'location',frames,np.asarray(behind),.006,[0])
    _write(cam,'delta_location',frames,np.asarray(cz),.003,[2])
    return True


def _crop(scene,lead,cam,samples,w,h,fps,until):
    from bpy_extras.object_utils import world_to_camera_view
    from .previs_stage_scene import _hip,_pixel_focal
    from .previs_stage_support import _blur
    first=samples[0][0]-1
    last=min(samples[-1][0]+round(.28*fps),until)
    if last<=first+round(.35*fps) or last<samples[-1][0]:
        return
    frames=np.arange(first,last+1)
    st=np.array(samples)
    base=[];delta=[];quats=[]
    from mathutils import Quaternion,Vector
    for f in frames:
        scene.frame_set(int(f))
        if lead.hide_render:
            return
        if (cam.matrix_world.to_quaternion() @ Vector((0.,0.,-1.))).y<.95:
            return
        base.append([cam.delta_location.y])
        quats.append(cam.rotation_quaternion.copy())
        focal=_pixel_focal(scene,cam,w)
        points=[lead.matrix_world@lead.pose.bones[s+'_upper_arm'].head for s in ['left','right']]
        sh=world_to_camera_view(scene,cam,(points[0]+points[1])*.5)
        hp=world_to_camera_view(scene,cam,_hip(lead))
        target_sh=np.interp(f,st[:,0],st[:,1])
        target_hp=np.interp(f,st[:,0],st[:,2])
        target_x=np.interp(f,st[:,0],st[:,3])
        zoom=np.clip(1.-(sh.y-hp.y)/max(.1,target_hp-target_sh),0.,.13)
        dy=.60*(target_sh-.5)* (1.-zoom)+.40*(target_hp-.5)*(1.-zoom)
        dy+=.60*(sh.y-.5)+.40*(hp.y-.5)
        dx=(target_x-.5)*(1.-zoom)-(sh.x-.5)
        delta.append([np.clip(dy*h/focal,-.105,0.),np.clip(dx*w/focal,-.038,.038),min(1.,zoom*sh.z)])
    factor=np.minimum(1.,np.minimum((frames-first)/(.22*fps),(last-frames)/(.18*fps)))
    values=_blur(np.asarray(delta),1.28)*factor[:,None]
    q=[list(Quaternion((0.,0.,1.),float(dx))@q@Quaternion((1.,0.,0.),float(dy))) for q,(dy,dx,_) in zip(quats,values)]
    _write(cam,'rotation_quaternion',frames,np.asarray(q),.00025,[0,1,2,3])
    _write(cam,'delta_location',frames,np.asarray(base)+values[:,2:],.004,[1])
    return True


def install(scene,shot,actors,cam,w,h,fps):
    from .previs_stage_scene import _curves
    cue=shot.get('stage_roles',{}).get('seat_crop') or {}
    if not cue or cam.parent or cam.constraints or cam.data.type!='PERSP':
        return
    if (cam.rotation_mode!='QUATERNION' or
            len([c for c in _curves(cam) if c.data_path=='delta_location'])!=3 or
            len([c for c in _curves(cam) if c.data_path=='rotation_quaternion'])!=4):
        return
    rigs={r['segment']:a for a,r in actors}
    lead=rigs.get(cue['lead'])
    if (not lead or lead.parent or lead.constraints or
            len([c for c in _curves(lead) if c.data_path=='location'])!=3):
        return
    entry=cue['entry'];torso=cue['torso']
    until=min([int(p.get('first',shot['first'])) for p in shot.get('held_props',())]+[shot['end']])
    result={}
    if (entry and entry['support'] in rigs and entry['first']+len(entry['points'])+round(.24*fps)<until
            and len([c for c in _curves(rigs[entry['support']]) if c.data_path=='location'])==3):
        result['turn']=_pose_enter(scene,lead,rigs[entry['support']],cam,entry,w,h,fps)
    if torso:
        result['tilt']=_crop(scene,lead,cam,torso,w,h,fps,until)
    if any(result.values()) and entry and torso:
        result['spacing']=_clearance(scene,actors,cam,lead,shot,fps)
    return result

def _clearance(scene,actors,cam,lead,shot,fps):
    """Separate overlapping surfaces along their established depth order only."""
    import bpy
    from .previs_stage_scene import _curves,_head,_hip
    from mathutils.bvhtree import BVHTree
    from mathutils import Vector
    from .previs_stage_support import _blur

    def mesh(rig):
        return next((o for o in rig.children if o.type=='MESH' and o.find_armature()==rig),None)

    def surface(body,graph):
        ev=body.evaluated_get(graph)
        return [ev.matrix_world@v.co for v in ev.data.vertices],[p.vertices[:] for p in ev.data.polygons]

    focus=mesh(lead)
    guests={rig:mesh(rig) for rig,r in actors if r['role']=='occluder' and r.get('support')=='deck'
            and not rig.parent and len([c for c in _curves(rig) if c.data_path=='location'])==3}
    rows={rig:[] for rig,m in guests.items() if m}
    # This pass acts only on short, cropped shots using the stock block rigs.
    if (not focus or not rows or shot['end']-shot['first']>min(6*fps,240)
            or any(len(body.data.vertices)>8000 for body in [focus]+[guests[r] for r in rows])):
        return
    for f in range(shot['first']+1,shot['end']+1):
        scene.frame_set(f)
        if lead.hide_render:
            continue
        graph=bpy.context.evaluated_depsgraph_get()
        front=BVHTree.FromPolygons(*surface(focus,graph))
        centre=_head(lead)
        for rig in rows:
            if rig.hide_render:
                continue
            points,faces=surface(guests[rig],graph)
            ray=_head(rig)-cam.matrix_world.translation
            rows[rig].append((f,rig.location.y,_hip(rig).y,_head(rig).y-centre.y,rig.location.x,
                              float(np.clip(ray.x/max(.1,ray.y),-.11,.11)),front,points,faces))
    pieces=[obj for obj in scene.objects if obj.get('octap_previs_shot_id')==str(shot['id'])
            and obj.get('octap_stage_part') in ('platform','apron','post','rope')]
    platform=next((o for o in pieces if o.get('octap_stage_part')=='platform'),None)
    if platform is None:
        return
    bound=platform.location.y+platform.dimensions.y*.5
    reserve=0.
    applied=0
    for rig,values in rows.items():
        if len(values)<fps*.36 or len(values)!=values[-1][0]-values[0][0]+1:
            continue
        t,ys,hips,offsets=np.asarray([row[:4] for row in values]).T
        sign=float(np.sign(np.median(offsets)))
        if not sign or np.mean(sign*offsets>.04)<.66:
            continue
        limits=[]
        for f,y,hy,dy,x,slope,tree,points,faces in values:
            def contact(d):
                off=Vector((slope*d*sign if sign<0 else 0.,float(d*sign),0.))
                return bool(tree.overlap(BVHTree.FromPolygons([p+off for p in points],faces)))
            need=0.
            if contact(0.):
                for d in np.arange(.035,.86,.035):
                    if not contact(d) and not contact(d+.025):
                        need=d+.044
                        break
                else:
                    need=1.
            limits.append(need)
        if np.count_nonzero(limits)<.18*fps or max(limits)>.85:
            continue
        # The shallowest continuous envelope that never dips below clearance.
        step=1.23/fps
        magnitude=np.asarray(limits)
        lower=hips*sign+magnitude
        required=np.max(lower[:,None]-step*abs(t[:,None]-t[None,:]),axis=0)
        smooth=_blur(required[:,None],fps*.070)[:,0]
        smooth=np.maximum(smooth,required)-hips*sign
        smooth*=np.clip(1.-(np.min(abs(t[magnitude>0,None]-t[None,:]),axis=0)-.30*fps)/(.22*fps),0.,1.)
        upper=max(max(v.y for v in sample[-2])+dy for sample,dy in zip(values,sign*smooth))
        lower=min(min(v.y for v in sample[-2])+dy for sample,dy in zip(values,sign*smooth))
        expansion=max(0.,upper+.145-bound)
        if expansion>.48 or lower<bound-platform.dimensions.y+.64 or smooth.max()>.95:
            continue
        if sign<0:
            xs,slopes=np.asarray([row[4:6] for row in values]).T
            _write(rig,'location',t,np.column_stack((xs+slopes*sign*smooth,ys+sign*smooth)),.003,[0,1])
        else:
            _write(rig,'location',t,(ys+sign*smooth)[:,None],.003,[1])
        reserve=max(reserve,expansion)
        applied+=1
    # Reserve room at the rear for the actor on the far side. Keep the
    # stool beneath the original pelvis, moving only this deck and its rails.
    if reserve>0:
        for o in pieces:
            o.location.y+=float(reserve)
    return dict(adjusted=applied,rear_margin_m=round(float(reserve),4))

