"""Reconcile a high, stationary view with converging lane seams and grounded actors."""
import json
from pathlib import Path

import numpy as np


def _scope(data,spec):
    if (not data.get('include_blockout') or not data.get('enhanced_blockout')
            or data.get('motion_profile')!='SIMPLIFIED' or data.get('block_model')!='REFERENCE'
            or data.get('held_prop_mode')!='AUTO' or data.get('people_focus')!='ALL'
            or any(data.get('cast_signature') or ()) or len(data.get('shots',()))!=1):return
    shot=data['shots'][0]
    if (not 3<=len(shot.get('actors',()))<=12 or not 12<=data['frames']<=600 or shot.get('first')!=0 or shot.get('end')!=data['frames']
            or any(shot.get(k) for k in ('lane_release','contact_groups','mobile_support','grasp_segments',
                   'detail_view','stack_contact','held_props','court_boundary','acro_support',
                   'source_prop_observations','observed_solids','vehicle_observations','object_tracks'))):return
    sid=str(shot['id'])
    reports=[x for x in spec.get('reports',()) if str(x.get('shot_id'))==sid]
    info=reports[0].get('structures') if len(reports)==1 else None
    if (not info or info.get('kind')!='CONVERGING_FLOOR_SEAMS' or len(info.get('offsets',()))<4
            or len(info.get('confirmations',()))<5 or len(info.get('vanishing_px',()))!=2):return
    displays=info.get('display_row') or {}
    if len(displays.get('samples',()))<4 or len(displays.get('rectangles',()))<3:return
    return shot,info


def _boundaries(gray,vp,offsets):
    # Locate the long, high-contrast runs of bright lanes and dark seam edges,
    # ignoring the much shorter highlights on signs, monitors or clothing.
    h,w=gray.shape
    ys=np.arange(round(vp[1])+4,round(.72*h))
    if len(ys)<.24*h:return
    slopes=(np.asarray(offsets)*w-vp[0])/(.63*h-vp[1])
    xs=np.rint(vp[0]+slopes*(ys[:,None]-vp[1])).astype(int)
    width=max(4,round(.03*w))
    clips=gray[ys[:,None,None],np.clip(xs[...,None]+np.arange(-width,width+1),0,w-1)]
    lo,hi=np.percentile(clips,[10,90],axis=2)
    supported=((hi>205)&(hi-lo>80)).sum(1)>=2
    kernel=max(3,round(.028*h))
    good=ys[np.convolve(supported,np.ones(kernel)/kernel,'same')>=.56]
    if len(good)<.15*h:return
    groups=np.split(good,np.where(np.diff(good)>1)[0]+1)
    run=max(groups,key=len)
    if len(run)<.15*h or run[0]<vp[1]+.07*h or not .38*h<run[-1]<.68*h:return
    return [int(run[0]),int(run[-1])]


def collect(data,cancel):
    if not data.get('blockout'):return
    spec=json.loads(Path(data['blockout']).read_text('utf8'))
    pair=_scope(data,spec)
    if not pair:return
    shot,info=pair
    if shot.get('lane_view'):return
    import cv2
    if __package__:
        from .previs_prop_observation import _images
    else:
        from previs_prop_observation import _images
    w,h=data['width'],data['height']
    scale=[w/320,h/round(320*h/w)]
    vp=np.array(info['vanishing_px'])*scale
    if not .03*h<vp[1]<.31*h or not .14*w<vp[0]<.86*w:return
    if min(w,h)<100:return
    resize=min(1.,640/w,400/h)
    target=(round(w*resize),round(h*resize))
    factors=np.array([target[0]/w,target[1]/h])
    frames=[]
    for t,image in _images(data,0,set(info['confirmations'][:24]),cancel):
        if image.shape[:2]!=(h,w):return
        if resize<1.:image=cv2.resize(image,target,interpolation=cv2.INTER_AREA)
        frames.append(cv2.cvtColor(image,cv2.COLOR_BGR2GRAY))
    if len(frames)<5:return
    limits=_boundaries(np.median(frames,axis=0),vp*factors,info['offsets'])
    if not limits:return
    limits=[round(y/factors[1]) for y in limits]
    shot['lane_view']=dict(method='fixed_monitors_and_lane_run',vp=vp.tolist(),limits=limits)
    return True

def _project(mats,f,w,h):
    depth=-mats[:,:3,2]
    axes=np.stack([f[:,None]*mats[:,:3,0]+.5*w*depth,.5*h*depth-f[:,None]*mats[:,:3,1],depth],axis=1)
    return np.concatenate([axes,-(axes@mats[:,:3,3:4])],axis=2)


def _pixels(camera,points):
    p=np.einsum('tac,tijc->tija',camera[:,:,:3],points)+camera[:,None,None,:,3]
    return p[...,:2]/p[...,2:]


def move(cam,bones,hip,obs,mask,present):
    n,m=hip.shape[:2]
    fix=np.zeros((m,2))
    for _ in range(5):
        xyz=bones.copy()
        xyz[...,:2]+=fix[None,:,None,:]
        q=np.einsum('tac,tijc->tija',cam[:,:,:3],xyz)+cam[:,None,None,:,3]
        ref=q[...,:2]/q[...,2:]
        jac=(cam[:,None,None,:2,:2]-ref[...,None]*cam[:,None,None,2:3,:2])/q[...,2:,None]
        miss=obs[...,:2]-ref
        weight=mask/(1.+(np.linalg.norm(miss,axis=3)/12)**2)**.5
        hess=np.einsum('tijqa,tijqb,tij->iab',jac,jac,weight)
        grad=np.einsum('tijqa,tijq,tij->ia',jac,miss,weight)
        reg=6.*np.sqrt(np.maximum(mask.sum((0,2)),1))
        inc=np.linalg.solve(hess+reg[:,None,None]**2*np.eye(2), (grad-fix*reg[:,None]**2)[...,None])[:,:,0]
        fix+=inc
    fix*=np.minimum(1.,.83/np.maximum(np.linalg.norm(fix,axis=1,keepdims=True),.001))
    fix[mask.any(2).sum(0)<.15*n]=0.
    groups=[[a] for a in range(m)]
    r=hip[:,:,:2]
    def overlaps(a,b):
        d=r[:,a]-r[:,b]
        before=np.linalg.norm(d,axis=1)
        after=np.linalg.norm(d+fix[a]-fix[b],axis=1)
        return np.any(present[:,a]&present[:,b]&(np.minimum(before,after)<.74))
    original=fix.copy()
    for k in range(m):
        changed=False
        for ii,g in enumerate(groups):
            for prev in groups[:ii]:
                if any(overlaps(a,b) for a in g for b in prev):
                    prev+=g
                    groups.remove(g)
                    fix[prev]=np.mean(original[prev],axis=0)
                    changed=True
                    break
            if changed:break
        if not changed:break
    return fix

def solve(view,old,hip,bones,obs,present,bottom,level,w,h,plan,forward):
    # The lane has one horizontal vanishing point. Yaw is already constrained
    # by the actual direction of its seams. Recover only the missing pitch.
    if (np.ptp(view[:,:3,:3],axis=0).max()>.018 or np.ptp(view[:,:3,3],axis=0).max()>.03
            or not np.isfinite(bones).all() or not np.isfinite(bottom).all()):return
    focal=np.linalg.norm(np.cross(old[:,0,:3],old[:,2,:3]),axis=1)
    if np.ptp(focal)>.005*np.mean(focal):return
    vp=np.array(plan['vp'])
    ray=old[:,:,:3]@forward
    projected=np.median(ray[:,:2]/ray[:,2:],axis=0)
    if abs(projected[0]-vp[0])>.025*w or projected[1]-vp[1]<.10*h:return
    theta=np.arctan((.5*h-vp[1])/np.median(focal))-np.arctan((.5*h-projected[1])/np.median(focal))
    if not np.deg2rad(4)<theta<np.deg2rad(17):return
    sn,cs=np.sin(theta),np.cos(theta)
    rot=np.array([[1.,0.,0.],[0.,cs,sn],[0.,-sn,cs]])
    mat=view.copy()
    mat[:,:3,:3]=view[:,:3,:3]@rot
    mat[:,2,3]=level
    flat=_project(mat,focal,w,h)
    mask=(obs[...,2]>.55)&present[:,:,None]
    if ((mask.sum(0).sum(1)>.8*len(mat)).sum()<3
            or mask[:,:,10:].sum()<.7*len(mat)):return
    shifts=np.zeros_like(hip,dtype=float)
    # Correct only a sustained floor drift during receding steps. A jump
    # returns to its take-off level and fails these support conditions.
    for a in range(len(hip[0])):
        gaps=bottom[:,a]-level
        key=mask[:,a,10:].any(1)
        if (not present[:,a].all() or key.sum()<.5*len(mat)
                or not .08<np.median(gaps)<.42 or min(gaps)<-.01 or max(gaps)>.55
                or np.percentile(abs(np.diff(gaps)),99)>.05 or np.ptp(gaps)<.13):continue
        depth=hip[:,a]@old[0,2,:3]
        if np.ptp(depth)>.75 and np.corrcoef(depth,gaps)[0,1]>.85:
            shifts[:,a,2]=.003-gaps
    corrected=bones+shifts[:,:,None,:]
    # For a fixed pitch the vertical ray equation is linear in eye height.
    coeff=flat[:,None,None,1,:]-obs[...,1,None]*flat[:,None,None,2,:]
    good=mask&(abs(coeff[...,2])>1.)
    z=((np.sum(coeff[...,:3]*corrected,axis=3)+coeff[...,3])[good])/coeff[...,2][good]
    height=float(np.median(z))
    if not 1.3<height<3.4 or np.median(abs(z-height))>.33:return
    mat[:,2,3]+=height
    camera=_project(mat,focal,w,h)
    shifts[:,:,:2]=move(camera,corrected,hip,obs,mask,present)
    def error(cam,points):
        return np.where(mask,np.linalg.norm(_pixels(cam,points)-obs[...,:2],axis=3),np.nan)
    before,after=error(old,bones),error(camera,bones+shifts[:,:,None,:])
    avg0,avg1=float(np.nanmean(before)),float(np.nanmean(after))
    if not avg1<.78*avg0 or not np.isfinite(shifts).all():return
    for a in range(len(hip[0])):
        if mask[:,a].sum()<.5*len(mat):continue
        if np.nanmean(after[:,a])>np.nanmean(before[:,a])+.012*h:return
    return dict(mats=mat,camera=camera,shift=shifts,height=height,theta=float(theta),before=avg0,after=avg1)

def _world(obj):
    basis=np.array(obj.matrix_world)
    return np.array([p.co for p in obj.data.vertices])@basis[:3,:3].T+basis[:3,3]


def _surface(objects,info,solution,plan,w,h,level):
    surface,lines,wall,roof,display=objects
    i=info['frame']
    eye=solution['mats'][i,:3,3]
    camera=solution['camera'][i]
    inverse=np.linalg.inv(camera[:,:3])
    vp=np.array(plan['vp'])
    far_y,near_y=plan['limits']
    def at(x,y):
        ray=inverse@[x,y,1.]
        return eye+ray*((level-eye[2])/ray[2])
    forward=np.array(surface.matrix_world)[:3,1]
    across=np.array(surface.matrix_world)[:3,0]
    anchor=at(.5*w,near_y)
    far=at(vp[0]+(.5*w-vp[0])*(far_y-vp[1])/(near_y-vp[1]),far_y)
    length=(far-anchor)@forward
    near=(anchor-eye)@forward
    if not 5.<length<27. or not 5.<near<22. or length+near>36.:return
    def edge(x):
        q=at(x*w,.63*h)
        return (q-anchor)@across
    left,right=edge(0.),edge(1.)
    if not 3.<right-left<19.:return
    changes=[]
    def change(obj,pts):
        inv=np.linalg.inv(np.array(obj.matrix_world))
        changes.append((obj,pts@inv[:3,:3].T+inv[:3,3]))
    lane=_world(surface)
    local=np.array([v.co for v in surface.data.vertices])
    if len(local)!=8:return
    points=anchor+np.where(local[:,0:1]>0,right,left)*across+(local[:,1:2]>0)*length*forward
    points[:,2]=lane[:,2]
    change(surface,points)
    seams=_world(lines)
    if len(seams)!=4*len(info['offsets']):return
    for j,x in enumerate(info['offsets']):
        part=seams[j*4:j*4+4]
        lateral=(part-part.mean(0))@across
        distal=(part-part.mean(0))@forward>0
        block=anchor+(lateral[:,None]+edge(x))*across+distal[:,None]*length*forward
        part[:,:2]=block[:,:2]
    change(lines,seams)
    border=_world(wall)
    axis=border[np.argmax(border[:,0])]-border[np.argmin(border[:,0])]
    normal=np.array([-axis[1],axis[0],0.])
    normal/=np.linalg.norm(normal)
    if normal@forward<0:normal=-normal
    end=max((far+v*across-eye)@normal for v in (left,right))+.1
    d=(border.mean(0)-eye)@normal
    if not 1.<end/d<2.3:return
    ceiling=_world(roof)
    z=(ceiling-eye)@normal
    for obj,pts,rear in ((wall,border,slice(None)),(roof,ceiling,z>z.max()-.04)):
        pts[rear,:2]=eye[:2]+(end/d)*(pts[rear,:2]-eye[:2])
        change(obj,pts)
    # Re-anchor each independently detected display in its own measured rectangle.
    screens=_world(display)
    boxes=info['display_row']['rectangles']
    if len(screens)!=8*len(boxes):return
    scale=np.array([w/320,h/round(320*h/w)])
    for j,(x,y,dx,dy) in enumerate(boxes):
        vertices=screens[8*j:8*j+8]
        center=vertices.mean(0)
        old_depth=(center-eye)@normal
        if old_depth<3.:return
        bottom_ray=inverse@[*((np.array([x+.5*dx,y+dy]))*scale),1.]
        down=-bottom_ray[2]/(bottom_ray@normal)
        max_depth=(eye[2]-level-2.03)/down if down>.001 else old_depth
        center_depth=min(old_depth,near,max_depth)
        if center_depth<.6*near:return
        for p in vertices:
            u,v=scale*[x+dx*(p[0]>center[0]),y+dy*(p[2]<center[2])]
            ray=inverse@[u,v,1.]
            p[:]=eye+ray*((center_depth+(p-center)@normal)/(ray@normal))
    if screens[:,2].min()<level+1.95 or screens[:,2].max()>ceiling[:,2].min():return
    change(display,screens)
    return changes,near,length

def _measure(context,cast,data):
    from .previs_source_joints import observations
    cam=cast[0][0]
    w,h=data['width'],data['height']
    names=[s+'_'+k for k in ('upper_arm','forearm','hand','thigh','shin','foot')
           for s in ('left','right')]+['hips']
    meshes=[]
    sources=[]
    for c,rig,shot,actor in cast:
        group=[obj for obj in rig.children_recursive if obj.type=='MESH' and obj.find_armature()==rig]
        if (c!=cam or rig.parent or rig.constraints or not rig.animation_data or not rig.animation_data.action
                or len(group)!=1 or rig.get('octap_block_preset')!='REFERENCE'
                or rig.get('octap_custom_character') or not all(rig.pose.bones.get(k) for k in names)):return
        src=observations(shot,actor,(w,h),data['fps'])
        if src is None:return
        meshes.append(group[0])
        sources.append(src[:,5:17])
    position=[]
    visible=[]
    bottom=[]
    boxes=[]
    skins=[]
    camera=[]
    view=[]
    delta=[]
    for f in range(data['frames']):
        context.scene.frame_set(f+1)
        deps=context.evaluated_depsgraph_get()
        mat=np.array(cam.calc_matrix_camera(deps,x=w,y=h)@cam.matrix_world.inverted())
        camera.append([(mat[3]+mat[0])*w/2.,(mat[3]-mat[1])*h/2.,mat[3]])
        view.append(np.array(cam.matrix_world))
        position.append([[r.matrix_world@r.pose.bones[k].head for k in names] for _,r,_,_ in cast])
        visible.append([not r.hide_render for _,r,_,_ in cast])
        delta.append([cam.delta_location[:],*[r.delta_location[:] for _,r,_,_ in cast]])
        feet=[]
        extents=[]
        vertices=[]
        for mesh in meshes:
            current=mesh.evaluated_get(deps)
            verts=np.empty(3*len(current.data.vertices),np.float32)
            current.data.vertices.foreach_get('co',verts)
            matrix=np.array(current.matrix_world)
            xyz=verts.reshape(-1,3)@matrix[:3,:3].T+matrix[:3,3]
            vertices.append(xyz.astype(np.float32))
            feet.append(xyz[:,2].min())
            extents.append([xyz.min(0),xyz.max(0)])
        bottom.append(feet)
        boxes.append(extents)
        skins.append(vertices)
    p=np.array(position)
    return (np.array(view),np.array(camera),p[:,:,12],p[:,:,:12],np.stack(sources,1),
            np.array(visible),np.array(bottom)),np.array(delta),np.array(boxes),np.asarray(skins)


def _write(scene,camera,rigs,solution,delta,view):
    from mathutils import Matrix
    for i,m in enumerate(solution['mats']):
        scene.frame_set(i+1)
        q=Matrix(m[:3,:3].tolist()).to_quaternion()
        q.make_compatible(camera.rotation_quaternion)
        camera.rotation_quaternion=q
        camera.keyframe_insert('rotation_quaternion',frame=i+1,group='机位')
        camera.delta_location=delta[i,0]+m[:3,3]-view[i,:3,3]
        camera.keyframe_insert('delta_location',frame=i+1,group='机位')
        for j,rig in enumerate(rigs):
            shift=solution['shift'][i,j]
            if not np.any(shift):continue
            rig.delta_location=delta[i,j+1]+shift
            rig.keyframe_insert('delta_location',frame=i+1,group='地面接触')



def _separated(boxes,visible,shift,skins):
    # Relative translations are identical within each close group. For all 
    # other pairs insist on a separating axis between the two evaluated meshes.
    moved=boxes+shift[:,:,None,:]
    for i in range(boxes.shape[1]):
        for j in range(i):
            changed=np.linalg.norm(shift[:,i]-shift[:,j],axis=1)>.00001
            both=visible[:,i]&visible[:,j]&changed
            lo=np.maximum(moved[:,i,0],moved[:,j,0])
            hi=np.minimum(moved[:,i,1],moved[:,j,1])
            possible=np.flatnonzero(both&np.all(hi>lo-.001,axis=1))
            if not len(possible):continue
            from . import previs_contact_gap as gap
            template=gap._resources(Path(gap.__file__).parent)[1]
            if skins.shape[-2]!=len(template['weights']):return False
            ca,ua,ra=gap._bounds(skins[possible,i]+shift[possible,i,None],template)
            cb,ub,rb=gap._bounds(skins[possible,j]+shift[possible,j,None],template)
            d=ca[:,:,None,:]-cb[:,None,:,:]
            # Any separating plane suffices. Project both enclosing boxes on
            # each local body axis before concluding their volumes overlap.
            def separated(a,b,half,other,d):
                offset=np.abs(np.einsum('biac,bijc->bija',a,d))
                dot=np.abs(np.einsum('biac,bjdc->bijad',a,b))
                bound=half[None,:,None]+np.einsum('bijad,jd->bija',dot,other)
                return (offset>bound+.001).any(-1)
            clear=separated(ua,ub,ra,rb,d)
            clear|=separated(ub,ua,rb,ra,-d.transpose(0,2,1,3)).transpose(0,2,1)
            if not clear.all():return False
    return True


def _commit(context,cast,data,measured,delta,boxes,skins,solution,changes):
    from contextlib import ExitStack
    from .previs_finish_ground import _GroundActionTrials
    scene=context.scene
    camera=cast[0][0]
    rigs=[r for c,r,s,a in cast]
    if not _separated(boxes,measured[5],solution['shift'],skins):return
    orientation=camera.rotation_quaternion.copy()
    backup=[]
    success=False
    try:
        with ExitStack() as stack:
            trials=[]
            moving=[rig for j,rig in enumerate(rigs) if np.any(solution['shift'][:,j])]
            for o in [camera,*moving]:
                trial=stack.enter_context(_GroundActionTrials(scene,o,()))
                candidate=trial.copy(trial.original)
                trial.bind(candidate)
                trials.append((trial,candidate))
            _write(scene,camera,rigs,solution,delta,measured[0])
            for o,xyz in changes:
                mesh=o.data
                buf=np.empty(len(mesh.vertices)*3,np.float32)
                mesh.vertices.foreach_get('co',buf)
                backup.append((mesh,buf))
                mesh.vertices.foreach_set('co',xyz.astype(np.float32).ravel())
                mesh.update()
            state=_measure(context,cast,data)
            if not state:return
            final,_,bounds,new_skins=state
            # Re-evaluate the actual keyed rigs. Neither rotations, bone lengths,
            # visibility, nor the framing of any other shot may change.
            shift=solution['shift']
            # Blender may leave an unevaluated mesh cached while a rig is
            # hidden. Compare every exposed vertex and the full visibility mask.
            seen=measured[5]
            if (not np.array_equal(final[5],measured[5])
                    or not np.allclose(final[0],solution['mats'],atol=.0001)
                    or not np.allclose(final[3][seen],measured[3][seen]+shift[seen][:,None,:],atol=.0001)
                    or not np.allclose(bounds[seen],boxes[seen]+shift[seen][:,None,:],atol=.0001)
                    ):return
            # Check visible skin in short batches so long group shots do not
            # materialise multiple full-size floating point temporaries.
            for start in range(0,len(seen),24):
                part=slice(start,start+24)
                mask=seen[part]
                if not np.allclose(new_skins[part][mask],
                                   skins[part][mask]+shift[part][mask][:,None,:],atol=.0001):return
            for trial,action in trials:trial.commit(action)
        success=True
        return True
    finally:
        if not success:
            camera.rotation_quaternion=orientation
            for mesh,buf in backup:
                mesh.vertices.foreach_set('co',buf)
                mesh.update()

def _apply(context,data,blockout,*,retake=None):
    if retake:return
    pair=_scope(data,blockout)
    if not pair:return
    shot,info=pair
    plan=shot.get('lane_view')
    if not plan or plan.get('method')!='fixed_monitors_and_lane_run':return
    from . import previs_acceptance
    scene=context.scene
    cast=previs_acceptance.current_cast(scene,data)
    if len(cast)!=len(shot['actors']):return
    camera=cast[0][0]
    if (camera.parent or camera.constraints or camera.rotation_mode!='QUATERNION'
            or not camera.animation_data or not camera.animation_data.action):return
    sid=str(shot['id'])
    owned=[o for o in scene.objects if str(o.get('octap_blockout_shot'))==sid]
    labels=['Lanes','球道分隔','室内远墙','室内天花','Monitors','地面']
    objects=[next((o for o in owned if o.name.split('.')[0]==label),None) for label in labels]
    if (len(owned)!=len(objects) or any(not o or o.type!='MESH' or o.data.users!=1 or o.data.shape_keys
            for o in objects)):return
    w,h=data['width'],data['height']
    level=float(_world(objects[-1])[:,2].max())
    before=_measure(context,cast,data)
    if not before:return
    measured,delta,boxes,skins=before
    forward=np.array(objects[0].matrix_world)[:3,1]
    solution=solve(*measured,level,w,h,plan,forward)
    if not solution:return
    geo=_surface(objects[:-1],info,solution,plan,w,h,level)
    if not geo:return
    changes,near,length=geo
    if not _commit(context,cast,data,measured,delta,boxes,skins,solution,changes):return
    return dict(shot=sid,height=solution['height'],degrees=float(np.degrees(solution['theta'])),
                before=solution['before'],after=solution['after'],near=float(near),length=float(length))


def install(context,data,blockout,*,retake=None):
    if retake or not any(s.get('lane_view') for s in data.get('shots',())):return
    scene=context.scene
    frame,sub=scene.frame_current,scene.frame_subframe
    try:
        return _apply(context,data,blockout)
    finally:
        scene.frame_set(frame,subframe=sub)
