"""Clear sustained sleeve penetration on fresh rigid umbrella carriers.

Test a shared grip translation first, then solve poles on each shoulder-wrist
circle. The camera, the grip parents and the free arm remain untouched.
"""
from contextlib import ExitStack

import numpy as np
from . import previs_canopy_turn as turn, previs_canopy_elbow as kin
from .previs_observer_arms import _separation

def _box(v):
    axes=(v[:,[1,2,4]]-v[:,:1])
    a=kin._unit(np.cross(axes[:,1],axes[:,2]))
    c=kin._unit(np.cross(a,axes[:,1]))
    basis=np.stack([a,np.cross(c,a),c],axis=1)
    local=(v-v.mean(1,keepdims=True))@basis.swapaxes(1,2)
    center=kin._mul(basis.swapaxes(1,2),.5*(local.max(1)+local.min(1)))+v.mean(1)
    return center[:,None],basis[:,None],np.ptp(local,axis=1)[:,None]*.5


def _probe(x,labels,pose,prop,projection,side,angles,obs,wh):
    s,e,w=pose[:,side].transpose(1,0,2)
    rotation=kin._rotate((w-s)[:,None],np.radians(angles))
    pivot=s[:,None]
    elbows=pivot+kin._mul(rotation,(e-s)[:,None])
    arm=x[:,labels==16+side]
    # The standard block template starts with the eight trunk corners.
    core=_box(x[:,:8])
    direction=kin._unit(e-s)
    distance=np.maximum(0.,np.minimum(.12,.42*np.linalg.norm(e-s,axis=1))[:,None]-kin._dot(arm-s[:,None],direction[:,None]))
    def posed(points):
        c,b,h=_box(points)
        return pivot+kin._mul(rotation,c-pivot),b@rotation.swapaxes(-1,-2),h
    upper=posed(arm)
    distal=posed(arm+distance[:,:,None]*direction[:,None])
    fore=posed(x[:,labels==18+side])
    p=elbows@projection[:,:,:3].swapaxes(-1,-2)+projection[:,None,:,3]
    xy=(.5+p[:,:,:2]/p[:,:,3:]*[.5,-.5])*wh
    error=np.linalg.norm(xy-obs[:,None,:2],axis=2)
    error[obs[:,2]<.65]=0.
    armgap=_separation(distal,core)
    foregap=_separation(fore,core)
    seam=_separation(upper,core)
    local=np.array([[0,0,i]for i in np.arange(-.08,.5,.015)]+[[.055,0,i] for i in [-.065,-.045,-.025,.00,.025,.05]])
    rod=local@prop[:,:3,:3].swapaxes(1,2)+prop[:,None,:3,3]
    p=(rod[:,None]-upper[0][:,:,None])@upper[1].swapaxes(-1,-2)
    shaft=np.linalg.norm(np.maximum(0.,abs(p)-upper[2][:,:,None]),axis=3).min(2)
    return np.minimum.reduce([armgap,foregap,-seam,shaft-.016]),error



def _axis(root,head,camera,tip,sign,rate):
    g=root[:,:3,3]
    ray=kin._unit(g-camera[:,:3,3])
    n=kin._unit(np.cross(camera[:,:3,1],ray))*(-sign)
    vertical=kin._unit(np.cross(n,ray))*sign
    direction=root[:,:3,2]
    face=head-g
    def screen(a):
        return np.stack((kin._dot(n,a),kin._dot(vertical,a)),axis=1)
    p=screen(direction)
    q=screen(face)
    angle=np.arctan2(*p.T)
    angle_min=np.arctan2(*q.T)+np.arcsin(np.minimum(.95,.154/np.linalg.norm(q,axis=1)))
    angle+=turn.fit.smooth(np.maximum(0.,angle_min-angle),.095*rate)
    flat=n*np.sin(angle)[:,None]+vertical*np.cos(angle)[:,None]
    base=kin._dot(ray,direction)
    # A tangent in the view plane keeps the stick clear of the face.
    # Search depth separately, with a conservative brim profile.
    grid=np.arange(-.42,.81,.01)
    along=kin._dot(ray,face)[:,None]*grid+kin._dot(flat,face)[:,None]*np.sqrt(1-grid**2)
    radial=np.sqrt(np.maximum(0.,kin._dot(face,face)[:,None]-along**2))
    margin=np.full_like(radial,np.inf)
    for t in np.linspace(0.,1.,21):
        z=tip*(1.-(.068*t+.173*t*t)/.74)
        margin=np.minimum(margin,(.48*t-radial)**2+np.maximum(z-along,0.)**2)
    limit=np.max(np.where((margin>.17**2)&(radial>.15),grid,-.42),axis=1)
    # Anticipate a shrinking safe region at the end of a turn. A single
    # noisy extremum must not swing the canopy between depth branches.
    pad=max(1,round(rate*.17))
    window=np.lib.stride_tricks.sliding_window_view(np.pad(limit,pad,mode='edge'),2*pad+1)
    reach=turn.fit.smooth(np.minimum(base,window.min(1)),.23*rate)
    vector=ray*reach[:,None]+flat*np.sqrt(1-reach**2)[:,None]
    rotation=kin._rotate(np.cross(direction,vector),np.arccos(kin._dot(direction,vector).clip(-1.,1.)))
    return rotation@root[:,:3,:3]

_SIDES = ('left','right')


def _active(data,shot,row):
    return (data.get('block_model')=='REFERENCE' and data.get('motion_profile')=='SIMPLIFIED'
            and data.get('held_prop_mode')=='AUTO' and not any(data.get('cast_signature') or ())
            and not shot.get('contact_groups') and not shot.get('detail_view')
            and 1<=len(shot['actors'])<=2 and row.get('kind')=='umbrella' and row.get('posture')
            and row['first']==shot['first']+1 and row['last']==shot['end']
            and len(row.get('keys',()))>=8 and row.get('confidence',0)>=.8
            and row['last']-row['first']>=.5*data['fps'])


def _carrier(scene,rig,skin,cam,root,frames,wh):
    import bpy
    from . import previs_prop_scene as props
    from mathutils import Vector
    points=props._cranium(rig)
    if points is None:
        raise ValueError('missing head')
    center=Vector((points.max(0)+points.min(0))*.5)
    head=rig.pose.bones['head']
    chest=rig.pose.bones['upper_chest']
    left=rig.pose.bones['left_upper_arm']
    right=rig.pose.bones['right_upper_arm']
    samples=[]
    for f in frames:
        scene.frame_set(int(f))
        if scene.camera!=cam or root.hide_render or rig.hide_render or skin.hide_render:
            raise ValueError('incomplete grip')
        graph=bpy.context.evaluated_depsgraph_get()
        w=rig.matrix_world
        surface=skin.evaluated_get(graph)
        trunk=np.mean([(surface.matrix_world@v.co)[:] for v in surface.data.vertices[:8]],axis=0)
        projection=cam.calc_matrix_camera(graph,x=wh[0],y=wh[1])@cam.matrix_world.inverted()
        samples.append((np.array(cam.matrix_world),np.array(projection),np.array(root.matrix_world),
                        (w@head.matrix@center)[:],trunk,(w@chest.matrix).col[2][:3],
                        ((w@left.head)-(w@right.head))[:]))
    return tuple(np.array(s) for s in zip(*samples))


def _placement(root,view,head,trunk,normal,across,index,tip,rate,near):
    g=root[:,:3,3]
    front=kin._unit(normal)
    a=kin._unit(across)
    if index is None:
        # With two hands, keep both existing local offsets on the shaft.
        shift=front*.046+a*((1-2*near)*.045) if near is not None else np.zeros_like(g)
        return g+shift,None
    ray=kin._unit(view[:,:3,3]-g)
    depth=kin._dot(g-trunk,front)
    facing=kin._dot(front,ray)
    blend=turn._ease((facing-.5)/.35)
    # Use the existing viewing ray for frontal poses. At a profile the
    # shoulder-to-wrist reach has to come from actual forward clearance.
    amount=np.maximum(0.,.255+.23*blend-depth)
    direction=kin._unit(ray*blend[:,None]+front*(1.-blend[:,None]))
    shift=direction*(amount/kin._dot(direction,front))[:,None]
    outside=(1-2*index)*kin._dot(g+shift-trunk,a)
    shift+=ray*(np.maximum(0.,outside-.018)*turn._ease((.8-facing)/.4))[:,None]
    shift=turn.fit.smooth(shift,.10*rate)
    # Reproject the filtered depth along the measured view when frontal.
    shift+=(ray*kin._dot(ray,shift)[:,None]-shift)*blend[:,None]
    adjusted=root.copy()
    adjusted[:,:3,3]+=shift
    return adjusted[:,:3,3],_axis(adjusted,head,view,tip,1-2*index,rate)


def _slide(rig,controls,index,history):
    from mathutils import Vector
    from . import previs_prop_scene as props
    side=_SIDES[index]
    upper=rig.pose.bones[side+'_upper_arm']
    target=controls['hand0'+side]
    old=next(iter(upper.constraints),None)
    previous=Vector(tuple(getattr(old,'min_'+i) for i in 'xyz')) if old else None
    delta=Vector(((1-2*index)*.02,-.30,0.))*upper.bone.length
    slide=props._set_slide(upper,upper.bone.matrix_local.to_3x3().inverted_safe()@delta,old)
    history.append((upper,slide,previous))
    if old is None:
        props._contact_driver(slide,target)


def _write(scene,stack,actions,obj,first,values):
    from . import previs_prop_scene as props,previs_finish_ground as ground
    trial=stack.enter_context(ground._GroundActionTrials(scene,obj,[]))
    new=trial.copy(trial.original)
    trial.bind(new)
    from .compat import action_curves
    pins={round(k.co.x)-first for f in action_curves(new,obj.animation_data.action_slot,require_slot=True)
          if f.data_path in ('location','rotation_quaternion') for k in f.keyframe_points}
    props._keys(obj,first,values,[.00045]*values.shape[1],pins)
    actions.append((trial,new))



def _settle(path,arm,index,projection,measure,wh,rate):
    from .previs_temporal_review import reversals
    shoulder,elbow,wrist=arm[:,index].transpose(1,0,2)
    source=measure[:,:2].copy()
    source[measure[:,2]<.65]=np.nan
    def project(test):
        rotation=kin._rotate(wrist-shoulder,np.radians(test))
        p=shoulder+kin._mul(rotation,elbow-shoulder)
        q=kin._mul(projection[:,:,:3],p)+projection[:,:,3]
        return (.5+q[:,:2]/q[:,3:]*[.5,-.5])*wh
    def scores(x):
        return np.nan_to_num(reversals(source[:,None],(x-source)[:,None],rate))[:,0]
    original=path
    for _ in range(2):
        xy=project(path)
        noise=scores(xy)
        selected=np.flatnonzero(noise>max(1.5,.005*wh[1]))
        if not len(selected):
            return path
        gradient=project(path+.5)-project(path-.5)
        move=(np.roll(xy,1,axis=0)+np.roll(xy,-1,axis=0))*.5-xy
        best=np.clip(kin._dot(gradient,move)/np.maximum(kin._dot(gradient,gradient),.1),-1.5,1.5)
        def loss(a):
            return np.sum(np.maximum(0.,a-.004*wh[1])**2)
        if len(selected)>.12*len(path):
            return original
        for key in selected:
            test=path.copy()
            test[key]=np.clip(test[key]+.7*best[key],original[key]-1.6,original[key]+1.6)
            if np.max(abs(np.diff(test)))*rate>160.:
                continue
            check=scores(project(test))
            if loss(check)<loss(noise):
                path=test
                noise=check
    return path


def _elbows(scene,rig,skin,controls,frames,indices,projection,observations,wh,rate,stack,actions):
    import bpy
    from .base_bodies import NAMES
    labels=np.array([NAMES.index(skin.vertex_groups[max(v.groups,key=lambda g:g.weight).group].name)
                     for v in skin.data.vertices])
    ids=np.flatnonzero(np.isin(labels,[0,9,16,17,18,19]))
    labels=labels[ids]
    if len(ids)!=56 or not np.isin(labels[:8],[0,9]).all() or any(np.sum(labels==k)!=8 for k in range(16,20)):
        return False
    bones=[rig.pose.bones[n] for n in NAMES]
    mesh,arm,prop,poles=[],[],[],[]
    for f in frames:
        scene.frame_set(int(f))
        graph=bpy.context.evaluated_depsgraph_get()
        body=skin.evaluated_get(graph)
        w=rig.matrix_world
        mesh.append([(body.matrix_world@body.data.vertices[int(i)].co)[:] for i in ids])
        arm.append([[(w@v)[:] for v in (bones[16+i].head,bones[18+i].head,bones[18+i].tail)] for i in range(2)])
        prop.append(np.array(controls['root'].matrix_world))
        poles.append([controls['pole0'+_SIDES[i]].matrix_world.translation[:] for i in indices])
    arm=np.array(arm)
    angles=np.arange(-64.,65.,2.)
    for column,i in enumerate(indices):
        safe,error=_probe(np.array(mesh),labels,arm,np.array(prop),projection,i,angles,observations[:,7+i],wh)
        cost=error**2+angles**2*.75+np.maximum(0.,.007-safe)**2*1.5e8+np.maximum(0.,.003-safe)*2e6
        path=turn._swing(angles,cost,rate)
        if len(indices)==1:
            path=_settle(path,arm,i,projection,observations[:,7+i],wh,rate)
        if not np.isfinite(path).all() or np.max(abs(np.diff(path)))*rate>160.:
            return False
        s,e,w=arm[:,i].transpose(1,0,2)
        delta=kin._rotate(w-s,np.radians(path))
        pole=controls['pole0'+_SIDES[i]]
        moves=s+kin._mul(delta,np.array(poles)[:,column]-s)
        _write(scene,stack,actions,pole,int(frames[0]),moves)
    return True

def _accept(before,after,indices,pose,projection,wh):
    arms,hits,hinges,gap=after
    if (not np.isfinite(arms).all() or gap>.002 or np.any(hinges&~before[2])
            or any(h-{'cross'} or not h.issubset(old) for h,old in zip(hits,before[1]))):
        return False
    for i in indices:
        pixels=turn._pixels(before[0],arms,projection,i,wh)
        if pixels is None or not np.isfinite(pixels).all():
            return False
        src=pose[:,5+i:11:2]
        valid=src[:,:,2]>=.65
        error=np.linalg.norm(pixels-src[:,:,:2],axis=-1)
        for j in range(3):
            if valid[:,j].any():
                old,new=np.median(error[:,valid[:,j],j],axis=1)
                if new>old+wh[1]*(.04,.015,.015)[j]:
                    return False
    return True


def _attempt(scene,data,shot,row,rig,cam,controls,neighbours):
    from mathutils import Matrix
    from . import previs_prop_scene as props,previs_source_joints as source
    wh=(data['width'],data['height'])
    rate=float(data['fps'])
    frames=np.arange(row['first'],row['last']+1)
    root=controls['root']
    skins=props._skins(rig)
    if (len(skins)!=1 or skins[0].data.shape_keys or rig.get('octap_custom_character')
            or rig.get('octap_generated_custom_cast') or rig.get('octap_block_preset')!='REFERENCE'
            or not rig.get('octap_stable_shoulders') or cam.data.type!='PERSP' or rig.constraints
            or root.parent or root.constraints or root.get('umbrella_variant') not in ('walking','folding')):
        return
    skin=skins[0]
    hands=row['hands']
    seam=hands[0] if len(hands)==1 else 'both'
    indices=[_SIDES.index(s) for s in hands]
    for side in hands:
        upper=rig.pose.bones[side+'_upper_arm']
        fore=rig.pose.bones[side+'_forearm']
        target=controls['hand0'+side]
        pole=controls['pole0'+side]
        if (upper.location.length>1.e-6 or upper.bone.use_connect or len(fore.constraints)!=1
                or fore.constraints[0].type!='IK' or fore.constraints[0].target!=target
                or fore.constraints[0].pole_target!=pole or fore.constraints[0].use_stretch
                or fore.constraints[0].chain_count!=2 or len(upper.constraints)>1
                or any(props._socket_owner(rig,c)!=target for c in upper.constraints)
                or pole.parent or pole.constraints or not props._sleeve_probes(rig,upper)):
            return
        for obj in (root,pole):
            ad=obj.animation_data
            if (props._locked(obj) or not ad or not ad.action or not ad.action_slot
                    or ad.action.library or ad.action.users>1 or ad.drivers or ad.nla_tracks
                    or obj.rotation_mode!='QUATERNION'):
                return
    sampled=frames[np.linspace(0,len(frames)-1,min(12,len(frames))).round().astype(int)]
    probe=turn._measure(scene,rig,skin,controls,sampled,detailed=True)
    indices=[i for i in indices if sum(any(_SIDES[i]+'_'+part in h for part in ('upper_arm','forearm'))
                                      or (len(hands)==1 and 'canopy:'+_SIDES[i]+'_upper_arm' in h)
                                      for h in probe[1])>=.3*len(sampled)]
    if not indices:
        return
    actor=shot['actors'][row['segment']]
    pose=source.observations(shot,actor,wh,rate)
    if (len(pose)!=len(frames) or not np.isfinite(pose).all()
            or np.max((pose[:,7:9,2]>=.65).mean(0))<.60):
        return
    before=turn._measure(scene,rig,skin,controls,frames,detailed=True,seam=seam)
    view,P,mat,head,body,front,across=_carrier(scene,rig,skin,cam,root,frames,wh)
    single=indices[0] if len(hands)==1 else None
    near=None
    if len(indices)==2:
        reach=np.linalg.norm(before[0][:,:,0]-before[0][:,:,2],axis=2)
        if min(np.median(reach,axis=0))<.21:
            near=int(np.argmin(np.median(reach,axis=0)))
    old_tip=root['octap_prop_tip']
    tip=max(.76,old_tip) if single is not None else old_tip
    # A stick grazing an otherwise clear sleeve needs neither a shoulder
    # change nor a new elbow pole. Keep its projected grip and use depth.
    prop_only=(single is not None and all(all(h.startswith('canopy:') for h in hits) for hits in before[1]))
    if prop_only:
        trial=mat.copy()
        depth=rig.pose.bones[_SIDES[single]+'_upper_arm'].bone.length*.27
        trial[:,:3,3]+=kin._unit(view[:,:3,3]-mat[:,:3,3])*depth
        point=trial[:,:3,3]
        rotation=None
    else:
        point,rotation=_placement(mat,view,head,body,front,across,single,tip,rate,near)
    if (not np.isfinite(point).all() or np.linalg.norm(point-mat[:,:3,3],axis=1).max()>.35
            or np.linalg.norm(np.diff(point-mat[:,:3,3],axis=0),axis=1).max()*rate>1.):
        return
    keys=point
    if rotation is not None:
        quats=np.array([tuple(Matrix(r).to_quaternion()) for r in rotation])
        for i in range(1,len(keys)):
            if quats[i]@quats[i-1]<0.:
                quats[i]*=-1.
        keys=np.column_stack([point,quats])
    parts={o:o.scale.z for o in root.children if o.type=='MESH'}
    history,actions=[],[]
    adopted=False
    try:
        with ExitStack() as stack:
            for i in indices:
                if i!=near and not prop_only:
                    _slide(rig,controls,i,history)
            if tip!=old_tip:
                for part in parts:
                    part.scale.z=tip/props.mesh.HUB_Z
                root['octap_prop_tip']=root['grip_to_hub_m']=tip
            if single is not None or near is not None:
                _write(scene,stack,actions,root,int(frames[0]),keys)
            if not prop_only and not _elbows(scene,rig,skin,controls,frames,indices,P,pose,wh,rate,stack,actions):
                return
            after=turn._measure(scene,rig,skin,controls,frames,detailed=True,seam=seam,neighbours=neighbours)
            if not _accept(before,after,indices,pose,P,wh):
                return
            for trial,new in actions:
                trial.commit(new)
        adopted=True
        return True
    finally:
        if not adopted:
            for upper,slide,previous in history:
                if previous is None:
                    slide.driver_remove('influence')
                    upper.constraints.remove(slide)
                else:
                    props._set_slide(upper,previous,slide)
            if tip!=old_tip:
                for part,value in parts.items():
                    part.scale.z=value
                root['octap_prop_tip']=root['grip_to_hub_m']=old_tip


def install(scene,data,shot,entries):
    from . import previs_prop_scene as props
    owners={e['key']:e for e in entries if e.get('new')}
    items=[]
    for _,key,rows in props._groups(data,shot['id']):
        if len(rows)!=1 or not _active(data,shot,rows[0]) or key not in owners:
            return
        rig=props._carrier(scene,shot,rows[0])
        controls=props._controls(scene,key)
        if not rig or not controls:
            return
        items.append((rig,rows[0],controls,owners[key]))
    if not items or len(items)!=len(shot['actors']) or len(set(r for r,*_ in items))!=len(items):
        return
    for rig,row,controls,entry in items:
        neighbours=[]
        for other,_,parts,_ in items:
            if other!=rig:
                neighbours.extend(props._skins(other))
                neighbours.extend(o for o in parts.values() if o.type=='MESH')
        try:
            if _attempt(scene,data,shot,row,rig,props._camera(scene,shot),controls,neighbours):
                entry['digest']=props._signature(controls,[rig])
                entry['summary']['sleeve_clearance']=True
        except (ValueError,TypeError,KeyError,IndexError,RuntimeError,ArithmeticError):
            continue
