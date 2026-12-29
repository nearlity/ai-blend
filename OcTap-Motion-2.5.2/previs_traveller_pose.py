"""Fit a grounded participant to observed horizontal clothing boundaries without changing other poses."""
import numpy as np


def actor_key(rig):
    return str(rig.get('octap_previs_actor')), int(rig.get('octap_previs_actor_segment', -1))


def _generation_collection(scene, rig):
    if len(rig.users_scene) != 1 or rig.users_scene[0] != scene:
        return None
    collections = set(scene.collection.children_recursive) | {scene.collection}
    owners = [collection for collection in rig.users_collection if collection in collections]
    return owners[0] if len(owners) == 1 else None


def _action_signature(helper):
    import hashlib
    from .compat import action_curves
    animation = helper.animation_data
    if not animation or not animation.action:
        return ''
    digest = hashlib.sha256()
    for curve in action_curves(animation.action, animation.action_slot):
        digest.update(repr((curve.data_path, curve.array_index, curve.mute)).encode())
        for key in curve.keyframe_points:
            digest.update(repr((tuple(key.co), tuple(key.handle_left), tuple(key.handle_right),
                                key.interpolation, key.handle_left_type, key.handle_right_type)).encode())
    return digest.hexdigest()


def prepare_retake(scene, shot, before):
    """Carry user-authored hierarchy through replacement of a generated travelling actor."""
    shot_id = str(shot['id'])
    rigs = [rig for rig in scene.objects if rig.type == 'ARMATURE'
            and rig.get('octap_previs_shot_id') == shot_id and rig.get('octap_travel_adjusted')]
    protected = {}
    retired_actions = []
    for rig in rigs:
        if rig in before['objects']:
            raise ValueError('过道人物与原工程共享对象，无法独立重做此镜')
        helper = next((obj for obj in scene.objects if obj.get('octap_previs_shot_id') == shot_id
                       and obj.get('octap_travel_actor') == actor_key(rig)[0]
                       and obj.get('octap_travel_segment') == actor_key(rig)[1]), None)
        children = [obj for obj in rig.children if obj.get('octap_previs_shot_id') != shot_id]
        keep_helper = bool(helper and (helper.parent or children or any(obj != rig for obj in helper.children)
                           or helper.constraints or tuple(helper.scale) != (1., 1., 1.)
                           or any(helper.delta_location) or tuple(helper.delta_scale) != (1., 1., 1.)
                           or helper.animation_data and (helper.animation_data.drivers or helper.animation_data.nla_tracks)
                           or helper.get('octap_travel_keys') != _action_signature(helper)))
        if helper and not keep_helper and helper.animation_data and helper.animation_data.action:
            retired_actions.append(helper.animation_data.action)
        if helper and rig.parent == helper and not children and not keep_helper:
            continue
        if any(obj in before['objects'] for obj in children) or (keep_helper and helper in before['objects']):
            raise ValueError('手动父子关系跨越两个工程，无法在此镜副本中更换人物')
        if keep_helper:
            # remove_cut scopes its removal by shot ID. Retain this particular
            # user-edited controller and put the ID back after its actor exists.
            del helper['octap_previs_shot_id']
        parent = rig.parent if rig.parent != helper or keep_helper else None
        if parent and parent != helper and parent.get('octap_previs_shot_id') == shot_id:
            raise ValueError('手动父级也在本镜的替换范围，请保留原预演')
        child_links = [(child, child.parent_type, child.parent_bone, child.matrix_parent_inverse.copy(),
                        child.matrix_basis.copy()) for child in children]
        for child in children:
            child.parent = None
        protected[actor_key(rig)] = (parent, rig.parent_type, rig.parent_bone,
                                      rig.matrix_parent_inverse.copy(), rig.matrix_basis.copy(), helper if keep_helper else None,
                                      child_links)
    return protected, retired_actions


def restore_retake(scene, shot_id, protected, retired_actions, before):
    import bpy
    for action in retired_actions:
        if action not in before['actions'] and not action.users:
            bpy.data.actions.remove(action)
    if not protected:
        return
    actors = {actor_key(obj): obj for obj in scene.objects
              if obj.type == 'ARMATURE' and obj.get('octap_previs_shot_id') == shot_id}
    for key, (parent, parent_type, bone, inverse, basis, helper, children) in protected.items():
        rig = actors.get(key)
        if rig is None:
            raise ValueError('重算未找回带手动父子关系的过道人物，请保留原工程')
        rig.parent = parent
        if parent:
            rig.parent_type, rig.parent_bone, rig.matrix_parent_inverse = parent_type, bone, inverse
        rig.matrix_basis = basis
        rig['octap_travel_adjusted'] = True
        if helper:
            helper['octap_previs_shot_id'] = shot_id
            rig['octap_travel_helper'] = helper
            rig['octap_source_clothing_fit'] = helper.name
        for child, kind, child_bone, child_inverse, basis in children:
            child.parent = rig
            child.parent_type, child.parent_bone = kind, child_bone
            child.matrix_parent_inverse, child.matrix_basis = child_inverse, basis


def project(points,world,K):
    points=(points-world[:3,3])@world[:3,:3]
    if np.any(points[:,2]>=-.08):return None
    return np.column_stack((K[0,2]-K[0,0]*points[:,0]/points[:,2],
                            K[1,2]+K[1,1]*points[:,1]/points[:,2]))


def boundaries(xy,faces,y_values):
    starts=xy[faces]
    ends=np.roll(starts,-1,axis=1)
    ax=starts[:,:,0];ay=starts[:,:,1];bx=ends[:,:,0];by=ends[:,:,1]
    slope=(bx-ax)/np.where(abs(by-ay)>1e-9,by-ay,1.)
    out=[]
    for y in y_values:
        active=(ay>y)!=(by>y)
        if not np.any(active):return None
        x=ax[active]+(y-ay[active])*slope[active]
        out.append([x.min(),x.max()])
    return np.array(out)


def optimize(shapes,size):
    h=size[1]
    if len(shapes)<4:return
    reference=shapes[len(shapes)//2]
    _,_,cam,K,pivot,_=reference
    across=cam[:2,0];across=across/max(1e-6,np.linalg.norm(across))
    forward=np.array([-across[1],across[0]])
    depth=float((pivot-cam[:3,3])@(-cam[:3,2]))
    if depth<.8:return
    limits=np.array([min(.9,.1*depth),min(1.6,.17*depth),.88])
    def transform(vector):
        offset=np.r_[vector[0]*across+vector[1]*forward,0.]
        angle=vector[2];c,s=np.cos(angle),np.sin(angle)
        rotate=np.array([[c,-s,0],[s,c,0],[0,0,1.]])
        return offset,rotate
    def read(vector):
        offset,rot=transform(vector);rs=[]
        for verts,faces,camera,lens,root,rows in shapes:
            xy=project((verts-root)@rot.T+root+offset,camera,lens)
            edges=None if xy is None else boundaries(xy,faces,rows[:,0])
            if edges is None:return
            rs.append(edges-rows[:,1:])
        return rs
    base=read(np.zeros(3))
    if base is None:return
    observed=np.concatenate([s[-1][:,1:] for s in shapes])
    generated=observed+np.concatenate(base)
    ratio=np.median(np.diff(generated,axis=1)/np.maximum(1.,np.diff(observed,axis=1)))
    typical=float(np.mean(np.abs(np.concatenate(base))))
    if not .25<ratio<.82 or typical<.026*h:return
    frame_error=np.array([np.abs(row).mean() for row in base])
    def cost(vector):
        residuals=read(vector)
        if residuals is None:return 100_000.
        total=np.concatenate(residuals)
        errors=np.array([np.abs(row).mean() for row in residuals])
        spill=np.maximum(0.,errors-frame_error-.008*h)
        return float(np.mean(np.abs(total))+1.7*spill.max()+.0009*h*(abs(vector[0])+abs(vector[1])+abs(vector[2])))
    options=[]
    for yaw in np.linspace(-limits[2],limits[2],7):
        for distance in np.linspace(-limits[1],limits[1],7):
            guess=np.array([0.,distance,yaw]);r=read(guess)
            if r is None:continue
            dx=-np.median(np.concatenate(r).mean(1))*depth/K[0,0]
            guess[0]=np.clip(dx,-limits[0],limits[0])
            options.append((cost(guess),guess.copy()))
    if not options:return
    result=[]
    for _,start in sorted(options,key=lambda x:x[0])[:3]:
        best=start;score=cost(best);step=np.array([.035,.11,.1])
        for _ in range(6):
            for _ in range(5):
                trials=[np.clip(best+d*step,-limits,limits) for d in np.r_[np.eye(3),-np.eye(3)]]
                ratings=[cost(v) for v in trials];j=int(np.argmin(ratings))
                if ratings[j]>=score-.004:break
                best,score=trials[j],ratings[j]
            step*=.5
        result.append((score,best))
    score,best=min(result,key=lambda q:q[0]);after=read(best)
    previous=np.array([np.abs(row).mean() for row in base]);following=np.array([np.abs(row).mean() for row in after])
    if (np.mean(following)>=.76*np.mean(previous) or np.median(previous-following)<.012*h
            or np.any(following>previous+.02*h) or np.any((previous<.018*h)&(following>.032*h))):
        return
    offset,_=transform(best)
    return dict(translation=offset.tolist(),yaw_radians=float(best[2]),source_rows=len(observed),
                source_frames=len(shapes),mean_edge_error_px_before=round(typical,3),
                mean_edge_error_px_after=round(float(np.mean(np.abs(np.concatenate(after)))),3),
                frame_error_px=list(zip(previous.round(3).tolist(),following.round(3).tolist())))

def _native_shape(scene, camera, rig, rows, size):
    import bpy
    from .agent_screen_pose import Projection
    projection=Projection(scene,camera)
    if projection.unit is None:return
    points=[];triangles=[]
    dep=bpy.context.evaluated_depsgraph_get()
    for child in rig.children:
        if child.type!='MESH' or child.hide_render:continue
        obj=child.evaluated_get(dep);mesh=obj.data
        mesh.calc_loop_triangles()
        offset=len(points)
        points.extend([tuple(obj.matrix_world@v.co) for v in mesh.vertices])
        triangles.extend([[i+offset for i in t.vertices] for t in mesh.loop_triangles])
    if not triangles:return
    w,h=size
    K=np.array([[w*projection.unit/projection.span_x,0.,-w*projection.left/projection.span_x],
                [0.,h*projection.unit/projection.span_y,h*projection.top/projection.span_y],[0.,0.,1.]])
    root=rig.matrix_world@rig.pose.bones['hips'].head
    return np.array(points),np.array(triangles),np.array(projection.world),K,np.array(root),np.array(rows)


def _rival_rays(scene, camera, rig, size, points):
    import bpy
    from .agent_screen_pose import Projection
    projection=Projection(scene,camera);origin=projection.world.translation
    dep=bpy.context.evaluated_depsgraph_get()
    owners={};result={}
    for x,y in points:
        ray=(projection.unproject((x/size[0],y/size[1]),1.)-origin).normalized()
        hit,loc,n,index,obj,matrix=scene.ray_cast(dep,origin,ray)
        if not hit or obj.hide_render:continue
        if obj.name not in owners:owners[obj.name]=obj.find_armature()
        owner=owners[obj.name]
        if owner and owner!=rig:result[(x,y)]=owner.name
    return result


def fit_native(scene,camera,rig,shot,actor,data):
    witness=actor.get('travel_garment')
    if not witness or rig.parent or rig.get('octap_custom_character') or rig.get('octap_block_preset')!='REFERENCE':return
    collection = _generation_collection(scene, rig)
    if collection is None:return
    size=(data['width'],data['height'])
    if list(size)!=witness.get('size'):return
    if list(map(str,actor.get('source_person_ids',[])))!=[witness['source_id']]:return
    from . import previs_source_joints
    sample=previs_source_joints.observations(shot,actor,size,data['fps'])
    a=witness['observed_start'];b=witness['observed_end']
    if sample is not None:
        points=sample[a:b+1,5:];valid=(points[:,:,2]>=.65)&(points[:,:,0]>=0)&(points[:,:,0]<size[0])&(points[:,:,1]>=0)&(points[:,:,1]<size[1])
        if np.any(valid):return
    import bpy
    from mathutils import Matrix,Vector
    first=shot['first']+1;f0=scene.frame_current;sub=scene.frame_subframe;helper=None
    try:
        shapes=[]
        for frame,rows in zip(witness['local_frames'],witness['bands']):
            scene.frame_set(first+frame);bpy.context.view_layer.update()
            if rig.hide_render:return
            value=_native_shape(scene,camera,rig,rows,size)
            if value is None:return
            shapes.append(value)
        fit=optimize(shapes,size)
        if not fit:return
        offset=Vector(fit['translation']);angle=fit['yaw_radians'];protected={};centres={};weights={}
        from . import previs_traveller_guard as guard
        for local in range(a,b+1):
            scene.frame_set(first+local)
            if rig.hide_render:continue
            data_row=_native_shape(scene,camera,rig,[],size)
            if data_row is None:return
            verts,_,cam,K,root,_=data_row;centres[first+local]=Vector(root.tolist())
            target=guard.reference(local,witness['local_frames'],witness['bands'],data['fps'])
            weights[first+local]=guard.supported_weight(data_row,target,np.array(offset),angle,size[1],project,boundaries)
            rot=np.array(Matrix.Rotation(angle,3,'Z'))
            pix=project((verts-root)@rot.T+root+np.array(offset),cam,K)
            if pix is None:return
            lo=np.maximum((0,0),np.floor(pix.min(0)).astype(int))
            hi=np.minimum(np.array(size)-1,np.ceil(pix.max(0)).astype(int))
            stride=max(3,round(size[1]/44))
            check=[(x,y) for y in range(lo[1],hi[1]+1,stride) for x in range(lo[0],hi[0]+1,stride)]
            protected[first+local]=_rival_rays(scene,camera,rig,size,check)
        if len(centres)<len(shapes):return
        weights=guard.continuous_weights(weights,data['fps'])
        if sum(weights.values())<.18*data['fps']:return
        fit['weight_by_scene_frame']={str(f):round(v,3) for f,v in weights.items()}
        helper=bpy.data.objects.new('过道衣缘 · 站位修正',None)
        collection.objects.link(helper);helper.rotation_mode='QUATERNION'
        helper['octap_previs_shot_id']=str(shot['id'])
        helper['octap_travel_actor'], helper['octap_travel_segment'] = actor_key(rig)
        start=min(centres);end=max(centres)
        rig.parent=helper
        for frame,pivot in sorted(centres.items()):
            weight=weights[frame]
            rotation=Matrix.Rotation(weight*angle,3,'Z')
            helper.rotation_quaternion=rotation.to_quaternion()
            helper.location=pivot-rotation@pivot+weight*offset
            helper.keyframe_insert('rotation_quaternion',frame=frame);helper.keyframe_insert('location',frame=frame)
        for frame in (start-1,end+1):
            helper.location=(0,0,0);helper.rotation_quaternion=(1,0,0,0)
            helper.keyframe_insert('rotation_quaternion',frame=frame);helper.keyframe_insert('location',frame=frame)
        from .compat import action_curves
        for curve in action_curves(helper.animation_data.action):
            for key in curve.keyframe_points:key.interpolation='LINEAR'
        for frame,remote in protected.items():
            if not remote:continue
            scene.frame_set(frame)
            if _rival_rays(scene,camera,rig,size,remote)!=remote:return
        # Retained as a separate transform. The actor's original FK action and
        # the walking pelvis trajectory stay directly editable.
        import json
        helper['octap_source_clothing_fit']=json.dumps(fit)
        helper['octap_travel_keys'] = _action_signature(helper)
        rig['octap_travel_adjusted'] = True
        rig['octap_travel_helper'] = helper
        rig['octap_source_clothing_fit']=helper.name
        helper=None
        return fit
    finally:
        if helper is not None:
            rig.parent=None
            action=helper.animation_data.action if helper.animation_data else None
            bpy.data.objects.remove(helper,do_unlink=True)
            if action and not action.users:bpy.data.actions.remove(action)
        scene.frame_set(f0,subframe=sub)

