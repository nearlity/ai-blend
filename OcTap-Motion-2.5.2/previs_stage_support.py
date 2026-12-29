"""Keep the generated support points attached to the finite stage.

A moving perspective centre is not evidence a seated pelvis moves. Recover
camera translation from contacts, keeping the observed character bearings.
"""
import numpy as np


def near_edge(scene,shot,actors,lead,camera,initial):
    near,far=[],[]
    base=camera.y
    for t in np.unique(np.linspace(shot['first']+1,shot['end'],26).astype(int)):
        scene.frame_set(int(t))
        for rig,row in actors:
            if rig.hide_render or (row['support']!='deck' and rig!=lead):
                continue
            for side in ('left','right'):
                b=rig.pose.bones[side+'_foot']
                for v in (b.head,b.tail):
                    (near if row['support']=='deck' else far).append((rig.matrix_world@v).y-base)
    if near and far:
        return max(1.,min(min(far)-.17,max(initial,max(near)+.17)))
    return initial


def _recover_level(camera,actors,samples,updates,lead,frames,camera_delta):
    # For a second contact plane, camera elevation and vertical shift can
    # preserve two bearings simultaneously. Require a well separated baseline.
    from .previs_stage_scene import _curves
    current=camera.data
    if current.users!=1 or any(c.data_path=='shift_y' for c in _curves(current)):
        return
    near=next((o for o,r in actors if r['role']=='occluder' and o in updates),None)
    if near is None:
        return
    ds=[]
    dz=[]
    baseline=np.median(np.asarray(samples[lead])[:,5])-camera.matrix_world.translation.y
    for obj in (near,lead):
        t,_,shift=updates[obj]
        ds.append(np.interp(frames,t,np.asarray(samples[obj])[:,5])-camera.matrix_world.translation.y)
        dz.append(np.interp(frames,t,shift[:,2]))
    if baseline<.7 or np.median(ds[1]-ds[0])<.66:
        return
    slope=(dz[1]-dz[0])/np.maximum(.58,ds[1]-ds[0])
    shift=np.clip(float(np.median(slope))*current.lens/current.sensor_width,-.18,.18)
    if abs(current.shift_y+shift)>.27:
        return
    current.shift_y+=shift
    camera_delta[:,2]-=_blur(ds[1][:,None],2.8)[:,0]*shift*current.sensor_width/current.lens


def rear_distance(scene,shot,actors,focus):
    # The rotated far edge obeys y + abs(x) = edge in the camera basis.
    inner,outer=[],[]
    for t in np.unique(np.linspace(shot['first']+1,shot['end'],24).astype(int)):
        scene.frame_set(int(t))
        for rig,row in actors:
            if rig.hide_render:
                continue
            for side in ('left','right'):
                bone=rig.pose.bones[side+'_foot']
                for v in (bone.head,bone.tail):
                    p=rig.matrix_world@v-focus
                    (outer if row['support']=='ground' else inner).append((p.x,p.y))
    return _corner(inner,outer)


def _corner(inner,outer):
    candidates=[]
    for dx in np.linspace(-.82,.82,33):
        back=[y+abs(x-dx) for x,y in inner]
        front=[y+abs(x-dx) for x,y in outer]
        edge=_boundary(back,front)
        violation=max(0.,max(back,default=0.)+.13-edge)+max(0.,edge+.10-min(front,default=20.))
        cost=8.*violation+.22*abs(dx)+.24*abs(edge-1.13)
        candidates.append((cost,float(dx),edge))
    return min(candidates)[1:]


def _boundary(inner,outer):
    edge=max([.93]+[p+.14 for p in inner])
    if outer:
        edge=min(edge,max(.93,min(outer)-.11))
    return min(2.2,edge)


def standing(scene,rig,row):
    from mathutils import Vector
    from .previs_stage_scene import _curves
    values=[]
    for (f,*_) in row['keys']:
        scene.frame_set(int(f))
        hips=rig.pose.bones['hips']
        height=hips.head.z-min(rig.pose.bones[side+'_foot'].head.z for side in ('left','right'))
        values.append(height)
    if not values or np.percentile(values,25)>.61:
        return
    # Preserve the upper body and the measured yaw. Correct a squat inferred
    # from a chest crop, only on the lower floor in a standing conversation.
    keys={}
    for (f,*_),height in zip(row['keys'],values):
        scene.frame_set(int(f))
        amount=float(np.clip((.73-height)/.20,0.,1.))*.88
        for side,sign in (('left',1),('right',-1)):
            thigh,shin,foot=[rig.pose.bones[side+'_'+part] for part in ('thigh','shin','foot')]
            parent=thigh.parent.matrix
            for bone,child,target in ((thigh,shin,(sign*.068,-.083,-1.)),(shin,foot,(0.,.10,-1.))):
                axis=child.head-bone.head
                adjust=axis.rotation_difference(Vector(target))
                end=(adjust@bone.matrix.to_quaternion()).to_matrix().to_4x4()
                end.translation=bone.head
                local=bone.bone.convert_local_to_pose(end,bone.bone.matrix_local,invert=True,
                    parent_matrix=parent,parent_matrix_local=bone.parent.bone.matrix_local)
                q=bone.rotation_quaternion.slerp(local.to_quaternion(),amount)
                seq=keys.setdefault(bone.name,[])
                if seq:
                    q.make_compatible(seq[-1][1])
                seq.append((int(f),q))
                parent=end
    for name,samples in keys.items():
        bone=rig.pose.bones[name]
        for curve in _curves(rig):
            if curve.data_path==bone.path_from_id('rotation_quaternion'):
                curve.keyframe_points.clear()
        for t,q in samples:
            bone.rotation_quaternion=q
            bone.keyframe_insert('rotation_quaternion',frame=t,group=name)


def _blur(values,width):
    radius=max(1,int(round(width*2)))
    kernel=np.exp(-.5*(np.arange(-radius,radius+1)/max(.6,width))**2)
    return np.column_stack([np.convolve(np.pad(v,radius,mode='edge'),kernel/kernel.sum(),'valid') for v in values.T])


def _lock(hip,weight,tolerance):
    centre=np.median(hip[weight>.8,:2],axis=0)
    away=hip[:,:2]-centre
    scale=np.maximum(0.,1.-tolerance/np.maximum(1.e-5,np.linalg.norm(away,axis=1)))
    offset=-weight[:,None]*scale[:,None]*away
    return centre,offset


def _delta(obj,times,positions,tolerance,path='delta_location'):
    from .previs_stage_scene import _curves,_simple_keys
    if len(times)<2:
        return
    data=np.column_stack((times,positions))
    for curve in _curves(obj):
        if curve.data_path==path:
            curve.keyframe_points.clear()
    if obj.type=='CAMERA' and obj.get('octap_stage_pitch') and not obj.animation_data:
        # Blender can reuse a previously unlinked camera action on insertion.
        import bpy
        anim=obj.animation_data_create()
        anim.action=bpy.data.actions.new(obj.name+' · 俯拍支撑')
        anim.action_slot=anim.action.slots.new(id_type='OBJECT',name=obj.name)
    for i in _simple_keys(data,tolerance):
        setattr(obj,path,positions[i])
        obj.keyframe_insert(path,frame=float(times[i]),group='场地接触')
    for curve in _curves(obj):
        if curve.data_path==path:
            for pt in curve.keyframe_points:
                pt.interpolation='LINEAR'


def _sole(body,rig):
    from .previs_stage_scene import _bottom
    if body is None:
        return _bottom(rig)
    import bpy
    ev=body.evaluated_get(bpy.context.evaluated_depsgraph_get())
    if not len(ev.data.vertices):
        return _bottom(rig)
    return float(min(v[2] for v in ev.bound_box)*ev.matrix_world[2][2]+ev.matrix_world[2][3]) if (
        abs(ev.matrix_world[2][0])+abs(ev.matrix_world[2][1])<1.e-5 and ev.matrix_world[2][2]>0
    ) else min((ev.matrix_world@v.co).z for v in ev.data.vertices)


def _short_support(scene,actors,deck,fps):
    from .previs_stage_scene import _curves
    for rig,row in actors:
        if (row['support']!='deck' or row['last']-row['first']>.23*fps or
                row['evidence']['feet_ratio']<.8 or any(c.data_path=='location' for c in _curves(rig))):
            continue
        mesh=next((o for o in rig.children if o.type=='MESH' and o.find_armature()==rig),None)
        gaps=[]
        for f in range(row['first'],row['last']+1):
            scene.frame_set(f)
            if not rig.hide_render:
                gaps.append(_sole(mesh,rig)-deck)
        if len(gaps)>=2 and max(gaps)-min(gaps)<.04 and .08<min(gaps)<.25:
            rig.location.z-=min(gaps)-.002


def refine(scene,shot,stage,actors,lead,root,hips,deck,cam,fps):
    from .previs_stage_scene import _curves,_hip
    view=stage['view']
    sitting=hips is not None and root.get('seat_start') is not None and view in ('deck','overhead','portrait')
    if view=='deck' and not sitting:
        _short_support(scene,actors,deck,fps)
        return hips
    if not sitting and view not in ('audience','boundary','portrait'):
        return hips
    if cam.parent or cam.constraints or not any(c.data_path=='location' for c in _curves(lead)):
        return hips
    eligible=[]
    for rig,row in actors:
        if len(row.get('keys') or ())<2 or row.get('covered_by') is not None:
            continue
        if any(c.data_path=='location' for c in _curves(rig)) or (
                view in ('boundary','audience') and row['role']=='background' and
                row['support']=='ground' and row['evidence']['feet_ratio']<.05):
            eligible.append((rig,row))
    if not any(rig==lead for rig,_ in eligible):
        return hips
    meshes={rig:next((m for m in rig.children if m.type=='MESH' and m.find_armature()==rig),None) for rig,row in eligible}
    stride=1 if view in ('deck','boundary') else max(1,round(fps/12))
    first,last=shot['first']+1,shot['end']
    frames=sorted(set(range(first,last+1,stride))|{first,last}|{
        int(t) for r,a in eligible for t in (a['first'],a['last']) if first<=t<=last})
    frames=sorted(set(frames)|{p['anchor'] for _,a in eligible for p in a.get('persistence',())})
    # One dependency-graph evaluation per sampled frame for the entire group.
    samples={rig:[] for rig,row in eligible}
    cameras=[]
    for f in frames:
        scene.frame_set(f)
        cameras.append(cam.delta_location[:])
        for rig,row in eligible:
            if rig.hide_render:
                continue
            samples[rig].append([f,*rig.location,*_hip(rig),_sole(meshes[rig],rig)])
    if len(samples[lead])<3:
        return hips
    ref=np.array(samples[lead])
    times=ref[:,0]
    common=np.zeros((len(times),3))
    if sitting:
        weight=np.clip((times-root['seat_start'])/max(1,.34*fps),0.,1.)
        if root['first']==root['seat_start']:
            weight[:]=1.
        if not np.any(weight>.8):
            return hips
        centre,offset=_lock(ref[:,4:7],weight,.042)
        # Extreme depth before the stop is commonly a partially seen face.
        # Limit motion behind the corner, bringing the camera along with it.
        offset[:,1]=np.minimum(offset[:,1],centre[1]+.28-ref[:,5])
        common[:,:2]=offset
        hips=np.column_stack((times,ref[:,4:6]+offset,ref[:,6]))
        settled=hips[weight>.8].copy()
        settled[:,1:3]=centre
        hips=settled
    updates={}
    for rig,row in eligible:
        if len(samples[rig])<2:
            continue
        data=np.asarray(samples[rig])
        t=data[:,0]
        delta=np.column_stack([np.interp(t,times,col) for col in common.T])
        if view=='boundary' and row['support']=='deck':
            delta[:,2]=np.clip(deck+.703-data[:,7],-.4,.74)
        else:
            floor=deck-(.7 if view=='overhead' and row['support']=='ground' else 0.)
            dz=floor-data[:,7]+.003
            if sitting and rig==lead:
                # Once seated the contact is the stool. Feet may swing clear.
                sit=floor+.453-data[:,6]
                dz=(1.-weight)*dz+weight*np.maximum(sit,dz-.009)
            dz=np.clip(dz,-.72,.65)
            delta[:,2]=dz
        updates[rig]=(t,data[:,1:4],delta)
    if lead not in updates:
        return hips
    from . import previs_stage_persistence as persistence
    persistence.reserve_ground(eligible,samples,updates,view,fps)
    common[:,2]=updates[lead][2][:,2]
    camera_delta=_blur(common,max(.75,fps*.058/stride))
    if np.linalg.norm(camera_delta[:,:2],axis=1).max()>3.5:
        return None if not sitting else ref[:,[0,4,5,6]]
    for rig,(t,base,delta) in updates.items():
        if view=='portrait' and rig!=lead:
            delta[:,2]=np.interp(t,times,common[:,2])
        if np.max(np.abs(delta))>.006:
            _delta(rig,t,base+delta,.009,'location')
    correction=np.column_stack([np.interp(frames,times,col) for col in camera_delta.T])
    if view=='boundary':
        _recover_level(cam,actors,samples,updates,lead,frames,correction)
    _delta(cam,frames,np.asarray(cameras)+correction,.007)
    scene.frame_set(first)
    return hips
