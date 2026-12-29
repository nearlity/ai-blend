"""Place newly baked co-stars against independently tracked crowns in the final shot camera."""
import math
import numpy as np

from .agent_screen_pose import Head, Projection


def _smooth(values, span):
    # Blender itself may not have SciPy.
    pad = np.pad(values,[(span,span)]+[(0,0)]*(values.ndim-1),mode='edge')
    w = np.hanning(2*span+3)[1:-1]
    return np.tensordot(np.lib.stride_tricks.sliding_window_view(pad,2*span+1,axis=0),w/w.sum(),axes=(-1,0))


def _turn(rig, target, weight, cropped, *, head_only=False):
    """Bound the turn to the partner; keep the original pitch and limb articulation."""
    from mathutils import Matrix, Vector
    import bpy
    result = {}
    parts = (('neck',.90,48.),) if head_only else (('hips',.38*cropped,45.),
                                                   ('upper_chest',.50,27.),('neck',.90,48.))
    for name,share,limit in parts:
        bone=rig.pose.bones.get(name)
        if bone is None:
            continue
        head=rig.pose.bones['head']
        facing=(rig.matrix_world@head.matrix@head.bone.matrix_local.inverted()).to_3x3()@Vector((0,-1,0))
        facing.z=0.
        toward=target.copy();toward.z=0.
        if min(facing.length,toward.length)<.001:
            continue
        yaw=math.atan2(facing.cross(toward).z,facing.dot(toward))
        angle=weight*np.clip(share*yaw,-math.radians(limit),math.radians(limit))
        if abs(angle)>.0001:
            world=rig.matrix_world@bone.matrix
            moved=Matrix.Rotation(angle,4,'Z')@world
            moved.translation=world.translation
            bone.matrix=rig.matrix_world.inverted()@moved
            bpy.context.view_layer.update()
        result[name]=bone.rotation_quaternion.copy()
    if target.length>.001:
        bone=rig.pose.bones['head']
        world=rig.matrix_world@bone.matrix
        forward=(world@bone.bone.matrix_local.inverted()).to_3x3()@Vector((0,-1,0))
        correction=forward.rotation_difference(target)
        angle=min(correction.angle,math.radians(55.))*weight
        if angle>.0001:
            moved=Matrix.Rotation(angle,4,correction.axis)@world
            moved.translation=world.translation
            bone.matrix=rig.matrix_world.inverted()@moved
            bpy.context.view_layer.update()
        result['head']=bone.rotation_quaternion.copy()
    return result


def fit(scene,camera,shot,actors,data):
    import bpy
    from mathutils import Vector
    if len(actors)!=2 or camera.data.type!='PERSP':
        return
    actors=sorted(actors,key=lambda item:item[1]['contact_pair_view'][1])
    entries=[actor['contact_pair_view'] for rig,actor in actors]
    if (entries[0][0]!=entries[1][0] or [v[1] for v in entries]!=[0,1]
            or any(rig.parent or rig.constraints or rig.get('octap_custom_character')
                   or rig.get('octap_block_preset')!='REFERENCE' for rig,actor in actors)):
        return
    fps=data['fps']
    with np.load(entries[0][0],allow_pickle=False) as archive:
        ticks=archive['pair_frames']*fps/float(archive['fps'])
        samples=archive['pair_heads'].copy()
        size=archive['size'].copy()
        order=archive['pair_order'].copy()
    sec=shot['end']-shot['first'];times=np.arange(sec)
    ticks2=np.clip(times,ticks[0],ticks[-1])
    view=np.stack([np.interp(ticks2,ticks,x) for x in samples.reshape(len(samples),6).T],axis=1).reshape(sec,2,3)
    view=_smooth(view,max(1,round(.07*fps)))
    owner=_smooth(np.interp(ticks2,ticks,order),max(2,round(.18*fps)))
    # Do not bridge unobserved returns or change the measured opening separation.
    nearest=np.minimum(abs(times-ticks[np.searchsorted(ticks,times).clip(0,len(ticks)-1)]),
                       abs(times-ticks[(np.searchsorted(ticks,times)-1).clip(0,len(ticks)-1)]))
    envelope=np.clip((times-ticks[0])/max(2,.4*fps),0,1)*np.clip(1-nearest/max(3.,.24*fps),0,1)
    # Isolated witnesses are deliberately sampled at a different frame rate.
    envelope[nearest<=1]=np.clip((times[nearest<=1]-ticks[0])/max(2,.4*fps),0,1)
    semantic=next((s for s in (data.get('scene_continuity',{}).get('performance_candidates') or {}).get('shots',[])
                   if str(s.get('shot'))==str(shot['id'])),{})
    facing=any('kiss' in str(action).lower() for person in semantic.get('subjects',[]) for action in person.get('actions',[]))
    from .previs_contact_native import protected_intervals
    protected = [protected_intervals(shot, actor) for _, actor in actors]
    rigs=[item[0] for item in actors]
    heads=[Head(scene,rig) for rig in rigs]
    records=[]
    begin=scene.frame_current
    try:
        for t in times:
            frame=int(shot['first']+t+1)
            scene.frame_set(frame)
            if any(first <= t < end for group in shot.get('contact_groups', ())
                   for first, end in (group.get('transition_ranges') or group.get('construction_ranges', ()))):
                records.append((frame, [rig.delta_location.copy() for rig in rigs], [{}, {}]))
                continue
            pr=Projection(scene,camera)
            actual=[h.measure(rig,pr) for h,rig in zip(heads,rigs)]
            target=[]
            widths=[];depth=[]
            pixels=view[t,:,:2]/size
            for a,(_,span,xyz,z) in enumerate(actual):
                radius=view[t,a,2]/size[0]
                width=np.clip(span,1.85*radius,2.30*radius)
                widths.append(float(span*z*pr.span_x/pr.unit))
                depth.append(float(z*span/max(width,.0001)))
            depth=np.asarray(depth)
            # Positive means the first crown covers the second. If overlap
            # colour is ambiguous, relative measured widths retain precedence.
            sep=np.linalg.norm(np.diff(view[t,:,:2],axis=0))
            coverage=np.clip(2.-sep/max(1.,view[t,:,2].sum()),0.,1.)
            if coverage and abs(owner[t])>.28:
                front,back=(0,1) if owner[t]>0 else (1,0)
                change=max(0,.65*max(widths)-(depth[back]-depth[front]))
                depth[[front,back]]+=np.array([-.5,.5])*change*coverage*np.clip((abs(owner[t])-.28)/.48,0,1)
            if facing and coverage:
                # A partly hidden crown can look much smaller than the head
                # actually is. A witnessed facial contact precludes a
                # separation of several body lengths along the sightline.
                separation=depth[0]-depth[1]
                limit=.95*max(widths)
                shift=(separation-np.clip(separation,-limit,limit))*min(1.,coverage*1.7)
                depth+=np.array([-.5,.5])*shift
            for a,(_,_,xyz,_) in enumerate(actual):
                target.append(xyz.lerp(pr.unproject(pixels[a],max(pr.near*2,depth[a])),float(envelope[t])))
            bones=[{},{}]
            fixed = [any(first <= t < end for first,end in spans) for spans in protected]
            for a,rig in enumerate(rigs):
                if not (facing or fixed[a]):
                    continue
                cropped=np.clip((view[t,a,2]/size[1]-.045)/.055,0,1)
                toward=pr.view.to_3x3()@(target[1-a]-target[a])
                # Two separate profiles establish a lateral gaze even
                # when a partially obscured head underestimates depth.
                if abs(view[t,0,0]-view[t,1,0])>.72*max(view[t,:,2]):
                    toward.z=np.clip(toward.z,-.38*abs(toward.x),.38*abs(toward.x))
                bones[a]=_turn(rig,pr.world.to_3x3()@toward,coverage*envelope[t],cropped,head_only=fixed[a])
            delta=[]
            for a,rig in enumerate(rigs):
                current=rig.matrix_world@rig.pose.bones['head'].matrix@heads[a].center
                delta.append(rig.delta_location.copy() if fixed[a] else rig.delta_location.copy()+target[a]-current)
            records.append((frame,delta,bones))
        previous=[{},{}]
        for frame,delta,bones in records:
            for a,rig in enumerate(rigs):
                rig.delta_location=delta[a]
                rig.keyframe_insert(data_path='delta_location',frame=frame,group='双人位置')
                for name,quat in bones[a].items():
                    pb=rig.pose.bones[name]
                    if name in previous[a]:quat.make_compatible(previous[a][name])
                    pb.rotation_quaternion=quat
                    pb.keyframe_insert(data_path='rotation_quaternion',frame=frame,group=name)
                    previous[a][name]=quat
        for rig in rigs:rig['octap_contact_view_frames']=int(np.count_nonzero(envelope>.5))
        for group in shot.get('contact_groups', ()):
            for first,end in (group.get('transition_ranges') or group.get('construction_ranges', ())):
                envelope[first:end] = 0.
        _partner_contacts(scene,camera,shot,actors,data,view,size,envelope)
    finally:
        scene.frame_set(begin)


def _phone_evidence(points, fps):
    """Select the anatomical side only when a sustained raised wrist wins."""
    scores=[]
    masks=[]
    for side in (0,1):
        wrist,ear,shoulder=points[:,[9+side,3+side,5+side]].transpose(1,0,2)
        height=np.maximum(np.linalg.norm(shoulder[:,:2]-ear[:,:2],axis=1),10.)
        dist=np.linalg.norm(wrist[:,:2]-ear[:,:2],axis=1)/height
        valid=np.isfinite(dist)&(np.minimum.reduce([wrist[:,2],ear[:,2],shoulder[:,2]])>.42)
        active=valid&(dist<1.55)&(wrist[:,1]<shoulder[:,1]+.52*height)
        for a,b in np.flatnonzero(np.diff(np.r_[False,active,False])).reshape(-1,2):
            if b-a<max(3,round(.14*fps)):
                active[a:b]=False
        masks.append(active)
        scores.append(float(np.mean(np.where(active,wrist[:,2]*np.clip(1.85-dist,0,1.5),0.))))
    order=np.argsort(scores)
    side=int(order[1])
    if scores[side]<.17 or scores[side]-scores[order[0]]<.12:
        return None,None
    return ('left','right')[side],_smooth(masks[side].astype(float),max(1,round(.10*fps)))


def _contact_shells(scene,rig,names):
    """Rigid weighted shell in each bone's coordinates, including the mitten-shaped forearm."""
    shells={name:([],[]) for name in names}
    for mesh in scene.objects:
        if mesh.type!='MESH' or mesh.find_armature()!=rig:continue
        for name,(points,faces) in shells.items():
            group=mesh.vertex_groups.get(name)
            if group is None:continue
            transform=rig.data.bones[name].matrix_local.inverted()@rig.matrix_world.inverted()@mesh.matrix_world
            ids={}
            for v in mesh.data.vertices:
                if any(w.group==group.index and w.weight>.5 for w in v.groups):
                    ids[v.index]=len(points)
                    points.append(transform@v.co)
            faces.extend([ids[i] for i in p.vertices] for p in mesh.data.polygons if all(i in ids for i in p.vertices))
    return {k:v for k,v in shells.items() if v[1]}


def _phone_contact(scene,rig,shot,actor,data,camera=None,*,refine_only=False):
    from .previs_source_joints import observations
    from . import previs_closeup
    if rig.get('octap_block_preset')!='REFERENCE' or rig.get('octap_custom_character'):
        return 0
    points=observations(shot,actor,np.array([data['width'],data['height']]),data['fps'])
    if len(points)<4:return 0
    side,weights=_phone_evidence(points,data['fps'])
    if side is None:return 0
    size=np.array([data['width'],data['height']])
    joint=7+int(side=='right')
    raw=previs_closeup.observations(shot,actor,np.arange(len(points)),data['fps'],min_seconds=.3)
    if raw is not None:
        # A detector clamped to the bottom row can support a downward bend,
        # but its clipped coordinate cannot locate the elbow below the frame.
        elbow=raw[1][:,joint]
        clamped=(elbow[:,2]>.30)&(elbow[:,1]>.955*size[1])
        for a,b in np.flatnonzero(np.diff(np.r_[False,clamped,False])).reshape(-1,2):
            if b-a>=max(3,round(.15*data['fps'])):
                missing=np.flatnonzero(points[a:b,joint,2]<.5)+a
                points[missing,joint]=elbow[missing]
    wrist,ear=points[:,[joint+2,joint-4]].transpose(1,0,2)
    down=wrist[:,1]-ear[:,1]
    standing=(weights>.8)&(down>.10*size[1])&(np.minimum(wrist[:,2],ear[:,2])>.58)
    upright=np.abs(wrist[:,0]-ear[:,0]) < .58*down
    clipped=points[:,joint,1]>.955*size[1]
    supported=standing.sum()>=max(4,round(.2*data['fps'])) and np.mean((upright&clipped)[standing])>.85
    if not refine_only:
        _face_hand(scene,rig,shot,side,weights,observed=(points,size) if supported else None)
    from . import previs_phone_pose
    shells=_contact_shells(scene,rig,('head','upper_chest','chest',side+'_upper_arm',side+'_forearm'))
    if camera is None:
        first=int(shot['first'])+1
        marker=max((m for m in scene.timeline_markers if m.camera and m.frame<=first),
                   key=lambda m:m.frame,default=None)
        camera=marker.camera if marker else scene.camera
    count=previs_phone_pose.refine(scene,camera,rig,shot,side,weights,points,size,shells)
    if count and not refine_only:
        rig['octap_phone_mesh_fit_frames']=count
    return count


def _partner_contacts(scene,camera,shot,actors,data,crowns,size,envelope):
    from .previs_source_joints import observations
    frame_size=np.array([data['width'],data['height']])
    for idx,(rig,actor) in enumerate(actors):
        points=observations(shot,actor,frame_size,data['fps'])
        peer=actors[1-idx][0]
        crown=crowns[:,1-idx]
        for side,index in (('left',9),('right',10)):
            wrist=points[:,index]
            dx=(wrist[:,:2]/frame_size*size-crown[:,:2])/np.maximum(crown[:,2:],1.)
            active=(wrist[:,2]>.5)&(np.linalg.norm(dx,axis=1)<1.7)&(crown[:,2]>.07*size[1])&(envelope>.85)
            for a,b in np.flatnonzero(np.diff(np.r_[False,active,False])).reshape(-1,2):
                if b-a<max(5,round(.26*data['fps'])):active[a:b]=False
            if not active.any():continue
            # Fill direction only inside observed runs; let the original FK
            # take handle missing/ambiguous wrists throughout the rest of the shot.
            weights=np.minimum(active,_smooth(active.astype(float),max(1,round(.11*data['fps']))))
            _face_hand(scene,rig,shot,side,weights,partner=(peer,camera,dx))


def _phone_bend(scene,rig,head,tree,center,side_axis,goal,shoulder,elbow_prior,lengths,sample,size):
    """Choose a reachable cheek contact and screen-supported elbow plane."""
    from mathutils import Vector
    from .previs_detail_hand import _elbow
    ear,sh,el,wr=sample
    cropped=el[1]>.955*size[1]
    vertical=wr[1]-ear[1]
    elbow_y=size[1] if cropped else el[1]
    if (scene.camera is None or scene.camera.data.type!='PERSP' or not np.isfinite(sample).all()
            or min(ear[2],sh[2],wr[2])<.58 or el[2] < (.30 if cropped else .55)
            or vertical < .10*size[1] or abs(wr[0]-ear[0]) > .58*vertical
            or elbow_y-wr[1]<.09*size[1] or elbow_y-sh[1]<.065*size[1]
            or not np.all((sample[:,:2]>=0)&(sample[:,:2]<size))):
        return None
    pr=Projection(scene,scene.camera)
    to_rig=rig.matrix_world.inverted()
    def px(point):
        return pr.project(rig.matrix_world@point)[0]*size
    depth=pr.project(rig.matrix_world@goal)[1]
    def lift(pixel):
        return to_rig@pr.unproject(pixel/size,depth)
    la,lb,hand_length=lengths
    direction=(lift(ear[:2])-lift(wr[:2])).normalized()
    if direction.length_squared<.9:return None
    # Carry the observed wrist-to-ear direction over to the real head shell.
    # The actual surface and bone lengths bound the attainable pixel position.
    front=(to_rig@pr.world.translation-head.matrix@center).normalized()
    radius=(goal-head.matrix@center).length
    # Approach the visible cheek from outside the head. A wrist lifted at
    # temple depth can project correctly while the forearm passes through the chest.
    target=lift(wr[:2])+direction*hand_length+front*1.5*radius
    contact,_,_,_=tree.find_nearest(head.matrix.inverted()@target)
    if contact is None:return None
    outside=(head.matrix.to_3x3()@(contact-center)).normalized()
    if outside.dot(side_axis)<.03:return None
    palm=head.matrix@contact+outside*(.46*hand_length)
    wrist=palm-direction*hand_length
    ray=wrist-shoulder
    if ray.length<.01 or ray.length>la+lb:return None
    axis=np.asarray(ray.normalized())
    desired=np.asarray(lift(el[:2])-shoulder)
    tangent=desired-axis*(desired@axis)
    if np.linalg.norm(tangent)<1.e-6:return None
    tangent/=np.linalg.norm(tangent)
    across=np.cross(axis,tangent)
    bend,_=_elbow(np.asarray(shoulder),np.asarray(wrist),np.asarray(shoulder)+tangent,la,lb)
    centre=np.asarray(shoulder)+axis*((bend-np.asarray(shoulder))@axis)
    radius=np.linalg.norm(bend-centre)
    angles=np.arange(48)*(2*np.pi/48)
    candidates=centre+radius*(np.cos(angles)[:,None]*tangent+np.sin(angles)[:,None]*across)
    # For a cut-off elbow, any location beyond the crop satisfies its height.
    pixels=np.asarray([px(Vector(point)) for point in candidates])
    err=pixels-el[:2]
    if cropped:err[:,1]=np.minimum(pixels[:,1]-size[1],0.)
    if cropped and el[2]<.5:err[:,0]*=.45
    # Nearby solutions on the circle can project alike. Keep the anatomical
    # bend direction as a weak depth tie-break rather than switching branches.
    cost=np.linalg.norm(err,axis=1)+.025*size[1]*np.linalg.norm(candidates-np.asarray(elbow_prior),axis=1)/la
    return palm,outside,direction,Vector(candidates[np.argmin(cost)])


def _face_hand(scene,rig,shot,side,weights,partner=None,observed=None):
    from mathutils import Quaternion,Vector
    from mathutils.bvhtree import BVHTree
    from .previs_detail_hand import _elbow
    import bpy
    poses=rig.pose.bones
    upper,forearm,hand,palm=(poses.get(f'{side}_{name}') for name in ('upper_arm','forearm','hand','palm'))
    head=poses.get('head')
    if any(b is None for b in (head,upper,forearm,hand,palm)):return
    try:shape=Head(scene,rig)
    except ValueError:return
    shells=_contact_shells(scene,rig,('head',forearm.name,hand.name,palm.name))
    if 'head' not in shells or forearm.name not in shells:return
    head_verts,head_faces=shells.pop('head')
    head_tree=BVHTree.FromPolygons(head_verts,head_faces)
    peer_verts=peer_tree=None
    if partner:
        peer,camera,screen=partner
        peer_shell=_contact_shells(scene,peer,('head',)).get('head')
        if not peer_shell:return
        peer_verts,peer_faces=peer_shell
        peer_tree=BVHTree.FromPolygons(peer_verts,peer_faces)
        peer_center=sum(peer_verts,Vector())/len(peer_verts)
    center=head.bone.matrix_local@shape.center
    # Find the speaker's temple in the actual head mesh; the left/right
    # direction comes from this rig's shoulder, independently of the camera.
    sign=1. if upper.bone.head_local.x>center.x else -1.
    edge=max(sign*((head.bone.matrix_local@Vector(p)).x-center.x) for p in shape.points)
    hand_length=(palm.bone.head_local-hand.bone.head_local).length
    if min(edge,hand_length)<.001:return
    up=Vector((0,0,1))
    surface=center+Vector((sign*edge,0,0))
    records=[]
    original=(scene.frame_current,scene.frame_subframe)

    def aim(bone,child,target,weight):
        direction=child.head-bone.head
        desired=target-bone.head
        if min(direction.length,desired.length)<1.e-7:return
        turn=Quaternion().slerp(direction.rotation_difference(desired),weight)
        previous=bone.matrix.copy()
        moved=turn.to_matrix().to_4x4()@previous
        moved.translation=previous.translation
        bone.matrix=moved
        bpy.context.view_layer.update()

    def gap_to_head(inverse,head_tree,head_verts):
        # A cube can cut a sphere between its own vertices. Check triangles
        # first, then both directions for the nearest visible surface.
        gap=float('inf')
        for name,(points,faces) in shells.items():
            m=inverse@poses[name].matrix
            vs=[m@v for v in points]
            tree=BVHTree.FromPolygons(vs,faces)
            if tree.overlap(head_tree):return -1.
            gap=min(gap,min(head_tree.find_nearest(v)[3] for v in vs),
                    min(tree.find_nearest(v)[3] for v in head_verts))
        return gap

    try:
        for i in np.flatnonzero(weights>.001):
            frame=int(shot['first'])+int(i)+1
            scene.frame_set(frame)
            if rig.hide_render:continue
            weight=float(np.clip(weights[i],0,1))
            head_transform=head.matrix@head.bone.matrix_local.inverted()
            outside=head_transform.to_3x3()@Vector((sign,0,0))
            toward=head_transform.to_3x3()@Vector((0,-1,0))
            top=(head_transform.to_3x3()@up).normalized()
            side_axis=outside.normalized()
            forward=toward.normalized()
            # Wrist under the palm. The palm's center clears the temple; its
            # local y axis still follows the original skeleton and bone length.
            goal=head_transform@surface+side_axis*(.46*hand_length)+forward*(.06*edge)
            shoulder=upper.head.copy()
            length_a=(forearm.head-shoulder).length
            length_b=(hand.head-forearm.head).length
            prior=shoulder-up*(.84*length_a)+side_axis*(.30*length_a)+forward*(.49*length_a)
            inverse=head.matrix.inverted()
            outer=side_axis
            guide=None
            default=goal,outer,top,prior
            if observed is not None:
                points,size=observed
                j=int(side=='right')
                guide=_phone_bend(scene,rig,head,head_tree,shape.center,side_axis,goal,shoulder,prior,
                                  (length_a,length_b,hand_length),points[i,[3+j,5+j,7+j,9+j]],size)
                if guide is not None:
                    goal,outer,top,prior=guide
            if partner:
                frame_to_local=rig.matrix_world.inverted()@peer.matrix_world@peer.pose.bones['head'].matrix
                face=frame_to_local@peer_center
                # Convert the independently measured wrist/crown direction
                # into the visible hemisphere, respecting camera rotation.
                x,y=np.clip(screen[i],-.85,.85)
                view_axis=Vector((x,-y,max(.4,math.sqrt(max(0.,1.-x*x-y*y)))))
                outer=(rig.matrix_world.inverted().to_3x3()@camera.matrix_world.to_3x3()@view_axis).normalized()
                ray=frame_to_local.inverted().to_3x3()@outer
                hit=peer_tree.ray_cast(peer_center,ray.normalized())
                if hit[0] is None:continue
                goal=frame_to_local@hit[0]+outer*(hand_length*.42)
                if (goal-top*hand_length-shoulder).length>length_a+length_b:continue
                inverse=frame_to_local.inverted()
            original_bases=[b.matrix_basis.copy() for b in (upper,forearm,hand)]
            def solve(offset):
                for bone,basis in zip((upper,forearm,hand),original_bases):bone.matrix_basis=basis
                bpy.context.view_layer.update()
                final=goal+outer*offset
                wrist=final-top*hand_length
                elbow,endpoint=_elbow(np.asarray(shoulder),np.asarray(wrist),np.asarray(prior),length_a,length_b)
                aim(upper,forearm,Vector(elbow),weight)
                aim(forearm,hand,Vector(endpoint),weight)
                aim(hand,palm,final,weight)
                return gap_to_head(inverse,peer_tree if partner else head_tree,peer_verts if partner else head_verts)
            clearance=.005
            def clear_contact(adjust_gap):
                gap=solve(0.)
                if gap<clearance:
                    low,high=0.,.8*edge
                    if solve(high)<clearance:return False
                elif adjust_gap and gap>max(.014,.12*edge):
                    # An outward-facing mitten may float even if its joint
                    # reaches the temple. Close the gap on the mesh itself.
                    low,high=-.65*edge,0.
                    if solve(low)>=clearance:return False
                else:
                    return True
                for _ in range(5):
                    mid=(low+high)*.5
                    if solve(mid)<clearance:low=mid
                    else:high=mid
                gap=solve(high)
                return not adjust_gap or clearance<=gap<=max(.014,.12*edge)
            if not clear_contact(guide is not None):
                if guide is None:continue
                goal,outer,top,prior=default
                if not clear_contact(False):continue
            if partner and gap_to_head(head.matrix.inverted(),head_tree,head_verts)<.004:
                continue
            records.append((frame,[b.rotation_quaternion.copy() for b in (upper,forearm,hand)]))
        previous=[None]*3
        for frame,rotations in records:
            for index,(bone,rotation) in enumerate(zip((upper,forearm,hand),rotations)):
                if previous[index] is not None:rotation.make_compatible(previous[index])
                bone.rotation_quaternion=rotation
                bone.keyframe_insert('rotation_quaternion',frame=frame,group=bone.name)
                previous[index]=rotation
        # Integer poses can both clear the head while quaternion interpolation
        # swings the visible mitten through it. Correct only a witnessed
        # collision between consecutive sustained, fitted samples.
        for (a,_),(b,_) in zip(records,records[1:]):
            index=a-int(shot['first'])-1
            if b!=a+1 or min(weights[index:index+2])<.90:continue
            scene.frame_set(a,subframe=.5)
            if rig.hide_render:continue
            own_inverse=head.matrix.inverted()
            targets=[(own_inverse,head_tree,head_verts,head.matrix@shape.center)]
            if partner:
                m=rig.matrix_world.inverted()@peer.matrix_world@peer.pose.bones['head'].matrix
                targets.append((m.inverted(),peer_tree,peer_verts,m@peer_center))
            blocked=[target[3] for target in targets if gap_to_head(*target[:3])<0.]
            if not blocked:continue
            tip=hand.head.copy()
            away=sum(((tip-c).normalized() for c in blocked),Vector()).normalized()
            original_basis=forearm.matrix_basis.copy()
            original_rotation=forearm.rotation_quaternion.copy()
            def clears(distance):
                forearm.matrix_basis=original_basis
                bpy.context.view_layer.update()
                aim(forearm,hand,tip+distance*away,1.)
                return all(gap_to_head(*target[:3])>=.002 for target in targets)
            low,high=0.,min(.040,.35*edge)
            if not clears(high):continue
            for _ in range(6):
                middle=(low+high)*.5
                if clears(middle):high=middle
                else:low=middle
            clears(high)
            rotation=forearm.rotation_quaternion.copy()
            rotation.make_compatible(original_rotation)
            forearm.rotation_quaternion=rotation
            forearm.keyframe_insert('rotation_quaternion',frame=a+.5,group=forearm.name)
        if records and partner:
            rig['octap_partner_'+side+'_hand_frames']=len(records)
        elif records:
            rig['octap_phone_hand']=side
            rig['octap_phone_frames']=len(records)
    finally:
        scene.frame_set(original[0],subframe=original[1])


def apply(scene,measured_cast,data):
    groups={}
    for camera,rig,shot,actor in measured_cast:
        if actor.get('phone_performance'):
            _phone_contact(scene,rig,shot,actor,data,camera)
        if actor.get('contact_pair_view'):
            groups.setdefault(camera,(shot,[]))[1].append((rig,actor))
    for camera,(shot,actors) in groups.items():
        fit(scene,camera,shot,actors,data)
