"""Keep a verified passing head in front during its measured screen-space exit."""
import numpy as np

try:
    from .previs_foreground_pass import refine
    from .storage import read_json
except ImportError:
    from previs_foreground_pass import refine
    from storage import read_json


def _actor_for_tracker(actors, public, tracker_id):
    public_ids = [str(k) for k, ids in public.items() if str(tracker_id) in map(str, ids)]
    if len(public_ids) != 1 or len(public[public_ids[0]]) != 1:
        return None
    matches = [a for a in actors if list(map(str, a.get('source_person_ids', [a['id']]))) == public_ids]
    return matches[0] if len(matches) == 1 else None


def measure(shot, folder, data, cancel):
    """An all-people shot needs an identity repair and an independent source head path."""
    if (data.get('people_focus') != 'ALL' or data.get('motion_profile') != 'SIMPLIFIED'
            or data.get('block_model') != 'REFERENCE' or shot.get('verified_exit_framing')):
        return
    identities = read_json(folder / 'people-identities.json', {}) or {}
    repairs = [r for r in identities.get('crossing_repairs', []) if r.get('evidence') == 'source_face_through_exit']
    if len(repairs) != 1:
        return
    repair = repairs[0]
    if len(repair.get('ids', ())) != 2 or len(repair.get('last_observed', ())) != 2:
        return
    public = identities.get('public_ids', {})
    rear, front = [_actor_for_tracker(shot['actors'], public, i) for i in repair['ids']]
    if (not rear or not front or rear is front or any(a.get(k) for a in (rear, front)
            for k in ('foreground_pass', 'occluded_faces', 'complete_partial', 'raw_segments'))):
        return
    manifest = read_json(folder / 'people.json', {}) or {}
    if not manifest.get('fps'):
        return
    # Reuse the old image matcher on just this established pair. Its normal actor
    # flags affect shot-wide alignment, so keep them off the production actors.
    back, near = dict(rear), dict(front)
    refine(dict(shot, actors=[back, near]), folder, data, cancel)
    path = near.get('foreground_pass')
    hidden = back.get('occluded_faces', [])
    if not path or path.get('partner') != rear['id'] or len(hidden) != 1:
        return
    start, heads = path['first'], path['head']
    end = start + len(heads) - 1
    ratio = data['fps'] / manifest['fps']
    if (hidden[0]['first'] != start or len(hidden[0]['head']) != len(heads)
            or not start <= round(repair['first'] * ratio) <= end
            or abs(end - round(min(repair['last_observed']) * ratio)) > 1):
        return
    shot['verified_exit_framing'] = dict(first=start, front=front['id'], rear=rear['id'],
                                         front_heads=heads, rear_heads=hidden[0]['head'])


def _can_place(rig):
    from .compat import action_curves
    ad = rig.animation_data
    return (rig.get('octap_block_preset') == 'REFERENCE' and not rig.get('octap_custom_character')
            and rig.parent is None and not rig.constraints and ad and ad.action and ad.action.users == 1
            and 'octap_previs_head_center' in rig and 'octap_previs_head_width' in rig
            and not any(c.data_path == 'delta_location' for c in action_curves(ad.action, ad.action_slot))
            and not any(c.data_path == 'delta_location' for c in ad.drivers))


def _offsets(scene, camera, rig, start, targets, size, fps, front):
    from mathutils import Vector
    from .agent_screen_pose import Projection
    head = rig.pose.bones['head']
    local = head.bone.matrix_local.inverted() @ Vector(rig['octap_previs_head_center'])
    offsets = []
    exit_walk = front and 'walk_exit' in rig.get('octap_performance_guard','')
    if exit_walk:
        # On repeated exposures the source clock holds every channel. Fit the
        # entrance over distinct exposures to avoid doubling the depth step.
        distinct = np.r_[True,np.any(np.diff(targets,axis=0)!=0,axis=1)]
        order = np.cumsum(distinct)-1
        edge = np.minimum(targets[:,0],size[0]-targets[:,0])
        clipped = np.flatnonzero(edge<targets[:,2]*.5)
        if len(clipped):
            start_clip = clipped[0]
            direction = -1. if targets[start_clip,0]<size[0]*.5 else 1.
            targets = targets.copy()
            # Extend the last reliable walk until the outer shoulder clears
            # the edge. A face crop alone can stop well inside the picture.
            end = targets[-1,2]*1.45
            desired = -end if direction<0 else size[0]+end
            begin = max(0,start_clip-round(.14*fps))
            start_x = targets[begin,0]
            u = (order[begin:]-order[begin])/max(1,order[-1]-order[begin])
            beyond = (desired-start_x)*u+start_x
            targets[begin:,0] += u*(beyond-targets[begin:,0])
            targets[start_clip:,2] = targets[max(0,start_clip-1),2]
    for i, target in enumerate(targets):
        scene.frame_set(start + i)
        projection = Projection(scene, camera)
        if not projection.unit:
            return None
        center = rig.matrix_world @ head.matrix @ local
        depth = -(projection.view @ center).z
        if front:
            width = rig['octap_previs_head_width'] * rig.matrix_world.to_scale().x
            depth = size[0] * projection.unit * width / (projection.span_x * target[2])
            if exit_walk:
                # Head size is an estimate, not the outer shell. Reserve half
                # a head width for the nearer person's passing sleeve.
                depth -= min(.12,.5*width)
        if not projection.near < depth < projection.far:
            return None
        weight = min(1., i / max(2., .18 * fps))
        if exit_walk:
            # Bring the passer forward before the silhouettes overlap.
            # Starting a depth ramp only on the first verified face can
            # drive a forearm through the other torso during the crossing.
            weight = 1.
        if not front:
            weight = min(weight, (len(targets)-1-i) / max(2., .26 * fps))
        goal = projection.unproject(np.asarray(target[:2]) / size, depth)
        offsets.append((goal-center) * (weight*weight*(3.-2.*weight)))
    return offsets


def _key_offsets(rig, start, offsets, front, repeated, release):
    from .compat import action_curves

    base = rig.delta_location.copy()
    end = start + len(offsets) - 1
    value = base
    for frame in range(start - 1, release + 1):
        if frame not in repeated:
            value = base + offsets[frame - start] if start <= frame <= end else base
        rig.delta_location = value
        rig.keyframe_insert(data_path='delta_location', frame=frame, group='原片前景掠过')
    ad = rig.animation_data
    for curve in action_curves(ad.action, ad.action_slot):
        if curve.data_path == 'delta_location':
            for point in curve.keyframe_points:
                point.interpolation = 'CONSTANT' if front and point.co.x == release - 1 else 'LINEAR'
    rig.delta_location = base


def _follow_y(obs,head_y,shoulder_y,h,fps,first,length,repeats):
    """Fit sustained vertical framing drift. Ignore silhouettes during the verified crossing."""
    from .previs_deck_contact import _smooth
    n=len(obs)
    face=obs[:,1:5]
    weights=np.where(face[:,:,2]>=.65,face[:,:,2],0.)
    center=(face[:,:,1]*weights).sum(1)/np.maximum(1e-6,weights.sum(1))
    shoulder=obs[:,5:7]
    valid=(shoulder[:,:,2]>.6)&np.isfinite(shoulder_y)
    error=np.where(valid,shoulder[:,:,1]-shoulder_y,0.).sum(1)/np.maximum(1,valid.sum(1))
    delta=.82*(center-head_y)+.18*error
    ok=((weights>0).sum(1)>=2)&valid.any(1)&(center>.035*h)&(center<.90*h)&np.isfinite(head_y)
    ok &= (abs((center-head_y)-error)<.22*h)
    ok[first:first+length]=False
    held=np.isin(np.arange(n),list(repeats))
    real=np.flatnonzero(ok&~held)
    if len(real)<max(8,round(.7*fps)):return None
    time=np.arange(n)
    radius=max(3,round(.24*fps))
    drift=np.interp(time,real,delta[real])
    # Long unobserved stretches cannot inherit a framing target.
    separation=np.minimum.accumulate(np.where(ok,time,n)[::-1])[::-1]-time
    before=time-np.maximum.accumulate(np.where(ok,time,-n))
    gap=np.minimum(np.where(separation==n-time,n,separation),before)
    drift*=np.clip(1.-gap/max(1,round(.36*fps)),0.,1.)
    result=_smooth(drift,radius)
    if (abs(result[real])>.10*h).sum()<max(4,round(.35*fps)):return None
    distance=np.maximum(first-time,time-(first+length-1))
    fade=np.clip(distance/max(2,round(.39*fps)),0.,1.)
    result*=fade*fade*(3.-2.*fade)
    result=np.clip(result,-.42*h,.42*h)
    for i in np.flatnonzero(held):
        if i:result[i]=result[i-1]
    return result


def _parallax(offsets,depth,far,focal,fps):
    """Pair a vertical camera move with a lens shift that anchors a measured, distant plane."""
    from .previs_deck_contact import _smooth
    usable=np.flatnonzero((depth>.25)&np.isfinite(far)&(far>depth*1.48)&(focal>0))
    if len(usable)<max(4,round(.25*fps)):return None
    # Interpolate the background reference, not per-frame actor positions.
    anchor=_smooth(np.interp(np.arange(len(depth)),usable,far[usable]),max(2,round(.40*fps)))
    ratio=np.clip(np.nan_to_num(depth)/anchor,0.,.57)
    gain=(.9+.1*np.clip(-offsets/65.,0.,1.))/(1.-ratio)
    distance=offsets*gain*depth/focal
    # Leave unsupported stretches alone rather than fitting an inferred head.
    distance=np.where(np.isfinite(distance),distance,0.)
    return distance,np.where(np.isfinite(depth),offsets*(1.-gain),0.)


def _move_camera(camera,start,original,move):
    """Replace only location samples on this generated scene camera."""
    from .compat import action_curves
    ad=camera.animation_data
    if (camera.parent or camera.constraints or not ad or not ad.action
            or len(ad.drivers) or len(ad.nla_tracks)):return False
    if ad.action.users-int(ad.action.use_fake_user)>1:
        # A retained original for the assembly transaction must stay immutable.
        slot=list(ad.action.slots).index(ad.action_slot)
        ad.action=ad.action.copy()
        ad.action_slot=ad.action.slots[slot]
    for i,delta in enumerate(move):
        if np.linalg.norm(delta)<1.e-8:continue
        camera.location=original[i]+delta
        camera.keyframe_insert('location',frame=start+i)
    for curve in action_curves(ad.action,ad.action_slot):
        if curve.data_path=='location':
            for key in curve.keyframe_points:key.interpolation='LINEAR'
    return True


def _follow_framing(scene,camera,rig,shot,actor,data,entry,peers):
    from . import previs_source_joints
    from .compat import action_curves
    from bpy_extras.object_utils import world_to_camera_view
    from mathutils import Vector
    lens=camera.data
    if lens.type!='PERSP' or lens.sensor_fit!='HORIZONTAL' or lens.users!=1:return
    ad=lens.animation_data
    if ad and (ad.drivers or ad.nla_tracks or
               (ad.action and any(fc.data_path=='shift_y' for fc in action_curves(ad.action,ad.action_slot)))):return
    size=[data['width'],data['height']]
    obs=previs_source_joints.observations(shot,actor,size,data['fps'])
    if len(obs)!=shot['end']-shot['first']:return
    bone=rig.pose.bones['head']
    local=bone.bone.matrix_local.inverted()@Vector(rig['octap_previs_head_center'])
    start=scene.frame_start+shot['first']
    heads=np.full(len(obs),np.nan)
    shoulders=np.full((len(obs),2),np.nan)
    depth=np.full(len(obs),np.nan)
    far=np.full(len(obs),np.nan)
    directions=np.zeros((len(obs),3))
    original=np.zeros_like(directions)
    focal=np.ones(len(obs))
    references=[]
    for peer in peers:
        head=peer.pose.bones.get('head')
        if head and peer.get('octap_previs_head_center'):
            point=head.bone.matrix_local.inverted()@Vector(peer['octap_previs_head_center'])
            references.append((peer,head,point))
    for i in range(len(obs)):
        scene.frame_set(start+i)
        original[i]=camera.location
        if rig.hide_render or scene.camera!=camera:continue
        def y(point):
            p=world_to_camera_view(scene,camera,rig.matrix_world@point)
            return (1.-p.y)*size[1] if p.z>lens.clip_start else np.nan
        point=world_to_camera_view(scene,camera,rig.matrix_world@bone.matrix@local)
        if point.z<=lens.clip_start:continue
        heads[i]=(1.-point.y)*size[1]
        depth[i]=point.z
        directions[i]=camera.matrix_world.to_quaternion()@Vector((0.,1.,0.))
        focal[i]=size[0]*lens.lens/lens.sensor_width
        other=[]
        for peer,head,center in references:
            if peer.hide_render:continue
            view=world_to_camera_view(scene,camera,peer.matrix_world@head.matrix@center)
            if 0.<view.x<1. and 0.<view.y<1. and view.z>1.48*point.z:
                other.append(view.z)
        if other:far[i]=np.median(other)
        for j,side in enumerate(('left','right')):
            shoulders[i,j]=y(rig.pose.bones[side+'_upper_arm'].head)
    repeats=shot.get('repeated_exposures',())
    offsets=_follow_y(obs,heads,shoulders,size[1],data['fps'],entry['first'],len(entry['front_heads']),repeats)
    if offsets is None:return
    if len(references):
        correction=_parallax(offsets,depth,far,focal,data['fps'])
        if correction is None:return
        distance,offsets=correction
        move=directions*distance[:,None]
        for i in repeats:
            if 0<i<len(move):
                move[i]=move[i-1]
                offsets[i]=offsets[i-1]
        if not _move_camera(camera,start,original,move):return
    # Piecewise linear fit. Keep each true source hold exact.
    keep={0,len(offsets)-1,entry['first'],entry['first']+len(entry['front_heads'])-1}
    for i in repeats:
        if 0<i<len(offsets):keep.update((i-1,i))
    bounds=sorted(keep)
    pairs=list(zip(bounds,bounds[1:]))
    while pairs:
        a,b=pairs.pop()
        if b-a<2:continue
        err=np.abs(np.linspace(offsets[a],offsets[b],b-a+1)-offsets[a:b+1])
        j=int(np.argmax(err))
        if err[j]>size[1]*.0015:
            keep.add(a+j)
            pairs.extend(((a,a+j),(a+j,b)))
    base=lens.shift_y
    for i in sorted(keep):
        lens.shift_y=base+offsets[i]/size[0]
        lens.keyframe_insert(data_path='shift_y',frame=start+i,group='原片主体跟随')
    ad=lens.animation_data
    for curve in action_curves(ad.action,ad.action_slot):
        if curve.data_path=='shift_y':
            for point in curve.keyframe_points:point.interpolation='LINEAR'
    camera['octap_tracked_framing_keys']=len(keep)



def finish(scene,cast,data):
    """Recheck the tracked subject only after ground placement and camera motion have settled."""
    saved,subframe=scene.frame_current,scene.frame_subframe
    try:
        for shot in data['shots']:
            entry=shot.get('verified_exit_framing')
            if not entry:continue
            behind=[(c,r,a) for c,r,s,a in cast if s is shot and a['id']==entry['rear']]
            if len(behind)!=1:continue
            camera,rig,actor=behind[0]
            if (rig.get('octap_block_preset')!='REFERENCE' or rig.get('octap_custom_character')
                    or not rig.get('octap_previs_head_center') or not entry.get('front_heads')):continue
            peers=[r for c,r,s,a in cast if s is shot and r!=rig and c==camera]
            _follow_framing(scene,camera,rig,shot,actor,data,entry,peers)
    finally:
        scene.frame_set(saved,subframe=subframe)


def apply(scene, cast, data):
    """Fit the two evaluated rigs together after normal angle, ground and pose fitting."""
    saved, subframe = scene.frame_current, scene.frame_subframe
    try:
        for shot in data['shots']:
            entry = shot.get('verified_exit_framing')
            if not entry:
                continue
            pair = []
            for role in ('front', 'rear'):
                matches = [(c, r) for c, r, s, a in cast if s is shot and a['id'] == entry[role]]
                if len(matches) != 1 or not _can_place(matches[0][1]):
                    break
                pair.append(matches[0])
            if len(pair) != 2 or pair[0][0] != pair[1][0]:
                continue
            camera, front = pair[0]
            rear = pair[1][1]
            start = scene.frame_start + shot['first'] + entry['first']
            heads = np.asarray(entry['front_heads'], dtype=float)
            faces = np.asarray(entry['rear_heads'], dtype=float)
            if (not len(heads) or heads.shape != (len(faces), 3) or faces.shape != (len(heads), 2)
                    or not np.isfinite(heads).all() or not np.isfinite(faces).all() or min(heads[:, 2]) <= 0):
                continue
            repeated = {scene.frame_start + shot['first'] + i for i in shot.get('repeated_exposures', ())}
            release = start + len(heads)
            while release in repeated:
                release += 1
            scene.frame_set(release)
            if not front.hide_render and any(not o.hide_render for o in front.children if o.type == 'MESH'):
                continue
            size = np.array([data['width'], data['height']])
            forward = _offsets(scene, camera, front, start, heads, size, data['fps'], True)
            behind = _offsets(scene, camera, rear, start, faces, size, data['fps'], False)
            if forward is not None and behind is not None:
                approach = []
                if 'walk_exit' in front.get('octap_performance_guard',''):
                    # Continue the measured foreground depth into the preceding
                    # approach, keeping the original projected head centre.
                    from .agent_screen_pose import Projection
                    from mathutils import Vector
                    bone = front.pose.bones['head']
                    local = bone.bone.matrix_local.inverted() @ Vector(front['octap_previs_head_center'])
                    scene.frame_set(start)
                    eye = Projection(scene,camera)
                    center = front.matrix_world @ bone.matrix @ local
                    target_depth = -(eye.view @ (center+forward[0])).z
                    for frame in range(start-1,max(shot['first'],start-round(.65*data['fps'])-1),-1):
                        scene.frame_set(frame)
                        if front.hide_render:break
                        eye = Projection(scene,camera)
                        center = front.matrix_world @ bone.matrix @ local
                        depth = -(eye.view @ center).z
                        if depth<=eye.near:break
                        approach.append((center-camera.matrix_world.translation)*(target_depth/depth-1.))
                    approach.reverse()
                    active = np.cumsum([f not in repeated for f in range(start-len(approach),start)])
                    for k, idx in enumerate(active):
                        u = idx/max(1,active[-1]+1)
                        approach[k] *= u*u*(3.-2.*u)
                _key_offsets(front, start-len(approach), approach+forward, True, repeated, release)
                _key_offsets(rear, start, behind, False, repeated, release)
    finally:
        scene.frame_set(saved, subframe=subframe)
