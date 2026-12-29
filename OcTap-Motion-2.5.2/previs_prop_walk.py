"""Resolve short FK flips and a lower crop on a measured, single carrier."""

import numpy as np


def _swing_gaps(q,leg,rate):
    """Return good anchors around a simultaneous out-and-back of the leg chain."""
    q = q/np.maximum(1.e-8,np.linalg.norm(q,axis=2,keepdims=True))

    def angle(a,b):
        return np.degrees(2*np.arccos(np.minimum(1.,abs((a*b).sum(-1)))))

    turns = angle(q[:-1],q[1:])
    edges = np.flatnonzero(np.all(turns>[28.,50.,24.],axis=1))
    gaps = []
    for i,j in zip(edges,edges[1:]):
        if j-i>max(1,round(.15*rate)) or (gaps and i<gaps[-1][1]):
            continue
        # Both jumps must be much larger than the actual step across the gap.
        if np.any(angle(q[i],q[j+1])>.75*np.minimum(turns[i],turns[j])):
            continue
        points = leg[i:j+2]
        hip,knee,ankle = points.transpose(1,0,2)
        drop = knee[:,1]-hip[:,1]
        if (np.isfinite(points).all() and np.min(points[:,:,2])>=.5 and np.all(drop>8.)
                and np.all(abs(knee[:,0]-hip[:,0])<.32*drop)
                and np.all(abs(ankle[:,0]-hip[:,0])<.48*drop)
                and np.all(ankle[:,1]>knee[:,1]+.1*drop)):
            gaps.append((int(i),int(j+1)))
    return gaps


def _lower_exit(arm,height,rate):
    """A descending shoulder, wrist then elbow exiting below, and no re-entry."""
    if not np.isfinite(arm).all():
        return
    shoulder,elbow,wrist = arm.transpose(1,0,2)
    seen = np.flatnonzero(wrist[:,2]>.55)
    bent = np.flatnonzero(elbow[:,2]>.55)
    if not len(seen) or not len(bent):
        return
    a,b = int(seen[-1]),int(bent[-1])
    n = max(3,round(.27*rate))
    if (a<n or b-a<n or len(arm)-b<=n or np.min(shoulder[a-n:,2])<.55
            or np.min(wrist[a-n:a+1,2])<.5 or np.mean(elbow[a-n:b+1,2]>=.5)<.95
            or any(np.any((tail[:,2]>=.5)&(tail[:,1]<.9*height)) for tail in (wrist[a+1:],elbow[b+1:]))
            or np.median(wrist[a-n:a+1,1])<.92*height
            or np.median(elbow[b-n:b+1,1])<.92*height):
        return
    # Losing a wrist behind the torso or at a lateral crop is not enough.
    fore = wrist[a-n:a+1,:2]-elbow[a-n:a+1,:2]
    upper = elbow[a-n:b+1,:2]-shoulder[a-n:b+1,:2]
    y = shoulder[a:,1]
    if (np.min(fore[:,1])>.1*height and np.all(abs(fore[:,0])<.45*fore[:,1])
            and np.mean((upper[:,1]>.12*height)&(abs(upper[:,0])<.35*upper[:,1]))>.92
            and np.max(np.maximum.accumulate(y)-y)<.06*height
            and np.median(y[-n:])-y[0]>.16*height):
        return a


def _chain(rig,side,parts,frames):
    """Only the new, dense, single-sample-per-frame channels are writable."""
    from .previs_prop_posture import _curves
    curves = []
    for part in parts:
        bone = rig.pose.bones.get(side+'_'+part)
        if (not bone or bone.constraints or bone.rotation_mode!='QUATERNION'
                or any(bone.lock_rotation) or bone.lock_rotation_w):
            return
        group = _curves(rig,bone)
        if [c.array_index for c in group]!=[0,1,2,3]:
            return
        curves.extend(group)
    samples = np.empty((len(curves),len(frames),2),np.float32)
    driven = {c.data_path for c in rig.animation_data.drivers}
    for c,values in zip(curves,samples):
        if c.data_path in driven or c.lock or c.mute or c.modifiers or len(c.keyframe_points)!=len(frames):
            return
        c.keyframe_points.foreach_get('co',values.ravel())
    if not np.isfinite(samples).all() or np.max(abs(samples[:,:,0]-frames))>.02:
        return
    q = samples[:,:,1].T.astype(float).reshape(len(frames),len(parts),4)
    if np.max(abs(np.linalg.norm(q,axis=2)-1.))<.01:
        return curves,q


def _write(curves,indices,poses):
    for curve,values in zip(curves,np.asarray(poses).reshape(len(indices),-1).T):
        for i,value in zip(indices,values):
            curve.keyframe_points[i].co.y = float(value)
        curve.update()


def _folded_after_exit(scene,rig,side,frames,start,n):
    """Confirm an actual change in elevation, not just twist about the arm."""
    upper,fore = [rig.pose.bones[side+part] for part in ('_upper_arm','_forearm')]
    def downward(i):
        scene.frame_set(int(frames[i]))
        world = rig.matrix_world.to_3x3()
        return [-(world@b.vector).normalized().z for b in (upper,fore)]
    a,b = downward(start)
    if a<.6 or b<.8:
        return False
    return all(downward(i)[1]<.45 for i in (-n,-n//2,-1))


def _footfalls(points, height, rate):
    """Detect an approach from alternating visible feet, not inferred depth alone."""
    from .previs_prop_fit import smooth
    if points.ndim!=3 or points.shape[1:]!=(17,3):
        return
    feet = points[:,15:17]
    valid = ((points[:, [5,6,11,12,13,14,15,16], 2].min(1)>.52)
             & (feet[:,:,1].max(1)<.97*height))
    seen = np.flatnonzero(valid)
    if not len(seen) or seen[0]>.16*rate:
        return
    # Stop at the first sustained occlusion. Never continue a step under a cut.
    seen = np.split(seen,np.flatnonzero(np.diff(seen)>max(1,round(rate*.09)))+1)[0]
    if len(seen)<rate or not np.isfinite(points[seen]).all():
        return
    hip = points[seen,11:13,1].mean(1)
    torso = hip-points[seen,5:7,1].mean(1)
    lower = feet[seen,:,1].max(1)
    # A shared rise of both ankles or a crouch may be a jump. An overhead
    # walking approach keeps one extended leg and a descending ground trace.
    if (np.min(torso)<.075*height or np.min((lower-hip)/torso)<.98
            or np.any(np.maximum.accumulate(lower)-lower>.22*torso)
            or lower[-1]-lower[0]<.55*np.median(torso)):
        return
    split = smooth((feet[seen,0,1]-feet[seen,1,1])/torso,.046*rate)
    samples = np.flatnonzero(abs(split)>.15)
    if not len(samples):
        return
    runs = np.split(samples,np.flatnonzero(np.diff(np.sign(split[samples])))+1)
    marks = [group[np.argmax(abs(split[group]))] for group in runs if len(group)>=max(2,round(.12*rate))]
    if len(marks)<3 or seen[marks[0]]>.95*rate:
        return
    periods = np.diff(seen[marks])
    if (min(periods)<.32*rate or max(periods)>.84*rate
            or np.any(np.diff(np.sign(split[marks]))==0)):
        return
    return seen[marks], int(split[marks[0]]<0), int(seen[-1])+1


def _stride(hips, marks, first_side, length):
    """Sagittal foot targets. Each support stays in place until the next heel strike."""
    way = hips.mean(axis=1)
    forward = (way[-1]-way[0])[:2]
    if not np.isfinite(hips).all() or np.linalg.norm(forward)<length:
        return
    forward /= np.linalg.norm(forward)
    # A curved path or a change of travel direction needs a different solve.
    xy = hips[:,:,:2]
    along = xy @ forward
    center = along.mean(1)
    cross = way[:,:2] @ np.array([-forward[1], forward[0]])
    if np.ptp(cross)>.24*length or np.max(np.maximum.accumulate(center)-center)>.15*length:
        return
    period = np.median(np.diff(marks))
    time = np.arange(len(way))
    beats = np.r_[marks[0]-period,marks,marks[-1]+period]
    travel = np.interp(beats,time,center)
    if np.any(np.diff(travel[1:-1])<.15*length):
        return
    # The leading and trailing foot still need an anchor outside the observed turn.
    travel[0] = min(travel[0],travel[1]-.65*(travel[2]-travel[1]))
    travel[-1] = max(travel[-1],travel[-2]+.8*(travel[-2]-travel[-3]))
    anchors = (travel[:-1]+travel[1:])*.5
    anchors = np.r_[anchors[0]-(travel[1]-travel[0]),anchors,anchors[-1]+travel[-1]-travel[-2]]
    k = np.clip(np.searchsorted(beats,time,side='right')-1,0,len(beats)-2)
    t = np.clip((time-beats[k])/(beats[k+1]-beats[k]),0.,1.)
    ease = t*t*(3.-2.*t)
    planted = (np.arange(2)[None,:] == ((k+first_side+1)%2)[:,None])
    swing = (1.-ease)*anchors[k]+ease*anchors[k+2]
    reach = np.where(planted,anchors[k+1,None],swing[:,None])-along
    reach = np.clip(reach,-.44*length,.44*length)
    lift = np.where(planted,0.,(.097*length*np.sin(np.pi*t)**2)[:,None])
    # One common pelvis height, limited by both legs. Do not stretch a limb.
    # A loaded leg needs a small flexion reserve without staying crouched.
    extension = np.sqrt((.998*length)**2-reach**2)
    drop = np.min(extension+lift-hips[:,:,2],axis=1)[:,None]+hips[:,:,2]-lift
    return forward, reach, drop


def _exposure_angles(values, rate, repeated):
    """Smooth at native speed, then hold the legs on shared source exposures."""
    from .previs_prop_fit import smooth
    frames = np.arange(len(values))
    keep = ~np.isin(frames, list(repeated))
    keep[0] = True
    # A repeated frame has the preceding hip position. Including that duplicate
    # in smoothing produces a backwards foot slide just before the next step.
    regular = np.interp(frames,frames[keep],values[keep])
    return smooth(regular,.04*rate)[np.maximum.accumulate(frames*keep)]


def _stride_keys(rig, chains, hips, parents, marks, first_side, rate, repeated):
    from mathutils import Vector, Quaternion
    bones = [[rig.pose.bones[side+'_'+key] for key in ('thigh','shin','foot')]
             for side in ('left','right')]
    a,b = (bone.length for bone in bones[0][:2])
    plan = _stride(hips, marks, first_side, a+b)
    if plan is None:
        return
    forward, reach, drop = plan
    yaw = Quaternion((0.,0.,1.),float(np.arctan2(forward[0],-forward[1])))
    axis = Vector((1.,0.,0.))
    distance = np.hypot(reach,drop)
    thigh = (np.arctan2(reach,drop)
             +np.arccos(np.clip((a*a+distance**2-b*b)/(2*a*distance),-1.,1.)))
    shin = thigh-np.arccos(np.clip((distance**2-a*a-b*b)/(2*a*b),-1.,1.))
    # Blend out before the last witness so hidden FK and later holds stay intact.
    end = len(hips)-1
    fade = np.clip((end-np.arange(len(hips)))/np.median(np.diff(marks)),0.,1.)
    for j, (curves, raw) in enumerate(chains):
        angles = [_exposure_angles(x[:,j],rate,repeated) for x in (thigh,shin)]
        angles.append(np.zeros(len(thigh)))
        result = []
        for i,w in enumerate(fade):
            parent = parents[i]
            row = []
            for m,bone in enumerate(bones[j]):
                v = bone.bone.tail_local-bone.bone.head_local
                rest = np.arctan2(-v.y,-v.z) if m<2 else 0.
                goal = yaw @ Quaternion(axis,float(rest-angles[m][i]))
                target = goal.to_matrix().to_4x4() @ bone.bone.matrix_local
                q = bone.bone.convert_local_to_pose(target,bone.bone.matrix_local,invert=True,
                        parent_matrix=parent,parent_matrix_local=bone.parent.bone.matrix_local).to_quaternion()
                parent = target
                pose = Quaternion(raw[i,m]).slerp(q,float(w*w*(3.-2.*w)))
                pose.make_compatible(result[-1][m] if result else Quaternion(raw[i,m]))
                row.append(pose)
            result.append(row)
        _write(curves,range(end+1),result)
    return True


def _ground_walk(scene, rig, shot, row, frames, points, height, rate):
    """A reframed overhead walk can exceed the old camera's root budget.
    Move camera and body together along Z, leaving the optical fit intact.
    """
    from mathutils import Vector
    from . import previs_prop_scene as props, previs_sole_guard as soles
    from .compat import action_curves
    from .previs_prop_fit import sparse
    if (not rig.get('octap_ground_budget_limited_frames') or len(shot.get('actors',()))!=1
            or row['last']==shot['end'] or rig.get('octap_stage_support') not in ('ground','unknown')
            or props._locked(rig)):
        return
    falls = _footfalls(points,height,rate)
    if falls is None:
        return
    marks, first_side, count = falls
    camera = props._camera(scene,shot)
    ad = camera.animation_data
    lens = camera.data.animation_data
    own_slots = 1+int(bool(ad and lens and lens.action==ad.action and lens.action_slot!=ad.action_slot))
    surface = soles._floor_surface(scene,shot['id'])
    if (not surface or not camera.get('octap_prop_image_ruler') or camera.parent
            or props._locked(camera) or camera.constraints or not ad or not ad.action
            or ad.nla_tracks or ad.drivers or ad.action.library or ad.action.users-int(ad.action.use_fake_user)>own_slots
            or any(c.data_path=='delta_location' for c in action_curves(ad.action,ad.action_slot))):
        return
    floor, _ = surface
    state = floor.animation_data
    if (not str(floor.get('octap_set_asset','')).endswith('/ground')
            or floor.parent or floor.constraints):
        return
    if state and (state.drivers or state.nla_tracks or state.action and any(
            c.data_path not in ('hide_render','hide_viewport')
            for c in action_curves(state.action,state.action_slot))):
        return
    ad = rig.animation_data
    root = next((c for c in action_curves(ad.action,ad.action_slot)
                  if c.data_path=='delta_location' and c.array_index==2),None)
    if (not root or root.lock or root.mute or root.modifiers or len(root.keyframe_points)!=len(frames)
            or any(d.data_path=='delta_location' for d in ad.drivers)
            or any(abs(k.co.x-f)>.02 for k,f in zip(root.keyframe_points,frames))):
        return
    chains = [_chain(rig,side,('thigh','shin','foot'),frames) for side in ('left','right')]
    if any(c is None for c in chains):
        return
    bones = [rig.pose.bones[side+'_thigh'] for side in ('left','right')]
    current = frames[:count]
    hips,parents,gaps = [],[],[]
    for frame in current:
        scene.frame_set(int(frame))
        if frame==current[0]:
            view = camera.matrix_world.to_quaternion() @ Vector((0.,0.,-1.))
            if view.z>-.32:
                return
        if (scene.camera!=camera or floor.hide_render or rig.hide_render
                or rig.matrix_world.to_quaternion().angle>.001):
            return
        hips.append([(rig.matrix_world@b.head)[:] for b in bones])
        parents.append(bones[0].parent.matrix.copy())
        gaps.append(-props._support(scene,rig))
    gaps = np.asarray(gaps)
    if (gaps.max()>.95 or np.count_nonzero(gaps>.08)<.4*rate or gaps[-1]>.02
            or np.min(gaps)<-.02):
        return
    hips = np.array(hips)
    travel = (hips[-1]-hips[0]).mean(axis=0)[:2]
    if np.dot(travel,view[:2])>-.4*np.linalg.norm(travel):
        return
    repeated = shot.get('repeated_exposures',())
    if not _stride_keys(rig,chains,hips,parents,marks,first_side,rate,repeated):
        return
    ad.action.update_tag()
    correction = []
    for frame in current:
        scene.frame_set(int(frame))
        correction.append(.004+props._support(scene,rig))
    correction[-1] = 0.  # The pose has already returned to untouched FK here.
    for i,dz in enumerate(correction):
        root.keyframe_points[i].co.y += float(dz)
    root.update()
    baseline = camera.delta_location.z
    for i in sparse(np.asarray(correction)[:,None],.0005):
        camera.delta_location.z = baseline+float(correction[i])
        camera.keyframe_insert('delta_location',index=2,frame=int(current[i]))
    ad = camera.animation_data
    for curve in action_curves(ad.action,ad.action_slot):
        if curve.data_path=='delta_location' and curve.array_index==2:
            for key in curve.keyframe_points:
                key.interpolation = 'LINEAR'
    return dict(through=int(current[-1]),steps=[int(frames[i]) for i in marks],
                before_m=float(gaps.max()))


def install(scene,data,shot,row,rig):
    from mathutils import Quaternion
    from .previs_source_joints import observations
    actor = shot['actors'][0]
    ad = rig.animation_data
    owner = scene.get('octap_previs_owner')
    # The scene is stamped first. Individual datablocks are stamped only after
    # prop installation and key reduction, so reject already published actions.
    if (not owner or not scene.get('octap_previs_transaction')
            or rig.get('octap_previs_owner',owner)!=owner or rig.parent or rig.constraints
            or rig.get('octap_generated_custom_cast') or rig.get('octap_block_preset')!='REFERENCE'
            or str(actor.get('id'))!=str(row['actor']) or len(actor.get('source_person_ids',()))!=1
            or rig.get('octap_previs_actor_segment')!=row.get('segment') or shot.get('contact_groups')
            or not ad or not ad.action or ad.action.library or ad.nla_tracks
            or ad.action.users-int(ad.action.use_fake_user)>1
            or ad.action.get('octap_previs_owner',owner)!=owner or ad.action.get('octap_local_edits')
            or rig.get('octap_previs_initial_action') or rig.get('octap_sparse_action')):
        return
    rate = float(data['fps'])
    frames = np.arange(shot['first']+1,shot['end']+1)
    # Read only the worker's measured joint cache. Missing evidence leaves FK intact.
    points = observations(shot,actor,(data['width'],data['height']),rate)
    repeated = set(shot.get('repeated_exposures',()))
    steps = []
    arm = None
    for k,side in enumerate(('left','right')):
        leg = _chain(rig,side,('thigh','shin','foot'),frames)
        if leg:
            curves,q = leg
            for a,b in _swing_gaps(q,points[:,[11+k,13+k,15+k]],rate):
                if frames[a]<row['first'] or frames[b]>row['last']:
                    continue
                ticks = np.cumsum([i not in repeated for i in range(a+1,b+1)])
                if not ticks[-1]:
                    continue
                poses = [[Quaternion(x).slerp(Quaternion(y),float(t))
                          for x,y in zip(q[a],q[b])] for t in ticks[:-1]/ticks[-1]]
                _write(curves,range(a+1,b),poses)
                steps.append([side,int(frames[a+1]),int(frames[b-1])])
        if side in row['hands']:
            continue
        start = _lower_exit(points[:,[5+k,7+k,9+k]],data['height'],rate)
        if start is None or not row['first']<=frames[start]<=row['last']:
            continue
        chain = _chain(rig,side,('upper_arm','forearm','hand'),frames)
        if not chain:
            continue
        curves,q = chain
        # Continue the last visible reach in shoulder space. Keep some natural
        # upper-arm motion and avoid changing an already hanging forearm.
        n = max(3,round(.35*rate))
        if not _folded_after_exit(scene,rig,side,frames,start,n):
            continue
        indices = range(start+1,len(frames))
        poses = []
        for i in indices:
            t = min(1.,(i-start)/n)
            poses.append([Quaternion(x).slerp(Quaternion(y),w*t*t*(3.-2.*t))
                          for x,y,w in zip(q[i],q[start],(.55,.95,.95))])
        _write(curves,indices,poses)
        arm = [side,int(frames[start+1])]
    support = _ground_walk(scene,rig,shot,row,frames,points,data['height'],rate)
    if steps or arm or support:
        ad.action.update_tag()
        result = dict(actor=row['actor'],swing=steps,lower_exit=arm)
        if support:
            result['support'] = support
            from . import previs_stride_exit
            bridge = previs_stride_exit.attempt(scene,data,shot,row,rig,frames,points)
            if bridge:
                support['transition'] = bridge
        return result
