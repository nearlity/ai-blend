"""Resolve an evidenced foreground exchange on the source clock across native Actions."""
from pathlib import Path
import numpy as np

from . import previs_collision_group as group
from . import previs_contact_gap as gap


def _rotation(axis, angles):
    norm = np.linalg.norm(axis, axis=-1, keepdims=True)
    if np.min(norm) <= 1.e-7:
        raise ValueError('Degenerate rotation axis')
    cross = np.cross((axis/norm)[:, None], np.eye(3)).transpose(0, 2, 1)
    if angles.ndim == 2:
        cross = cross[:, None]
    a = angles[..., None, None]
    return np.eye(3) + np.sin(a)*cross + (1.-np.cos(a))*(cross@cross)


def _filter(values, radius):
    kernel = np.hanning(2*radius+1)
    kernel /= kernel.sum()
    return np.stack([np.convolve(np.pad(x, radius, mode='edge'), kernel, 'valid')
                     for x in values.T], axis=1)


def _arm_angles(losses, states, fps):
    distance = np.linalg.norm(states[:,None]-states, axis=-1)
    prior = 1.5*(distance/.07)**2
    prior[distance*fps > 5.] = np.inf
    total = np.zeros(len(states))
    history = []
    for loss in losses:
        score = total[:, None]+prior
        history.append(score.argmin(0))
        total = score.min(0)+loss
    index = total.argmin()
    steps = []
    for link in reversed(history):
        steps.append(index)
        index = link[index]
    return _filter(states[steps[::-1]], max(2, round(.10*fps)))


def _clearance(center, axes, half, x, basis, sizes):
    """Conservative oriented-box lower bound along each local axis."""
    delta = center[:, :, None]-x
    dots = np.abs(axes[:, :, None]@basis.transpose(0,2,1))
    a = np.abs(np.einsum('tiac,tijc->tija', axes, delta))-half[:,None]
    b = np.abs(np.einsum('jbc,tijc->tijb', basis, delta))-sizes
    a -= np.einsum('tijab,jb->tija', dots, sizes)
    b -= np.einsum('tijab,ia->tijb', dots, half)
    return np.maximum(a.max(-1), b.max(-1))


def _sweep(mesh, shoulder, who, side, camera, template, fps, tracked):
    # Try complete two-link turns, without changing elbow bend or bone length.
    labels = sorted(set(template['weights'].argmax(1)))
    active = [labels.index(tag+side) for tag in (16,18)]
    own = [labels.index(tag) for tag in (0,15,1,2,17-side,19-side)]
    center, axes, half = gap._bounds(mesh[:,who], template)
    peer, world, extent = gap._bounds(mesh[:,1-who], template)
    y = np.concatenate((peer,center[:,own]),1)
    basis = np.concatenate((world,axes[:,own]),1)
    sizes = np.concatenate((extent,half[own]))
    x, ax, arm = center[:,active], axes[:,active], half[active]
    up = np.broadcast_to([0.,0.,1.],shoulder.shape)
    radial = x[:,0]-shoulder
    pitch = _filter(np.cross(radial,up), max(2,round(.16*fps)))
    small = np.linalg.norm(pitch, axis=-1)<.006
    pitch[small] = camera[small,:3,0]
    grid = np.deg2rad(np.arange(-54,55,6))
    angles = np.array(np.meshgrid(grid,grid)).reshape(2,-1).T
    angles = angles[np.linalg.norm(angles,axis=1)<np.deg2rad(56)]
    losses = []
    trunk = peer.shape[1]
    for i in range(len(x)):
        turn = (_rotation(up[i:i+1], angles[None,:,0]) @
                _rotation(pitch[i:i+1], angles[None,:,1]))[0]
        centers = (x[i]-shoulder[i])@turn.transpose(0,2,1)+shoulder[i]
        axes = ax[i][None]@turn[:,None].transpose(0,1,3,2)
        gap_m = _clearance(centers, axes, arm, y[i], basis[i], sizes)
        # Only the attachment seam may meet the actor's own trunk.
        fraction = min(.42, .060/max(np.linalg.norm(radial[i]),1.e-5))
        clipped = centers[:,:1]+fraction*(centers[:,:1]-shoulder[i])
        partial = arm[:1].copy()
        partial[0,partial[0].argmax()] *= 1.-fraction
        gap_m[:,0,trunk] = _clearance(clipped, axes[:,:1], partial, y[i,trunk:trunk+1],
                                      basis[i,trunk:trunk+1], sizes[trunk:trunk+1])[:,0,0]
        gap_m[:,:,trunk:] -= .003
        overlap = np.minimum(0.,gap_m-.014)
        overlap[:,:,trunk:] *= 5.
        drift = (centers[:,1]-x[i,1])@camera[i,:3,:2]
        loss = (1.8e4*np.sum(overlap**2,axis=(1,2))+2.*np.sum((drift/.07)**2,axis=1)
                + np.sum((angles/.4)**2,axis=1))
        joints, source, projection, size = tracked
        observed = source[i,who,[7+side,9+side]]
        valid = ((observed[:,2]>=.65) & (observed[:,:2]>=0.).all(1)
                 & (observed[:,:2]<size).all(1))
        if valid.any():
            tips = joints[i,who,[side,2+side]][valid]
            transformed = (tips-shoulder[i])@turn.transpose(0,2,1)+shoulder[i]
            pixels = transformed@projection[i,:,:3].T + projection[i,:,3]
            image = pixels[:,:,:2]/np.maximum(.01,pixels[:,:,2:])
            residual = np.linalg.norm(image-observed[valid,:2],axis=2)/size[1]
            neutral = np.linalg.norm(angles,axis=1).argmin()
            # The same apparent wrist can belong to the other actor. Stop
            # pulling at it once the residual exceeds the forearm span.
            loss += 2200.*np.sum(np.minimum(residual,.19),axis=1)
            loss += 7.0e4*np.sum(np.maximum(residual-residual[neutral]-.002,0.)**2,axis=1)
        losses.append(loss)
    yaw, lift = _arm_angles(losses, angles, fps).T
    return _rotation(up,yaw)@_rotation(pitch,lift)


def _route(mesh, centers, camera, parts, votes, fps, clock):
    samples = {}
    for i in np.flatnonzero(np.r_[True,np.diff(clock)>0]):
        a, b = [[row[k] for k in parts] for row in mesh[i]]
        axis = -camera[i,:2,2].copy()
        axis /= max(np.linalg.norm(axis),1.e-6)
        samples[clock[i]] = (group.shell_constraints(a,b),axis,
                             centers[i,1,:2]-centers[i,0,:2],votes[i])
    return group.pair_path(samples,len(samples),fps)[clock]


def solve(mesh, shoulders, centers, camera, parts, template, votes, fps, repeats, contact_side, joints, source, projection, size):
    """Retain both visible performers. Plan body clearance before reaching round a partner."""
    labels = template['weights'].argmax(1)
    core = [k for k in parts if (labels[k]<16).all()]
    clock = np.cumsum(~np.isin(np.arange(len(mesh)),repeats))-1
    if not core or clock[0]!=0:
        return
    first = _route(mesh,centers,camera,core,votes,fps,clock)
    offset = np.stack((-first,first),axis=1)*.5
    working = mesh.copy()
    working[:,:,:,:2] += offset[:,:,None,:]
    joints = joints.copy()
    joints[:,:,:,:2] += offset[:,:,None,:]
    turns = {}
    # Resolve the observed shoulder-side contact first. Keep the two free arms
    # away from this contact and from the grip on their own side.
    s = contact_side
    for who, side in ((1,s),(0,1-s),(1,1-s),(0,s)):
        pivot = shoulders[:,who,side].copy()
        pivot[:,:2] += offset[:,who]
        turn = _sweep(working,pivot,who,side,camera,template,fps,(joints,source,projection,size))
        turn = turn[np.flatnonzero(np.r_[True,np.diff(clock)>0])[clock]]
        turns[who,side] = turn
        mask = np.isin(labels,[16+side,18+side])
        points = working[:,who,mask]
        working[:,who,mask] = (points-pivot[:,None])@turn.transpose(0,2,1)+pivot[:,None]
    working[:,:,:,:2] -= offset[:,:,None,:]
    path = _route(working,centers,camera,parts,votes,fps,clock)
    return path, turns


def _align(previous, current, source, size, projection, fps, clock, span=.12, speed=.45):
    # Correct shared drift only. The support plane and relative contacts are
    # invariant under a common translation in world XY.
    step = speed / (np.sqrt(2.) * fps)
    radius = min(20, int(span / step))
    axis = np.arange(-radius, radius+1)*step
    grid = np.stack(np.meshgrid(axis, axis), axis=-1)
    norm2 = (grid**2).sum(-1)
    penalty = norm2 / span**2
    penalty[norm2 > span**2] = np.inf
    cost = np.zeros_like(norm2)
    count = len(axis)
    moves = [(i,j) for i in (0,1,-1) for j in (0,1,-1)]
    steps = []
    observations = source[:,:,5:13]
    for t in np.flatnonzero(np.r_[True,np.diff(clock)>0]):
        v = np.pad(cost,1,constant_values=np.inf)
        trials = np.stack([v[1+i:1+i+count,1+j:1+j+count]+.09*(i*i+j*j) for i,j in moves])
        steps.append(trials.argmin(0))
        cost = trials.min(0)+penalty
        obs = observations[t]
        valid = (obs[:,:,2]>=.65)&(obs[:,:,:2]>=0.).all(2)&(obs[:,:,:2]<size).all(2)
        if not np.any(valid):
            continue
        matrix = projection[t]
        y = obs[valid,:2]
        def residual(a):
            xy = a[...,:2] / np.maximum(.01,a[...,2:])
            return np.linalg.norm(xy-y,axis=-1) / size[1]
        baseline = residual(previous[t][valid]@matrix[:,:3].T + matrix[:,3])
        future = current[t][valid]@matrix[:,:3].T + matrix[:,3]
        errors = residual(future+(grid@matrix[:,:2].T)[:,:,None])
        worse = np.maximum(0.,errors-baseline-.002)
        cost += 4.*np.mean(80.*np.minimum(errors,.19)+2400.*np.minimum(worse,.10)**2,axis=-1)
    i,j = np.unravel_index(cost.argmin(),cost.shape)
    result = []
    for trace in reversed(steps):
        result.append(grid[i,j])
        di,dj = moves[trace[i,j]]
        i,j = i+di,j+dj
    return _filter(np.array(result[::-1]),max(2,round(fps*.13)))[clock]


_LANDMARKS = ('left_upper_arm','right_upper_arm','left_forearm','right_forearm',
              'left_hand','right_hand','left_thigh','right_thigh')


def _roles(actors, count):
    """Require a single identified dyad and an unambiguous measured arm."""
    clues = {}
    for actor in actors:
        track = actor.get('continuity_subject') or {}
        if track.get('kind') != 'exchange' or not track.get('overlap_pair'):
            continue
        with np.load(track['path'],allow_pickle=False) as record:
            target = record['targets']
        if (target.shape not in ((count,5),(count,12)) or
                not np.isfinite(target).all() or np.min(target[:,4]) <= 0.):
            return
        previous = clues.setdefault(str(actor['id']),target)
        if not np.array_equal(previous,target):
            return
    if len(clues)!=2 or sorted(a.shape[1] for a in clues.values())!=[5,12]:
        return
    leader,peer = sorted(clues,key=lambda key: clues[key].shape[1])
    track = clues[peer]
    side = np.unique(track[track[:,10]>.5,9])
    if len(side)!=1 or side[0] not in (0.,1.):
        return
    return (leader,peer),int(side[0]),np.sign(track[:,4]-clues[leader][:,4])


def _read_surface(obj, graph, n):
    body = obj.evaluated_get(graph)
    if obj.hide_render or len(body.data.vertices)!=n:
        raise ValueError('Unexpected body mesh')
    vertices = np.empty(3*n,np.float32)
    body.data.vertices.foreach_get('co',vertices)
    world = np.asarray(body.matrix_world)
    return vertices.reshape(-1,3)@world[:3,:3].T+world[:3,3]


def _proposal(context, members, roles, shot, data):
    from .previs_contact_shells import _components
    from .previs_source_joints import observations
    from .previs_sole_guard import _local_quaternions

    identities,side,votes = roles
    scene = context.scene
    first = shot['first']
    count = len(votes)
    size = np.array([data['width'],data['height']])
    camera = members[0][0]
    template = gap._resources(Path(__file__).parent)[1]
    n = len(template['vertices'])
    surfaces, evidence = {}, {}
    source_shot = members[0][2]
    parts = None
    for _,rig,info,actor in members:
        bodies = [o for o in rig.children_recursive if o.type=='MESH'
                  and o.find_armature()==rig and len(o.data.vertices)==n]
        if len(bodies)!=1 or any(rig.pose.bones.get(k) is None for k in _LANDMARKS):
            return
        if any(rig.pose.bones[k].constraints or rig.pose.bones[k].rotation_mode!='QUATERNION'
               for k in _LANDMARKS[:2]):
            return
        body = surfaces[rig] = bodies[0]
        chunks = list(_components([tuple(f.vertices) for f in body.data.polygons]))
        if not chunks or not all(closed for _,_,closed in chunks):
            return
        indices = [idx for idx,_,_ in chunks]
        if parts is not None and (len(indices)!=len(parts)
                                  or not all(np.array_equal(a,b) for a,b in zip(parts,indices))):
            return
        parts = indices
        evidence[rig] = observations(info,actor,size,data['fps'])
        if len(evidence[rig])!=count:
            return
    visible = []
    mesh = np.empty((count,2,n,3))
    centers = np.empty((count,2,3))
    cameras = np.empty((count,4,4))
    projection = np.empty((count,3,4))
    landmarks = np.empty((count,2,len(_LANDMARKS),3))
    source = np.empty((count,2,17,3))
    for t in range(count):
        scene.frame_set(first+t)
        live = [r for k in identities for _,r,_,a in members if str(a['id'])==k
                and not r.hide_render and r.visible_get()]
        if len(live)!=2 or live[0]==live[1]:
            return
        ids = [str(a['id']) for _,r,_,a in members if r in live]
        if set(ids)!=set(identities):
            return
        visible.append(live)
        graph = context.evaluated_depsgraph_get()
        cameras[t] = camera.matrix_world
        view = np.asarray(camera.calc_matrix_camera(graph,x=int(size[0]),y=int(size[1]),
                          scale_x=scene.render.pixel_aspect_x,scale_y=scene.render.pixel_aspect_y)
                          @ camera.matrix_world.inverted())
        projection[t] = [(view[3]+view[0])*(size[0]/2),(view[3]-view[1])*(size[1]/2),view[3]]
        for i,rig in enumerate(live):
            mesh[t,i] = _read_surface(surfaces[rig],graph,n)
            centers[t,i] = rig.matrix_world@rig.pose.bones['hips'].head
            landmarks[t,i] = [rig.matrix_world@rig.pose.bones[k].head for k in _LANDMARKS]
            source[t,i] = evidence[rig][t]
    repeats = source_shot.get('repeated_exposures',())
    result = solve(mesh,landmarks[:,:,:2],centers,cameras,parts,template,votes,data['fps'],
                   repeats,side,landmarks[:,:,2:6],source,projection,size)
    if result is None:
        return
    path, turns = result
    current = landmarks.copy()
    offsets, arms = {}, {}
    for t, live in enumerate(visible):
        scene.frame_set(first+t)
        for i,rig in enumerate(live):
            move = offsets.setdefault(rig,np.zeros((count,2)))
            move[t] = path[t]*(i-.5)
            for s,key in enumerate(_LANDMARKS[:2]):
                turn = turns[i,s][t]
                q = next(_local_quaternions(rig,[rig.pose.bones[key]],[turn]))
                arms.setdefault(rig,{}).setdefault(key,{})[first+t] = None,q
                pivot = landmarks[t,i,s]
                distal = current[t,i,2+s:6:2]
                distal[:] = (distal-pivot)@turn.T+pivot
            current[t,i,:,:2] += move[t]
    clock = np.cumsum(~np.isin(np.arange(count),repeats))-1
    shift = _align(landmarks,current,source,size,projection,data['fps'],clock)
    for t, live in enumerate(visible):
        for rig in live:
            offsets[rig][t] += shift[t]
    if any(not np.isfinite(x).all() for x in offsets.values()):
        return
    return arms,offsets


def _excursions(screen, observed, clock, height, fps):
    """Find a brief, unwitnessed return of the wrist relative to its own shoulder."""
    unique = np.flatnonzero(np.r_[True,np.diff(clock)>0])
    hand = screen[unique,2]-screen[unique,0]
    change = np.diff(hand,axis=0)
    speed = np.linalg.norm(change,axis=1)
    fast = np.flatnonzero(speed>max(4.,3.*height/fps))
    peaks = []
    for k in fast:
        if peaks and k==peaks[-1]+1 and change[k]@change[peaks[-1]]>0.:
            if speed[k]>speed[peaks[-1]]:
                peaks[-1] = k
        else:
            peaks.append(k)
    for i,j in zip(peaks,peaks[1:]):
        if j-i>round(.24*fps) or j-i<2 or i<1 or j+2>=len(hand):
            continue
        if change[i]@change[j]>-.55*speed[i]*speed[j]:
            continue
        seg = unique[i:j+2]
        a,b = seg[0],seg[-1]
        if (not np.isfinite(screen[a:b+1]).all() or
                (observed[a+1:b,1:,2]>=.65).any() or
                np.max(observed[max(a-2,0):a+1,2,2])<.65 and
                np.max(observed[b:b+3,2,2])<.65):
            continue
        track = hand[i:j+2]
        interp = np.linspace(track[0],track[-1],len(track))
        peak = np.linalg.norm(track-interp,axis=1).max()
        if (peak>.13*height and np.linalg.norm(track[0]-track[-1])<peak*.72 and
                np.linalg.norm(screen[a,0]-screen[b,0])<.12*height):
            yield a,b


def _handoff_impulses(screen, observed, clock, height, fps, side, subject):
    """Ease a one-exposure jump when a partner has briefly taken over the tracked arm."""
    if (not subject.get('overlap_pair') or subject.get('kind') != 'exchange'
            or not 15 <= fps <= 60):
        return
    track = [5+side, 7+side, 9+side]
    arm = screen[:,track]
    ticks = np.arange(len(arm))
    shared = np.isin(ticks, subject.get('rejected_shared_shoulders', ()))
    on = shared.copy()
    hold = subject.get('observed_arm') or ()
    gap = subject.get('gap') or ()
    if len(gap) == 2:
        on |= (ticks >= gap[0]) & (ticks < gap[1])
    # A reversed shoulder pair at the exact handoff is evidence of a possible partner swap.
    shoulder = observed[:,5,0] - observed[:,6,0]
    prior = screen[:,5,0] - screen[:,6,0]
    crossed = ((observed[:,5:7,2] >= .65).all(1) & (shoulder*prior < 0)
               & (np.minimum(abs(shoulder),abs(prior)) > .08*height))
    distal = observed[:,track[1:]]
    delta = np.linalg.norm(arm[:,1:] - distal[:,:,:2], axis=2)
    foreign = (on & crossed)[:,None] & (delta > .20*height)
    reliable = ((distal[:,:,2] >= .65) & ~foreign).any(1)
    unique = np.r_[True, np.diff(clock)>0]
    allowed = np.flatnonzero(unique)
    disputed = crossed & on & unique
    wrist = arm[:,2] - arm[:,0]
    jump = np.linalg.norm(np.diff(wrist[allowed],axis=0),axis=1)
    window = max(3,round(.13*fps))
    done = -1
    for i in np.flatnonzero(jump > 2.25*height/fps):
        if i < window or i+window >= len(allowed):
            continue
        left, right = allowed[i:i+2]
        if left <= done or not (on[left] or on[right]):
            continue
        a,b = allowed[i-window+1], allowed[i+window]
        if shared[left] or shared[right]:
            a = allowed[max(0,i-window)]
        before = np.flatnonzero(reliable[a:left+1])
        after = np.flatnonzero(reliable[right:b+1])
        if len(before):
            a += before[-1]
        if len(after):
            b = right + after[0]
        if (a <= done or clock[b]-clock[a] < window or reliable[a+1:b].any()
                or (len(hold)==2 and a<hold[1] and b>=hold[0])
                or not (shared[left] or shared[right] or np.count_nonzero(disputed[a:b]) >= 2)
                or not np.isfinite(arm[a:b+1]).all()
                or np.linalg.norm(wrist[b]-wrist[a]) > .35*height
                or np.linalg.norm(arm[b,0]-arm[a,0]) > .16*height):
            continue
        done = b
        yield a,b


def steady(context, cast, data, cut, before, names):
    """Remove short unsupported wrist swings inside an accepted pair exchange."""
    from mathutils import Quaternion
    from . import previs_finish_collision as finish, previs_finish_jitter as jitter
    from .previs_source_joints import observations
    from .previs_pose_constraints import _restore, _save_curve_samples

    size = np.array((data['width'],data['height']))
    scene = context.scene
    repairs = []
    for camera, rig, shot, actor in cast:
        if rig.name not in names or str(shot['id'])!=cut:
            continue
        frames = np.arange(shot['first']+1,shot['end']+1)
        repeat = shot.get('repeated_exposures',())
        clock = np.cumsum(~np.isin(np.arange(len(frames)),repeat))-1
        evidence = observations(shot,actor,size,data['fps'])
        bones = _LANDMARKS[:4]
        if any(rig.pose.bones[k].rotation_mode!='QUATERNION' or rig.pose.bones[k].constraints for k in bones):
            continue
        screen,angles = jitter._sample(scene,camera,rig,frames,size,bones)
        for side in range(2):
            track = [5+side,7+side,9+side]
            windows = list(_excursions(screen[:,track],evidence[:,track],clock,size[1],data['fps']))
            extra = _handoff_impulses(screen,evidence,clock,size[1],data['fps'],side,
                                      actor.get('continuity_subject') or {})
            handoffs = [(a,b) for a,b in extra if not any(a <= y and b >= x for x,y in windows)]
            for a,b in windows + handoffs:
                if not np.isfinite(screen[a:b+1,track]).all():
                    continue
                seq = frames[a:b+1]
                span = {cut:set(map(int,seq))}
                if any(rig.name in k[3] for k in finish._contacts_at(before,span)):
                    continue
                edits = {}
                for bone in bones[side::2]:
                    q = angles[bone]
                    for t in range(a+1,b):
                        amount = float((clock[t]-clock[a])/(clock[b]-clock[a]))
                        corrected = Quaternion(q[a]).slerp(Quaternion(q[b]),amount)
                        corrected.make_compatible(Quaternion(q[t]))
                        edits.setdefault(bone,{})[int(frames[t])] = None,corrected
                saved = _save_curve_samples(rig,edits)
                keep = False
                try:
                    updated,_ = jitter._sample(scene,camera,rig,seq,size,bones)
                    old = screen[a:b+1,track]
                    new = updated[:,track]
                    def peak(x):
                        return np.linalg.norm(np.diff(x[:,1:],axis=0),axis=-1).max()
                    if (not np.isfinite(new).all() or peak(new)>.6*peak(old)
                            or np.max(abs(new[[0,-1]]-old[[0,-1]]))>.01):
                        continue
                    after = finish.scan(context,cast,data,frames_by_shot=span)
                    if (any(rig.name in k[3] for k in finish._contacts_at(after,span))
                            or not finish._missing_at(after,span)<=finish._missing_at(before,span)):
                        continue
                    before = finish._replace_checked(before,after,span)
                    repairs.append(dict(shot=cut,objects=[rig.name],
                                  method='handoff_arm_ease' if (a,b) in handoffs else 'occluded_arm_return',
                                  first=int(seq[0]),last=int(seq[-1]),side=side,
                                  prior_px=float(peak(old)),current_px=float(peak(new))))
                    keep = True
                finally:
                    if not keep:
                        _restore(rig,*saved)
    return before,repairs


def attempt(context, cast, data, cut, before, owned, locks):
    from . import previs_finish_collision as finish
    if data.get('block_model')!='REFERENCE' or not 1. <= data['fps'] <= 60.:
        return before,None
    members = [(cam,r,sh,a) for cam,r,sh,a in cast if str(sh['id'])==cut
               and (a.get('continuity_subject') or {}).get('overlap_pair')]
    if not members or len({c.name for c,_,_,_ in members})!=1:
        return before,None
    report = before[cut]
    count = report['last']-report['first']+1
    names = {r.name for _,r,_,_ in members}
    if not 3 <= count <= 1200 or any(owned.get(r.name) or locks.get(r.name)
            or not finish._editable(r) or r.get('octap_continuity_subject')!='exchange'
            for _,r,_,_ in members):
        return before,None
    contacts = [row for row in report['contacts'] if row['kind']=='pair' and names.intersection(row['objects'])]
    if not contacts or any(row['contact'] or not names.issuperset(row['objects']) for row in contacts):
        return before,None
    entry = dict(shot=cut,objects=sorted(names),method='observed_exchange')
    try:
        roles = _roles([actor for _,_,_,actor in members],count)
        if not roles:
            return before,None
        result = _proposal(context,members,roles,report,data)
    except (OSError,ValueError,KeyError,np.linalg.LinAlgError) as e:
        return before,dict(entry,rollback=type(e).__name__)
    if not result:
        return before,None
    arms,offsets = result
    frames = set(range(report['first'],report['last']+1))
    windows = {(cut,rig.name):frames for rig in arms}
    scene = context.scene
    reference = finish._source_errors(scene,members,windows,data)
    if not reference:
        return before,None
    from .previs_pose_constraints import _restore, _save_curve_samples
    restore = []
    accepted = False
    try:
        for rig,values in arms.items():
            restore.append((rig,*_save_curve_samples(rig,values)))
            finish._position_keys(scene,rig,report['first'],offsets[rig])
        check = finish._source_errors(scene,members,windows,data)
        if not finish._projection_passes(reference,check,data['height'],data['fps']):
            return before,dict(entry,rollback='source_projection_degraded')
        after = finish.scan(context,cast,data,frames_by_shot={cut:frames})
        if not finish._accept(before,after,{cut:frames}):
            return before,dict(entry,rollback='contacts_unchanged_or_new')
        entry['observations'] = len(reference)
        result = finish._replace_checked(before,after,{cut:frames})
        accepted = True
        return result,entry
    finally:
        if not accepted:
            for saved in restore:
                _restore(*saved)
