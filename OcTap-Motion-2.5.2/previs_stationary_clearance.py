"""Resolve an isolated pair of planted onlookers before global depth separation."""
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from . import previs_contact_gap as gap, previs_source_joints
from .previs_collision_group import bound_corrections
from .previs_exchange_clearance import _arm_angles, _clearance, _filter, _read_surface, _rotation


def _background(shot,actor):
    sources = actor.get('source_person_ids') or ()
    if len(sources)!=1 or any(actor.get(k) for k in (
            'continuity_subject','seat_event','raw_segments','support','hand_supports','manual')):
        return False
    who = str(actor['id'])
    if sum(str(row['id'])==who for row in shot.get('actors',()))!=1:
        return False
    for group in shot.get('contact_groups',()):
        if who in map(str,group.get('members',())):
            return False
    if any(str(item.get('actor'))==who for item in shot.get('held_props',())):
        return False
    roles = [r for r in shot.get('stage_roles',{}).get('actors',()) if str(r.get('actor'))==who]
    return (len(roles)==1 and roles[0].get('role')=='background'
            and list(map(str,roles[0].get('tracks',())))==[str(sources[0])])


def _standing_sides(pts, size, fps):
    """Independent evidence of both feet, sustained upright legs and an observed arm."""
    if pts is None or len(pts)<3*fps or pts.shape[1:]!=(17,3):
        return ()
    seen = (np.isfinite(pts).all(-1) & (pts[:,:,:2]>=0.).all(-1)
            & (pts[:,:,:2]<size).all(-1) & (pts[:,:,2]>.55))
    feet = seen[:,15:17].all(1)
    good = feet & seen[:,[5,6,11,12]].all(1)
    if feet.mean()<.82 or good.mean()<.32:
        return ()
    foot = pts[good,15:17,:2]
    pelvis = pts[good,11:13,:2].mean(1)
    neck = pts[good,5:7,:2].mean(1)
    height = np.median(foot.mean(1)[:,1]-neck[:,1])
    if height<.22*size[1] or np.quantile(foot[:,:,1]-pelvis[:,None,1],.10)<.50*height:
        return ()
    swing = np.ptp(np.quantile(foot-pelvis[:,None,:],[.05,.95],axis=0),axis=0)/height
    if swing[:,1].max()>.085 or swing[:,0].max()>.18:
        return ()
    if np.ptp(np.quantile(foot[:,0]-foot[:,1],[.04,.96],axis=0),axis=0).max()>.15*height:
        return ()
    return tuple(i for i in (0,1) if seen[:,[7+i,9+i]].mean(0).min()>.35)


def _stationary(sample, index):
    # Constant foot-to-pelvis offsets also occur on a moving platform. Require
    # a fixed camera centre and near-constant world directions to both feet.
    if not sample['visible'][:,index].all():
        return False
    camera = sample['camera']
    if np.linalg.norm(np.ptp(camera[:,:3,3],axis=0))>.015:
        return False
    pts = sample['src'][:,index]
    ok = (pts[:,15:17,2]>.55).all(1)
    if ok.mean()<.82:
        return False
    xy = pts[ok,15:17,:2].mean(1)
    directions = np.linalg.solve(sample['projection'][ok,:,:3],np.c_[xy,np.ones(len(xy))][:,:,None])[:,:,0]
    directions /= np.maximum(1.e-7,np.linalg.norm(directions,axis=1,keepdims=True))
    roots = sample['roots'][:,index,:2]
    return (np.linalg.norm(np.ptp(np.quantile(directions,[.05,.95],axis=0),axis=0))<.024
            and np.linalg.norm(np.ptp(np.quantile(roots,[.05,.95],axis=0),axis=0))<.34)


def _component(rows, background, standing, fps):
    """Require a single isolated arm-only edge. A neighbour may not link two groups."""
    graph, pairs = defaultdict(set), defaultdict(list)
    for row in rows:
        if row.get('kind')!='pair':
            continue
        a,b = row['objects']
        graph[a].add(b)
        graph[b].add(a)
        pairs[tuple(sorted((a,b)))].append(row)
    eligible = []
    for (a,b),evidence in pairs.items():
        if not standing.get(a) or not standing.get(b) or len(evidence)<.45*fps:
            continue
        if any(not r.get('crossing_arms') or not r.get('contact_shell_depths_m')
               or r['contact_shell_depths_m']['body']>.0005 for r in evidence):
            continue
        leaves = [(anchor,neighbour) for anchor,other in ((a,b),(b,a))
                  for neighbour in sorted(graph[anchor]-{other})]
        names = {a,b}|{peer for _,peer in leaves}
        if (not names<=background or len(leaves)>2 or
                any(graph[peer]!={anchor} or standing.get(peer) for anchor,peer in leaves)):
            continue
        if any(r.get('contact') or r.get('kind') not in ('pair','self')
               for r in rows if names.intersection(r.get('objects',()))):
            continue
        counts = Counter((n,side) for r in evidence for n,side in r['crossing_arms'])
        options = [(n,side) for (n,side),v in counts.items() if v>=.8*len(evidence)
                   and n in (a,b) and int(side=='right') in standing.get(n,())]
        if {n for n,_ in options}!={a,b}:
            continue
        self_hits = Counter((r['objects'][0],r.get('side')) for r in rows if r.get('kind')=='self')
        actor,side = max(sorted(options),key=self_hits.__getitem__)
        if self_hits[actor,side]<.5*fps:
            continue
        peer = b if actor==a else a
        eligible.append((actor,peer,int(side=='right'),leaves))
    return eligible[0] if len(eligible)==1 else None


def _samples(context,group,data,first,last):
    scene=context.scene
    template=gap._resources(Path(gap.__file__).parent)[1]
    count=len(template['vertices'])
    dims=(data['width'],data['height'])
    names=[r.name for _,r,_,_ in group]
    camera=group[0][0]
    n=last-first+1
    surfaces = []
    for _,rig,_,_ in group:
        bodies = [obj for obj in rig.children_recursive
                  if obj.type=='MESH' and obj.find_armature()==rig]
        if len(bodies)!=1:
            raise ValueError('No unique reference surface')
        surfaces.append(bodies[0])
    meshes=np.zeros((n,len(names),count,3))
    points=np.zeros((n,len(names),12,3))
    visible=np.zeros((n,len(names)),bool)
    roots=np.zeros((n,len(names),3))
    q = np.empty((n,4,4))
    proj = np.empty((n,3,4))
    src=np.stack([previs_source_joints.observations(sh,a,dims,data['fps']) for _,r,sh,a in group],1)
    for i in range(n):
        scene.frame_set(first+i)
        graph=context.evaluated_depsgraph_get()
        q[i]=camera.matrix_world
        mat=np.array(camera.calc_matrix_camera(graph,x=dims[0],y=dims[1])@camera.matrix_world.inverted())
        proj[i]=[(mat[3]+mat[0])*(dims[0]/2.),(mat[3]-mat[1])*(dims[1]/2.),mat[3]]
        for j,(_,r,_,_) in enumerate(group):
            if r.hide_render or not r.visible_get():
                continue
            visible[i,j]=True
            meshes[i,j]=_read_surface(surfaces[j],graph,count)
            roots[i,j]=r.matrix_world@r.pose.bones['hips'].head
            points[i,j]=np.array([r.matrix_world@r.pose.bones[s+'_'+k].head for k in ('upper_arm','forearm','hand','thigh','shin','foot') for s in ('left','right')])
    return dict(meshes=meshes,points=points,src=src,visible=visible,roots=roots,camera=q,projection=proj)


def _sweep(mesh, shoulder, side, camera, template, fps, tracked, weight_blend):
    # Try complete two-link turns, without changing elbow bend or bone length.
    labels = sorted(set(template['weights'].argmax(1)))
    active = [labels.index(tag+side) for tag in (16,18)]
    own = [labels.index(tag) for tag in (0,15,1,2,17-side,19-side)]
    center, axes, half = gap._bounds(mesh[:,0], template)
    peer,world,extent = gap._bounds(mesh[:,1],template)
    y = np.concatenate((peer,center[:,own]),1)
    basis = np.concatenate((world,axes[:,own]),1)
    sizes = np.concatenate((extent,half[own]))
    x, ax, arm = center[:,active], axes[:,active], half[active]
    up = camera[:,:3,0]
    pitch = camera[:,:3,2]
    radial = x[:,0]-shoulder
    twist = tracked[0][:,0,side]-shoulder
    grid = np.deg2rad(np.arange(-24,25,6))
    angles = np.array(np.meshgrid(grid,grid,np.deg2rad(np.arange(-24,25,8)))).reshape(3,-1).T
    losses = []
    trunk = peer.shape[1]
    for i in range(len(x)):
        if not weight_blend[i]:
            losses.append(np.sum((angles/.065)**2,axis=1))
            continue
        turn = (_rotation(up[i:i+1], angles[None,:,0]) @
                _rotation(pitch[i:i+1], angles[None,:,1]) @
                _rotation(twist[i:i+1], angles[None,:,2]))[0]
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
        neutral = np.linalg.norm(angles,axis=1).argmin()
        overlap = np.minimum(0.,gap_m-.025)
        own0 = overlap[neutral,:,trunk:]
        own_dist = overlap[:,:,trunk:]
        loss = (3.0e5*np.sum(overlap[:,:,:trunk]**2,axis=(1,2))+
                5.0e3*np.sum(own_dist**2,axis=(1,2))+
                5.0e5*np.sum(np.minimum(0.,own_dist-own0)**2,axis=(1,2))+
                np.sum((angles/.065)**2,axis=1))
        joints, source, projection, size = tracked
        observed = source[i,0,[7+side,9+side]]
        valid = ((observed[:,2]>=.55) & (observed[:,:2]>=0.).all(1)
                 & (observed[:,:2]<size).all(1))
        if valid.any():
            tips = joints[i,0,[side,2+side]][valid]
            transformed = (tips-shoulder[i])@turn.transpose(0,2,1)+shoulder[i]
            pixels = transformed@projection[i,:,:3].T + projection[i,:,3]
            image = pixels[:,:,:2]/np.maximum(.01,pixels[:,:,2:])
            residual = np.linalg.norm(image-observed[valid,:2],axis=2)/size[1]
            neutral = np.linalg.norm(angles,axis=1).argmin()
            # The same apparent wrist can belong to the other actor. Stop
            # pulling at it once the residual exceeds the forearm span.
            weight = np.array([1.,2.5])[valid]
            loss += 1800.*np.sum(np.minimum(residual,.19)*weight,axis=1)
            loss += 5.0e5*np.sum(np.maximum(residual-residual[neutral]-.002,0.)**2*weight,axis=1)
        losses.append(loss)
    yaw, lift, roll = (_arm_angles(losses, angles, fps)*weight_blend[:,None]).T
    return _rotation(up,yaw)@_rotation(pitch,lift)@_rotation(twist,roll)


def _arm(sample, template, pair, side, active, fps, repeats, size, protected=()):
    joints = sample['points'][:,pair]
    shoulder = joints[:,0,side]
    tracked = (joints[:,:,2:6],sample['src'][:,pair],sample['projection'],size)
    distance = np.min(np.abs(np.arange(len(joints))[:,None]-active),axis=1)
    weight = 1.-np.clip((distance-.12*fps)/(.34*fps),0.,1.)
    weight = weight**2*(3.-2.*weight)
    if len(protected):
        distance = np.min(np.abs(np.arange(len(joints))[:,None]-protected),axis=1)
        ramp = np.clip((distance-1.)/(.24*fps),0.,1.)
        weight *= ramp*ramp*(3.-2.*ramp)
    turn = _sweep(sample['meshes'][:,pair], shoulder, side, sample['camera'],
                  template, fps, tracked, weight)
    for i in sorted(repeats):
        turn[i] = turn[i-1]
    mask = np.isin(template['weights'].argmax(1),[16+side,18+side])
    mesh = sample['meshes'][:,pair[0]]
    mesh[:,mask] = np.einsum('tij,tkj->tki',turn,mesh[:,mask]-shoulder[:,None])+shoulder[:,None]
    return turn


def _clock(length, repeats):
    steps = np.ones(length, int)
    for i in repeats:
        if type(i) is not int or not 0 < i < length:
            raise ValueError('Invalid exposure')
        steps[i] = 0
    return steps.cumsum()-1


def _corridors(neighbour, anchor, template):
    """Six box axes give conservative candidate gaps, never final acceptance."""
    x, r, h = gap._bounds(neighbour, template)
    y, b, l = gap._bounds(anchor, template)
    dots = np.abs(r[:, :, None] @ b[:, None].swapaxes(-2, -1))
    axes = np.concatenate([np.broadcast_to(r[:, :, None], dots.shape),
                           np.broadcast_to(b[:, None], dots.shape)], axis=-2)
    margin = np.concatenate([h[None, :, None]+np.einsum('tijab,jb->tija', dots, l),
                             l[None, None]+np.einsum('tijab,ia->tijb', dots, h)], axis=-1)
    base = np.einsum('tijac,tijc->tija', axes, x[:, :, None]-y[:, None])
    normal = axes[..., :2]
    relevant = (np.abs(base)-margin-.60*np.linalg.norm(normal, axis=-1)<.025).all(-1)
    for i, mask in enumerate(relevant):
        yield normal[i, mask].reshape(-1, 2), base[i, mask].ravel(), margin[i, mask].ravel()


def _trajectory(losses, grid):
    # On each unique exposure, move at most one grid cell in each direction.
    n, m = grid.shape[:2]
    total = np.zeros((n,m))
    history = []
    for loss in losses:
        padded = np.pad(total, 1, constant_values=np.inf)
        options = np.stack([padded[i:i+n,j:j+m]+2.8*((i-1)**2+(j-1)**2)
                            for i in range(3) for j in range(3)])
        total = options.min(0)+loss.reshape(n,m)
        history.append(options.argmin(0))
    if not np.isfinite(total).any():
        raise ValueError('No continuous clearance')
    i,j = np.unravel_index(total.argmin(), total.shape)
    path = []
    for row in reversed(history):
        path.append(grid[i,j])
        step = int(row[i,j])
        i += step//3-1
        j += step%3-1
    return np.array(path[::-1])


def _route(sample, anchor, moving, template, fps, size, clock, order):
    """A moving background neighbour may skirt a stationary pair on the floor."""
    visible = sample['visible'][:,moving]
    times = np.flatnonzero(visible)
    if not len(times) or np.any(np.diff(times)!=1):
        raise ValueError('Split evidence')
    elapsed = clock[times]-clock[times[0]]
    if elapsed[-1] < fps or np.any(np.diff(order[order!=0])):
        raise ValueError('Ambiguous handoff')
    roots = sample['roots'][times,moving,:2]
    spread = np.ptp(np.quantile(roots,[.05,.95],axis=0),axis=0)
    if np.linalg.norm(spread) < .40:
        raise ValueError('No independent neighbour motion')
    camera = sample['camera'][times]
    direction = camera[0,:2,0]
    direction = direction/np.linalg.norm(direction)
    basis = np.array([direction,[-direction[1],direction[0]]])
    step = min(.032, .68/fps)
    x = np.arange(-int(.21/step),int(.21/step)+1)*step
    y = np.arange(-int(.60/step),int(.60/step)+1)*step
    grid = np.stack(np.meshgrid(x,y),axis=-1)@basis
    candidates = grid.reshape(-1,2)
    lengths = np.linalg.norm(candidates,axis=1)
    original = lengths.argmin()
    points = sample['points'][times,moving]
    observed = sample['src'][times,moving,5:17]
    valid = ((observed[:,:,2]>.55) & (observed[:,:,:2]>=0.).all(2)
             & (observed[:,:,:2]<size).all(2))
    if (valid.sum(1)>=3).mean() < .55:
        raise ValueError('Sparse neighbour evidence')
    shells = _corridors(sample['meshes'][times,moving],sample['meshes'][times,anchor],template)
    errors = np.zeros((elapsed[-1]+1,len(candidates)))
    anchor_roots = sample['roots'][times,anchor,:2]
    for i,(normal,baseline,margin) in enumerate(shells):
        view = (anchor_roots[i]+roots[i])*.5-camera[i,:2,3]
        view /= max(np.linalg.norm(view),1.e-6)
        delta = (roots[i]-anchor_roots[i])@view
        depth = candidates@view+delta
        projection = sample['projection'][times[i]]
        raw = points[i]@projection[:,:3].T + projection[:,3]
        pix = raw[None]+(candidates@projection[:,:2].T)[:,None]
        if np.any(pix[original,:,2] <= .01):
            raise ValueError('Behind the camera')
        image = pix[:,:,:2]/np.maximum(.01,pix[:,:,2:])
        unit = float(size[1])/64.
        drift = np.linalg.norm(image-image[original],axis=2)/unit
        cost = np.mean(drift**2,axis=1)+.55*np.maximum(drift.max(1)-1.5,0.)**2*16.
        if valid[i].any():
            residual = (image[:,valid[i]]-observed[i,valid[i],:2])/unit
            cost += .75*np.mean(np.sum(residual**2,axis=2),axis=1)
        cost += (lengths/.25)**2+24.*np.maximum(-depth*np.sign(delta),0.)**2
        # If two reliably visible elbows are separate in the source, avoid
        # covering the planted arm with a nearer visitor in the camera.
        side = int((roots[i]-anchor_roots[i])@direction<0.)
        arm = 2+side
        other = 3-side
        observed_anchor = sample['src'][times[i],anchor,5+arm]
        if observed_anchor[2]>.65 and observed[i,other,2]>.65:
            sign = 1. if side==0 else -1.
            space = sign*(observed[i,other,0]-observed_anchor[0])
            if space>.5*unit:
                joint = sample['points'][times[i],anchor,arm]@projection[:,:3].T+projection[:,3]
                gap_x = sign*(image[:,other,0]-joint[0]/max(.01,joint[2]))
                shrink = np.maximum(0.,np.minimum(space,2.*unit)-gap_x)/unit
                cost += 1.8*shrink**2*(depth<0.)
        if len(normal):
            distance = np.abs(candidates@normal.T + baseline)-margin
            clearance = distance.reshape(len(candidates),-1,6).max(-1).min(-1)
            cost += 5.e5*np.minimum(clearance-.027,0.)**2
        cost[(lengths>.60)|(order[times[i]]*depth<-.001)] = np.inf
        errors[elapsed[i]] += cost
    path = _trajectory(errors,grid)
    path = _filter(path,max(2,round(.13*fps)))
    result = np.zeros((clock[-1]+1,2))
    result[clock[times[0]]:clock[times[-1]]+1] = path
    # Ease to zero off screen without making a neighbouring actor spend the
    # same travel budget twice. The common speed bound runs after this step.
    pad = max(2,round(.8*fps))
    for edge,sign in ((clock[times[0]],-1),(clock[times[-1]],1)):
        for j in range(1,pad):
            if 0 <= edge+sign*j < len(result):
                scale = 1.-j/pad
                result[edge+sign*j] = result[edge]*scale*scale*(3.-2.*scale)
    return result


def _order(rows,anchor,moving,first,count):
    order = np.zeros(count)
    for row in rows:
        if row.get('kind')!='pair' or set(row['objects'])!={anchor,moving}:
            continue
        vote = row.get('source_front',0.)
        if abs(vote)>.15:
            order[row['frame']-first] = np.sign(vote)*(1 if row['objects'][0]==anchor else -1)
    return order


def _preserves_depth(sample,anchor,moving,order,shift):
    visible = sample['visible'][:,moving]
    a,b = (sample['roots'][visible,k,:2] for k in (anchor,moving))
    axis = (a+b)*.5-sample['camera'][visible,:2,3]
    axis /= np.maximum(1.e-7,np.linalg.norm(axis,axis=1,keepdims=True))
    original = ((b-a)*axis).sum(1)
    revised = ((b-a+shift[visible])*axis).sum(1)
    def changes(depth):
        return np.count_nonzero(np.diff(np.sign(depth[np.abs(depth)>.08])))
    return bool(np.isfinite(revised).all() and np.all(order[visible]*revised>=0.)
                and changes(revised)<=changes(original))


def _solve(sample,names,component,rows,first,template,repeats,fps,size):
    actor,peer,side,leaves = component
    count = len(sample['visible'])
    clock = _clock(count,repeats)
    if not all(np.isfinite(v).all() for v in sample.values()):
        return
    if not all(_stationary(sample,i) for i in (0,1)):
        return
    active = np.array([r['frame']-first for r in rows if r['kind']=='pair'
                       and set(r['objects'])=={actor,peer}])
    if np.unique(clock[active]).size<.35*fps:
        return
    observed = sample['src'][active,0][:,[7+side,9+side]]
    valid = ((observed[:,:,2]>.55) & (observed[:,:,:2]>=0.).all(2)
             & (observed[:,:,:2]<size).all(2))
    if valid.mean(0).min()<.20 or valid.sum(0).min()<4:
        return
    turn = _arm(sample,template,[0,1],side,active,fps,repeats,size)
    extra = {}
    for steady,moving in leaves:
        if steady!=actor or not sample['visible'][:,names.index(moving)].all():
            continue
        conflict = np.array([r['frame']-first for r in rows if r.get('kind')=='pair'
                             and set(r['objects'])=={steady,moving} and
                             (actor,('left','right')[1-side]) in map(tuple,r.get('crossing_arms',()))])
        if len(conflict)<fps:
            continue
        evidence = sample['src'][conflict,0][:,[8-side,10-side],2]
        if (evidence>.55).mean(0).min()<.8:
            continue
        penetrations = {r['frame']-first for r in rows if r.get('kind')=='self'
                        and r['objects'][0]==actor and r.get('side')==('left','right')[1-side]}
        if len(penetrations)<len(clock)*.55:
            continue
        protect = np.array(sorted(set(range(len(clock)))-penetrations),int)
        extra[1-side] = _arm(sample,template,[0,names.index(moving)],1-side,conflict,fps,repeats,size,protect)
    paths = np.zeros((len(names),clock[-1]+1,2))
    guards = []
    for static,other in leaves:
        i,j = names.index(static),names.index(other)
        order = _order(rows,static,other,first,count)
        guards.append((i,j,order))
        paths[j] = _route(sample,i,j,template,fps,size,clock,order)
    # Both the independent motions and their relative travel obey the same
    # native cap. Repeated exposures share one displacement.
    shifts = bound_corrections(np.zeros_like(paths),paths,fps)[:,clock]
    for i,j,order in guards:
        if not _preserves_depth(sample,i,j,order,shifts[j]):
            return
    return turn,shifts,extra


def _keys(scene,rig,side,first,turn):
    from .previs_sole_guard import _local_quaternions
    bone = rig.pose.bones.get(('left','right')[side]+'_upper_arm')
    if not bone or not bone.parent or bone.constraints or bone.rotation_mode!='QUATERNION':
        return {}
    values = {}
    for i in np.flatnonzero(np.linalg.norm(turn-np.eye(3),axis=(1,2))>1.e-6):
        frame = int(first+i)
        scene.frame_set(frame)
        value = next(_local_quaternions(rig,[bone],[turn[i]]))
        values[frame] = tuple(bone.rotation_quaternion),tuple(value)
    return {bone.name:values} if values else {}


def _cleared(report,names):
    return not any(r['kind']=='pair' and names.intersection(r['objects'])
                   for r in report['contacts'])


def _commit(context,cast,data,cut,before,members,arms,shifts):
    from . import previs_finish_collision as finish
    from .previs_pose_constraints import _restore, _save_curve_samples

    scene = context.scene
    first,last = before[cut]['first'],before[cut]['last']
    frames = set(range(first,last+1))
    names = {rig.name for _,rig,_,_ in members}
    windows = {(cut,n):frames for n in names}
    evidence = finish._source_errors(scene,members,windows,data)
    if {key[0] for key in evidence}!=names:
        return before,None
    entry = dict(shot=cut,objects=sorted(names),method='stationary_spectators')
    restore = []
    accepted = False
    try:
        for i,(_,rig,_,_) in enumerate(members):
            samples = arms.get(rig,{})
            if not samples and not np.any(shifts[i]):
                continue
            initial = rig.delta_location.copy()
            restore.append((rig,initial,_save_curve_samples(rig,samples)))
            if np.any(shifts[i]):
                finish._position_keys(scene,rig,first,shifts[i])
        checked = finish._source_errors(scene,members,windows,data)
        if not finish._projection_passes(evidence,checked,data['height'],data['fps']):
            return before,dict(entry,rollback='source_projection_degraded')
        # Recheck everyone, including other groups and hidden intervals.
        after = finish.scan(context,cast,data,frames_by_shot={cut:frames})
        if not _cleared(after[cut],names) or not finish._accept(before,after,{cut:frames}):
            return before,dict(entry,rollback='contacts_unchanged_or_new')
        result = finish._replace_checked(before,after,{cut:frames})
        entry['observations'] = len(evidence)
        entry['peak_m'] = float(np.linalg.norm(shifts,axis=-1).max())
        accepted = True
        return result,entry
    finally:
        if not accepted:
            for rig,initial,saved in reversed(restore):
                _restore(rig,*saved)
                rig.delta_location = initial


def attempt(context,cast,data,cut,before,owned,locks):
    """Try a verified isolated crowd repair, returning the original scan on failure."""
    from . import previs_finish_collision as finish

    report = before[cut]
    rows = report['contacts']
    fps = float(data['fps'])
    count = report['last']-report['first']+1
    if (data.get('block_model')!='REFERENCE' or not 15.<=fps<=60. or
            not 3*fps<=count<=900 or report.get('unmeasured')):
        return before,None
    pair_names = {n for row in rows if row.get('kind')=='pair' for n in row['objects']}
    if not pair_names:
        return before,None
    size = np.array([data['width'],data['height']])
    members,standing = {},{}
    saved = context.scene.frame_current,context.scene.frame_subframe
    try:
        for cam,rig,shot,actor in cast:
            if (str(shot['id'])!=cut or rig.name not in pair_names or
                    owned.get(rig.name) or locks.get(rig.name) or
                    not _background(shot,actor) or not finish._editable(rig) or
                    not rig.animation_data or not rig.animation_data.action_slot or
                    any(rig.get(k) for k in ('octap_walk_support','octap_continuity_subject',
                                             'octap_previs_actor_segments','octap_custom_character'))):
                continue
            pts = previs_source_joints.observations(shot,actor,size,fps)
            if pts is None or pts.shape!=(count,17,3):
                continue
            members[rig.name] = cam,rig,shot,actor
            standing[rig.name] = _standing_sides(pts,size,fps)
        component = _component(rows,set(members),standing,fps)
        if not component:
            return before,None
        who,peer,side,leaves = component
        names = [who,peer]+[other for _,other in leaves]
        group = [members[n] for n in names]
        if len({camera.name for camera,_,_,_ in group})!=1:
            return before,None
        sample = _samples(context,group,data,report['first'],report['last'])
        template = gap._resources(Path(gap.__file__).parent)[1]
        repeats = group[0][2].get('repeated_exposures',())
        result = _solve(sample,names,component,rows,report['first'],template,repeats,fps,size)
        if result is None:
            return before,None
        turn,shifts,extra = result
        rig = members[who][1]
        keys = _keys(context.scene,rig,side,report['first'],turn)
        for other,rotations in extra.items():
            keys.update(_keys(context.scene,rig,other,report['first'],rotations))
        if not keys:
            return before,None
        from . import previs_observer_clearance
        trial = previs_observer_clearance.smoothed(
            context,cut,report['first'],sample,names,leaves,rows,template,repeats,fps,size,shifts)
        if trial is not None:
            checked,entry = _commit(context,cast,data,cut,before,group,{rig:keys},trial)
            if entry and not entry.get('rollback'):
                entry['smoothed_neighbour'] = True
                return checked,entry
        return _commit(context,cast,data,cut,before,group,{rig:keys},shifts)
    except (KeyError,ValueError,OSError,IndexError,StopIteration,np.linalg.LinAlgError):
        return before,None
    finally:
        context.scene.frame_set(saved[0],subframe=saved[1])
