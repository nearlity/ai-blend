"""Optional clearance for a short, non-interacting background appearance."""
from pathlib import Path
import numpy as np

from . import previs_stationary_clearance as st
from .previs_exchange_clearance import _rotation, _clearance
from .previs_sole_guard import _ground_object


def _background(shot, actor, *, edit):
    if edit and not st._background(shot, actor):
        return False
    who = str(actor['id'])
    if any(who in map(str, row.get('members', ())) for row in shot.get('contact_groups', ())):
        return False
    if any(str(row.get('actor')) == who for row in shot.get('held_props', ())):
        return False
    roles = [row for row in (shot.get('stage_roles') or {}).get('actors', ())
             if str(row.get('actor')) == who]
    return (bool(roles) and all(row.get('role') == 'background' for row in roles)
            and not any(actor.get(key) for key in ('continuity_subject', 'seat_event', 'support',
                                                    'hand_supports', 'manual', 'inferred_partner_range')))


def _find(cast, report, cut, owned, locks, fps):
    from . import previs_finish_collision as finish
    members = {rig.name: (cam,rig,shot,actor) for cam,rig,shot,actor in cast if str(shot['id']) == cut}
    edges = {}
    for row in report['contacts']:
        if row['kind'] == 'pair':
            edges.setdefault(tuple(row['objects']), []).append(row)
    picks = []
    for names, rows in edges.items():
        if not .7*fps <= len(rows) <= 3*fps or any(r.get('contact') for r in rows):
            continue
        if any(name not in members or owned.get(name) or locks.get(name) for name in names):
            continue
        front = np.asarray([r.get('source_front', 0.) for r in rows])
        if not np.isfinite(front).all() or np.min(np.abs(front)) < .2 or np.any(front * front[0] <= 0.):
            continue
        back, peer = names[::-1] if front[0] > 0. else names
        if any(back in pair and pair != names for pair in edges):
            continue
        if any(back in row['objects'] and row['kind'] not in ('pair','self') for row in report['contacts']):
            continue
        cam, rig, sh, actor = members[back]
        if (cam != members[peer][0] or not finish._editable(rig)
                or rig.get('octap_continuity_subject') or rig.get('octap_previs_actor_segments')
                or rig.get('octap_block_preset') != 'REFERENCE' or rig.get('octap_walk_support')
                or not rig.animation_data or not rig.animation_data.action_slot
                or not _background(sh, actor, edit=True)
                or not _background(*members[peer][2:], edit=False)):
            continue
        frames = sorted(set(row['frame'] for row in rows))
        if frames[-1] - frames[0] + 1 != len(frames):
            continue
        self_hits = {(r['frame'],r.get('side')) for r in report['contacts']
                     if r['kind']=='self' and r['objects'][0]==back}
        if all((f,side) in self_hits for side in ('left','right') for f in frames):
            picks.append(([members[back],members[peer]], frames))
    return picks[0] if len(picks) == 1 else None


def _floor(context, cut, mesh, times, first, offset):
    from mathutils import Vector
    tile = _ground_object(context.scene,cut)
    if tile is None or tile.parent or tile.constraints or tile.modifiers:
        return False
    errors = []
    origin = None
    for tick in times:
        context.scene.frame_set(int(first+tick))
        block = mesh[tick]
        ground = tile.evaluated_get(context.evaluated_depsgraph_get())
        if ground.hide_render:
            return False
        mat = ground.matrix_world
        if origin is None:
            origin = np.array(mat)
        if np.max(np.abs(origin-np.array(mat))) > 1.e-6:
            return False
        inverse = mat.inverted()
        level = max((mat@v.co).z for v in ground.data.vertices)
        p = block[np.argmin(block[:,2])]
        for delta in (np.zeros(2),offset):
            hit, loc, normal, _ = ground.ray_cast(inverse@Vector((*tuple(p[:2]+delta),level+1.)),
                                                 inverse.to_3x3()@Vector((0,0,-1)))
            if not hit or (mat.to_3x3()@normal).normalized().z < .999:
                return False
            if abs((mat@loc).z-level) > .0005:
                return False
        errors.append(p[2]-level)
    return (min(errors) > -.008 and max(errors)<.055
            and np.percentile(np.abs(errors),90) < .018)


def _move(sample, times, rig, peer, cut, applied):
    camera = sample['camera'][times]
    root = sample['roots'][times,0,:2]
    if np.linalg.norm(np.ptp(camera[:,:3,3],axis=0)) > .015:
        return
    if np.linalg.norm(np.ptp(root,axis=0)) > .4:
        return
    ray = np.median(root-camera[:,:2,3],axis=0)
    if np.linalg.norm(ray) < 1.:
        return
    ray /= np.linalg.norm(ray)
    # Preserve the existing 0.6 m cumulative and pairwise displacement budget.
    previous = applied.get((cut,rig))
    if previous is None:
        return
    current = previous[times]
    if np.ptp(current,axis=0).max() > .015 or (current@ray).min() < .03:
        return
    zero = np.zeros_like(current)
    for amount in np.arange(.33,.18,-.005):
        candidate = current+amount*ray
        if all(np.max(np.linalg.norm(candidate-other,axis=1))<.599
               for other in (zero, applied.get((cut,peer),np.zeros_like(previous))[times])):
            return amount*ray


def _arm(mesh, peer, template, points, side, shift, projection, src, size):
    labels = np.unique(template['weights'].argmax(1))
    c,r,e = st.gap._bounds(mesh,template)
    z,p,h = st.gap._bounds(peer,template)
    arm = np.searchsorted(labels,[16+side,18+side])
    trunk = np.searchsorted(labels,[0,1,2,4,5,15])
    # One fixed world turn throughout this isolated appearance. No frame-wise IK.
    grid = np.meshgrid(np.arange(-12,25,4),np.arange(-28,29,4),np.arange(-24,25,6))
    angles = np.stack(grid,-1).reshape(-1,3)
    angles = angles[np.linalg.norm(angles,axis=1) <= 30]
    parts = [_rotation(np.broadcast_to(np.eye(3)[k],angles.shape),
                       np.deg2rad(angles[:,k])) for k in range(3)]
    turns = parts[2] @ parts[1] @ parts[0]
    loss = (np.linalg.norm(angles,axis=1)/22)**2
    neutral = int(loss.argmin())
    for i in range(len(c)):
        pivot = points[i,side]
        centers = (c[i,arm]-pivot)@turns.transpose(0,2,1)+pivot
        axes = r[i,arm]@turns[:,None].transpose(0,1,3,2)
        gap = _clearance(centers+shift,axes,e[arm],z[i],p[i],h)
        own = _clearance(centers,axes,e[arm],c[i,trunk],r[i,trunk],e[trunk])
        own[:,0,0] = 1.  # Shoulder seam.
        depth = own.min((1,2))
        loss[(gap.min((1,2)) < .004) | (depth < min(0.,depth[neutral])-.0005)] = np.inf
        if not np.isfinite(loss).any():
            return
        loss += 8.*np.minimum(0.,depth-.003)**2
        joints = points[i,[side+2,side+4]]
        world = (joints-pivot)@turns.transpose(0,2,1)+pivot+shift
        pix = world@projection[i,:,:3].T+projection[i,:,3]
        if np.min(pix[:,:,2]) <= .01:
            return
        image = pix[:,:,:2]/pix[:,:,2:]
        obs = src[i,[7+side,9+side]]
        valid = ((obs[:,2]>=.65) & (obs[:,:2]>=0.).all(1) & (obs[:,:2]<size).all(1))
        if valid.any():
            loss += np.linalg.norm(image[:,valid]-obs[valid,:2],axis=2).sum(1)/(1.7*size[1])
    return turns[loss.argmin()]


def _commit(context,cast,data,cut,before,member,keys,changes,frames,sample):
    from . import previs_finish_collision as finish
    scene = context.scene
    _,rig,_,_ = member
    first = before[cut]['first']
    affected = {cut:set(frames)}
    windows = {(cut,rig.name):set(frames)}
    evidence = finish._source_errors(scene,[member],windows,data)
    if not evidence:
        return before,None
    original = rig.delta_location.copy()
    from .previs_pose_constraints import _save_curve_samples, _restore
    saved = _save_curve_samples(rig,keys)
    success = False
    entry = dict(shot=cut,method='cropped_spectator',objects=[rig.name],first=frames[0],
                 last=frames[-1],shift_m=changes[frames[0]-first].tolist(),observations=len(evidence))
    try:
        finish._position_keys(scene,rig,first,changes)
        checked = finish._source_errors(scene,[member],windows,data)
        if not finish._projection_passes(evidence,checked,data['height'],data['fps']):
            return before,dict(entry,rollback='source_projection_degraded')
        ticks = np.asarray(frames)-first
        if not _preserve_body(context,member,sample['src'][ticks,0],sample['points'][ticks,0],
                              sample['projection'][ticks],ticks,first,np.array([data['width'],data['height']])):
            return before,dict(entry,rollback='limb_projection_degraded')
        after = finish.scan(context,cast,data,frames_by_shot=affected)
        if not st._cleared(after[cut],{rig.name}) or not finish._accept(before,after,affected):
            return before,dict(entry,rollback='contacts_unchanged_or_new')
        result = finish._replace_checked(before,after,affected)
        success = True
        return result,entry
    finally:
        if not success:
            _restore(rig,*saved)
            rig.delta_location = original


def attempt(context,cast,data,cut,before,owned,locks,applied):
    report = before[cut]
    first,last = report['first'],report['last']
    fps = float(data['fps'])
    if (data.get('block_model')!='REFERENCE' or not 15<=fps<=60 or
            not 3*fps<=last-first+1<=900 or report.get('unmeasured')):
        return before,None
    scene = context.scene
    saved = scene.frame_current,scene.frame_subframe
    try:
        pick = _find(cast,report,cut,owned,locks,fps)
        if not pick:
            return before,None
        group,frames = pick
        rig,peer = group[0][1],group[1][1]
        sample = st._samples(context,group,data,first,last)
        times = np.array(frames)-first
        if (not np.array_equal(np.flatnonzero(sample['visible'][:,0]),times) or
                not sample['visible'][times,1].all() or
                not all(np.isfinite(a[times]).all() for a in sample.values())):
            return before,None
        move = _move(sample,times,rig,peer,cut,applied)
        if move is None or not _floor(context,cut,sample['meshes'][:,0],times,first,move):
            return before,None
        # The back rig is visible in this single run only. Check the
        # cumulative budget against every simultaneously visible cast shift.
        for tick in times:
            scene.frame_set(first+int(tick))
            moved = applied[cut,rig][tick]+move
            for (shot_id,other),prior in applied.items():
                if (shot_id==cut and other!=rig and not other.hide_render and other.visible_get()
                        and np.linalg.norm(moved-prior[tick])>.6):
                    return before,None
        src = sample['src'][times,0]
        size = np.array([data['width'],data['height']])
        seen = ((src[:,:,2]>=.65) & (src[:,:,:2]>=0).all(2) & (src[:,:,:2]<size).all(2))
        if (seen[:,15:17].any(1).mean()<.6 or seen[:,5:7].any(1).mean()<.3 or
                seen[:,9:11].any(1).mean()>.15):
            return before,None
        template = st.gap._resources(Path(st.gap.__file__).parent)[1]
        shifts = np.zeros((last-first+1,2))
        shifts[times] = move
        keys = {}
        for side in (0,1):
            candidate = _arm(sample['meshes'][times,0],sample['meshes'][times,1],template,
                             sample['points'][times,0],side,np.r_[move,0.],sample['projection'][times],src,size)
            if candidate is None:
                return before,None
            turns = np.tile(np.eye(3),(len(shifts),1,1))
            turns[times] = candidate
            keys.update(st._keys(scene,rig,side,first,turns))
        if not keys:
            return before,None
        return _commit(context,cast,data,cut,before,group[0],keys,shifts,frames,sample)
    except (KeyError,ValueError,TypeError,OSError,IndexError,StopIteration,np.linalg.LinAlgError):
        return before,None
    finally:
        scene.frame_set(saved[0],subframe=saved[1])


def _supports(route, clock, shells, target):
    # Keep one separating half-space for each pair of oriented boxes.
    times, planes, bias = [], [], []
    for frame,(axes,base,extent) in enumerate(shells):
        if not len(base):
            continue
        tick = clock[frame]
        current = (np.abs(base)-extent).reshape(-1,6)
        projection = axes*np.sign(base[:,None])
        length = np.linalg.norm(projection,axis=1)
        desired = current+(projection@(target[tick]-route[tick])).reshape(-1,6)
        rank = np.where(current>=.004,np.minimum(desired,.006)+.02*current,current-2.)
        choice = 6*np.arange(len(current))+rank.argmax(1)
        slack = current.ravel()[choice]
        usable = (length[choice]>1.e-7)&(slack<.75*length[choice]+.01)
        if not usable.any():
            continue
        n = projection[choice][usable]/length[choice][usable,None]
        times.extend([tick]*len(n))
        planes.extend(n)
        bias.extend(n@route[tick]-np.maximum(0.,slack[usable]-.004)/length[choice][usable])
    return np.asarray(times,int),np.asarray(planes),np.asarray(bias)


def _velocity_residual(velocity, kernel):
    # Symmetric Gaussian differences with no extrapolated movement at the ends.
    residual = np.zeros_like(velocity)
    for i,weight in enumerate(kernel,1):
        difference = weight*(velocity[i:]-velocity[:-i])
        residual[i:] += difference
        residual[:-i] -= difference
    return residual


def _relax(route,clock,shells,fps,ray,roots,*,paired=False):
    from .previs_exchange_clearance import _filter

    goal = _filter(route,max(2,round(.9*fps)))
    time,n,b = _supports(route,clock,shells,goal)
    if not len(time) or np.linalg.norm(ray,axis=1).min()<.1:
        return route

    def restrict(y):
        for _ in range(8):
            gap = b-np.einsum('ij,ij->i',n,y[time])
            selected = np.flatnonzero(gap>1.e-6)
            if not len(selected):
                break
            order = selected[gap[selected].argsort()[::-1]]
            # At a given tick apply only the most violated plane.
            most = order[np.unique(time[order],return_index=True)[1]]
            y[time[most]] += gap[most,None]*n[most]
        return y*np.minimum(1.,.5999/np.maximum(1.e-6,np.linalg.norm(y,axis=1)))[:,None]

    side = np.column_stack((ray[:,1],-ray[:,0]))
    side /= np.linalg.norm(side,axis=1,keepdims=True)
    if paired:
        sigma = .08*fps
        weights = np.exp(-.5*(np.arange(1,1+int(np.ceil(3*sigma)))/sigma)**2)
        kernel = weights/(1.+2.*weights.sum())
    previous = x = route
    for i in range(520):
        z = x+min(.97,i/(i+3.))*(x-previous)
        # Bound lateral drift and velocity on unique exposures. Penalise
        # acceleration on the full clock without breaking exposure holds.
        g = (z-route)/(2.*fps)**2
        target = route/3. if paired else .5*route
        g += side*(side*(z-target)).sum(1,keepdims=True)*.0025
        velocity = np.diff(z,axis=0)
        g[:-1] -= velocity
        g[1:] += velocity
        h = np.zeros_like(roots)
        if paired:
            # Dampen rapid changes in world velocity on the complete clock.
            # Shared exposure offsets stay coupled through the scatter below.
            speed = np.diff(z[clock]+roots,axis=0)
            residual = _velocity_residual(speed,kernel)
            gradient = _velocity_residual(residual,kernel)
            h[:-1] -= gradient
            h[1:] += gradient
        else:
            accel = .25*np.diff(z[clock]+roots,n=2,axis=0)
            h[:-2] += accel
            h[1:-1] -= 2*accel
            h[2:] += accel
        np.add.at(g,clock,h)
        trial = restrict(z-g/8.05)
        previous,x = x,trial
        if np.max(np.abs(x-previous))<1.e-7:
            break
    if (not np.isfinite(x).all() or np.max(np.linalg.norm(np.diff(x,axis=0),axis=1))*fps>.98 or
            np.any(np.einsum('ij,ij->i',n,x[time]) < b-1.e-5)):
        return route
    return x


def ease(sample,anchor,moving,template,clock,fps,size,route,*,paired=False):
    """Try only an edge with full visibility, sparse feet and measured shoulder data."""
    from .previs_stationary_clearance import _corridors
    from .previs_assembly_motion import jitter,source_rapid

    if (not sample['visible'][:,[anchor,moving]].all() or len(route)<3*fps or
            np.max(np.linalg.norm(route,axis=1))<.15):
        return route
    source = sample['src'][:,moving]
    seen = ((source[:,:,2]>=.65) & (source[:,:,:2]>=0).all(2) & (source[:,:,:2]<size).all(2))
    if seen[:,15:17].any(1).mean()>.12 or seen[:,5:7].any(1).mean()<.6:
        return route
    firsts = np.r_[0,np.flatnonzero(np.diff(clock))+1]
    delta = route[clock]
    trial_mesh = sample['meshes'][:,moving]+np.pad(delta,((0,0),(0,1)))[:,None]
    roots = sample['roots'][:,moving]
    ray = roots[firsts,:2]+route-sample['camera'][firsts,:2,3]
    shells = _corridors(trial_mesh,sample['meshes'][:,anchor],template)
    result = _relax(route,clock,shells,fps,ray,roots[:,:2],paired=paired)
    if result is route:
        return route
    ticks = np.arange(len(roots))
    rapid = source_rapid(ticks,source,size,fps)[:,:1]
    identity = np.broadcast_to(np.eye(3),(len(roots),1,3,3))

    def cost(path):
        return jitter(identity,roots+np.pad(path[clock],((0,0),(0,1))),ticks,rapid)[1]

    return result if cost(result)<.9*cost(route) else route


def _preserve_body(context,member,source,points,projection,times,first,size):
    """Check all measured limbs, including the feet, against the same pixels."""
    rig = member[1]
    projected = []
    for frame in times:
        context.scene.frame_set(first+int(frame))
        projected.append([rig.matrix_world@rig.pose.bones[side+'_'+part].head
                          for part in ('upper_arm','forearm','hand','thigh','shin','foot')
                          for side in ('left','right')])
    def project(values):
        uvw = np.asarray(values)@projection[:,:,:3].transpose(0,2,1)+projection[:,None,:,3]
        if np.min(uvw[:,:,2]) <= .01:
            raise ValueError('Behind camera')
        return uvw[:,:,:2]/uvw[:,:,2:]
    measured = source[:,5:17]
    seen = ((measured[:,:,2]>=.65) & (measured[:,:,:2]>=0.).all(2)
            & (measured[:,:,:2]<size).all(2))
    if not seen.any():
        return False
    old,new = project(points),project(projected)
    delta = np.linalg.norm(new-old,axis=2)
    error = np.linalg.norm(new-measured[:,:,:2],axis=2)[seen]
    original = np.linalg.norm(old-measured[:,:,:2],axis=2)[seen]
    return (np.isfinite(error).all() and delta[seen].max()<=.04*size[1]
            and np.all(np.percentile(error,[50,95])<=np.percentile(original,[50,95])+.01*size[1]))


def _single_path(visible,names,leaves,shifts):
    if len(leaves)==1:
        anchor,moving = (names.index(name) for name in leaves[0])
        if not any(np.any(v) for i,v in enumerate(shifts) if i!=moving):
            return anchor,moving
    if len(leaves)!=2 or len(names)!=4 or len({n for edge in leaves for n in edge})!=4:
        return
    # Both neighbours were solved together. Change only one full-length
    # trajectory and retain the clipped visitor's entry/exit offsets exactly.
    if not visible[:,:2].all() or np.any(shifts[:2]):
        return
    full = []
    for a,b in leaves:
        anchor,moving = names.index(a),names.index(b)
        if anchor>=2 or moving<2 or not visible[:,moving].any():
            return
        if visible[:,moving].all():
            full.append((anchor,moving))
    if len(full)==1:
        return full[0]


def _bounded(paths,fps):
    if not np.isfinite(paths).all():
        return False
    # Include a stationary origin, matching bound_corrections. Never rescale
    # another member's trajectory to make this proposal pass.
    for i,values in enumerate(paths):
        for other in [0.,*paths[:i]]:
            delta = values-other
            if (np.max(np.linalg.norm(delta,axis=1))>.6+1.e-10 or
                    np.max(np.linalg.norm(np.diff(delta,axis=0),axis=1))>1./fps+1.e-10):
                return False
    return True


def smoothed(context,cut,first,sample,names,leaves,rows,template,repeats,fps,size,shifts):
    """Try one verified neighbour path, retaining the original on uncertainty."""
    try:
        pair = _single_path(sample['visible'],names,leaves,shifts)
        if pair is None:
            return
        anchor,moving = pair
        paired = len(leaves)==2
        clock = st._clock(len(shifts[moving]),repeats)
        starts = np.r_[0,np.flatnonzero(np.diff(clock))+1]
        previous = shifts[moving,starts]
        if np.max(abs(previous[clock]-shifts[moving]))>1.e-7:
            return
        route = ease(sample,anchor,moving,template,clock,fps,size,previous,paired=paired)
        if route is previous:
            return
        trial = route[clock]
        order = st._order(rows,names[anchor],names[moving],first,len(clock))
        if not st._preserves_depth(sample,anchor,moving,order,trial):
            return
        mesh = sample['meshes'][:,moving]+np.pad(trial,((0,0),(0,1)))[:,None]
        if not _floor(context,cut,mesh,np.arange(len(clock)),first,np.zeros(2)):
            return
        new = shifts.copy()
        new[moving] = trial
        if paired and (np.max(abs(new[:,starts][:,clock]-new))>1.e-7
                       or not _bounded(new[:,starts],fps)):
            return
        return new
    except (KeyError,ValueError,TypeError,IndexError,np.linalg.LinAlgError):
        return
