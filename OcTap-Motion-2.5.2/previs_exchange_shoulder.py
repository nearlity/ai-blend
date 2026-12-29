"""Fit a tracked shoulder hold after the foreground exchange has been resolved.

Only the inferred performer's contact-side clavicle, upper arm and forearm
are editable. Never move a root, extend a bone or alter the other grip.
"""
from pathlib import Path

import numpy as np


def _norm(v):
    return np.linalg.norm(v, axis=-1)


def _unit(v):
    return v / np.maximum(_norm(v)[..., None], 1.e-9)


def _basis(u, v):
    x = _unit(u)
    z = _unit(np.cross(x, v))
    return np.stack((x, np.cross(z, x), z), axis=-1)


def _pixels(projection, points):
    value = points @ projection[:,:3].T + projection[:,3]
    return value[..., :2] / np.maximum(.01, value[..., 2:])


def _window(actor, target, size, fps, repeats):
    """Require a single continuous, inferred tail and a traced hand on the near partner."""
    n = len(target)
    arm = (actor.get('continuity_subject') or {}).get('observed_arm')
    if (target.shape != (n,12) or not np.isfinite(target).all() or not arm
            or len(arm) != 2 or arm[1] != n or not isinstance(arm[0], int)):
        return
    start = arm[0]
    if (not 0 < start < n or not .65*fps <= n-start <= 2.5*fps
            or start in repeats or not set(range(start,n)).issubset(actor.get('continuity_inferred', ()))):
        return
    tail = target[start:]
    side = tail[0,9]
    xy = tail[:,5:9].reshape(-1,2,2)
    span = xy[:,0] - xy[:,1]
    if (side not in (0.,1.) or (tail[:,9] != side).any() or (tail[:,10] < .95).any()
            or (tail[:,11] <= .1).any() or np.min(tail[:,4]-tail[:,11]) < .08
            or (xy < 0).any() or (xy >= size).any()
            or np.any(_norm(span) < size[1]*.04) or np.any(_norm(span) > size[1]*.32)
            or np.any(abs(span[:,0]) < abs(span[:,1]))
            or len(np.unique(np.sign(span[:,0]))) != 1):
        return
    return start, int(side), np.sign(span[0,0])


def _directions(sign):
    """A bent arm viewed from the camera, mirrored by the tracked elbow, not a rig name."""
    def direction(yaw, lift):
        x, y = np.deg2rad(yaw), np.deg2rad(lift)
        return np.stack((sign*np.sin(x)*np.cos(y), np.sin(y), np.cos(x)*np.cos(y)), axis=1)
    u, v, a, b = (grid.ravel() for grid in np.meshgrid(
        np.arange(2,43,3), np.arange(-9,16,4), np.arange(-90,-49,4), np.arange(-2,39,4)))
    return np.stack((direction(u, v), direction(a, b)), axis=1)


def _clavicle(weight, sign, camera):
    """Protract the shoulder slightly to avoid pulling the entire body forward."""
    a, b = sign*np.deg2rad([6.*weight, 4.*weight])
    c, s = np.cos(a), np.sin(a)
    t, w = np.cos(b), np.sin(b)
    turn = np.array([[c*t,-c*w,-s],[w,t,0.],[s*t,-s*w,c]])
    return camera @ turn @ camera.T


def _shells(mesh, template, side):
    from .previs_contact_gap import _bounds
    c, a, b = _bounds(mesh[:,1], template)
    y, r, h = _bounds(mesh[:,0], template)
    tags = sorted(set(template['weights'].argmax(1)))
    src = [tags.index(i) for i in (16+side,18+side)]
    own = [tags.index(i) for i in (0,15,1,2,17-side,19-side)]
    return (c[:,src], a[:,src], b[src], np.concatenate((y,c[:,own]),axis=1),
            np.concatenate((r,a[:,own]),axis=1), np.concatenate((h,b[own])),
            len(h), tags.index(15))


def _evaluate(arm, shell, i, directions):
    """Swing the original bend plane with both links, including the block hand."""
    from .previs_exchange_clearance import _clearance
    c, a, b, y, r, h, trunk, head = shell
    u, v = np.diff(arm, axis=0)
    first, second = directions.transpose(1,0,2)
    turns = np.stack((_basis(first,second) @ _basis(u,v).T,
                      _basis(second,first) @ _basis(v,u).T), axis=1)
    tips = np.cumsum(directions * _norm(np.array([u,v]))[:,None], axis=1) + arm[0]
    pivots = np.stack((np.broadcast_to(arm[0],tips[:,0].shape), tips[:,0]), axis=1)
    centers = pivots + np.einsum('njab,jb->nja', turns, c[i]-arm[:2])
    axes = a[i] @ turns.transpose(0,1,3,2)
    gap = _clearance(centers, axes, b, y[i], r[i], h)
    # Exclude the shoulder seam only against this arm's own torso.
    reach = _norm(c[i,0]-arm[0])
    cutoff = min(.115, .40*_norm(u))
    fraction = np.clip((cutoff-(reach-b[0,0]))/(2*b[0,0]), 0., .42)
    clipped = centers[:,:1] + fraction*b[0,0]*_unit(centers[:,:1]-arm[0])
    partial = b[:1].copy()
    partial[0,0] *= 1.-fraction
    gap[:,0,trunk] = _clearance(clipped, axes[:,:1], partial, y[i,trunk:trunk+1],
                                r[i,trunk:trunk+1], h[trunk:trunk+1])[:,0,0]
    for k in (head,trunk+1):
        local = np.einsum('ijab,ijb->ija', axes, y[i,k]-centers)
        gap[:,:,k] = _norm(np.maximum(abs(local)-b, 0.)) - h[k,0]
    return turns, tips, gap, centers[:,1], axes[:,1]


def _trajectory(arms, shells, rim, cameras, projection, track, weights, sign, height, fps):
    from .previs_exchange_clearance import _filter
    grid = _directions(sign)
    beam, links = [], []
    prior = None
    scale = height / 256.
    for i, (arm, camera, weight, matrix, clue) in enumerate(zip(arms, cameras, weights, projection, track)):
        start = _unit(np.diff(arm,axis=0))
        actions = _unit((1.-weight)*start + weight*(grid @ camera[:3,:3].T))
        _, tips, gap, centers, axes = _evaluate(arm, shells, i, actions)
        z = (tips[:,1]-camera[:3,3]) @ (-camera[:3,2])
        xy = _pixels(matrix, tips)
        errors = _norm(xy - clue[5:9].reshape(2,2)) / scale
        span = sign * (.8*(clue[5]-clue[7]) - (xy[:,0,0]-xy[:,1,0])) / scale
        # Reward a forearm resting at the shoulder rim. A wrist just behind
        # the head can have excellent image error despite missing the back.
        local = np.einsum('tab,tib->tia',axes,rim[i]-centers[:,None])
        reach = _norm(np.maximum(abs(local)-shells[2][1],0.)).min(1)
        drop = (xy[:,0,1]-xy[:,1,1])/scale
        elbow = sign*(xy[:,0,0]-clue[5])/scale
        loss = weight**3 * ((errors[:,1]/7.)**2 + (errors[:,0]/5.)**2
                + ((gap[:,1,0]-.004)/.009)**2 + (np.maximum(0.,z-clue[11])/.15)**2
                + (np.maximum(0.,span)/4.)**2 + ((reach-.004)/.004)**2
                + np.maximum(0.,7.-drop)**2/4.)
        loss += weight**6 * (np.maximum(0.,elbow+2.)**2/7. + np.maximum(0.,drop-19.)**2/10.)
        loss += 2.e6 * np.sum(np.minimum(0.,gap-.008)**2, axis=(1,2))
        ranked = np.argsort(loss)[:220]
        poses = actions[ranked]
        axis = _unit(np.cross(poses[:,0],poses[:,1]))
        states = np.concatenate((poses,axis[:,None]*.5),axis=1).reshape(len(poses),-1)
        cost = loss[ranked]
        if prior is not None:
            motion = _norm(prior[:,None]-states) * (fps/30.)
            cumulative = total[:,None] + (motion/.032)**2 + 2200.*np.maximum(motion-.15,0.)**2
            links.append(cumulative.argmin(0))
            cost += cumulative.min(0)
        total, prior = cost, states
        beam.append(poses)
    index = total.argmin()
    path = [index]
    for link in reversed(links):
        index = link[index]
        path.append(index)
    chain = np.stack([poses[k] for poses,k in zip(beam,path[::-1])])
    fine = _unit(_filter(chain.reshape(len(chain),-1), max(2,round(.13*fps))).reshape(chain.shape))
    # Project back to a feasible arc where smoothing cuts across the partner.
    for i, arm in enumerate(arms):
        sample = _unit(chain[i]+np.linspace(1.,0.,12)[:,None,None]*(fine[i]-chain[i]))
        gaps = _evaluate(arm, shells, i, sample)[2]
        legal = np.flatnonzero(gaps.min((1,2)) > .003)
        if len(legal):
            chain[i] = sample[legal[0]]
    return chain


def _solve(template, mesh, joints, camera, projection, track, frames, side, sign, height, fps):
    vec = np.diff(joints[:,1:],axis=1)
    if (_norm(vec).min() < .12 or np.min(_norm(np.cross(*_unit(vec).transpose(1,0,2)))) < .08
            or np.median(np.sum((joints[:,1]-joints[:,0])*camera[:,:3,0],axis=1))*sign < .03):
        return
    t = np.clip((frames+1) / max(1,round(.53*fps)), 0., 1.)
    weights = t*t*(3.-2.*t)
    collar = np.stack([_clavicle(w,sign,c[:3,:3]) for w,c in zip(weights,camera)])
    delta = np.einsum('nab,nb->na',collar-np.eye(3),joints[:,1]-joints[:,0])
    arm = joints[:,1:] + delta[:,None]
    mask = np.isin(template['weights'].argmax(1), [16+side,18+side])
    mesh = mesh.copy()
    mesh[:,1,mask] += delta[:,None]
    shells = _shells(mesh,template,side)
    torso = mesh[:,0,template['weights'].argmax(1)==0]
    up = np.einsum('tib,tb->ti', torso-shells[3][:,:1], shells[4][:,0,2])
    rim = [points[z>z.max()-.01] for points,z in zip(torso,up)]
    path = _trajectory(arm,shells,rim,camera,projection,track,weights,sign,height,fps)
    result = []
    contacts = []
    for i, directions in enumerate(path):
        turns, _, gaps, _, _ = _evaluate(arm[i],shells,i,directions[None])
        if (np.min(gaps) < .001 or np.min(np.linalg.det(turns)) < .999
                or _norm(np.cross(*directions)) < .15):
            return
        result.append(np.concatenate((collar[i:i+1],turns[0])))
        contacts.append(gaps[0,1,0])
    if np.median(contacts) > .02 or not np.isfinite(result).all():
        return
    return np.stack(result)


def _prepare(context, cast, data, cut):
    from . import previs_exchange_clearance as exchange, previs_finish_collision as finish
    from . import previs_contact_gap as gap
    members = [(c,r,s,a) for c,r,s,a in cast if str(s['id']) == cut
               and (a.get('continuity_subject') or {}).get('overlap_pair')]
    if not members or len({c.name for c,_,_,_ in members}) != 1:
        return
    camera, _, shot, _ = members[0]
    if shot.get('held_props') or shot.get('contact_groups'):
        return
    n, fps = shot['end']-shot['first'], data['fps']
    roles = exchange._roles([a for _,_,_,a in members], n)
    if not roles:
        return
    (leader, peer), side, votes = roles
    matches = [(r,a) for _,r,_,a in members if str(a['id']) == peer]
    if len(matches) != 1:
        return
    rig, actor = matches[0]
    if (not finish._editable(rig) or rig.get('octap_block_preset') != 'REFERENCE'
            or rig.get('octap_continuity_subject') != 'exchange' or not rig.animation_data
            or not rig.animation_data.action or rig.data.library or rig.data.animation_data):
        return
    size = np.array([data['width'],data['height']])
    with np.load(actor['continuity_subject']['path'],allow_pickle=False) as archive:
        target = archive['targets']
    repeats = shot.get('repeated_exposures',())
    window = _window(actor,target,size,fps,repeats)
    if not window or window[1] != side:
        return
    start, _, sign = window
    if not np.all(votes[start:] > 0.):
        return
    prefix = ('left_', 'right_')[side]
    bones = [rig.pose.bones.get(prefix+name) for name in ('shoulder','upper_arm','forearm','hand')]
    if (any(not b or b.constraints or b.rotation_mode != 'QUATERNION' for b in bones)
            or any(b.parent != a for a,b in zip(bones,bones[1:]))):
        return
    template = gap._resources(Path(gap.__file__).parent)[1]
    length = len(template['vertices'])
    surfaces = {}
    for _,r,_,a in members:
        body = [o for o in r.children_recursive if o.type=='MESH' and o.find_armature()==r
                and len(o.data.vertices)==length]
        if len(body) != 1 or str(a['id']) not in (leader,peer):
            return
        surfaces[r] = body[0]
    scene = context.scene
    first = shot['first']+start+1
    indices = np.flatnonzero(~np.isin(np.arange(start,n), repeats))
    if len(indices) < 8:
        return
    arm, mesh, projection, cameras = [], [], [], []
    for index in indices:
        scene.frame_set(first+int(index))
        active = [r for _,r,_,a in members if str(a['id'])==leader and not r.hide_render and r.visible_get()]
        if len(active) != 1 or rig.hide_render or not rig.visible_get():
            return
        partner = active[0]
        joints = np.stack([np.array(rig.matrix_world @ b.head) for b in bones])
        # A close hand-to-hand clasp already has precedence over a shoulder clue.
        for key in ('left_hand','right_hand'):
            bone = partner.pose.bones.get(key)
            if bone is None or _norm(np.asarray(partner.matrix_world @ bone.head)-joints[-1]) < .15:
                return
        graph = context.evaluated_depsgraph_get()
        arm.append(joints)
        mesh.append([exchange._read_surface(surfaces[r],graph,length) for r in (partner,rig)])
        cameras.append(np.array(camera.matrix_world))
        view = np.asarray(camera.calc_matrix_camera(graph,x=int(size[0]),y=int(size[1]),
                    scale_x=scene.render.pixel_aspect_x,scale_y=scene.render.pixel_aspect_y)
                    @ camera.matrix_world.inverted())
        projection.append([(view[3]+view[0])*(size[0]/2),(view[3]-view[1])*(size[1]/2),view[3]])
    track = target[start+indices]
    turns = _solve(template,np.stack(mesh),np.stack(arm),np.stack(cameras),
                   np.stack(projection),track,indices,side,sign,size[1],fps)
    if turns is None:
        return
    return rig,bones,first,indices,turns,np.stack(projection),track,np.stack(arm)


def attempt(context, cast, data, cut, before):
    """Optional second pass. Invoke only after a successful observed_exchange proposal."""
    from . import previs_finish_collision as finish
    from .previs_sole_guard import _local_quaternions
    from .previs_pose_constraints import _restore, _save_curve_samples
    if data.get('block_model') != 'REFERENCE' or not 12. <= data['fps'] <= 60.:
        return before,None
    scene = context.scene
    saved = scene.frame_current,scene.frame_subframe
    rollback = None
    try:
        prepared = _prepare(context,cast,data,cut)
        if not prepared:
            return before,None
        rig,bones,first,indices,turns,projection,track,arm = prepared
        frames = set(range(first, before[cut]['last']+1))
        edits = {b.name:{} for b in bones[:3]}
        for frame in sorted(frames):
            scene.frame_set(frame)
            k = np.searchsorted(indices,frame-first,side='right')-1
            values = _local_quaternions(rig,bones[:3],turns[k])
            for bone,q in zip(bones[:3],values):
                edits[bone.name][frame] = None,q
        rollback = (rig,*_save_curve_samples(rig,edits))
        entry = dict(shot=cut,method='tracked_shoulder',objects=[rig.name],side=bones[0].name,
                     first=first,last=max(frames))
        real = []
        for i in indices:
            scene.frame_set(first+int(i))
            real.append(np.array([rig.matrix_world @ b.head for b in bones]))
        errors = []
        for samples in (arm,real):
            points = np.stack([_pixels(p,v[2:]) for p,v in zip(projection,samples)])
            errors.append(np.median(_norm(points-track[:,5:9].reshape(-1,2,2)),axis=0))
        (elbow,wrist),(new_elbow,new_wrist) = errors
        if (not np.isfinite(errors).all() or new_wrist > min(.75*wrist,.08*data['height'])
                or new_elbow > elbow+.005*data['height']):
            return before,dict(entry,rollback='shoulder_trace')
        affected = {cut:frames}
        check = finish.scan(context,cast,data,frames_by_shot=affected)
        prior, after = finish._contacts_at(before,affected),finish._contacts_at(check,affected)
        if (any(key not in prior or value > prior[key]+.0001 for key,value in after.items())
                or finish._missing_at(check,affected) - finish._missing_at(before,affected)):
            return before,dict(entry,rollback='shoulder_clearance')
        updated = finish._replace_checked(before,check,affected)
        rollback = None
        return updated,dict(entry,wrist_px_before=float(wrist),wrist_px_after=float(new_wrist))
    except (OSError,KeyError,ValueError,IndexError,TypeError,np.linalg.LinAlgError) as exc:
        return before,dict(shot=cut,method='tracked_shoulder',rollback=type(exc).__name__)
    finally:
        if rollback is not None:
            _restore(*rollback)
        scene.frame_set(saved[0],subframe=saved[1])
