"""Reconstruct a sustained, directly observed arm fold on an isolated bystander.

Keep the source performance: one fixed correction per chain in torso space,
with the original elbow flexion changes and no edits to the root or fingers.
"""
from pathlib import Path

import numpy as np

from . import previs_observer_clearance as observer
from . import previs_stationary_clearance as st
from .previs_exchange_clearance import _rotation


def _folded(src, size):
    """Use both elbow and wrist order. A clap or a raised hand is not a fold."""
    q = src[:,5:11]
    valid = ((q[:,:,2] >= .65) & (q[:,:,:2] >= 0.).all(-1) & (q[:,:,:2] < size).all(-1))
    full = valid.all(1)
    if full.mean() < .7:
        return False
    p = q[full,:,:2]
    across = p[:,0]-p[:,1]
    width = np.linalg.norm(across,axis=1)
    if width.min() < .035*size[1]:
        return False
    order = ((p[:,4]-p[:,5])*across).sum(1)/width**2
    elbows = ((p[:,2]-p[:,3])*across).sum(1)/width**2
    level = (p[:,4:6,1]-p[:,:2,1])/width[:,None]
    if (np.any(order >= -.05) or np.any(elbows < .45)
            or np.min(level) < .08 or np.max(level) > 1.25):
        return False
    # A brief, observed lift during a partially obscured exposure still counts.
    for side in (0,1):
        seen = valid[:,side] & valid[:,4+side]
        if np.any(q[seen,4+side,1] <= q[seen,side,1]):
            return False
    return True


def _geometry(mesh, points, collar, template):
    """Bound the distal upper arm and whole forearm in the torso's local axes."""
    labels = template['weights'].argmax(1)
    tags = np.unique(labels)
    c, r, half = st.gap._bounds(mesh, template)
    origin, basis = c[:,0], r[:,0]
    local = basis.transpose(0,2,1)
    joints = (points[:,:6]-origin[:,None]) @ local
    pivots = (collar-origin[:,None]) @ local
    blocks = []
    for side in (0,1):
        arm = []
        for tag in (16+side,18+side):
            vertices = (mesh[:,labels==tag]-origin[:,None]) @ local
            axes = r[:,np.searchsorted(tags,tag)] @ local
            if tag < 18:
                # Same physical shoulder seam as the evaluated shell scan.
                v = joints[:,2+side]-joints[:,side]
                length = np.linalg.norm(v,axis=1)
                v /= length[:,None]
                axis = axes[:,0].copy()
                axis *= np.sign((axis*v).sum(1))[:,None]
                cosine = (axis*v).sum(1)
                if cosine.min() < .9:
                    raise ValueError('unexpected arm template')
                along = np.einsum('nij,nj->ni', vertices-joints[:,side,None], v)
                amount = np.maximum(0., np.minimum(.12, .42*length)[:,None]-along)
                vertices += (amount/cosine[:,None])[:,:,None]*axis[:,None]
            oriented = vertices @ axes.transpose(0,2,1)
            centre = (oriented.max(1)+oriented.min(1))*.5
            arm.append(((centre[:,None]@axes)[:,0], axes, np.ptp(oriented,axis=1)*.5))
        blocks.append(arm)
    return origin, basis, joints, pivots, blocks, half[0]


def _separation(a,b):
    """A conservative separation bound on the face normals of both boxes."""
    x,m,h = a
    y,n,e = b
    delta = (y-x)[...,None]
    dots = np.abs(m @ n.swapaxes(-1,-2))
    left = np.abs((m@delta)[...,0])-h-(dots@e[...,None])[...,0]
    right = np.abs((n@delta)[...,0])-e-(dots.swapaxes(-1,-2)@h[...,None])[...,0]
    return np.maximum(left.max(-1),right.max(-1))


def _turns(grid, side, points):
    def rotate(k, amount):
        return _rotation(np.broadcast_to(np.eye(3)[k], (len(grid),3)), np.deg2rad(amount))

    sign = 1-2*side
    collar = rotate(2, -sign*grid[:,0])
    upper = rotate(2, sign*grid[:,3]) @ rotate(1, sign*grid[:,2]) @ rotate(0, grid[:,1])
    elbow = np.cross(points[:,1]-points[:,0],points[:,2]-points[:,1])
    flex = _rotation(elbow, np.broadcast_to(np.deg2rad(grid[:,4]),(len(points),len(grid))))
    return collar, upper, upper[:,None] @ flex.transpose(1,0,2,3)


def _measure(geom, projection, idx, controls):
    origin,basis,joints,pivots,blocks,body = geom
    camera = projection[idx].copy()
    camera[:,:,3] += np.einsum('nij,nj->ni',camera[:,:,:3],origin[idx])
    camera[:,:,:3] = camera[:,:,:3] @ basis[idx].transpose(0,2,1)
    angles, pixels, arms, gaps = [], [], [], []
    for side in (0,1):
        points = joints[idx,side::2]
        base = pivots[idx,side]
        turns = _turns(controls[:,side*5:side*5+5],side,points)
        collar,upper,fore = (a.swapaxes(-1,-2) for a in turns)
        angles.append(turns)
        shoulder = base+(points[:,0]-base)@collar
        elbow = shoulder+(points[:,1]-points[:,0])@upper
        wrist = elbow+((points[:,2]-points[:,1])[:,None]@fore)[:,:,0]
        world = np.stack([shoulder,elbow,wrist],axis=2)
        xy = world @ camera[:,:,:3].transpose(0,2,1)+camera[:,None,:,3]
        if xy[:,:, :,2].min() <= .01:
            raise ValueError('behind camera')
        pixels.append(xy[...,:2]/xy[...,2:])
        part = []
        for i,(c,a,h) in enumerate(blocks[side]):
            turn = upper[:,None] if i==0 else fore
            centre = (shoulder if i==0 else elbow)+((c[idx]-points[:,i])[:,None]@turn)[:,:,0]
            block = centre, a[idx]@turn, h[idx]
            part.append(block)
            gaps.append(_separation(block, (np.zeros(3), np.eye(3), body)))
        arms.append(part)
    gaps.extend(_separation(l,r) for l in arms[0] for r in arms[1])
    return np.stack(pixels,axis=3), np.stack(gaps,axis=2), angles


def _fit(geom, projection, target, height):
    # A deterministic bounded search over ten constants, never a new pose
    # for each exposure. Try both depth orders for the two forearms.
    n = len(target)
    idx = np.unique(np.rint(np.linspace(0,n-1,36)).astype(int))
    full = np.arange(n)
    before = _measure(geom,projection,full,np.zeros((1,10)))[0][0]
    limits = np.tile([34.,27.,24.,30.,24.],2)
    lower = -limits
    lower[::5] = 0.
    for side in (0,1):
        s,e,w = geom[2][:,side::2].transpose(1,0,2)
        u,v = e-s,w-e
        cosine = (u*v).sum(1)/(np.linalg.norm(u,axis=1)*np.linalg.norm(v,axis=1))
        flex = np.degrees(np.arccos(np.clip(cosine,-1,1)))
        if flex.min() < 35. or flex.max() > 145.:
            return
        lower[side*5+4] = max(lower[side*5+4], 8.-flex.min())
        limits[side*5+4] = min(limits[side*5+4], 145.-flex.max())
    accepted = []
    for front in (0,1):
        rng = np.random.default_rng(0)
        center = np.tile([22.,-7.,0.,-7.,-8.],2)
        center[5*front:5*front+5] += [6.,-4.,0.,8.,-8.]
        center[5*(1-front):5*(1-front)+5] += [0.,0.,0.,-8.,8.]
        width = np.tile([9.,10.,9.,12.,9.],2)
        keep = center[None]
        for step in range(19):
            ticks = full if step == 18 else idx
            proposals = center+rng.standard_normal((128,10))*width
            trials = np.clip(np.concatenate([keep,proposals]),lower,limits)
            for col in (1,6):
                arm = trials[:,col:col+3]
                arm *= np.minimum(1.,31./np.maximum(np.linalg.norm(arm,axis=1,keepdims=True),1.e-8))
            pix, distances, _ = _measure(geom,projection,ticks,trials)
            error = (pix-target[ticks])*(256./height)
            motion = (pix-before[ticks])*(256./height)
            wrist = error[:,:,2,0]-error[:,:,2,1]
            cost = np.nanmean((error**2).sum(-1),axis=(1,2,3))
            cost += .75*np.nanmean((wrist**2).sum(-1),axis=1)
            cost += .12*np.mean((motion**2).sum(-1),axis=(1,2,3)) + .015*(trials**2).sum(1)
            penetration = np.maximum(.005-distances,0.)*1000.
            cost += .1*np.mean(penetration**2,axis=(1,2))
            cost += (.07+2.*(step/18)**3)*penetration.max((1,2))**2
            if step == 18:
                old = np.nanmean((before-target)**2)
                for i in np.argsort(cost):
                    if (distances[i].min() >= .002 and np.nanmean((pix[i]-target)**2) < old
                            and np.linalg.norm(motion[i],axis=-1).max() <= 12.):
                        across = target[:,0,0]-target[:,0,1]
                        order = ((pix[i,:,2,0]-pix[i,:,2,1])*across).sum(1)
                        if np.nanpercentile(order,90) < 0.:
                            accepted.append((cost[i],trials[i].copy()))
                            break
                continue
            keep = trials[np.argsort(cost)[:14]]
            center = .15*center+.85*keep.mean(0)
            width = .35*width+.65*np.maximum(1.,keep.std(0))
    if accepted:
        return min(accepted,key=lambda x:x[0])[1]


def _physical(mesh, points, collar, template, rotations):
    # Check the full links as well, including the unscored opposite forearm.
    posed = mesh.copy()
    weights = template['weights'].argmax(1)
    for side,(lift,turn,bend) in enumerate(rotations):
        start = points[:,side]
        corner = points[:,side+2]
        shoulder = collar[:,side]+(lift@(start-collar[:,side])[:,:,None])[:,:,0]
        elbow = shoulder+(turn@(corner-start)[:,:,None])[:,:,0]
        for tag,old,new,rot in ((16+side,start,shoulder,turn),(18+side,corner,elbow,bend)):
            mask = weights==tag
            posed[:,mask] = new[:,None]+(mesh[:,mask]-old[:,None])@rot.transpose(0,2,1)
    centres,axes,extents = st.gap._bounds(posed,template)
    boxes = {tag:(centres[:,j],axes[:,j],extents[j]) for j,tag in enumerate(np.unique(weights))}
    for tag in (16,17):
        if np.max(_separation(boxes[tag],boxes[0])) > -.003:
            return False
    for left in (16,18):
        for right in (17,19):
            if _separation(boxes[left],boxes[right]).min() < .001:
                return False
    head = posed[:,weights==15]
    centre = head.mean(1)
    radius = np.linalg.norm(head-centre[:,None],axis=2).max(1)
    for tag in (16,17,18,19):
        c,r,e = boxes[tag]
        near = np.maximum(0., np.abs((r@(centre-c)[:,:,None])[:,:,0])-e)
        if (np.linalg.norm(near,axis=1) <= radius+.002).any():
            return False
    arms = np.isin(weights,[16,17,18,19])
    legs = np.isin(weights,[1,2,4,5])
    return bool(np.all(posed[:,arms,2].min(1) > posed[:,legs,2].max(1)+.002))


def _solve(mesh, points, collar, template, projection, src, size):
    geom = _geometry(mesh, points, collar, template)
    target = src[:,5:11,:2].copy()
    valid = ((src[:,5:11,2]>=.65) & (target>=0.).all(-1) & (target<size).all(-1))
    target[~valid] = np.nan
    target = target.reshape(len(mesh),3,2,2)
    x = _fit(geom,projection,target,size[1])
    if x is None:
        return
    basis = geom[1]
    _,_,local = _measure(geom,projection,np.arange(len(mesh)),x[None])
    rotations = []
    for joint in local:
        rotations.append([basis.transpose(0,2,1)@a[0]@basis for a in joint])
    if _physical(mesh,points,collar,template,rotations):
        return rotations


def _candidate(cast, cut, report, owned, locks, fps):
    from . import previs_finish_collision as finish
    picks = []
    for item in cast:
        _,rig,shot,actor = item
        if (str(shot['id']) != cut or owned.get(rig.name) or locks.get(rig.name)
                or not observer._background(shot,actor,edit=True)
                or rig.get('octap_continuity_subject') or rig.get('octap_walk_support')
                or rig.get('octap_previs_actor_segments') or rig.get('octap_block_preset')!='REFERENCE'
                or not finish._editable(rig) or not rig.animation_data or not rig.animation_data.action_slot):
            continue
        hits = [r for r in report['contacts'] if rig.name in r['objects']]
        if not hits or any(row['kind']!='self' for row in hits):
            continue
        frames = [{row['frame'] for row in hits if row.get('side')==s} for s in ('left','right')]
        if len(frames[0]&frames[1]) >= fps:
            picks.append((item,frames))
    return picks


def _keys(scene, rig, frames, rotations, chains):
    from .previs_sole_guard import _local_quaternions
    samples = {}
    for i,frame in enumerate(frames):
        scene.frame_set(frame)
        for bones,turns in zip(chains,rotations):
            for bone,value in zip(bones,_local_quaternions(rig,bones,[turn[i] for turn in turns])):
                samples.setdefault(bone.name,{})[frame] = tuple(bone.rotation_quaternion),tuple(value)
    return samples


def _prepare(context, item, contacts, report, data):
    _,rig,shot,actor = item
    scene = context.scene
    first,last = report['first'], report['last']
    size = np.asarray([data['width'],data['height']])
    fps = float(data['fps'])
    obs = st.previs_source_joints.observations(shot,actor,size,fps)
    if obs is None:
        return
    ticks = sorted(set.union(*contacts))
    if len(ticks)<2*fps or ticks[-1]-ticks[0]+1 > 1.2*len(ticks):
        return
    if not _folded(obs[np.asarray(ticks)-first],size):
        return
    sample = st._samples(context,[item],data,first,last)
    times = np.flatnonzero(sample['visible'][:,0])
    if (not len(times) or np.any(np.diff(times)!=1) or len(contacts[0]&contacts[1])<.6*len(times)
            or not all(np.isfinite(a[times]).all() for a in sample.values())):
        return
    src = sample['src'][times,0]
    if not _folded(src,size):
        return
    chains = []
    for side in ('left','right'):
        bones = [rig.pose.bones.get(side+'_'+key) for key in ('shoulder','upper_arm','forearm')]
        if (any(not b or not b.parent or b.constraints or b.rotation_mode!='QUATERNION' for b in bones)
                or bones[1].parent!=bones[0] or bones[2].parent!=bones[1]):
            return
        chains.append(bones)
    frames = list(map(int,times+first))
    collar = []
    for frame in frames:
        scene.frame_set(frame)
        collar.append([tuple(rig.matrix_world@bones[0].head) for bones in chains])
    template = st.gap._resources(Path(st.gap.__file__).parent)[1]
    rotations = _solve(sample['meshes'][times,0],sample['points'][times,0],np.asarray(collar),
                       template,sample['projection'][times],src,size)
    if rotations:
        return _keys(scene,rig,frames,rotations,chains),frames


def attempt(context, cast, data, cut, before, owned, locks):
    from . import previs_finish_collision as finish
    report = before[cut]
    fps = float(data['fps'])
    if (data.get('block_model')!='REFERENCE' or not 15<=fps<=60 or report.get('unmeasured')
            or not 2*fps<=report['last']-report['first']+1<=900):
        return before,None
    scene = context.scene
    saved = scene.frame_current,scene.frame_subframe
    try:
        plans = {}
        for item,contacts in _candidate(cast,cut,report,owned,locks,fps):
            prepared = _prepare(context,item,contacts,report,data)
            if prepared:
                plans[cut,item[1]] = prepared[0]
        if not plans:
            return before,None
        result, reason = finish._propose(context,cast,data,before,plans,'arm')
        record = dict(shot=cut,method='observed_arm_fold',objects=[r.name for _,r in plans])
        if reason:
            record['rollback'] = reason
        return result,record
    except (ValueError,KeyError,TypeError,IndexError,StopIteration,OSError,np.linalg.LinAlgError):
        return before,None
    finally:
        scene.frame_set(saved[0],subframe=saved[1])
