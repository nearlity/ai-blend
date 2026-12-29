"""Clear moving bystanders' arms without retiming their performance."""
from pathlib import Path

import numpy as np

from . import previs_observer_arms as fold
from . import previs_stationary_clearance as st
from .previs_exchange_clearance import _rotation


def _trials():
    # Upper-arm roll, elbow bend, collar protraction, pitch and abduction.
    grid = np.meshgrid([0., -16., 16.], [0., -15., 7.], [0., 12., 24.],
                       [0., -10., -20.], [0., 10., -8.])
    return np.stack(grid,axis=-1).reshape(-1,5)


def _project(camera, xyz):
    value = (camera[:,None,:,:3] @ xyz[...,None])[...,0]+camera[:,None,:,3]
    if value[...,2].min() <= .01:
        raise ValueError('behind camera')
    return value[...,:2]/value[...,2:]


def _turns(points, collar, basis, side, angles):
    shoulder, elbow, wrist = points[:,side:6:2].transpose(1,0,2)
    upper, lower = elbow-shoulder,wrist-elbow
    roll, bend, push, pitch, lift = np.deg2rad(angles).transpose(2,0,1)
    sign = 2*side-1
    front = _rotation(basis[:,2],sign*push)
    arm = _rotation(basis[:,0],pitch) @ _rotation(basis[:,1],sign*lift) @ _rotation(upper,roll)
    fore = arm @ _rotation(np.cross(upper,lower),bend)
    pivot = collar[:,side,None]
    s = pivot+(front @ (shoulder[:,None]-pivot)[...,None])[...,0]
    e = s+(arm @ upper[:,None,:,None])[...,0]
    w = e+(fore @ lower[:,None,:,None])[...,0]
    return (front,arm,fore), (s,e,w)


def _geometry(mesh, points, collar, template):
    origin, basis, _, _, clipped, _ = fold._geometry(mesh,points,collar,template)
    labels = template['weights'].argmax(1)
    centres,axes,half = st.gap._bounds(mesh,template)
    boxes = {int(tag):(centres[:,i],axes[:,i],half[i]) for i,tag in enumerate(np.unique(labels))}
    for side in (0,1):
        center,rows,extent = clipped[side][0]
        boxes[side+20] = origin+(center[:,None]@basis)[:,0], rows@basis, extent
    legs = mesh[:,np.isin(labels,[1,2,4,5]),2].max(1)
    return boxes, legs


def _sweep(points, collar, camera, side, geometry, angles):
    boxes, legs = geometry
    turns, joints = _turns(points,collar,boxes[0][1],side,angles)

    def move(tag, index):
        c,r,e = boxes[tag]
        turn = turns[index+1]
        base = points[:,2*index+side]
        x = joints[index]+(turn@(c-base)[:,None,:,None])[...,0]
        return x,r[:,None]@turn.swapaxes(-1,-2), e if e.ndim==1 else e[:,None]

    def gap(block,tag):
        c,r,e = boxes[tag]
        return fold._separation(block,(c[:,None],r[:,None],e))

    upper = move(16+side,0)
    fore = move(18+side,1)
    clipped = move(20+side,0)
    distance = np.stack((gap(clipped,0),gap(fore,0)),axis=-1)
    safe = (distance >= np.minimum(.003,distance[:,:1])-.0005).all(-1)
    safe &= gap(upper,0) < -.003
    for block in (upper,fore):
        for tag in (17-side,19-side,15):
            safe &= gap(block,tag) > .003
        x,r,e = block
        safe &= x[...,2]-(np.abs(r[...,2])*e).sum(-1) > legs[:,None]+.002
    a = joints[1]-joints[0]
    b = joints[2]-joints[1]
    cosine = (a*b).sum(-1)/(np.linalg.norm(a,axis=-1)*np.linalg.norm(b,axis=-1))
    safe &= (cosine > np.cos(np.deg2rad(146.))) & (cosine < np.cos(np.deg2rad(8.)))
    pix = np.stack([_project(camera,j) for j in joints],axis=2)
    other = _project(camera,points[:,5-side:6-side])
    return safe,distance.min(-1),pix,other,(upper,fore)


def _clear(blocks, neighbours, region, trial):
    for timeline, other in neighbours:
        indices = (timeline>=region.start)&(timeline<region.stop)
        if not indices.any():
            continue
        centre,rotation,extent = other
        frames = timeline[indices]
        target = centre[indices],rotation[indices],extent
        for c,r,h in blocks:
            moving = c[frames,trial,None],r[frames,trial,None],h
            if fold._separation(moving,target).min()<.003:
                return False
    return True


def _neighbours(sample, i, times, template):
    near = []
    body = sample['meshes'][times,i]
    low,high = body.min(1)-.45,body.max(1)+.45
    for j in range(sample['visible'].shape[1]):
        if j==i:
            continue
        peer = sample['meshes'][times,j]
        idx = np.flatnonzero(sample['visible'][times,j] & (peer.max(1)>=low).all(1)
                             & (peer.min(1)<=high).all(1))
        if len(idx):
            near.append((idx,st.gap._bounds(peer[idx],template)))
    return near


def _screen(pix, other, target, side, height):
    scale = 256./height
    delta = np.linalg.norm(pix-pix[:,:1],axis=-1)*scale
    observed = target[:,side:6:2]
    errors = np.linalg.norm(pix-observed[:,None],axis=-1)*scale
    drift = np.nan_to_num(errors-errors[:,:1])
    legal = (delta.max(2)<9.) & (drift.max(2)<4.)
    # Retain the order of moving wrists and the sign of every supported lift.
    order = pix[:,:,2,0]-other[:,:,0]
    direct = target[:,4+side,0]-target[:,5-side,0]
    legal &= (order*order[:,:1]>0.)
    legal &= ~((np.abs(direct[:,None])*scale>2.) & (order*direct[:,None]<=0.))
    for i in (0,1):
        raised = pix[:,:,i,1]-pix[:,:,2,1]
        lift = observed[:,i,1]-observed[:,2,1]
        legal &= ~((np.abs(lift[:,None])*scale>2.) & (raised*lift[:,None]<=0.))
    return legal,drift,delta


def _fade(enabled, clock, radius):
    # One smooth strength for all bones, constant on held exposures.
    edges = np.r_[0,np.flatnonzero(np.diff(clock))+1]
    allowed = np.logical_and.reduceat(enabled,edges,axis=0)
    i = np.arange(len(allowed))[:,None]
    start = np.maximum.accumulate(np.where(allowed,-radius,i),axis=0)
    end = np.minimum.accumulate(np.where(allowed,len(i)+radius,i)[::-1],axis=0)[::-1]
    v = np.minimum(1.,np.minimum(i-start,end-i)/radius)
    return (v*v*(3.-2.*v))[clock-clock[0]]


def _intervals(mask):
    step = np.diff(np.pad(mask.astype(np.int8),((1,1),(0,0))),axis=0)
    col,start = np.nonzero(step.T==1)
    stop = np.nonzero(step.T==-1)[1]
    return col,start,stop


def _attached(block, torso):
    # An apparent overlap on the six face normals can hide an open shoulder seam.
    from .previs_exchange_hold import cross_gap
    x,r,h = block
    v,a,e = torso
    cross = np.stack([cross_gap(c,b,h,y,q,e) for c,b,y,q in zip(x,r,v,a)])
    return cross < -.003


def _spaced(blocks, neighbours):
    safe = np.ones(blocks[0][0].shape[:2],dtype=bool)
    for timeline,(x,r,h) in neighbours:
        for c,b,e in blocks:
            distance = np.linalg.norm(c[timeline,:,None]-x[:,None],axis=-1)
            ii,j,k = np.where(distance < np.linalg.norm(e)+np.linalg.norm(h,axis=-1)+.026)
            if len(ii):
                t = timeline[ii]
                gap = fold._separation((c[t,j],b[t,j],e),(x[ii,k],r[ii,k],h[k]))
                safe[t[gap<.014],j[gap<.014]] = False
    return safe


def _tracked(points, collar, camera, target, side, geometry, active, clock, fps, height, neighbours=()):
    arm = target[:,side:6:2]
    seen = np.isfinite(arm[:,:,0])
    if (np.mean(seen[:,2]) < .54 or np.mean(seen[:,1]) < .36
            or np.sum(active & seen[:,2]) < .7*fps or np.mean(active) < .4):
        return
    # Alternating raised and folded arms need a continuous path through feasible poses.
    args = points, collar, camera, side, geometry
    grid = np.stack(np.meshgrid([0.,-18.,18.], [0.,-14.,8.], [0.,16.,32.],
                                [0.,-10.,-20.], [0.,8.,-8.]),-1).reshape(-1,5)
    safe,dist,pix,other,blocks = _sweep(*args,np.broadcast_to(grid,(len(points),*grid.shape)))
    if np.mean(dist[:,0] < -.012) < .25:
        return
    legal,drift,delta = _screen(pix,other,target,side,height)
    # Keep measured arcs and clear sustained intersections over an exposure.
    penalty = np.maximum(.006-dist,0.)
    cost = (delta.mean(-1) + .035*np.linalg.norm(grid,axis=-1) + drift.sum(-1)*1.6
            + 300.*penalty + 16.*(dist<.002) + 100.*(~safe) + 10.*(~legal))
    spaced = _spaced(blocks,neighbours)
    cost[:,1:] += 300.*(~spaced[:,1:])
    cost[:,0] -= 100.*(~safe[:,0]) + 10.*(~legal[:,0])
    # Best path of small local rotations, constant on repeated exposures.
    edges = np.r_[0,np.flatnonzero(np.diff(clock))+1]
    cost = np.add.reduceat(cost,edges,axis=0)
    penalty = .33*((grid[:,None]-grid[None,:])**2).sum(-1)
    score = cost[0]
    path = []
    for step in cost[1:]:
        total = penalty + score[:,None]
        path.append(total.argmin(0))
        score = step + total.min(0)
    winner = [score.argmin()]
    for step in reversed(path):
        winner.append(step[winner[-1]])
    controls = grid[winner[::-1]]
    radius = max(3,int(.24*fps))
    kernel = np.hanning(2*radius+1)
    extended = np.pad(controls,((radius,radius),(0,0)),mode='edge')
    controls = np.stack([np.convolve(col,kernel/kernel.sum(),'valid') for col in extended.T],1)
    controls = controls[clock-clock[0]]
    scales = np.arange(20.,5.,-1.)/20.
    trial = np.concatenate((np.zeros((len(points),1,5)),controls[:,None]*scales[None,:,None]),1)
    close = np.convolve(seen[:,1:].any(1).astype(int),np.ones(1+2*int(fps*.2)),mode='same')>0
    for k in range(6):
        safe,dist,pix,other,blocks = _sweep(*args,trial)
        legal,drift,delta = _screen(pix,other,target,side,height)
        ok = safe & _spaced(blocks,neighbours) & (delta.max(-1)<9.) & (drift.max(-1)<4.)
        ok &= _attached(blocks[0],geometry[0][0])
        ok &= close[:,None] & (legal | ~legal[:,:1])
        allowed = ok | ~trial.any(2)
        if allowed.all():
            break
        weight = _fade(allowed,clock,max(4.,fps*.38))
        if k==0:
            # Nearest safe amplitude before fading through unsupported intervals.
            ceiling = np.max(weight[:,1:]*scales,axis=1)
            trial[:,1:] = controls[:,None]*np.minimum(ceiling[:,None],scales)[:,:,None]
        else:
            trial *= weight[:,:,None]
    safe,dist,pix,other,blocks = _sweep(*args,trial)
    legal,drift,delta = _screen(pix,other,target,side,height)
    safe &= _attached(blocks[0],geometry[0][0])
    safe |= ~trial.any(2)
    spaced = _spaced(blocks,neighbours)
    for i in range(1,len(scales)+1):
        if (safe[:,i].all() and np.max(delta[:,i])<9. and np.max(drift[:,i])<4.
                and np.mean(drift[:,i],axis=0).max()<1. and drift[:,i].mean()<.25
                and np.sum(dist[:,i]>.002) > np.sum(dist[:,0]>.002)+.6*fps
                and (legal[:,i]|~legal[:,0]).all() and np.all(close | ~trial[:,i].any(1))
                and np.all(spaced[:,i] | ~trial[:,i].any(1))):
            turns,joints = _turns(points,collar,geometry[0][0][1],side,trial[:,i:i+1])
            moved = np.stack(joints,axis=2)[:,0]
            if _steady(points[:,side:6:2],moved,arm,camera,fps,height):
                return trial[:,i]


def _choose(points, collar, camera, target, side, geometry, active, clock, fps, height, neighbours=()):
    grid = _trials()
    visible = np.isfinite(target[:,side+2:side+5:2,0]).any(1)
    if visible.sum() < .6*fps:
        return
    near = np.convolve(visible.astype(int),np.ones(1+2*int(.2*fps)),mode='same')>0
    active = active & near
    angles = np.broadcast_to(grid,(len(points),*grid.shape))
    args = points,collar,camera,side,geometry
    safe,_,pix,other,_ = _sweep(*args,angles)
    legal,_,_ = _screen(pix,other,target,side,height)
    weight = _fade(active[:,None]&safe&legal,clock,max(3.,fps*.26))
    angles = weight[:,:,None]*grid
    safe,dist,pix,other,blocks = _sweep(*args,angles)
    legal,drift,delta = _screen(pix,other,target,side,height)
    clear = dist>.002
    change = np.sum(drift,axis=-1)
    cost = delta.mean(-1)+.08*np.linalg.norm(angles,axis=-1)
    gain = 30.*clear-cost-2.*change
    col,start,stop = _intervals(weight>0.)
    def totals(a):
        sums = np.pad(a.cumsum(0),((1,0),(0,0)))
        return sums[stop,col]-sums[start,col]
    good = (totals(~(legal&safe))==0) & (totals(clear)>=.25*fps)
    good &= totals(change) <= .7*(stop-start)
    # A sparse wrist must not swing freely just because an elbow was detected.
    wrist = np.isfinite(target[:,4+side,0])[:,None]
    count = totals(np.broadcast_to(wrist,clear.shape))
    good &= totals(drift[:,:,2]) <= .8*count
    good &= (count >= (stop-start)/3.) | (totals(delta[:,:,2]>4.)==0)
    scores = np.where(good,totals(gain),-np.inf)
    controls = np.zeros((len(points),5))
    for j in np.argsort(-scores,kind='stable'):
        if scores[j]<=0.:
            break
        region = slice(start[j],stop[j])
        if col[j] and not controls[region].any() and _clear(blocks,neighbours,region,col[j]):
            controls[region] = angles[region,col[j]]
    if controls.any():
        return controls


def _steady(original, moved, target, camera, fps, height):
    from .previs_temporal_review import reversals
    old,new = (_project(camera,x) for x in (original,moved))
    extra = np.diff(new-old,axis=0)
    if (np.linalg.norm(extra,axis=-1).max()*fps > .23*height
            or np.linalg.norm(np.diff(moved-original,axis=0),axis=-1).max()*fps > 1.4):
        return False
    scores = [np.nan_to_num(reversals(target,x-target,fps)) for x in (old,new)]
    return np.all(scores[1] <= np.maximum(max(1.5,.005*height),scores[0]+.01))


def _fit(sample, index, template, first, contacts, collar, repeats, fps, size, require_direct=False):
    times = np.flatnonzero(sample['visible'][:,index])
    if len(times)<1.5*fps or np.any(np.diff(times)!=1):
        return {}
    mesh = sample['meshes'][times,index].copy()
    points = sample['points'][times,index].copy()
    source = sample['src'][times,index,5:11]
    target = source[:,:,:2].copy()
    seen = (source[:,:,2]>=.65)&(target>=0.).all(-1)&(target<size).all(-1)
    target[~seen] = np.nan
    if np.mean(seen[:,:2].any(1))<.4:
        return {}
    # Do not infer a standing audience from a horizontal or seated pose.
    if (np.min((points[:,:2,2]-points[:,6:8,2]).mean(1))<.32
            or (points[:,6:8,2]-points[:,10:12,2]).mean(1).min()<.53):
        return {}
    clock = st._clock(len(sample['visible']),repeats)[times]
    camera = sample['projection'][times]
    neighbours = _neighbours(sample,index,times,template)
    plans = {}
    for side in (0,1):
        active = np.isin(first+times,sorted(contacts[side]))
        if require_direct:
            active &= seen[:,side+2:side+5:2].any(1)
        if active.sum() < .6*fps:
            continue
        geom = _geometry(mesh,points,collar,template)
        controls = None
        if not require_direct and min(map(len,contacts)) >= .4*len(times):
            controls = _tracked(points,collar,camera,target,side,geom,active,clock,fps,size[1],neighbours)
        if controls is None:
            controls = _choose(points,collar,camera,target,side,geom,active,clock,fps,size[1],neighbours)
        if controls is None:
            continue
        turns,joints = _turns(points,collar,geom[0][0][1],side,controls[:,None])
        moved = np.stack(joints,axis=2)[:,0]
        if not _steady(points[:,side:6:2],moved,target[:,side:6:2],camera,fps,size[1]):
            continue
        # Update the other arm's obstacles and wrist order before its own fit.
        labels = template['weights'].argmax(1)
        for j in range(2):
            mask = labels==16+2*j+side
            offset = (mesh[:,mask]-points[:,None,2*j+side])@turns[j+1][:,0].swapaxes(-1,-2)
            mesh[:,mask] = joints[j]+offset
        points[:,side:6:2] = moved
        used = controls.any(1)
        plans[side] = list(map(int,first+times[used])), [r[used,0] for r in turns]
    return plans


def _eligible(item, cut, report, owned, locks, fps):
    from . import previs_finish_collision as finish
    _,rig,shot,actor = item
    if (str(shot['id'])!=cut or owned.get(rig.name) or locks.get(rig.name)
            or not fold.observer._background(shot,actor,edit=False)
            or any(rig.get(key) for key in ('octap_continuity_subject','octap_walk_support',
                                            'octap_previs_actor_segments','octap_previs_seat_actor'))
            or actor.get('continuity_segments') or rig.get('octap_block_preset')!='REFERENCE'
            or not finish._editable(rig) or not rig.animation_data or not rig.animation_data.action_slot):
        return
    tracks = list(map(str,actor.get('source_person_ids') or ()))
    roles = [row for row in shot['stage_roles']['actors'] if str(row['actor'])==str(actor['id'])]
    segment = int(rig['octap_previs_actor_segment'])
    rows = [row for row in roles if int(row['segment'])==segment]
    if (len(tracks)!=1 or len(rows)!=1 or list(map(str,rows[0]['tracks']))!=tracks
            or rows[0].get('support') not in (None,'unknown','standing')):
        return
    row = rows[0]
    if any(r is not row and tracks[0] in map(str,r['tracks']) for r in shot['stage_roles']['actors']):
        return
    if any(r is not row and r['last']>=row['first'] and r['first']<=row['last'] for r in roles):
        return
    hits = [r for r in report['contacts'] if rig.name in r['objects']]
    if not hits or any(r['kind']!='self' for r in hits):
        return
    frames = [{r['frame'] for r in hits if r.get('side')==s} for s in ('left','right')]
    if max(map(len,frames)) >= fps:
        return frames


def _prepare(scene, item, sample, index, template, first, contacts, fps, size):
    _,rig,shot,actor = item
    chains = []
    for side in ('left','right'):
        bones = [rig.pose.bones.get(side+'_'+key) for key in ('shoulder','upper_arm','forearm')]
        if (any(not b or not b.parent or b.constraints or b.rotation_mode!='QUATERNION' for b in bones)
                or bones[1].parent!=bones[0] or bones[2].parent!=bones[1]):
            return
        chains.append(bones)
    times = np.flatnonzero(sample['visible'][:,index])
    collar = []
    for tick in times:
        scene.frame_set(int(first+tick))
        collar.append([tuple(rig.matrix_world@bones[0].head) for bones in chains])
    plans = _fit(sample,index,template,first,contacts,np.asarray(collar),shot.get('repeated_exposures',()),
                 fps,size,bool(actor.get('raw_segments') or actor.get('gap_frames')))
    keys = {}
    for side,(frames,rotations) in plans.items():
        keys.update(fold._keys(scene,rig,frames,[rotations],[chains[side]]))
    return keys


def attempt(context, cast, data, cut, before, owned, locks):
    from . import previs_finish_collision as finish
    report = before[cut]
    fps = float(data['fps'])
    group = [item for item in cast if str(item[2]['id'])==cut]
    count = report['last']-report['first']+1
    if (data.get('block_model')!='REFERENCE' or report.get('unmeasured') or not 15<=fps<=60
            or not 2*fps<=count<=600 or count*len(group)>6000
            or any(item[0]!=group[0][0] for item in group)):
        return before,None
    scene = context.scene
    saved = scene.frame_current,scene.frame_subframe
    try:
        picks = {i:frames for i,item in enumerate(group)
                 if (frames:=_eligible(item,cut,report,owned,locks,fps))}
        if not picks:
            return before,None
        template = st.gap._resources(Path(st.gap.__file__).parent)[1]
        sample = st._samples(context,group,data,report['first'],report['last'])
        if not all(np.isfinite(x).all() for x in sample.values()):
            return before,None
        size = np.asarray([data['width'],data['height']])
        plans = {}
        for i,frames in picks.items():
            keys = _prepare(scene,group[i],sample,i,template,report['first'],frames,fps,size)
            if keys:
                plans[cut,group[i][1]] = keys
        if not plans:
            return before,None
        result,reason = finish._propose(context,cast,data,before,plans,'arm')
        record = dict(shot=cut, method='observed_moving_arms',objects=[rig.name for _,rig in plans])
        if reason:
            record['rollback'] = reason
        return result,record
    except (ValueError,KeyError,TypeError,IndexError,StopIteration,OSError,np.linalg.LinAlgError):
        return before,None
    finally:
        scene.frame_set(saved[0],subframe=saved[1])
