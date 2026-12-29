"""Small local metacarpal spread adjustments for already measured, weighted free hands."""
import numpy as np


def _skin(rig, parts, quantile=80):
    """Measure the weighted finger surface in the armature's rest space."""
    names = {bone.name for chain in parts for bone in chain}
    points = {name: [] for name in names}
    for obj in rig.children_recursive:
        if obj.type != 'MESH' or obj.find_armature() != rig:
            continue
        groups = {g.index:g.name for g in obj.vertex_groups if g.name in names}
        if not groups:
            continue
        transform = rig.matrix_world.inverted_safe() @ obj.matrix_world
        for v in obj.data.vertices:
            for group in v.groups:
                if group.group in groups and group.weight >= .34:
                    points[groups[group.group]].append(tuple(transform @ v.co))
    radii = np.zeros((4,3))
    for i,chain in enumerate(parts):
        for j,bone in enumerate(chain):
            if len(points[bone.name])<8:
                return
            xyz = np.asarray(points[bone.name])-np.asarray(bone.head_local)
            axis = np.asarray(bone.matrix_local.to_3x3())[:,1]
            axial = xyz @ axis
            radius = np.linalg.norm(xyz - np.outer(axial,axis), axis=1)
            band = (axial>.10*bone.length)&(axial<.93*bone.length)
            if band.sum()<5:
                band = (axial>-.22*bone.length)&(axial<1.20*bone.length)
            if band.sum()<5:
                return
            radii[i,j] = np.percentile(radius[band],quantile)
    return radii


def _rotation(x):
    """Quaternion array in Blender's scalar-first order."""
    x = x / np.maximum(1.e-9,np.linalg.norm(x,axis=-1,keepdims=True))
    w,a,b,c = np.moveaxis(x,-1,0)
    return np.stack((1-2*(b*b+c*c), 2*(a*b-c*w), 2*(a*c+b*w),
                     2*(a*b+c*w), 1-2*(a*a+c*c), 2*(b*c-a*w),
                     2*(a*c-b*w), 2*(b*c+a*w), 1-2*(a*a+b*b)),axis=-1).reshape(x.shape[:-1]+(3,3))


def _abduct(q, angles, normals):
    """Pre-rotate the knuckle in that bone's local coordinates. Leave flexion chains intact."""
    s = np.sin(angles[...,None]*.5)*normals
    c = np.cos(angles[...,None]*.5)
    u,v = q[...,:1],q[...,1:]
    return np.concatenate([c*u-(s*v).sum(axis=-1,keepdims=True), c*v+u*s+np.cross(s,v)],axis=-1)


def _chain(q, base, shafts, frames):
    local = frames @ _rotation(q) @ frames.swapaxes(-1,-2)
    rot = local[:,:,0]
    nodes = [np.broadcast_to(base,rot.shape[:-1])]
    for j in range(3):
        if j:
            rot = rot @ local[:,:,j]
        nodes.append(nodes[-1]+(rot @ shafts[:,j,:,None])[...,0])
    return np.stack(nodes,axis=2)


def _solve(nodes, normal, width, radius, confidence, ticks, repeats, locked):
    # Compare several stations on each middle and terminal phalanx. Different
    # bone lengths mean that the closest two stations can have different indices.
    n = len(nodes)
    fractions = np.array([0.,.33,.67,1.])
    shafts = np.diff(nodes, axis=2)
    points = (nodes[:,:,1:3,None]+shafts[:,:,1:,None]*fractions[:,None]).reshape(n,4,8,3)
    lever = (points-nodes[:,:,:1]) @ np.cross(width,normal)
    thickness = np.repeat(radius[:,1:],4,axis=1)
    gap = (thickness[:-1,:,None]+thickness[1:,None,:]) * 1.04
    dist = points[:,1:,None]-points[:,:-1,:,None]
    signed = dist @ width
    perp2 = np.maximum((dist*dist).sum(axis=-1)-signed**2,0.)
    near = (perp2<gap**2) & (signed>-gap*1.8)
    target = np.sqrt(np.maximum(gap**2-perp2,0.))
    left = lever[:,:-1,:,None]
    right = lever[:,1:,None,:]
    safe = (left>1.e-4)&(right>1.e-4)
    near &= safe
    if not near.any():
        return np.zeros((n,4))
    correction = np.zeros((n,4))
    cap = np.repeat(np.deg2rad(11.)*confidence[:,None],4,axis=1)
    cap[locked,0] = 0.
    den = np.maximum(left**2+right**2,1.e-9)
    # Project the largest violation for each pair onto both adjacent knuckles.
    for _ in range(10):
        for j in (1,0,2):
            residual = target[:,j]-signed[:,j]+left[:,j]*correction[:,j,None,None]-right[:,j]*correction[:,j+1,None,None]
            cost = np.where(near[:,j],np.maximum(residual,0.)/den[:,j],0.)
            win = np.argmax(cost.reshape(n,-1),axis=1)
            ix = np.arange(n)
            amount = cost[ix,win//8,win%8]
            correction[:,j] -= amount*left[ix,j,win//8,0]
            correction[:,j+1] += amount*right[ix,j,0,win%8]
            correction = np.clip(correction,-cap,cap)
    # Never smooth between unrelated runs or turn a held frame into a new observation.
    held = np.isin(ticks,repeats)
    held[0] = False
    held[1:] &= np.diff(ticks)==1
    owner = np.maximum.accumulate(np.where(held,0,np.arange(n)))
    distinct = np.flatnonzero(~held)
    a,b = distinct[:-1],distinct[1:]
    pairs = (ticks[b]-ticks[a]==b-a)&(confidence[a]>0)&(confidence[b]>0)
    a,b = a[pairs],b[pairs]
    change = correction[b]-correction[a]
    correction[a] += .12*change
    correction[b] -= .12*change
    correction = np.clip(correction,-cap,cap)
    fill = held & (confidence>0)
    correction[fill] = correction[owner[fill]]
    return correction


def _protect_steps(original, proposed, ticks, repeats, fps):
    """Roll back an exposure if restoring a pinched finger would break the original slew budget."""
    held = np.isin(ticks,repeats)
    held[0] = False
    held[1:] &= np.diff(ticks)==1
    owner = np.maximum.accumulate(np.where(held,0,np.arange(len(ticks))))
    ids = np.flatnonzero(~held)
    a,b = ids[:-1],ids[1:]
    adjacent = ticks[b]-ticks[a]==b-a
    def step(q):
        q = q/np.maximum(np.linalg.norm(q,axis=2,keepdims=True),1.e-8)
        return 2*np.arccos(np.clip(np.abs((q[a]*q[b]).sum(axis=2)),0.,1.))
    limit = np.maximum(step(original), np.deg2rad(35.)*30./max(1.,fps))
    for _ in range(8):
        bad = adjacent & (step(proposed)>limit+1.e-4).any(axis=1)
        if not bad.any():
            return proposed
        reset = np.isin(owner,np.r_[a[bad],b[bad]])
        proposed[reset] = original[reset]
    return original


def _samples(nodes, radii, steps=6):
    t = np.linspace(0., 1., steps)
    vector = np.diff(nodes[..., 1:, :], axis=-2)
    points = (nodes[..., 1:3, None, :] + vector[..., None, :] * t[:, None])
    return (points.reshape(*nodes.shape[:-2], 2*steps, 3),
            np.repeat(radii[:, 1:], steps, axis=-1))

def _gap(points, radius):
    delta = points[..., 1:, None, :, :] - points[..., :-1, :, None, :]
    thick = radius[1:, None, :] + radius[:-1, :, None]
    return np.linalg.norm(delta, axis=-1) / thick

def _turn(current, before, adjacent, frame, normal, width, sign, limit, budget, lever, axis):
    # Enumerate only MCP spread and small flexion. No roll variable, no redistribution to neighbours.
    spread, flex = np.mgrid[0:51,-40:41].reshape(2, -1)
    mask = spread**2 + flex**2 <= 50**2
    q = _abduct(current, np.deg2rad(.1*sign*spread[mask]), frame.T @ normal)
    q = _abduct(q, np.deg2rad(.1*flex[mask]), frame.T @ width)
    ok = (abs(q @ before) >= np.cos(.5*budget)) & (abs(q @ adjacent.T) >= np.cos(.5*limit)).all(1)
    if not ok.any():
        return
    q = q[ok]
    rot = frame @ (_rotation(q) @ _rotation(current).T) @ frame.T
    gain = (rot @ lever - lever) @ (sign*axis)
    return q[np.argmax(gain)]

def _residual_pair(original, result, nodes, frames, radii, normal, width, valid, locked, ticks, held, direct, fps, thumb_tip):
    if direct is None or not len(direct):
        return
    # Work from the existing protected solution, never treating interpolated positions as direct.
    basis = frames[:, 0]
    base = nodes[:, :, :1]
    old = _rotation(original)
    now = _rotation(result)
    rot = basis @ (now @ old.swapaxes(-1,-2)) @ basis.swapaxes(-1,-2)
    solved = base + (nodes - base) @ rot.swapaxes(-1,-2)
    points, radius = _samples(solved, radii)
    gap = _gap(points, radius)
    overlap = gap.min(axis=(-1,-2)) < .75
    exposed = np.flatnonzero(~held)
    left, middle, right = exposed[:-2], exposed[1:-1], exposed[2:]
    present = np.isin(ticks, direct) & valid
    # Require a direct sample and at least one independently observed neighbour.
    # Both neighbours must be fully tracked by the existing solver. Stay off held exposures.
    current = (right == middle+1) & (ticks[right]-ticks[left] == right-left)
    current &= present[middle] & (present[left] | present[right]) & valid[left] & valid[right]
    current &= (overlap[middle].sum(axis=1) == 1)
    current &= ~(overlap[left]|overlap[right]).any(axis=1)
    limit = np.deg2rad(34.95)*30./max(1.,fps)
    span = np.linalg.norm(base[0,-1,0]-base[0,0,0])
    forward = np.cross(width, normal)
    for a, t, b in zip(left[current], middle[current], right[current]):
        k = int(np.argmax(overlap[t]))
        if k == 0 and locked[t]:
            continue
        # Only repair a pair whose order the primary solve already restored.
        if (nodes[t,k+1,-1]-nodes[t,k,-1]) @ width >= 0:
            continue
        if np.min((solved[t,k+1,1:]-solved[t,k,1:]) @ width) <= 0:
            continue
        # An almost-extended free hand only. Exclude hooked fingers and thumb opposition.
        def clear_of_palm(pose):
            pair = pose[k:k+2]
            lengths = np.linalg.norm(np.diff(pair,axis=1),axis=-1).sum(axis=1)
            reach = (pair[:,-1]-pair[:,0]) @ forward
            if (reach < .80*lengths).any():
                return False
            axis = np.diff(pair,axis=1)
            delta = thumb_tip[t] - pair[:,:-1]
            u = (delta*axis).sum(2,keepdims=True) / np.maximum(1.e-9,(axis*axis).sum(2,keepdims=True))
            return np.linalg.norm(delta-axis*np.clip(u,0.,1.),axis=2).min() >= .36*span
        if not clear_of_palm(solved[t]):
            continue
        i, j = np.unravel_index(np.argmin(gap[t,k]), gap[t,k].shape)
        axis = points[t,k+1,j] - points[t,k,i]
        axis /= max(1.e-10, np.linalg.norm(axis))
        if axis @ width < .65:
            continue
        trial = result[t].copy()
        for finger, sign, station in ((k,-1.,i),(k+1,1.,j)):
            q = _turn(result[t,finger], original[t,finger], result[[a,b],finger],
                      basis[finger], normal, width, sign, limit, np.deg2rad(11.),
                      points[t,finger,station]-base[t,finger,0], axis)
            if q is None:
                break
            trial[finger] = q
        else:
            # Stop at the first clear step. Full spread can squeeze the outside neighbours.
            pair = slice(k,k+2)
            for weight in np.linspace(.05, 1., 20):
                test = result[t].copy()
                w = test[pair] + weight*(trial[pair]-test[pair])
                test[pair] = w / np.maximum(1.e-9,np.linalg.norm(w,axis=1,keepdims=True))
                rot = basis @ (_rotation(test) @ old[t].swapaxes(-1,-2)) @ basis.swapaxes(-1,-2)
                moved = base[t] + (nodes[t] - base[t]) @ rot.swapaxes(-1,-2)
                if ((np.diff(moved[..., -1, :],axis=0) @ width) <= 0).any():
                    continue
                clear = _gap(*_samples(moved, radii, steps=21))
                if clear.min() >= 1.01 and clear_of_palm(moved):
                    result[t] = test
                    break



def _collapsed(rows, direct, side, indices, repeats, fps):
    """Require an isolated failure of anatomical span flanked by two real samples per side."""
    seen = set(direct)
    repeated = set(repeats)
    widths = {}
    for tick, which, score, _, world in rows:
        if which != side or score < .55 or tick not in seen or tick in repeated or tick+1 in repeated:
            continue
        p = np.asarray(world, float)
        if p.shape != (21, 3) or not np.isfinite(p).all():
            continue
        ray = p[[5, 9, 13, 17]].mean(0) - p[0]
        length = np.linalg.norm(ray)
        if length > 1.e-6:
            widths[tick] = np.linalg.norm(p[5]-p[17])/length
    times = sorted(widths)
    spans = []
    for i in range(2, len(times)-2):
        t = times[i]
        if widths[t] >= .22:
            continue
        window = times[i-2:i+3]
        refs = [widths[j] for j in window if j != t]
        if min(refs) < .4 or min(refs) < .6*max(refs) or widths[t] >= .32*min(refs):
            continue
        if max(np.diff(window)) > max(2, round(.1*fps)) or window[-1]-window[0] > max(5, round(.23*fps)):
            continue
        ticks = np.asarray(indices)
        where = np.searchsorted(ticks, window)
        if (where[-1] < len(ticks) and np.array_equal(ticks[where], window)
                and where[-1]-where[0] == window[-1]-window[0]
                and not repeated.intersection(range(window[0],window[-1]+1))):
            spans.append(tuple(where[1:4]))
    return spans


def _bridge(spans, original, result, nodes, frames, radii, normal, width, valid, locked, fps, thumb_tip, envelope):
    """Fill only ambiguous proximal directions on a known hand. Preserve the observed wrist and pinch."""
    basis = frames[:,0]
    forward = np.cross(width, normal)
    step = np.deg2rad(34.95)*30./max(1.,fps)
    def close(a,b,limit):
        return (abs((a*b).sum(axis=-1)) >= np.cos(.5*limit)).all()
    for a,t,b in spans:
        if not valid[a:b+1].all() or locked[a:b+1].any():
            continue
        root = nodes[t,:,:1]
        span = np.linalg.norm(root[-1]-root[0])
        def pose(q):
            rot = basis @ (_rotation(q) @ _rotation(original[t]).swapaxes(-1,-2)) @ basis.swapaxes(-1,-2)
            return root+(nodes[t]-root) @ rot.swapaxes(-1,-2)
        current = pose(result[t])
        gap = _gap(*_samples(current,radii,steps=21)).min(axis=(1,2))
        if gap[0] < 1.01 or (gap[1:] < .75).sum() != 1:
            continue
        def clear(p):
            if np.min(np.diff(p[:,-1],axis=0) @ width) <= 0:
                return False
            axis = np.diff(p,axis=1)
            reach = (p[:,-1]-p[:,0]) @ forward
            if (reach < .80*np.linalg.norm(axis,axis=2).sum(axis=1)).any():
                return False
            delta = thumb_tip[t]-p[:,:-1]
            u = (delta*axis).sum(2,keepdims=True)/np.maximum(1.e-9,(axis*axis).sum(2,keepdims=True))
            return np.linalg.norm(delta-axis*np.clip(u,0.,1.),axis=2).min() >= .36*span
        if not clear(current):
            continue
        # Keep half of the current measurement. The other half comes from the two
        # same-hand anchors before clearance, interpolated at the original exposure time.
        k = int(np.argmin(gap))
        if (nodes[t,k+1,-1]-nodes[t,k,-1]) @ width >= 0.:
            continue
        pair = slice(k,k+2)
        left, right = original[a,pair], original[b,pair]
        if not close(left,right,min((b-a)*step,np.pi/2)):
            continue
        def mix(x,y,alpha):
            y = np.where((x*y).sum(axis=-1,keepdims=True)<0.,-y,y)
            q = x+(y-x)*alpha
            return q/np.maximum(1.e-9,np.linalg.norm(q,axis=-1,keepdims=True))
        kept = original[t].copy()
        kept[pair] = mix(kept[pair],mix(left,right,(t-a)/(b-a)),.5)
        budget = np.deg2rad(11.)
        if not close(kept,original[t],budget):
            continue
        measured = pose(kept)
        spacing = np.diff(root[:,0],axis=0) @ width
        if ((np.diff(measured[:,-1],axis=0) @ width) < -spacing).any():
            continue
        # Isolate the replacement. Never spread the suspect observation to a good neighbour.
        correction = _solve(measured[None],normal,width,envelope,np.ones(1),np.array([0]),(),np.ones(1,bool))
        trial = _abduct(kept,correction[0],basis.swapaxes(-1,-2) @ normal)
        trial[0] = result[t,0]
        if not close(trial[1:],kept[1:],budget+1.e-7) or not close(trial,result[t],budget):
            continue
        if not close(trial,result[[t-1,t+1]],step):
            continue
        moved = pose(trial)
        if clear(moved) and _gap(*_samples(moved,envelope,steps=21)).min() >= 1.01:
            result[t] = trial


def separate(rig, parts, channels, track, indices, fps, repeats=(), slew=None, *, direct=None, collapsed=()):
    """Use only complete, already animated non-thumb chains from one tracked hand."""
    chains = parts[1:]
    if len(chains)!=4 or len(track)<max(5,.16*fps) or len(indices)<5:
        return 0
    if any(len(chain)!=3 or any(not b or b.name not in channels for b in chain)
           or any(chain[j].parent!=chain[j-1] for j in (1,2)) for chain in chains):
        return 0
    root = chains[0][0].parent
    if not root or any(chain[0].parent!=root for chain in chains):
        return 0
    base = np.array([chain[0].head_local[:] for chain in chains])
    across = base[3]-base[0]
    normal = np.cross(base.mean(0)-np.array(root.head_local[:]), across)
    spread = np.linalg.norm(across)
    if np.linalg.norm(normal)<1.e-8 or spread<1.e-5:
        return 0
    width = across/spread
    normal /= np.linalg.norm(normal)
    spacing = np.diff(base,axis=0)@width
    if np.min(spacing)<.14*spread or np.max(spacing)>.53*spread:
        return 0
    radii = _skin(rig, chains)
    if radii is None or not np.isfinite(radii).all() or np.any(radii[:,1:] < .04*spread) or np.any(radii[:,1:] > .30*spread):
        return 0
    ticks = np.asarray(indices)
    confidence = np.array([float(track[t][1]) if t in track else 0. for t in range(len(indices))])
    confidence = np.clip(confidence,0.,1.)
    frames = np.array([[np.asarray(b.matrix_local.to_3x3()) for b in c]for c in chains])
    shafts = np.array([[np.asarray((c[j+1].head_local if j<2 else b.tail_local)-b.head_local)
                        for j,b in enumerate(c)] for c in chains])
    q = np.stack([channels[b.name][:,3:7] for c in chains for b in c],axis=1).reshape(len(indices),4,3,4)
    if not np.isfinite(q).all():
        return 0
    nodes = _chain(q, base, shafts, frames)
    # A digit already displaced across an entire neighbour is ambiguous. Do
    # not drag a fingertip through the adjacent distal segment on that frame.
    crossed = ((np.diff(nodes[:,:,-1],axis=1)@width) < -spacing).any(axis=1)
    confidence[crossed] = 0.
    # Protect index/thumb contact independently of the four-finger solve.
    thumb = parts[0]
    if len(thumb)!=3 or any(not b or b.name not in channels for b in thumb):
        return 0
    thumb_frames = np.array([np.asarray(b.matrix_local.to_3x3()) for b in thumb])
    thumb_shafts = np.asarray([np.asarray(b.tail_local-b.head_local) for b in thumb])
    thumb_q = np.stack([channels[b.name][:,3:7] for b in thumb],axis=1)
    start = np.asarray(thumb[0].head_local)
    thumb_tip = _chain(thumb_q[:,None],start[None],thumb_shafts[None],thumb_frames[None])[:,0,-1]
    delta = thumb_tip[:,None]-nodes[:,0,:3]
    axis = np.diff(nodes[:,0],axis=1)
    u = (axis*delta).sum(2,keepdims=True)/np.maximum(1.e-9,(axis*axis).sum(2,keepdims=True))
    locked = np.linalg.norm(delta-axis*np.clip(u,0.,1.),axis=2).min(axis=1)<.36*spread
    # The thumb may still have a separate observed value on an exposure that
    # the final bake will hold. One protected member protects the whole group.
    held = np.isin(ticks,repeats)
    held[0] = False
    held[1:] &= np.diff(ticks)==1
    owner = np.maximum.accumulate(np.where(held,0,np.arange(len(ticks))))
    np.logical_or.at(locked,owner,locked.copy())
    np.minimum.at(confidence,owner,confidence.copy())
    locked = locked[owner]
    confidence = confidence[owner]
    diff = _solve(nodes, normal, width, radii, confidence, ticks, repeats, locked)
    if np.max(np.abs(diff))<1.e-4:
        return 0
    local = frames[:,0].swapaxes(1,2)@normal
    result = _abduct(q[:,:,0],diff,local)
    valid = (confidence>0)&np.isfinite(result).all(axis=(1,2))
    for k,chain in enumerate(chains):
        values = result[:,k]
        if slew is not None:
            values = slew(values,valid,fps,indices=indices,repeats=repeats)
            if k==0:
                values[locked] = q[locked,0,0]
        result[:,k] = values
    original = q[:,:,0]
    result[~valid] = original[~valid]
    result[valid & held] = result[owner[valid & held]]
    result = _protect_steps(original,result,ticks,repeats,fps)
    if result is not original:
        _residual_pair(original, result, nodes, frames, radii, normal, width,
                       valid & (confidence == 1.), locked, ticks, held, direct, fps, thumb_tip)
        if collapsed and direct is not None:
            # For incomplete spans also check the outer skin of the same rig.
            envelope = _skin(rig, chains, quantile=90)
            if envelope is not None and np.isfinite(envelope).all():
                _bridge(collapsed, original, result, nodes, frames, radii, normal, width,
                        valid & (confidence == 1.), locked, fps, thumb_tip, envelope)
    if not np.isfinite(result).all():
        return 0
    for k,chain in enumerate(chains):
        channels[chain[0].name][valid,3:7] = result[valid,k]
    return int(np.count_nonzero(valid & (np.max(np.abs(result-original),axis=(1,2))>1.e-5)))
