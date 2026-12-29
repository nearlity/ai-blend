"""Keep a measured shaft outside the carrier while preserving the wrist IK.

This is a generation-only pass. The grip, forearm and canopy use the same
translation and existing pole target. Camera and grip timing stay intact.
A measured downward exit can continue the upper arm rotation in FK.
"""
from pathlib import Path

import numpy as np

from . import previs_observer_arms as arms
from . import previs_prop_fit as fit
from . import previs_prop_pattern as pattern
from . import previs_stationary_clearance as st
from .previs_temporal_review import reversals


def _eligible(shot, row, data):
    if (data.get('block_model')!='REFERENCE' or data.get('motion_profile')!='SIMPLIFIED'
            or data.get('held_prop_mode')!='AUTO' or any(data.get('cast_signature') or ())
            or len(shot.get('held_props',()))!=1 or shot.get('contact_groups')
            or not pattern.active(shot,row)):
        return False
    actor = shot['actors'][0]
    if (str(actor['id'])!=str(row['actor']) or len(actor.get('source_person_ids',()))!=1
            or list(map(str,actor['source_person_ids']))!=list(map(str,row.get('tracks',())))
            or any(actor.get(k) for k in ('manual','raw_segments','inferred_partner_range',
                                          'seat_event','continuity_segments','hand_supports','support'))):
        return False
    rate = float(data['fps'])
    shaft = np.asarray(row['evidence']['pattern_fit']['shaft'],float)
    return (15.<=rate<=60. and 3.*rate<=shot['end']-shot['first']<=1200
            and row['first']==shot['first']+1 and row['last']<=shot['end']
            and shaft.ndim==2 and shaft.shape[1]==6 and np.isfinite(shaft).all()
            and len(shaft)>=rate and shaft[0,0]>=row['first'] and shaft[-1,0]<=row['last']
            and np.all(np.diff(shaft[:,0])>0) and np.ptp(shaft[:,1])>18.
            and shaft[-1,0]-shaft[0,0]>2.*rate)


def _unit(a):
    return a/np.maximum(1.e-8,np.linalg.norm(a,axis=-1,keepdims=True))


def _dot(a,b):
    return np.sum(a*b,axis=-1)


def _mul(a,b):
    return (a@b[...,None])[...,0]


def _rotate(axis,angle):
    cross = np.cross(_unit(axis)[...,None,:],np.eye(3)).swapaxes(-1,-2)
    return np.eye(3)+np.sin(angle)[...,None,None]*cross+(1.-np.cos(angle))[...,None,None]*(cross@cross)


def _turn(old,new,angle):
    a,b = _unit(old),_unit(new)
    align = _rotate(np.cross(a,b),np.arccos(_dot(a,b).clip(-1.,1.)))
    return _rotate(b,angle)@align


def _project(p,x):
    q = np.einsum('nij,n...j->n...i',p[:,:,:3],x)+p[:,:,3].reshape((len(x),)+(1,)*(x.ndim-2)+(3,))
    if np.min(q[...,2])<=.01:
        raise ValueError('behind camera')
    return q[...,:2]/q[...,2:]


def _geometry(mesh,points,template,side):
    # The box fit uses just the evaluated shell and the upper-arm pivots.
    origin,basis,_,_,parts,_ = arms._geometry(mesh,points,points[:,:2],template)
    labels = template['weights'].argmax(1)
    c,r,e = st.gap._bounds(mesh,template)
    boxes = {int(tag):(c[:,i],r[:,i],e[i]) for i,tag in enumerate(np.unique(labels))}
    center,orientation,h = parts[side][0]
    boxes['distal'] = origin+(center[:,None]@basis)[:,0],orientation@basis,h
    return boxes


def _sweep(side, boxes, points, shift, turn, axis, head, camera):
    s,e,w = points[:,side:6:2].transpose(1,0,2)
    start = s[:,None]
    original = (w-s)[:,None]
    reach = original+shift
    a = np.linalg.norm(e-s,axis=1)[:,None]
    b = np.linalg.norm(w-e,axis=1)[:,None]
    old = np.linalg.norm(original,axis=2)
    length = np.linalg.norm(reach,axis=2)
    if np.min(length)<.01:
        raise ValueError('degenerate wrist')
    def alpha(l,r,d):
        return np.arccos(np.clip((d*d+l*l-r*r)/(2*d*l),-1.,1.))

    rotation = _turn(original,reach,turn)
    hinge = np.cross(original,(e-s)[:,None])
    upper = rotation@_rotate(hinge,alpha(a,b,length)-alpha(a,b,old))
    fore = rotation@_rotate(hinge,alpha(b,a,old)-alpha(b,a,length))
    elbow = start+_mul(upper,(e-s)[:,None])
    hand = w[:,None]+shift

    def pose(key,rot,base,pivot):
        x,r,h = boxes[key]
        return base+_mul(rot,(x-pivot)[:,None]),r[:,None]@rot.swapaxes(-1,-2),h if h.ndim==1 else h[:,None]

    def gap(block,tag):
        c,r,h = boxes[tag]
        return arms._separation(block,(c[:,None],r[:,None],h))

    def skull(block):
        return np.linalg.norm(np.maximum(0.,np.abs(_mul(block[1],head[:,None]-block[0]))-block[2]),axis=-1)

    top = pose(16+side,upper,start,s)
    cut = pose('distal',upper,start,s)
    lower = pose(18+side,fore,elbow,e)
    core = np.minimum(gap(cut,0),gap(lower,0))
    neighbour = np.minimum.reduce([gap(x,j) for x in (top,lower) for j in (1,2,17-side,19-side)])
    neighbour = np.minimum(neighbour,np.minimum(skull(top),skull(lower))-.134)
    # Distances here only rank the trials. Actual mesh intersections veto the result.
    c,r,h = boxes[0]
    rod = hand[:,:,None]+axis[:,None,None]*np.linspace(.039,.80,23)[None,None,:,None]
    delta = (rod-top[0][:,:,None])@top[1].swapaxes(-1,-2)
    pole = np.linalg.norm(np.maximum(0.,np.abs(delta)-top[2]),axis=3).min(2)
    rod = hand[:,:,None]+axis[:,None,None]*np.linspace(-.06,.65,33)[None,None,:,None]
    local = (rod-c[:,None,None])@r[:,None].swapaxes(-1,-2)
    body = np.linalg.norm(np.maximum(0.,np.abs(local)-h),axis=3).min(2)
    above = _dot(head[:,None]-hand,axis[:,None])
    radial = np.linalg.norm(head[:,None]-hand-axis[:,None]*above[:,:,None],axis=2)
    skull_gap = np.hypot(radial,np.maximum(0.,-.05-above))
    brim = np.hypot(np.maximum(.56-above,0.),np.maximum(radial-.55,0.))
    risk = (np.maximum(.01-neighbour,0.)+np.maximum(gap(top,0)+.005,0.)
            +np.maximum(.023-pole,0.)+np.maximum(.03-body,0.)
            +np.maximum(.16-skull_gap,0.)+np.maximum(.15-brim,0.)
            +np.maximum(.16-length,0.)+np.maximum(length-.94*(a+b),0.))
    return core,risk,pole,elbow,_project(camera,elbow),_project(camera,hand)


def _path(options,loss,rate):
    # The zero option preserves both curves. End there before the release.
    loss[-max(2,round(.30*rate)):,1:] += 2000.
    norm = (options[:,None]-options[None,:])/np.array([14.,.4,.06])
    cost = 76.*np.sum(norm*norm,axis=2)*(rate/30.)
    track = []
    state = np.zeros(len(options))
    for row in loss:
        before = state[:,None]+cost
        track.append(before.argmin(0))
        state = row+before.min(0)
        state -= state.min()
    path = []
    end = state.argmin()
    for link in reversed(track):
        path.append(end)
        end = link[end]
    return fit.smooth(options[path[::-1]],rate*.1333)


def _solve(sample,template,side,frames,handles,axis,pole,contacts,size,rate):
    n = len(frames)
    mesh = sample['meshes'][:n,0]
    points = sample['points'][:n,0]
    src = sample['src'][:n,0]
    camera = sample['projection'][:n]
    view = sample['camera'][:n]
    valid = (src[:,:,2]>=.65)&(src[:,:,:2]>=0.).all(-1)&(src[:,:,:2]<size).all(-1)
    witness = valid[:,7+side]&valid[:,9+side]
    if witness.sum()<.5*n or contacts.sum()<.3*n:
        return
    elbow_obs = np.where(valid[:,7+side,None],src[:,7+side,:2],np.nan)
    labels = template['weights'].argmax(1)
    head = mesh[:,labels==15].mean(1)
    boxes = _geometry(mesh,points,template,side)
    orientation = view[:,:3,:3]
    side_view = np.abs(_dot(boxes[0][1][:,0],orientation[:,:,2]))
    if np.ptp(side_view)<.35:
        return
    sign = 1-2*side
    shoulder,elbow,wrist = points[:,side:6:2].transpose(1,0,2)
    transpose = orientation.swapaxes(-1,-2)
    old = _mul(transpose,wrist-view[:,:3,3])
    rays = _mul(np.linalg.inv(camera[:,:,:3]),np.c_[handles,np.ones(n)])
    target = _mul(transpose,rays)*(-old[:,2:3])-old
    # After the tip leaves the crop its extrapolated position is unreliable.
    # Bound the grip adjustment while IK still holds the shaft.
    target *= np.minimum(1.,.125/np.maximum(1.e-6,np.linalg.norm(target,axis=1)))[:,None]
    slope = old/old[:,2:3]
    outline = np.max(sign*_project(camera,mesh[:,labels==0])[:,:,0],axis=1)
    options = np.stack(np.meshgrid([0.,14.,24.,32.,40.,47.,54.,61.],[0.,.15,.36,.75],
                                    [0.,.05,.1,.15,-.06,-.12,-.16]),axis=-1).reshape(-1,3)
    pixels = 720./size[1]
    def trials(idx,g):
        local = target[idx,None]*g[:,:,1:2]+slope[idx,None]*g[:,:,2:3]
        shift = local@transpose[idx]
        subset = {k:(x[idx],r[idx],h if h.ndim==1 else h[idx]) for k,(x,r,h) in boxes.items()}
        return _sweep(side,subset,points[idx],shift,np.deg2rad(sign*g[:,:,0]),axis[idx],head[idx],camera[idx])

    costs = []
    for lo in range(0,n,64):
        idx = slice(lo,min(lo+64,n))
        core,risk,_,moved,fore,hand = trials(idx,np.broadcast_to(options,(len(points[idx]),*options.shape)))
        error = np.linalg.norm(fore-elbow_obs[idx,None],axis=2)*pixels
        diff = np.nan_to_num(error-error[:,:1])
        grip = np.linalg.norm(hand-handles[idx,None],axis=2)*pixels
        swing = np.linalg.norm(moved-elbow[idx,None],axis=2)
        motion = np.linalg.norm(fore-fore[:,:1],axis=2)*pixels
        loss = (.48*diff+.85*(grip-grip[:,:1])+.14*motion+110.*swing
                +10.*(options[None,:,2]/.14)**2)
        loss += (3000.*np.maximum(.009-core,0.)+np.clip((.008-core)*5200.,0.,52.)
                 +5.*np.maximum(diff-12.,0.)+np.minimum(3000.,5.e5*risk*risk))
        loss += ((~contacts[idx,None])&(core<np.minimum(.002,core[:,:1]-.0001)))*1000.
        # A far-side grip that disappears inside the torso is an incorrect fit.
        profile = np.clip((side_view[idx,None]-.24)/.30,0.,1.)
        outside = (sign*hand[:,:,0]-outline[idx,None])*pixels
        loss += profile*np.maximum(.87*np.maximum(outside[:,:1],0.)-outside-3.,0.)*4.
        loss += (1.-profile)*np.maximum(np.abs(fore[:,:,0]-fore[:,:1,0])*pixels-28.,0.)*.8
        costs.append(loss)
    controls = _path(options,np.concatenate(costs),rate)
    _,_,distance,_,_,_ = trials(slice(None),controls[:,None])
    # A smoothed change of depth can still clip the upper arm between two
    # valid states. Lift the whole grip briefly, leaving the shaft angle alone.
    rise = fit.smooth((distance[:,0]<.027).astype(float),.1333*rate)
    local = target*controls[:,1:2]+slope*controls[:,2:3]
    local[:,1] += .051*np.minimum(1.,1.6*rise)
    shift = _mul(orientation,local)
    shift[-1] = 0.
    controls[-1] = 0.
    line = wrist-shoulder
    rotation = _turn(line,line+shift,np.deg2rad(sign*controls[:,0]))
    candidate = shoulder+_mul(rotation,pole-shoulder)
    if (np.linalg.norm(shift,axis=1).max()>.19 or np.linalg.norm(np.diff(shift,axis=0),axis=1).max()*rate>.85
            or np.linalg.norm(shift[-1])>.001 or np.linalg.norm(candidate[-1]-pole[-1])>.002):
        return
    return shift,candidate


def _surface(mesh,controls,labels,graph):
    from mathutils.bvhtree import BVHTree
    root = controls['root']
    mesh.data.calc_loop_triangles()
    faces = np.asarray([tuple(t.vertices) for t in mesh.data.loop_triangles],dtype=int)
    if not len(faces) or len(mesh.data.vertices)!=len(labels) or np.any(np.ptp(labels[faces],axis=1)):
        raise ValueError('unknown body')
    parts = {}
    for role,obj in controls.items():
        if not role.startswith('piece'):
            continue
        if (obj.type!='MESH' or obj.parent!=root or obj.constraints
                or any(m.type not in ('SOLIDIFY','BEVEL') for m in obj.modifiers)):
            raise ValueError('custom prop')
        obj = obj.evaluated_get(graph)
        obj.data.calc_loop_triangles()
        matrix = np.asarray(obj.matrix_local)
        points = np.asarray([tuple(v.co) for v in obj.data.vertices])
        vertices = points@matrix[:3,:3].T+matrix[:3,3]
        parts[role] = BVHTree.FromPolygons(vertices.tolist(),
                      [tuple(t.vertices) for t in obj.data.loop_triangles],all_triangles=True)
    if not parts:
        raise ValueError('missing prop')
    return faces,labels[faces[:,0]],parts


def _read(context,item,data,row,controls,surface,*,end=None):
    from mathutils.bvhtree import BVHTree
    from .previs_finish_collision import _distal_arm_hit
    camera,rig,shot,_ = item
    sample = st._samples(context,[item],data,row['first'],end or row['last'])
    if not sample['visible'].all() or not all(np.isfinite(x).all() for x in sample.values()):
        raise ValueError('incomplete carrier')
    faces,tags,parts = surface
    hand = row['hands'][0]
    index = ('left','right').index(hand)
    top,lower = 16+index,18+index
    root = controls['root']
    poles = []
    poses = []
    issues = set()
    for i,body in enumerate(sample['meshes'][:,0]):
        context.scene.frame_set(row['first']+i)
        if context.scene.camera!=camera:
            raise ValueError('camera changed')
        matrix = np.asarray(root.matrix_world)
        poles.append(tuple(controls['pole0'+hand].matrix_world.translation))
        poses.append(matrix.copy())
        points = (body-matrix[:3,3])@matrix[:3,:3]
        tree = BVHTree.FromPolygons(points.tolist(),faces.tolist(),all_triangles=True)
        for a,b in tree.overlap(tree):
            x,y = tags[a],tags[b]
            if x not in (top,lower) or y in (top,lower) or (i,x,y) in issues:
                continue
            if x==top and y==0 and not _distal_arm_hit(rig,hand,hand+'_upper_arm','hips',
                                                       body[faces[a]],body[faces[b]]):
                continue
            issues.add((i,x,y))
        if row['first']+i>row['last']:
            continue
        for role,part in parts.items():
            # On the reference block the entire palm belongs to the forearm.
            for _,face in part.overlap(tree):
                if tags[face]!=lower:
                    issues.add((i,role,tags[face]))
    n = row['last']-row['first']+1
    sample.update(pose=np.asarray(poses[:n]),pole=np.asarray(poles[:n]),issues=issues)
    return sample


def _accept(before,after,side,shaft,size,rate):
    if (not after['issues']<before['issues']
            or not np.array_equal(before['projection'],after['projection'])
            or not np.array_equal(before['roots'],after['roots'])):
        return False
    upper = {16+side,18+side}
    def depth(sample):
        return {frame for frame,tag,k in sample['issues'] if tag in upper and k==0}
    if len(depth(before))-len(depth(after))<.5*rate:
        return False
    camera = before['projection']
    measured = before['src'][:len(camera),0,7+side:10+side:2]
    reference = measured[:,:,:2].copy()
    reference[(measured[:,:,2]<.65)|(reference<0.).any(-1)|(reference>=size).any(-1)] = np.nan
    scores = []
    for sample in (before,after):
        joints = sample['points'][:,0,side+2:side+5:2]
        grip = sample['pose'][:,:3,3]
        if np.linalg.norm(joints[:,1]-grip,axis=1).max()>.002:
            return False
        ray = _project(camera,grip)
        direction = _unit(_project(camera,grip+.6*sample['pose'][:,:3,2])-ray)
        idx = shaft[:,0].astype(int)
        line = np.abs(_dot(np.c_[direction[idx,1],-direction[idx,0]],shaft[:,2:4]-ray[idx]))
        error = _project(camera,joints)-reference
        jitter = np.nan_to_num(reversals(reference,error,rate))
        scores.append((np.nanmedian(np.linalg.norm(error,axis=2),axis=0),
                       np.percentile(line,[50,90]),jitter))
    (err,prior,shake),(changed,now,trial) = scores
    return (np.all(changed<=err+.005*size[1]) and np.all(now<=prior+.001*size[1])
            and np.all(trial<=np.maximum(max(1.5,.005*size[1]),shake+.01)))


def _write(obj,values,first,history):
    from .compat import action_curves
    ad = obj.animation_data
    original = ad.action
    slot = list(original.slots).index(ad.action_slot)
    trial = original.copy()
    history.append((obj,original,slot,trial))
    ad.action = trial
    ad.action_slot = trial.slots[slot]
    curves = [f for f in action_curves(trial,ad.action_slot,require_slot=True) if f.data_path=='location']
    if len(curves)!=3 or any(f.modifiers or f.lock or f.mute for f in curves):
        raise ValueError('protected controls')
    # Preserve the original knots, including the untouched release.
    pins = {round(k.co.x)-first for f in curves for k in f.keyframe_points}
    keep = np.asarray(fit.sparse(values,.00065,pins))
    for f in curves:
        keys = f.keyframe_points
        keys.clear()
        keys.add(len(keep))
        keys.foreach_set('co',np.c_[keep+first,values[keep,f.array_index]].astype('f').ravel())
        for key in keys:
            key.interpolation = 'LINEAR'
        f.update()
    trial.update_tag()
    return len(keep)


def _lost_wrist(src, size, rate, n, shaft):
    """Only complete a downward motion with a measured grip and no return."""
    if not (rate*.8 < n and rate*.2 < len(src)-n < 3.*rate):
        return
    seen = (src[:,2]>=.65)&(src[:,:2]>=0.).all(1)&(src[:,:2]<size).all(1)
    ticks = np.flatnonzero(seen)
    if not len(ticks):
        return
    mark = ticks[-1]
    tail = ticks[ticks>=mark-rate]
    if (not .65*rate<n-mark<3.*rate or len(tail)<.4*rate or mark<rate
            or mark-tail[0]<.5*rate or np.max(np.diff(tail))>.32*rate
            or shaft[-1,0]>=mark-.7*rate or src[mark,1]<.95*size[1]
            or np.ptp(src[tail,0])>.09*size[0]):
        return
    y = src[tail,1]
    if y[-1]-y[0]>.105*size[1] and (np.maximum.accumulate(y)-y).max()<.024*size[1]:
        return mark


def _departure(sample, template, side, mark, rate):
    """Use the torso frame to carry the shoulder clearance into the FK tail."""
    n = len(sample['pose'])
    # Restrict the box sweep to an interval containing the attack and release.
    first = max(0,mark-round(.85*rate))
    clip = np.arange(first,len(sample['points']))
    mesh = sample['meshes'][first:,0]
    points = sample['points'][first:,0]
    sh,el,wr = points[:,side:6:2].transpose(1,0,2)
    boxes = _geometry(mesh,points,template,side)
    center,basis,width = boxes[0]
    x,y,z = basis.transpose(1,0,2)
    sign = 1-2*side
    x = x*sign
    u = wr-el
    camera = sample['camera'][first:]
    if (np.max(_dot(x,camera[:,:3,2]))>-.70 or np.min(_dot(z,camera[:,:3,1]))<.72
            or np.max(_dot(_unit(el-sh),z))>-.80 or np.max(_dot(_unit(u),z))>-.22):
        return
    # Find the smallest shoulder lift that clears the distal sleeve. Limit
    # angular speed on both sides of each peak before smoothing the envelope.
    turn = _rotate(y[:,None],-sign*np.deg2rad(np.arange(31.)))
    c,r,h = boxes['distal']
    arm = _mul(turn,(c-sh)[:,None])
    gap = (_dot(arm,x[:,None])+_dot(sh-center,x)[:,None]
           -_dot(np.abs(_mul(r[:,None]@turn.swapaxes(-1,-2),x[:,None])),h[:,None])-width[0])
    if not np.all(np.any(gap>=.005,axis=1)):
        return
    need = np.argmax(gap>=.005,axis=1)
    angle = fit.smooth((need[:,None]-np.abs(clip[:,None]-clip[None,:])*48./rate).max(0)+1.,.10*rate)

    def ease(t):
        t = np.clip(t,0.,1.)
        return t*t*(3.-2.*t)

    # A folded forearm twists the upper block. Widen the clearance while
    # lowering the grip, then blend to a rigid turn before the IK handoff.
    gain = ease((clip-mark+.66*rate)/(.55*rate))
    base = _dot(el-sh,x)
    length = np.hypot(base,_dot(el-sh,z))
    if np.min(length)<=width[0]:
        return
    bound = np.rad2deg(np.arcsin(.89*width[0]/length)-np.arctan2(base,-_dot(el-sh,z)))
    blend = ease((clip-mark+.10*rate)/(.32*rate))*ease((n-clip)/(.65*rate))
    alpha = (angle+np.maximum(0.,bound-angle)*blend)*gain
    rot = _rotate(y,-sign*np.deg2rad(alpha))
    elbow = sh+_mul(rot,el-sh)
    reach = _dot(elbow-sh,x)
    lat = _dot(u,x)
    deep = _dot(u,y)
    ax = np.maximum(lat+base-reach,.745*width[0]-reach)
    ay = np.minimum(deep+width[0]*(.245+.355*ease((clip-mark+.17*rate)/(.36*rate))),-.26*width[0])
    vx = lat+gain*(ax-lat)
    vy = deep+gain*(ay-deep)
    height = _dot(u,u)-vx**2-vy**2
    if height.min()<=0.:
        return
    offset = vx[:,None]*x+vy[:,None]*y-np.sqrt(height)[:,None]*z
    taper = ease((clip-n+rate*.93)/(.75*rate))
    fore = _mul(rot,u)*taper[:,None]+offset*(1.-taper[:,None])
    wrist = elbow+_unit(fore)*np.linalg.norm(u,axis=1,keepdims=True)
    # Transport the old pole in the moving arm plane rather than overwriting
    # its roll with a world-axis target.
    old = wr-sh
    new = wrist-sh
    normal0 = np.cross(old,el-sh)
    normal1 = np.cross(new,elbow-sh)
    if min(np.linalg.norm(v,axis=1).min() for v in (normal0,normal1))<.005:
        return
    a = _mul(_turn(old,new,np.zeros(len(old))),_unit(normal0))
    b = _unit(normal1)
    twist = np.arctan2(_dot(np.cross(a,b),_unit(new)),_dot(a,b))
    matrix = _turn(old,new,twist)
    held = clip<n
    pole = sample['pole'].copy()
    base = sh[held]
    pole[first:] = base+_mul(matrix[held],pole[first:]-base)
    pole[clip[held][gain[held]==0.]] = sample['pole'][clip[held][gain[held]==0.]]
    shift = np.zeros((n,3))
    shift[first:] = (wrist-wr)[held]
    if (np.max(alpha)>38. or not np.isfinite(pole).all() or not np.isfinite(shift).all()
            or np.linalg.norm(shift,axis=1).max()>.19
            or np.linalg.norm(np.diff(shift,axis=0),axis=1).max()*rate>.85):
        return
    return rot[~held],pole,shift


def _carry_rotation(scene, rig, hand, frames, first, turns, raw):
    from mathutils import Matrix, Quaternion
    bone = rig.pose.bones[hand+'_upper_arm']
    result = []
    for i,turn in enumerate(turns,first):
        scene.frame_set(int(frames[i]))
        space = (rig.matrix_world@bone.matrix).to_3x3()
        delta = space.inverted()@Matrix(turn)@space
        q = Quaternion(raw[i,0])@delta.to_quaternion()
        q.make_compatible(Quaternion(raw[i,0]))
        result.append(q)
    return result


def _tail_guard(before, after, side, mark, rate, size, labels):
    n = len(after['pose'])
    if (not after['issues']<before['issues']
            or not np.array_equal(before['projection'],after['projection'])
            or not np.array_equal(before['roots'],after['roots'])):
        return False
    other = ~np.isin(labels,[16+side,18+side])
    if np.max(np.abs(before['meshes'][:,:,other]-after['meshes'][:,:,other]))>1.e-5:
        return False
    start = max(1,mark-round(.7*rate))
    if np.max(np.abs(before['meshes'][:start]-after['meshes'][:start]))>1.e-5:
        return False
    ref = before['src'][start:,0,7+side:10+side:2]
    reference = ref[:,:,:2].copy()
    reference[(ref[:,:,2]<.65)|(reference<0.).any(-1)|(reference>=size).any(-1)] = np.nan
    if not np.isfinite(reference).all(axis=-1).any(0).all():
        return False
    scores = []
    for sample in (before,after):
        joints = sample['points'][:,0,side+2:side+5:2]
        if np.linalg.norm(joints[:n,1]-sample['pose'][:,:3,3],axis=1).max()>.002:
            return False
        screen = _project(sample['projection'][start:],joints[start:])
        error = screen-reference
        jitter = np.nan_to_num(reversals(reference,error,rate))
        scores.append((np.nanmedian(np.linalg.norm(error,axis=2),axis=0),
                       np.linalg.norm(np.diff(screen,axis=0),axis=2).max(0),jitter,screen))
    (err,speed,shake,_),(trial,peak,noise,view) = scores
    return (trial[1]<err[1] and trial[0]<=err[0]+.025*size[1] and trial.sum()<=err.sum()
            and np.all(view[mark-start+round(.40*rate):,1,1]>=size[1])
            and np.all(peak<=speed+.004*size[1])
            and np.all(noise<=np.maximum(max(1.5,.005*size[1]),shake+.01)))


def _exit(args, template, side, shaft, size, rate, current):
    from . import previs_prop_walk as walk
    context,item,data,row,controls,surface = args
    camera,rig,shot,_ = item
    n = len(current['pose'])
    mark = _lost_wrist(current['src'][:,0,9+side],size,rate,n,shaft)
    ad = rig.animation_data
    if (mark is None or not ad or not ad.action or ad.action.library or not ad.action_slot
            or ad.nla_tracks or ad.action.users-int(ad.action.use_fake_user)>1
            or ad.action.get('octap_local_edits') or rig.get('octap_previs_initial_action')
            or rig.get('octap_sparse_action') or not context.scene.get('octap_previs_transaction')):
        return
    hand = row['hands'][0]
    frames = np.arange(row['first'],shot['end']+1)
    chain = walk._chain(rig,hand,('upper_arm',),frames)
    if chain is None:
        return
    curves,raw = chain
    tail = range(n,len(frames))
    history = []
    accepted = moved = False
    try:
        before = _read(*args,end=shot['end'])
        solved = _departure(before,template,side,mark,rate)
        if solved is None:
            return
        rot,pole,shift = solved
        angles = _carry_rotation(context.scene,rig,hand,frames,n,rot,raw)
        count = _write(controls['root'],before['pose'][:,:3,3]+shift,row['first'],history)
        _write(controls['pole0'+hand],pole,row['first'],history)
        moved = True
        walk._write(curves,tail,angles)
        ad.action.update_tag()
        after = _read(*args,end=shot['end'])
        if not _tail_guard(before,after,side,mark,rate,size,template['weights'].argmax(1)):
            return
        accepted = True
        return dict(keys=count,first=int(frames[mark]),removed=len(before['issues']-after['issues']))
    except (IndexError,KeyError,TypeError,ValueError,RuntimeError,OSError,np.linalg.LinAlgError):
        return
    finally:
        if moved and not accepted:
            walk._write(curves,tail,raw[tail])
            ad.action.update_tag()
        _restore_trials(history,accepted)


def _restore_trials(history, accepted):
    import bpy
    for obj,original,slot,trial in history:
        if not accepted:
            obj.animation_data.action = original
            obj.animation_data.action_slot = original.slots[slot]
        unused = original if accepted else trial
        if not unused.users:
            bpy.data.actions.remove(unused)



def attempt(scene,data,shot,row,rig,camera,controls):
    import bpy
    from . import previs_prop_scene as props
    history = []
    accepted = False
    saved = scene.frame_current,scene.frame_subframe
    try:
        if (not _eligible(shot,row,data) or rig.get('octap_block_preset')!='REFERENCE'
                or rig.parent or rig.constraints or rig.get('octap_custom_character')
                or rig.get('octap_generated_custom_cast') or rig.get('octap_publish_stock_rigify')
                or not rig.get('octap_stable_shoulders') or props._locked(rig)):
            return
        hand = row['hands'][0]
        side = ('left','right').index(hand)
        root = controls['root']
        pole = controls['pole0'+hand]
        target = controls['hand0'+hand]
        bones = rig.pose.bones
        ik = [c for c in bones[hand+'_forearm'].constraints if c.type=='IK']
        if (target.parent!=root or target.location.length>.0001 or len(ik)!=1 or ik[0].target!=target
                or ik[0].pole_target!=pole or ik[0].chain_count!=2 or ik[0].use_stretch
                or any(abs(v-1.)>.0001 for v in root.scale)):
            return
        for obj in (root,pole):
            ad = obj.animation_data
            if (obj.parent or obj.constraints or props._locked(obj) or not ad or not ad.action
                    or not ad.action_slot or ad.action.library or ad.action.users>1 or ad.nla_tracks
                    or ad.drivers or ad.action.get('octap_local_edits')):
                return
        size = np.asarray([data['width'],data['height']])
        rate = float(data['fps'])
        shaft = np.array(row['evidence']['pattern_fit']['shaft'],float)
        shaft[:,0] -= row['first']
        n = row['last']-row['first']+1
        frames = np.arange(row['first'],row['first']+n)
        template = st.gap._resources(Path(st.gap.__file__).parent)[1]
        surface = _surface(props._skins(rig)[0],controls,template['weights'].argmax(1),
                           bpy.context.evaluated_depsgraph_get())
        args = bpy.context,(camera,rig,shot,shot['actors'][0]),data,row,controls,surface
        before = _read(*args)
        contacts = np.array([any((i,k+side,0) in before['issues'] for k in (16,18)) for i in range(n)])
        handles = fit.observe(row['keys'],frames)[:,:2]
        positions = before['pose'][:,:3,3].copy()
        poles = before['pole'].copy()
        solved = _solve(before,template,side,frames,handles,before['pose'][:n,:3,2],
                        poles[:n],contacts,size,rate)
        if solved is None:
            return
        positions[:n] += solved[0]
        poles[:n] = solved[1]
        start = row['first']
        keys = _write(root,positions,start,history)
        _write(pole,poles,start,history)
        after = _read(*args)
        if not _accept(before,after,side,shaft,size,rate):
            return
        accepted = True
        result = dict(removed=len(before['issues']-after['issues']),keys=keys)
        departure = _exit(args,template,side,shaft,size,rate,after)
        if departure:
            result.update(keys=departure['keys'],departure=departure)
        return result
    except (IndexError,KeyError,TypeError,ValueError,RuntimeError,OSError,np.linalg.LinAlgError):
        return
    finally:
        _restore_trials(history,accepted)
        scene.frame_set(saved[0],subframe=saved[1])
