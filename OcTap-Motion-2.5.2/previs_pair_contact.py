"""Resolve camera-depth discontinuities on an independently observed touching pair."""

import numpy as np


def _smooth(samples, radius):
    edges = np.pad(samples, (radius,radius), mode='edge')
    kernel = np.r_[1:radius+2,radius:0:-1]
    return np.convolve(edges, kernel/kernel.sum(), 'valid')


def _boxes(verts, labels, elbows):
    """Oriented extents of the stock blocks. The head has a spherical envelope."""
    parts = [np.isin(labels, ['hips','chest','upper_chest']), labels=='head']
    parts.extend(labels==(side+'_'+name) for name in ('thigh','shin','upper_arm','forearm')
                 for side in ('left','right'))
    if any(mask.sum()<8 for mask in parts):
        return None
    center, axes, radii, tips = [], [], [], []
    for i,mask in enumerate(parts):
        block = verts[:,mask]
        origin = block.mean(1)
        if i == 1:
            radius = np.linalg.norm(block-origin[:,None],axis=-1).max(1)
            basis = np.tile(np.eye(3),(len(block),1,1))
            size = np.tile(radius[:,None],(1,3))
        else:
            _,_,basis = np.linalg.svd(block-origin[:,None],full_matrices=False)
            local = (block-origin[:,None]) @ basis.transpose(0,2,1)
            size = np.ptp(local,axis=1)*.5
            origin += np.einsum('ni,nij->nj',local.min(1)+size,basis)
        if i >= 8:
            distal = origin-elbows[:,i-8]
            sign = np.sign(np.sum(distal*basis[:,0],axis=1))
            tips.append(origin+basis[:,0]*(sign*size[:,0])[:,None])
        center.append(origin)
        axes.append(basis)
        radii.append(size)
    return tuple(np.stack(items, axis=1) for items in (center, axes, radii, tips))


def _penalties(a, b, offset):
    """Separate heads and torsos first. Encourage the nearest forearm to keep contact."""
    shape = offset.shape[:2]
    core, limbs, arms = (np.zeros(shape) for _ in range(3))
    nearest = np.full(shape, 1.)
    for i in range(10):
        for j in range(10):
            gap = b[0][:,j]-a[0][:,i]
            size, other = a[2][:,i],b[2][:,j]
            if np.all(abs(gap[:,2]) > np.linalg.norm(size,axis=1)+np.linalg.norm(other,axis=1)):
                continue
            if i==j==1:
                overlap = (size[:,0]+other[:,0])[:,None]-np.linalg.norm(gap[:,None]+offset,axis=-1)
            else:
                axes = np.concatenate((a[1][:,i],b[1][:,j]),axis=1)
                distance = np.einsum('nij,nj->ni',axes,gap)[:,None]+offset@axes.transpose(0,2,1)
                radius = np.zeros((len(gap),6))
                for body,index,half in ((a,i,size),(b,j,other)):
                    if index==1:
                        radius += half[:,:1]
                    else:
                        radius += np.einsum('nij,nj->ni',abs(axes@body[1][:,index].transpose(0,2,1)),half)
                overlap = (radius[:,None]-abs(distance)).min(2)
            target = arms if max(i,j)>=6 else limbs if max(i,j)>=2 else core
            np.maximum(target,overlap+.010,out=target)
    for src,dst,move in ((a,b,-offset),(b,a,offset)):
        for tip in src[3].transpose(1,0,2):
            for j in (0,6,7,8,9):
                local = (tip[:,None]+move-dst[0][:,j,None])@dst[1][:,j].transpose(0,2,1)
                dist = np.linalg.norm(np.maximum(abs(local)-dst[2][:,j,None],0.),axis=2)
                np.minimum(nearest,dist,out=nearest)
    return core,limbs,arms,nearest


def _path(cost, grid, fps):
    # Optimize the signed separation, so independent action offsets
    # cannot survive as a step across the join between two native rigs.
    change = grid[:,None]-grid
    transition = 28.*change**2
    transition[abs(change) > 3.6/fps] = np.inf
    value = cost[0]
    prev = []
    for row in cost[1:]:
        joint = value[:,None]+transition
        prev.append(np.argmin(joint,axis=0))
        value = joint.min(0)+row
    ix = [np.argmin(value)]
    for choice in reversed(prev):
        ix.append(choice[ix[-1]])
    return _smooth(grid[ix[::-1]],max(1,round(.065*fps)))


def _solve(v, j, labels, cameras, fps):
    if not all(np.isfinite(values).all() for values in (v, j, cameras)):
        return
    boxes = [_boxes(v[:,k],labels,j[:,k,1:3]) for k in (0,1)]
    if any(b is None for b in boxes):
        return
    forward = -cameras[:,:3,2]
    ray = j[:,:,0]-cameras[:,None,:3,3]
    depth = np.einsum('ni,nai->na', forward, ray)
    if depth.min()<2. or np.max(abs(forward[:,2])) > .35:
        return
    ray[:,:,2] = 0.
    distance = np.einsum('ni,nai->na', forward, ray)
    if distance.min() < 1. or np.min(np.linalg.norm(cameras[:, :2, 0], axis=1)) < .8:
        return
    ray /= distance[:, :, None]
    relative = depth[:,1]-depth[:,0]
    center = depth.mean(1)
    # Skip distant, separated or unusually scaled characters. The stock
    # reference model is calibrated in metres. Never pull a partner back
    # from a witnessed departure to recover a missed hold.
    if (np.max(abs(relative)) > 1.35 or np.max(np.linalg.norm(j[:, 1, 0]-j[:, 0, 0], axis=1)) > 1.45
            or not 1.35 <= np.median(np.ptp(v[..., 2], axis=2)) <= 2.05):
        return
    mid = _smooth(center,max(2,round(.15*fps)))-center
    grid = np.arange(-1.,1.001,.02)
    delta = (grid-relative[:,None])*.5
    moves = np.stack((mid[:,None]-delta,mid[:,None]+delta),axis=2)[:,:,:,None]*ray[:,None]
    core, legs, arms, hand = _penalties(*boxes,moves[:,:,1]-moves[:,:,0])
    # The hand marker is the centre of the distal face. Keep room
    # for its corners as well as a 1 cm margin around the body.
    cost = (235.*core**2+70.*legs**2+72.*arms**2+11.*(hand-.053)**2
            +.25*(grid-relative[:,None])**2)
    cost += np.where(grid*relative[:,None] < -1e-7,1e3,0.)
    desired = _path(cost,grid,fps)
    move = (desired-relative)*.5
    change = np.stack((mid-move,mid+move),axis=1)[:,:,None]*ray

    # A switch of front/back order needs a small lateral opening. Only
    # consider it when the center of mass is already on a distinct side.
    side = cameras[:,:3,0].copy()
    side[:,2] = 0.
    side /= np.linalg.norm(side,axis=1)[:,None]
    sideways = j[:,1,0]-j[:,0,0]
    opening = np.sum(sideways*side,axis=1)
    sign = np.where(abs(opening)>.16,np.sign(opening),0.)
    separation = np.arange(-.08,.161,.01)
    baseline = change[:,1]-change[:,0]
    trial = baseline[:,None]+(side*sign[:,None])[:,None]*separation[:,None]
    torso, leg, arm, tip = _penalties(*boxes,trial)
    score = 780.*torso**2+120.*leg**2+115.*arm**2+18.*(tip-.053)**2+1.*separation**2
    amount = separation[score.argmin(1)]
    radius = max(1,round(.08*fps))
    anchor = np.argmin(abs(separation))
    blocked = (torso[:, anchor] > .001) | (leg[:, anchor] > .008)
    pad = np.pad(np.where(blocked, amount, 0.), radius)
    envelope = np.maximum.reduce([pad[i:i+len(amount)] for i in range(2*radius+1)])
    adjust = _smooth(np.where(envelope>0,np.maximum(envelope,amount),amount)*sign,radius)[:,None]*side*.5
    change[:,1] += adjust
    change[:,0] -= adjust
    # Follow estimated volume of the moving forearms at contact.
    forward_step = np.linspace(-.05,.05,11)
    axes = ray.mean(axis=1)
    test = (change[:,1]-change[:,0])[:,None]+forward_step[:,None]*axes[:,None]
    torso, leg, arm, tip = _penalties(*boxes,test)
    loss = 600.*torso**2+260.*leg**2+200.*arm**2+12.*(tip-.053)**2+8.*forward_step**2
    nudge = _smooth(forward_step[loss.argmin(1)],1)
    change[:,1] += .5*nudge[:,None]*axes
    change[:,0] -= .5*nudge[:,None]*axes
    # Do not trade front and back for a smaller clearance residual.
    projected = relative + np.einsum('ij,ij->i',forward,change[:,1]-change[:,0])
    reverse = np.where(projected*relative<0,np.sign(relative)*.002-projected,0.)
    change[:,1] += .5*reverse[:,None]*axes
    change[:,0] -= .5*reverse[:,None]*axes
    if not np.isfinite(change).all() or np.linalg.norm(change,axis=2).max()>.58:
        return

    def residual(shift):
        body, legs, arms, reach = _penalties(*boxes, shift[:, None])
        return np.sum(body**2+legs**2), np.sum(arms**2), np.sum(np.maximum(reach-.10,0.)**2)
    before = residual(np.zeros_like(change[:,0]))
    after = residual(change[:,1]-change[:,0])
    if (before[0]+before[1] < .005*fps or after[0] > before[0]+1.e-5
            or after[1] > before[1]*.90 or after[2] > before[2]+.001):
        return
    return change


def _partners(shot, fps):
    """Require independent observations of sustained contact spanning a track join."""
    count = int(shot['end']) - int(shot['first'])
    if not 10 <= fps <= 60 or not fps <= count <= 720:
        return
    if any(shot.get(k) for k in ('contact_groups', 'cutaway_gaps', 'cut_frames', 'cutaways',
                                 'detail_view', 'insert', 'vehicle_view', 'occlusion_relink')):
        return
    actors = shot.get('actors', ())
    linked = [a for a in actors if a.get('interaction_witness')]
    pair = sorted({str(a['id']) for a in linked})
    if len(pair) != 2 or len(linked) < 3:
        return
    if any(str(item.get('actor')) in pair for item in shot.get('held_props', ())):
        return
    ticks = [set(), set()]
    sources = [set(), set()]
    for a in actors:
        who = str(a['id'])
        if who not in pair:
            continue
        i = pair.index(who)
        witness = a.get('interaction_witness') or {}
        if str(witness.get('peer')) != pair[1-i] or not a.get('source_person_ids'):
            return
        sources[i].update(map(str, a['source_person_ids']))
        ticks[i].update(t for t in witness.get('contact_ticks', ()) if type(t) is int and 0 <= t < count)
    observed = sorted(ticks[0] & ticks[1])
    if sources[0] & sources[1] or len(observed) < max(.65*fps, .40*count):
        return
    if observed[0] > .35*fps or count-1-observed[-1] > .35*fps or max(np.diff(observed)) > 1.5*fps:
        return
    return pair


def _sample(context, shot, pair):
    import bpy
    scene = context.scene
    parts = []
    labels = None
    rest = []
    bones = ('hips', 'left_forearm', 'right_forearm', 'left_upper_arm', 'right_upper_arm',
             'left_foot', 'right_foot')
    for rig in scene.objects:
        if rig.type != 'ARMATURE' or str(rig.get('octap_previs_shot_id')) != str(shot['id']):
            continue
        who = str(rig.get('octap_previs_actor'))
        if who not in pair:
            if 'hips' in rig.pose.bones:
                rest.append(rig)
            continue
        ad = rig.animation_data
        if (rig.library or rig.parent or rig.constraints or rig.get('octap_custom_character')
                or rig.get('octap_block_preset') != 'REFERENCE' or any(k not in rig.pose.bones for k in bones)
                or not ad or ad.drivers or ad.nla_tracks or not ad.action or not ad.action_slot
                or ad.action.library or bpy.data.user_map(subset=[ad.action])[ad.action] != {rig}):
            return
        bodies = [o for o in rig.children_recursive if o.type == 'MESH' and o.find_armature() == rig]
        if len(bodies) != 1:
            return
        mesh = bodies[0]
        if not 80 <= len(mesh.data.vertices) <= 1200 or any(not v.groups for v in mesh.data.vertices):
            return
        names = np.array([mesh.vertex_groups[max(v.groups, key=lambda g:g.weight).group].name
                          for v in mesh.data.vertices])
        if labels is not None and not np.array_equal(labels, names):
            return
        labels = names
        parts.append((who, rig, mesh))
    if {p[0] for p in parts} != set(pair):
        return
    rigs, points, joints, offsets, cameras, crowd = [], [], [], [], [], []
    for frame in range(shot['first']+1, shot['end']+1):
        scene.frame_set(frame)
        camera = scene.camera
        if not camera or camera.data.type != 'PERSP':
            return
        graph = context.evaluated_depsgraph_get()
        live = sorted([(key, r, m) for key, r, m in parts if not r.hide_render and not m.hide_render],
                      key=lambda item:item[0])
        if [row[0] for row in live] != pair:
            return
        rows = []
        for key, rig, body in live:
            mesh = body.evaluated_get(graph)
            if len(mesh.data.vertices) != len(labels):
                return
            xyz = np.empty((len(labels), 3), dtype=np.float32)
            mesh.data.vertices.foreach_get('co', xyz.ravel())
            matrix = np.asarray(mesh.matrix_world)
            points.append(xyz @ matrix[:3, :3].T + matrix[:3, 3])
            joints.append([rig.matrix_world @ rig.pose.bones[k].head for k in bones])
            offsets.append(tuple(rig.delta_location))
            rows.append(rig)
        rigs.append(rows)
        cameras.append(np.array(camera.matrix_world))
        crowd.append([tuple(r.matrix_world @ r.pose.bones['hips'].head) for r in rest if not r.hide_render])
    return (rigs, np.array(points).reshape(-1, 2, len(labels), 3), np.array(joints).reshape(-1, 2, len(bones), 3),
            labels, np.array(cameras), np.array(offsets).reshape(-1, 2, 3), crowd)


def _guard(roots, change, crowd, fps):
    # Preserve the floor and the visibility of unrelated characters.
    shifted = roots + change
    for points, before, after in zip(crowd, roots, shifted):
        if not points:
            continue
        spectators = np.asarray(points)[:, None, :2]
        old = np.linalg.norm(spectators-before[:, :2], axis=2)
        new = np.linalg.norm(spectators-after[:, :2], axis=2)
        if np.any(new < np.minimum(old, 1.05)-.005):
            return False
    def stride(x):
        return np.linalg.norm(np.diff(x[:, :, :2], axis=0), axis=2).max()
    return (stride(shifted) <= min(5./fps, max(3.6/fps, stride(roots)))
            and not np.any(change[:, :, 2]))


def _write(scene, first, rigs, offsets, change):
    from .compat import action_curves
    from .previs_step_guard import AssemblyTrace
    owners = {rig for pair in rigs for rig in pair}
    snapshots = []
    done = False
    try:
        for rig in owners:
            snapshots.append(AssemblyTrace._snapshot(rig))
        for i, rows in enumerate(rigs):
            for k, rig in enumerate(rows):
                for axis in (0, 1):
                    rig.delta_location[axis] = offsets[i, k, axis] + change[i, k, axis]
                    if not rig.keyframe_insert('delta_location', index=axis, frame=first+i, group='接触检查'):
                        return False
        for rig in owners:
            active = {first+i for i, rows in enumerate(rigs) if rig in rows}
            ad = rig.animation_data
            for curve in action_curves(ad.action, ad.action_slot, require_slot=True):
                if curve.data_path == 'delta_location' and curve.array_index in (0, 1):
                    for point in curve.keyframe_points:
                        if point.co.x in active:
                            point.interpolation = 'LINEAR'
        for i, rows in enumerate(rigs):
            scene.frame_set(first+i)
            if any(not np.allclose(rig.delta_location, offsets[i, k]+change[i, k], atol=1e-5)
                   for k, rig in enumerate(rows)):
                return False
        done = True
        return True
    finally:
        for snapshot in snapshots:
            AssemblyTrace._dispose(snapshot, not done)


def _wrap(angle):
    return (angle+np.pi) % (2*np.pi)-np.pi


def _turns(shoulders, ticks, fps):
    """A lost torso that follows the other person's heading, then snaps back."""
    yaw = np.arctan2(shoulders[..., 1], shoulders[..., 0])
    result = []
    for start, stop in zip(ticks, ticks[1:]):
        if not .24*fps <= stop-start <= 1.20*fps:
            continue
        span = slice(start, stop+1)
        if np.min(np.linalg.norm(shoulders[span, :, :2], axis=2)) < .20:
            continue
        for own in (0, 1):
            peer = 1-own
            relative = _wrap(yaw[span, own]-yaw[span, peer]-np.pi)
            if (max(abs(relative[0]), abs(relative[-1])) > .62
                    or np.max(abs(_wrap(np.diff(yaw[span, peer])))) > .19):
                continue
            steps = _wrap(np.diff(yaw[span, own]))
            # Require both an impossible one-exposure turn and a second
            # break inside the same missing, bracketed observation run.
            if (abs(steps[-1]) < 1.9 or max(abs(steps[:-1])) < .53
                    or abs(steps.sum()) < 4.65 or np.sum(abs(relative)>2.35) < .22*fps):
                continue
            t = np.linspace(0., 1., len(relative))
            goal = relative[0]+(relative[-1]-relative[0]) * t*t*(3.-2.*t)
            result.append((own, start, stop, _wrap(goal-relative)))
    return result


def _unstable_support(feet, soles, first, fps):
    """Reject airborne or stepping legs. Bridge successive grounded IK reversals."""
    if first < 2 or not .3*fps <= len(feet)-first <= 1.5*fps:
        return []
    floor = soles[first-1:]
    if np.ptp(floor) > .04:
        return []
    threshold = max(.14, 5.5/fps)
    stride = np.max(np.linalg.norm(np.diff(feet[first-1:], axis=0), axis=2), axis=1)
    if stride[0] < .30 or np.sum(stride[:round(.4*fps)] > threshold) < 4:
        return []
    # The moving endpoints must come back to the same neighbourhood.
    # A real stride with a single rapid landing has no such stable bracket.
    valid = np.flatnonzero((stride[:-1]<threshold*.55) & (stride[1:]<threshold*.55))+first
    spans = []
    left = first-1
    for right in valid:
        if right-left > 1 and right-left <= .35*fps:
            within = np.linalg.norm(feet[right]-feet[left], axis=1).max()
            hops = stride[left-first+1:right-first+1]
            if within < .28 and max(hops) > threshold and hops.sum() > 2.*within:
                spans.append((left, int(right)))
        left = int(right)
    return spans


def _pose_plan(shot, pair, sampled, fps):
    rigs, vertices, joints, labels, *_ = sampled
    if any(np.count_nonzero(labels == name) < 8 for name in ('left_shin', 'right_shin')):
        return [], []
    entries = [[a for a in shot['actors'] if str(a['id'])==key] for key in pair]
    ticks = sorted(set.intersection(*[
        {i for a in actors for i in a['interaction_witness']['contact_ticks']
         if type(i) is int and 0 <= i < len(rigs)} for actors in entries]))
    turns = []
    for actor, left, right, yaw in _turns(joints[:, :, 4]-joints[:, :, 3], ticks, fps):
        if (sum(left-.35*fps <= i <= left for i in ticks) >= .15*fps
                and sum(right <= i <= right+.35*fps for i in ticks) >= .15*fps
                and len({r[actor] for r in rigs[left:right+1]}) == 1):
            turns.append((actor, left, right, yaw))
    steps = []
    for k, actors in enumerate(entries):
        feet = joints[:, k, 5:7]-joints[:, k, :1]
        soles = np.stack([vertices[:, k, labels==name, 2].min(1)
                          for name in ('left_shin', 'right_shin')], axis=1)
        for actor in actors:
            gap = (actor.get('interaction_recovery') or {}).get('gap')
            if (not gap or type(gap[-1]) is not int or not actor.get('interaction_alignment')
                    or not ticks or not 0 <= next((t-gap[-1] for t in ticks if t >= gap[-1]), fps) <= .15*fps):
                continue
            for start, stop in _unstable_support(feet, soles, gap[-1], fps):
                if (len({r[k] for r in rigs[start:stop+1]}) == 1
                        and not any(k == actor and stop >= left and start <= right
                                    for actor, left, right, _ in turns)):
                    steps.append((k, start, stop))
    return turns, steps

def _pose_keys(scene, first, rigs, turns, steps):
    from mathutils import Quaternion

    leg_names = ('left_thigh', 'left_shin', 'right_thigh', 'right_shin')
    keys = []
    for actor, start, stop, yaw in turns:
        for index in range(start, stop+1):
            rig = rigs[index][actor]
            scene.frame_set(first+index)
            bone = rig.pose.bones['hips']
            if bone.constraints or bone.rotation_mode != 'QUATERNION':
                return False
            heading = (rig.matrix_world @ bone.matrix).to_quaternion()
            correction = Quaternion((0, 0, 1), float(yaw[index-start]))
            local = bone.rotation_quaternion @ heading.inverted() @ correction @ heading
            keys.append((index, bone, local.normalized()))
    for actor, start, stop in steps:
        ends = []
        for index in (start, stop):
            scene.frame_set(first+index)
            rig = rigs[index][actor]
            ends.append([rig.pose.bones[k].rotation_quaternion.copy() for k in leg_names])
        for index in range(start, stop+1):
            rig = rigs[index][actor]
            for name, a, b in zip(leg_names, *ends):
                bone = rig.pose.bones[name]
                if bone.constraints or bone.rotation_mode != 'QUATERNION':
                    return False
                keys.append((index, bone, a.slerp(b, (index-start)/(stop-start))))
    previous = {}
    for index, bone, rotation in keys:
        if bone in previous and previous[bone].dot(rotation) < 0.:
            rotation.negate()
        previous[bone] = rotation
        bone.rotation_quaternion = rotation
        if not bone.keyframe_insert('rotation_quaternion', frame=first+index, group=bone.name):
            return False
    return True



def _support_holes(hips, soles, floor):
    """Find a single missed lift on a measured, level surface."""
    for i in np.flatnonzero((soles-floor).max(1) < -.055):
        if i == 0 or i+1 >= len(hips):
            continue
        edge = [i-1, i+1]
        plane = floor[i-1:i+2]
        if not np.isfinite(plane).all() or np.ptp(plane) > .004:
            continue
        support = soles[edge]-floor[edge]
        if not (abs(support.min(1)) <= .009).all() or np.max(abs(support)) > .045:
            continue
        lift = floor[i].mean()-soles[i].min()
        # Reject a real crouch, swing or motion across support levels.
        if (not .08 <= lift <= .22 or abs(np.diff(hips[edge])[0]) > .035
                or abs(hips[edge].mean()-hips[i]-lift) > .022):
            continue
        yield int(i), float(floor[i].mean()+.001), bool((abs(support) < .012).all())


def _missing_stance(scene, shot, sampled, steps):
    from .previs_finish_ground import Floor, _native_floor

    rigs, vertices, joints, labels, *_ = sampled
    surface = _native_floor(scene, shot['id'])
    if not surface or any(not (labels==k).any() for k in ('left_shin','right_shin')):
        return {}
    floor = Floor(np.nan, surface=surface)
    missing = {}
    for actor in (0, 1):
        tips = []
        for name in ('left_shin','right_shin'):
            leg = vertices[:, actor, labels==name]
            tips.append(leg[np.arange(len(leg)), leg[..., 2].argmin(1)])
        feet = np.stack(tips, axis=1)
        height = floor.at(feet.reshape(-1,3)).reshape(-1,2)
        for i, target, planted in _support_holes(joints[:, actor, 0, 2], feet[..., 2], height):
            if len({r[actor] for r in rigs[i-1:i+2]}) != 1:
                continue
            if any(k == actor and left <= i+1 and i-1 <= right for k, left, right in steps):
                continue
            if planted:
                steps.append((actor, i-1, i+1))
            missing[actor, i] = target
    return missing


def _refit(context, shot, pair, sampled, plan, fps):
    from .previs_step_guard import AssemblyTrace

    turns, steps, missing = plan
    rigs, vertices, _, labels, _, offsets, _ = sampled
    scene = context.scene
    first = shot['first']+1
    changed = {rigs[i][actor] for actor, left, right, *_ in turns+steps for i in range(left, right+1)}
    changed.update(rigs[i][k] for k, i in missing)
    backups = []
    accepted = False
    try:
        for rig in changed:
            backups.append(AssemblyTrace._snapshot(rig))
        if not _pose_keys(scene, first, rigs, turns, steps):
            return
        updated = _sample(context, shot, pair)
        if updated is None:
            return
        # Maintain the measured stance plane when knee flexion changes.
        new_vertices, new_joints = updated[1:3]
        target = vertices[..., 2].min(2)
        for (actor, i), height in missing.items():
            target[i, actor] = height
        spans = steps + [(k, i-1, i+1) for k, i in missing if (k, i-1, i+1) not in steps]
        for actor, left, right in spans:
            for i in range(left, right+1):
                original = target[i, actor]
                adjust = original-new_vertices[i, actor, :, 2].min()
                if abs(adjust) > (.23 if (actor, i) in missing else .045):
                    return
                rig = rigs[i][actor]
                rig.delta_location.z = offsets[i, actor, 2]+adjust
                if not rig.keyframe_insert('delta_location', index=2, frame=first+i, group='接触检查'):
                    return
        if spans:
            updated = _sample(context, shot, pair)
            if updated is None:
                return
            new_vertices, new_joints = updated[1:3]
        if np.max(abs(target-new_vertices[..., 2].min(2))) > .002:
            return
        for actor, left, right, _ in turns:
            axis = new_joints[left:right+1, actor, 4]-new_joints[left:right+1, actor, 3]
            if max(abs(_wrap(np.diff(np.arctan2(axis[:, 1], axis[:, 0]))))) > .25:
                return
        for actor, left, right in steps:
            for name in ('left_shin', 'right_shin'):
                support = new_vertices[left:right+1, actor, labels==name, 2].min(1)
                if np.ptp(support) > .04:
                    return
            feet = new_joints[left:right+1, actor, 5:7]-new_joints[left:right+1, actor, :1]
            if np.max(np.linalg.norm(np.diff(feet, axis=0), axis=2)) > 5.4/fps:
                return
        fitted = _position(scene, shot, pair, updated, fps)
        if fitted:
            fitted.update(turns=len(turns), steps=len(steps), support_holes=len(missing))
            accepted = True
        return fitted
    finally:
        for backup in backups:
            AssemblyTrace._dispose(backup, not accepted)


def _position(scene, shot, pair, sampled, fps):
    rigs, vertices, joints, labels, cameras, offsets, crowd = sampled
    change = _solve(vertices, joints, labels, cameras, fps)
    if change is None or not _guard(joints[:, :, 0], change, crowd, fps):
        return
    if _write(scene, shot['first']+1, rigs, offsets, change):
        return dict(shot=shot['id'], actors=pair, frames=len(change),
                    peak_m=float(np.linalg.norm(change, axis=2).max()))



def _surface(verts, faces):
    from mathutils.bvhtree import BVHTree
    return BVHTree.FromPolygons(verts.tolist(), faces, all_triangles=True)


def _aim(shoulder, elbow, verts, ray):
    # Rotate in depth relative to the camera. The elbow angle and all
    # forearm-local transforms are invariant under this rigid rotation.
    tip = 2.*verts.mean(0)-elbow
    axis = np.cross(tip-shoulder, ray)
    return axis / max(.0001, np.linalg.norm(axis))


def _swing(points, pivot, axis, angles):
    offset = points-pivot
    c, s = np.cos(angles)[:,None,None], np.sin(angles)[:,None,None]
    return pivot + c*offset + s*np.cross(axis[:,None],offset) + (1.-c)*(axis@offset.T)[:,:,None]*axis[:,None]


def _angle_path(cost, grid, fps):
    # Pay for changes of angle even when no triangles overlap at a frame.
    delta = np.linalg.norm(grid[:,None]-grid,axis=2)*fps/75.
    step = np.where(abs(delta)>1.05, np.inf, .16*delta**2)
    value = cost[0]
    prev = []
    for row in cost[1:]:
        joint = value[:,None]+step
        prev.append(np.argmin(joint, axis=0))
        value = joint.min(0)+row
    ix = [np.argmin(value)]
    for choice in reversed(prev):
        ix.append(choice[ix[-1]])
    return np.array(ix[::-1])


def _forearms(v,j,labels,cameras,faces,fps,blocked):
    sides = ['left_', 'right_']
    if any(np.count_nonzero(labels==(prefix+'forearm')) != 8 for prefix in sides):
        return
    # Isolate each rigid arm and use the actual triangles to score contact.
    mesh = faces.tolist()
    triangles = labels[faces[:, 0]]
    n = len(v)
    before = np.array([len(_surface(pair[0],mesh).overlap(_surface(pair[1],mesh))) for pair in v])
    if not before.any():
        return
    size = max(2,round(.20*fps))
    active = np.flatnonzero(np.convolve(before>0,np.ones(size*2+1),mode='same'))
    # Small swings about the arm itself preserve the distal point.
    radius = min(5, max(1, int(fps/10)))
    g = np.arange(-radius,radius+1)*min(9./radius,75./fps)
    grid = np.array([(u,t) for u in g for t in g if u*u+t*t<=9.**2+1.e-5])
    degrees = np.linalg.norm(grid,axis=1)
    angle = np.deg2rad(degrees)
    result=v.copy()
    tips = np.stack([2.*v[:,:,labels==(prefix+'forearm')].mean(2)-j[:,:,1+i]
                     for i,prefix in enumerate(sides)], axis=2)
    plans=[]
    for actor in (0,1):
        for side,prefix in enumerate(sides):
            arm = np.isin(labels, [prefix+'upper_arm', prefix+'forearm'])
            fore = labels[arm]==prefix+'forearm'
            mask = arm[faces[:,0]]
            body = faces[~mask].tolist()
            attached = triangles[~mask]
            links = np.searchsorted(np.flatnonzero(arm),faces[mask]).tolist()
            if not links or not (arm[faces]==mask[:,None]).all():
                return
            values = np.zeros((n,len(degrees)))
            axes = np.zeros((n,len(grid),3))
            values[:,degrees!=0.] = np.inf
            candidates = {}
            for i in active:
                if i in blocked:
                    continue
                points = result[i,actor]
                elbow, shoulder = j[i,actor,[1+side,3+side]]
                view = -cameras[i,:3,2]
                axis = _aim(shoulder,elbow,points[arm][fore],view)
                if np.linalg.norm(axis)<.99:
                    continue
                along=2.*points[arm][fore].mean(0)-elbow-shoulder
                along/=max(.001,np.linalg.norm(along))
                axes[i] = (grid[:,0,None]*axis + grid[:,1,None]*along)/np.maximum(.001,degrees[:,None])
                target = _surface(result[i,1-actor],mesh)
                self_body = _surface(points,body)
                old = _surface(points[arm],links)
                old_self = old.overlap(self_body)
                self_parts = {attached[k] for _, k in old_self}
                old_cross = old.overlap(target)
                old_parts = {triangles[k] for _,k in old_cross}
                trial = _swing(points[arm],shoulder,axes[i],angle)
                candidates[i] = trial
                # Preserve the left/right order of this actor's two distal ends.
                distal = _swing(tips[i,actor,side:side+1],shoulder,axes[i],angle)[:,0]
                origin = cameras[i,:3,3]
                lateral = cameras[i,:3,0]
                other = tips[i,actor,1-side]
                signed = ((distal-origin)@lateral)*((other-origin)@view)
                signed -= ((distal-origin)@view)*((other-origin)@lateral)
                crossed = signed*signed[len(signed)//2]<0.
                # Bound motion in the original view, including perspective.
                origins = trial-cameras[i,:3,3]
                depth = origins@view
                xy=(origins@cameras[i,:3,:2])/depth[...,None]
                drift = np.linalg.norm(xy-xy[len(xy)//2],axis=2).max(1)*np.mean(depth)
                for idx in range(len(degrees)):
                    shape = _surface(trial[idx],links)
                    contact = shape.overlap(target)
                    touching = shape.overlap(self_body)
                    if degrees[idx] and (crossed[idx] or drift[idx]>.05 or len(contact)>len(old_cross)
                            or any(triangles[k] not in old_parts for _,k in contact)
                            or len(touching)>len(old_self)
                            or any(attached[k] not in self_parts for _, k in touching)):
                        continue
                    values[i,idx] = .06*len(contact)+.7*bool(contact)+.15*(degrees[idx]/9.)**2
            selected=_angle_path(values,grid,fps)
            path=angle[selected]
            if not np.any(path):
                continue
            for i in np.flatnonzero(path):
                result[i,actor,arm]=candidates[i][selected[i]]
                tips[i,actor,side] = _swing(tips[i,actor,side:side+1],j[i,actor,3+side],
                                             axes[i,selected[i]][None],path[i:i+1])[0,0]
            plans.append((actor,prefix,axes[np.arange(n),selected],path))
    return result,plans

def _writable(bone):
    return (bone and bone.rotation_mode == 'QUATERNION' and not bone.constraints
            and not bone.bone.hide_select and not any(bone.lock_rotation) and not bone.lock_rotation_w
            and not bone.is_property_readonly('rotation_quaternion'))


def _arm_keys(scene, first, rigs, plans):
    from mathutils import Quaternion

    entries = []
    for actor,prefix,axes,path in plans:
        active = np.flatnonzero(np.convolve(path>0., np.ones(3), mode='same'))
        for i in active:
            rig = rigs[i][actor]
            bone = rig.pose.bones.get(prefix+'upper_arm')
            if not _writable(bone):
                return []
            frame = first+int(i)
            scene.frame_set(frame)
            heading = (rig.matrix_world @ bone.matrix).to_quaternion()
            delta = Quaternion(axes[i], float(path[i])) if path[i] else Quaternion()
            target = bone.rotation_quaternion @ heading.inverted() @ delta @ heading
            target.make_compatible(bone.rotation_quaternion)
            entries.append((frame, rig, bone, target.normalized()))
    return entries


def _clear_arms(context, shot, pair, fps):
    """Post-check native FK on an automatically generated, unedited reference pair."""
    from .compat import action_curves
    from .previs_step_guard import AssemblyTrace

    sampled = _sample(context, shot, pair)
    if not sampled:
        return
    rigs, vertices, joints, labels, cameras, _, crowd = sampled
    faces = None
    for rig in {r for rows in rigs for r in rows}:
        anim = rig.animation_data
        for curve in action_curves(anim.action, anim.action_slot, require_slot=True):
            if 'upper_arm' in curve.data_path and (curve.lock or curve.mute or curve.modifiers
                                                       or curve.group and curve.group.lock):
                return
        mesh = next(o for o in rig.children_recursive if o.type == 'MESH' and o.find_armature()==rig)
        indices = np.array([tuple(t.vertices) for t in mesh.data.loop_triangles])
        if faces is not None and not np.array_equal(faces, indices):
            return
        faces = indices
    if faces is None or faces.ndim != 2 or faces.shape[1] != 3:
        return
    # Run the existing penetration test on the exact evaluated topology.
    # A lower triangle count alone may conceal a deeper intersection.
    from . import previs_finish_collision as collision
    graph = context.evaluated_depsgraph_get()
    reference = mesh
    topology, cache = faces.tolist(), {}
    def depth(points):
        parts = [collision._closed_parts(reference, (None, xyz, None, topology), graph, cache) for xyz in points]
        return max(collision._contact_depth(*parts, False)[0].values())
    blocked = set()
    for attempt in range(3):
        proposed = _forearms(vertices, joints, labels, cameras, faces, fps, blocked)
        if not proposed or not proposed[1]:
            return
        target, plans = proposed
        changed = np.flatnonzero(np.any(target!=vertices, axis=(1,2,3)))
        failures = [i for i in changed if depth(target[i]) > depth(vertices[i])+.00001]
        if not failures:
            break
        blocked.update(k for i in failures for k in range(i-1, i+2))
    else:
        return
    for actor, prefix, axes, path in plans:
        rotation = axes*path[:,None]
        if np.linalg.norm(np.diff(rotation,axis=0),axis=1).max()*fps > np.deg2rad(110.):
            return
        arm = np.isin(labels, [prefix+'upper_arm', prefix+'forearm'])
        for i in np.flatnonzero(path):
            if crowd[i] and np.linalg.norm(target[i,actor,arm][:,None]-crowd[i],axis=2).min() < .90:
                return
    keys = _arm_keys(context.scene, shot['first']+1, rigs, plans)
    if not keys:
        return
    backups = []
    accepted = False
    try:
        for rig in {r for _,r,_,_ in keys}:
            backups.append(AssemblyTrace._snapshot(rig))
        for frame, rig, bone, value in keys:
            bone.rotation_quaternion = value
            if not bone.keyframe_insert('rotation_quaternion', frame=frame, group=bone.name):
                return
        measured = _sample(context, shot, pair)
        if not measured or np.max(abs(measured[1]-target)) > .0001:
            return
        mesh = faces.tolist()
        active = np.flatnonzero(np.any(target!=vertices,axis=(1,2,3)))
        def check(array, pose):
            counts, gaps = [], []
            for i in active:
                pair = [_surface(points, mesh) for points in array[i]]
                counts.append(len(pair[0].overlap(pair[1])))
                gap = np.inf
                for actor in (0,1):
                    for index,name in enumerate(('left_forearm','right_forearm')):
                        fore = array[i,actor,labels==name]
                        origin = pose[i,actor,1+index]
                        face = fore[np.argsort(np.linalg.norm(fore-origin,axis=1))[-4:]]
                        samples = .5*(face[:,None]+face[None,:]).reshape(-1,3)
                        gap = min(gap, *(pair[1-actor].find_nearest(p)[3]
                                         for p in np.vstack((samples,face.mean(0)))))
                gaps.append(gap)
            return np.array(counts), np.array(gaps)
        if any(depth(measured[1][i]) > depth(vertices[i])+.00001 for i in active):
            return
        old, first = check(vertices, joints)
        new, last = check(measured[1], measured[2])
        if np.any((last>.10) & (first<=.10)) or np.any(last-first>.025):
            return
        if np.any(new>old) or np.count_nonzero(new)>=np.count_nonzero(old):
            return
        accepted = True
        return dict(resolved_frames=int(np.count_nonzero(old)-np.count_nonzero(new)))
    finally:
        for backup in backups:
            AssemblyTrace._dispose(backup, not accepted)


def finish(context, data):
    """Fit one shared path to the finished native segments before curve publication."""
    scene = context.scene
    saved = scene.frame_current, scene.frame_subframe
    report = []
    sampled_take = False
    fps = data['fps']
    try:
        for shot in data['shots']:
            pair = _partners(shot, fps)
            if not pair:
                continue
            sampled_take = True
            sampled = _sample(context, shot, pair)
            if sampled is None:
                continue
            turns, steps = _pose_plan(shot, pair, sampled, fps)
            plan = turns, steps, _missing_stance(scene, shot, sampled, steps)
            fitted = _refit(context, shot, pair, sampled, plan, fps) if any(plan) else None
            if fitted is None:
                fitted = _position(scene, shot, pair, sampled, fps)
            if fitted:
                arms = _clear_arms(context, shot, pair, fps)
                if arms:
                    fitted['arm_clearance'] = arms
                report.append(fitted)
    finally:
        if sampled_take:
            scene.frame_set(saved[0], subframe=saved[1])
    return report
