"""Construct persistent, jointly occluded contacts in the generator's world gauge."""
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

try:
    from . import people_contact_groups as tracks
    from . import previs_contact_performance as evidence
    from . import previs_geometry as geo
    from . import previs_support, previs_contact_view_angle
    from .previs_block_motion import align
except ImportError:
    import people_contact_groups as tracks
    import previs_contact_performance as evidence
    import previs_geometry as geo
    import previs_support
    import previs_contact_view_angle
    from previs_block_motion import align


_UP = np.array([0., 0., 1.])
_HUMAN_HEAD_RADIUS_M = .076


def _smoothstep(weight):
    weight = np.clip(weight, 0., 1.)
    return weight * weight * (3. - 2. * weight)


def _unit(vector):
    return vector / max(1.e-8, np.linalg.norm(vector))


def _horizontal(vector):
    return _unit(np.asarray(vector) * [1., 1., 0.])


def _yaw(forward):
    return np.column_stack((np.cross(_UP, forward), _UP, forward))


def _blend(before, after, weight):
    shape = before.shape
    change = Rotation.from_matrix((after @ before.swapaxes(-1, -2)).reshape(-1, 3, 3))
    delta = change.as_rotvec().reshape(*shape[:-2], 3) * weight[:, None, None]
    return Rotation.from_rotvec(delta.reshape(-1, 3)).as_matrix().reshape(shape) @ before


def _measurements(manifest, group, count, fps, size):
    source = evidence._source_clock(manifest, count, fps)
    native = source >= 0
    own = {str(track['id']): track for track in manifest.get('tracks', ())}
    rows = int(manifest['frames'])
    scale = np.asarray(size) / [manifest['width'], manifest['height']]
    result = np.full((count, len(group['tracks']), 3), np.nan)
    boxes = np.full((count, len(group['tracks']), 4), np.nan)
    independent = np.zeros(boxes.shape[:2], bool)
    for i, name in enumerate(group['tracks']):
        track = own[str(name)]
        points = tracks._heads(track, rows)
        values, seen = tracks._track_arrays(track, rows)
        result[native, i] = points[source[native]] * [*scale, scale[0]]
        boxes[native, i] = values[source[native]] * np.tile(scale, 2)
        independent[native, i] = seen[source[native]]
    outside = ~((result[..., :2] > 1).all(2) & (result[..., :2] < np.asarray(size)-1).all(2))
    result[outside | (result[..., 2] < 3)] = np.nan
    return result, boxes, independent


def _merged_intervals(group, heads, boxes, independent, fps, sustained):
    intervals = []
    for first, end in group['contact_ranges']:
        if intervals:
            last = intervals[-1][1]
            gap = first-last
            # A gap in the box tracker does not separate a still touching pair.
            close = np.linalg.norm(heads[last:first, 0, :2]-heads[last:first, 1, :2], axis=1)
            radius = np.sum(heads[last:first, :2, 2], axis=1)
            shared = np.any(independent[last:first], axis=1)
            merged = tracks._overlap(boxes[last:first, 0], boxes[last:first, 1]) > .25
            witness = float(np.mean(shared & (merged | (close < 1.65*radius)))) if gap else 1.
            if gap <= .5*fps or (sustained and witness >= .60):
                intervals[-1][1] = end
                continue
        intervals.append([first, end])
    return intervals


def _shape(bodies, actor, resource):
    scale = float(actor.get('height_scale', 1.))
    kind = actor['kind']
    body = bodies['joints'][kind] @ geo.MODEL_TO_BODY * scale
    height = float(np.ptp(bodies['vertices'][0, :, 2])) * scale
    joints = resource['joints'] @ geo.MODEL_TO_BODY * height
    verts = resource['vertices'] @ geo.MODEL_TO_BODY * height
    weights = resource['weights']
    torso = verts[weights[:, 0] > .999] - joints[0]
    skull = verts[weights[:, 15] > .999]
    head_center = (skull.min(0) + skull.max(0)) * .5
    radius = float(np.linalg.norm(skull-head_center,axis=1).max())
    return body, torso, float(joints[0, 1]-verts[:, 1].min()), head_center-joints[0], joints, radius


def _seed(rows, first, fps, seeds):
    roots, rotations = [], []
    for row, hint in zip(rows, seeds):
        indices = row['indices']
        last = first-1 if hint is None else min(first-1, hint+round(.15*fps))
        valid = np.flatnonzero((indices <= last) & (indices >= last-round(.5*fps)))
        if not len(valid):
            valid = np.array([np.argmin(abs(indices-first))])
        roots.append(np.median(row['root_positions'][valid], axis=0))
        rotations.append(row['world_rotations'][valid[len(valid)//2]])
    return np.asarray(roots), np.asarray(rotations)


def _approach(rows, first, end, cameras, thickness, reliability):
    ticks = np.arange(first, end+1)
    roots = np.stack([np.column_stack([np.interp(ticks, row['indices'], column)
                                        for column in row['root_positions'].T]) for row in rows], axis=1)
    axis = -cameras[ticks, :3, 2]
    strength = _smoothstep(np.linspace(0., 1., len(ticks)))
    if roots.shape[1] == 2:
        difference = np.einsum('ti,ti->t', roots[:,1]-roots[:,0], axis)
        offset = axis * ((difference - np.clip(difference,-thickness,thickness))*strength)[:,None]
        # Keep the actor with more independent observations as the depth witness.
        adjust = int(reliability[1] < reliability[0])
        roots[:,adjust] += offset if adjust == 0 else -offset
    return roots


def limit_root_steps(roots, indices, intervals):
    # Steady running is valid. Only limit an isolated step surrounded by
    # actual adjacent exposures and keep the constructed interval fixed.
    roots = roots.copy()
    if len(roots)<4 or not intervals:
        return roots
    locked = np.zeros(len(indices), bool)
    for first,end in intervals:
        locked |= (indices >= first)&(indices < end)
    anchors = np.flatnonzero(locked)
    if not len(anchors):
        return roots
    adjacent = np.diff(indices)==1
    original = np.linalg.norm(np.diff(roots,axis=0),axis=1)
    budgets = np.full(len(original), np.inf)
    measured = adjacent[:-2]&adjacent[1:-1]&adjacent[2:]
    budgets[1:-1] = np.where(measured,original[:-2]+original[2:]+.05,np.inf)

    def constrain(i,j):
        difference = roots[i]-roots[j]
        length = np.linalg.norm(difference)
        budget = budgets[min(i,j)]
        if length > budget:
            roots[i] = roots[j]+difference*(budget/length)

    for i in range(anchors[0]-1,-1,-1):
        constrain(i,i+1)
    for i in range(anchors[0]+1,len(indices)):
        if not locked[i]:
            constrain(i,i-1)
    for i in range(anchors[-1]-1,anchors[0],-1):
        if not locked[i]:
            constrain(i,i+1)
    return roots


def _layout(seed_roots, seed_pose, shapes, direction, *, separate=False, minimum_gap=0.):
    count = len(seed_roots)
    roots = seed_roots.copy()
    centre = roots.mean(0)
    forward = []
    for index in range(count):
        if index < 2:
            toward = direction * (1 if index == 0 else -1)
        else:
            toward = _horizontal(centre-roots[index])
        original = _horizontal(seed_pose[index,0,:,2])
        facing = original if separate and original.any() else toward
        forward.append(_yaw(facing))
    forward = np.asarray(forward)
    left = shapes[0][1] @ forward[0].T
    right = shapes[1][1] @ forward[1].T
    clearance = np.max(left@direction) - np.min(right@direction) + (.05 if separate else .018)
    gap = float(max(clearance, minimum_gap))
    roots[:2, :2] = centre[:2] + np.array([-.5, .5])[:, None]*gap*direction[:2]
    # Extend the contact graph from the best-observed pair. A later member
    # takes the closest clear placement along its last established direction.
    for i in range(2, count):
        offset = _horizontal(seed_roots[i]-centre)
        if not offset.any():
            offset = np.cross(_UP, direction)
        projections = [np.max((shapes[j][1] @ forward[j].T + roots[j]) @ offset) for j in range(i)]
        clearance = max(projections) - np.min((shapes[i][1] @ forward[i].T) @ offset)
        roots[i, :2] = centre[:2] + (clearance-centre@offset+.04)*offset[:2]
    floor = float(np.median([seed_roots[i, 2]-shape[2] for i, shape in enumerate(shapes)]))
    roots[:, 2] = floor + np.array([shape[2] for shape in shapes])
    return roots, forward


def _pose(shape, yaw, initial):
    rest = shape[0]
    pose = np.broadcast_to(yaw, initial.shape).copy()
    for hip, knee, ankle, toe in ((1, 4, 7, 10), (2, 5, 8, 11)):
        # The original rest leg is slightly bowed. Construct both segments
        # on the same nearly vertical axis, retaining resting foot rotations.
        axis = yaw @ (rest[ankle]-rest[hip])
        axis[:2] *= .35
        for parent, child in ((hip, knee), (knee, ankle)):
            segment = yaw @ (rest[child]-rest[parent])
            pose[parent] = align(segment, axis) @ yaw
        pose[[ankle, toe]] = yaw
    for j in (13, 14, 16, 17, 18, 19, 20, 21, 22, 23):
        # Carry a plausible early shoulder into the transition. The native
        # pass uses actual wrist and torso shells to build the contact arms.
        parent = geo.PARENTS[j]
        local = initial[parent].T @ initial[j]
        pose[j] = pose[parent] @ local
    return pose


def _project_many(points, views, lenses, centers):
    offsets = points-centers[:,None]
    camera = np.einsum('tni,tij->tnj',offsets,views[:,:3,:3])
    depth = -camera[...,2]
    image = camera[...,:2]*np.array([1.,-1.])/np.maximum(.12,depth)[...,None]
    return image*lenses[:,None,[0,1],[0,1]]+lenses[:,None,:2,2],depth


def _head_center(poses,roots,shapes):
    heads = []
    for i,shape in enumerate(shapes):
        rest = shape[4]
        positions = previs_support.joint_positions(poses[:,i],roots[:,i],rest)
        offset = shape[3]+rest[0]-rest[15]
        heads.append(positions[:,15]+poses[:,i,15]@offset)
    return np.stack(heads,axis=1)


def _limited_swing(before, goal, maximum):
    step = Rotation.from_matrix(align(before,goal)).as_rotvec()
    step *= min(1.,maximum/max(1.e-8,np.linalg.norm(step)))
    return Rotation.from_rotvec(step).as_matrix()


def _bring_heads_together(poses, roots, shapes, heads, observed_radius, fps):
    centres = _head_center(poses,roots,shapes)
    known = np.isfinite(heads[:,:2,:2]).all((1,2))&(observed_radius>2.)
    span = np.linalg.norm(heads[:,1,:2]-heads[:,0,:2],axis=1)
    scale = np.ones(len(poses))
    if known.any():
        scale = np.interp(np.arange(len(poses)),np.flatnonzero(known),
                          np.clip(span[known]/(2.*observed_radius[known]),1.0,1.36))
    scale = gaussian_filter1d(scale,max(1.,.23*fps),mode='nearest')
    torso_parts = [3,6,9,12,13,14,15,16,17,18,19,20,21,22,23]
    for i,shape in enumerate(shapes):
        j = 1-i if i<2 else int(np.argmin(np.linalg.norm(roots[0,:2]-roots[0,i],axis=1)))
        vector = centres[:,j]-centres[:,i]
        distance = np.linalg.norm(vector,axis=1)
        safe = (shape[5]+shapes[j][5]+.008)*scale
        reach = (np.maximum(0.,distance-safe)*.5/np.maximum(.1,distance))[:,None]*vector
        positions = previs_support.joint_positions(poses[:,i],roots[:,i],shape[4])
        for k,delta in enumerate(reach):
            line = centres[k,i]-positions[k,3]
            lean = _limited_swing(line,line+.74*delta,np.deg2rad(6.5))
            poses[k,i,torso_parts] = lean @ poses[k,i,torso_parts]
            neck = positions[k,12]-positions[k,3]
            line = lean@(line-neck)
            turn = _limited_swing(line,line+.26*delta,np.deg2rad(15.))
            poses[k,i,[12,15]] = turn @ poses[k,i,[12,15]]


def _track_head(poses, roots, shapes, cameras, lenses, heads, fps):
    centres = _head_center(poses,roots,shapes)
    for i,shape in enumerate(shapes):
        valid = np.flatnonzero(np.isfinite(heads[:,i]).all(1))
        if len(valid)<3:
            continue
        view = cameras[valid,:3,:3]
        camera = cameras[valid,:3,3]
        local = np.einsum('ti,tij->tj',centres[valid,i]-camera,view)
        seen = heads[valid,i]
        lens = lenses[valid]
        local[:,0] = (seen[:,0]-lens[:,0,2])*(-local[:,2])/lens[:,0,0]
        local[:,1] = (lens[:,1,2]-seen[:,1])*(-local[:,2])/lens[:,1,1]
        shift = camera+np.einsum('tij,tj->ti',view,local)-centres[valid,i]
        shift = np.clip(shift,-.036,.036)
        offsets = np.column_stack([np.interp(np.arange(len(poses)),valid,x) for x in shift.T])
        offsets = gaussian_filter1d(offsets,max(1.,.19*fps),axis=0,mode='nearest')
        joints = previs_support.joint_positions(poses[:,i],roots[:,i],shape[4])
        for t,move in enumerate(offsets):
            line = centres[t,i]-joints[t,12]
            swing = _limited_swing(line,line+move,np.deg2rad(12.))
            poses[t,i,[12,15]] = swing @ poses[t,i,[12,15]]


def _head_clearance(poses, initial, roots, shapes, fps):
    from scipy.ndimage import minimum_filter1d

    pairs = [(i,j) for i in range(len(shapes)) for j in range(i+1,len(shapes))]
    weights = np.ones(len(poses))
    posed = poses.copy()
    for factor in (.85,.65,.45,.25,0.):
        centres = _head_center(poses,roots,shapes)
        risky = np.logical_or.reduce([np.linalg.norm(centres[:,i]-centres[:,j],axis=1)
                                     < shapes[i][5]+shapes[j][5]+.003 for i,j in pairs])
        if not risky.any():
            break
        weights[risky] = factor
        for i in range(len(shapes)):
            poses[:,i] = _blend(initial[:,i],posed[:,i],weights)
    weights = minimum_filter1d(weights, size=max(3,round(.16*fps)|1),mode='nearest')
    weights = np.minimum(weights,gaussian_filter1d(weights,max(.5,.06*fps),mode='nearest'))
    for i in range(len(shapes)):
        poses[:,i] = _blend(initial[:,i],posed[:,i],weights)


def _arm_style(poses, heads, core, ids, scales, fps):
    output, sources = {}, {}
    for i, who in enumerate(ids):
        peers = [k for k in range(len(ids)) if k != i]
        partner = min(peers,key=lambda k: abs(scales[k]-scales[i]))
        # Source vertical order is useful if the relative standing height is
        # not measurable. Take it over the earliest independently visible heads.
        early = core[:max(4,round(.8*fps))]
        difference = heads[early,i,1]-heads[early,partner,1]
        difference = difference[np.isfinite(difference)]
        shorter = (scales[i] < scales[partner] if abs(scales[i]-scales[partner]) >= .02
                   else len(difference) and np.median(difference)>0)
        styled, evidence_type = {}, {}
        for side, wrist in (('left',9),('right',10)):
            seen = poses[core,i,wrist]
            votes, available = np.zeros(len(seen),bool),np.zeros(len(seen),bool)
            for k in peers:
                target = heads[core,k]
                valid = (seen[:,2] >= .62)&np.isfinite(target).all(1)
                gap = np.linalg.norm(seen[:,:2]-target[:,:2],axis=1)
                available |= valid
                votes |= valid & (gap <= 1.75*target[:,2])
            minimum = max(3,round(.16*fps))
            if available.sum() >= minimum and votes.sum()>=max(minimum,.50*available.sum()):
                styled[side],evidence_type[side] = 'neck','visible'
            else:
                styled[side],evidence_type[side] = ('neck' if shorter else 'waist'),'default'
        output[str(who)],sources[str(who)]=styled,evidence_type
    return output,sources


def _body_coverage(visible, boxes, observed, rows, core, image_height):
    # After rival rejection, an independent shoulder plus hip anchors a
    # body. In a tight bottom crop use a face and shoulder instead. Do
    # not count predicted boxes, off-screen samples or missing world rows.
    shoulder = visible[:,:,5:7].any(2)
    hip = visible[:,:,11:13].any(2)
    closeup = ((boxes[:,:,3] >= .94*image_height)
               & (boxes[:,:,3]-boxes[:,:,1] >= .5*image_height)
               & (visible[:,:,:5].sum(2) >= 2))
    available = np.stack([np.isin(core,row['indices']) for row in rows],axis=1)
    return (observed & available & shoulder & (hip | closeup)).mean(0)


def _rejoin_root(root, indices, baseline, leader, offset, first, end, fade, fps, bounds):
    """A merged crop can put the lost body metres away even just after release.
    Bridge that depth error to a reachable world sample, avoiding an abrupt
    return to the contaminated track. Do not propagate inferred arm poses.
    """
    near, far = first, end
    for sign, edge in ((-1,first),(1,end-1)):
        delta = (indices-edge)*sign
        take = np.flatnonzero((delta>0)&(indices>=bounds[0])&(indices<bounds[1]))[::sign]
        if not len(take):
            continue
        elapsed = delta[take]
        reference = np.column_stack([np.interp(indices[take],leader['indices'],column)
                                     for column in leader['root_positions'].T]) + offset
        error = baseline[take]-reference
        distance = np.linalg.norm(error,axis=1)
        if distance[elapsed<=fade].max(initial=0.) < 1.:
            continue
        # A transition should cost at most a normal walking pace relative
        # to the visible person. Recover measured translation at its end.
        budget = 1.2*elapsed/fps
        reachable = np.flatnonzero((elapsed>=fade)&(distance<=np.minimum(1.25,budget)))
        last = int(reachable[0]) if len(reachable) else len(take)-1
        blend = _smoothstep(elapsed[:last+1]/elapsed[last])
        correction = error[last]*min(1.,budget[last]/max(1.e-8,distance[last]))
        root[take[:last+1]] = reference[:last+1]+blend[:,None]*correction
        near,far = min(near,int(indices[take[last]])),max(far,int(indices[take[last]])+1)
    return near,far


def _follow_observed(rows, shapes, anchor, hidden, core, fps, seed_roots, seed_pose,
                     cameras, intrinsics, heads, owned, bounds):
    """B keeps the observed performer intact. Only the lost track is rebuilt."""
    first, end = int(core[0]), int(core[-1]+1)
    fade = max(2, int(np.ceil(.5*fps)))
    near, far = max(bounds[0],first-fade), min(bounds[1],end+fade)
    transition = [near,far]
    span = np.arange(near,far)
    weight = _smoothstep(np.minimum((span-near)/max(1,first-near),
                                     (far-span)/max(1,far-end)))
    weight[(span >= first) & (span < end)] = 1.
    weight[owned[span]] = 0.
    leader = rows[anchor]
    motion = np.column_stack([np.interp(span,leader['indices'],column)
                              for column in leader['root_positions'].T])
    # Preserve the last approach side in world space. A bad root yaw on
    # the measured actor must never orbit the hidden actor around them.
    offsets = []
    for i in hidden:
        row = rows[i]
        axis = _horizontal(seed_roots[i]-seed_roots[anchor])
        if not axis.any():
            axis = _horizontal(cameras[first,:3,0])
            delta = heads[core,i,0]-heads[core,anchor,0]
            valid = np.isfinite(delta)
            if valid.any() and np.median(delta[valid]) < 0.:
                axis = -axis
        direction = _horizontal(seed_pose[i,0,:,2])
        yaw = _yaw(direction if direction.any() else -axis)
        distance = np.linalg.norm((seed_roots[i]-seed_roots[anchor])[:2])
        extent = (shapes[i][1] @ yaw.T @ axis).min()
        depth = (shapes[anchor][1] @ seed_pose[anchor,0].T @ axis).max()-extent
        for j,offset,rotation in offsets:
            depth = max(depth,(shapes[j][1] @ rotation.T @ axis).max()+offset@axis-extent)
        gap = max(depth+.025, min(distance, .8*shapes[i][2]))
        offset = gap*axis
        offsets.append((i,offset,yaw))
        roots = motion + offset
        roots[:,2] = np.median(motion[core-near,2])-shapes[anchor][2]+shapes[i][2]
        standing = _pose(shapes[i],yaw,seed_pose[i])
        pose = np.broadcast_to(standing,(len(span),1,*standing.shape)).copy()
        _track_head(pose,roots[:,None], [shapes[i]], cameras[span],intrinsics[span],
                    heads[span,i:i+1],fps)
        indices = np.union1d(row['indices'],core)
        source = np.searchsorted(row['indices'],indices).clip(0,len(row['indices'])-1)
        target = np.flatnonzero((indices>=near)&(indices<far))
        ticks = indices[target]-near
        blend = weight[ticks]
        baseline = row['root_positions'][source]
        root = baseline.copy()
        joints = row['world_rotations'][source].copy()
        root[target] += blend[:,None]*(roots[ticks]-root[target])
        low,high = _rejoin_root(root,indices,baseline,leader,
                                offset+_UP*(shapes[i][2]-shapes[anchor][2]),
                                first,end,fade,fps,bounds)
        transition = [min(transition[0],low),max(transition[1],high)]
        joints[target] = _blend(joints[target],pose[ticks,0],blend)
        row.update(indices=indices,root_positions=root,world_rotations=joints)
        for key in ('roots','rotations'):
            if key in row:
                row[key] = row[key][source]
    return transition, [offset.tolist() for _,offset,_ in offsets]


def solve(world, cameras, intrinsics, bodies, fps, manifest, groups, observations, block_model):
    """Use independent heads when present and a separated upright D pose otherwise."""
    count = len(cameras)
    size = (observations['width'], observations['height'])
    output = cameras.copy()
    actors = [dict(row) for row in world]
    reports, resolved = [], []
    owned = np.zeros(count, bool)
    subjects = observations.get('semantic', {}).get('subjects', ())
    actions = sorted({str(action).lower() for subject in subjects for action in subject.get('actions', ())})
    sustained = any(part in action for action in actions for part in ('embrac', 'hug', 'kiss', 'hold'))
    bone_resource = 'previs-block.npz' if block_model == 'CLASSIC' else 'previs-reference.npz'
    with np.load(Path(__file__).with_name(bone_resource), allow_pickle=False) as source:
        resource = {key: source[key] for key in ('vertices', 'joints', 'weights')}
    for group in groups:
        made, adopted = [], []
        info = dict(group, construction=made, construction_ranges=[],
                    adopted_ranges=adopted, camera_ranges=[], transition_ranges=[], rigid_transition_ranges=[])
        resolved.append(info)
        report = dict(id=group['id'], members=group['members'], source_actions=actions, ranges=[])
        reports.append(report)
        by_id = {str(row['person_id']): row for row in actors}
        if any(str(who) not in by_id for who in group['tracks']):
            report['reason'] = 'missing_world_track'
            continue
        rows = [by_id[str(who)] for who in group['tracks']]
        if len(rows) < 2:
            continue
        heads, boxes, independent = _measurements(manifest, group, count, fps, size)
        poses = evidence._poses(manifest, group, observations, count, fps)
        ids = list(group['members'])
        if len(rows) > 2:
            reliability = independent.sum(0) + np.isfinite(heads).all(2).sum(0)
            links = {frozenset(edge['members']) for edge in group['edges']}
            ordered = [int(reliability.argmax())]
            while len(ordered) < len(rows):
                remain = set(range(len(rows)))-set(ordered)
                connected = [i for i in remain if any(frozenset((ids[i],ids[j])) in links for j in ordered)]
                ordered.append(max(connected or remain,key=lambda i: (reliability[i],-i)))
            ids = [ids[i] for i in ordered]
            rows = [rows[i] for i in ordered]
            heads, boxes, independent, poses = (value[:,ordered] for value in (heads,boxes,independent,poses))
        shapes = [_shape(bodies, row, resource) for row in rows]
        radii, order, front_confidence = previs_contact_view_angle.witnesses(
            manifest,[str(row['person_id']) for row in rows],count,fps,size[0])

        intervals = _merged_intervals(group, heads, boxes, independent, fps, sustained)
        for index,(first, end) in enumerate(intervals):
            fade = max(2, int(np.ceil(.5*fps)))
            core = np.arange(first,end)
            if len(core)<2:
                continue
            visible = evidence._observed(poses[core], np.asarray(size))
            coverage = _body_coverage(visible,boxes[core],independent[core],rows,core,size[1])
            reliable = np.flatnonzero(coverage >= .65)
            if len(reliable):
                hidden = np.flatnonzero(coverage < .65)
                interval = [int(first),int(end)]
                transition = interval
                entry = dict(range=interval, grade='B' if len(hidden) else 'A',
                             fade_frames=fade if len(hidden) else 0, arms={}, arm_sources={},
                             observed_tracks=[str(rows[i]['person_id']) for i in reliable],
                             hidden_tracks=[str(rows[i]['person_id']) for i in hidden],
                             body_coverage={str(row['person_id']):round(float(value),4)
                                            for row,value in zip(rows,coverage)})
                if len(hidden):
                    anchor = int(coverage.argmax())
                    seed_roots, seed_pose = _seed(rows,first,fps,[None]*len(rows))
                    bounds = (intervals[index-1][1] if index else 0,
                              intervals[index+1][0] if index+1<len(intervals) else count)
                    transition, offsets = _follow_observed(
                        rows,shapes,anchor,hidden,core,fps,seed_roots,seed_pose,
                        output,intrinsics,heads,owned,bounds)
                    entry.update(anchor_track=str(rows[anchor]['person_id']),relative_xy_m=[v[:2] for v in offsets],
                                 rejoin_range=transition)
                # Never lock A/B in the W4 cast solver. The transition
                # protects source poses from replacement by joint inference.
                info['transition_ranges'].append(transition)
                adopted.append(interval)
                made.append(entry)
                report['ranges'].append(dict(entry, collision_stage='W4'))
                continue
            if 0 < count-end < fade and not any(seed.get('after') is not None for seed in group['seeds'].values()):
                end = count
            core = np.arange(first, end)
            if len(core) < 2 or owned[core].any():
                continue
            paired = np.isfinite(heads[core, :2]).all((1, 2))
            grade = 'C' if paired.sum() >= 3 else 'D'
            hints = [group.get('seeds', {}).get(str(who), {}).get('before') for who in ids]
            seed_roots, seed_pose = _seed(rows, first, fps, hints)
            near = max(0,first-max(fade,round(.9*fps)))
            far = min(count,end+fade)
            scale = [float(row.get('height_scale',1.)) for row in rows]
            span = np.arange(near,far)
            if grade == 'C':
                angle, bearing, front, orientation_measured, observed_radius = previs_contact_view_angle.target(
                    heads[span],radii[span],order[span],front_confidence[span],
                    output[span],intrinsics[span],boxes[span],fps,first-near)
                reference = angle[first-near]
                axis = np.array([np.cos(reference),np.sin(reference),0.])
                approach = _approach(rows,near,first,output,.28,independent[near:first].sum(0))
                seed_roots = approach[-1]
            else:
                axis = _horizontal(seed_roots[1]-seed_roots[0])
                if not axis.any():
                    axis = _horizontal(output[first,:3,0])
                approach = _approach(rows,near,first,output,.28,independent[near:first].sum(0))
            # The verified Reference embrace library seats the stock pair at
            # 40 cm. Preserve the same space at the calibrated body scale.
            minimum_gap = .40*np.mean(scale[:2]) if grade == 'C' else 0.
            fixed, headings = _layout(seed_roots, seed_pose, shapes, axis,
                                      separate=grade=='D', minimum_gap=minimum_gap)
            standing = np.stack([_pose(shape, heading, seed)
                                 for shape, heading, seed in zip(shapes, headings, seed_pose)])
            enter = (span-near)/max(1,first-near)
            leave = (far-span)/max(1,far-end) if end<count else np.ones(len(span))
            weights = _smoothstep(np.minimum(enter,leave))
            weights[(span>=first)&(span<end)] = 1.
            weights[owned[span]] = 0.
            target_roots = np.broadcast_to(fixed,(len(span),*fixed.shape)).copy()
            target_pose = np.broadcast_to(standing,(len(span),*standing.shape)).copy()
            original_camera = output[span,:3,3].copy()
            target_views = output[span].copy()
            if grade == 'C':
                turn = Rotation.from_rotvec((angle-reference)[:,None]*_UP).as_matrix()
                midpoint = fixed.mean(0)
                target_roots = midpoint+(fixed-midpoint) @ turn.swapaxes(-1,-2)
                target_pose = turn[:,None,None] @ standing
                upright = target_pose.copy()
                _bring_heads_together(target_pose,target_roots,shapes,heads[span],observed_radius,fps)
                _head_clearance(target_pose,upright,target_roots,shapes,fps)
                aligned_heads = _head_center(target_pose,target_roots,shapes)
                target_views[:,:3,3] = previs_contact_view_angle.fit_camera(
                    target_views,intrinsics[span],heads[span],radii[span],aligned_heads,
                    [shape[5] for shape in shapes],_HUMAN_HEAD_RADIUS_M*np.asarray(scale),fps)
                _track_head(target_pose,target_roots,shapes,target_views,intrinsics[span],heads[span],fps)
                _head_clearance(target_pose,upright,target_roots,shapes,fps)
                target_views[:,:3,3] = previs_contact_view_angle.keep_visible_heads(
                    target_views,intrinsics[span],heads[span],radii[span],_head_center(target_pose,target_roots,shapes),
                    [shape[5] for shape in shapes],size,fps)
            shift = (target_views[:, :3, 3]-original_camera)*weights[:, None]
            output[span, :3, 3] += shift
            for i, row in enumerate(rows):
                source_indices, indices = row['indices'], np.union1d(row['indices'], core)
                old_indices = np.searchsorted(source_indices, indices)
                old_indices = old_indices.clip(0, len(source_indices)-1)
                root = row['root_positions'][old_indices].copy()
                joints = row['world_rotations'][old_indices].copy()
                take = np.flatnonzero((indices>=near)&(indices<far))
                take = take[weights[indices[take]-near]>0.]
                ticks = indices[take]-near
                weight = weights[ticks]
                opening = ticks < first-near
                root[take[opening]] = approach[ticks[opening],i]
                root[take] += (target_roots[ticks,i]-root[take])*weight[:, None]
                joints[take] = _blend(joints[take], target_pose[ticks, i], weight)
                row.update(indices=indices, root_positions=root, world_rotations=joints)
                for key in ('roots', 'rotations'):
                    if key in row:
                        row[key] = row[key][old_indices]
            for row in actors:
                if str(row['person_id']) in group['tracks']:
                    continue
                ix = row['indices']
                move = np.flatnonzero((ix >= near) & (ix < far))
                if len(move):
                    row['root_positions'] = row['root_positions'].copy()
                    row['root_positions'][move] += shift[ix[move]-near]
            owned[core] = True
            interval = [int(first), int(end)]
            adopted.append(interval)
            info['construction_ranges'].append(interval)
            if grade == 'C':
                info['camera_ranges'].append(interval)
            info['transition_ranges'].append([int(near),int(far)])
            info['rigid_transition_ranges'].append([int(near),int(far)])
            arms,sources = _arm_style(poses,heads,core,ids,scale,fps) if grade == 'C' else ({},{})
            row = dict(range=interval, grade=grade, fade_frames=fade, arms=arms, arm_sources=sources)
            made.append(row)
            held = target_roots[(span>=first)&(span<end)]
            fit = {}
            if grade == 'C':
                live = (span>=first)&(span<end)
                measured_heads = _head_center(target_pose[live],target_roots[live],shapes)
                uv,_ = _project_many(measured_heads,target_views[live],intrinsics[core],
                                     target_views[live,:3,3])
                line = target_roots[live,1]-target_roots[live,0]
                line[:,2] = 0.
                ray = target_roots[live,:2].mean(1)-target_views[live,:3,3]
                ray[:,2] = 0.
                line /= np.maximum(1.e-8,np.linalg.norm(line,axis=1))[:,None]
                ray /= np.maximum(1.e-8,np.linalg.norm(ray,axis=1))[:,None]
                actual = np.degrees(np.arccos(np.clip(abs(np.sum(line*ray,axis=1)),0.,1.)))
                expected = np.degrees(bearing[live])
                known_direction = orientation_measured[live]
                fit['source_view_angle_witnessed'] = int(known_direction.sum())
                fit['source_view_angle_matches_25_deg'] = int(np.count_nonzero(
                    known_direction&(abs(expected-actual)<=25.)))
                fit['source_view_angle_by_exposure'] = [
                    dict(exposure=int(t),target_deg=round(float(b),3),construction_deg=round(float(a),3),
                         raw_radius_witness=bool(known),front_member=str(ids[0 if f>0. else 1]))
                    for t,b,a,known,f in zip(core,expected,actual,known_direction,front[live])]
                distances = np.linalg.norm(uv-heads[core,:,:2],axis=2)
                valid = np.isfinite(distances)
                if valid.any():
                    fit['head_center_median_px'] = float(np.median(distances[valid]))
                    fit['head_center_median_image_height'] = fit['head_center_median_px']/size[1]
                centers = output[core,:3,3]
                net = float(np.linalg.norm(centers[-1]-centers[0]))
                fit['camera_net_m'] = net
                fit['camera_path_to_net'] = (float(np.linalg.norm(np.diff(centers,axis=0),axis=1).sum()/net)
                                             if net>1.e-6 else None)
            report['ranges'].append(dict(row, dual_head_exposures=int(paired.sum()), **fit,
                midpoint_path_m=float(np.linalg.norm(np.diff(held.mean(1),axis=0),axis=1).sum()),
                torso_spacing_std_m=float(np.linalg.norm(held[:,1]-held[:,0],axis=1).std()),
                camera_path_m=float(np.linalg.norm(np.diff(output[core,:3,3], axis=0), axis=1).sum()),
                pelvis_separation_m=float(np.linalg.norm(fixed[1,:2]-fixed[0,:2])),
                height_scales=[float(actor.get('height_scale', 1.)) for actor in rows]))
    adopted_ticks = np.zeros(count,bool)
    for group in resolved:
        for a,b in group['adopted_ranges']:
            adopted_ticks[a:b] = True
    return output, actors, resolved, dict(groups=reports, adopted=int(adopted_ticks.sum()))
