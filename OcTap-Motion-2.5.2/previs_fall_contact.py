"""Retain measured wrist exchanges around a fall on the stock block rig."""
import json
from pathlib import Path
from zipfile import BadZipFile

import numpy as np


def _poses(shot, actors, size, fps):
    """Distinct measured detector runs on the same decoded clock, including overlapping wrists."""
    from .people_contact_groups import _track_arrays, source_clock

    if len(actors) != 2 or shot.get('held_props') or shot.get('contact_groups'):
        return
    ids = [set(map(str, actor.get('source_person_ids', ()))) for actor in actors]
    if not all(ids) or ids[0] & ids[1]:
        return
    try:
        folder = Path(shot['camera']).parent.parent
        people = json.loads((folder/'people.json').read_text('utf8'))
        n = int(people['frames'])
        wh = np.array([people['width'],people['height']],float)
        scale = np.asarray(size)/np.maximum(1.,wh)
        if min(wh)<2 or abs(scale[0]-scale[1])*min(wh)>2*max(scale) or people.get('cut_frames'):
            return
        ticks = source_clock(people, int(shot['end'])-int(shot['first']), fps)
        tracks = {str(row['id']):row for row in people['tracks']}
        result = []
        for members in ids:
            output = np.zeros((len(ticks),17,3))
            occupied = np.zeros(len(ticks),bool)
            for key in members:
                track = tracks[key]
                boxes, observed = _track_arrays(track,n)
                with np.load(track['pose_observations'],allow_pickle=False) as record:
                    src, valid = record['keypoints'], record['measured_joints']
                    kind = record['kind_names'][record['observation_kind']]
                    if (src.shape!=(n,17,3) or valid.shape!=(n,17) or kind.shape!=(n,)
                            or not np.array_equal(record['decoded_source_frames'], people['decoded_source_frames'])):
                        return
                use = (ticks>=0) & observed[ticks] & (kind[ticks]=='measured')
                if (occupied & use).any():
                    return
                occupied |= use
                xy = src[:,:,:2]
                inside = ((xy>=boxes[:,None,:2]) & (xy<=boxes[:,None,2:])).all(2)
                mask = inside & valid.astype(bool) & np.isfinite(src).all(2)
                output[use] = np.where(mask[:,:,None],src,0.)[ticks[use]]
            output[:,:,:2] *= scale
            result.append(output)
        return result
    except (OSError, ValueError, KeyError, IndexError, TypeError, BadZipFile, EOFError):
        return


def _arm(pose, side):
    return pose[:, [5+side,7+side,9+side]]


def _rise(arm, height):
    shoulder, elbow, wrist = arm.transpose(1,0,2)
    return ((arm[:,:,2].min(1)>.57) & (shoulder[:,1]-wrist[:,1]>.14*height)
            & (shoulder[:,1]>elbow[:,1]) & (elbow[:,1]>wrist[:,1]))


def _match(poses, floor, fps, height):
    """Require a sustained approach from opposite sides and a second witnessed grip on the raised arm."""
    a,b = poses
    found = []
    for side in (0,1):
        arm = _arm(a,side)
        rising = _rise(arm,height) & floor
        if rising.sum()<max(4,.25*fps):
            continue
        for other in (0,1):
            partner = _arm(b,other)
            gap = np.linalg.norm(arm[:,2,:2]-partner[:,2,:2],axis=1)
            near = ((np.minimum(arm[:,:,2],partner[:,:,2]).min(1)>.58)
                    & (gap<.075*height))
            opposed = (arm[:,2,0]-arm[:,0,0])*(partner[:,2,0]-partner[:,0,0])
            approach = np.flatnonzero(near & ~floor & (opposed<-(.08*height)**2))
            if len(approach) < max(4,.25*fps):
                continue
            for hold in (0,1):
                pin = _arm(b,hold)
                separation = np.linalg.norm(arm[:,2,:2]-pin[:,2,:2],axis=1)
                grip = np.flatnonzero(rising & (pin[:,:,2].min(1)>.52) & (separation<.08*height)
                                      & (pin[:,2,1]-pin[:,0,1]>.1*height))
                if len(grip) >= max(4,.15*fps) and grip[0]>approach[-1]:
                    found.append((side,other,hold,approach,grip,rising))
    stable = [row for row in found if np.sum(np.diff(row[4])<=.12*fps)>=max(3,.18*fps)
              and np.max(np.diff(row[3]))<=.42*fps and np.max(np.diff(row[4]))<=.85*fps]
    if len(stable)==1:
        return stable[0]


def _window(shot, actor, size, fps, floor):
    actors = shot.get('actors', ())
    if len(actors)!=2 or not any(a['id']==actor['id'] for a in actors):
        return
    partner = next((a for a in actors if a['id']!=actor['id']),None)
    if not partner:
        return
    poses = _poses(shot,(actor,partner),size,fps)
    if not poses:
        return
    match = _match(poses,floor,fps,size[1])
    if match:
        return poses, match


def impact_evidence(shot, actor, size, fps, source, indices, fall):
    """Recover the raised arm and corroborated hip positions on the grounded actor."""
    floor = np.zeros(shot['end']-shot['first'],bool)
    floor[indices] = fall
    event = _window(shot, actor, size, fps, floor)
    if not event:
        return source, None
    poses, (side,_,_,_,grip,rising) = event
    # A moving hand at impact is not yet a stationary pin.
    rows = np.flatnonzero(rising[indices] & (indices>=grip[0]))
    arm = np.array([5,7,9])+side
    observed = source.copy()
    observed[np.ix_(rows,arm)] = poses[0][np.ix_(indices[rows],arm)]
    # During impact overlapping torsos can mask a hip even when the knee
    # and both ankles independently agree on the actor and source exposure.
    for leg in (0,1):
        joint = 11+leg
        witnesses = [13+leg,15,16]
        raw = poses[0][indices]
        valid = (source[:,joint,2]==0.) & (raw[:,joint,2]>.65)
        both = np.minimum(source[:,witnesses,2],raw[:,witnesses,2])
        error = np.linalg.norm(source[:,witnesses,:2]-raw[:,witnesses,:2],axis=2)
        take = valid & (both.min(1)>.6) & (error.max(1)<.02*size[1])
        observed[take,joint] = raw[take,joint]
    return observed, side

def _unit(v):
    return v / max(1.e-8,np.linalg.norm(v))


def _chain(rig, side):
    prefix = 'right_' if side else 'left_'
    bones = [rig.pose.bones.get(prefix+k) for k in ('upper_arm','forearm','hand')]
    if not all(b and b.rotation_mode=='QUATERNION' for b in bones):
        return
    shoulder, elbow, wrist = (np.array(rig.matrix_world@bone.head) for bone in bones)
    # The stock REFERENCE block's distal face is beyond the wrist control.
    tip = wrist+.435*(wrist-elbow)
    return bones, shoulder, elbow, wrist, tip


def _surface(rig, side):
    prefix = 'right_' if side else 'left_'
    for obj in rig.children:
        if obj.type!='MESH' or obj.hide_render:
            continue
        group = obj.vertex_groups.get(prefix+'forearm')
        if not group:
            continue
        ids = [v.index for v in obj.data.vertices
               if any(g.group==group.index and g.weight>.99 for g in v.groups)]
        if len(ids)==8:
            return obj,ids


def _box(graph, surface):
    obj, ids = surface
    mesh = obj.evaluated_get(graph)
    return np.array([tuple(mesh.matrix_world @ mesh.data.vertices[i].co) for i in ids])


def _axes(vertices):
    # Recover the three incident edge directions of the rigid cuboid.
    delta = vertices[1:]-vertices[0]
    edges = []
    for edge in delta[np.argsort(np.linalg.norm(delta,axis=1))]:
        if all(abs(_unit(edge)@other)<.02 for other in edges):
            edges.append(_unit(edge))
        if len(edges)==3:
            break
    return np.array(edges)


def _separation(first,second):
    a,b = _axes(first),_axes(second)
    if min(len(a),len(b))<3:
        return np.inf
    cross = np.cross(a[:,None,:],b).reshape(-1,3)
    axes = np.vstack((a,b,cross))
    lengths = np.linalg.norm(axes,axis=1,keepdims=True)
    axes = (axes/np.maximum(lengths,1.e-7))[lengths[:,0]>1.e-7]
    x,y = first@axes.T,second@axes.T
    return max((x.min(0)-y.max(0)).max(),(y.min(0)-x.max(0)).max())


def _solve(chain, goal, pole, box):
    from .previs_block_motion import align
    from .previs_limb_ground import solve_chain

    _, shoulder, elbow, _, tip = chain
    # Avoid snapping through full extension when the actor is still approaching.
    reach = .95*(np.linalg.norm(elbow-shoulder)+np.linalg.norm(tip-elbow))
    if np.linalg.norm(goal-shoulder)>reach:
        goal = shoulder+_unit(goal-shoulder)*reach
    solved = solve_chain(shoulder,elbow,tip,goal,pole,-np.inf)
    if solved is None:
        return
    middle, end = solved
    fore = align(tip-elbow,end-middle)
    moved = (box-elbow)@fore.T+middle if box is not None else None
    return moved, middle, end, fore


def _fit(rig, chain, solution, weight):
    from .previs_block_motion import align
    from .previs_sole_guard import _local_quaternions
    from mathutils import Vector

    bones, shoulder, elbow, _, _ = chain
    _, middle, end, fore = solution
    upper, lower = middle-shoulder, end-middle
    axis = _unit(upper)
    turn = align(elbow-shoulder,upper.copy())
    transform = (rig.matrix_world@bones[0].matrix).to_3x3() @ bones[0].bone.matrix_local.to_3x3().inverted()
    front = turn @ np.array(transform@Vector((0.,-1.,0.)))
    direction = lower-axis*(lower@axis)
    if np.linalg.norm(direction)>.04:
        turn = align(front-axis*(front@axis),direction) @ turn
    for bone, q in zip(bones[:2],_local_quaternions(rig,bones,(turn,fore))):
        current = bone.rotation_quaternion
        yield bone.name,(tuple(current),tuple(current.slerp(q,float(weight))))


def _contact(chains, boxes, poles, phase, right, toward, sign, clearance):
    """Find a reachable interface of the two actual block surfaces."""
    (_,pa,ea,wa,ta),(_,pb,_,_,tb) = chains
    if phase=='exchange':
        axis = _unit(pb-pa)
        centre = .50*(pa+pb)
        centre[2] += np.clip((ta[2]+tb[2])*.5-centre[2],-.08,.13)
    elif phase=='grip':
        centre = ta
        axis = _unit(sign*right+toward+[0.,0.,.11])
    else:
        shaft = _unit(wa-ea)
        centre = wa+.34*(ta-wa)
        delta = pb-centre
        axis = _unit(delta-shaft*(delta@shaft))
    low,high = 0.,.26
    best = None
    for _ in range(6):
        step = .5*(low+high)
        exchange = phase=='exchange'
        first = _solve(chains[0],centre-.5*axis*step,poles[0],boxes[0]) if exchange else (boxes[0],)
        last = _solve(chains[1],centre+axis*step*(.5 if exchange else 1.),poles[1],boxes[1])
        if not first or not last:
            return
        gap = _separation(first[0],last[0])
        if gap<clearance:
            low = step
        else:
            best = (first if exchange else None,last,gap)
            high = step
    return best


def _keys(scene, cut, pair, sides, anchors, phase, first, count, fps):
    import bpy
    fade = max(2,round(.19*fps))
    edits = {}
    surfaces = [_surface(rig,side) for rig,side in zip(pair,sides)]
    if not all(surfaces):
        return {}
    gaps = []
    for index in range(max(0,anchors[0]-fade+1),min(count,anchors[-1]+fade)):
        frame = int(first+index)
        scene.frame_set(frame)
        if any(r.hide_render for r in pair):
            return {}
        chains = [_chain(rig,side) for rig,side in zip(pair,sides)]
        opposites = [_chain(rig,1-side) for rig,side in zip(pair,sides)]
        if not all(chains+opposites):
            return {}
        eye = np.array(scene.camera.matrix_world.to_3x3())
        right = _unit(eye[:,0]*[1.,1.,0.])
        toward = _unit(eye[:,2]*[1.,1.,0.])
        poles = []
        for chain,other in zip(chains,opposites):
            outside = _unit(chain[1]-other[1])
            poles.append(chain[2]+outside*.12 if phase=='exchange' else
                         chain[1]+outside*.45+toward*.08-[0.,0.,.13])
        graph = bpy.context.evaluated_depsgraph_get()
        boxes = [_box(graph,surface) for surface in surfaces]
        sign = np.sign(outside@right)
        opening = np.clip((index-anchors[0])/(.26*fps),0.,1.)
        clearance = .012+(.042*(1.-opening) if phase=='grip' else 0.)
        if phase=='brace':
            near,far = chains[0][1],opposites[0][1]
            receiver = chains[1][1]
            collar = .50*(near+far)
            if np.linalg.norm(collar-receiver)>.99:
                return {}
            right = right*np.sign((receiver-collar)@right)
            b_tip = collar-toward*.22+[0.,0.,.12]
            a_tip = receiver+right*.21+toward*.26-[0.,0.,.31]
            a_arm = _solve(chains[0],a_tip,near+right*.21+toward*.25-[0.,0.,.30],boxes[0])
            b_arm = _solve(chains[1],b_tip,receiver+toward*.4+[0.,0.,.25],boxes[1])
            if not a_arm or not b_arm:
                return {}
            result = (a_arm,b_arm,np.linalg.norm(b_arm[2]-b_tip))
        else:
            result = _contact(chains, boxes, poles, phase, right, toward, sign, clearance)
        if result is None:
            return {}
        if anchors[0]<=index<=anchors[-1]:
            gaps.append(result[-1])
        t = min(1., 1.+min(index-anchors[0],anchors[-1]-index)/fade)
        weight = t*t*(3.-2.*t)
        for rig,chain,solution in zip(pair,chains,result[:2]):
            if not solution:
                continue
            rows = edits.setdefault((cut,rig),{})
            for name,values in _fit(rig,chain,solution,weight):
                rows.setdefault(name,{})[frame] = values
    from .previs_assembly_motion import lowpass
    for bones in edits.values():
        for keys in bones.values():
            frames = sorted(keys)
            q = np.array([keys[f][1] for f in frames])
            for i in range(1,len(q)):
                if q[i]@q[i-1]<0.:
                    q[i] *= -1.
            smooth = lowpass(q,max(1,round(.07*fps)))
            for frame,pose in zip(frames,smooth):
                original = keys[frame][0]
                keys[frame] = original,tuple(_unit(pose) * (-1. if pose@original<0. else 1.))
    return edits if gaps and np.median(gaps)<.02 else {}


def _shoulder_pass(falling, standing, hold, last, floor, fps, height):
    shoulders = falling[:,5:7]
    receiver = _arm(standing,hold)
    centre = shoulders[:,:,:2].mean(1)
    hand = receiver[:,2,:2]
    points = centre-hand
    support = (shoulders[:,:,2].min(1)>.6) & (receiver[:,:,2].min(1)>.55) & ~floor
    support &= (np.arange(len(floor))>last)
    support &= (np.linalg.norm(points,axis=1)<.10*height) & (points[:,1]>0.)
    support &= (abs(receiver[:,0,0]-hand[:,0])>.12*height)
    support &= abs(receiver[:,0,1]-hand[:,1])<.09*height
    anchors = np.flatnonzero(support)
    if len(anchors)<max(6,.40*fps) or np.max(np.diff(anchors))>.30*fps:
        return
    start = max(last+round(.42*fps),anchors[0])
    end = anchors[-1]-round(.24*fps)
    if end-start<.24*fps or floor[start:end+1].any():
        return
    return ('brace',hold,start,end,int(support[start:end+1].sum()))


def _arm_clearance(scene, rig, side, frames, first, last, fps):
    """Let a folded free arm clear the chest along its observed depth side."""
    if not frames:
        return
    fade = max(2,round(.28*fps))
    poses = {}
    for frame in range(max(first,min(frames)-fade+1),min(last,max(frames)+fade-1)+1):
        scene.frame_set(frame)
        chain = _chain(rig,side)
        opposite = _chain(rig,1-side)
        if rig.hide_render or not chain or not opposite:
            return
        _,shoulder,elbow,_,tip = chain
        outside = _unit((shoulder-opposite[1])*[1.,1.,0.])
        depth = _unit(np.array(scene.camera.matrix_world.to_3x3().col[2])*[1.,1.,0.])
        poses[frame] = chain,outside,depth,(elbow-shoulder)@depth
    lean = np.median([poses[f][3] for f in frames])
    if abs(lean)<.08:
        return
    samples = {}
    for frame,(chain,outside,depth,_) in poses.items():
        scene.frame_set(frame)
        axis = np.sign(lean)*depth
        pole = chain[1]+outside*.44+axis*.29-[0.,0.,.14]
        goal = chain[-1]+outside*.15+axis*.14
        solution = _solve(chain,goal,pole,None)
        if not solution:
            return
        t = min(1.,1.+min(frame-min(frames),max(frames)-frame)/fade)
        for name,values in _fit(rig,chain,solution,t*t*(3.-2.*t)):
            samples.setdefault(name,{})[frame] = values
    return samples


def _spans(scene, cast, data, cut, report=None):
    from .previs_finish_collision import _editable
    local = [(rig,shot,actor) for _,rig,shot,actor in cast if str(shot['id'])==cut]
    if len(local)!=2 or any(not _editable(rig) or not rig.animation_data or not rig.animation_data.action_slot
                              or rig.get('octap_block_preset')!='REFERENCE' or actor.get('schematic')
                              or actor.get('support') or actor.get('role_type') for rig,_,actor in local):
        return
    floor = []
    for rig, shot, actor in local:
        try:
            floor.append(json.loads(rig.get('octap_performance_guard','{}')).get('grounded_body',[]))
        except (TypeError,ValueError):
            return
    if bool(floor[0])==bool(floor[1]):
        return
    if floor[1]:
        local.reverse()
        floor.reverse()
    (a,shot,actor),(b,_,_) = local
    if scene.camera is None:
        return
    count = shot['end']-shot['first']
    mask = np.isin(np.arange(count),floor[0])
    fps = data['fps']
    event = _window(shot,actor,(data['width'],data['height']),fps,mask)
    if not event:
        return
    (a_src,b_src), (side,other,hold,approach,grip,rising) = event
    # Only join a witnessed change of hands. Keep the leading hand during
    # the gap, easing the second one in before the leading hand departs.
    if other==hold:
        return
    split = np.argmax(np.diff(grip))+1
    prior, later = grip[:split],grip[split:]
    if len(prior)<2 or len(later)<max(4,.16*fps):
        return
    before = _arm(b_src,other)
    delta = _arm(a_src,side)[:,2,:2]-before[:,2,:2]
    linked = rising & (before[:,:,2].min(1)>.52) & (np.linalg.norm(delta,axis=1)<.08*data['height'])
    start = int(np.ceil(np.mean(prior[:2])))
    if np.sum(linked[prior[0]:prior[-1]+1])<max(3,.10*fps):
        return
    switch = int(round(.6*prior[-1]+.4*later[0]))
    ease = max(2,int(np.ceil(.15*fps)))
    early = approach[approach<=approach[-1]-ease]
    if len(early)<4 or switch-start<.20*fps:
        return
    spans = (('exchange',other,early[0],early[-1],len(early)),
             ('grip',other,start,switch-round(.06*fps),int(linked[start:switch].sum())),
             ('transfer',hold,switch,later[-1],len(later)))
    if report is not None:
        brace = _shoulder_pass(a_src,b_src,hold,early[-1],mask,fps,data['height'])
        if brace:
            spans += (brace,)
    for phase,hand,begin,end,seen in spans:
        edits = _keys(scene,cut,(a,b),(side,hand),(begin,end),phase,shot['first']+1,count,fps)
        if edits:
            yield edits,dict(shot=cut,objects=[a.name,b.name],method='block_wrist_'+phase,
                             first=int(shot['first']+1+begin),last=int(shot['first']+1+end),
                             observed=int(seen))


    if report is not None:
        first = shot['first']+1
        stop = first+early[-1]+round(.28*fps)
        for rig,free in ((a,1-side),(b,1-other)):
            name = 'right' if free else 'left'
            hits = [row['frame'] for row in report['contacts']
                    if row['kind']=='self' and row['side']==name and row['objects'][0]==rig.name
                    and first<=row['frame']<stop]
            end = min(shot['end'],stop+round(.24*fps))
            samples = _arm_clearance(scene,rig,free,hits,first,end,fps)
            if samples:
                yield {(cut,rig):samples},dict(shot=cut,objects=[rig.name],method='free_arm_clearance',
                                                side=name,first=min(hits),last=max(hits))


def plans(scene, cast, data, cut, report=None):
    """Submit the exchange as one reversible arm proposal to the regular collision solver."""
    moves, entries = {}, []
    for edits,entry in _spans(scene,cast,data,cut,report):
        for key,bones in edits.items():
            target = moves.setdefault(key,{})
            for name,samples in bones.items():
                frames = target.setdefault(name,{})
                if frames.keys() & samples.keys():
                    return {},[]
                frames.update(samples)
        entries.append(entry)
    complete = {'block_wrist_exchange','block_wrist_grip','block_wrist_transfer'}
    return (moves,entries) if complete<={row['method'] for row in entries} else ({},[])
