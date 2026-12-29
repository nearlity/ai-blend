"""Estimate a rim-supported interval separately from possession of the ball."""
from math import atan2, cos, pi, sin
import numpy as np


def _recoil(prev, image, center, d, cv2):
    # Compensate for pan using the backboard and distant structure. A ball
    # passing through the net alone does not move the steel hoop upwards.
    size = int(round(5*d))
    x, y = map(int, center)
    x0, y0 = max(0, x-size), max(0, y-size)
    a, b = (cv2.cvtColor(im[y0:y+size, x0:x+size], cv2.COLOR_BGR2GRAY)
            for im in (prev, image))
    q = cv2.goodFeaturesToTrack(a, 420, .004, max(2., d/7))
    if q is None:
        return
    win = max(7, 2*round(.30*d)+1)
    p, status, err = cv2.calcOpticalFlowPyrLK(a, b, q, None, winSize=(win, win), maxLevel=2)
    if p is None:
        return
    u, v = ((q.reshape(-1, 2)-[x-x0, y-y0])/d).T
    good = (status[:, 0]>0) & (err[:, 0]<28.)
    fixed = good & ((v<-.9) | ((abs(u)>2.05) & (v<.52)))
    steel = good & (abs(u)<1.1) & (v>=-.33) & (v<.37)
    net = good & (abs(u)<.95) & (v>=.36) & (v<1.94)
    if fixed.sum()<6 or steel.sum()<3 or net.sum()<3:
        return
    flow = (p-q)[:, 0, 1]/d
    flow -= np.median(flow[fixed])
    return float(np.median(flow[steel])), float(np.median(flow[net]))


def _approach(plan, trace, rim, first, start, d, fps):
    samples = plan['samples']
    time = np.array([s['frame'] for s in samples])
    if time[0]>start-.34*fps or time[-1]<start+.42*fps:
        return
    lane = (np.array([s['xy'] for s in samples])-rim[time-first])/d
    relative = (trace[:, 1:3]-rim[trace[:, 0].astype(int)-first])/d
    before = (trace[:, 0]>=start-.26*fps) & (trace[:, 0]<=start)
    after = (trace[:, 0]>start) & (trace[:, 0]<start+.36*fps)
    # The ball must descend through the rim, with the same player rising
    # close to the target. A long-range make must retain normal foot contact.
    if (not np.any(before & (abs(relative[:, 0])<2.1) & (relative[:, 1]<-.36))
            or np.sum(after & (abs(relative[:, 0])<2.) & (relative[:, 1]>1.4))<2):
        return
    prior = lane[(time>=start-1.0*fps) & (time<=start-.34*fps)]
    airborne = lane[(time>=start) & (time<=start+.4*fps)]
    if (len(prior)<2 or len(airborne)<3 or np.median(abs(airborne[:, 0]))>1.85
            or np.median(prior[:, 1])-np.median(airborne[:, 1])<2.15
            or np.median(airborne[:, 1])>11.1):
        return
    return time, lane


def _interval(plan, observations, first_grip, side, fps, d, motion):
    time, lane = observations
    poses = np.asarray([s['pose'] for s in plan['samples']])
    if poses.shape != (len(time), 17, 3):
        return
    options = []
    for t, (steel, net) in motion.items():
        if steel>-.044 or net>-.021 or t-first_grip<.34*fps:
            continue
        near = (time>=t-.24*fps) & (time<t)
        follow = (time>=t) & (time<=t+.38*fps)
        if not near.any() or follow.sum()<2:
            continue
        extent = np.median(lane[near], axis=0)
        if abs(extent[0])>4.15 or extent[1]>12.4 or np.max(lane[follow, 1])-extent[1]<1.55:
            continue
        # Reacquire lifted arms on the same player as they separate from
        # the net. Very low score interpolated wrists are not observations.
        raised = (poses[:, 9:11, 2]>.22) & (poses[:, 5:7, 2]>.28)
        raised &= poses[:, 9:11, 1] < poses[:, 5:7, 1]-.56*d
        hands = (raised[follow].sum(axis=0)>=2)
        if not hands[int(side=='right')]:
            continue
        options.append((-steel-.35*net, t, bool(hands.all())))
    if not options:
        return
    _, recoil, both = max(options)
    release = recoil-max(1, round(.05*fps))
    # Infer support recovery from the flattening of the lower silhouette.
    seq = np.flatnonzero((time>=release+.15*fps) & (time<=release+.55*fps))
    landing = release+round(.33*fps)
    for i in seq:
        if (i+1<len(time) and lane[i, 1]-np.interp(release, time, lane[:, 1])>1.48
                and lane[i+1, 1]-lane[i, 1]<.69*(lane[i, 1]-lane[i-1, 1])):
            landing = int(time[i])
            break
    hold = (time>=first_grip) & (time<=release)
    swing = lane[hold, 0]
    if len(swing)<3:
        return
    pivot = int(time[hold][np.argmin(lane[hold, 1])])
    near_peak = hold & (abs(time-pivot)<=max(1.,.11*fps))
    direction = float(np.sign(np.median(lane[near_peak,0])-np.median(swing[-2:])))
    return dict(segment=plan['segment'], grip=first_grip, last=release, recoil=recoil,
                landing=landing, both=both, turn=pivot, drift=round(direction*min(1., np.ptp(swing)/3.), 3),
                evidence='rim_rebound_player_descent_raised_wrists')


def observe(data, shot, trace, rim, d, event, images, cancel):
    if not event:
        return
    import cv2
    segment, _, start, side = event
    fps = data['fps']
    first = shot['first']+1
    plan = next(p for p in shot['stage_roles']['court']['plans'] if p['segment']==segment)
    observations = _approach(plan, trace, rim, first, start, d, fps)
    if observations is None:
        return
    prev = None
    motion = {}
    indices = set(range(start-first, min(shot['end'], plan['samples'][-1]['frame'], start+round(4*fps))-first+1))
    for i, image in images(data, first-1, indices, cancel):
        if prev is not None and prev[0]==i-1 and prev[1].shape==image.shape:
            pair = _recoil(prev[1], image, rim[i-1], d, cv2)
            if pair is not None:
                motion[first+i] = pair
        prev = (i, image)
    return _interval(plan, observations, start, side, fps, d, motion)


def _ease(x):
    x = max(0., min(1., x))
    return x*x*(3.-2.*x)


def _write(rig, samples, ticks, curves):
    from .previs_stage_scene import _simple_keys
    for name, seq in samples.items():
        for i in range(1, len(seq)):
            seq[i].make_compatible(seq[i-1])
        values = np.asarray(seq, dtype=float)
        keep = _simple_keys(np.column_stack((ticks, values)), .003)
        for col, c in enumerate(curves[name]):
            c.keyframe_points.clear()
            for i in keep:
                k = c.keyframe_points.insert(float(ticks[i]), float(values[i,col]), options={'FAST'})
                k.interpolation = 'LINEAR'
            c.update()


def _local(bone, orientation, parent):
    target = (orientation @ bone.bone.matrix_local.to_quaternion()).to_matrix().to_4x4()
    target.translation = bone.head
    local = bone.bone.convert_local_to_pose(target, bone.bone.matrix_local, invert=True,
            parent_matrix=parent, parent_matrix_local=bone.parent.bone.matrix_local)
    return local.to_quaternion(), target


def _solve_arm(bones, side, goal, pole, basis):
    from mathutils import Quaternion
    upper, lower, tip = [bones[side+'_'+part] for part in ('upper_arm','forearm','hand')]
    a = (lower.bone.head_local-upper.bone.head_local).length
    b = (tip.bone.head_local-lower.bone.head_local).length
    axis = goal-upper.head
    reach = float(np.clip(axis.length, abs(a-b)+.025, .999*(a+b)))
    axis.normalize()
    h = (reach*reach+a*a-b*b)/(2.*reach)
    bend = (pole-axis*axis.dot(pole)).normalized()
    elbow = axis*h + bend*max(0., a*a-h*h)**.5
    parent = upper.parent.matrix
    # Start from an overhead reference, away from the antipode of the
    # hanging arm's rest direction. This keeps axial twist continuous.
    ref = basis @ Quaternion((1.,0.,0.), -pi)
    for bone, child, vector in ((upper, lower, elbow), (lower, tip, axis*reach-elbow)):
        rest = child.bone.head_local-bone.bone.head_local
        q = (ref @ rest).rotation_difference(vector) @ ref
        rotation, parent = _local(bone, q, parent)
        yield bone.name, rotation


def apply(scene, rig, shot, src, event, pos, turn, fps, trace, xyz):
    from mathutils import Quaternion, Vector
    from .previs_stage_scene import _curves
    from .previs_stage_support import _delta, _sole
    hold = src.get('support')
    if not hold or hold['segment']!=event['segment'] or hold['grip']!=event['release']:
        return
    grip, last, land = (hold[k] for k in ('grip','last','landing'))
    lo, hi = shot['first']+1, shot['end']
    if not lo<grip<last<land or last>=hi or rig.parent or rig.constraints:
        return
    body = next((c for c in rig.children if c.type=='MESH' and c.find_armature()==rig), None)
    if body is None:
        return
    hands = ('left','right') if hold['both'] else (event['side'],)
    arms = [s+'_'+n for s in hands for n in ('upper_arm','forearm')]
    trunk = ['hips','spine','head']+[s+'_'+n for s in ('left','right') for n in ('thigh','shin','foot')]
    bones = rig.pose.bones
    curves = {}
    for name in arms+trunk:
        bone = bones.get(name)
        if (not bone or bone.constraints or bone.rotation_mode!='QUATERNION'
                or any(bone.lock_rotation) or bone.lock_rotation_w):
            return
        path = bone.path_from_id('rotation_quaternion')
        lines = sorted((c for c in _curves(rig) if c.data_path==path),key=lambda c:c.array_index)
        if len(lines)!=4 or any(c.modifiers or c.mute or c.lock for c in lines):
            return
        curves[name] = lines
    if any(c.lock or c.mute or c.modifiers for c in _curves(rig) if c.data_path=='delta_location'):
        return
    scene.frame_set(grip)
    if rig.hide_render or max(abs(x-1.) for x in rig.matrix_world.to_scale())>.001:
        return
    # Use the actual ring centre, radius, and backboard normal, in world
    # coordinates. The actor is never parented to the ball or the basket.
    wall = Vector((turn*.90,.44,0.)).normalized()
    tangent = Vector((wall.y,-wall.x,0.))
    sign = {'left':-1., 'right':1.}
    targets = {s:pos + .232*(-wall*cos(5*pi/16)+sign[s]*tangent*sin(5*pi/16)) for s in hands}
    direction = wall
    facing = Quaternion((0.,0.,1.), atan2(direction.x,-direction.y))
    # Per-player ground observations were unreliable during suspension.
    # Use them only for timing and the direction of the swing.
    start = max(lo, min(grip-round(.72*fps), event['apex']-round(.26*fps)))
    stop = min(hi, land+round(.42*fps))
    peak = max(grip+1, min(last-1, hold['turn']))
    floor = pos.z-3.05
    ticks = list(range(lo, hi+1))
    original = {name:[] for name in curves}
    delta = []
    for t in ticks:
        scene.frame_set(t)
        if start<=t<=last and rig.hide_render:
            return
        delta.append(tuple(rig.delta_location))
        for name in curves:
            original[name].append(bones[name].rotation_quaternion.normalized())
    delta = np.asarray(delta)
    def swing(t):
        if t<=peak:
            part = _ease((t-grip)/max(1.,peak-grip))
        else:
            part = cos(pi*(t-peak)/max(1.,last-peak))
        return hold['drift']*part
    def blend(t):
        return _ease((t-start)/max(1.,event['apex']-start))*_ease(1.-(t-land)/(.42*fps))
    poses = {name:list(original[name]) for name in trunk}
    for t in range(start, stop+1):
        scene.frame_set(t)
        i = t-lo
        facing_local = rig.matrix_world.to_quaternion().inverted() @ facing
        drive = swing(t)*_ease((land-t)/max(1.,land-last))
        lean = Quaternion((0.,1.,0.), -.39*drive)
        base = rig.matrix_world.to_quaternion().inverted() @ lean @ facing
        rotations = {'hips':base, 'spine':base, 'head':facing_local @ Quaternion((1.,0.,0.), -.16)}
        # Stagger the legs through the swing; unfold into support, then
        # flex the knee and ankle to absorb the landing.
        airborne = _ease((land-t)/max(1.,land-last))
        impact = _ease(1.-abs(t-land-.065*fps)/(.18*fps))
        for side, lateral in sign.items():
            tuck = max(0., -drive*lateral)
            lift = .14*airborne+.87*tuck+.39*impact
            flex = .25*airborne+1.26*tuck+.78*impact
            outward = Quaternion((0.,1.,0.), lateral*.086)
            rotations[side+'_thigh'] = base @ outward @ Quaternion((1.,0.,0.),-lift)
            rotations[side+'_shin'] = base @ outward @ Quaternion((1.,0.,0.),flex-lift)
            rotations[side+'_foot'] = facing_local @ Quaternion((1.,0.,0.),.26*airborne)
        matrices = {}
        for name in trunk:
            b = bones[name]
            parent = matrices.get(b.parent.name,b.parent.matrix)
            q, matrices[name] = _local(b, rotations[name], parent)
            poses[name][i] = original[name][i].slerp(q, blend(t))
    _write(rig, poses, ticks, curves)
    offsets = delta.copy()
    spans = {side:sum(bones[side+'_'+n].length for n in ('upper_arm','forearm')) for side in hands}
    # At every support sample choose the highest admissible drop shared by
    # both shoulders without stretching a bone or putting the head in the net.
    for t in range(start, stop+1):
        scene.frame_set(t)
        i = t-lo
        shoulders = {s:rig.matrix_world @ bones[s+'_upper_arm'].head for s in hands}
        drive = swing(t)
        center = sum(shoulders.values(), Vector())/len(hands)
        midpoint = sum(targets.values(), Vector())/len(hands)
        target = midpoint - wall*.259 + Vector((.087*drive,-.136*turn*drive-.035,0.))
        shift = target-center
        # The shortest available reach limits descent.
        shift.z = max(targets[s].z-shoulders[s].z-max(.035, (.982*spans[s])**2-
                        (shoulders[s]+shift-targets[s]).xy.length_squared)**.5 for s in hands)
        gap = _sole(body, rig)-floor
        weight = blend(t)
        if t<grip:
            shift *= weight
            launch = max(start,event['apex']-round(.4*fps))
            shift.z *= _ease((t-launch)/max(1.,event['apex']-launch))
            preparation = _ease((t-start)/(.255*fps))*_ease((grip-t)/(.085*fps))
            ball_x = float(np.interp(t,trace[:,0],xyz[:,0]))
            shift.x += preparation*(ball_x-.315*turn-center.x-shift.x)
            shift.y += preparation*(pos.y-.20-center.y-shift.y)
            rise = _ease(1.-abs(t-event['apex'])/max(1.,grip-event['apex']))
            shift.z += .057*rise
        elif t>last:
            u = min(1.,(t-last)/max(1.,land-last))
            shift.x *= 1.-_ease(u)
            shift.y = shift.y*(1.-_ease(u)) - (center.y-pos.y+.16)*_ease(u)*_ease((land-t)/max(1.,land-last))
            shift.x -= .155*turn*sin(pi*u)
            shift.y -= .102*sin(pi*u)
            shift.z = (shift.z+gap-.012)*cos(u*pi/2)-gap+.012
        shift.z = max(shift.z,.008-gap)
        offsets[i] += np.array(shift)
    _delta(rig, ticks, offsets, .0015)
    # The ball continues through the aperture while the arms stay on the
    # steel. Do not use depth from the ungrounded wrist after possession.
    for i, (t, *_) in enumerate(trace):
        if start<t<=grip:
            u = _ease((t-start)/(grip-start))
            w = _ease((t-event['apex'])/max(1.,grip-event['apex']))
            rel = Vector(xyz[i])-pos
            aim = Vector((rel.x, -.01, min(.16,rel.z+.045)))
            aim = aim.lerp(Vector((0.,0.,.065)), w)
            xyz[i] += u*np.array(aim-rel)
        elif grip<t<grip+.38*fps:
            u = _ease((t-grip)/(.38*fps))
            xyz[i, :2] *= u
            xyz[i, :2] += np.asarray(pos)[:2]*(1.-u)
            xyz[i, 2] = min(xyz[i, 2], pos.z-.08*(t-grip)*30/fps)
    released = {}
    solved = {name:list(original[name]) for name in arms}
    for t in range(start, stop+1):
        scene.frame_set(t)
        inv = rig.matrix_world.inverted()
        basis = inv.to_quaternion() @ facing
        for side in hands:
            goal = inv @ targets[side]
            pole = basis @ Vector((-sign[side],.16,-.12))
            if t<grip:
                center = Vector([float(np.interp(t,trace[:,0],v)) for v in xyz.T])
                aim = center + tangent*(.138*sign[side]) - wall*.033
                u = _ease(1.-(grip-t)/max(1.,grip-event['apex']))
                goal = inv @ aim.lerp(targets[side],u)
            elif t==last:
                released[side] = goal-bones[side+'_upper_arm'].head
            elif t>last:
                # Once the load is off the hoop, follow the shoulder.
                # Interpolating to a fixed point in world space keeps the
                # arm unnaturally extended until just before ground impact.
                u = _ease((t-last)/max(1.,land-last))
                raised = basis @ Vector((-sign[side]*.22,-.14,.42))
                goal = bones[side+'_upper_arm'].head+released[side].lerp(raised,u)
                goal += (basis @ Vector((-sign[side]*.070,-.025,0.)))*sin(pi*u)
            for name, q in _solve_arm(bones,side,goal,pole,basis):
                solved[name][t-lo] = q if t<=land else original[name][stop-lo].slerp(
                    solved[name][land-lo], blend(t))
    # Bridge from one stable approach pose. Blending against an evolving
    # near-antipodal forearm independently per frame creates half-turn pops.
    join = min(grip,start+max(2,round(.34*fps)))
    for name in arms:
        edge = join if name.startswith(event['side']) else min(grip, join+round(.09*fps))
        for t in range(start,edge):
            solved[name][t-lo] = original[name][start-lo].slerp(solved[name][edge-lo],_ease((t-start)/(edge-start)))
    _write(rig, solved, ticks, curves)
    return hold
