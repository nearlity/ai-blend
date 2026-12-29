"""Editable, upward-looking suspension shot on the unmodified block FK rig."""
import math

import numpy as np
from mathutils import Quaternion, Vector

from . import previs_stage_scene as stage
from .compat import solid_material
from .previs_tabletop_scene import _linear, _tips
from .previs_suspended_seat_scene import _turn


def _sphere(x,y,pivot,length,focal,w,h):
    ray = Vector(((x-.5)*w/focal,(y-.5)*h/focal,1.))
    a,b = ray.length_squared,ray.dot(pivot)
    disc = b*b-a*(pivot.length_squared-length*length)
    if disc<=0:
        return
    root = ray*((b-math.sqrt(disc))/a)
    if root.z>=.85 and all(math.isfinite(x) for x in root):
        return root


def _edge(sample, pivot, length, focal, w, h):
    # Solve the first bearing outside the crop. Include a small allowance
    # for the sole thickness and the perspective of the nearer shin.
    x,y,lean,flex = sample
    angle = _lower_angle(flex)
    reach = .49+.43*max(0.,math.cos(angle))+.10*abs(math.sin(lean))
    knee = .19
    toe = .29-.42*math.sin(angle)
    extent = max(.50*focal/h+.5*knee,reach*focal/h+.5*toe)
    low,high = y,4.
    for _ in range(14):
        v = (low+high)*.5
        root = _sphere(x,v,pivot,length,focal,w,h)
        if root is None:
            return
        if (v-1.012)*root.z<extent:
            low = v
        else:
            high = v
    return high


def _lower_angle(flex):
    return .062+1.89*float(np.clip(flex*1.92,0.,1.))


def _trajectory(plan, n, fps, w, h):
    """Constrain each visible arc, then continue it outside the crop."""
    rows = {s['start']+j:v for s in plan['spans'] for j,v in enumerate(s['values'])}
    if not rows or min(rows)<0 or max(rows)>=n:
        return
    key = sorted(rows)
    positions = np.column_stack([np.interp(np.arange(n),key,axis) for axis in
                                 zip(*(rows[i] for i in key))])
    # A single optical centre and a common suspension pivot. Constrain the
    # seat centre to the nearer intersection of the bearing and its sphere.
    focal = 1.35*w
    near = .64*focal/(w*plan['scale'])
    pivot = Vector((np.median(positions[key,0]-.5)*w/focal*near,.83*near,near+2.08))
    x,y = positions[positions[:,1].argmin(),:2]
    length = (Vector(((x-.5)*w/focal,(y-.5)*h/focal,1.))*near-pivot).length
    boundaries = {}
    for span in plan['spans']:
        start = span['start']
        size = len(span['values'])
        for end,step in ((start,-1),(start+size-1,1)):
            if not 0<=end+step<n or end+step in rows:
                continue
            edge = _edge(positions[end],pivot,length,focal,w,h)
            if edge is None:
                return
            # Weight the measured continuation velocity and distribute
            # unobserved travel over the last fraction of a second.
            back = min(max(2,round(.14*fps)),(size-1)//2)
            if not back:
                return
            ids = end-step*np.arange(back+1)
            axis = positions[ids,1]
            observed = max(0.,float(axis[0]-axis[-1])/back)
            exit_y = max(edge,axis[0]+observed)
            speed = (exit_y-axis[-1])/(back+1)
            goal = exit_y-speed*(1+np.arange(back+1))
            strength = np.linspace(.88,.0,back+1)
            positions[ids,1] = axis + (goal-axis)*strength
            boundaries[end+step] = (exit_y,max(observed,speed))
    # Match the nearest edge velocity, easing toward the unobserved
    # turnaround. Only hidden samples are interpolated across a long gap.
    free = np.ones(n,bool)
    free[key] = False
    for lo,hi in np.flatnonzero(np.diff(np.r_[False,free,False])).reshape(-1,2):
        for i in range(lo,hi):
            points = []
            for k in (lo,hi-1):
                if k in boundaries:
                    y,speed = boundaries[k]
                    distance = abs(k-i)
                    points.append((distance,y+.9*math.tanh(speed*distance/.9)))
            if not points:
                return
            gap = max(1,hi-lo-1)
            weights = [max(0.,1.-d/gap)**2 for d,_ in points] if len(points)>1 else [1.]
            positions[i,1] = np.average([p for _,p in points],weights=weights)
    roots = [_sphere(x,y,pivot,length,focal,w,h) for x,y,*_ in positions]
    if all(p is not None for p in roots):
        return positions,focal,pivot,roots


def _body(scene,shot,actors,plan):
    from . import previs_characters
    from .previs_prop_scene import _locked
    import bpy
    if actors:
        if any(not previs_characters.simplified_block(r) or r.constraints or r.parent or
               r.get('octap_stage_locked') or _locked(r) or any(_locked(o) for o in r.children_recursive)
               for r,_ in actors):
            return
        rig = next((r for r,row in actors if str(row['actor'])==plan.get('actor')),actors[0][0])
        mesh = next((o for o in rig.children if o.type=='MESH' and o.find_armature()==rig),None)
        tips = _tips(rig,mesh) if mesh else None
        if not tips:
            return
        # These are disjoint, short source fragments in this generated cut.
        # Their visible exposures are represented on a single FK action.
        for extra,_ in actors:
            if extra==rig:
                continue
            for ob in (extra,*extra.children_recursive):
                for curve in stage._curves(ob):
                    if curve.data_path in ('hide_render','hide_viewport'):
                        curve.mute = True
                ob.hide_render = ob.hide_viewport = True
    else:
        ids = (str(o.get('octap_previs_actor','')) for o in scene.objects)
        ident = 1+max((int(i)for i in ids if i.isdecimal()),default=0)
        result = previs_characters.create(bpy.context,'BLOCK','BASE_1',ident,preset='REFERENCE')
        rig = result['armature']
        mesh = next(o for o in result['objects'] if o.type=='MESH')
        tips = _tips(rig,mesh)
        for ob in result['objects']:
            ob['octap_previs_shot_id'] = str(shot['id'])
        rig['octap_previs_actor'] = rig['octap_previs_identity'] = str(ident)
    rig.animation_data_clear()
    rig.rotation_mode = 'QUATERNION'
    rig.delta_rotation_quaternion = Quaternion()
    rig.delta_location = (0.,0.,0.)
    for b in rig.pose.bones:
        b.rotation_mode = 'QUATERNION'
        b.rotation_quaternion = Quaternion()
        b.location = (0.,0.,0.)
        b.scale = (1.,1.,1.)
    return rig,mesh,tips


def _plane(length,front):
    """Right-handed bone frame with a known anatomical flexion plane."""
    axis = length/np.linalg.norm(length)
    normal = front-axis*np.dot(axis,front)
    normal /= np.linalg.norm(normal)
    return np.column_stack((axis,normal,np.cross(axis,normal)))


def _arm_matrices(origin,elbow_rest,wrist,tip,target,sign):
    u = elbow_rest-origin
    v = tip-elbow_rest
    forearm = wrist-elbow_rest
    front = np.array((0.,-1.,0.))
    # Grip with the wrist side of the last block. Its terminal face extends
    # well past the wrist. Putting that face centre on a near-shoulder
    # target forces the elbow past its range. Include the cable radius.
    grip = .87*v+.065*_plane(v,front)[:,1]
    axis = target-origin
    reach = np.clip(np.linalg.norm(axis),abs(np.linalg.norm(u)-np.linalg.norm(grip))+.001,
                    np.linalg.norm(u)+np.linalg.norm(grip)-.001)
    axis /= max(1.e-8,np.linalg.norm(axis))
    along = (np.dot(u,u)-np.dot(grip,grip)+reach*reach)/(2.*reach)
    pole = np.array((sign,-.68,.85))
    arm = axis*along+_plane(axis,pole)[:,1]*math.sqrt(max(0.,np.dot(u,u)-along**2))
    distal = axis*reach-arm
    # Resolve roll about both long axes. The elbow bends toward the local
    # forward side of the upper arm, with the grip fixed at the cable.
    hand = _plane(distal,arm) @ _plane(grip,forearm).T
    shoulder = _plane(arm,hand@forearm) @ _plane(u,front).T
    return shoulder,hand


def _arm(bones,side,sign,tip,target,frame):
    from mathutils import Matrix
    upper = bones[side+'_upper_arm']
    fore = bones[side+'_forearm']
    origin = upper.bone.head_local
    elbow = fore.bone.head_local
    wrist = bones[side+'_hand'].bone.head_local
    shoulder,distal = _arm_matrices(np.array(origin),np.array(elbow),np.array(wrist),
                                    np.array(tip),np.array(target),sign)
    arm = Matrix(shoulder.tolist()).to_quaternion()
    hand = Matrix(distal.tolist()).to_quaternion()
    _turn(upper,arm,frame)
    _turn(fore,arm.inverted()@hand,frame)


def _leg(bones,side,sign,flex,frame):
    thigh,shin,foot = (bones[side+'_'+k] for k in ('thigh','shin','foot'))
    u = shin.bone.head_local-thigh.bone.head_local
    v = foot.bone.head_local-shin.bone.head_local
    # The camera sees the bottom of the seat. Flex towards the lens
    # as the projected calf shortens, always around the anatomical knee.
    angle = _lower_angle(flex)
    a = u.rotation_difference(Vector((sign*.046,-1.,.105)))
    b = v.rotation_difference(Vector((-sign*.037,-math.cos(angle),-math.sin(angle))))
    _turn(thigh,a,frame)
    _turn(shin,a.inverted()@b,frame)


def _chair(scene,shot):
    rubber = solid_material('弧座 · 橡胶',(.22,.16,.115,1.))
    cable = solid_material('吊索 · 钢',(.075,.092,.102,1.))
    chair = stage._new_piece(scene,shot,'弧座','swing_seat',(0,0,0),(.64,.273,.045),rubber)
    # Uplift the lateral ends, with a level hip contact area.
    verts,faces = [],[]
    for j in range(21):
        x = .32*(j/10.-1.)
        z = .088*max(0.,(abs(x)-.17)/.15)**2
        for y,dz in ((-.135,0.),(.135,0.),(.135,-.04),(-.135,-.04)):
            verts.append((x,y,z+dz))
        if j:
            for i in range(4):
                a,b = 4*j+i,4*j+(i+1)%4
                faces.append((a-4,a,b,b-4))
    faces.extend([(0,1,2,3),(83,82,81,80)])
    chair.data.clear_geometry()
    chair.data.from_pydata(verts,[],faces)
    chair.data.update()
    chair.rotation_mode = 'QUATERNION'
    lines = []
    for side in ('左','右'):
        ob = stage._new_piece(scene,shot,side+'吊绳','suspension',(0,0,0),
                              (.017,.017,1.),cable,round_edge=True)
        ob.rotation_mode = 'QUATERNION'
        lines.append(ob)
    return chair,lines


def install(scene,shot,actors,cam,w,h,fps):
    from .previs_prop_scene import _locked
    from .previs_scene import _visibility
    plan = shot.get('suspended_crop') or {}
    first,last = shot['first']+1,shot['end']
    sid = str(shot['id'])
    if (not plan.get('spans') or cam.parent or cam.constraints or _locked(cam) or
            cam.get('octap_stage_installed') or cam.data.users!=1 or
            [m.frame for m in scene.timeline_markers if m.camera==cam]!=[first] or
            any(m.camera and m.camera!=cam and first<=m.frame<=last for m in scene.timeline_markers)):
        return
    hull = [o for o in scene.objects if str(o.get('octap_blockout_shot',''))==sid
            and o.get('octap_blockout_kind')=='HULL']
    if any(_locked(o) or o.get('octap_set_views') or o.parent or o.constraints for o in hull):
        return
    view = _trajectory(plan,last-first+1,fps,w,h)
    if not view:
        return
    positions,focal,pivot,roots = view
    scene.frame_set(first)
    solved = _body(scene,shot,actors,plan)
    if not solved:
        return
    rig,mesh,tips = solved
    for ob in hull:
        ob.animation_data_clear()
        ob.hide_render = ob.hide_viewport = True
    _,floor = stage._ground(scene,sid)
    origin = Vector((0.,0.,(floor or 0.)+.175))
    cam.animation_data_clear()
    cam.data.animation_data_clear()
    cam.data.type = 'PERSP'
    cam.data.sensor_fit = 'HORIZONTAL'
    cam.data.lens = cam.data.sensor_width*focal/w
    cam.data.shift_x = cam.data.shift_y = 0.
    cam.data.clip_start = .04
    cam.delta_location = (0.,0.,0.)
    cam.delta_rotation_quaternion = Quaternion()
    cam.rotation_mode = 'QUATERNION'
    cam.location = origin
    cam.rotation_quaternion = Quaternion((1,0,0),math.pi)
    # A solid-colour cyclorama beyond the full height of the hanging rig.
    sky = solid_material('天空 · 漫反射',(.57,.73,.84,1.))
    stage._new_piece(scene,shot,'天空','sky',(0.,0.,origin.z+pivot.z+6.),(40.,40.,.05),sky)
    chair,lines = _chair(scene,shot)
    bones = rig.pose.bones
    hip = bones['left_thigh'].bone.head_local
    offset = Vector((0.,hip.y-.046,hip.z-.106))
    visible = set()
    for span in plan['spans']:
        # Retain the high-acceleration entry and exit of the arc so that
        # the interpolated cable stays attached just outside the frustum.
        margin = max(1, round(.2*fps))
        visible.update(range(max(0,span['start']-margin),span['start']+len(span['values'])+margin))
    frames = set(range(0,len(positions),max(1,round(.15*fps)))) | visible | {len(positions)-1}
    previous_line_rotation = {}
    for i in sorted(frames):
        if i>=len(positions):
            continue
        frame = first+i
        _,_,lean,flex = positions[i]
        turn = Quaternion((0,0,1),math.atan(lean))
        pos = origin+roots[i]
        rig.location = pos-turn@offset
        chair.location = pos
        for ob in rig,chair:
            ob.rotation_quaternion = turn
            ob.keyframe_insert('location',frame=frame)
            ob.keyframe_insert('rotation_quaternion',frame=frame)
        for side,sign,line in zip(('left','right'),(1.,-1.),lines):
            socket = Vector((sign*.31,0.,.081))
            lower = pos+turn@socket
            upper = origin+pivot+Vector((sign*.31,0.,0.))
            span = upper-lower
            line.location = (upper+lower)*.5
            line.scale.z = span.length
            # Each cable points to the pivot above the seat. Solve on the
            # upper hemisphere afresh so errors cannot compound between keys.
            rot = Vector((0.,0.,1.)).rotation_difference(span.normalized())
            last_rotation = previous_line_rotation.get(side)
            if last_rotation is not None and rot.dot(last_rotation) < 0.:
                rot.negate()
            previous_line_rotation[side] = rot.copy()
            line.rotation_quaternion = rot
            for key in ('location','rotation_quaternion','scale'):
                line.keyframe_insert(key,frame=frame)
            grip = offset+socket+turn.inverted()@span.normalized()*.35
            _arm(bones,side,sign,tips[side],grip,frame)
            _leg(bones,side,sign,flex,frame)
    for ob in rig,chair,*lines:
        _linear(ob)
    _visibility([rig],first,last+1)
    stage._visible(rig,first,last)
    scene.frame_set(first)
    rig['octap_stage_role'] = 'suspended_seat'
    rig['octap_stage_support'] = 'seated'
    return dict(changed=True,actor=str(rig['octap_previs_actor']),shot=sid,
                kind='suspended_crop',anchors=plan['review_frames'],evidence=plan['evidence'])
