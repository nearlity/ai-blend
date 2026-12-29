"""Install a measured tennis demonstration on the original stock FK rigs."""

import math
import numpy as np

from . import previs_stage_scene as st
from .previs_stage_support import _delta


def _write(rig,ticks,keys):
    """Replace only affected rotations. Retain keys outside these exposures."""
    for name,quats in keys.items():
        bone = rig.pose.bones[name]
        path = bone.path_from_id('rotation_quaternion')
        curves = [c for c in st._curves(rig) if c.data_path==path]
        for curve in curves:
            for k in list(curve.keyframe_points)[::-1]:
                if ticks[0]-.01<=k.co.x<=ticks[-1]+.01:
                    curve.keyframe_points.remove(k,fast=True)
            curve.update()
        for t,q in zip(ticks,quats):
            bone.rotation_quaternion = q
            bone.keyframe_insert('rotation_quaternion',frame=int(t),group=name)
        for c in st._curves(rig):
            if c.data_path==path:
                for k in c.keyframe_points:
                    if ticks[0]-.01<=k.co.x<=ticks[-1]+.01:
                        k.interpolation = 'LINEAR'


def _arm(keys,rig,side,grip,elbow):
    """Two rigid links. On stock blocks the painted end is beyond the wrist."""
    from mathutils import Vector
    upper,lower = [rig.pose.bones[side+'_'+k] for k in ('upper_arm','forearm')]
    inv = rig.matrix_world.inverted()
    start = upper.head
    goal = inv@grip-start
    axis = goal.normalized()
    a,b = upper.length,lower.length+.062
    length = float(np.clip(goal.length,abs(a-b)+.065,.994*(a+b)))
    mid = (a*a+length*length-b*b)/(2*length)
    pole = inv@elbow-start
    pole -= axis*pole.dot(axis)
    if pole.length<.035:
        pole += Vector((.05 if side=='left' else -.05,0.,-.06))
        pole -= axis*pole.dot(axis)
    bend = axis*mid+pole.normalized()*math.sqrt(max(0.,a*a-mid*mid))
    parent = upper.parent.matrix
    for bone,target in ((upper,bend),(lower,axis*length-bend)):
        q = (bone.tail-bone.head).rotation_difference(target)
        end = (q@bone.matrix.to_quaternion()).to_matrix().to_4x4()
        end.translation = bone.head
        local = bone.bone.convert_local_to_pose(end,bone.bone.matrix_local,invert=True,
                    parent_matrix=parent,parent_matrix_local=bone.parent.bone.matrix_local)
        output = local.to_quaternion()
        values = keys.setdefault(bone.name,[])
        if values:
            output.make_compatible(values[-1])
        values.append(output)
        parent = end


def _sphere(origin,ray,radius):
    nearest = origin.dot(ray)/ray.length_squared
    delta = radius*radius-(origin-ray*nearest).length_squared
    span = math.sqrt(max(0.,delta)/ray.length_squared)
    return (nearest-span,nearest+span)


def _arms(scene,cam,rig,track,first,w,h,close,fps):
    from bpy_extras.object_utils import world_to_camera_view as project
    keys = {}
    previous = {}
    handoffs = [first+j for j,s in enumerate(track['samples']) if 0.<s[0]<1.]
    times = range(first,first+len(track['samples']))
    for frame,sample,arms in zip(times,track['samples'],track['arms']):
        scene.frame_set(frame)
        eye = cam.matrix_world.translation
        blend = max((max(0.,1.-abs(f-frame)/max(2.,fps*.14)) for f in handoffs),default=0.)
        if blend:
            left,right = (rig.matrix_world@rig.pose.bones[s+'_upper_arm'].head for s in ('left','right'))
            depth = project(scene,cam,(left+right)*.5).z
            meet = eye+st._ray(scene,cam,sample[1]/w,sample[2]/h)*(depth-.21)
        for index,side in enumerate(('left','right')):
            x,y = arms[index]
            u,v = arms[2+index]
            scale = track['diameter']
            offset = min(.5,.19*scale/max(1.,math.hypot(u-x,v-y)))
            gx,gy = u+offset*(u-x),v+offset*(v-y)
            if index==round(sample[0]):
                gx,gy = sample[1:3]
            part = rig.pose.bones[side+'_upper_arm']
            shoulder = rig.matrix_world@part.head
            depth = project(scene,cam,shoulder).z
            ray = st._ray(scene,cam,gx/w,gy/h)
            # Lift the measured endpoint toward camera, up to the available
            # shoulder span. The wrist remains on its own perspective ray.
            length = part.length+rig.pose.bones[side+'_forearm'].length+.062
            base = (shoulder-eye).dot(ray)/ray.length_squared
            radial = (eye+base*ray-shoulder).length
            extent = math.sqrt(max(0.,(.985*length)**2-radial**2))/ray.length
            if close:
                target = depth-(.33 if index==round(sample[0]) else .26)
            else:
                original = project(scene,cam,rig.matrix_world@rig.pose.bones[side+'_forearm'].tail).z
                target = .72*original+.28*(depth-.21)
            grip = eye+ray*float(np.clip(target,base-extent,base+extent))
            elbow_depth = .55*depth+.45*float(np.clip(target,base-extent,base+extent))
            hint = eye+st._ray(scene,cam,x/w,y/h)*(elbow_depth+.045)
            if close:
                eray = st._ray(scene,cam,x/w,y/h)
                solutions = []
                for z1 in _sphere(shoulder-eye,eray,part.length):
                    elbow = eye+eray*z1
                    for z2 in _sphere(elbow-eye,ray,length-part.length):
                        wrist = eye+ray*z2
                        # Prefer a natural reaching gesture; optimise elbow
                        # projection jointly with depth and temporal coherence.
                        err = abs((wrist-elbow).length-(length-part.length))
                        err += abs((shoulder-elbow).length-part.length)
                        cost = err*4.+abs(z1-depth)*.54+abs(z2-target)*.64
                        if side in previous:
                            old = previous[side]
                            cost += abs(z1-old[0])+.6*abs(z2-old[1])
                        if z2>depth-.06:
                            cost += .55
                        solutions.append((cost,z1,z2))
                _,z1,z2 = min(solutions)
                if side in previous:
                    z1 = float(np.clip(z1,previous[side][0]-.07,previous[side][0]+.07))
                    z2 = float(np.clip(z2,previous[side][1]-.09,previous[side][1]+.09))
                previous[side] = z1,z2
                hint = eye+eray*z1
                grip = eye+ray*float(np.clip(z2,base-extent,base+extent))
            if blend:
                grip = grip.lerp(meet,blend)
            _arm(keys,rig,side,grip,hint)
    _write(rig,times,keys)


def _part(scene,shot,label,kind,mesh):
    import bpy
    from .previs_scene import _visibility
    obj = bpy.data.objects.new(label,mesh)
    scene.collection.objects.link(obj)
    obj['octap_previs_shot_id'] = str(shot['id'])
    obj['octap_blockout_shot'] = str(shot['id'])
    obj['octap_stage_part'] = kind
    obj['octap_scene_part_kind'] = kind
    _visibility([obj],shot['first']+1,shot['end']+1)
    return obj


def _model(scene,shot,actor):
    """One editable, rigid, real-size mesh, with open-string gaps."""
    import bpy,bmesh
    from mathutils import Vector,Matrix
    from .compat import solid_material
    bm = bmesh.new()
    mesh = bpy.data.meshes.new('网球拍 · '+actor)
    def rod(p,q,radius,slot):
        a,b = Vector(p),Vector(q)
        axis = b-a
        mat = Matrix.Translation((a+b)*.5)@axis.to_track_quat('Z','Y').to_matrix().to_4x4()
        vertices = bmesh.ops.create_cone(bm,segments=8,radius1=radius,radius2=radius,
                            depth=axis.length+.001,cap_ends=True,matrix=mat)['verts']
        for v in vertices:
            for face in v.link_faces:
                face.material_index = slot
    try:
        rod((-.105,0,0),(.115,0,0),.020,1)
        rod((-.118,0,0),(-.096,0,0),.023,0)
        for sign in (-1,1):
            rod((.11,0,0),(.292,.078*sign,0),.012,0)
        def point(i):
            phase = i*math.tau/40
            return .416+.164*math.cos(phase),.132*math.sin(phase),0.
        for i in range(40):
            rod(point(i),point(i+1),.012,0)
        for i in range(-5,6):
            u = i/6.
            v = math.sqrt(1.-u*u)
            rod((.416-.164*v,.132*u,0),(.416+.164*v,.132*u,0),.002,2)
        for i in range(-6,7):
            u = i/7.
            v = math.sqrt(1.-u*u)
            rod((.416+.164*u,-.132*v,0),(.416+.164*u,.132*v,0),.002,2)
        bm.to_mesh(mesh)
    finally:
        bm.free()
    mesh.update()
    for name,color in [('拍框',(.028,.036,.047,1.)),('拍柄',(.97,.78,.42,1.)),('拍线',(.72,.81,.84,1.))]:
        mesh.materials.append(solid_material('网球 · '+name,color))
    return _part(scene,shot,'网球拍 · 人物 '+actor,'tennis_racket',mesh)


def _grip(scene,shot,rig,side):
    import bpy
    # The stock forearm mesh continues past the FK wrist. Parent in that
    # bone's local frame so editing the original pose keeps the handle seated.
    obj = bpy.data.objects.new('握拍点 · '+side,None)
    scene.collection.objects.link(obj)
    obj['octap_previs_shot_id'] = str(shot['id'])
    obj['octap_racket_grip'] = side
    obj.empty_display_size = .018
    obj.parent = rig
    obj.parent_type = 'BONE'
    obj.parent_bone = side+'_forearm'
    obj.location = (0.,.062,0.)
    return obj


def _racket(scene,shot,rig,track,cam,w,h):
    from mathutils import Vector,Matrix
    import bpy
    racket = _model(scene,shot,track['actor'])
    body = racket
    samples = np.asarray(track['samples'])
    if samples[:,9].max()>.05:
        racket = bpy.data.objects.new('换握 · '+track['actor'],None)
        scene.collection.objects.link(racket)
        racket['octap_previs_shot_id'] = str(shot['id'])
        racket.empty_display_size = .012
        body.parent = racket
    racket.rotation_mode = 'QUATERNION'
    prev = None
    first = shot['first']+1
    weights = np.asarray(track['samples'])[:,0]
    transition = None
    for i,side in enumerate(('left','right')):
        if not np.any(np.abs(weights-i)<.1):
            continue
        follow = racket.constraints.new('COPY_LOCATION')
        follow.target = _grip(scene,shot,rig,side)
        if i and len(racket.constraints)>1:
            transition = follow
    for j,row in enumerate(track['samples']):
        frame = first+j
        scene.frame_set(frame)
        value,x,y = row[:3]
        if body!=racket:
            body.location.x = -.135*row[9]
            body.keyframe_insert('location',frame=frame,group='握位')
        # Project in the local tangent frame of the grip ray; otherwise a
        # foreshortened racket close to a screen edge sweeps the wrong way.
        facing = -st._ray(scene,cam,x/w,y/h).normalized()
        down = cam.matrix_world.to_quaternion()@Vector((0.,-1.,0.))
        right = facing.cross(down).normalized()
        down = right.cross(facing).normalized()
        def direction(v):
            return (v[0]*right+v[1]*down+v[2]*facing).normalized()
        a,b = direction(row[3:6]),direction(row[6:9])
        q = Matrix((a,b,a.cross(b))).transposed().to_quaternion()
        if prev:
            q.make_compatible(prev)
        prev = q
        racket.rotation_quaternion = q
        racket.keyframe_insert('rotation_quaternion',frame=frame,group='拍面')
        if transition:
            transition.influence = float(value>=.5)
            transition.keyframe_insert('influence',frame=frame,group='换手')
    return body


def _ball(scene,shot,track,cam,rig,w,h):
    import bpy,bmesh
    from bpy_extras.object_utils import world_to_camera_view as project
    from .compat import solid_material
    trace = np.asarray(track)
    first,last = int(trace[0,0]),int(trace[-1,0])
    mesh = bpy.data.meshes.new('网球')
    bm = bmesh.new()
    try:
        bmesh.ops.create_uvsphere(bm,u_segments=20,v_segments=12,radius=.034)
        bm.to_mesh(mesh)
    finally:
        bm.free()
    mesh.materials.append(solid_material('网球 · 黄绿',(.89,1.,.025,1.)))
    obj = _part(scene,dict(shot,first=first-1,end=last),'网球 · 飞行','tennis_ball',mesh)
    scene.frame_set(first)
    start = project(scene,cam,st._head(rig)).z
    # Estimate depth from angular diameter, never from background balls.
    radius = np.median(np.lib.stride_tricks.sliding_window_view(np.pad(trace[:,3],(3,3),mode='edge'),7),axis=1)
    positions = []
    for (t,x,y,_),diameter in zip(trace,radius):
        scene.frame_set(int(t))
        depth = float(np.clip(.068*st._pixel_focal(scene,cam,w)/max(1.,diameter),.20*start,start))
        positions.append(cam.matrix_world.translation+st._ray(scene,cam,x/w,y/h)*depth)
    _delta(obj,trace[:,0],positions,.0005,'location')
    return obj



def _sleeve(scene,cam,shot,lead,rig,sleeve,w,h):
    from bpy_extras.object_utils import world_to_camera_view as project
    first = sleeve['first']
    times = range(first,first+len(sleeve['samples']))
    scene.frame_set(first)
    st._visible(rig,first,times[-1])
    right = sleeve['side']=='right'
    sign = 1 if right else -1
    edge = w if right else 0.
    # Select the screen-inner socket of the existing cropped rig. A shirt
    # sleeve touching the border is not an entire distant standing person.
    side = min(('left','right'),key=lambda hand:sign*project(scene,cam,
               rig.matrix_world@rig.pose.bones[hand+'_upper_arm'].head).x)
    positions = []
    for t,(x,y,near) in zip(times,sleeve['samples']):
        scene.frame_set(t)
        depth = project(scene,cam,st._head(lead)).z*.97
        eye = cam.matrix_world.translation
        target = eye+st._ray(scene,cam,(edge+sign*.205*w)/w,(near-.16*h)/h)*depth
        shoulder = rig.matrix_world@rig.pose.bones[side+'_upper_arm'].head
        positions.append(rig.location+target-shoulder)
    _delta(rig,times,positions,.001,'location')
    keys = {}
    for t,(x,y,near) in zip(times,sleeve['samples']):
        scene.frame_set(t)
        depth = project(scene,cam,st._head(lead)).z*.97
        eye = cam.matrix_world.translation
        grip = eye+st._ray(scene,cam,(x-sign*.025*w)/w,(y+.07*h)/h)*(depth-.13)
        elbow = eye+st._ray(scene,cam,(edge+sign*.018*w)/w,(near+.05*h)/h)*(depth-.09)
        _arm(keys,rig,side,grip,elbow)
    _write(rig,times,keys)


def _copy_listener(scene,shot,anchor):
    """A new segment of a witnessed identity. Never change the donor action."""
    from .previs_characters import simplified_block
    from .previs_prop_scene import _locked
    from .previs_scene import _visibility
    source = next((obj for obj in scene.objects if obj.type=='ARMATURE'
                   and str(obj.get('octap_previs_actor'))==anchor['actor']
                   and str(obj.get('octap_previs_shot_id'))==anchor['owner']
                   and obj.get('octap_previs_actor_segment')==anchor['source_segment']),None)
    if not source or not simplified_block(source) or _locked(source) or source.parent or source.constraints:
        return
    mesh = next((obj for obj in source.children if obj.type=='MESH' and obj.find_armature()==source),None)
    if not mesh or _locked(mesh):
        return
    scene.frame_set(anchor['pose_frame'])
    rig = source.copy()
    rig.data = source.data.copy()
    rig.animation_data_clear()
    rig.name = f"镜头 {shot['id']} · 人物 {anchor['actor']} · 遮挡续接"
    for key in ('octap_sparse_action','octap_dense_action','octap_sparse_slot',
                'octap_sparse_result','octap_previs_initial_action'):
        if key in rig:
            del rig[key]
    body = mesh.copy()
    body.data = mesh.data.copy()
    body.animation_data_clear()
    body.parent = rig
    for mod in body.modifiers:
        if mod.type=='ARMATURE' and mod.object==source:
            mod.object = rig
    rig['octap_previs_actor_segment'] = len(shot['actors'])
    rig['octap_racket_reference_frame'] = anchor['pose_frame']
    rig['octap_racket_reference_segment'] = anchor['source_segment']
    rig['octap_previs_identity'] = source.get('octap_previs_identity',anchor['actor'])
    for obj in (rig,body):
        obj['octap_previs_shot_id'] = str(shot['id'])
        obj['octap_racket_return'] = anchor['owner']
        scene.collection.objects.link(obj)
    _visibility([rig,body],shot['first']+1,shot['end']+1)
    for bone in rig.pose.bones:
        bone.rotation_quaternion = source.pose.bones[bone.name].rotation_quaternion
        for frame in (shot['first']+1,shot['end']):
            bone.keyframe_insert('rotation_quaternion',frame=frame,group=bone.name)
    return rig


def _listener(scene,cam,shot,state,rig,lead,w,h):
    from bpy_extras.object_utils import world_to_camera_view as project
    from mathutils import Vector
    anchor = state.get('occlusion') or state.get('return')
    scale = state['scale']
    first = anchor.get('first',shot['first']+1)
    times = range(first,shot['end']+1)
    if 'occlusion' in state:
        scene.frame_set(anchor['pose_frame'])
        keys = {b.name:[b.rotation_quaternion.copy()]*len(times) for b in rig.pose.bones}
        _write(rig,times,keys)
    st._visible(rig,shot['first']+1,shot['end'])
    x,y = np.asarray(anchor['foot'])/scale
    height = anchor['height']/scale
    if 'appearance' in anchor:
        visible = np.asarray(anchor['appearance'])/scale
    else:
        visible = np.full(len(times),anchor['garment']/scale)
    positions = []
    for i,t in enumerate(times):
        scene.frame_set(t)
        near = project(scene,cam,st._head(lead))
        feet = sum((rig.matrix_world@rig.pose.bones[s+'_foot'].head for s in ('left','right')),Vector())*.5
        projected = st._pixel_focal(scene,cam,w)*(st._head(rig)-feet).length/height
        depth = max(near.z+.65,projected)
        # The blocked listener is behind the player. Use only a small part
        # of the visible sleeve offset, not the moving foreground face.
        dx = float(np.clip((visible[i]-x)*.92,-.20*height,.20*height))
        if abs(visible[i]-x)>.045*height:
            direction = 1. if visible[i]>x else -1.
            dx = direction*max(direction*dx,min(.20*height,direction*(near.x*w-x)+.044*height))
        if 'appearance' in anchor:
            dx *= min(1.,(i+1)/5)
        target = cam.matrix_world.translation+st._ray(scene,cam,(x+dx)/w,y/h)*depth
        positions.append(rig.location+target-feet)
    if 'appearance' in anchor:
        old_times = range(shot['first']+1,first)
        before = []
        for t in old_times:
            scene.frame_set(t)
            before.append(rig.location.copy())
        times = range(shot['first']+1,shot['end']+1)
        positions = before+positions
    _delta(rig,times,positions,.001,'location')


def install(scene,shot,actors,cam,w,h,fps):
    from .previs_characters import simplified_block
    from .previs_prop_scene import _locked
    state = shot.get('racket')
    if not state or not actors or cam.get('octap_racket_installed') or cam.parent or cam.constraints:
        return
    rigs = {row['segment']:rig for rig,row in actors}
    tracks = state['tracks']
    if not all(t['segment'] in rigs for t in tracks):
        return
    for rig,_ in actors:
        if (not simplified_block(rig) or rig.parent or rig.constraints or _locked(rig)
                or rig.get('octap_stage_locked') or any(b.constraints for b in rig.pose.bones)):
            return
    first = shot['first']+1
    lead = rigs[tracks[0]['segment']]
    recovered = []
    for track in tracks:
        rig = rigs[track['segment']]
        _arms(scene,cam,rig,track,first,w,h,state['close'],fps)
        if not state.get('rear'):
            _racket(scene,shot,rig,track,cam,w,h)
    if state['ball']:
        _ball(scene,shot,state['ball'],cam,lead,w,h)
    sleeve = state.get('sleeve')
    if sleeve and sleeve['segment'] in rigs:
        _sleeve(scene,cam,shot,lead,rigs[sleeve['segment']],sleeve,w,h)
        recovered.append(dict(actor=sleeve['actor'],reason='border_wrist_garment',first=sleeve['first']))
    anchor = state.get('occlusion')
    if anchor and anchor['segment'] in rigs:
        _listener(scene,cam,shot,state,rigs[anchor['segment']],lead,w,h)
        recovered.append(dict(actor=anchor['actor'],reason='stationary_feet_duplicate_pose',
                              first=anchor['first'],matches=anchor['witnesses']))
    previous = state.get('return')
    if previous:
        rig = _copy_listener(scene,shot,previous)
        if rig:
            _listener(scene,cam,shot,state,rig,lead,w,h)
            if state.get('rear'):
                _racket(scene,shot,rig,state['rear'],cam,w,h)
            recovered.append(dict(actor=previous['actor'],reason=previous['reason'],
                                  matches=previous['matches'],source=previous['owner'],rig=rig.name))
    cam['octap_racket_installed'] = True
    return dict(changed=True,shot=str(shot['id']),view='tennis',actor=state['actor'],side=state['side'],
                handoffs=state['handoffs'],recovered=recovered,ball=len(state['ball']),rackets=len(tracks))

