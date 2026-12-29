"""Assemble measured stage layers after the normal stock-character solve.

The worker owns all image inference. This module consumes its public shot
records and Blender's evaluated FK rig. Existing user rigs are never restaged.
"""
import json
import math

import numpy as np

from .compat import action_curves, solid_material


def _curves(obj):
    anim = obj.animation_data
    return list(action_curves(anim.action,anim.action_slot)) if anim and anim.action else []


def _visible(rig, first, last):
    """Modify just the covered endpoint of an automatically generated segment."""
    for obj in (rig, *rig.children_recursive):
        for curve in _curves(obj):
            if curve.data_path not in ('hide_render','hide_viewport'):
                continue
            if not any(k.co.y<.5 for k in curve.keyframe_points):
                continue
            curve.keyframe_points.clear()
            for f,v in ((first-1,1.),(first,0.),(last,0.),(last+1,1.)):
                point = curve.keyframe_points.insert(float(f),v,options={'FAST'})
                point.interpolation='CONSTANT'
            curve.update()


def _simple_keys(values, eps):
    """Retain turns and insertion points whose intervening error is visible."""
    values = np.asarray(values,dtype=float)
    if len(values)<3:
        return np.arange(len(values))
    keep = {0,len(values)-1}
    pairs = [(0,len(values)-1)]
    while pairs:
        lo,hi = pairs.pop()
        if hi<=lo+1:
            continue
        weight = ((values[lo+1:hi,0]-values[lo,0])/(values[hi,0]-values[lo,0]))[:,None]
        test = values[lo,1:]*(1.-weight)+values[hi,1:]*weight
        err = np.linalg.norm(test-values[lo+1:hi,1:],axis=1)
        i = int(np.argmax(err))
        if err[i]>eps:
            new = lo+1+i
            keep.add(new)
            pairs.extend(((lo,new),(new,hi)))
    return np.asarray(sorted(keep))


def _ray(scene, camera, x, y):
    from mathutils import Vector
    corners = camera.data.view_frame(scene=scene)
    left,right = min(p.x for p in corners),max(p.x for p in corners)
    low,high = min(p.y for p in corners),max(p.y for p in corners)
    z = abs(corners[0].z)
    return camera.matrix_world.to_quaternion() @ Vector(((left+x*(right-left))/z,(high-y*(high-low))/z,-1.))


def _pixel_focal(scene, camera, width):
    corners = camera.data.view_frame(scene=scene)
    return abs(corners[0].z)*width/(max(p.x for p in corners)-min(p.x for p in corners))


def _head(rig):
    from mathutils import Vector
    bone = rig.pose.bones['head']
    bind = rig.get('octap_previs_head_center')
    point = bone.matrix @ bone.bone.matrix_local.inverted() @ Vector(bind) if bind else bone.head
    return rig.matrix_world @ point


def _hip(rig):
    return rig.matrix_world @ rig.pose.bones['hips'].head


def _bottom(rig):
    return min((rig.matrix_world @ rig.pose.bones[k].head).z for k in ('left_foot','right_foot'))-.077


def _ground(scene, sid):
    from .previs_sole_guard import _ground_object
    floor = _ground_object(scene,sid)
    if floor is None:
        # A generated shared set intentionally has no single shot id.
        # Its active top may be measured, but never moved by one return cut.
        active = [o for o in scene.objects if o.type=='MESH' and o.name.split('.')[0]=='地面'
                  and not o.hide_render and o.get('octap_blockout_id') and len(o.data.vertices)]
        if len(active)==1:
            return None,max((active[0].matrix_world @ v.co).z for v in active[0].data.vertices)
    if floor is None or not floor.data.vertices:
        return None,None
    return floor,max((floor.matrix_world @ v.co).z for v in floor.data.vertices)


def _set_camera(scene, camera, shot, stage, lead, deck, w, h):
    """Rotate around the observed subject, preserving its source bearing."""
    from mathutils import Quaternion, Vector
    view = stage['view']
    if view=='boundary' and lead['evidence'].get('feet_ratio',1.)<.10:
        # The camera and near torso are on the same side of the rim. Set
        # their common elevation from the active lower floor, not a phantom
        # foot in the crop. Root and prop bearing offsets are solved afterwards.
        need = deck+1.44-camera.matrix_world.translation.z
        if .08<need<1.1:
            camera.delta_location.z += need
            scene.frame_set(scene.frame_current)
    if view=='audience' and lead['evidence'].get('feet_ratio',1.)<.08:
        # A crop showing only shoulders supplies no evidence for a low camera.
        need = deck+1.33-camera.matrix_world.translation.z
        if .12<need<.65:
            camera.delta_location.z += need
            scene.frame_set(scene.frame_current)
    if view=='deck' and lead.get('seat_start') is not None:
        # Maintain room over the head as a boxer settles into the corner.
        if not any(c.data_path=='delta_location' for c in _curves(camera)):
            t = lead['seat_start']
            camera.keyframe_insert('delta_location',frame=t)
            camera.delta_location.z -= .175
            camera.keyframe_insert('delta_location',frame=min(t+round(.22*(shot['end']-shot['first'])),shot['end']))
    if view!='overhead':
        return
    # The vertical vanishing directions of the two receding ropes constrain
    # pitch more strongly than a camera fit to the seated bodies.
    slopes = [(v-y)*h/((u-x)*w) for t in stage.get('lines',()) for x,y,u,v in t['edges']
              if u-x>.22 and abs(v-y)>.19]
    up, down = [a for a in slopes if a>0],[a for a in slopes if a<0]
    sine = math.sqrt(abs(float(np.median(up)*np.median(down)))) if up and down else .47
    pitch = math.asin(min(.66,max(.41,sine)))
    camera.animation_data_clear()
    camera.delta_rotation_quaternion = Quaternion()
    camera.delta_location = (0.,0.,0.)
    camera.rotation_mode = 'QUATERNION'
    camera.rotation_quaternion = Quaternion((1.,0.,0.),math.pi*.5-pitch)
    focal = _pixel_focal(scene,camera,w)
    center = np.median(np.asarray(lead['keys'])[:,1:4],axis=0)
    depth = min(12.,max(3.,focal*.235/center[2]))
    camera.location = Vector((0.,0.,deck+.98+depth*(math.sin(pitch)-(h*.5-center[1])/focal*math.cos(pitch))))
    camera['octap_stage_pitch'] = math.degrees(pitch)
    # Indoor caps from the original level solve must not bisect an overhead camera.
    for obj in scene.objects:
        if str(obj.get('octap_blockout_shot',''))==str(shot['id']) and obj.name.startswith('室内天花'):
            obj.location.z = max(obj.location.z,camera.location.z+1.5)
    scene.frame_set(scene.frame_current)


def _seat_pose(scene, rig, row, fps):
    """Lower thighs toward a stool. Express rotations in original FK channels."""
    from mathutils import Vector
    if row.get('seat_start') is None:
        return
    low,last = int(row['seat_start']),row['last']
    stride = max(1,round(fps/6))
    frames = sorted(set(range(low,last+1,stride))|{last})
    channels = {}
    for f in frames:
        scene.frame_set(f)
        amount = 1. if low==row['first'] else min(1.,(f-low)/max(1,.34*fps))
        amount = amount*amount*(3.-2.*amount)
        bones = rig.pose.bones
        for side,sign in (('left',1),('right',-1)):
            names = [side+'_'+part for part in ('thigh','shin','foot')]
            thigh,shin,foot = [bones[k] for k in names]
            prev = thigh.parent.matrix.copy()
            direction = Vector((sign*.18,-1.,-.06)).normalized()
            targets = [direction,Vector((0.,.07,-1.)).normalized(),Vector((sign*.18,-1.,-.14)).normalized()]
            matrices = [thigh.matrix.copy(),shin.matrix.copy(),foot.matrix.copy()]
            toes = bones.get(side+'_toe')
            axes = [shin.head-thigh.head,foot.head-shin.head,(toes.head-foot.head) if toes else foot.tail-foot.head]
            for bone,matrix,axis,target in zip((thigh,shin,foot),matrices,axes,targets):
                if axis.length<1.e-5:
                    break
                correction = axis.rotation_difference(target)
                final = (correction @ matrix.to_quaternion()).to_matrix().to_4x4()
                final.translation = matrix.translation
                local = bone.bone.convert_local_to_pose(final,bone.bone.matrix_local,invert=True,
                          parent_matrix=prev,parent_matrix_local=bone.parent.bone.matrix_local)
                current = bone.rotation_quaternion.copy()
                q = current.slerp(local.to_quaternion(),amount)
                if bone.name in channels:
                    q.make_compatible(channels[bone.name][-1][1])
                channels.setdefault(bone.name,[]).append((f,q))
                prev = final
    for name,keys in channels.items():
        bone = rig.pose.bones[name]
        path = bone.path_from_id('rotation_quaternion')
        for curve in _curves(rig):
            if curve.data_path==path:
                for k in list(curve.keyframe_points)[::-1]:
                    if k.co.x>=low-.01:
                        curve.keyframe_points.remove(k,fast=True)
                curve.update()
        for frame,q in keys:
            bone.rotation_quaternion = q
            bone.keyframe_insert('rotation_quaternion',frame=frame,group=name)


def _line_anchor(stage, frame, h):
    samples = []
    for row in stage.get('lines',()):
        edges = [(x,y,u,v) for x,y,u,v in row['edges'] if u-x>.16 and abs(y-v)<.15 and min(y,v)>.30]
        if edges:
            line = max(edges,key=lambda e:e[2]-e[0])
            samples.append((row['frame'],.5*(line[1]+line[3])))
    if len(samples)<2:
        return .94*h
    t,y = np.asarray(samples).T
    return float(np.clip(np.interp(frame,t,y),.45,.97))*h


def _gaze(scene,rig,row,stage):
    """Use repeated independent eye/nose turns. Keep the original neck animation."""
    from mathutils import Quaternion
    seated_turn=stage['view']=='deck' and row.get('seat_start') is not None
    if len(row['evidence'].get('face_frames',()))<3 or (not seated_turn and stage['view'] not in ('boundary','portrait','audience')):
        return
    head = rig.pose.bones['head']
    if head.rotation_mode!='QUATERNION':
        return
    names = [a['role'] for a in stage['actors']]
    values = np.asarray(row['keys'])
    angles = np.clip(values[:,4]*1.96,-1.3,1.3)
    opposite={'principal':'partner','partner':'principal'}.get(row['role'])
    if opposite in names:
        other = next(a for a in stage['actors'] if a['role']==opposite)
        if other.get('keys'):
            side = np.sign(other['keys'][0][1]-values[0,1])
            # When the near face is in profile the detector may follow a
            # spectator behind it. Prefer the measured opposing speaker.
            leaving = next((a for a in (other,row) if 'exit' in a),other)
            until = leaving.get('exit',{}).get('last',leaving['last'])
            if 'exit' in row:
                until -= max(2,round((row['last']-row['first'])*.19))
            weight=np.clip((until-values[:,0])/6.,0.,1.)
            angles = weight*side*1.12+(1.-weight)*angles
    keys = []
    for (f,*_),yaw in zip(values,angles):
        scene.frame_set(int(f))
        pitch = -.16 if stage['view']=='boundary' else 0.
        q = Quaternion((0.,0.,1.),float(yaw)) @ Quaternion((1.,0.,0.),pitch)
        target = q.to_matrix().to_4x4() @ head.bone.matrix_local
        target.translation = head.matrix.translation
        local = head.bone.convert_local_to_pose(target,head.bone.matrix_local,invert=True,
                  parent_matrix=head.parent.matrix,parent_matrix_local=head.parent.bone.matrix_local)
        rotation = head.rotation_quaternion.slerp(local.to_quaternion(),.80)
        if keys:
            rotation.make_compatible(keys[-1][1])
        keys.append((int(f),rotation))
    for curve in _curves(rig):
        if curve.data_path==head.path_from_id('rotation_quaternion'):
            curve.keyframe_points.clear()
    for f,q in keys:
        head.rotation_quaternion = q
        head.keyframe_insert('rotation_quaternion',frame=f,group='head')


def _resting_hand(scene,guest,lead,row):
    """Align a cropped helper's extended arm to the near outer shoulder."""
    from mathutils import Vector
    if any(c.data_path=='location' for c in _curves(guest)) or not row.get('keys'):
        return
    side = -1 if row['box'][0]<row['box'][2]*.25 else 1
    target = lead.pose.bones['right_upper_arm' if side<0 else 'left_upper_arm']
    arm = 'left' if side<0 else 'right'
    hand = guest.pose.bones[arm+'_hand']
    links = [guest.pose.bones[arm+'_'+k] for k in ('upper_arm','forearm','hand','palm')]
    directions = [Vector((-side,.04,-.48)),Vector((-side,-.32,.13)),Vector((-side,-.1,-.10))]
    rotations = {b.name:[] for b in links[:-1]}
    for f,*_ in row['keys']:
        scene.frame_set(int(f))
        prev = links[0].parent.matrix.copy()
        for b,child,direction in zip(links,links[1:],directions):
            axis = child.head-b.head
            q = axis.rotation_difference(direction) @ b.matrix.to_quaternion()
            mat = q.to_matrix().to_4x4()
            mat.translation = b.head
            local = b.bone.convert_local_to_pose(mat,b.bone.matrix_local,invert=True,
                      parent_matrix=prev,parent_matrix_local=b.parent.bone.matrix_local)
            rot = local.to_quaternion()
            if rotations[b.name]:
                rot.make_compatible(rotations[b.name][-1][1])
            rotations[b.name].append((int(f),rot))
            prev = mat
    for b in links[:-1]:
        for curve in _curves(guest):
            if curve.data_path==b.path_from_id('rotation_quaternion'):
                curve.keyframe_points.clear()
        for t,q in rotations[b.name]:
            b.rotation_quaternion = q
            b.keyframe_insert('rotation_quaternion',frame=t,group=b.name)
    keys = []
    for f,*_ in row['keys']:
        scene.frame_set(int(f))
        wrist = guest.matrix_world @ hand.head
        contact = lead.matrix_world @ target.head+Vector((.021*side,-.053,.046))
        move = contact-wrist
        keys.append([int(f),*(guest.location+move)])
    for i in _simple_keys(keys,.012):
        f,*offset = keys[i]
        guest.location = offset
        guest.keyframe_insert('location',frame=f,group='按肩位置')


def _place(scene, cam, rig, row, stage, deck, width, height, fps, lead_depth, held=()):
    """Set an independent sparse offset on top of the generated root motion."""
    view,role = stage['view'],row['role']
    main = role in ('principal','partner')
    if (not row.get('keys') or view=='unknown' or row.get('covered_by') is not None
            or any(c.data_path=='location' for c in _curves(rig))):
        return {}
    if view=='deck' and (row['evidence']['feet_ratio']>.33 or not any(a.get('seat_start') for a in stage['actors'])):
        return {}
    if view=='deck' and row['evidence']['face_ratio']<.25:
        return {}
    if view=='portrait' and not main:
        return {}
    if view=='boundary' and role=='background':
        if (row['box'][0]<.04*width and row['box'][2]<.33*width and row['evidence']['feet_ratio']<.05
                and row['box'][3]>.86*height):
            role='edge'
        elif not row['evidence']['face_frames']:
            return {}
    if view=='audience' and role=='background' and not row['evidence']['face_frames']:
        return {}
    if main:
        _gaze(scene,rig,row,stage)
        if view=='boundary' and row['support']=='ground' and row['evidence']['feet_ratio']<.04:
            from .previs_stage_support import standing
            standing(scene,rig,row)
    if 'entry_recovery' in row:
        from . import previs_stage_entry as entry
        entry.restore(scene,rig,row,_curves,_visible)
    if 'bridge' in row or 'exit' in row or 'persistence' in row:
        _visible(rig,row['first'],row['last'])
    if row.get('seat_start') is not None and view in ('deck','overhead','portrait'):
        _seat_pose(scene,rig,row,fps)
    values = np.asarray(row['keys'],dtype=float)
    radius = max(.12,float(rig.get('octap_previs_head_width',.225)))
    offsets, heads, active = [], [], []
    held_here = [p for p in held if p.get('segment')==row['segment']]
    item=bool(held_here)
    unfolding=next((p for p in held_here if p.get('kind')=='fan' and p.get('opening')),None)
    received = next((p for p in held_here if p.get('evidence',{}).get('contact')=='receive'
                     and p.get('keys') and any(a.get('id')==p.get('id') and a.get('segment')!=p.get('segment')
                     and abs(a['last']-p['first'])<=2 for a in held)),None)
    if received:
        trace = np.asarray(received['keys'],dtype=float)
        reach = (trace[:,1]+trace[:,3])/(2.*width)
    for f,x,y,size,yaw in values:
        scene.frame_set(int(f))
        if rig.hide_render:
            continue
        head = _head(rig)
        hip = _hip(rig)
        cam_pos = cam.matrix_world.translation
        focal = _pixel_focal(scene,cam,width)
        if view=='audience' and main:
            if role=='principal':
                partner = next((a for a in stage['actors'] if a['role']=='partner' and a.get('keys')),None)
                if partner and f<=partner['last']:
                    x -= np.sign(partner['keys'][0][1]-values[0,1])*width*.03
            if role=='partner' and lead_depth is not None:
                lead_x = np.interp(f,lead_depth[:,0],lead_depth[:,2])
                sign = np.sign(values[0,1]-lead_depth[0,2])
                x = lead_x+sign*max(sign*(x-lead_x),size*1.68)
        ray = _ray(scene,cam,x/width,y/height)
        depth = max(.7, focal*radius/max(size,.04*height))
        if view=='overhead':
            floor = deck-(.70 if row['support']=='ground' else 0.)
            if row.get('seat_start') is not None:
                target_z = deck+.434+(head.z-hip.z)
            else:
                target_z = floor+np.clip(head.z-_bottom(rig),.94,1.6)
            depth = np.clip((target_z-cam_pos.z)/min(-.12,ray.z),1.,20.)
        elif view=='deck':
            if role=='occluder':
                # A corner attendant stays beside the seated head.
                sign = -1 if row['box'][0]<.16*width else 1
                if lead_depth is not None:
                    lead_x = np.interp(f,lead_depth[:,0],lead_depth[:,2])
                    minimum=max(size*1.12,focal*(.34 if item else .49)/max(1.,np.interp(f,lead_depth[:,0],lead_depth[:,1])))
                    x = lead_x+sign*max(minimum,sign*(x-lead_x))
                ray = _ray(scene,cam,x/width,y/height)
            if role!='principal' and lead_depth is not None:
                measured=np.interp(f,lead_depth[:,0],lead_depth[:,1])
                if role=='occluder' and item:
                    depth=max(.7,measured-.295)
                else:
                    depth = np.clip(depth,measured+.34,measured+(.48 if role=='occluder' else .71))
        elif view in ('audience','boundary') and not main:
            if role=='occluder':
                x = max(x,.86*width) if row['box'][0]>.1*width else min(x,.14*width)
                ray = _ray(scene,cam,x/width,y/height)
                depth = min(depth, .000665*focal, .68*np.interp(f,lead_depth[:,0],lead_depth[:,1])) if lead_depth is not None else depth
            elif role=='edge':
                x = -.145*width if row['box'][0]<.08*width else 1.145*width
                if received and row['box'][0]<.08*width:
                    # A cropped receiver reaches toward the observed exchange,
                    # then withdraws with the item rather than blocking the rear face.
                    weight = np.clip(1.+(f-received['first'])/(.42*fps),0.,1.)
                    contact = np.clip(np.interp(f,trace[:,0],reach)-.449,-.345,.008)
                    contact -= .04*np.clip((f-received['last'])/(.33*fps),0.,1.)
                    x = (1.-weight)*x+weight*contact*width
                y = .25*height
                ray = _ray(scene,cam,x/width,y/height)
                depth = min(focal*.000665,.68*np.interp(f,lead_depth[:,0],lead_depth[:,1])) if lead_depth is not None else depth
            elif lead_depth is not None:
                depth = max(depth,1.65*np.interp(f,lead_depth[:,0],lead_depth[:,1]))
                depth = min(depth,3.60*np.interp(f,lead_depth[:,0],lead_depth[:,1]))
        goal = cam_pos+ray*float(depth)
        if unfolding and view=='overhead' and not main and row['support']=='deck':
            # Let the approaching attendant present the fan in front of the
            # seated person's sleeve, keeping feet on the same platform.
            approach=_ray(scene,cam,.5,.5)
            approach.z=0.
            span=max(1.,.72*fps)
            t=float(np.clip(1.+(f-unfolding['first'])/span,0.,1.))
            t*=float(np.clip(1.+(unfolding['last']-f)/span,0.,1.))
            goal-=.77*t*t*(3.-2.*t)*approach.normalized()
        if view=='deck' and row.get('seat_start') is not None:
            weight = np.clip((f-row['seat_start'])/(.34*fps),0.,1.)
            goal.z = max(goal.z,deck+head.z-hip.z+.465)
            if weight>0.:
                goal.z = (1.-weight)*goal.z+weight*(deck+head.z-hip.z+.465)
        elif view=='deck':
            goal.z = max(goal.z,deck+head.z-_bottom(rig)-.025)
        elif view=='boundary' and role=='occluder' and y<0. and row['evidence']['feet_ratio']<.12:
            # The torso remains in the crop even as a hidden head tips out.
            # Use its source edge and a chest landmark, not the unseen face alone.
            left=row['box'][0]<width*.13
            limit=(.19 if left else .81)*width
            grip=row.get('rail_grip')
            if grip:
                t=min(1.,(f-grip['first'])/(.53*fps)+1.,(grip['last']-f)/(.43*fps)+1.)
                bias=max(0.,t)
                limit+=width*(.194 if left else -.194)*bias
                goal.z-=.072*bias
            aim=cam_pos+_ray(scene,cam,limit/width,.60)*float(depth)
            torso=.54*head+.46*hip
            bias=aim.x-(goal.x+torso.x-head.x)
            goal.x+=np.clip(bias,-.40,.40)*.96 if grip else np.clip(bias,-.28,.28)*.82
        elif view=='boundary' and role not in ('occluder','edge'):
            ground = deck+head.z-_bottom(rig)
            if main:
                goal.z = max(goal.z,ground-.012)
            else:
                goal.z = ground
        elif view=='audience':
            # Off-frame legs cannot justify lowering the floor or walking the
            # actor through it. Keep the eye bearing unless it breaks support.
            ground = deck+head.z-_bottom(rig)
            if not main:
                goal.z = ground
            elif not row.get('exit') or f<row['exit']['last']:
                goal.z = np.clip(goal.z,ground-.012,ground+.14)
        shift = goal-head
        if not np.isfinite(shift).all() or shift.length>28.:
            continue
        active.append([int(f),float(depth),float(x)])
        offsets.append([int(f),*(rig.location+shift)])
        heads.append([int(f),*(hip+shift)])
    if len(offsets)<2:
        return {}
    chosen = _simple_keys(offsets,.012)
    for i in chosen:
        t,*pos = offsets[i]
        rig.location = pos
        rig.keyframe_insert('location',frame=t,group='场地站位')
    for curve in _curves(rig):
        if curve.data_path=='location':
            for point in curve.keyframe_points:
                point.interpolation='LINEAR'
    return dict(keys=len(chosen),bearing=np.asarray(active),hips=np.asarray(heads))


def _new_piece(scene,shot,label,kind,center,size,mat,*,yaw=0.,round_edge=False):
    import bpy,bmesh
    from .previs_scene import _visibility
    mesh = bpy.data.meshes.new(label)
    builder = bmesh.new()
    try:
        if round_edge:
            bmesh.ops.create_cone(builder,segments=16,radius1=.5,radius2=.5,depth=1.,cap_ends=True)
        else:
            bmesh.ops.create_cube(builder,size=1.)
        for vert in builder.verts:
            for i in range(3):
                vert.co[i] *= size[i]
        builder.to_mesh(mesh)
    finally:
        builder.free()
    mesh.update()
    obj = bpy.data.objects.new(label,mesh)
    scene.collection.objects.link(obj)
    obj['octap_previs_shot_id'] = str(shot['id'])
    obj['octap_blockout_shot'] = str(shot['id'])
    obj['octap_stage_part'] = kind
    obj['octap_scene_part_kind'] = kind
    obj.location = center
    obj.rotation_euler.z = yaw
    obj.data.materials.append(mat)
    _visibility([obj],shot['first']+1,shot['end']+1)
    return obj


def _deck(scene,shot,stage,actors,lead,hips,deck,cam,w,h):
    from mathutils import Vector, Quaternion
    middle = (shot['first']+shot['end']+1)//2
    scene.frame_set(middle)
    view = stage['view']
    focus = _hip(lead)
    piece_names = []
    mats = {}
    def add(label,kind,center,size,color,**kwargs):
        if color not in mats:
            mats[color] = solid_material(label,(*color,1.))
        obj = _new_piece(scene,shot,label,kind,center,size,mats[color],**kwargs)
        piece_names.append(obj.name)
        return obj
    if view=='audience' or (view=='portrait' and hips is None):
        return []
    if not stage.get('lines') and stage['kind']=='ring' and hips is None:
        return []
    yaw = math.pi*.25 if view=='overhead' else 0.
    side = 5.65
    center = Vector((focus.x,focus.y,deck))
    if view=='boundary':
        lead_pos = _head(lead)
        camera = cam.matrix_world.translation
        from .previs_stage_support import near_edge
        depth = near_edge(scene,shot,actors,lead,camera,max(1.,.64*(lead_pos.y-camera.y)))
        scene.frame_set(middle)
        line = max(.73*h, _line_anchor(stage,middle,h))
        at = camera + _ray(scene,cam,.5,line/h)*depth
        center.x,center.y = at.x,at.y-side*.5
        center.z = deck+.70 if stage['kind']=='ring' else min(deck+.8,max(deck+.45,at.z-.91))
        # Keep the witnessed strand below faces on the far side. A tight
        # reverse cut often sees just one of the middle and bottom strands.
        heights=[]
        for f in np.unique(np.linspace(shot['first']+1,shot['end'],11).astype(int)):
            scene.frame_set(int(f))
            pos=cam.matrix_world.translation
            towards=_ray(scene,cam,.5,max(.71,_line_anchor(stage,int(f),h)/h))
            if towards.y>.5:
                heights.append((pos+towards*((center.y+side*.5-.10-pos.y)/towards.y)).z-center.z)
        near_level=float(np.clip(np.median(heights),.42,1.02)) if heights else .59
        scene.frame_set(middle)
    elif view=='overhead':
        # Place the back corner above the supported lead. The two ropes
        # then recede in opposite directions in the image.
        from .previs_stage_support import rear_distance
        dx,reach=rear_distance(scene,shot,actors,focus)
        center.x+=dx
        center.y-=side/math.sqrt(2.)-reach
        scene.frame_set(middle)
    elif np.median([r['evidence'].get('feet_ratio',0.) for _,r in actors])>.24:
        pos = [_hip(rig) for rig,row in actors if row['support']=='deck' and not rig.hide_render]
        if pos:
            center.x = (min(v.x for v in pos)+max(v.x for v in pos))*.5
            center.y = (min(v.y for v in pos)+max(v.y for v in pos))*.5
            side = min(8.,max(side,np.ptp([p.x for p in pos])+1.4,np.ptp([p.y for p in pos])+1.4))
    else:
        # A near side observer must not suddenly stand on the front rope.
        center.y = focus.y-side*.5+1.34
    top = center.z
    add('有限台面','platform',(center.x,center.y,top-.05),(side,side,.10),(.22,.27,.31),yaw=yaw)
    skirt = .58
    add('台基','apron',(center.x,center.y,top-.10-skirt*.5),(side-.07,side-.07,skirt),(.095,.126,.17),yaw=yaw)
    if stage['kind']=='ring' and view!='portrait':
        dirs = [Vector((dx,dy,0)) for dx,dy in ((-1,1),(1,1),(1,-1),(-1,-1))]
        corners = [center+Quaternion((0.,0.,1.),yaw) @ (d*(side*.5-.10)) for d in dirs]
        if view=='boundary':
            from . import previs_stage_grip
            previs_stage_grip.install(scene,shot,cam,actors,corners[0],corners[1],add)
            scene.frame_set(middle)
        for i,pt in enumerate(corners):
            add('台角立柱','post',pt+Vector((0.,0.,.62)),(.105,.105,1.24),(.12,.14,.16),yaw=yaw)
            other = corners[(i+1)%len(corners)]
            # Only reconstruct visible boundary spans. The near edge is
            # outside the source frustum in a view taken from on the deck.
            if view=='boundary' and i!=0:
                continue
            if view=='deck' and i==2:
                continue
            # At the cropped rim the observed strand is the middle rope.
            levels = (near_level-.27,near_level) if view=='boundary' else (.39,.68,.97)
            for z in levels:
                obj = add('围绳','rope',.5*(pt+other)+Vector((0.,0.,z)),(.026,.026,(other-pt).length),
                          (.54,.46,.32),round_edge=True)
                obj.rotation_mode = 'QUATERNION'
                obj.rotation_quaternion = (other-pt).to_track_quat('Z','Y')
    if hips is not None:
        rows = hips[hips[:,0]>=np.median(hips[:,0])]
        x,y = np.median(rows[:,1:3],axis=0)
        add('坐凳面','stool',(x,y,top+.359),(.42,.39,.064),(.43,.22,.12),round_edge=True)
        add('坐凳支撑','stool_leg',(x,y,top+.17),(.085,.085,.34),(.25,.19,.15),round_edge=True)
        add('坐凳底','stool_base',(x,y,top+.025),(.36,.36,.05),(.21,.20,.19),round_edge=True)
    return piece_names


def _tone(rig, row):
    recolor = row.get('display')
    contrast = str(rig.get('octap_display_color_id',''))=='0' and row['role'] in ('principal','partner')
    background = row['role']=='background'
    if (not background and not recolor and not contrast) or rig.get('octap_stage_subdued'):
        return
    # Retain the existing hue for identity. Reduce competing highlights on
    # confirmed extras, with a private material for each editable performer.
    for obj in rig.children_recursive:
        if obj.type!='MESH' or not obj.data.materials or obj.data.users>1:
            continue
        mat = obj.data.materials[0]
        if mat is None:
            continue
        color = mat.diffuse_color[:3]
        if recolor:
            from .previs_characters import PALETTE
            color = PALETTE[(int(recolor)-1)%len(PALETTE)][:3]
            rig['octap_display_color_id']=str(recolor)
            rig['octap_stage_color_reason']=row['color_reason']
        rgba = tuple(.36*c+.035 for c in color)+(1.,) if background else tuple(color)+(1.,)
        obj.data.materials[0] = solid_material(mat.name+(' · 背景' if background else ' · 角色'),rgba)
        obj.color = rgba
        if contrast and len(obj.data.materials)>1:
            obj.data.materials[1] = solid_material('主体 · 朝向',(.12,.22,.28,1.))
        if background and len(obj.data.materials)>1:
            obj.data.materials[1] = solid_material('背景人物 · 细节',(.31,.32,.33,1.))
        rig['octap_stage_subdued'] = True


def _solve(scene,shot,stage,actors,cam,w,h,fps):
    sid = str(shot['id'])
    role = next(((rig,row) for rig,row in actors if row['role']=='principal' and row.get('keys')),None)
    if role is None:
        return dict(shot=sid,reason='no_reliable_focus')
    lead,root = role
    mid = (root['first']+root['last'])//2
    scene.frame_set(mid)
    if lead.hide_render:
        return dict(shot=sid,reason='focus_unavailable')
    floor,z = _ground(scene,sid)
    deck = float(z if z is not None else _bottom(lead))
    view = stage['view']
    if view=='portrait' and root.get('seat_start') is not None:
        # The close-up may share a ground with its reverse cut. Do not move it.
        deck+=.70
    elif view in ('deck','overhead') and floor is not None:
        floor.location.z -= .70
    _set_camera(scene,cam,shot,stage,root,deck,w,h)
    solved,hips,lead_depth = [],None,None
    for rig,row in sorted(actors,key=lambda pair:pair[0]!=lead):
        _tone(rig,row)
        result = _place(scene,cam,rig,row,stage,deck,w,h,fps,lead_depth,shot.get('held_props',()))
        if result:
            solved.append(dict(rig=rig.name,role=row['role'],support=row['support'],keys=result['keys']))
            if rig==lead:
                lead_depth = result['bearing']
                if row.get('seat_start') is not None:
                    hips = result['hips']
    if view=='portrait' and root.get('seat_start') is not None:
        for rig,row in actors:
            if row['role']=='occluder' and len(row['evidence'].get('face_frames',()))<2:
                _resting_hand(scene,rig,lead,row)
    from . import previs_stage_support
    hips = previs_stage_support.refine(scene,shot,stage,actors,lead,root,hips,deck,cam,fps)
    parts = _deck(scene,shot,stage,actors,lead,hips,deck,cam,w,h)
    if view=='boundary' and root.get('bridge',{}).get('pose'):
        from . import previs_stage_bridge
        previs_stage_bridge.install(scene,lead,root,actors,shot.get('held_props',()),_curves)
    from . import previs_seat_transition
    seated = previs_seat_transition.install(scene,shot,actors,cam,w,h,fps)
    from . import previs_shoulder_touch
    touch = previs_shoulder_touch.install(scene,shot,stage,actors,cam,w,h,fps)
    cam['octap_stage_installed']=True
    return dict(shot=sid,view=view,changed=bool(solved or parts),actors=solved,parts=parts,shoulder_contact=touch,seat_transition=seated)


def install(scene,data,retake=None,*,contact_pass=False):
    """Solve each new shot once. Contact solves follow generic posture and support."""
    from . import previs_contact_tasks as contact
    specialized = contact.enabled(data,retake)
    from .previs_acceptance import current_cast
    from .previs_characters import simplified_block
    before = scene.frame_current,scene.frame_subframe
    by_shot = {}
    reports = []
    try:
        for cam,rig,shot,actor in current_cast(scene,data):
            sid = str(shot['id'])
            if retake is not None and str(retake)!=sid:
                continue
            if bool(specialized and contact.task(shot)) != contact_pass:
                continue
            stage = shot.get('stage_roles') or {}
            roles = stage.get('actors') or ()
            segment = rig.get('octap_previs_actor_segment')
            if not isinstance(segment,int) or not (0<=segment<len(roles)):
                continue
            row = roles[segment]
            if row.get('actor')!=str(actor['id']) or row.get('segment')!=segment:
                continue
            rig['octap_stage_role'] = row['role']
            rig['octap_stage_support'] = row['support']
            if (not simplified_block(rig) or rig.parent or rig.constraints or rig.get('octap_stage_locked')
                    or not all(k in rig.pose.bones for k in ('head','hips','left_foot','right_foot'))):
                continue
            by_shot.setdefault(sid,(shot,cam,stage,[]))[3].append((rig,row))
        if contact_pass and specialized:
            cameras = {m.frame: m.camera for m in scene.timeline_markers if m.camera}
            for shot in data['shots']:
                if not shot.get('actors') and contact.task(shot) in ('view_motion','suspended_crop','vertical_view'):
                    sid = str(shot['id'])
                    cam = cameras.get(shot['first']+1)
                    if cam and str(cam.get('octap_previs_shot_id',sid)) == sid:
                        by_shot[sid] = (shot,cam,shot['stage_roles'],[])
        for sid,(shot,cam,stage,actors) in by_shot.items():
            complete = len(actors) == len(shot.get('actors',()))
            if not complete and contact_pass and contact.task(shot) == 'suspended_crop':
                from .previs_cast_segments import bindings
                segments = {row['segment'] for _,row in actors}
                for rig, _ in actors:
                    segments.update(run[0] for run in bindings(rig))
                complete = segments == set(range(len(shot.get('actors', ()))))
            if not complete and contact_pass and contact.task(shot) == 'pair_space':
                from .previs_cast_segments import bindings
                # Background runs can already have been combined. Never retarget
                # a merged lead, or take a missing/locked lead for a bystander.
                coverage = set()
                single = set()
                for rig, row in actors:
                    runs = bindings(rig)
                    if not runs:
                        single.add(row['segment'])
                    coverage.update(run[0] for run in runs)
                    coverage.add(row['segment'])
                targets = set(shot['pair_space'].get('segments', ()))
                complete = (len(targets) == 2 and targets <= single and
                            coverage == set(range(len(shot['actors']))))
            explicit = contact_pass and contact.task(shot) in ('vertical_view', 'suspended_crop')
            if ((stage.get('kind')=='unknown' or explicit) and not any(data.get('cast_signature') or ())
                    and complete and not cam.get('octap_stage_installed')):
                from . import previs_bearing_recovery as framing, previs_low_stance as low
                target = low if stage.get('low_stance') else framing
                if stage.get('catwalk'):
                    from . import previs_catwalk as target
                elif stage.get('court'):
                    from . import previs_court_stage as target
                args = (scene,shot,actors,cam,data['width'],data['height'],data['fps'])
                result = contact.install(*args) if contact_pass else None
                if not result and actors and len(actors)==len(shot['actors']):
                    result = target.install(*args)
                if result:
                    if stage.get('court') and (stage.get('ball_trace') or stage['court'].get('rim')) and data.get('held_prop_mode','AUTO')=='AUTO':
                        from . import previs_court_ball
                        result['ball'] = previs_court_ball.install(*args)
                    cam['octap_stage_installed'] = True
                    reports.append(result)
                continue
            if (stage.get('kind') not in ('ring','platform') or stage.get('view')=='unknown'
                    or cam.get('octap_stage_installed') or stage.get('status') not in ('ok','face_witness_missing')
                    or any(data.get('cast_signature') or ())):
                continue
            reports.append(_solve(scene,shot,stage,actors,cam,data['width'],data['height'],data['fps']))
        result = dict(schema=1,changed=any(r.get('changed') for r in reports),shots=reports)
        if reports:
            review = result
            if retake or contact_pass:
                try:
                    prior = json.loads(scene.get('octap_stage_review','{}'))
                except (ValueError,TypeError):
                    prior = {}
                replaced = {str(r['shot']) for r in reports}
                retained = [r for r in prior.get('shots',()) if str(r.get('shot')) not in replaced]
                review = dict(result,shots=retained+reports)
            scene['octap_stage_review'] = json.dumps(review,ensure_ascii=False)
        return result
    finally:
        scene.frame_set(before[0],subframe=before[1])
