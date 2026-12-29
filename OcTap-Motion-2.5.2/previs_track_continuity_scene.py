"""Apply image-supported in-shot tracks on the generated reference armature."""
import math

import numpy as np
from mathutils import Matrix, Vector

from . import previs_acro_support as ac, previs_stage_scene as st
from .previs_prop_fit import smooth
from .previs_prop_posture import _curves
from .previs_prop_scene import _locked


_SEGMENTS = ('left_thigh','left_shin','right_thigh','right_shin')


def _world(bone):
    return (bone.matrix@bone.bone.matrix_local.inverted()).to_3x3()


def _reach(rig,body,cue,i):
    side = ('left_' if cue['side']==0 else 'right_')
    x,y = cue['axis']
    basis = _world(rig.pose.bones[side+'upper_arm'])
    rotations = {}
    for a,b in (('upper_arm','forearm'),('forearm','hand')):
        current = _world(rig.pose.bones[side+a])
        rest = Vector(body.rest[side+b]-body.rest[side+a])
        target = Vector((x,-.29 if a=='upper_arm' else -.18,-y))
        turn = (basis@rest).rotation_difference(target)
        q = current.to_quaternion().slerp((turn.to_matrix()@basis).to_quaternion(),cue['influence'][i])
        rotations[side+a] = np.array(q.to_matrix())
    return rotations


def _rotations(rig, body, angles,split):
    # Preserve pelvis yaw. Resolve projected knee flexion in the actor's
    # forward half plane, not against a fixed screen-facing knee pole.
    forward = _world(rig.pose.bones['hips'])@Vector((0,-1,0))
    yaw = Matrix.Rotation(math.atan2(forward.x,-forward.y),3,'Z')
    rotations = {}
    for k,side in enumerate(('left_','right_')):
        a,b = angles[0][k],angles[1][k]
        bend = (a-b)*forward.x
        if split:
            # Panel crops show a projected stride in a different view from
            # the torso. Retain lateral separation in the secondary view.
            a = (a+.12*(1-2*k))*.98
        elif bend<0:
            correction = .5*(b-a)*min(1.,abs(forward.x)*1.6)
            a,b = a+correction,b-correction
        for joint,next_joint,angle,pole in (('thigh','shin',a,1),('shin','foot',b,-1)):
            rest = Vector(body.rest[side+next_joint]-body.rest[side+joint])
            direction = Vector((math.sin(angle),forward.y*pole*.095,-math.cos(angle)))
            turn = (yaw@rest).rotation_difference(direction)
            rotations[side+joint] = np.array(turn.to_matrix()@yaw)
    return rotations


def _lower_view(mesh):
    """A second view of the *same* deformed blocks after the armature.

    One action, one actor. The second crop is removable and uses neither
    a baked image plane nor a duplicate, independently animated skeleton.
    """
    import bpy
    attr = mesh.data.attributes.new('split_leg','BOOLEAN','POINT')
    groups = {mesh.vertex_groups[name].index for name in _SEGMENTS}
    attr.data.foreach_set('value',np.array([any(g.group in groups and g.weight>.9 for g in v.groups)
                                           for v in mesh.data.vertices],dtype=bool))
    tree = bpy.data.node_groups.new('分屏 · 腿部视图','GeometryNodeTree')
    for io in ('INPUT','OUTPUT'):
        tree.interface.new_socket(name='Geometry',in_out=io,socket_type='NodeSocketGeometry')
    def node(kind,x,y):
        out = tree.nodes.new(kind)
        out.location = x,y
        return out
    source = node('NodeGroupInput',-600,250)
    select = node('GeometryNodeInputNamedAttribute',-600,-40)
    select.data_type = 'BOOLEAN'
    select.inputs['Name'].default_value = attr.name
    sub = node('GeometryNodeSeparateGeometry',-380,90)
    sub.domain = 'POINT'
    transform = node('GeometryNodeTransform',-140,90)
    join = node('GeometryNodeJoinGeometry',100,220)
    out = node('NodeGroupOutput',320,220)
    add = tree.links.new
    add(source.outputs[0],sub.inputs['Geometry'])
    add(select.outputs['Attribute'],sub.inputs['Selection'])
    add(sub.outputs['Selection'],transform.inputs['Geometry'])
    add(transform.outputs[0],join.inputs[0])
    add(source.outputs[0],join.inputs[0])
    add(join.outputs[0],out.inputs[0])
    mesh.modifiers.new('分屏 · 腿部视图','NODES').node_group = tree
    return tree,transform.inputs['Translation'],transform.inputs['Scale']


def _bounds(rig,body,group):
    bottom,top = math.inf,-math.inf
    for name in group:
        bone = rig.pose.bones[name]
        mat = rig.matrix_world@bone.matrix@bone.bone.matrix_local.inverted()
        zz = body.skin[name]@np.array(mat[2][:3])+mat[2][3]
        bottom,top = min(bottom,zz.min()),max(top,zz.max())
    return bottom,top


def _linear(obj,paths,frames):
    for curve in st._curves(obj):
        if not paths or curve.data_path in paths:
            for key in curve.keyframe_points:
                if frames[0]<=key.co.x<=frames[-1]:
                    key.interpolation = 'LINEAR'
            curve.update()


def install(scene,shot,actors,cam,w,h,fps):
    plan = shot.get('track_continuity')
    if (not plan or len(actors)!=1 or cam.parent or cam.constraints or _locked(cam)
            or cam.data.type!='PERSP' or cam.get('octap_stage_installed')):
        return
    rig,_ = actors[0]
    if (_locked(rig) or rig.parent or str(rig.get('octap_previs_actor'))!=plan['actor']
            or not rig.animation_data or not rig.animation_data.action):
        return
    mode = plan['mode']
    split = mode=='split'
    frames = range(shot['first']+1,shot['end']+1)
    if mode not in ('split','stride','reacquire') or len(plan['center'])!=len(frames):
        return
    scene.frame_set(shot['stage_roles']['actors'][0]['first'])
    geo = ac._geometry(rig)
    _,deck = st._ground(scene,shot['id'])
    if not geo or deck is None:
        return
    body,mesh = geo
    if split and (mesh.data.users!=1 or 'split_leg' in mesh.data.attributes):
        return
    lean = mode=='reacquire'
    legs = plan.get('legs')
    cue = plan.get('reach')
    channels = ('spine',) if lean else ()
    if legs:
        channels += _SEGMENTS
    if cue:
        side = 'left_' if cue['side']==0 else 'right_'
        channels += (side+'upper_arm',side+'forearm')
    if any(len(_curves(rig,rig.pose.bones[k]))!=4 for k in channels):
        return
    # Only the generated, axis-aligned camera is calibrated here. Preserve
    # camera constraints, authored camera angles and customized actors.
    poses = []
    target = np.array([[1,0,0],[0,0,-1],[0,1,0]])
    for i,frame in enumerate(frames):
        scene.frame_set(frame)
        if (not np.allclose(np.array(cam.matrix_world)[:3,:3],target,atol=.003)
                or not np.allclose(np.array(rig.matrix_world)[:3,:3],np.eye(3),atol=.001)
                or abs(cam.data.shift_x)+abs(cam.data.shift_y)>.001):
            return
        rotations = {}
        if lean:
            dx,dy = plan['lean'][i]
            turn = Matrix.Rotation(max(-.25,min(.25,dx)),3,'Y')@Matrix.Rotation(max(-.2,min(.2,dy)),3,'X')
            rotations = {'spine':np.array(turn@_world(rig.pose.bones['spine']))}
        if legs:
            rotations.update(_rotations(rig,body,legs[i],split))
        if cue:
            rotations.update(_reach(rig,body,cue,i))
        poses.append((None,rotations))
    st._visible(rig,frames[0],frames[-1])
    start = max(0,plan['lost_from']-frames[0]-1) if lean and not legs else 0
    if not ac._bind(scene,rig,poses[start:],frames[start:],group='轨迹连续',move_root=False):
        return
    # Sample everything before writing, so the extrapolation of one added
    # key can never feed into the next measurement.
    baseline = []
    head_limit = []
    for frame in frames:
        scene.frame_set(frame)
        hip = st._hip(rig)
        anchor = st._head(rig) if split else hip
        low,high = _bounds(rig,body,_SEGMENTS)
        focal = st._pixel_focal(scene,cam,w)
        head = st._head(rig)
        head_limit.append(head.z+deck+.003-low-(head.y-cam.location.y)*h*.445/focal)
        baseline.append((hip,anchor,rig.delta_location.copy(),rig.matrix_world.translation.copy(),
                         low,high,focal,cam.location.copy()))
    depth = float(np.median([a.y-c.y for _,a,*_,c in baseline]))
    if split:
        tree,translate,scale = _lower_view(mesh)
    view = np.array(plan['background'])*[w,h]
    deltas,positions = [],[]
    for i,(hip,anchor,delta,origin,low,high,focal,location) in enumerate(baseline):
        # Keep the unmodified object-space offset for the second crop.
        delta = delta.copy()
        x,y = plan['center'][i]
        cam_pos = baseline[0][-1].copy()
        z = anchor.y-cam_pos.y
        if split:
            # Hold magnification while the detector alternates between a
            # head and a torso box. Leave room for the upper crop.
            delta.y += depth-z
            z = depth
            y = max(y,plan['seam']+.132*focal/z/h+.025)
        unit = focal/z
        cam_pos.x -= view[i,0]*depth*1.40/focal
        delta.x += cam_pos.x+(x-.5)*w/unit-anchor.x
        floor = deck+.003-low
        delta.z += floor
        cam_pos.z = anchor.z+floor+(y-.5)*h/unit
        deltas.append(delta)
        positions.append(cam_pos)
    # Suppress bobbing from changing weight-bearing foot without muting a
    # vertical camera pan supported by background observations.
    bg_z = view[:,1]*depth*1.40/baseline[0][6]
    camera_z = smooth(np.array([p.z for p in positions])-bg_z,fps*.117)+bg_z
    if lean:
        camera_z = np.maximum(camera_z,smooth(np.array(head_limit),fps*.063))
    for i,frame in enumerate(frames):
        position = positions[i]
        position.z = camera_z[i]
        delta = deltas[i]
        rig.delta_location = delta
        rig.keyframe_insert('delta_location',frame=frame,group='轨迹连续')
        cam.location = position
        cam.keyframe_insert('location',frame=frame)
        if split:
            hip,anchor,old,origin,low,high,focal,_ = baseline[i]
            x,y = plan['upper'][i]
            # Use the original limb lengths; a change in flexion must not
            # rescale the actor. The seam bounds both projected crops.
            unit = focal/depth
            ratio = (plan['seam']-.011)*h/(unit*.91)
            # Continue out of the top of the frame rather than showing
            # detached thighs. The measured vertical motion is still kept.
            y = min(-.024-(y-.12)*.17,plan['seam']-.024-(high-low)*ratio*unit/h)
            offset = origin+(delta-old)
            dst = Vector((position.x+(x-.5)*w/unit,position.y+depth,
                          position.z+(.5-y)*h/unit))
            src = Vector((hip.x,hip.y,high))
            translate.default_value = dst-offset-ratio*(src-origin)
            scale.default_value = (ratio,)*3
            translate.keyframe_insert('default_value',frame=frame)
            scale.keyframe_insert('default_value',frame=frame)
    _linear(cam,('location',),frames)
    _linear(rig,('delta_location',),frames)
    if split:
        _linear(tree,(),frames)
    return dict(changed=True,actor=plan['actor'],mode=mode,first=frames[0],last=frames[-1])

