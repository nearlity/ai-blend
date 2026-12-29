"""Seat the original block actor at measured low controls and preserve the pan."""
import math

import numpy as np

from .previs_string_instrument_scene import _legs,_yaw


def _pitch(a):
    c,s = math.cos(a),math.sin(a)
    return np.array([[1.,0.,0.],[0.,c,-s],[0.,s,c]])


def _elbow(start,end,pole,lengths,sign,low):
    # A two-link reach leaves a circle for the elbow. Project to the
    # observed pole, keeping enough room for the rectangular forearm.
    a,b = lengths
    axis = end-start
    d = np.linalg.norm(axis)
    axis = axis/d
    along = (d*d+a*a-b*b)/(2*d)
    center = start+axis*along
    radius = math.sqrt(max(0.,a*a-along*along))
    outside = sign*np.array([-axis[1],axis[0],0.])
    outside /= max(1.e-7,np.linalg.norm(outside))
    up = sign*np.cross(axis,outside)
    offset = pole-center
    angle = math.atan2(up@offset,max(.045,outside@offset))
    limit = math.asin(np.clip((low-center[2])/max(1.e-7,up[2]*radius),-1.,1.))
    angle = max(angle,limit)
    return center+radius*(math.cos(angle)*outside+math.sin(angle)*up)


def _arm(body,index,sample,orientation):
    from .previs_string_stage import _align,_unit
    from .previs_acro_support import _axes
    side = ('left_','right_')[index]
    sign = 1-2*index
    upper,lower = side+'upper_arm',side+'forearm'
    start = body.point(upper)
    a = body.rest[lower]-body.rest[upper]
    b = body.ends[lower]-body.rest[lower]
    lengths = np.linalg.norm(a),np.linalg.norm(b)
    vertices = body.skin[lower]
    cap = vertices[np.argsort(vertices[:,2])[:4]]-body.rest[lower]
    x,lift,release,ex,ey = sample
    # Three measured contact regions: lateral controls and the shared strip.
    # Changes remain continuous when a hand lifts between two of them.
    u = orientation*x
    side_control = np.clip(max((.01-u)/.12,(u-.32)/.13),0.,1.)
    reach = .655+.051*side_control+.205*np.clip(-body.basis[1,2]-.20,0.,.5)
    target = body.root+[np.clip(x,-.46,.46),-reach+.282*release,.09+lift]
    pole = (start+target)*.5+[.100*sign+.045*ex,.055+.075*release,np.clip(-.165-.13*ey,-.18,-.09)-.10*release]
    horizontal = np.array([1.,0.,0.])
    for _ in range(5):
        delta = target-start
        end = start+_unit(delta)*min(np.linalg.norm(delta),sum(lengths)-.004)
        mid = _elbow(start,end,pole,lengths,sign,body.root[2]+.122)
        arm = _align(np.eye(3),a,(mid-start)[None])[0]
        forearm = _axes(_unit(end-mid),horizontal)@_axes(_unit(b),horizontal).T
        bottom = (mid+cap@forearm.T)[:,2].min()
        target[2] += .82*(body.root[2]+.026+lift-bottom)
    body.parts.update({upper:arm,lower:forearm})


def _pose(body,origin,sample,sign):
    # Leg axes are fixed in the chair. Only the torso rotates about the
    # line of the hip joints, so a lost ankle cannot lift a knee.
    lean,yaw,nod,roll = sample[3:7]
    seat = _yaw(sign*.19)
    body.place(origin,seat)
    _legs(body,0)
    body.basis = seat@_pitch(.80*lean)
    for name in ('hips','spine','chest','upper_chest','neck'):
        body.parts[name] = body.basis
    c,s = math.cos(roll),math.sin(roll)
    body.parts['head'] = _yaw(yaw)@_pitch(nod)@np.array([[c,0.,s],[0.,1.,0.],[-s,0.,c]])
    for j,side in enumerate(('left_','right_')):
        # The reaching clavicle advances as the arm extends towards center.
        hand = sample[7+5*j:12+5*j]
        advance = .12+.29*np.clip(1.-abs(hand[0])/.4,0.,1.)
        body.parts[side+'shoulder'] = body.basis@_yaw((2*j-1)*advance)
        _arm(body,j,hand,sign)
    return body.result()


def _view(origin,plan,focal,w,h):
    from mathutils import Quaternion
    pitch = .49
    camera = []
    for x,y,zoom,*_ in plan['samples']:
        # Keep a fixed safety margin for the seated head and both targets.
        x = np.clip(x,.36*w,.64*w)
        y = np.clip(y,.49*h,.59*h)
        span = min(plan['span']*np.clip(zoom,.82,1.2),.25*h,.205*w)
        distance = focal*.388/span
        eye = origin+[0.,-distance*math.cos(pitch),distance*math.sin(pitch)]
        yaw = math.atan2(x-w*.5,focal)
        down = pitch+math.atan2(h*.5-y,focal)
        rotation = Quaternion((0.,0.,1.),yaw)@Quaternion((1.,0.,0.),math.pi*.5-down)
        camera.append([*eye,*rotation])
    return np.array(camera)


def _furniture(scene,shot,plan,origin,height):
    from .previs_stage_scene import _new_piece
    from .compat import solid_material
    sign = plan['sign']
    evidence = plan['evidence']
    dark = solid_material('操作台 · 深色',(.075,.092,.12,1.))
    surface = solid_material('操作台 · 台面',(.28,.155,.09,1.))
    dial = solid_material('操作台 · 圆面',(.62,.42,.205,1.))
    light = solid_material('操作台 · 按键',(.76,.735,.65,1.))
    def part(label,kind,x,y,z,width,length,height,mat=dark,rounded=False):
        return _new_piece(scene,shot,label,kind,origin+[sign*x,y,z],(width,length,height),mat,round_edge=rounded)
    part('座面','seat',0.,.03,-.148,.39,.31,.045,surface)
    part('座脚','seat_support',0.,.03,-(height+.1705)*.5,.073,.073,height-.1705)
    part('操作台','workspace_top',.035,-.762,-.087,1.18,.445,.048,surface)
    for x in (-.456,.526):
        part('操作台 · 支脚','workspace_leg',x,-.762,-(height+.111)*.5,.06,.31,height-.111)
    part('侧面控制器','workspace_control',-.20,-.748,-.02,.362,.358,.086,
         dial,evidence['round_rim']>.88)
    part('侧面操作区','workspace_control',.454,-.75,-.02,.225,.334,.086)
    part('前排控制器','workspace_control',.162,-.713,-.028,.35,.29,.070)
    n = int(np.clip(round(evidence['divisions']/2.),4,12)) if evidence['divisions']>7 else 1
    step = .344/n
    for j in range(n):
        part('控制键','workspace_key',-.01+(j+.5)*step,-.686,.015,step*.94,.20,.016,light)
    # A stable slanted edge across the lap belongs with the seated player.
    # It is independent of the two hands over the control surface.
    if evidence['rail_fraction']>.55 and abs(evidence['rail_slope'])<.48:
        slope = float(np.clip(evidence['rail_slope']*.55,-.18,.18))
        bar = part('膝前 · 横杆','lap_rail',.133,-.288,.073,.35,.036,.034,surface)
        bar.rotation_euler.y = sign*slope
        end = part('膝前 · 圆端','lap_rail',-.021,-.288,.073+.159*slope,.100,.115,.036,dark,True)
        end.rotation_euler.x = 1.17


def install(scene,shot,actors,cam,w,h,fps):
    from . import previs_stage_scene as stage,previs_acro_support as ac,previs_prop_scene as props
    from .previs_prop_posture import _curves
    plan = shot.get('seated_workspace')
    frames = range(shot['first']+1,shot['end']+1)
    if (not plan or len(actors)!=1 or len(frames)!=len(plan['samples']) or shot.get('held_props')
            or cam.get('octap_stage_installed') or cam.parent or cam.constraints
            or cam.data.type!='PERSP' or cam.rotation_mode!='QUATERNION'):
        return
    rig,row = actors[0]
    scene.frame_set(frames[0])
    geometry = ac._geometry(rig)
    if (row['actor']!=plan['actor'] or not geometry or not geometry[0].shoulder_fk
            or not rig.animation_data or not rig.animation_data.action
            or not np.allclose(np.array(rig.matrix_world)[:3,:3],np.eye(3),atol=.001)
            or any(b.constraints or len(_curves(rig,b))!=4 for b in rig.pose.bones
                   if b.name not in ('motion_root','left_palm','right_palm'))):
        return
    body = geometry[0]
    _,floor = stage._ground(scene,str(shot['id']))
    if floor is None:
        floor = stage._bottom(rig)
    focal = stage._pixel_focal(scene,cam,w)
    body.place(np.zeros(3),_yaw(plan['sign']*.19))
    _legs(body,0)
    height = -min(body.shapes[leg][:,2].min() for leg in ('left_shin','right_shin'))
    origin = np.array([*cam.matrix_world.translation[:2],floor+height])
    origin[1] += focal*.388*math.cos(.49)/min(plan['span'],.25*h,.205*w)
    poses = [_pose(body,origin,sample,plan['sign']) for sample in plan['samples']]
    if not ac._bind(scene,rig,poses,frames,group='坐姿操作'):
        return
    for curve in stage._curves(cam):
        if curve.data_path in ('location','rotation_quaternion','delta_location','delta_rotation_quaternion'):
            curve.keyframe_points.clear()
    cam.delta_location = (0.,0.,0.)
    cam.delta_rotation_quaternion = (1.,0.,0.,0.)
    keys = props._keys(cam,frames[0],_view(origin,plan,focal,w,h),.0005)
    _furniture(scene,shot,plan,origin,height)
    return dict(changed=True,shot=str(shot['id']),view='seated_workspace',actor=plan['actor'],
                keys=int(keys),review_frames=plan['review_frames'])
