"""Bind a measured seated performance to fresh stock FK blocks."""
import math
import numpy as np


def _yaw(a):
    c,s = math.cos(a), math.sin(a)
    return np.array([[c,-s,0.],[s,c,0.],[0.,0.,1.]])


def _legs(body,crossed):
    """Use measured block lengths, with the ankle in front of the low thigh."""
    for sign,side in ((1,'left_'),(-1,'right_')):
        thigh,shin = side+'thigh',side+'shin'
        hip = body.point(thigh)
        if sign==crossed:
            upper,lower = (sign*.32,-1.,.11),(-sign*.90,-.15,-.76)
        else:
            upper = (-sign*.21 if crossed else sign*.16,-1.,-.23)
            lower = (0.,.10,-1.)
        knee = body.segment(thigh,hip+body.basis@upper,hip,body.rest[shin],body.basis[:,0])
        body.segment(shin,knee+body.basis@lower,knee,body.ends[shin],body.basis[:,0])


def _arm(body,side,goal,bend,root,basis,fretting,sign,reach,extended):
    """Keep the real FK cap on the underside of the neck or the soundboard.

    A forearm block extends beyond the wrist joint. Solve against the four
    vertices of that end rather than letting a synthetic hand touch the prop.
    """
    from .previs_string_stage import _align,_unit
    upper,lower = side+'upper_arm',side+'forearm'
    start = body.point(upper)
    a = body.rest[lower]-body.rest[upper]
    b = body.ends[lower]-body.rest[lower]
    cap = body.skin[lower][np.argsort(body.skin[lower][:,2])[:4]]-body.rest[lower]
    _,up,face = basis.T
    if not fretting:
        # Preserve the observed elbow height. The other end of the forearm
        # lies on a line across the board, with the stroke giving its height.
        bend[2] = body.root[2]+np.clip(bend[2]-body.root[2]+.065,.337,.376)
        x = np.clip(abs(bend[0]-start[0]),.23,.274)
        d = np.sqrt(max(.001,a@a-x*x-(bend[2]-start[2])**2))
        mid = np.array([start[0]-sign*x,start[1]-d,bend[2]])
        axis = basis[:,0]
        for _ in range(4):
            other = goal-mid
            gap2 = b@b-other@other+(other@axis)**2
            pos = goal+axis*(np.sqrt(max(.0001,gap2))-other@axis)
            forearm = _align(np.eye(3),b,(pos-mid)[None])[0]
            local = (mid+cap@forearm.T-root)@basis
            # The neck rises slightly above the soundboard at its joint.
            margin = np.clip((local[:,0].max()-.075)/.02,0.,1.)
            margin *= np.clip((.111-abs(local[:,1].mean()))/.05,0.,1.)
            goal = goal+face*(.037+.007*margin-local[:,2].min())
        goal = pos+(extended-pos)*reach+face*.068*math.sin(math.pi*reach)
        bend = mid.copy()
        bend[1] -= .035*reach
        bend[2] -= .06*reach
    for _ in range(8):
        direction = _unit(goal-start)
        dist = np.clip(np.linalg.norm(goal-start),abs(np.linalg.norm(a)-np.linalg.norm(b))+.001,
                       np.linalg.norm(a)+np.linalg.norm(b)-.001)
        along = (a@a-b@b+dist*dist)/(2.*dist)
        pole = bend-start
        pole = _unit(pole-direction*(direction@pole))
        mid = start+along*direction+pole*np.sqrt(max(0.,a@a-along*along))
        arm = _align(np.eye(3),a,(mid-start)[None])[0]
        forearm = _align(np.eye(3),b,(start+dist*direction-mid)[None])[0]
        vertices = mid+cap@forearm.T
        local = (vertices-root)@basis
        if not fretting:
            if reach<.80:
                break
            goal[2] += (reach-.80)*5.*(body.root[2]+.073-vertices[:,2].min())
            continue
        # Keep the fretting block tangent to the front lower neck edge.
        high = (sign*local[:,1]).argmax()
        goal = goal+up*sign*(-.0245-sign*local[high,1])*.8+face*(.0435-local[high,2])*.8
    return {upper:arm,lower:forearm}


def _play(body,origin,plan,sample,observed):
    _,_,_,turn,nod,height,angle,distance,stroke,reach,outward = sample
    sign = plan['sign']
    body.place(origin,_yaw(sign*.15))
    _legs(body,plan['crossed'])
    body.parts['right_shoulder' if sign>0 else 'left_shoulder'] = _yaw(sign*.87)
    ct,st = math.cos(.32),math.sin(.32)*sign
    body.parts['left_shoulder' if sign>0 else 'right_shoulder'] = np.array([[ct,0.,st],[0.,1.,0.],[-st,0.,ct]])@_yaw(-sign*.09)
    # The two visible ear positions determine the player's glance, independent
    # of the grip. A dipping nose pitches the head towards the hands.
    pitch = float(np.clip((nod+.32)*2.,-.18,.40))
    c,s = math.cos(pitch),math.sin(pitch)
    body.parts['head'] = _yaw(np.clip(1.8*turn,-.86,.86))@np.array([[1,0,0],[0,c,-s],[0,s,c]])
    c,s = math.cos(angle),math.sin(angle)
    axis = np.array([sign*c,0.,s])
    up = np.array([-s,0.,sign*c])
    face = np.array([0.,-1.,0.])
    a = -.18
    roll = np.array([[1.,0.,0.],[0.,math.cos(a),-math.sin(a)],[0.,math.sin(a),math.cos(a)]])
    basis = _yaw(-sign*.32)@roll@np.column_stack((axis,up,face))
    axis,up,face = basis.T
    root = origin+np.array([sign*plan['hole']*.247,-.212,.241+(.45-height)*.19])
    grip = root+axis*np.clip(.282*distance,.18,.34)-sign*.04*up+.075*face
    pick = root+axis*(.046-.04*max(0.,outward))-sign*.49*stroke*up+.100*face
    extended = origin+[-sign*(.415+.29*max(0.,outward)),-.538,.124]
    shoulder_width = np.linalg.norm(body.rest['left_upper_arm']-body.rest['right_upper_arm'])
    side_x,side_y,pick_x,pick_y = observed
    for k,side in enumerate(('left_','right_')):
        if k==plan['side']:
            goal = grip
            elbow = origin+[sign*shoulder_width*np.clip(side_x+.14,.62,.88),-.09,.38-shoulder_width*np.clip(side_y,.72,1.)]
        else:
            goal = pick
            elbow = origin+[sign*shoulder_width*pick_x,-.23,.42-shoulder_width*pick_y]
        body.parts.update(_arm(body,side,goal,elbow,root,basis,k==plan['side'],sign,reach,extended))
    return body.result(),root,basis


def _view(plan,origin,eye,focal,w,h):
    """Pan and tilt about a stationary seat using observed shoulder bearings."""
    from mathutils import Quaternion
    diff = origin+np.array([0.,0.,.42])-eye
    bearing = math.atan2(diff[0],diff[1])
    elevation = math.atan2(diff[2],np.linalg.norm(diff[:2]))
    values = []
    for x,y,*_ in plan['anchors']:
        yaw = math.atan2(x-w*.5,focal)-bearing
        pitch = elevation-math.atan2(h*.5-max(y+.02*h,.23*h),focal)
        q = Quaternion((0,0,1),yaw)@Quaternion((1,0,0),math.pi*.5+pitch)
        values.append([*eye,*q])
    return np.array(values)


def _audience(scene,shot,rig,body,row,guest,cam,w,h,focal,deck,frames):
    from . import previs_acro_support as ac, previs_stage_scene as stage
    scene.frame_set(frames[guest['sample']])
    x,y = guest['face']
    ray = np.asarray(stage._ray(scene,cam,x/w,y/h))
    distance = min(focal*.42/guest['span'],8.)
    origin = np.asarray(cam.matrix_world.translation)+ray*distance
    origin[2] = deck+.535
    player_side = 1 if x<w*.5 else -1
    body.place(origin,_yaw(player_side*1.1))
    _legs(body,0)
    for sign,side in ((1,'left_'),(-1,'right_')):
        body.limb(side,False,origin+body.basis@[sign*.12,-.32,.04],
                  origin+body.basis@[sign*.26,-.02,.16])
    # Constant seat with known off-axis position. Do not invent a new entrance
    # at the first detector box when the pan has already exposed the chair.
    stage._visible(rig,frames[0],frames[-1])
    stage._tone(rig,row)
    if ac._bind(scene,rig,[body.result()]*len(frames),frames,group='背景坐姿'):
        return origin


def _furniture(scene,shot,origin,plan,guests,deck):
    from . import previs_stage_scene as stage
    from .compat import solid_material
    timber = solid_material('演奏 · 木面',(.31,.205,.141,1.))
    dark = solid_material('演奏 · 支架',(.07,.085,.105,1.))
    def part(name,kind,center,size,mat=dark,round_edge=False):
        return stage._new_piece(scene,shot,name,kind,center,size,mat,round_edge=round_edge)
    for p in (origin,*guests):
        height = p[2]-deck-.185
        part('座面','seat',p+[0.,0.,-.158],(.355,.34,.055),timber,True)
        part('座脚','seat_support',p+[0.,0.,-.185-height/2],(.075,.075,height),dark,True)
    if not plan['reaches']:
        return
    sign = plan['sign']
    top = origin+[-.81*sign,-.55,.046]
    part('桌边','table',top,(.91,.47,.047),timber)
    leg = top[2]-deck-.024
    part('桌脚','table_leg',top+[0.,0.,-.024-leg/2],(.09,.09,leg))
    if plan['laptop']:
        part('笔记本电脑 · 底座','laptop',top+[0.,0.,.035],(.32,.215,.022))
        lid = part('笔记本电脑 · 屏幕','laptop',top+[-sign*.177,0.,.148],(.018,.225,.215))
        lid.rotation_euler.y = -sign*.22


def install(scene,shot,actors,cam,w,h,fps):
    from mathutils import Matrix
    from . import previs_acro_support as ac, previs_stage_scene as stage
    from . import previs_string_stage as strings, previs_prop_scene as props
    from .previs_prop_mesh import _root
    from .previs_prop_posture import _curves
    plan = shot['string_instrument']
    frames = range(shot['first']+1,shot['end']+1)
    if (len(frames)!=len(plan['anchors']) or len(frames)!=len(plan.get('elbows',()))
            or len(actors)!=1+len(plan['guests'])
            or shot.get('held_props') or cam.parent or cam.constraints or cam.data.type!='PERSP'
            or cam.get('octap_stage_installed') or cam.rotation_mode!='QUATERNION'):
        return
    scene.frame_set(frames[0])
    geometry = {}
    for rig,row in actors:
        pair = ac._geometry(rig)
        if not pair or not rig.animation_data or not rig.animation_data.action:
            return
        body = pair[0]
        if (not np.allclose(np.array(rig.matrix_world)[:3,:3],np.eye(3),atol=.001)
                or any(b.constraints or len(_curves(rig,b))!=4 for b in rig.pose.bones
                       if b.name not in ('motion_root','left_palm','right_palm'))
                or any(len(body.skin[k])!=8 for k in ('left_upper_arm','right_upper_arm',
                                                     'left_forearm','right_forearm'))):
            return
        geometry[row['segment']] = rig,body,row
    if plan['segment'] not in geometry or any(g['segment'] not in geometry for g in plan['guests']):
        return
    rig,body,row = geometry[plan['segment']]
    if row['actor']!=plan['actor'] or rig.hide_render:
        return
    _,deck = stage._ground(scene,str(shot['id']))
    if deck is None:
        deck = stage._bottom(rig)
    focal = stage._pixel_focal(scene,cam,w)
    eye = np.array([*cam.matrix_world.translation[:2],deck+.64])
    depth = focal*.50/plan['span']
    origin = eye+[(plan['anchors'][0][0]-.5*w)*depth/focal,depth,-.105]
    view = _view(plan,origin,eye,focal,w,h)
    poses,values = [],[]
    for sample,poles in zip(plan['anchors'],plan['elbows']):
        pose,root,basis = _play(body,origin,plan,sample,poles)
        poses.append(pose)
        values.append([*root,*Matrix(basis.tolist()).to_quaternion()])
    if not ac._bind(scene,rig,poses,frames,group='演奏坐姿'):
        return
    # Keep the generated lens, replace only this shot's framing keys.
    for curve in stage._curves(cam):
        if curve.data_path in ('location','rotation_quaternion','delta_location','delta_rotation_quaternion'):
            curve.keyframe_points.clear()
    cam.delta_location = (0.,0.,0.)
    cam.delta_rotation_quaternion = (1.,0.,0.,0.)
    props._keys(cam,frames[0],view,.0005)
    collection = rig.users_collection[0]
    guitar = _root(collection,'演奏 · 吉他')
    strings._pieces(collection,guitar)
    keys = props._keys(guitar,frames[0],np.asarray(values),.0006)
    for obj in (guitar,*guitar.children):
        obj['octap_previs_shot_id'] = str(shot['id'])
        obj['octap_string_instrument'] = plan['actor']
        props._show(obj,frames[0],[True]*len(frames))
    guests = []
    for g in plan['guests']:
        position = _audience(scene,shot,*geometry[g['segment']],g,cam,w,h,focal,deck,frames)
        if position is not None:
            guests.append(position)
    _furniture(scene,shot,origin,plan,guests,deck)
    return dict(changed=True,shot=str(shot['id']),view='seated_strings',actor=plan['actor'],
                reaches=plan['reaches'],crossed=plan['crossed'],guests=len(guests),keys=int(keys))
