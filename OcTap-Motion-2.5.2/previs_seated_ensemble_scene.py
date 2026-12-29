"""Project stationary seats and solve the existing editable body segments."""
import numpy as np

from . import previs_acro_support as ac, previs_stage_scene as stage
from . import previs_string_instrument_scene as play


def _seat(scene,cam,w,h,deck,player):
    eye = np.asarray(cam.matrix_world.translation)
    x,y = player['foot']
    floor_ray = np.asarray(stage._ray(scene,cam,x/w,y/h))
    if floor_ray[2]>=-.05:
        return
    depth = (deck-eye[2])/floor_ray[2]+.38
    if not 1.5<depth<16.:
        return
    x,y = player['shoulder']
    origin = eye+depth*np.asarray(stage._ray(scene,cam,x/w,y/h))
    origin[2] = deck+.54
    return origin


def _violin(collection,root):
    from .previs_prop_mesh import _Geometry,_material
    wood = _material('Violin','D48142')
    edge = _material('Rim','90533B')
    dark = _material('Wood','533634')
    body,neck = _Geometry(),_Geometry()
    half = [(.15,0.),(.14,.046),(.11,.081),(.073,.085),(.042,.068),(.026,.081),
            (.018,.066),(.0,.054),(-.029,.054),(-.05,.069),(-.057,.082),(-.067,.074),
            (-.109,.102),(-.154,.101),(-.188,.079),(-.211,.041),(-.218,0.)]
    outline = half+[(x,-y) for x,y in half[-2:0:-1]]
    front = [body.point((x,y,.023)) for x,y in outline]
    back = [body.point((x,y,-.023)) for x,y in outline]
    body.face(front,0,False)
    body.face(back[::-1],1,False)
    for i in range(len(front)):
        body.face((back[i-1],back[i],front[i],front[i-1]),1,False)
    for sign in (-1,1):
        path = [(.039,.042),(.032,.037),(-.022,.025),(-.030,.019)]
        body.sweep([(x,y*sign,.024) for x,y in path],.004,material=2)
    body.attach(collection,root,'提琴共鸣箱',wood,edge,dark)
    neck.sweep([(.048,0.,.031),(.34,0.,.031),(.37,0.,.027),(.39,0.,.02)],
               [.024,.017,.028,.017])
    neck.sweep([(-.142,0.,.039),(.06,0.,.043)],.005)
    neck.attach(collection,root,'提琴指板',dark)


def _instrument(collection,shot,player,root,basis):
    from mathutils import Matrix
    from .previs_prop_mesh import _root
    from .previs_string_stage import _pieces
    from .previs_scene import _visibility
    violin = player['instrument']=='violin'
    obj = _root(collection,'伴奏 · 小提琴' if violin else '伴奏 · 吉他')
    (_violin if violin else _pieces)(collection,obj)
    obj.location = root
    obj.rotation_mode = 'QUATERNION'
    obj.rotation_quaternion = Matrix(basis.tolist()).to_quaternion()
    parts = [obj,*obj.children]
    for item in parts:
        item['octap_previs_shot_id'] = str(shot['id'])
        item['octap_string_instrument'] = player['actor']
    _visibility(parts,shot['first']+1,shot['end']+1)


def _perform(scene,shot,player,origin,cast):
    from .compat import solid_material
    from .previs_prop_scene import _keys
    guitar = player['instrument']=='guitar'
    start = shot['first']+1
    bow = []
    for segment,lo,hi in player['runs']:
        rig,body = cast[segment]
        stage._visible(rig,start+lo,start+hi-1)
        poses = []
        for stroke in player['stroke'][lo:hi]:
            if guitar:
                sample = [0.,0.,0.,.14,-.22,.45,.18,.94,np.clip(stroke*2.,-.15,.15),0.,0.]
                pose,root,basis = play._play(body,origin,dict(sign=1,side=0,crossed=0,hole=-.2),
                                           sample,(.64,.85,-.95,.34))
            else:
                body.place(origin,play._yaw(.22))
                play._legs(body,0)
                root = origin+[.17,-.226,.415]
                basis = np.array([[1.,0.,0.],[0.,0.,-1.],[0.,1.,0.]])
                body.limb('left_',False,root+[.29,-.068,-.034],origin+[.36,-.09,.10])
                direction = np.array([.49,0.,.872])
                grip = root+[0.,-.061,0.]-direction*(.28+np.clip(stroke,-.20,.21))
                tip = body.limb('right_',False,grip,origin+[-.38,-.24,.16])
                bow.append([*(tip+.355*direction),.9674,0.,.253,0.])
                pose = body.result()
            poses.append(pose)
        if not ac._bind(scene,rig,poses,range(start+lo,start+hi),group='伴奏坐姿'):
            raise ValueError('无法写入伴奏动作')
    _instrument(rig.users_collection[0],shot,player,root,basis)
    if bow:
        wood = solid_material('琴弓 · 木',(.27,.13,.08,1.))
        rod = stage._new_piece(scene,shot,'琴弓','bow',bow[0][:3],(.018,.018,.735),wood)
        rod.rotation_mode = 'QUATERNION'
        _keys(rod,start,np.asarray(bow),.001)


def install(scene,shot,actors,cam,w,h,fps):
    from .previs_prop_posture import _curves
    plan = shot.get('seated_ensemble')
    if (not plan or cam.parent or cam.constraints or cam.data.type!='PERSP'
            or cam.get('octap_stage_installed') or shot.get('held_props')):
        return
    scene.frame_set(shot['first']+1)
    _,deck = stage._ground(scene,str(shot['id']))
    if deck is None:
        return
    cast = {}
    for rig,row in actors:
        pair = ac._geometry(rig)
        if (not pair or not rig.animation_data or not rig.animation_data.action
                or not np.allclose(np.array(rig.matrix_world)[:3,:3],np.eye(3),atol=.001)
                or any(b.constraints or len(_curves(rig,b))!=4 for b in rig.pose.bones
                       if b.name not in ('motion_root','left_palm','right_palm'))):
            return
        cast[row['segment']] = rig,pair[0]
    players = plan['players']
    identities = {row['segment']:row['actor'] for _,row in actors}
    if (identities.get(plan['lead'])!=plan['actor']
            or any(identities.get(k)!=p['actor'] for p in players for k,a,b in p['runs'])):
        return
    musicians = [player for player in players if player.get('instrument')]
    if musicians and (np.asarray(stage._ray(scene,cam,.5,.5))[1]<.92
                        or any(len(p['stroke'])!=shot['end']-shot['first'] for p in musicians)):
        return
    seats = [_seat(scene,cam,w,h,deck,player) for player in musicians]
    if any(v is None for v in seats):
        return
    for player in players:
        if not player.get('instrument'):
            for segment,lo,hi in player['runs']:
                if not any(end==hi for _,end in player['gaps']):
                    continue
                stage._visible(cast[segment][0],shot['first']+1+lo,shot['first']+hi)
    for player,origin in zip(musicians,seats):
        _perform(scene,shot,player,origin,cast)
    if seats:
        play._furniture(scene,shot,seats[0],dict(reaches=[]),seats[1:],deck)
        _dance(scene,shot,cam,w,h,deck,cast[plan['lead']],plan['dance'],fps)
    return dict(changed=True,actor=plan['actor'],shot=str(shot['id']),view='seated_ensemble',
                recovered=sum(b-a for p in players for a,b in p['gaps']))


def _limb(rig,body,side,leg,goal,bend,amount):
    from mathutils import Matrix
    upper,lower = ('thigh','shin') if leg else ('upper_arm','forearm')
    name = side+upper
    start = np.asarray(rig.matrix_world@rig.pose.bones[name].head)
    body.place(start-body.rest[name]+body.pivot,np.eye(3))
    body.limb(side,leg,goal,bend)
    result = {}
    for key in (name,side+lower):
        bone = rig.pose.bones[key]
        old = (rig.matrix_world@bone.matrix@bone.bone.matrix_local.inverted()).to_quaternion()
        dest = Matrix(body.parts[key].tolist()).to_quaternion()
        result[key] = np.array(old.slerp(dest,amount).to_matrix())
    return result


def _arm_clearance(rig,body,rotations):
    """A positive projected gap separates every vertex, including skewed caps."""
    vertices,axes = [],[]
    for side in ('left_','right_'):
        upper,lower = side+'upper_arm',side+'forearm'
        shoulder = np.asarray(rig.matrix_world@rig.pose.bones[upper].head)
        elbow = shoulder+rotations[upper]@(body.rest[lower]-body.rest[upper])
        block = elbow+(body.skin[lower]-body.rest[lower])@rotations[lower].T
        vertices.append(block)
        axes.append(np.linalg.svd(block-block.mean(0),full_matrices=False)[2])
    # A support plane of either block or a common edge normal can separate them.
    cross = np.cross(axes[0][:,None],axes[1][None,:]).reshape(-1,3)
    directions = np.vstack([*axes,cross])
    norms = np.linalg.norm(directions,axis=1)
    directions = directions[norms>.01]/norms[norms>.01,None]
    a,b = (v@directions.T for v in vertices)
    return max((a.min(0)-b.max(0)).max(),(b.min(0)-a.max(0)).max())


def _close_arms(rig,body,chest,target,amount):
    """Converge at the first safe separation of the two stock forearms."""
    def solve(offset):
        turns = {}
        for sign,side in ((1,'left_'),(-1,'right_')):
            goal = target+np.array([1.,0.,.8])*(offset*sign)
            bend = chest+[.36*sign,-.17,-.25+.11*sign]
            turns.update(_limb(rig,body,side,False,goal,bend,amount))
        return turns

    margin = .002
    lo = .03
    original = solve(lo)
    if not amount or _arm_clearance(rig,body,original)>=margin:
        return original
    hi = .115
    best = solve(hi)
    if _arm_clearance(rig,body,best)<margin:
        # Do not replace an entire gesture with a partially solved contact.
        return
    for _ in range(9):
        mid = .5*(lo+hi)
        attempt = solve(mid)
        if _arm_clearance(rig,body,attempt)>=margin:
            hi,best = mid,attempt
        else:
            lo = mid
    return best


def _dance(scene,shot,cam,w,h,deck,cast,plan,fps):
    """Preserve the lead's root and torso. Only correct observed contact windows."""
    rig,body = cast
    sides = ['left_','right_']
    start = shot['first']+1
    for step in plan['steps']:
        values = step['values']
        frames = range(start+step['first'],start+step['first']+len(values))
        poses = []
        for i,(frame,(x,height,knee,support)) in enumerate(zip(frames,values)):
            scene.frame_set(frame)
            eye = np.asarray(cam.matrix_world.translation)
            amount = min(1.,i*.5,(len(values)-i-1)*.5)
            rotations = {}
            for k,side in enumerate(sides):
                hip = np.asarray(rig.matrix_world@rig.pose.bones[side+'thigh'].head)
                raised = k==step['side']
                px = x if raised else support
                ray = np.asarray(stage._ray(scene,cam,px/w,.5))
                goal = eye+ray*((hip[1]-eye[1])/ray[1])
                goal[2] = deck+.012+(min(.5,height*1.78) if raised else 0.)
                bend = hip+[0.,-.16,-.4]
                if raised:
                    pole = np.asarray(stage._ray(scene,cam,knee/w,.5))
                    bend[0] = eye[0]+pole[0]*(hip[1]-eye[1])/pole[1]
                rotations.update(_limb(rig,body,side,True,goal,bend,amount))
            poses.append((None,rotations))
        ac._bind(scene,rig,poses,frames,move_root=False)
    for clap in plan['claps']:
        a,b = start+clap['first'],start+clap['end']
        pad = max(2,round(.12*fps))
        frames = range(max(start,a-pad),min(shot['end']+1,b+pad))
        poses = []
        for frame in frames:
            scene.frame_set(frame)
            eye = np.asarray(cam.matrix_world.translation)
            chest = np.asarray(rig.matrix_world@rig.pose.bones['upper_chest'].head)
            x,y = clap['xy']
            ray = np.asarray(stage._ray(scene,cam,x/w,y/h))
            target = eye+ray*((chest[1]-.32-eye[1])/ray[1])
            amount = min(1.,(frame-a+pad)/pad,(b+pad-frame-1)/pad)
            rotations = _close_arms(rig,body,chest,target,amount)
            if rotations is None:
                break
            poses.append((None,rotations))
        else:
            ac._bind(scene,rig,poses,frames,move_root=False)
