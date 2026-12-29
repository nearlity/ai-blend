"""Reconstruct the measured views in 3D with editable block rigs and line spans."""
import math
import numpy as np

from . import previs_acro_support as ac
from . import previs_stage_scene as stage

from .previs_vertical_view import _basis


def _linear(obj):
    from .previs_tabletop_scene import _linear as finish
    finish(obj)


def _rig(scene,shot):
    import bpy
    from . import previs_characters
    from .previs_scene import _visibility
    names=[str(o.get('octap_previs_actor','')) for o in scene.objects]
    ident=1+max((int(t) for t in names if t.isdecimal()),default=0)
    made=previs_characters.create(bpy.context,'BLOCK','BASE_1',ident,preset='REFERENCE')
    rig=made['armature']
    for obj in made['objects']:
        obj['octap_previs_shot_id']=str(shot['id'])
    rig['octap_previs_actor']=rig['octap_previs_identity']=str(ident)
    rig['octap_vertical_support']=True
    _visibility(made['objects'],shot['first']+1,shot['end']+1)
    return rig


def _unit_key(q,previous):
    q.normalize()
    if previous and q.dot(previous[-1])<0.:
        q.negate()
    return q


def _moves(target,frames,poses):
    from mathutils import Matrix
    target.rotation_mode='QUATERNION'
    q=[]
    for p,r in poses:
        rot=Matrix(r.tolist()).to_quaternion()
        q.append(_unit_key(rot,q))
    for i in stage._simple_keys([[i,*p,*r] for i,((p,_),r) in enumerate(zip(poses,q))],.002):
        target.location=poses[i][0]
        target.rotation_quaternion=q[i]
        target.keyframe_insert('location',frame=frames[i])
        target.keyframe_insert('rotation_quaternion',frame=frames[i])
    _linear(target)


def _write(rig,body,poses,frames):
    from mathutils import Matrix, Quaternion
    # Work on the generated FK copy only. Keep its original motion for rollback.
    if rig.animation_data and rig.animation_data.action:
        rig['octap_vertical_previous']=rig.animation_data.action
        rig.animation_data.action=rig.animation_data.action.copy()
    for c in stage._curves(rig):
        if c.data_path not in ('hide_render','hide_viewport'):
            c.keyframe_points.clear()
    rig.delta_location=(0.,0.,0.)
    rig.delta_rotation_quaternion=Quaternion()
    rig.rotation_mode='QUATERNION'
    rig.rotation_quaternion=Quaternion()
    for b in rig.pose.bones:
        b.matrix_basis=Matrix.Identity(4)
    for name in poses[0][1]:
        b=rig.pose.bones[name]
        b.rotation_mode='QUATERNION'
        R=b.bone.matrix_local.to_3x3()
        seq=[]
        for _,parts in poses:
            base=parts.get(b.parent.name if b.parent else '',np.eye(3))
            q=(R.transposed()@Matrix((base.T@parts[name]).tolist())@R).to_quaternion()
            seq.append(_unit_key(q,seq))
        for i in stage._simple_keys([[i,*q] for i,q in enumerate(seq)],.002):
            b.rotation_quaternion=seq[i]
            b.keyframe_insert('rotation_quaternion',frame=frames[i],group=name)
    for i in stage._simple_keys([[i,*p] for i,(p,_) in enumerate(poses)],.002):
        rig.location=poses[i][0]-body.rest['hips']
        rig.keyframe_insert('location',frame=frames[i])
    _linear(rig)
    stage._visible(rig,frames[0],frames[-1])


def _standing(body,point,basis):
    z=min(body.skin[k+'_shin'][:,2].min() for k in ('left','right'))
    root=point+basis@np.array([0.,0.,body.pivot[2]-z+.001])
    body.place(root,basis)
    for s in ('left_','right_'):
        body.parts[s+'thigh']=body.parts[s+'shin']=basis
    return root


def _cord(obj,starts,ends,frames):
    from mathutils import Vector
    trans=[]
    for a,b in zip(starts,ends):
        q=Vector(b-a).to_track_quat('Z','Y')
        trans.append(((a+b)*.5,np.array(q.to_matrix())))
    _moves(obj,frames,trans)
    size=[np.linalg.norm(b-a) for a,b in zip(starts,ends)]
    for i in stage._simple_keys([[i,v]for i,v in enumerate(size)],.001):
        obj.scale.z=max(.0001,size[i])
        obj.keyframe_insert('scale',index=2,frame=frames[i])
    _linear(obj)


def _tower(scene,shot,plan,frames,cam,aspect,piece):
    # Width and height are in units of image height. Infer distance from the
    # apparent scale of the small people at the ledge, not the full image.
    l,r,t,a,b,y,lo,hi=plan['facade']
    f=1.56
    pitch=float(np.clip(math.atan((hi-lo-r+l)*f/(r-l)/(.6*(1.-t))),.46,.96))
    axis=_basis(0.,-pitch,0.)
    height=float(np.clip((b-a)*.29,.027,.062))
    dist=1.77*f*math.cos(pitch)/height
    scale=dist/f
    width=max(2.65,(b-a)*scale)
    ledge=(a+b)*.5
    eye=axis@np.array([(aspect*.5-ledge)*scale,(y-.5)*scale,dist])
    radius=.51*(r-l)*scale
    rise=(y-t)*scale/max(.38,math.cos(pitch))
    shaft=(.31,.35,.38)
    piece('天幕',(0.,60.,0.),(360.,1.,620.),(.60,.70,.79))
    piece('塔身',(0.,radius+.15,-45.),(2*radius,2*radius,90.+rise*1.5),shaft,True)
    piece('塔沿',(0.,radius+.15,.80*rise),(2.04*radius,2.04*radius,.13*rise),(.56,.59,.60),True)
    piece('平台支墩',(0.,1.2,-49.),(width,2.4,97.8),(.42,.46,.48))
    platform=piece('高台',(0.,.02,-.09),(width,1.3,.18),(.74,.74,.72))
    platform['octap_stage_support_surface']='platform'
    for angle in np.arange(-1.21,1.25,.30):
        x=radius*math.sin(angle)
        v=radius+.15-radius*math.cos(angle)
        if abs(x)>width*.5:
            part=piece('塔肋',(x,v,-49.7),(.078*radius,.13*radius,99.),(.37,.42,.45))
            part.rotation_euler.z=angle
        part=piece('塔窗',(x,v,rise*.53),(.067*radius,.055*radius,rise*.22),(.09,.12,.14))
        part.rotation_euler.z=angle
    objects=[]
    for u in plan['people']:
        rig=_rig(scene,shot)
        body,_=ac._geometry(rig)
        root=_standing(body,np.array([(u-ledge)*scale,-.17,0.]),np.eye(3))
        for s,sign in (('left_',1),('right_',-1)):
            hand=_reach(body,s,root+[.20*sign,-.27,.11])
            if sign<0:
                piece('垂索',(hand[0],-.73,hand[2]-40.),(.061,.061,80.),(.85,.58,.12),True)
        _write(rig,body,[body.result()],[frames[0]])
        stage._visible(rig,frames[0],frames[-1])
        objects.append(str(rig['octap_previs_actor']))
    _moves(cam,[frames[0]],[(eye,axis)])
    return f,objects


def _frame(along,pole):
    """Right-handed frame with a measured hinge plane, including the upper-arm roll."""
    axis=ac._unit(along)
    witness=np.asarray(pole)-axis*float(axis@pole)
    if np.linalg.norm(witness)<1.e-7:
        witness=np.eye(3)[np.argmin(abs(axis))]
    normal=ac._unit(np.cross(axis,witness))
    return np.column_stack((axis,np.cross(normal,axis),normal))


def _reach(body,side,target):
    """Solve the elbow, not just endpoint swing. Use the mesh's actual grip cap."""
    upper,lower=side+'upper_arm',side+'forearm'
    start=body.point(upper)
    a=body.rest[lower]-body.rest[upper]
    b=body.ends[lower]-body.rest[lower]
    l1,l2=np.linalg.norm(a),np.linalg.norm(b)
    side_sign=1. if side=='left_' else -1.
    axis=ac._unit(target-start)
    if not axis.any():
        axis=-body.basis[:,1]
    span=np.clip(np.linalg.norm(target-start),.47*(l1+l2),.990*(l1+l2))
    forward=-body.basis[:,1]
    outside=body.basis[:,0]*side_sign
    up=body.basis[:,2]
    # With the palm raised the elbow hangs below the wrist. With the palm
    # low the elbow travels back and out, away from the chest.
    pole=.61*outside-.68*forward-.81*up
    outward=_frame(axis,pole)[:,1]
    along=(l1*l1-l2*l2+span*span)/(2*span)
    elbow=start+axis*along+math.sqrt(max(0.,l1*l1-along*along))*outward
    end=start+span*axis
    rest_forward=np.array([0.,-1.,0.])
    rot=_frame(elbow-start,end-elbow)@_frame(a,rest_forward).T
    fore=_frame(end-elbow,start-elbow)@_frame(b,rest_forward).T
    for name,R,position in ((upper,rot,start),(lower,fore,elbow)):
        body.parts[name]=R
        body.shapes[name]=(body.skin[name]-body.rest[name])@R.T+position
    return end


def _observer(body,hand,left,weight,turn):
    # An operator turns towards the rope while remaining on the platform.
    # Both soles stay fixed in the world. The camera does not carry the body.
    yaw=math.pi-.27+.89*turn
    x,y=math.cos(yaw),math.sin(yaw)
    basis=np.array([[x,-y,0.],[y,x,0.],[0.,0.,1.]])
    # Counterbalance the sideways pull of the rope at the spine.
    lean=turn*.44
    co,si=math.cos(lean),math.sin(lean)
    basis=np.array([[1.,0.,0.],[0.,co,-si],[0.,si,co]])@basis
    fixed=np.diag([-1.,-1.,1.])
    root=_standing(body,np.array([-.218,-.972,0.]),fixed)
    old=body.root
    body.root=old+(fixed-basis)@(body.rest['spine']-body.pivot)
    for k in ('spine','chest','upper_chest','neck','head','left_shoulder','right_shoulder'):
        body.parts[k]=basis
    body.basis=basis
    grip=[]
    for s,sign,target,gain in (('left_',1.,left,weight[0]),('right_',-1.,hand,weight[1])):
        local=basis.T@(target-root)
        local[0]=sign*max(sign*local[0],.216)
        local[1]=min(local[1],-.205)
        idle=np.array([sign*.265,-.215,-.081])
        grip.append(_reach(body,s,root+basis@(idle+gain*(local-idle))))
    body.root=old
    body.basis=fixed
    return grip


def _entry(shot,plan):
    """A wipe moves the visible crop; that is not a dolly through the operator."""
    path,wrist,contact=plan['path'],plan['wrist'],plan['contact']
    if not shot or not contact:
        return path,wrist,contact
    first=shot['first']+1
    stop=max((edge['last']-first+1 for edge in shot.get('transition_edges',())
              if edge.get('kind')=='wipe' and edge['first']==first),default=0)
    if not 0<stop<len(path) or not contact[0]<stop<=contact[1]:
        return path,wrist,contact
    cam=np.array(path,dtype=float)
    hand=np.array(wrist,dtype=float)
    # A large simultaneous shift in depth and projected pelvis towards an
    # image edge, with a similar wrist trajectory, indicates a cropped fit.
    delta=cam[0]-cam[stop]
    if (abs(delta[3])<.22*cam[stop,3] or abs(delta[5])<.22 or
            np.sign(delta[5])*(hand[0,1]-hand[stop,1])<.1):
        return path,wrist,contact
    # Retain the measured changes within the same shot, bounding each
    # degree of freedom separately, with a smooth approach to the clean fit.
    for seq,bound in ((cam,[.045,.055,.22,.07*cam[stop,3],.065,.055]),
                      (hand,[.14,.072])):
        off=seq[:stop]-seq[stop]
        seq[:stop]=seq[stop]+off/np.sqrt(1.+np.square(off/bound))
    return cam,hand,(0,contact[1])


def _ledge(scene,shot,plan,frames,cam,aspect,piece,rig,operator,fps):
    geom=ac._geometry(rig)[0]
    other=ac._geometry(operator)[0] if operator else None
    f=plan['focal']
    path=[]
    wrists=[]
    assist=[]
    poses=[]
    second=[]
    anchor=[]
    rope=plan['rope']
    facing=np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
    def fade(i,start,end,ease=.34):
        q=float(np.clip(1.+min(i-start,end-i)/max(ease*fps,1.),0.,1.))
        return q*q*(3.-2.*q)
    samples,uv,contact=_entry(shot,plan)
    for i,(yaw,pitch,roll,d,u,y) in enumerate(samples):
        axis=_basis(yaw,pitch,roll)
        root=_standing(geom,np.zeros(3),facing)
        eye=root+axis@np.array([(aspect*.5-u)/f,(y-.5)/f,1.])*d
        path.append((eye,axis))
        def point(x,y,depth):
            return eye+axis@np.array([(x-aspect*.5)/f,(.5-y)/f,-1.])*depth
        hold=fade(i,*contact) if contact else 0.
        depth=max(.44,d-.22)
        # Closest common range along the wrist ray during a measured handoff.
        depth+=hold*(min(.558,depth)-depth)
        target=point(*uv[i],depth)
        target[0]=max(.238,target[0])
        target[1]=min(-.21,target[1])
        grip=_reach(geom,'right_',target)
        _reach(geom,'left_',root+[.265,.21,.102])
        wrists.append(grip)
        anchor.append(root+[-.195,-.085,.05])
        poses.append(geom.result())
        if not other:
            continue
        pull=fade(i,*plan['pull']) if plan['pull'] else 0.
        if rope:
            x1,y1,x2,y2=rope['line'][i]
            guide=fade(i,rope['start'],rope['end'],.56)
        else:
            x1=y1=x2=y2=guide=0.
        left=point(max(.11,x1),y1,.38)
        right=point(x2,y2,.41) if pull>hold else grip+np.array([.081,-.075,.025])
        turn=guide*np.clip((eye[0]*-.93)+.18,0.,.73)
        if pull:
            # The rope runs in the foreground, ahead of both bodies.
            right[1]=min(right[1],-.615)
        weights=(guide,max(pull,hold))
        pair=_observer(other,right,left,weights,turn)
        if hold:
            # End caps, not wrist pivots, define a touch. Bracket the
            # contact on the current normal for the real two meshes.
            from .previs_pair_space_scene import _box,_outer_gap
            rib=geom.shapes['right_forearm']
            axis1=_box(rib)[1]
            def clearance():
                sleeve=other.shapes['right_forearm']
                return _outer_gap(rib,axis1,sleeve,_box(sleeve)[1])
            if clearance()>.004:
                lo,hi=0.,1.
                for _ in range(7):
                    mid=(lo+hi)*.5
                    _observer(other,grip+(right-grip)*mid,left,weights,turn)
                    if clearance()>.003:
                        hi=mid
                    else:
                        lo=mid
                pair=_observer(other,grip+(right-grip)*hi,left,weights,turn)
        assist.append(pair)
        second.append(other.result())
    _moves(cam,frames,path)
    _write(rig,geom,poses,frames)
    if other:
        _write(operator,other,second,frames)
    wall=min(-.68,min(eye[0] for eye,_ in path)-.24)
    piece('塔墙',(wall-.3,0.,-18.),(.6,26.,52.),(.34,.37,.39))
    platform=piece('高台',((.26+wall)*.5,0.,-.055),(.26-wall,2.75,.11),(.36,.38,.4))
    platform['octap_stage_support_surface']='platform'
    piece('平台边缘',(.262,0.,-.041),(.048,2.79,.082),(.78,.8,.83))
    piece('平台支墩',(wall*.44,0.,-20.5),(.8,2.31,40.78),(.36,.38,.4))
    piece('地面',(0.,0.,-34.25),(310.,310.,.4),(.32,.4,.33))
    piece('远景',(0.,105.,0.),(280.,1.,220.),(.62,.68,.72))
    for i in range(-3,4):
        piece('道路',(10.*i,0.,-34.02),(1.1,130.,.02),(.54,.57,.59))
    tether=piece('保护绳',(0.,0.,0.),(.012,.012,1.),(.10,.12,.13),True)
    _cord(tether,wrists,[np.array([.29,-.49,-1.75])]*len(frames),frames)
    if rope and other:
        from .previs_scene import _visibility
        lead=[g[0] for g in assist]
        end=[g[1] if plan['pull'] and plan['pull'][0]<=i<=plan['pull'][1]
             else np.array([.28,-.31,0.]) for i,g in enumerate(assist)]
        for start,stop in ((anchor,lead),(lead,end)):
            link=piece('工作绳',(0.,0.,0.),(.012,.012,1.),(.94,.69,.066),True)
            _cord(link,start,stop,frames)
            for c in stage._curves(link):
                if c.data_path in ('hide_render','hide_viewport'):
                    c.keyframe_points.clear()
            _visibility([link],frames[rope['start']],frames[rope['end']]+1)
    return f,[str(r['octap_previs_actor']) for r in (rig,operator) if r]


def install(scene,shot,actors,cam,w,h,fps):
    from mathutils import Quaternion
    from .compat import solid_material
    from .previs_prop_scene import _locked
    from .previs_court_stage import _independent
    plan=shot.get('vertical_view') or {}
    kind=plan.get('kind')
    frames=range(shot['first']+1,shot['end']+1)
    if not frames or kind not in ('ledge','tower'):
        return
    scene.frame_set(frames[0])
    sid=str(shot['id'])
    floor,_=stage._ground(scene,sid)
    if not floor or not _independent(scene,shot,cam,floor,actors,_locked):
        return
    lead=next((r for r,row in actors if str(row['actor'])==plan.get('actor')),None)
    if kind=='ledge' and (lead is None or len(frames)!=len(plan['path'])):
        return
    if any(any(b.constraints for b in r.pose.bones) or not ac._geometry(r) for r,_ in actors):
        return
    materials={}
    def piece(label,p,size,color,rounded=False):
        if color not in materials:
            materials[color]=solid_material(label,(*color,1.))
        return stage._new_piece(scene,shot,label,kind,p,size,materials[color],round_edge=rounded)
    # Protect all pre-existing or shared data. Only this generated shot's
    # automatically built hull and floor can be superseded.
    for obj in scene.objects:
        if obj==floor or (str(obj.get('octap_blockout_shot',''))==sid and obj.get('octap_blockout_kind')=='HULL'):
            obj.animation_data_clear()
            obj.hide_render=obj.hide_viewport=True
    operator=None
    if kind=='ledge' and (plan['contact'] or plan['rope']):
        operator=next((r for r,_ in actors if r!=lead),None) or _rig(scene,shot)
    for r,_ in actors:
        if r!=lead and r!=operator:
            for ob in (r,*r.children_recursive):
                for c in stage._curves(ob):
                    if c.data_path in ('hide_render','hide_viewport'):
                        for point in c.keyframe_points:
                            point.co.y=1.
                        c.update()
                ob.hide_render=ob.hide_viewport=True
    cam.animation_data_clear()
    cam.data.animation_data_clear()
    cam.rotation_mode='QUATERNION'
    cam.delta_location=(0.,0.,0.)
    cam.delta_rotation_quaternion=Quaternion()
    cam.data.type='PERSP'
    cam.data.sensor_fit='HORIZONTAL'
    cam.data.clip_start=.213
    cam.data.clip_end=450.
    cam.data.shift_x=cam.data.shift_y=0.
    args=(scene,shot,plan,frames,cam,w/h,piece)
    focal,ids=_tower(*args) if kind=='tower' else _ledge(*args,lead,operator,fps)
    cam.data.lens=focal*h*cam.data.sensor_width/w
    scene.frame_set(frames[0])
    return dict(changed=True,kind=kind,shot=sid,supporting_cast=ids)
