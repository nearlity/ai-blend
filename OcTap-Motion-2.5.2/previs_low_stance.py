"""Evidence-gated, two-foot wide low stance for an isolated reference actor.

The cropped half of a take cannot overrule an earlier pair of supported feet.
The mesh keeps its own dimensions; all joint targets are solved in rest space.
"""
import math
import numpy as np


def _smooth(x,fps):
    r=max(1,round(fps*.095))
    w=np.exp(-.5*(np.arange(-r,r+1)/max(.7,.043*fps))**2)
    return np.column_stack([np.convolve(np.pad(col,r,mode='edge'),w/w.sum(),'valid') for col in x.T])


def _keys(values,tolerance,ticks=None):
    ticks=np.arange(len(values)) if ticks is None else np.asarray(ticks)
    keep={0,len(values)-1}
    todo=[(0,len(values)-1)]
    while todo:
        i,j=todo.pop()
        if j-i<=1:
            continue
        t=((ticks[i:j+1]-ticks[i])/(ticks[j]-ticks[i]))[:,None]
        expected=values[i]+t*(values[j]-values[i])
        error=np.abs(expected-values[i:j+1]).max(1)
        k=i+int(np.argmax(error))
        if i<k<j and error[k-i]>tolerance:
            keep.add(k)
            todo.extend(((i,k),(k,j)))
    return sorted(keep)


def prepare(shot,members,w,h,fps):
    stage=shot.get('stage_roles') or {}
    stage.pop('low_stance',None)
    n=shot['end']-shot['first']
    if (len(members)!=1 or len(shot.get('actors',()))!=1 or n<max(14,.84*fps)
            or stage.get('kind')!='unknown' or stage.get('view')!='unknown'
            or shot.get('held_props') or shot.get('vehicle_observations') or shot.get('contact_groups')
            or fps<=0 or w<h or not w or not h):
        return
    r=members[0]
    actor=shot['actors'][0]
    if (actor.get('presence') or actor.get('support') or actor.get('role_type') or
            r.get('witness') or r.get('first')!=0 or r.get('last')!=n-1 or r.get('face',0)<.80):
        return
    p=np.asarray(r['joints'],float)
    if p.ndim!=3 or p.shape[0]!=n or p.shape[1]<17 or p.shape[2]<3 or not np.isfinite(p).all():
        return
    pair=lambda j:p[:,j:j+2,:2].mean(1)
    span=lambda j:p[:,j,0]-p[:,j+1,0]
    trust=lambda j,q:(p[:,j:j+2,2]>q).all(1)
    hips=pair(11)
    wide=trust(5,.64) & trust(11,.45) & trust(13,.51)
    broad=wide & (span(5)>.08*w) & (span(11)>.05*w) & (span(13)>1.70*span(5))
    feet=trust(15,.65) & broad & (span(15)>2.8*span(5)) & (span(15)>.43*w)
    feet &= (p[:,15,0]>p[:,13,0]) & (p[:,16,0]<p[:,14,0])
    feet &= (abs(p[:,15,1]-p[:,16,1])<.11*span(15))
    gap=(pair(15)[:,1]-hips[:,1])/np.maximum(span(15),1.)
    supported=feet & (gap>.06) & (gap<.345)
    if (broad.mean()<.73 or np.mean(trust(7,.45)&trust(9,.43))<.72
            or supported.sum()<max(8,.38*fps,.18*n)):
        return
    anchors=np.flatnonzero(supported)
    # A split, step out, jump, or alternating kick must retain its own solution.
    runs=np.split(anchors,np.where(np.diff(anchors)>2)[0]+1)
    if max(map(len,runs))<.32*fps:
        return
    reach=span(15)[supported]
    if np.percentile(reach,90)/np.percentile(reach,10)>1.26:
        return
    # Exclude high-confidence departures from the same support, even when
    # a preceding section alone would have provided enough good anchors.
    contrary=trust(15,.68) & ((span(15)<2.05*span(5)) | (gap>.38) | (gap<.025)
                              | (abs(p[:,15,1]-p[:,16,1])>.13*span(15)))
    if contrary.sum()>.06*n:
        return
    centre=(p[:,15,0]+p[:,16,0])*.5
    if (np.ptp(centre[supported])>.19*np.median(reach)
            or np.percentile(abs(centre[supported]-hips[supported,0]),90)>.12*np.median(reach)
            or np.percentile(gap[supported],90)-np.percentile(gap[supported],10)>.11):
        return
    # Decline leaping or crossing legs. Cropped ankles without confidence
    # must not turn a supported stance into a narrowed pair of feet.
    if np.mean(pair(13)[supported,1]<=hips[supported,1])>.12:
        return
    # Keep the observed arm timing and continuous head path. Smooth low
    # confidence gaps before fitting a sparse set of shared control frames.
    ids=np.arange(n)
    head=np.asarray(r['screen'],float)[:,:2]
    if (head.shape!=(n,2) or not np.isfinite(head).all()
            or np.max(abs(head[:,0]/w-.5))>.39 or np.max(abs(head[:,1]/h-.5))>.38):
        return
    parts=[]
    for j in (5,6,7,8,9,10,11,12):
        ok=p[:,j,2]>.39
        if ok.sum()<.57*n:
            return
        parts.append(np.column_stack([np.interp(ids,ids[ok],col[ok]) for col in p[:,j,:2].T]))
    values=_smooth(np.column_stack([head,*parts]),fps)
    if np.max(np.abs(np.diff(values[:,:2],axis=0)))>.07*h:
        return
    indices=_keys(values,.009*h)
    record=dict(schema=1,first=shot['first']+1,last=shot['end'],observed=int(supported.sum()),
                anchors=[int(shot['first']+1+a) for a in anchors],
                span=round(float(np.median(reach)),3),height_ratio=round(float(np.median(gap[supported])),4),
                shoulder=round(float(np.median(span(5)[supported])),3),
                keys=[[int(shot['first']+1+i),*np.round(values[i],2).tolist()] for i in indices])
    stage['low_stance']=record
    return record


def _angles(rig,rel,absolute):
    output={}
    for name,world in absolute.items():
        parent=rig.pose.bones[name].parent
        q=rel[name]
        output[name]=(q.inverted()@absolute[parent.name].inverted()@world@q).normalized() if parent else q.inverted()@world@q
    return output



def _arm(start,elbow,wrist,cam,lens,w,h,shoulder,axis1,axis2,ground):
    from mathutils import Vector
    length1,length2=axis1.length,axis2.length
    def ray(uv):
        return Vector(((uv[0]-w*.5)/lens,1.,(h*.5-uv[1])/lens))
    depth=start.y-cam.y
    reach=length1+length2
    vector=ray(wrist)
    projected=vector.normalized()
    centre=(start-cam).dot(projected)
    radial=(cam+projected*centre-start).length
    half=math.sqrt(max(0.,(reach-.002)**2-radial**2))
    # A nearly straight arm projects into a line. Use the near intersection
    # with its reach sphere, retaining perspective shortening at the wrist.
    deviation=elbow-(wrist+shoulder)*.5
    frac=np.linalg.norm(deviation)/max(1.,np.linalg.norm(wrist-shoulder))
    flex=float(np.clip((frac-.060)/.31,0.,1.))
    dist=centre-half*(.999-.20*flex)
    target=cam+projected*dist
    target.z=max(ground+.08,target.z)
    direct=target-start
    distance=float(np.clip(direct.length,abs(length1-length2)+.04,reach-.002))
    n=direct.normalized()
    along=(distance**2+length1**2-length2**2)/(2.*distance)
    radius=math.sqrt(max(0.,length1*length1-along*along))
    hint=cam+ray(elbow)*(.51*depth+.49*(target.y-cam.y))-start
    pole=hint-n*hint.dot(n)
    if pole.length<.01:
        pole=Vector((0,.5,-1.))
        pole-=n*pole.dot(n)
    hinge=start+n*along+pole.normalized()*radius
    end=start+n*distance
    return axis1.rotation_difference(hinge-start),axis2.rotation_difference(end-hinge)

def _shot_pose(rig,rest,rel,bind,root,station,key,ground,lens,w,h,shoulder):
    from mathutils import Vector,Quaternion
    points=np.asarray(key[1:]).reshape(-1,2)
    head=points[0]
    hips=points[7:9].mean(0)
    drop=float(np.clip((hips[1]-head[1])/shoulder,0.,1.64))
    bend=math.radians(float(np.clip(109.-45.*drop,39.,109.)))
    yaw=float(np.clip(.70*(head[0]-hips[0])/shoulder,-.38,.38))
    base=Quaternion((0,0,1),yaw)
    trunk=base@Quaternion((1,0,0),bend)
    face=Quaternion((0,0,1),yaw*.65)
    absolute=dict(root)
    for bone in ('spine','chest','upper_chest','left_shoulder','right_shoulder'):
        absolute[bone]=trunk
    absolute['neck']=face@Quaternion((1,0,0),math.radians(26.))
    absolute['head']=face
    pivot=station+rest['spine']
    neck=pivot+trunk@(rest['neck']-rest['spine'])
    skull=neck+absolute['neck']@(rest['head']-rest['neck'])+face@(bind-rest['head'])
    # Camera remains level. Solve the optical centre from the observed head.
    cam=Vector((skull.x-(head[0]-w*.5)*skull.y/lens,0.,skull.z+(head[1]-h*.5)*skull.y/lens))
    for i,side in enumerate(('left_','right_')):
        upper,fore,hand=[side+s for s in ('upper_arm','forearm','hand')]
        clavicle=side+'shoulder'
        collar=pivot+trunk@(rest[clavicle]-rest['spine'])
        axis=rest[upper]-rest[clavicle]
        arm_root=trunk@axis
        start=collar+arm_root
        desired=cam.z+(h*.5-points[1+i,1])*(start.y-cam.y)/lens
        lift=float(np.clip((desired-start.z)*.65,-.024,.078))
        raised=(arm_root+Vector((0.,0.,lift))).normalized()*arm_root.length
        absolute[clavicle]=arm_root.rotation_difference(raised)@trunk
        start=collar+raised
        absolute[upper],absolute[fore]=_arm(start,points[3+i],points[5+i],cam,lens,w,h,points[1+i],
                                          rest[fore]-rest[upper],rest[hand]-rest[fore],ground)
        absolute[hand]=absolute[fore]
        absolute[side+'palm']=absolute[fore]
    return cam,_angles(rig,rel,absolute)


def _insert(obj,values,ticks):
    for t,val in zip(ticks,values):
        obj.location=val
        obj.keyframe_insert('location',frame=t,group='支撑构图')


def install(scene,shot,actors,cam,w,h,fps):
    import bpy
    from mathutils import Vector,Quaternion
    from . import previs_stage_scene as stage
    from . import previs_sole_guard as soles
    record=(shot.get('stage_roles') or {}).get('low_stance')
    if (not record or len(actors)!=1 or cam.parent or cam.constraints or cam.get('octap_stage_installed')
            or cam.data.type!='PERSP' or shot.get('held_props')):
        return
    rig,row=actors[0]
    if (row['role']!='principal' or rig.parent or rig.constraints or cam.data.users>1
            or rig.get('octap_stage_locked') or rig.get('octap_previs_head_center') is None
            or any(c.data_path=='location' for c in stage._curves(rig))):
        return
    ticks=[key[0] for key in record['keys']]
    scene.frame_set(ticks[0])
    _,ground=stage._ground(scene,str(shot['id']))
    groups=soles._skin_groups(rig)
    if (ground is None or not groups or rig.hide_render
            or {g[1] for g in groups}!={'left','right'}
            or rig.matrix_world.to_quaternion().angle>.001
            or max(abs(x-1.) for x in rig.matrix_world.to_scale())>.001):
        return
    bones=rig.pose.bones
    rest={b.name:b.bone.head_local.copy() for b in bones}
    rel={b.name:b.bone.matrix_local.to_quaternion() for b in bones}
    bind=Vector(rig['octap_previs_head_center'])
    # Only a fresh unmodified simplified FK rig has exactly these channels.
    required={'motion_root','hips','spine','chest','upper_chest','neck','head'}
    for prefix in ('left_','right_'):
        required.update(prefix+x for x in ('shoulder','upper_arm','forearm','hand','palm',
                                           'thigh','shin','foot','toe'))
    if set(rest)!=required or any(b.constraints for b in bones):
        return
    root={'motion_root':Quaternion(),'hips':Quaternion()}
    angle=math.atan2(.5,record['height_ratio'])
    angle=float(np.clip(angle,math.radians(60.),math.radians(71.)))
    for side,sign in [('right_',-1.),('left_',1.)]:
        first,second,third=[side+x for x in ('thigh','shin','foot')]
        upper,lower=rest[second]-rest[first],rest[third]-rest[second]
        a=Vector((sign*math.sin(angle+.035),-.080,-math.cos(angle+.035))).normalized()
        b=Vector((sign*math.sin(angle-.035), .095,-math.cos(angle-.035))).normalized()
        root[first]=upper.rotation_difference(a)
        root[second]=lower.rotation_difference(b)
        root[third]=root[side+'toe']=Quaternion((0,0,1),sign*.35)
        end=rest[first]+a*upper.length+b*lower.length
    # Preserve the generating lens scale while allowing enough clearance
    # between the camera and an extended arm in a close shot.
    depth=(cam.data.lens*w/cam.data.sensor_width)*2.*end.x/record['span']
    station=Vector((0.,float(np.clip(depth,2.58,4.0)),ground+.078-end.z))
    lens=record['span']*station.y/(2*end.x)
    def zoom(k):
        vertical=((k[16]+k[18])*.5-k[2])/record['shoulder']
        return lens*(1.+.11*float(np.clip(vertical,0.,1.)))
    solved=[_shot_pose(rig,rest,rel,bind,root,station,key,ground,zoom(key),w,h,record['shoulder']) for key in record['keys']]
    for obj,channels in ((rig,('location','delta_location','pose.bones[')),(cam,('location','rotation_quaternion')),(cam.data,('lens',))):
        for curve in stage._curves(obj):
            if curve.data_path.startswith(channels):
                curve.keyframe_points.clear()
    rig.location=station
    rig.delta_location=(0,0,0)
    rig.keyframe_insert('delta_location',frame=ticks[0])
    for b in bones:
        b.location=(0,0,0)
        b.scale=(1,1,1)
        b.rotation_mode='QUATERNION'
        qseq=[q[b.name] for _,q in solved]
        for q,prev in zip(qseq[1:],qseq):
            q.make_compatible(prev)
        keep=_keys(np.array([list(q) for q in qseq]),.005,ticks)
        if max(qseq[0].rotation_difference(q).angle for q in qseq)<.001:
            keep=[0]
        for i in keep:
            b.rotation_quaternion=qseq[i]
            b.keyframe_insert('rotation_quaternion',frame=ticks[i],group=b.name)
    scene.frame_set(ticks[0])
    feet=soles._skin_at(groups,bpy.context.evaluated_depsgraph_get())
    z=min(float(part[:,2].min()) for pair in feet.values() for part in pair if len(part))
    dz=ground+.002-z
    rig.location.z+=dz
    rig.keyframe_insert('location',frame=ticks[0])
    cam.rotation_mode='QUATERNION'
    cam.rotation_quaternion=Quaternion((1,0,0),math.pi*.5)
    cam.keyframe_insert('rotation_quaternion',frame=ticks[0])
    for key in record['keys']:
        cam.data.lens=zoom(key)*cam.data.sensor_width/w
        cam.data.keyframe_insert('lens',frame=key[0])
    cam.data.shift_x=cam.data.shift_y=0.
    _insert(cam,[p+Vector((0.,0.,dz)) for p,q in solved],ticks)
    for obj in (cam,rig,cam.data):
        for c in stage._curves(obj):
            if c.data_path.startswith(('pose.bones[','location','lens')):
                for k in c.keyframe_points:
                    k.interpolation='LINEAR'
    cam['octap_stage_installed']=True
    rig['octap_stage_support']='ground'
    rig['octap_stage_locked']=True
    scene.frame_set(ticks[0])
    return dict(shot=str(shot['id']),view='low_stance',changed=True,frames=len(ticks),observed=record['observed'],dz=dz)
