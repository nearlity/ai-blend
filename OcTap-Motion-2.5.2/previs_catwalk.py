"""Jointly observed overhead departure, rail support and low-camera landing.

Only fresh stock characters with an observed edge, two separated paths and
a confirming reverse angle enter this solver. No isolated scene edits.
"""
import math
from pathlib import Path
import numpy as np


def _smooth(v):
    a=np.asarray(v,dtype=float)
    p=np.pad(a,[(2,2)]+[(0,0)]*(a.ndim-1),mode='edge')
    return sum(weight*p[k:k+len(a)] for k,weight in enumerate((1,4,6,4,1)))/16.


def _edge(path,n,cancel):
    import cv2
    cap=cv2.VideoCapture(str(path/'input.mp4'))
    samples=[]
    try:
        chosen=set(np.linspace(0,n-1,9).astype(int))
        for i in range(n):
            cancel()
            if not cap.grab():
                return
            if i in chosen:
                ok,img=cap.retrieve()
                if not ok:
                    return
                samples.append(cv2.cvtColor(cv2.resize(img,(640,360),interpolation=cv2.INTER_AREA),
                                            cv2.COLOR_BGR2GRAY))
    finally:
        cap.release()
    # Moving people disappear in the temporal median. Require a continuous
    # fixed vertical boundary and substantially more lattice on one side.
    gray=np.median(samples,axis=0).astype(np.uint8)
    dx=np.abs(cv2.Sobel(gray,cv2.CV_32F,1,0))
    dy=np.abs(cv2.Sobel(gray,cv2.CV_32F,0,1))
    score=np.minimum(dx[54:-62],200).mean(0)
    x=160+int(np.argmax(score[160:480]))
    if score[x]<70 or np.mean(dx[54:-62,x]>25)<.71:
        return
    energy=(dx+dy)[54:-74]
    left,right=(float(energy[:,x-145:x-14].mean()),float(energy[:,x+14:x+145].mean()))
    side=1 if right>left else -1
    if max(left,right)<2.25*max(4.,min(left,right)):
        return
    yscore=dy[:,x+8:x+150] if side==1 else dy[:,x-150:x-8]
    yscore=np.minimum(yscore,210).mean(1)
    y=233+int(np.argmax(yscore[233:309]))
    if yscore[y]<55:
        return
    return dict(edge=x/640,side=side,near=y/360,edge_strength=round(float(score[x]),1),
                texture_ratio=round(max(left,right)/max(min(left,right),.1),2))


def _members(source,s,w,h,fps):
    if __package__:
        from . import previs_stage_roles as roles
    else:
        import previs_stage_roles as roles
    n=s['end']-s['first']
    actors=[{k:v for k,v in a.items() if k!='presence'} for a in s['actors']]
    try:
        out=[roles._pose(p,n,w,h,fps) for p in roles._observations(source,actors,n,fps)]
        if len(out)!=len(actors) or any(m is None or np.shape(m['joints'])!=(n,17,3)
                                         or not np.isfinite(m['joints']).all() for m in out):
            return {}
        return {str(m['actor']):np.asarray(m['joints'],float) for m in out}
    except (ValueError,KeyError,TypeError,IndexError,OSError):
        return {}


def _pair(p,k):
    return p[:,k:k+2,:2].mean(1)


def _flight(tracks,edge,w,h,fps):
    if len(tracks)!=2:
        return
    side=edge['side']
    def offset(a):
        return side*(_pair(tracks[a],11)[:,0]/w-edge['edge'])
    fall,stay=sorted(tracks,key=lambda a:np.median(offset(a)))
    x,y=offset(fall),offset(stay)
    p,q=tracks[fall],tracks[stay]
    n=len(p)
    if (np.median(x[:3])<-.08 or np.median(x[-4:])>-.20 or np.mean(y>.10)<.88
            or np.median(y[-4:])>.48 or min(p[:,11:13,2].mean(),p[:,5:7,2].mean())<.46):
        return
    torso=side*(_pair(p,11)-_pair(p,5))
    a=_smooth(torso[:,0]/w)
    peak=np.argmax(a[:n//2])
    tail=float(np.median(-a[-4:]))
    if (a[peak]<.085 or tail<.042 or tail>.85*a[peak] or np.median(abs(torso[:,1]))>.15*h
            or np.ptp(_pair(p,11)[:,1])>.36*h):
        return
    # A changing sign alone is insufficient. Confirm a sustained half turn
    # by the ankle trajectory and an opposing pair of spread arms.
    feet=side*(_pair(p,15)[:,0]-_pair(p,11)[:,0])/w
    if (np.percentile(feet[:n//2],80)<.11 or np.median(feet[-5:])>-.045
            or np.mean(abs(p[:,9,1]-p[:,10,1])>.16*h)<.46):
        return
    crossing=np.flatnonzero((np.arange(n)>peak)&(a<0))
    if not len(crossing) or not .22*n<crossing[0]<.81*n:
        return
    cross=int(crossing[0])
    far=np.flatnonzero((a<-.8*tail)&(np.arange(n)>cross))
    if not len(far):
        return
    width=max(.14*fps,min(.38*fps,2.25*(far[0]-cross)))
    # Lower-layer actor remains under the same lateral bearing during
    # foreshortening. Angles are continuous through the head occlusion.
    t=np.arange(n)
    phase=np.clip((t-cross+.5)/(2.*width)+.5,0.,1.)
    turn=phase**2*(3.-2.*phase)
    pre=np.clip(1.-t/max(1,peak),0.,1.)
    theta=np.pi*turn-pre**2*min(.94,max(0.,1.-a[0]/a[peak])*1.6)
    anchor=_smooth(_pair(p,11))
    arms=np.clip(_smooth(abs(p[:,9,1]-p[:,10,1]))/np.maximum(80.,abs(a)*w*2.1),.22,1.)
    # Hips trace the centre of mass better than alternating nose detections.
    # Detect the second actor's entrance from sustained shoulder confidence.
    conf=q[:,5:7,2].mean(1)
    inside=side*(_pair(q,5)[:,0]/w-.5)
    indices=np.flatnonzero((_smooth(conf)>.48)&(inside<.49)&(t>.28*n))
    if len(indices)<max(3,.12*n):
        return
    seen=int(indices[0])
    ankle=_smooth(_pair(q,15))
    near_wrist=q[:,9:11,1].max(1)
    reach=_smooth(np.clip((near_wrist-h*.58)/(.24*h),0.,1.))
    stride=_smooth((q[:,15,0]-q[:,16,0])/w)
    takeoff=_smooth(_pair(p,15)[:,0])
    keys=np.column_stack([anchor,theta,arms,ankle,reach,stride,takeoff])
    return dict(**edge,mode='flight',fall=fall,stay=stay,cross=cross,appear=seen,
                keys=np.round(keys,4).tolist(),shrink=round(float(tail/a[peak]),4))


def _landing(p,w,h,fps):
    confidence=p[:,9:11,2]
    hands=p[:,9:11,:2]
    n=len(p)
    ids=np.arange(n)
    stable=hands[n//2:,:,1]
    if (np.mean(confidence[n//2:]>.60)<.72 or np.mean(stable)<.55*h or np.std(stable)>.055*h
            or abs(np.median(np.diff(hands[n//2:,:,0],axis=1)))<.20*w):
        return
    contacts=[]
    for k in (0,1):
        ok=(confidence[:,k]>.56)&(hands[:,k,1]>.90*np.median(stable[:,k]))
        if not ok.any():
            return
        contacts.append(int(np.flatnonzero(ok)[0]))
    eye=p[:,0]
    good=eye[:,2]>.54
    if good.sum()<.46*n or max(contacts)>.48*n:
        return
    path=np.array([np.interp(ids,ids[good],col[good]) for col in eye[:,:2].T]).T
    if np.ptp(path[:,1])<.20*h:
        return
    after=np.flatnonzero((path[:,1]>.9*np.median(path[-4:,1]))&(ids>max(contacts)))
    if not len(after):
        return
    rest=int(after[0])
    separation=np.median((path-_pair(p,11))[n//2:,0])
    if abs(separation)<.18*w:
        return
    floor=np.median(stable)
    return dict(mode='landing',side=1 if separation>0 else -1,contacts=contacts,settle=rest,
                span=float(abs(separation)),floor=float(floor),keys=_smooth(path).round(2).tolist())


def _rail(p,w,h):
    d=_pair(p,5)-_pair(p,11)
    hand=_pair(p,9)
    ok=((p[:,9:11,2].min(1)>.58)&(abs(d[:,0])>.085*w)&(abs(d[:,1])<.14*h)
        &(hand[:,1]>_pair(p,5)[:,1]+.10*h))
    if ok.sum()<max(4,.38*len(p)):
        return
    side=int(np.sign(np.median(d[ok,0])))
    if abs(np.median(hand[ok,0])-.5*w)<.07*w or np.ptp(hand[ok,1])>.13*h:
        return
    valid=np.flatnonzero(ok)
    nose=p[ok,0,:2]
    span=np.median(abs(nose[:,0]-_pair(p,11)[ok,0]))
    foot=p[ok,15:17,0].mean(1)
    opening=abs(nose[:,0]-foot)/max(1.,span)
    swing=np.interp(np.arange(len(p)),valid,np.clip((opening-1.82)/1.48,0.,1.))
    return dict(mode='rail',side=side,point=np.median(hand[ok],0).round(2).tolist(),
                span=float(span),swing=_smooth(swing).round(3).tolist())


def prepare(data,folder,cancel,retake=None):
    if __package__:
        from . import previs_stage_roles as roles
    else:
        import previs_stage_roles as roles
    if any(data.get('cast_signature') or ()) or data.get('width',0)<data.get('height',1):
        return
    shots=data.get('shots') or []
    if len(shots)<3:
        return
    for s in shots:
        if retake is None or str(s.get('id'))==str(retake):
            (s.get('stage_roles') or {}).pop('catwalk',None)
    facts=roles._lineage(data)
    w,h,fps=data['width'],data['height'],data['fps']
    def source(s):
        return Path(folder)/f"shot-{int(s['id']):02d}"
    def meta(s):
        return facts.get(str(s['id']),{}).get('facts',{})
    def valid(s):
        return ((s.get('stage_roles') or {}).get('kind')=='unknown' and not s.get('held_props')
                and not s.get('vehicle_observations') and str(s.get('id','')).isdigit())
    def label(s,rec):
        if rec and (retake is None or str(s['id'])==str(retake)):
            s['stage_roles']['catwalk']=rec
            for row in s['stage_roles'].get('actors',()):
                if rec['mode']=='flight' and str(row['actor'])==rec['stay']:
                    row.update(role='partner',support='deck')
                elif rec['mode']=='landing':
                    row['support']='ground'
    for i,s in enumerate(shots[1:-1],1):
        n=s['end']-s['first']
        land=shots[i+1]
        if (not valid(s) or not valid(land) or len(s['actors'])!=2 or len(land['actors'])!=1
                or not .66*fps<=n<=4*fps or land['end']-land['first']<.35*fps):
            continue
        layout=meta(s).get('layout') or {}
        if layout.get('angle') not in ('overhead','high'):
            continue
        before=shots[max(0,i-3):i]
        railed=[a for a in before if valid(a) and 'rail' in str(meta(a)).lower()]
        if not railed or 'fall' not in str(meta(s)).lower() or 'lying' not in str(meta(land)).lower():
            continue
        edge=_edge(source(s),n,cancel)
        if edge is None:
            continue
        flight=_flight(_members(source(s),s,w,h,fps),edge,w,h,fps)
        tracks=_members(source(land),land,w,h,fps)
        if not flight or not tracks:
            continue
        touchdown=_landing(next(iter(tracks.values())),w,h,fps)
        if not touchdown:
            continue
        # Carry the two visible palette entries, keeping track ids intact.
        actors={str(a['id']):a for a in s['actors']}
        dark=actors[flight['fall']].get('color_id','')
        light=actors[flight['stay']].get('color_id','')
        if not str(dark).isdigit() or not str(light).isdigit() or dark==light:
            continue
        label(s,dict(**flight,fall_color=dark,stay_color=light))
        label(land,dict(**touchdown,color=dark))
        for a in railed:
            if len(a['actors'])!=1:
                continue
            track=_members(source(a),a,w,h,fps)
            rail=_rail(next(iter(track.values())),w,h) if track else None
            if rail:
                label(a,dict(**rail,color=light))
            elif a is shots[i-1] and 'fall' in str(meta(a)).lower():
                # A reverse angle gets the same colour only with an
                # independent matching wardrobe description on its lead.
                def lead_tokens(sh):
                    return set(word for ent in meta(sh).get('entities',()) if ent.get('role')=='principal'
                               for word in str(ent.get('description','')).lower().split())
                tone={'red','blue','black','gray','grey','white','green','brown','yellow','dark','light'}
                if tone & lead_tokens(a) & lead_tokens(s) & lead_tokens(land):
                    label(a,dict(mode='reaction',color=dark))


def _basis(axis,right):
    from mathutils import Matrix,Vector
    z=Vector(axis).normalized()
    y=z.cross(Vector(right)).normalized()
    x=y.cross(z)
    return Matrix((x,y,z)).transposed().to_quaternion()


def _ease(t):
    u=float(np.clip(t,0.,1.))
    return u*u*(3.-2.*u)


def _smooth_pose(rig,ticks,poses):
    from . import previs_stage_scene as scene_tools
    from .previs_low_stance import _angles,_keys
    bones=rig.pose.bones
    rel={b.name:b.bone.matrix_local.to_quaternion() for b in bones}
    local=[_angles(rig,rel,q) for p,q in poses]
    for c in scene_tools._curves(rig):
        if c.data_path.startswith(('pose.bones[','delta_location')):
            c.keyframe_points.clear()
    rig.delta_location=(0,0,0)
    rig.keyframe_insert('delta_location',frame=ticks[0])
    for b in bones:
        b.rotation_mode='QUATERNION'
        b.location=(0,0,0)
        b.scale=(1,1,1)
        curves=[q[b.name] for q in local]
        for q,prev in zip(curves[1:],curves):
            q.make_compatible(prev)
        ids=_keys(np.array([list(q) for q in curves]),.004)
        if max(q.rotation_difference(curves[0]).angle for q in curves)<.001:
            ids=[0]
        for i in ids:
            b.rotation_quaternion=curves[i]
            b.keyframe_insert('rotation_quaternion',frame=ticks[i],group=b.name)
    for i in _keys(np.array([list(o) for o,q in poses]),.003):
        rig.location=poses[i][0]
        rig.keyframe_insert('location',frame=ticks[i],group='重心与支撑')
    for c in scene_tools._curves(rig):
        if c.data_path.startswith(('location','pose.bones[')):
            for k in c.keyframe_points:
                k.interpolation='LINEAR'
    rig['octap_stage_locked']=True


def _camera(cam,frame,pos,focus,w,*,overhead=False,shift=0.):
    from mathutils import Quaternion
    from . import previs_stage_scene as stage
    for obj,channels in ((cam,('location','rotation_quaternion')),(cam.data,('lens',))):
        for c in stage._curves(obj):
            if c.data_path in channels:
                c.keyframe_points.clear()
    cam.rotation_mode='QUATERNION'
    cam.rotation_quaternion=Quaternion() if overhead else Quaternion((1.,0.,0.),math.pi/2)
    cam.delta_location=(0.,0.,0.)
    cam.location=pos
    for key in ('rotation_quaternion','location'):
        cam.keyframe_insert(key,frame=frame)
    cam.data.lens=focus*cam.data.sensor_width/w
    cam.data.shift_x=shift
    cam.data.shift_y=0.
    cam.data.keyframe_insert('lens',frame=frame)


def _add(scene,shot,parts):
    from . import previs_stage_scene as stage
    palette={}
    def add(label,kind,pos,size,rgb,**kwargs):
        if rgb not in palette:
            palette[rgb]=stage.solid_material(label,tuple(rgb)+(1.,))
        p=stage._new_piece(scene,shot,label,kind,pos,size,palette[rgb],**kwargs)
        parts.append(p.name)
        return p
    return add


def _body(rig,centre,orient):
    from mathutils import Quaternion,Vector
    rest={b.name:b.bone.head_local.copy() for b in rig.pose.bones}
    root=Vector(centre)-rest['hips']
    world={k:orient for k in rest}
    world['motion_root']=Quaternion()
    return rest,root,world


def _limb(rest,world,prefix,limb,target,hint):
    from mathutils import Vector
    arm=limb=='arm'
    names=('upper_arm','forearm','hand') if arm else ('thigh','shin','foot')
    first,second,end=[prefix+x for x in names]
    a,b=rest[second]-rest[first],rest[end]-rest[second]
    v=Vector(target)
    dist=float(np.clip(v.length,abs(a.length-b.length)+.008,a.length+b.length-.001))
    d=v.normalized()
    along=(dist*dist+a.length_squared-b.length_squared)/(2.*dist)
    pole=Vector(hint)
    pole-=d*d.dot(pole)
    if pole.length<.004:
        pole=d.orthogonal()
    hinge=d*along+pole.normalized()*math.sqrt(max(0.,a.length_squared-along*along))
    basis=world[first]
    world[first]=basis@a.rotation_difference(basis.inverted()@hinge)
    world[second]=basis@b.rotation_difference(basis.inverted()@(d*dist-hinge))
    world[end]=world[prefix+('palm' if arm else 'toe')]=world[second]


def _board(scene,shot,edge_x,near_y,top,floor,sign,scale,parts):
    add=_add(scene,shot,parts)
    width,length=2.8*scale,2.42*scale
    cx,cy=edge_x+sign*width*.5,near_y+length*.5
    steel=(.22,.19,.155)
    rim=(.60,.31,.125)
    add('上层格栅承板','platform',(cx,cy,top-.05),(width,length,.10),steel)
    # Thin ribs show the extent of the measured floor plane. The open end
    # remains unobstructed along the path that crosses the edge.
    for i in range(1,15):
        add('格栅纵肋','rib',(edge_x+sign*i*width/15,cy,top+.001),(.016,length,.002),(.095,.09,.084))
    for i in range(1,13):
        add('格栅横肋','rib',(cx,near_y+i*length/13,top+.003),(width,.014,.002),(.125,.115,.095))
    add('平台断面','apron',(edge_x+sign*.044,cy,top-.31),(.086,length,.62),rim)
    add('平台边线','edge',(edge_x+sign*.027,cy,top+.003),(.054,length,.008),rim)
    for y in (near_y,near_y+length):
        for i in (0,.5,1.):
            x=edge_x+sign*(.035+(width-.07)*i)
            add('高架立柱','post',(x,y,(top+floor)*.5),(.092,.092,top-floor),steel)
            add('护栏柱','post',(x,y,top+.43),(.047,.047,.86),rim)
        for level in (.44,.86):
            add('走道护栏','guardrail',(cx,y,top+level),(width,.042,.042),rim)


def _flight_scene(scene,shot,pairs,cam,w,h,record,floor,ticks,parts):
    from mathutils import Quaternion,Vector
    side=record['side']
    # Resolve monocular scale by the change in visible torso size. The lower
    # level is shared by the camera projection and both layers of the set.
    table=np.asarray(record['keys'])
    distance=5.35
    height=float(np.clip(distance*(1./record['shrink']-1.)*.73,2.4,5.65))
    top=floor+height
    f=w*1.23
    density=f/distance
    principal=w*(.5-.113*side)
    cam_z=top+distance
    cx=0.
    cy=3.55
    # Move the overhead camera clear of a generated room lid only if the
    # floor gives a contiguous empty area at one side.
    lids=[obj for obj in scene.objects if obj.type=='MESH' and not obj.hide_render
          and obj.get('octap_blockout_id') and obj.name.startswith('室内天花')]
    if lids:
        xmin=min(o.matrix_world.translation.x-.5*o.dimensions.x for o in lids)
        xmax=max(o.matrix_world.translation.x+.5*o.dimensions.x for o in lids)
        cx=xmax+2.80 if side>0 else xmin-2.80
    _camera(cam,ticks[0],(cx,cy,cam_z),f,w,overhead=True,shift=.113*side)
    boundary=cx+(record['edge']*w-principal)/density
    near=cy+(.5-record['near'])*h/density
    _board(scene,shot,boundary,near,top,floor,side,480./density,parts)
    fall=pairs[record['fall']][0]
    stay=pairs[record['stay']][0]
    count=len(ticks)
    shoes=_skin(stay)
    departure=np.flatnonzero(side*(table[:,0]/w-record['edge'])<-.207)
    release=int(departure[0]) if len(departure) else record['cross']
    drop_poses=[]
    stay_poses=[]
    for i,(hx,hy,theta,spread,ax,ay,reach,stride,shoe) in enumerate(table):
        # A loaded jump rotates about the lateral axis, not the screen
        # normal. The back, soles and head therefore exchange depth order.
        body=_basis((-side*math.cos(theta),0.,-math.sin(theta)),(0.,side,0.))
        clearance=.735-.53*_ease(i/max(1,release))
        descend=max(0.,(i-release)/max(1,count-1-release))
        z=top+clearance-(height-.23)*(descend**1.37)
        depth=cam_z-z
        centre=(cx+(hx-principal)*depth/f,cy+(h*.5-hy)*depth/f,z)
        rest,base,q=_body(fall,centre,body)
        tuck=math.sin(max(0.,theta))**2
        load=np.clip(-theta*1.4,0.,1.)
        for prefix,sgn in (('left_',1.),('right_',-1.)):
            a=sgn*.072
            knee=.12+.50*tuck+load*(.41+.26*sgn)
            q[prefix+'thigh']=body@Quaternion((0,1,0),-a)@Quaternion((1,0,0),knee)
            bend=-.11-.69*tuck-load*.74
            leg=body@Quaternion((0,1,0),-a)@Quaternion((1,0,0),bend)
            for bone in ('shin','foot','toe'):
                q[prefix+bone]=leg
            if i<release:
                weight=_ease((release-i)/max(2.,release*.38))
                leg0=dict(q)
                foot_x=cx+(shoe-principal)/density
                hip=Vector(centre)+body@(rest[prefix+'thigh']-rest['hips'])
                endpoint=Vector((foot_x,centre[1]+sgn*side*.137,top+.115))
                _limb(rest,q,prefix,'leg',endpoint-hip,(side*.65,side*sgn*.10,.94))
                for bone in ('thigh','shin','foot','toe'):
                    name=prefix+bone
                    q[name]=leg0[name].slerp(q[name],weight)
            opening=float(np.clip(.15+.87*spread-.3*load,.22,1.08))
            sweep=.12+.68*_ease((theta/math.pi-.65)/.35)
            delta=body@Vector((sgn*.375*opening,-.08,-.38+sweep))
            _limb(rest,q,prefix,'arm',delta,body@Vector((sgn*.75,.3,-.25)))
        drop_poses.append((base,q))
        # Preserve an off-frame torso when only the approaching legs are
        # visible. A confidence run controls the entry rather than one pose.
        enter=_ease((i-record['appear']+4.)/8.)
        done=_ease((i-record['appear'])/max(1.,count-1-record['appear']))
        x=min(w*.93,max(w*.62,ax)) if side>0 else max(w*.07,min(w*.38,ax))
        station_x=cx+(x-principal)/density
        station_y=cy+(h*.5-ay)/density
        station_x+=side*(.27*(1.-enter)+.09)
        station_y=float(np.clip(station_y,near+.27,near+1.65))
        yaw=-side*(1.40-.55*done)
        level=Quaternion((0,0,1),yaw)
        tilt=.22+.39*done
        lean=level@Quaternion((1,0,0),tilt)
        rest,base,q=_body(stay,(station_x,station_y,top+.86),level)
        base.z=top-.096
        for bone in ('spine','chest','upper_chest','neck','head','left_shoulder','right_shoulder'):
            q[bone]=lean
        for prefix,sgn in (('left_',1.),('right_',-1.)):
            move=side*sgn
            # Fit the visible stride to separate ankle evidence. One sole
            # bears weight while the other transfers to the next position.
            split=float(np.clip(.5*stride*w/density,-.21,.21))
            dx=sgn*split*enter+side*(-.10-.09*(1-enter))
            dz=0.
            if i>=record['appear']-3:
                window=(i-record['appear']+3)/max(1,count-record['appear']+2)
                phase=window*2 if move>0 else window*2-1.
                if 0.<phase<1.:
                    dz=.069*math.sin(phase*math.pi)**2
            thigh,shin=prefix+'thigh',prefix+'shin'
            hip=base+rest['hips']+level@(rest[thigh]-rest['hips'])
            offsets=[v-rest[shin] for v in shoes[shin]]
            low,high=-.805,-.46
            for step in range(12):
                mid=.5*(low+high)
                q[thigh]=q[shin]=level
                _limb(rest,q,prefix,'leg',(dx,-move*.064,mid),(-side,.14*move,.15))
                knee=hip+q[thigh]@(rest[shin]-rest[thigh])
                if knee.z+min((q[shin]@v).z for v in offsets)<top+.006+dz:
                    low=mid
                else:
                    high=mid
            q[prefix+'foot']=q[prefix+'toe']=level
            target=Vector((-side*.44,-move*(.28+.08*done),-.19))
            if move>0:
                target=Vector((-side*(.35-.1*reach),-.24-.26*reach,-.155))
            target=target*enter+Vector((side*.092,-move*.077,-.52))*(1.-enter)
            _limb(rest,q,prefix,'arm',target,level@Vector((sgn,.33,-.3)))
        stay_poses.append((base,q))
    _smooth_pose(fall,ticks,drop_poses)
    _smooth_pose(stay,ticks,stay_poses)
    fall['octap_support_transition']='airborne'
    stay['octap_stage_support']='deck'
    return dict(deck=top,ground=floor,edge=boundary,near=near)


def _skin(rig):
    # Rigid block vertices are in rest space. Read their actual thickness
    # before placing the hand, forearm or shin on the support plane.
    groups={}
    for obj in rig.children_recursive:
        if obj.type!='MESH' or obj.find_armature()!=rig:
            continue
        for v in obj.data.vertices:
            for g in v.groups:
                if g.weight>.99:
                    name=obj.vertex_groups[g.group].name
                    groups.setdefault(name,[]).append(obj.matrix_local@v.co)
    return groups


def _supported(rest,skin,world,first,second,start,direction,level,basis,guess):
    from mathutils import Vector
    a=rest[second]-rest[first]
    horizontal=Vector((direction[0],direction[1],0.)).normalized()
    offsets=[p-rest[first] for p in skin[first]]
    def solve(angle):
        v=horizontal*math.cos(angle)+Vector((0.,0.,math.sin(angle)))
        q=basis@a.rotation_difference(basis.inverted()@v)
        bottom=start.z+min((q@u).z for u in offsets)
        return bottom,q,start+v*a.length
    low,high=-1.46,1.42
    for step in range(12):
        mid=.5*(low+high)
        if solve(mid)[0]<level:
            low=mid
        else:
            high=mid
    angle=high
    if guess is not None:
        target=math.asin(float(np.clip((guess-start.z)/a.length,-.98,.98)))
        angle=max(target,high)
    _,world[first],tip=solve(angle)
    return tip


def _landing_scene(shot,rig,cam,w,h,record,floor,ticks):
    from mathutils import Vector
    sign=record['side']
    density=float(np.clip(record['span']/.715,.39*w,.56*w))
    distance=2.9
    focus=distance*density
    camera_eye=floor+.065+(record['floor']-.5*h)/density
    _camera(cam,ticks[0],(0.,0.,camera_eye),focus,w)
    poses=[]
    contact=min(record['contacts'])
    end=record['settle']
    skin=_skin(rig)
    for i,(nx,ny) in enumerate(record['keys']):
        settle=_ease((i-contact)/max(1.,end-contact))
        arrive=_ease(i/max(1.,contact))
        height=.154+.385*(1.-arrive)+.165*(1.-settle)
        z=floor+height
        # Prone after the catch. Let the nearer arm break the fall first.
        bend=.55*(1.-settle)+.061-.27*(1.-arrive)
        orient=_basis((sign,0.,0.),(0.,sign,0.))
        torso=_basis((sign*math.cos(bend),0.,math.sin(bend)),(0.,sign,0.))
        x=(nx-.5*w)/density-sign*.664-sign*.43*(1.-arrive)
        centre=Vector((x,distance,z))
        rest,base,q=_body(rig,centre,orient)
        for bone in ('spine','chest','upper_chest','neck','head','left_shoulder','right_shoulder'):
            q[bone]=torso
        neck=centre+orient@(rest['spine']-rest['hips'])
        for k,(prefix,sgn) in enumerate((('left_',1.),('right_',-1.))):
            side=sgn*sign
            caught=_ease((i-record['contacts'][k]+2.)/2.)
            start=neck+torso@(rest[prefix+'upper_arm']-rest['spine'])
            target=floor+.005+.27*(1.-caught)
            elbow_z=target+.092+.07*(1.-settle)
            upper,lower,hand=[prefix+x for x in ('upper_arm','forearm','hand')]
            pole=(sign*(.79 if side>0 else -.80),side*.58)
            elbow=_supported(rest,skin,q,upper,lower,start,pole,target,torso,elbow_z)
            _supported(rest,skin,q,lower,hand,elbow,(sign,-side*.26),target,torso,None)
            q[hand]=q[prefix+'palm']=q[lower]
            hip=centre+orient@(rest[prefix+'thigh']-rest['hips'])
            level=floor+.004+.19*(1.-arrive)
            thigh,shin,foot=[prefix+x for x in ('thigh','shin','foot')]
            knee=_supported(rest,skin,q,thigh,shin,hip,(-sign,.14*side),level,orient,level+.090)
            _supported(rest,skin,q,shin,foot,knee,(-sign,.14*side),level,orient,None)
            q[foot]=q[prefix+'toe']=q[shin]
        poses.append((base,q))
    rig['octap_stage_support']='ground'
    _smooth_pose(rig,ticks,poses)
    return dict(ground=floor,contacts=[ticks[k] for k in record['contacts']],settled=ticks[end])

def _rail_scene(scene,shot,rig,cam,w,h,record,floor,ticks,parts):
    from mathutils import Vector
    sign=record['side']
    u,v=record['point']
    density=float(np.clip(record['span']/.662,.21*w,.36*w))
    focal=density*3.28
    grip=Vector(((u-.5*w)/density,3.28,floor+.96))
    cam_z=grip.z+(v-.5*h)/density
    _camera(cam,ticks[0],(0.,0.,cam_z),focal,w)
    add=_add(scene,shot,parts)
    direction=Vector((.52*sign,1.,0.)).normalized()
    rgb=(.61,.30,.105)
    yaw=math.atan2(direction.y,direction.x)
    midpoint=grip+direction*.94
    for level in (0.,-.45):
        add('斜向护栏','guardrail',midpoint+Vector((0.,0.,level)),(6.08,.053,.053),rgb,yaw=yaw)
    for d in (-1.68,-.50,1.,2.50,3.80):
        add('走道立柱','post',grip+direction*d+Vector((0.,0.,-.48)),(.055,.055,.96),rgb,yaw=yaw)
    poses=[]
    for t,swing in zip(ticks,record['swing']):
        body=_basis((sign,0.,.115),(.08*sign,.92,-.42))
        centre=grip+Vector((-sign*(.84+.09*swing),.02,.380-.035*swing))
        rest,base,q=_body(rig,centre,body)
        q['head']=q['neck']=_basis((sign,0.,.12),(.12*sign,.15,-1.))
        for prefix,sgn in (('left_',1.),('right_',-1.)):
            hand=grip+direction*(sgn*.213)+Vector((0.,0.,.057))
            start=centre+body@(rest[prefix+'upper_arm']-rest['hips'])
            _limb(rest,q,prefix,'arm',hand-start,(-sign,0.,-.26))
            stretch=.36+.42*swing if sgn>0 else .766
            _limb(rest,q,prefix,'leg',(-sign*stretch,.12*sgn,-sgn*.247),(.25*sign,0.,-.95))
        poses.append((base,q))
    _smooth_pose(rig,ticks,poses)
    rig['octap_support_transition']='rail'
    return dict(rail=list(grip),direction=list(direction))


def install(scene,shot,actors,cam,w,h,fps):
    from . import previs_stage_scene as stage
    record=(shot.get('stage_roles') or {}).get('catwalk')
    if (not record or cam.parent or cam.constraints or cam.get('octap_stage_installed')
            or cam.data.type!='PERSP' or cam.data.users>1 or not actors
            or len(actors)!=len(shot.get('actors',())) or shot.get('held_props')):
        return
    pairs={str(row['actor']):(rig,row) for rig,row in actors}
    if len(pairs)!=len(actors):
        return
    mode=record['mode']
    if mode=='flight' and not {record['fall'],record['stay']}.issubset(pairs):
        return
    ticks=list(range(shot['first']+1,shot['end']+1))
    scene.frame_set(ticks[0])
    if mode!='reaction':
        for rig,row in actors:
            if (rig.parent or rig.constraints or rig.get('octap_stage_locked')
                    or len(rig.pose.bones)!=25 or any(b.constraints for b in rig.pose.bones)
                    or any(c.data_path=='location' for c in stage._curves(rig))
                    or max(abs(z-1.) for z in rig.matrix_world.to_scale())>.001
                    or rig.matrix_world.to_quaternion().angle>.001):
                return
            needed={side+name for side in ('left_','right_')
                    for name in ('upper_arm','forearm','thigh','shin')}
            if not needed.issubset(_skin(rig)):
                return
    _,floor=stage._ground(scene,str(shot['id']))
    if floor is None:
        return
    rig,row=actors[0]
    parts=[]
    if mode=='flight':
        layout=_flight_scene(scene,shot,pairs,cam,w,h,record,floor,ticks,parts)
    elif mode=='landing':
        layout=_landing_scene(shot,rig,cam,w,h,record,floor,ticks)
    elif mode=='rail':
        layout=_rail_scene(scene,shot,rig,cam,w,h,record,floor,ticks,parts)
    elif mode=='reaction':
        layout={}
    else:
        return
    for rig,row in actors:
        color=record.get('color')
        if mode=='flight':
            color=record['fall_color'] if str(row['actor'])==record['fall'] else record['stay_color']
        stage._tone(rig,dict(row,display=color,role='principal',color_reason='catwalk_motion_continuity'))
    return dict(shot=str(shot['id']),view='catwalk_'+mode,changed=True,layout=layout,parts=parts)
