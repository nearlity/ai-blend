"""Editable, measurement-placed landmarks shared by cameras which actually see them."""
import math
import numpy as np


def _box(x,y,z,w,h,d):
    p=[(x+(u-.5)*w,y+(v-.5)*h,z+(s-.5)*d)
       for s in (0,1) for u,v in ((0,0),(1,0),(1,1),(0,1))]
    return p,[(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)]


def _tubes(segments,radius,sides):
    points,faces=[],[]
    for a,b in segments:
        a,b=np.array(a),np.array(b)
        axis=b-a
        cross=np.cross(axis,[1.,0.,0.] if abs(axis[0])<.85*np.linalg.norm(axis) else [0.,1.,0.])
        cross*=radius/np.linalg.norm(cross)
        second=np.cross(axis/np.linalg.norm(axis),cross)
        offsets=[cross*math.cos(i*math.tau/sides)+second*math.sin(i*math.tau/sides) for i in range(sides)]
        base=len(points)
        points.extend(c+v for c in (a,b) for v in offsets)
        faces.extend((base+i,base+(i+1)%sides,base+sides+(i+1)%sides,base+sides+i) for i in range(sides))
        faces.extend([tuple(base+i for i in reversed(range(sides))),tuple(base+sides+i for i in range(sides))])
    return points,faces


def _basket():
    dark=(.035,.043,.048)
    yield '篮板',(.43,.48,.5),_box(.5,.5,0,1,1,.022)
    for x,y,w,h in ((.5,.01,1,.022),(.5,.99,1,.022),(.01,.5,.014,1),(.99,.5,.014,1)):
        yield '篮板包边',dark,_box(x,y,.014,w,h,.012)
    for x,y,w,h in ((.5,.49,.35,.017),(.5,.885,.35,.017),(.33,.688,.009,.408),(.67,.688,.009,.408)):
        yield '投篮标线',dark,_box(x,y,.016,w,h,.007)
    def ring(theta,y,r):
        return (.5+r*math.cos(theta),y,.15+r*math.sin(theta))
    top=[ring(i*math.tau/32,.86,.126) for i in range(32)]
    yield '篮圈',(.43,.105,.045),_tubes(zip(top,top[1:]+top[:1]),.007,8)
    yield '篮圈连接件',(.32,.09,.045),_box(.5,.86,.03,.09,.045,.069)
    cords=[]
    for i in range(12):
        for direction in (-1,1):
            p=ring(i*math.tau/12,.86,.126)
            for j in range(1,5):
                q=ring((i+direction*j*.5)*math.tau/12,.86+.093*j,.126-.014*j)
                cords.append((p,q))
                p=q
    yield '篮网',(.51,.54,.55),_tubes(cords,.0021,4)


def _basis(camera,scene,sample):
    from mathutils import Matrix,Vector
    corners=np.array(camera.data.view_frame(scene=scene))
    edges=corners[:,:2]/-corners[:,2,None]
    left,bottom=edges.min(0)
    right,top=edges.max(0)
    quad=np.asarray(sample['corners'])
    a,b,_,d=quad
    u,v=b-a,d-a
    if sample['region']=='target':
        u=u/.34
        v=v/.395
        a=a-.33*u-.49*v
    def point(uv,depth):
        return camera.matrix_world@Vector(((left+(right-left)*uv[0])*depth,
                                           (top-(top-bottom)*uv[1])*depth,-depth))
    # Preserve the source framing even where the monocular solve has an arbitrary world gauge.
    depth=max(2.6,min(16.,1.8/max(np.linalg.norm(u)*(right-left),.01)))
    origin=point(a,depth)
    x=point(a+u,depth)-origin
    y=point(a+v,depth)-origin
    normal=y.cross(x).normalized()
    # The ring extends towards the camera and appears below its board attachment
    # in low-angle shots. Model it as a horizontal ring in the board's own space.
    z=((normal+.30*y.normalized()).normalized() if sample['region']!='bounds' else normal)*x.length
    if sample.get('rim_center'):
        rim=point(sample['rim_center'],depth-.15*x.length)
        z=(rim-origin-.5*x-.86*y)/.15
    matrix=Matrix((x,y,z)).transposed().to_4x4()
    matrix.translation=origin
    return matrix


_FIXTURES={'window':'窗框','door':'门','cabinet':'柜体','table':'桌子','chair':'椅子','bench':'长凳',
           'pillar':'立柱','railing':'栏杆','fence':'围栏','sofa':'沙发','stairs':'台阶'}


def _fixture(kind):
    color=(.40,.43,.45)
    if kind in {'window','door','railing','fence'}:
        parts=[(.025,.5,0,.05,1,.045),(.975,.5,0,.05,1,.045),(.5,.025,0,.90,.05,.045)]
        if kind!='door':parts.append((.5,.975,0,.90,.05,.045))
        if kind in {'railing','fence'}:
            parts.extend((x,.5,0,.027,.9,.032) for x in (.25,.5,.75))
    elif kind in {'table','chair','bench','sofa'}:
        seated=kind!='table'
        top=.52 if seated else .07
        parts=[(.5,top,.14,1,.10,.3)]
        if seated:parts.append((.5,.25,0,1,.50,.055))
        parts.extend((x,(1+top)/2,z,.055,1-top,.055) for x in (.08,.92) for z in (.04,.24))
    elif kind=='stairs':
        parts=[(.5,1-(i+1)/8,i*.15,1,(i+1)/4,.15) for i in range(4)]
    else:
        parts=[(.5,.5,0,1,1,.30 if kind=='cabinet' else .75)]
    for shape in parts:
        yield _FIXTURES[kind],color,_box(*shape)


def observe(scene,camera,shot,plan,shared):
    view=next((v for v in plan.get('views',[]) if v['shot']==str(shot['id'])),{})
    for observed in view.get('visible',[]):
        samples=observed['samples']
        asset=observed['asset']
        kind=samples[0]['kind']
        if kind=='basketball backboard' and not samples[0].get('board_evidence'):
            continue
        repeated=any(a['id']==asset and len(set(a['shots']))>1 for a in plan.get('assets',[]))
        if kind!='basketball backboard' and not (repeated and kind in _FIXTURES):
            continue
        sample=max(samples,key=lambda s:(bool(s.get('rim_center')),s['confidence']))
        if 'corners' not in sample:
            x,y,X,Y=sample['box']
            sample=dict(sample,corners=[[x,y],[X,y],[X,Y],[x,Y]],region='bounds')
        scene.frame_set(sample['frame'])
        record=shared.setdefault(asset,dict(place=view.get('place'),kind=kind,views=[]))
        record['views'].append((str(shot['id']),shot['first']+1,shot['end']+1,_basis(camera,scene,sample)))


def install(scene,shared,retake):
    import bpy
    from .compat import solid_material
    from . import previs_set_objects
    for asset,record in shared.items():
        if retake and any(o.get('octap_set_asset')==asset for o in scene.objects):
            continue
        kind=record['kind']
        collection=bpy.data.collections.new('场地 · '+_FIXTURES.get(kind,'篮架'))
        scene.collection.children.link(collection)
        objects=[]
        for name,rgb,(verts,faces) in (_basket() if kind=='basketball backboard' else _fixture(kind)):
            mesh=bpy.data.meshes.new(name)
            mesh.from_pydata(verts,[],faces)
            mesh.materials.append(solid_material(name,(*rgb,1),roughness=.72))
            mesh.update()
            obj=bpy.data.objects.new(name,mesh)
            collection.objects.link(obj)
            obj['octap_scene_landmark']=asset
            if record['place']:obj['octap_scene_place']=record['place']
            objects.append(obj)
        previs_set_objects.place(collection,objects,asset,record['views'])


def _court_hint(context):
    # Semantic observations alone are insufficient. Require a stationary
    # boundary and repeated uprights from the actual shot as well.
    labels = set()
    for source in (context,context.get('video_check') or {}):
        layout = source.get('layout') or {}
        if layout.get('camera') in ('tracking','dolly','handheld','panning'):
            return False
        labels.update(str(x).lower().replace(' ','_') for x in layout.get('landmarks',()))
    return bool(labels.intersection({'goal_post','goal','goalpost','soccer_goal','football_goal'})
                and labels.intersection({'fence','net','wire_fence','field'}))


def _court_measure(images):
    import cv2
    if len(images)<3:
        return
    gray = [cv2.cvtColor(f,cv2.COLOR_BGR2GRAY) for f in images]
    h,w = gray[0].shape
    mean = np.median(gray,axis=0).astype(np.uint8)
    edges = cv2.Canny(mean,65,165)
    # Find the floor seam away from the foreground. A repeated grid must
    # have widely separated long verticals above this boundary.
    stable = np.mean([cv2.absdiff(g,mean)<24 for g in gray],axis=0)>.7
    edges[~stable] = 0
    length = min(h,w)
    lines = cv2.HoughLinesP(edges,1,np.pi/360,max(26,round(.12*length)),
                            minLineLength=round(.21*length),maxLineGap=round(.05*length))
    if lines is None:
        return
    feet, posts = [],[]
    for a,b,c,d in lines[:,0].astype(float):
        dx,dy = c-a,d-b
        if abs(dx)<.095*abs(dy) and abs(dy)>.16*h and min(b,d)<.45*h:
            posts.append((a+c)/2/w)
        if abs(dy)<.58*abs(dx) and abs(dx)>.245*w and min(b,d)>.57*h and max(b,d)<.93*h:
            if min(a,c)<.16*w or max(a,c)>.84*w:
                feet.append((abs(dx),dy/dx*w/h,(b-a*dy/dx)/h))
    if not feet or len(posts)<3 or np.ptp(posts)<.39:
        return
    sides = sorted(set(round(x,1) for x in posts))
    if len(sides)<3:
        return
    _,slope,offset = max(feet)
    # At a corner of the field, place the goal on the far, receding side.
    far_left = slope>0
    if abs(slope)<.025:
        far_left = np.median(posts)>.5
    near = 1 if far_left else 0
    far = .25 if far_left else .75
    low = float(np.clip(offset+near*slope,.61,.89))
    high = float(np.clip(offset+far*slope,.58,low))
    pixels = np.median(images,axis=0).astype(float)
    chroma = pixels.max(2)-pixels.min(2)
    mask = (chroma>48)&stable&(np.arange(h)[:,None]<.62*h)
    tint = np.median(pixels[mask],axis=0)[::-1]/255 if mask.mean()>.035 else np.full(3,.60)
    return dict(near=near,low=low,high=high,posts=len(sides),color=np.clip(tint**2,.03,.7).tolist())


def measure_courts(data, cancel, retake=None):
    plan = data.get('scene_continuity') or {}
    contexts = {str(v['shot']):v for v in (plan.get('performance_candidates') or {}).get('shots',())}
    if not data.get('source'):
        return
    for shot in data.get('shots',()):
        sid = str(shot['id'])
        if (retake and sid!=str(retake)) or not _court_hint(contexts.get(sid,{})):
            continue
        import cv2
        cap = cv2.VideoCapture(str(data['source']))
        images = []
        try:
            for f in np.linspace(shot['first'],shot['end']-1,7).astype(int):
                cancel()
                cap.set(cv2.CAP_PROP_POS_FRAMES,int(f))
                ok,img = cap.read()
                if ok:
                    h,w = img.shape[:2]
                    images.append(cv2.resize(img,(round(w*640/max(w,h)),round(h*640/max(w,h)))))
        finally:
            cap.release()
        info = _court_measure(images)
        if info:
            shot['court_boundary'] = info


def _field_parts(near,far,pole,eye):
    from mathutils import Vector
    up = Vector((0.,0.,1.))
    span = far-near
    length = span.length
    if length<.5:
        return
    axis = span.normalized()
    end = far+axis*1.25
    start = near-axis*.5
    size = (end-start).length
    count = max(3,round(size/.89))
    bars = [(p,p+up*4.1) for p in [start.lerp(end,i/count) for i in range(count+1)]]
    bars.extend((start+t*up,end+t*up) for t in (.10,.57,2.03,4.1))
    yield '围栏立柱',pole,_tubes(bars,.026,8)
    wires = [(p+.12*up,p+4.08*up) for p in
             [start+axis*float(j) for j in np.arange(.10,size,.102)]
             if min(abs((p-a).dot(axis)) for a,_ in bars[:count+1])>.035]
    wires.extend((start+t*up,end+t*up) for t in np.arange(.18,4.06,.14).tolist()
                 if min(abs(t-z) for z in (.57,2.03))>.036)
    yield '场边围网',tuple(.72*x for x in pole),_tubes(wires,.0045,4)
    # Recess the goal into the far corner. All four feet share the floor.
    side = up.cross(axis)
    if side.dot(far-eye)>0:
        side.negate()
    a = far-.345*span+.12*side
    b = a+side*2.6
    top = up*1.85
    back = axis*.64
    border = [(a,b),(a,a+top),(b,b+top),(a+top,b+top)]
    bars = border + [(x+back,y+back) for x,y in border]
    bars.extend((p,p+back) for p in (a,b,a+top,b+top))
    yield '球门',(.68,.7,.71),_tubes(bars,.022,8)
    net = [(p+back,p+back+top) for p in [a.lerp(b,i/19) for i in range(1,19)]]
    for i in range(1,14):
        t = top*(i/14)
        net.extend([(a+back+t,b+back+t),(a+t,a+t+back),(b+t,b+t+back)])
    yield '球门网',(.33,.39,.37),_tubes(net,.005,4)


def install_courts(scene,data,retake=None):
    import bpy
    from mathutils import Vector
    from .compat import solid_material
    from .previs_prop_scene import _camera,_locked
    from .previs_stage_scene import _ray,_ground
    from .previs_scene import _visibility
    saved = scene.frame_current, scene.frame_subframe
    result = []
    try:
        for shot in data['shots']:
            sid = str(shot['id'])
            row = shot.get('court_boundary')
            if not row or (retake and str(retake)!=sid):
                continue
            scene.frame_set((int(shot['first'])+int(shot['end'])+1)//2)
            try:
                cam = _camera(scene,shot)
            except ValueError:
                continue
            _,ground = _ground(scene,sid)
            if ground is None or _locked(cam):
                continue
            eye = cam.matrix_world.translation
            side = row['near']
            rays = [_ray(scene,cam,side,row['low']),_ray(scene,cam,1-side,row['high'])]
            if max(v.z for v in rays)>=-.02:
                continue
            # Keep the boundary behind the entire skinned body, even for a
            # wide jumping pose. Fallback scenery is not an occluding wall.
            depth = (ground-eye.z)/rays[0].z
            back = min(1.8*depth,(ground-eye.z)/rays[1].z)
            cast = [o for o in scene.objects if o.type=='MESH' and o.parent
                    and o.parent.type=='ARMATURE' and not o.hide_render]
            nearest = max((-(cam.matrix_world.inverted()@o.matrix_world@Vector(pt)).z
                           for o in cast for pt in o.bound_box),default=0.)
            depth = max(depth,nearest+.15)
            back = max(depth+.25,back)
            if not .5<depth<=back<40:
                continue
            tag = 'field/'+sid
            if any(o.get('octap_field')==tag for o in scene.objects):
                continue
            near,far = eye+rays[0]*depth,eye+rays[1]*back
            far.z = ground
            parts = list(_field_parts(near,far,row['color'],eye))
            if not parts:
                continue
            for name,rgb,(verts,faces) in parts:
                mesh = bpy.data.meshes.new(name)
                mesh.from_pydata(verts,[],faces)
                mesh.materials.append(solid_material(name,(*rgb,1.),roughness=.74))
                mesh.update()
                obj = bpy.data.objects.new(name,mesh)
                scene.collection.objects.link(obj)
                obj['octap_previs_shot_id'] = sid
                obj['octap_field'] = tag
                obj['octap_set_asset'] = tag+'/'+name
                _visibility([obj],shot['first']+1,shot['end']+1)
            for o in scene.objects:
                if (o.get('octap_blockout_id') and o.name.split('.')[0]=='背景占位'
                        and str(o.get('octap_blockout_shot'))==sid and not _locked(o)):
                    normal = (cam.matrix_world.to_quaternion() @ Vector((0,0,-1)))
                    o.location += normal*(back+2.)
            result.append(sid)
    finally:
        scene.frame_set(saved[0],subframe=saved[1])
    return result
