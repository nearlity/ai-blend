"""Native camera motion, editable sightline landmarks and near-field framing."""
import math

import numpy as np

from . import previs_stage_scene as st
from .compat import solid_material
from .previs_tabletop_scene import _linear


def _principal(vm):
    center = float(np.median(np.asarray(vm['beam'])[:,0]))
    return (.5-center)*1.12


def _path(vm,w,h):
    from mathutils import Vector,Quaternion
    f = vm['focal']
    if vm['kind']=='cable_span':
        # Recover the tower elevation from the vanishing direction of its
        # verticals, then range to a fixed width beam from its apparent span.
        for u,v,width,roll,vp in vm['beam']:
            offset = _principal(vm)
            v0 = (.5-v)*h/w
            theta = math.atan2((v0+max(.032,(vp-v0)*.35))*w,f)
            q = Quaternion((1.,0.,0.),math.pi-theta) @ Quaternion((0.,0.,1.),-roll)
            ray = Vector(((u-.5+offset)*w/f,(.5-v)*h/f,-1.))
            yield -(q @ ray)*(16*f/(width*w)),q
    else:
        pitch = -.17 if vm['kind']=='ridge_pan' else (-.46 if vm['down'] else -.015)
        for dx,dy,roll in vm['pan']:
            q = Quaternion((0.,0.,1.),dx/f) @ Quaternion((1.,0.,0.),math.pi*.5+pitch+dy/f)
            yield Vector((0.,0.,1.65)),q @ Quaternion((0.,0.,1.),max(-.11,min(.11,.19*roll)))


class _Set:
    def __init__(self,scene,shot,w,h,poses):
        self.scene,self.shot,self.w,self.h = scene,shot,w,h
        self.vm = shot['view_motion']
        self.poses = poses
        self.f = self.vm['focal']
        self.materials = {}
        self.light = (.67,.71,.74)
        self.dark = (.09,.122,.135)
        self.mid = (.24,.30,.32)
        self.red = (.38,.066,.07)

    def sample(self,i,u,v,d):
        from mathutils import Vector
        p,q = self.poses[i]
        return p+q @ Vector(((u-.5)*self.w/self.f,(.5-v)*self.h/self.f,-1.))*d

    def piece(self,label,p,size,color,rounded=False):
        if color not in self.materials:
            self.materials[color] = solid_material(label,(*color,1.))
        return st._new_piece(self.scene,self.shot,label,self.vm['kind'],p,
                             size,self.materials[color],round_edge=rounded)

    def span(self,label,a,b,thick,color,rounded=False):
        obj = self.piece(label,(a+b)*.5,(thick,thick,(b-a).length),color,rounded)
        obj.rotation_euler = (b-a).to_track_quat('Z','Y').to_euler()
        return obj

    def surface(self,label,lines,color):
        obj = self.piece(label,(0.,0.,0.),(1.,1.,1.),color)
        mesh = obj.data
        mesh.clear_geometry()
        # Lines run from the far boundary towards the camera.
        mesh.from_pydata([v for pair in lines for v in pair],[],
                         [(i,i+2,i+3,i+1) for i in range(0,2*len(lines)-2,2)])
        mesh.update()

    def bridge(self):
        from mathutils import Vector
        self.piece('天空',(0.,0.,55.),(480.,480.,1.),(.58,.67,.71))
        self.piece('横梁',(0.,0.,0.),(16.,1.2,1.05),self.light)
        for side in (-1,1):
            x = side*8.
            self.piece('桥柱',(x,0.,-45.),(1.68,2.12,96.),self.light)
            self.piece('柱顶',(x,0.,2.5),(1.96,2.48,2.2),self.mid)
            for lane in (-1,1):
                for j in range(10):
                    self.span('斜拉索',Vector((x,1.1*lane,1.7-j*.28)),
                              Vector((x,-lane*(-17.-10.*j),-91.)),.105,self.dark,True)

    def tower(self):
        from mathutils import Vector
        samples = self.vm['blocks']
        if len(samples)<3:
            return
        # Only integrate sustained observations with a stable 3-D bearing.
        pts = np.array([tuple(self.sample(i,x,y,1.)) for i,x,y,_,_ in samples])
        counts = (np.linalg.norm(pts[:,None]-pts[None,:],axis=2)<.07).sum(0)
        if counts.max()<3:
            return
        i,x,y,sx,sy = samples[int(np.flatnonzero(counts==counts.max())[-1])]
        d = 21. if self.vm['kind']=='ridge_pan' else 18.
        scale = self.w*d/self.f
        width = sx*scale
        height = max(sy*scale*self.h/self.w,width*.84)
        center = self.sample(i,x,y,d)-Vector((0.,0.,height*.5))
        yaw = (self.poses[i][1] @ Vector((1.,0.,0.))).to_2d()
        angle = math.atan2(yaw.y,yaw.x)
        for z,depth,span,col in ((-.08,.94,.88,(.054,.117,.31)),(.49,.12,.99,self.light),
                                 (.32,.12,.90,self.dark),(-.1,.12,.90,self.dark)):
            obj = self.piece('观察塔',center+Vector((0.,0.,z*height)),
                             (span*width,span*.66*width,height*depth),col)
            obj.rotation_euler.z = angle
        self.piece('塔基',center-Vector((0.,0.,13.+height*.5)),(width*.56,width*.56,26.),self.mid)

    def forest(self,points):
        from mathutils import Vector
        for i,p in enumerate(points):
            p = p-Vector((0.,0.,.33))
            ht = 4.9+1.5*math.sin(i*1.76)+1.9*math.sin(i*.4)
            self.span('树干',p,p+Vector((0.,0.,ht)),.22,self.dark,True)
            self.piece('树冠',p+Vector((0.,0.,ht*.88)),(1.7,1.7,ht*1.2),
                       self.dark if i%3 else self.mid,True)

    def slope(self):
        from mathutils import Vector
        points = self.vm['edges']
        down = self.vm['down']
        lines = []
        for (y,x,r),depth in zip(points,np.geomspace(72.,23.,len(points))):
            lines.append([self.sample(0,u,y,depth) for u in (x,r)])
        if not down:
            left,right = lines[0]
            axis = left+(right-left)*.16
            half = (right-left)*.088
            top = axis+Vector((-2.,19.,13.))
            self.surface('坡顶滑道',[(top-half,top+half),(axis-half,axis+half)],self.light)
            self.span('起点',top-half,top+half,1.4,self.mid)
            self.span('坡道支撑',top,top-Vector((0.,0.,21.)),1.1,self.mid)
            for side in (-1,1):
                self.span('护栏',axis+side*half,top+side*half,.36,self.dark)
        else:
            lines.append([self.sample(0,u,1.2,9.) for u in (-.56,1.38)])
        self.surface('坡面',lines,self.light)
        self.piece('远景',(0.,124.,1.),(320.,1.,190.),(.49,.53,.58))
        for side in (0,1):
            sign = 2*side-1
            edge = [row[side] for row in lines]
            outer = [p+Vector((sign*51.,0.,-.8)) for p in edge]
            self.surface('坡侧',list(zip(edge,outer)) if side else list(zip(outer,edge)),(.45,.49,.55))
            trees = []
            for a,b in zip(edge,edge[1:]):
                self.span('赛道边界',a,b,.24,self.red)
                self.span('立柱',a,a+Vector((0.,0.,1.)),.19,self.dark)
                if down and b.y<13.:
                    continue
                for i in range(4):
                    p = a.lerp(b,i/4)+Vector((sign*(2.8+i%2*2.5),0.,0.))
                    trees.append(p)
            self.forest(trees)
        for l,r in lines[1:-1]:
            dz = Vector((0.,0.,.014))
            self.span('距离标记',l+dz,r+dz,.045,self.mid)
        self.tower()

    def pan(self):
        from mathutils import Vector
        # Merge screen detections in world angle, so that a landmark remains
        # fixed as it leaves and re-enters the frame.
        points = [self.sample(i,x,y,1.)-self.poses[i][0] for i,x,y in self.vm['rails']]
        raw = np.asarray([(math.atan2(-p.x,p.y),p.z/math.hypot(p.x,p.y)) for p in points])
        lo,hi = raw[:,0].min(),raw[:,0].max()
        # Extend the observed fixed fence on the starting side through the
        # close actor's occlusion. Keep the opposite edge open to the valley.
        if self.vm['pan'][-1][0]>0:
            lo = min(-.47,lo)
        else:
            hi = max(.47,hi)
        angles = np.arange(lo,hi,.055)
        if len(angles)<3:
            return
        z = [np.median(raw[np.abs(raw[:,0]-a).argsort()[:7],1]) for a in angles]
        z = np.convolve(np.pad(z,1,mode='edge'),[.24,.52,.24],mode='valid')
        edge,forest,bank = [],[],[]
        eye = self.poses[0][0]
        for a,s in zip(angles,z):
            d = Vector((-math.sin(a),math.cos(a),float(s)))
            p = eye+d*25.
            near = eye+d*6.-Vector((0.,0.,3.8))
            edge.append(p)
            bank.append([near,p])
            forest.append(eye+28.*d)
        self.surface('雪坡',bank,self.light)
        for a,b in zip(edge,edge[1:]):
            dz = Vector((0.,0.,.31))
            self.span('防护栏',a+dz,b+dz,.62,self.red)
            self.span('防护索',a+3*dz,b+3*dz,.07,self.light)
        self.forest(forest)
        self.tower()
        self.piece('山谷',(0.,0.,-24.),(510.,510.,2.),(.52,.55,.59))
        # Background beyond the ridge is visible when the camera clears the turn.
        q = self.poses[-1][1]
        axis = q @ Vector((0.,0.,-1.))
        axis.z = 0.
        center = axis.normalized()*110.
        hill = self.piece('远景山脊',center,(220.,.9,12.),(.31,.36,.44))
        hill.rotation_euler.z = math.atan2(-axis.x,axis.y)
        self.piece('天空',center*1.18,(280.,1.,240.),(.63,.69,.75)).rotation_euler.z = hill.rotation_euler.z


def _place(scene,rig,row,geo):
    """Reframe only the cropped, ungrounded principal on its native FK rig."""
    from mathutils import Vector,Quaternion,Matrix
    first = geo.shot['first']+1
    head = geo.vm.get('head')
    for curve in st._curves(rig):
        if curve.data_path not in ('hide_render','hide_viewport'):
            curve.keyframe_points.clear()
    rig.delta_location = (0.,0.,0.)
    rig.rotation_mode = 'QUATERNION'
    bones = rig.pose.bones
    for bone in bones:
        bone.matrix_basis = Matrix.Identity(4)
    bind = Vector(rig['octap_previs_head_center'])
    skull = bones['head']
    rest = skull.bone.matrix_local.to_quaternion()
    skull.rotation_mode = 'QUATERNION'
    if not head:
        x,y,r,b = row['box']
        side = 1 if x+r>geo.w else -1
        head = [[(x+r)/geo.w*.5,(y+.18*(b-y))/geo.h,.085,0.]]*len(geo.poses)
    else:
        side = 0
    count = len(head)
    for i in st._simple_keys([[i,*p] for i,p in enumerate(head)],.0025):
        x,y,radius,yaw = head[i]
        depth = .133*geo.f/(geo.h*radius)
        target = geo.sample(i,x,y,depth)
        p,q = geo.poses[i]
        view = q @ Vector((1.,0.,0.))
        facing = math.atan2(view.y,view.x)
        if side:
            facing += side*(math.pi-.55)
        else:
            facing -= math.atan2((x-.5)*geo.w,geo.f)
        turn = max(-1.08,min(1.08,yaw*.78))
        rot = Quaternion((0.,0.,1.),facing+yaw-turn)
        delta = Quaternion((0.,0.,1.),turn)
        pivot = skull.bone.head_local
        rig.location = target-rot @ (pivot+delta @ (bind-pivot))
        rig.rotation_quaternion = rot
        skull.rotation_quaternion = rest.inverted() @ delta @ rest
        frame = int(first+i)
        rig.keyframe_insert('location',frame=frame)
        rig.keyframe_insert('rotation_quaternion',frame=frame)
        skull.keyframe_insert('rotation_quaternion',frame=frame,group='head')
    st._visible(rig,first,first+count-1)
    _linear(rig)


def install(scene,shot,actors,cam,w,h,fps):
    from mathutils import Quaternion
    from .previs_court_stage import _independent
    from .previs_prop_scene import _locked
    vm = shot.get('view_motion')
    if not vm or len(actors)!=len(shot.get('actors',())):
        return
    first = shot['first']+1
    scene.frame_set(first)
    sid = str(shot['id'])
    floor,_ = st._ground(scene,sid)
    if not floor or not _independent(scene,shot,cam,floor,actors,_locked):
        return
    if any(not r.get('octap_previs_head_center') or any(b.constraints for b in r.pose.bones)
           for r,_ in actors):
        return
    poses = list(_path(vm,w,h))
    if len(poses)!=shot['end']-shot['first']:
        return
    for ob in scene.objects:
        if ob==floor or (str(ob.get('octap_blockout_shot',''))==sid and ob.get('octap_blockout_kind')=='HULL'):
            ob.animation_data_clear()
            ob.hide_render = ob.hide_viewport = True
    cam.animation_data_clear()
    cam.data.animation_data_clear()
    cam.rotation_mode = 'QUATERNION'
    cam.delta_location = (0.,0.,0.)
    cam.delta_rotation_quaternion = Quaternion()
    cam.data.type = 'PERSP'
    cam.data.sensor_fit = 'HORIZONTAL'
    cam.data.clip_start = .035
    cam.data.clip_end = max(cam.data.clip_end,400.)
    cam.data.shift_x = _principal(vm) if vm['kind']=='cable_span' else 0.
    cam.data.shift_y = 0.
    cam.data.lens = vm['focal']*cam.data.sensor_width/w
    keys = st._simple_keys([[i,*p,*(q[j]*80. for j in range(4))] for i,(p,q) in enumerate(poses)],.026)
    for i in keys:
        loc,rot = poses[i]
        cam.location = loc
        cam.rotation_quaternion = rot
        cam.keyframe_insert('location',frame=int(first+i))
        cam.keyframe_insert('rotation_quaternion',frame=int(first+i))
    _linear(cam)
    geo = _Set(scene,shot,w,h,poses)
    if vm['kind']=='cable_span':
        geo.bridge()
    elif vm['kind']=='ridge_pan':
        geo.pan()
    else:
        geo.slope()
    for rig,row in actors:
        _place(scene,rig,row,geo)
    scene.frame_set(first)
    return dict(changed=True,actor=vm['actor'],shot=sid,kind=vm['kind'],camera_keys=len(keys))
