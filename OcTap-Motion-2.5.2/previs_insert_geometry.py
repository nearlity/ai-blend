"""Editable three-dimensional close-up proxies in the original camera coordinates."""
import math
import numpy as np


def validate(plan, count):
    """Guard both scene assembly and cached reopens against truncated motion."""
    w,h = plan['size']
    shapes,tracks = plan['shapes'],plan['tracks']
    if not (48<=min(w,h)<=max(w,h)<=480 and len(shapes)<=512 and 1<=len(tracks)<=(31 if plan.get('manipulation') else 1)):
        raise ValueError('特写范围无效')
    for item in shapes:
        params = np.array([*item['center'],*item['size'],item['angle'],item['tone']],float)
        if (item['kind'] not in ('base','box','disk') or params.shape!=(6,)
                or not np.isfinite(params).all() or min(item['size'])<=0
                or np.abs(params).max()>4*max(w,h) or not 0<=item['tone']<=1):
            raise ValueError('局部接触面无效')
    if any(t['kind']=='shaft' for t in tracks):
        if (not plan.get('manipulation') or shapes or [t['kind'] for t in tracks]!=['block','shaft']
                or any(t['start']!=0 or len(t['points'])!=count for t in tracks)):
            raise ValueError('持物轨迹不完整')
    for track in tracks:
        a = np.asarray(track['points'],float)
        shape = {'block':(5,), 'shaft':(5,), 'sweep':(48,4,2), 'sheet':(48,4,2)}.get(track['kind'])
        if (not shape or a.ndim<2 or a.shape[1:]!=shape or not np.isfinite(a).all()
                or type(track['start']) is not int or not 0<=track['start']<track['start']+len(a)<=count
                or abs(a).max()>2*max(w,h) or (shape==(5,) and np.min(a[:,4])<=0)):
            raise ValueError('局部运动轨迹无效')


def _box(n=4):
    if n==4:
        ring = [(-.5,-.5),(.5,-.5),(.5,.5),(-.5,.5)]
    else:
        ring = [(.5*math.cos(a),.5*math.sin(a)) for a in np.arange(n)*2*math.pi/n]
    vertices = [(x,y,z) for z in (-.5,.5) for x,y in ring]
    faces = [tuple(reversed(range(n))),tuple(range(n,2*n))]
    faces.extend((i,(i+1)%n,n+(i+1)%n,n+i) for i in range(n))
    return vertices,faces


def _loft(rows, unit, origin, distance):
    # Join neighbouring measured intervals only where the boundaries agree.
    # Shared boundaries use identical endpoints. Split/merge events leave the
    # unobserved gap empty rather than inflating a single bounding box.
    h,w = origin
    bands,slots = rows.shape[:2]
    step = h/bands
    edges = np.repeat(rows[:,:,None,:],2,axis=2)
    for line in range(bands-1):
        a,b = rows[line],rows[line+1]
        overlap = np.minimum(a[:,None,1],b[:,1])-np.maximum(a[:,None,0],b[:,0])
        for i,j in zip(*np.where(overlap>0)):
            if ((overlap[i]>0).sum()==1 and (overlap[:,j]>0).sum()==1
                    and np.max(abs(a[i]-b[j]))<step*4):
                edges[line,i,1] = edges[line+1,j,0] = .5*(a[i]+b[j])
    verts = np.empty((bands,slots,2,4,3),float)
    for layer in (0,1):
        verts[:,:,layer,:,0] = edges[:,:,[1,1,0,0],[0,1,1,0]]
        y = (np.arange(bands)[:,None,None]+np.array([1,1,0,0]))*step
        verts[:,:,layer,:,1] = y
        verts[:,:,layer,:,2] = -distance+layer*unit*step*1.8
    verts[...,0] = (verts[...,0]-w[0])*unit
    verts[...,1] = (w[1]-verts[...,1])*unit
    return verts.reshape(-1,3)


def _keys(samples, error):
    """Maximum deviation from linear motion in source pixels."""
    keep = {0,len(samples)-1}
    todo = [(0,len(samples)-1)]
    while todo:
        a,b = todo.pop()
        if b-a<=1:
            continue
        pred = np.linspace(samples[a],samples[b],b-a+1)
        delta = np.linalg.norm(pred-samples[a:b+1],axis=1)
        i = int(delta.argmax())
        if delta[i]>error:
            keep.add(a+i)
            todo.extend(((a,a+i),(a+i,b)))
    return sorted(keep)


def add(scene,shot,calibration,width,height):
    import bpy
    from mathutils import Matrix,Vector
    from .compat import solid_material,action_curves
    from .previs_scene import _visibility
    plan = shot['local_motion']
    w,h = plan['size']
    first,last = int(shot['first'])+1,int(shot['end'])+1
    intrinsics = calibration['intrinsics']
    focal = float(intrinsics[0,0])*w/width
    cx,cy = float(intrinsics[0,2])*w/width,float(intrinsics[1,2])*h/height
    start = Matrix(calibration['camera_to_world'][0].tolist())
    rotation = start.to_quaternion()
    # World-space coordinates, no texture, image plane or link to the input file.
    distance = max(.20,min(.70,.32*focal/w))
    unit = distance/focal
    palette = {}

    def make(label,verts,faces,color,lo=first,hi=last):
        name = f"镜头 {shot['id']} · {label}"
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(verts,[],faces)
        mesh.update()
        obj = bpy.data.objects.new(name,mesh)
        scene.collection.objects.link(obj)
        obj.rotation_mode = 'QUATERNION'
        obj.matrix_world = start
        obj['octap_previs_partial'] = True
        if color not in palette:
            palette[color] = solid_material('近景 · '+label,(*color,1))
        mesh.materials.append(palette[color])
        _visibility([obj],lo,hi)
        return obj

    def locate(x,y,z):
        return start @ Vector(((x-cx)*z/focal,(cy-y)*z/focal,-z))

    def linear(owner):
        if owner.animation_data and owner.animation_data.action:
            for curve in action_curves(owner.animation_data.action):
                if curve.data_path not in ('hide_render','hide_viewport'):
                    for k in curve.keyframe_points:
                        k.interpolation = 'LINEAR'

    box,faces = _box()
    disk,cap = _box(32)
    def shape(label,p,size,angle,z,thickness,color,round_face=False):
        obj = make(label,disk if round_face else box,cap if round_face else faces,color)
        obj.location = locate(*p,z)
        obj.rotation_quaternion = rotation @ Matrix.Rotation(-math.radians(angle),3,'Z').to_quaternion()
        obj.scale = (size[0]*z/focal,size[1]*z/focal,thickness)
        return obj

    shape('近景背景',(w/2,h/2),(w*1.4,h*1.4),0,distance+unit*20,unit*2,(.31,.34,.36))
    layer = 0
    for item in plan['shapes']:
        kind = item['kind']
        tone = .07+.72*float(item['tone'])
        if kind=='disk':
            layer+=1
        z = distance+unit*({'base':4,'box':0,'disk':-layer}[kind])
        if plan.get('manipulation') and kind=='box' and item['tone']<.12:
            z -= 4*unit
        shape({'base':'承托面','box':'表面分块','disk':'圆形标记'}[kind],item['center'],
              item['size'],item['angle'],z,unit*{'base':4,'box':3.8,'disk':.85}[kind],
              (tone*.94,tone*.97,tone),kind=='disk')

    if plan['tracks'][-1]['kind']=='shaft':
        # Fixed dimensions for both solids. Use the apparent arm width for
        # perspective, keeping the front of the arm tangent to the cylinder.
        arm,shaft = [np.asarray(t['points'],float) for t in plan['tracks']]
        depth = distance*np.clip(np.min(arm[:,4])/arm[:,4],.55,1.)
        diameter = float(np.median(shaft[:,4]*depth/focal))
        arm_width = float(np.median(arm[:,4]*depth/focal))
        thickness = min(.65*arm_width,.15*distance)
        depth -= thickness
        rod,ends = _box(16)
        # Rotate the primitive's long axis from Z to X in the local mesh.
        rod = [(z,y,-x) for x,y,z in rod]
        for tube,points in ((False,arm),(True,shaft)):
            obj = (make('近景持物',rod,ends,(.78,.65,.41)) if tube else
                   make('近景前臂',box,faces,(.038,.275,.56)))
            z = depth-diameter*.5 if tube else depth+thickness*.5
            span = np.linalg.norm(points[:,:2]-points[:,2:4],axis=1)*z/focal
            width_m = diameter if tube else arm_width
            # The measured endpoint can run out of the frame during a swing.
            length = float(np.max(span))+(0 if tube else arm_width)
            obj.scale = (length,width_m,diameter if tube else thickness)
            prior = None
            for i in _keys(np.column_stack((points[:,:4],depth/unit)),.85):
                x,y,u,v,_ = points[i]
                angle = math.atan2(y-v,u-x)
                q = rotation @ Matrix.Rotation(angle,3,'Z').to_quaternion()
                if prior is not None and prior.dot(q)<0:
                    q.negate()
                prior = q.copy()
                obj.rotation_quaternion = q
                if tube:
                    obj.location = locate(x,y,z[i])+q@Vector((length*.5,0,0))
                else:
                    obj.location = locate(u,v,z[i])-q@Vector((length*.5-diameter*.5,0,0))
                for prop in ('location','rotation_quaternion'):
                    obj.keyframe_insert(prop,frame=first+i)
            linear(obj)
        return

    for track in plan['tracks']:
        begin = first+track['start']
        points = np.asarray(track['points'],float)
        if track['kind']=='block':
            # The foreground arm extends out of the crop. Its distal end is
            # the measured contact, its length stays fixed while it moves.
            obj = make('近景前臂',box,faces,(.038,.275,.56),begin,begin+len(points))
            width_px = float(np.median(points[:,4]))
            length = 1.20*max(np.linalg.norm(points[:,:2]-points[:,2:4],axis=1))+width_px
            thick = width_px*.72*unit
            obj.scale = (length*unit,width_px*unit,thick)
            clearance = max(7,h/48*1.9) if plan.get('manipulation') else 2
            prior = None
            for i in _keys(points[:,:4],1.25):
                x,y,u,v,_ = points[i]
                angle = math.atan2(y-v,u-x)
                q = rotation @ Matrix.Rotation(angle,3,'Z').to_quaternion()
                if prior is not None and prior.dot(q)<0:
                    q.negate()
                prior = q.copy()
                obj.rotation_quaternion = q
                obj.location = locate(u,v,distance-thick*.5-unit*clearance)-q@Vector((length*unit*.5,0,0))
                for prop in ('location','rotation_quaternion'):
                    obj.keyframe_insert(prop,frame=begin+i)
            linear(obj)
        else:
            # A foreground solid, independently editable from the background.
            # Absolute shape keys retain changing occlusions and disappearances
            # without creating or deleting a scene object on every exposure.
            faces3d = [tuple(8*j+k for k in face)
                       for j in range(points.shape[1]*points.shape[2]) for face in faces]
            sheet = track['kind']=='sheet'
            z = distance if sheet else distance*.84
            def profile(row):
                return _loft(row,z/focal,(h,(cx,cy)),z)
            for offset in range(0,len(points),360):
                batch = points[offset:offset+360]
                obj = make('操作面' if sheet else '前景道具',profile(batch[0]).tolist(),faces3d,
                           (.62,.73,.77) if sheet else (.085,.135,.18),
                           begin+offset,begin+offset+len(batch))
                base = obj.shape_key_add(name='初始轮廓',from_mix=False)
                keys = obj.data.shape_keys
                keys.use_relative = False
                for i,section in enumerate(batch):
                    key = base if not i else obj.shape_key_add(name='轮廓 '+str(begin+offset+i),from_mix=False)
                    if i:
                        key.data.foreach_set('co',profile(section).astype('float32').ravel())
                    key.interpolation = 'KEY_LINEAR'
                    if i in (0,len(batch)-1):
                        keys.eval_time = key.frame
                        keys.keyframe_insert('eval_time',frame=begin+offset+i)
                linear(keys)
