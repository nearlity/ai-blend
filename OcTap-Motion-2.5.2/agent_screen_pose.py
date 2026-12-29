"""Fit a generated FK Action to measured source-image targets on a single shot."""
import bisect
import math
import uuid

import numpy as np
from mathutils import Quaternion, Vector

from . import agent_animation, agent_camera, agent_previs_review, previs_pose_session, previs_retake
from .compat import action_curves
from .agent_default_review import LIMB_CHAINS as CHAINS


BENDS = {side+joint: CHAINS[side+end] for side in ('left_', 'right_')
         for joint,end in (('elbow','hand'), ('knee','foot'))}
UPPER = ('spine', 'upper_chest', 'head')
EDGES = {'LEFT': (0,-1), 'RIGHT': (0,1), 'TOP': (1,-1), 'BOTTOM': (1,1)}


def _number(x):
    return type(x) is int or type(x) is float and math.isfinite(x)


def _read(spec, size):
    allowed = {'actor', 'shot', 'first', 'last', 'coordinates', 'source_size',
               'keys', 'preserve_lower_body', 'fade'}
    if not isinstance(spec, dict) or set(spec)-allowed:
        raise ValueError('屏幕姿势修整参数无效')
    mode = spec.get('coordinates', 'NORMALIZED')
    if mode not in ('PIXELS', 'NORMALIZED'):
        raise ValueError('请选择像素或归一化坐标')
    if mode == 'PIXELS' or 'source_size' in spec:
        supplied = spec.get('source_size')
        if not isinstance(supplied, list) or len(supplied)!=2 or any(type(n)!=int for n in supplied) or tuple(supplied)!=size:
            raise ValueError('像素尺寸须与当前原片一致，请按原片尺寸换算坐标')
    first, last, fade = spec.get('first'), spec.get('last'), spec.get('fade', 3)
    if (any(type(n)!=int for n in (first,last,fade)) or not 1<=first<=last
            or last-first>=600 or not 0<=fade<=120):
        raise ValueError('请选择 1–600 帧且过渡不超过 120 帧')
    protect = spec.get('preserve_lower_body', True)
    if type(protect)!=bool:
        raise ValueError('锁定下肢须为开关')
    keys = spec.get('keys')
    if not isinstance(keys, list) or not 1<=len(keys)<=64:
        raise ValueError('需要 1–64 个原片目标帧')
    previous = first-1
    result = {}
    unit = size if mode=='PIXELS' else (1.,1.)
    for row in keys:
        if not isinstance(row,dict) or set(row)-{'frame','head',*CHAINS,*BENDS} or len(row)<2:
            raise ValueError('每一帧须有可见关节的原片目标')
        frame = row.get('frame')
        if type(frame)!=int or not previous<frame<=last:
            raise ValueError('目标帧须在区间内且严格递增')
        previous = frame
        for name in set(row)-{'frame'}:
            point = row[name]
            width = None
            edge = None
            if isinstance(point,dict):
                confidence = point.get('confidence',1.)
                if not _number(confidence) or not 0<=confidence<=1:
                    raise ValueError('原片关节置信度须在 0 到 1 之间')
                if point.get('observation','VISIBLE') not in ('VISIBLE','CROPPED'):
                    raise ValueError('请选择原片可见关节或局部裁剪')
                point = {k:v for k,v in point.items() if k not in ('confidence','observation')}
            if name=='head':
                if not isinstance(point,dict) or set(point)-{'xy','width','edge'} or 'xy' not in point:
                    raise ValueError('头部目标须提供 xy，可选头宽 width')
                if 'edge' in point:
                    edge = point['edge']
                    if not isinstance(edge, str) or edge not in EDGES:
                        raise ValueError('请选择头部出画边')
                if 'width' in point:
                    width = point['width']
                    if not _number(width) or not 0<width<=unit[0] or width*size[0]/unit[0]<2:
                        raise ValueError('头宽须介于 2 个原片像素和画面宽度之间')
                    width /= unit[0]
                point = point['xy']
            elif isinstance(point,dict):
                if 'xy' not in point or set(point)-{'xy','edge'} or ('edge' in point and point['edge'] not in tuple(EDGES)):
                    raise ValueError('出画关节须指定 xy 与出画边')
                edge,point = point.get('edge'),point['xy']
            if not isinstance(point,list) or len(point)!=2 or not all(_number(v) for v in point):
                raise ValueError('关节坐标需要两个有限数值')
            xy = np.array(point,dtype=float)/unit
            if edge:
                axis,sign = EDGES[edge]
                distance = -xy[axis] if sign<0 else xy[axis]-1.
                if not 0.<distance<=.5 or not 0<=xy[1-axis]<=1:
                    raise ValueError('出画关节须越过指定边，延伸范围最多为半幅')
            elif any(v<0 or v>1 for v in xy):
                raise ValueError('目标坐标须位于原片画面内，原点在左上角')
            if protect and name.endswith(('_foot','_knee')):
                raise ValueError('调整下肢目标时需要明确解除下肢保护')
            result.setdefault(name,{})[frame] = (xy,width,edge)
    return first,last,fade,protect,result


class Projection:
    def __init__(self, scene, camera):
        self.world = camera.matrix_world.normalized()
        self.view = self.world.inverted()
        corners = camera.data.view_frame(scene=scene)
        self.left = min(p.x for p in corners)
        self.top = max(p.y for p in corners)
        self.span_x = max(p.x for p in corners)-self.left
        self.span_y = self.top-min(p.y for p in corners)
        self.unit = -corners[0].z if camera.data.type=='PERSP' else None
        self.near = max(.001, camera.data.clip_start)
        self.far = camera.data.clip_end

    def unproject(self, xy, depth):
        scale = depth/self.unit if self.unit else 1.
        return self.world @ Vector(((self.left+xy[0]*self.span_x)*scale,
                                    (self.top-xy[1]*self.span_y)*scale, -depth))

    def project(self, world):
        a = self.view @ world
        depth = -a.z
        if depth<=self.near:
            raise ValueError('目标部位位于镜头后方或近裁剪面内')
        scale = self.unit/depth if self.unit else 1.
        return np.array([(a.x*scale-self.left)/self.span_x,
                         (self.top-a.y*scale)/self.span_y]), depth


class Head:
    """The same head-weight threshold as the generated rig, including its actual shape."""
    def __init__(self, scene, rig):
        head = rig.data.bones['head']
        points = []
        for mesh in scene.objects:
            if mesh.type!='MESH' or mesh.find_armature()!=rig:
                continue
            group = mesh.vertex_groups.get('head')
            if group is None:
                continue
            matrix = head.matrix_local.inverted() @ rig.matrix_world.inverted() @ mesh.matrix_world
            points.extend(tuple(matrix@v.co) for v in mesh.data.vertices
                          if any(w.group==group.index and w.weight>.5 for w in v.groups))
        if len(points)<4:
            raise ValueError('当前角色缺少可测量的头部蒙皮')
        self.points = np.array(points)
        self.center = Vector(self.points.mean(axis=0))

    def bounds(self, rig, pr):
        world = rig.matrix_world @ rig.pose.bones['head'].matrix
        mat = np.asarray(pr.view@world)
        pts = self.points @ mat[:3,:3].T+mat[:3,3]
        depth = -pts[:,2]
        if np.min(depth)<=pr.near:
            raise ValueError('头部被近裁剪面截断，无法校准头宽')
        scale = pr.unit/depth if pr.unit else 1.
        xs = (pts[:,0]*scale-pr.left)/pr.span_x
        ys = (pr.top-pts[:,1]*scale)/pr.span_y
        return np.array([xs.min(),ys.min(),xs.max(),ys.max()])

    def measure(self, rig, pr):
        bounds = self.bounds(rig,pr)
        center = rig.matrix_world @ rig.pose.bones['head'].matrix @ self.center
        return .5*(bounds[:2]+bounds[2:]), float(bounds[2]-bounds[0]), center, pr.project(center)[1]

    def jacobian(self,rig,pr,chain,include_width):
        """Screen derivatives for small FK rotations about the two torso pivots."""
        basis = np.asarray(rig.pose.bones['head'].matrix)
        local = self.points @ basis[:3,:3].T+basis[:3,3]
        camera = np.asarray(pr.view@rig.matrix_world)
        xyz = local@camera[:3,:3].T+camera[:3,3]
        depth = -xyz[:,2]
        scale = pr.unit/depth if pr.unit else np.ones_like(depth)
        x,y = xyz[:,0]*scale, xyz[:,1]*scale
        support = [x.argmin(),x.argmax(),y.argmin(),y.argmax()]
        pts,xyz,d,s = local[support],xyz[support],depth[support],scale[support]
        def partial(bone,axis):
            delta = np.cross(axis,pts-np.array(bone.head))@camera[:3,:3].T
            projected = delta[:,:2].copy()
            if pr.unit:
                projected += xyz[:,:2]*(delta[:,2]/d)[:,None]
            projected *= s[:,None]/[pr.span_x,-pr.span_y]
            column = [np.mean(projected[:2,0]),np.mean(projected[2:,1])]
            if include_width:
                column.append(projected[1,0]-projected[0,0])
            return column
        return np.array([partial(b,axis) for b in chain for axis in np.eye(3)]).T


def _measure(rig, pr, name, head):
    if name=='head':
        return head.measure(rig,pr)
    bone = BENDS[name][1] if name in BENDS else name
    pos = rig.matrix_world@rig.pose.bones[bone].head
    xy,depth = pr.project(pos)
    return xy,None,pos,depth


def assess(context, rig, spec, data=None):
    """Re-evaluate saved source anchors against the keyed candidate, including on Apply."""
    from .agent_api import _current_result
    scene = context.scene
    if data is None:
        _,data = _current_result(scene)
    size = np.array([data['width'],data['height']])
    _first,_last,_fade,_protect,targets = _read(spec,tuple(size))
    render = scene.render
    aspect = render.resolution_x*render.pixel_aspect_x/(render.resolution_y*render.pixel_aspect_y)
    if abs(aspect*size[1]/size[0]-1.)>.01:
        raise ValueError('当前渲染画幅与原片不同，请恢复原片画幅')
    _,shot = agent_previs_review.shot_for(data,str(spec['shot']))
    lo,hi,marker = agent_camera._range(scene,shot)
    old,sub,camera = scene.frame_current,scene.frame_subframe,scene.camera
    tolerance = max(3.,.02*size[1])
    head = Head(scene,rig) if 'head' in targets else None
    rows = []
    try:
        for key in spec['keys']:
            frame = key['frame']
            scene.frame_set(frame)
            in_shot = lo<=frame<=hi and scene.camera==marker.camera and not rig.hide_render
            pr = Projection(scene,marker.camera) if in_shot else None
            for name in sorted(set(key)-{'frame'}):
                xy,width,edge = targets[name][frame]
                params = key[name] if isinstance(key[name],dict) else {}
                confidence = params.get('confidence')
                at_border = np.min(np.minimum(xy,1.-xy)*size)<=.5
                cropped = params.get('observation')=='CROPPED' or (at_border and not edge)
                if confidence is not None and confidence<.65:
                    evidence = 'low_confidence'
                elif edge:
                    evidence = 'offscreen_edge'
                else:
                    evidence = 'cropped' if cropped else 'visible'
                row = dict(frame=frame,target=name,evidence=evidence,confidence=confidence,
                           requested_px=(xy*size).tolist(),status='unverified')
                rows.append(row)
                if not pr:
                    row.update(status='failed',reason='镜头或角色不可见')
                    continue
                try:
                    got,breadth,_,depth = _measure(rig,pr,name,head)
                except ValueError as exc:
                    row.update(status='failed',reason=str(exc))
                    continue
                if not np.all(np.isfinite(got)) or not pr.near<depth<pr.far:
                    row.update(status='failed',reason='关节超出相机深度范围')
                    continue
                row['projected_px'] = (got*size).tolist()
                if evidence in ('low_confidence','cropped'):
                    continue
                if edge:
                    axis,sign = EDGES[edge]
                    outside = got[axis]<0. if sign<0 else got[axis]>1.
                    row.update(edge=edge,status='passed' if outside else 'failed')
                    continue
                residual = float(np.linalg.norm((got-xy)*size))
                passed = residual<=tolerance and np.all((got>=0.) & (got<=1.))
                row.update(residual_px=residual,tolerance_px=float(tolerance))
                if width is not None:
                    width_error = abs(breadth-width)*size[0]
                    width_limit = max(2.,min(tolerance,width*size[0]*.12))
                    row.update(width_residual_px=float(width_error),width_tolerance_px=float(width_limit))
                    passed = passed and width_error<=width_limit
                row['status'] = 'passed' if passed else 'failed'
    finally:
        scene.frame_set(old,subframe=sub)
        if scene.camera!=camera:
            scene.camera=camera
    supported = {r['target'] for r in rows if r['status']=='passed'}
    missing = sorted(set(targets)-supported)
    return dict(scope='requested_keyframes_only',targets=rows,unsupported_targets=missing,
                can_apply=bool(rows) and all(r['status']=='passed' for r in rows))


def _pose_target(rig, pr, chain, xy, depth):
    """Pick the closest usable depth on the camera ray inside the chain's reach."""
    inv = rig.matrix_world.inverted()
    a,b,c = (bone.head for bone in chain)
    reach = max(1.e-6,(b-a).length+(c-b).length-1.e-6)
    start = inv@pr.unproject(xy,pr.near*1.01)
    preferred = inv@pr.unproject(xy,max(pr.near*1.02,depth))
    direction = (inv@pr.unproject(xy,pr.near+1.)-start).normalized()
    center = (a-start).dot(direction)
    radial = (start+direction*center-a).length_squared
    spread = math.sqrt(max(0.,reach*reach-radial))
    along = max(0.,min(center+spread,max(center-spread,(preferred-start).dot(direction))))
    return start+direction*along


def _weight(f, keys, fade):
    if not fade or keys[0]<=f<=keys[-1]:
        return 1.
    t = max(0.,1.-min(abs(f-keys[0]),abs(f-keys[-1]))/(fade+1))
    return t*t*(3.-2.*t)


def _offset(f, samples, fade):
    ticks = sorted(samples)
    at = bisect.bisect_left(ticks,f)
    lo,hi = ticks[max(0,at-1)],ticks[min(at,len(ticks)-1)]
    t = min(1.,max(0.,(f-lo)/max(hi-lo,1)))
    t = t*t*(3.-2.*t)
    return ((1.-t)*samples[lo]+t*samples[hi])*_weight(f,ticks,fade)


def _solve(context,rig,chain,delta):
    if delta.length <= 1.e-6:
        return
    fixed = [(b.location.copy(),b.scale.copy()) for b in chain[:2]]
    previs_pose_session.solve_ik(context,rig,chain,delta)
    # The UI solver decomposes a full basis. This editor changes rotation channels only.
    for b,(location,scale) in zip(chain,fixed):
        b.location = location
        b.scale = scale
    context.view_layer.update()


def _fit_bend(context, rig, pr, chain, target, size, last_angle):
    """Swivel a bent limb about its endpoint line without moving the wrist or ankle."""
    upper,_,tip = chain
    start,pivot,end = (bone.head.copy() for bone in chain)
    axis = end-start
    if axis.length < 1.e-5:
        return 0.
    axis.normalize()
    center = start+axis*(pivot-start).dot(axis)
    radius = pivot-center
    if radius.length < 1.e-4:
        return 0.
    initial,_ = pr.project(rig.matrix_world@pivot)
    if np.linalg.norm((initial-target)*size)<.05:
        return 0.
    tangent = axis.cross(radius)
    view = np.asarray(pr.view@rig.matrix_world)

    def cost(degrees):
        radians = np.radians(degrees)[:,None]
        points = np.asarray(center)+np.cos(radians)*np.asarray(radius)+np.sin(radians)*np.asarray(tangent)
        view_points = points@view[:3,:3].T+view[:3,3]
        depth = -view_points[:,2]
        scale = pr.unit/np.maximum(pr.near,depth) if pr.unit else 1.
        xs = (view_points[:,0]*scale-pr.left)/pr.span_x
        ys = (pr.top-view_points[:,1]*scale)/pr.span_y
        errors = np.hypot((xs-target[0])*size[0],(ys-target[1])*size[1])
        # Favor temporal continuity where the projected circle nearly folds onto itself.
        distance = np.abs((degrees-last_angle+180.)%360.-180.)
        return np.where(depth>pr.near,errors+.025*distance+.001*np.abs(degrees),np.inf)

    angles = np.arange(-180.,180.,3.)
    coarse = angles[int(np.argmin(cost(angles)))]
    angles = coarse+np.linspace(-3.,3.,25)
    angle = float(angles[int(np.argmin(cost(angles)))])
    if abs(angle)<.1:
        return 0.
    original = upper.rotation_quaternion.copy()
    local_axis = upper.matrix.to_quaternion().inverted()@axis
    upper.rotation_quaternion = original@Quaternion(local_axis,math.radians(angle))
    context.view_layer.update()
    # Parent scaling can make a rigid rotation in armature space unattainable.
    if (tip.head-end).length > max(1.e-5,(end-start).length*1.e-4):
        upper.rotation_quaternion = original
        context.view_layer.update()
        return 0.
    return angle


def _set_head(context, rig, head, pr, xy, width, protect, limit):
    inv = rig.matrix_world.inverted()
    bones = rig.pose.bones
    root = bones['hips']
    best_error = float('inf')
    moving = [(bones[n], 'rotation_quaternion') for n in UPPER[:2]] if protect else [(root, 'location')]
    best = None
    for step in range(7 if protect else 4):
        actual,breadth,pos,depth = head.measure(rig,pr)
        error = float(np.sum((actual-xy)**2))+(0. if width is None else (breadth-width)**2)
        if error >= best_error:
            for (bone,prop),value in zip(moving,best):
                setattr(bone,prop,value)
            context.view_layer.update()
            break
        best_error = error
        best = [getattr(b,p).copy() for b,p in moving]
        if step == (6 if protect else 3) or error < 1.e-14:
            break
        if protect:
            chain = [bones[n] for n in UPPER[:2]]
            jac = head.jacobian(rig,pr,chain,width is not None)
            residual = xy-actual if width is None else np.append(xy-actual,width-breadth)
            rotation = jac.T@np.linalg.solve(jac@jac.T+.008**2*np.eye(len(residual)),residual)
            for bone,components in zip(chain,rotation.reshape(2,3)):
                axis = Vector(components)
                if axis.length>1.e-7:
                    location,scale = bone.location.copy(),bone.scale.copy()
                    previs_pose_session.rotate(context,rig,bone,Quaternion(axis.normalized(),min(axis.length,.12)))
                    bone.location,bone.scale = location,scale
            context.view_layer.update()
        else:
            target_depth = depth if width is None else max(pr.near*1.1,min(pr.far,depth*breadth/width))
            target = pr.unproject(pr.project(pos)[0]+xy-actual,target_depth)
            delta = target-pos
            if step==0 and width is not None:
                # A measured width supplies depth evidence. A distant actor can
                # require a much larger dolly than an image position alone.
                limit = max(limit,min(pr.far,1.2*delta.length+limit*.1))
            if delta.length<.0001:
                break
            if delta.length>limit:
                delta = delta.normalized()*limit
            # Convert the translated posed root to its own local channels, including any parent.
            matrix = root.matrix.copy()
            matrix.translation += inv.to_3x3()@delta
            local = rig.convert_space(pose_bone=root,matrix=matrix,from_space='POSE',to_space='LOCAL')
            root.location = local.translation
            context.view_layer.update()
            limit = max(0.,limit-delta.length)


def preview(context, spec):
    from .agent_api import _current_result
    scene = context.scene
    if scene.get(agent_animation.TRANSACTION) or scene.get(agent_camera.TRANSACTION):
        raise ValueError('请先应用或取消当前动作或相机预览')
    _,data = _current_result(scene)
    size = (data['width'],data['height'])
    first,last,fade,protect,targets = _read(spec,size)
    shot_id = spec.get('shot')
    if type(shot_id)!=int or shot_id<1 or not isinstance(spec.get('actor'),str):
        raise ValueError('请指定预演人物名称和镜头编号')
    _,shot = agent_previs_review.shot_for(data,str(shot_id))
    lo,hi,marker = agent_camera._range(scene,shot)
    if not lo<=first<=last<=hi or not scene.frame_start<=first<=last<=scene.frame_end:
        raise ValueError('屏幕修整区间不能跨镜头')
    rig = scene.objects.get(spec['actor'])
    if not rig or rig.type!='ARMATURE' or 'octap_previs_actor' not in rig:
        raise ValueError('请选择当前镜头的预演 FK 演员')
    from .agent_action_edit import require_legacy
    require_legacy(rig)
    if len(rig.users_scene)>1:
        raise ValueError('此骨架在多个场景间共享，请先建立独立演员副本')
    owner = rig.get(previs_retake.SHOT)
    if owner is None:
        vis = previs_retake._visibility_range(rig)
        if not (rig.name.startswith('镜头 '+str(shot_id)+' · ') or (vis and lo-.01<=vis[0]<=vis[1]<=hi+1.01)):
            raise ValueError('找不到该演员的原始镜头归属')
    elif str(owner)!=str(shot_id):
        raise ValueError('演员属于其他镜头')
    ad = rig.animation_data
    if (not ad or not ad.action or ad.drivers or ad.nla_tracks or rig.constraints
            or any(b.constraints for b in rig.pose.bones)):
        raise ValueError('当前演员需要具备可独立复制的 FK 动作')
    if marker.camera.data.type not in ('PERSP','ORTHO'):
        raise ValueError('当前镜头无法进行平面坐标反投影')
    if marker.camera.data.type=='ORTHO' and any(w is not None for _,w,_ in targets.get('head',{}).values()):
        raise ValueError('正交镜头的头宽不随景深改变')
    render = scene.render
    aspect = render.resolution_x*render.pixel_aspect_x/(render.resolution_y*render.pixel_aspect_y)
    if abs(aspect*size[1]/size[0]-1.)>.01:
        raise ValueError('当前渲染画幅与原片不同，请恢复原片画幅')
    channels = {n:'rotation_quaternion' for name in targets if name in CHAINS for n in CHAINS[name][:2]}
    channels.update({BENDS[n][0]:'rotation_quaternion' for n in targets if n in BENDS})
    if 'head' in targets:
        channels.update({n:'rotation_quaternion' for n in UPPER[:2]} if protect else {'hips':'location'})
    required = set(channels)|(set(targets)-BENDS.keys())|{'hips'}
    for name in targets.keys() & BENDS.keys():
        required.update(BENDS[name])
    if any(n not in rig.pose.bones for n in required):
        raise ValueError('当前人物缺少目标 FK 关节')
    if any(rig.pose.bones[n].rotation_mode!='QUATERNION' for n,p in channels.items() if p=='rotation_quaternion'):
        raise ValueError('当前 FK 动作不是四元数旋转')
    paths = {rig.pose.bones[n].path_from_id(path) for n,path in channels.items()}
    original = ad.action
    for curve in action_curves(original,ad.action_slot,require_slot=True):
        if curve.data_path in paths and (curve.modifiers or curve.mute or curve.lock):
            raise ValueError('目标动作曲线含有修改器、静音或锁定')
    old_frame,subframe = scene.frame_current,scene.frame_subframe
    token = uuid.uuid4().hex
    try:
        head = Head(scene,rig) if 'head' in targets else None
        result = _fit(context,rig,marker.camera,targets,head,channels,paths,original,first,last,fade,
                      protect,size,spec,token)
        result['checks']['acceptance'] = assess(context,rig,spec,data)
        return result
    except Exception:
        if scene.get(agent_animation.TRANSACTION):
            agent_animation.finish(context,False,token)
        raise
    finally:
        scene.frame_set(old_frame,subframe=subframe)


def _fit(context,rig,camera,targets,head,channels,paths,original,first,last,fade,protect,size,spec,token):
    scene = context.scene
    bones = rig.pose.bones
    guards = [f for f in (first-1,last+1) if scene.frame_start<=f<=scene.frame_end]
    base,observed,segments = {},{},{}
    segment = 0
    visible = False
    corrections = {}
    frames = sorted([*guards,*range(first,last+1)])
    for f in frames:
        scene.frame_set(f)
        base[f] = {n:getattr(bones[n],p).copy() for n,p in channels.items()}
        if f in guards:
            continue
        shown = not (rig.hide_render or rig.hide_viewport)
        explicit = [n for n,rows in targets.items() if f in rows]
        if not shown and explicit:
            raise ValueError(f'第 {f} 帧演员不可见，无法使用屏幕目标')
        if shown and not visible:
            segment += 1
        visible = shown
        if not shown:
            continue
        if scene.camera!=camera:
            raise ValueError('区间出现了另一个活动相机')
        segments[f] = segment
        if not explicit:
            continue
        pr = Projection(scene,camera)
        for n in explicit:
            xy,width = _measure(rig,pr,n,head)[:2]
            dest,wanted,_ = targets[n][f]
            series = corrections.setdefault((segment,n),{})
            series[f] = dest-xy
            if wanted is not None:
                corrections.setdefault((segment,'width'),{})[f] = math.log(wanted/max(width,.000001))
    for f,segment in segments.items():
        names = [n for n in targets if (segment,n) in corrections
                 and _weight(f,sorted(corrections[segment,n]),fade)]
        if names:
            scene.frame_set(f)
            pr = Projection(scene,camera)
            observed[f] = {n:_measure(rig,pr,n,head)[:2] for n in names}
    candidate = agent_animation.begin_copy(scene,rig,spec,token)
    previous = {}
    report = []
    bend_angles = {}
    root_limit = max(.35,min(5.,rig.dimensions.length*1.5))
    for f in frames:
        scene.frame_set(f)
        for n,p in channels.items():
            setattr(bones[n],p,base[f][n])
        context.view_layer.update()
        desired = {}
        if f in observed:
            stride = segments[f]
            pr = Projection(scene,camera)
            for n in ('head',*CHAINS,*BENDS):
                keys = corrections.get((stride,n))
                if not keys or not _weight(f,sorted(keys),fade):
                    continue
                old_xy,old_w = observed[f][n]
                xy = old_xy+_offset(f,keys,fade)
                w = None
                if n=='head':
                    widths = corrections.get((stride,'width'))
                    if widths and _weight(f,sorted(widths),fade):
                        w = old_w*math.exp(_offset(f,widths,fade))
                    _set_head(context,rig,head,pr,xy,w,protect,root_limit)
                elif n in BENDS:
                    chain = [bones[b] for b in BENDS[n]]
                    bend_angles[stride,n] = _fit_bend(context,rig,pr,chain,xy,size,
                                                     bend_angles.get((stride,n),0.))
                else:
                    chain = [bones[b] for b in CHAINS[n]]
                    _,_,_,d = _measure(rig,pr,n,head)
                    goal = _pose_target(rig,pr,chain,xy,d)
                    _solve(context,rig,chain,goal-chain[-1].head)
                if f in targets[n]:
                    desired[n] = (xy,w)
            for n,(xy,w) in desired.items():
                got,got_w,_,_ = _measure(rig,pr,n,head)
                orig,orig_w = observed[f][n]
                row = dict(frame=f, target=n, before_px=(orig*size).tolist(), requested_px=(xy*size).tolist(),
                           after_px=(got*size).tolist(), residual_px=float(np.linalg.norm((got-xy)*size)))
                if w is not None:
                    row.update(before_width_px=orig_w*size[0],requested_width_px=w*size[0],after_width_px=got_w*size[0])
                edge = targets[n][f][2]
                if edge:
                    axis,sign = EDGES[edge]
                    row.update(inferred_edge=edge, outside=bool(got[axis]<0 if sign<0 else got[axis]>1))
                report.append(row)
        for n,p in channels.items():
            bone = bones[n]
            if p=='rotation_quaternion':
                if n in previous and bone.rotation_quaternion.dot(previous[n])<0:
                    bone.rotation_quaternion.negate()
                previous[n] = bone.rotation_quaternion.copy()
            bone.keyframe_insert(p,frame=f,group=n)
    for curve in action_curves(candidate,rig.animation_data.action_slot,require_slot=True):
        if curve.data_path in paths:
            for key in curve.keyframe_points:
                if first<=key.co.x<=last:
                    key.interpolation='LINEAR'
    return dict(preview_id=token,actor=rig.name,original_action=original.name,action=candidate.name,
                checks=dict(source_size=list(size),preserve_lower_body=protect,targets=report,
                            max_residual_px=max(r['residual_px'] for r in report)))
