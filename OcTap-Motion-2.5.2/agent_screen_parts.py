"""Editable, shot-local proxy geometry from explicitly observed image coordinates."""
import math
import uuid

import bpy
import numpy as np
from mathutils import Vector

from .compat import action_curves, solid_material
from .previs_retake import SHOT


TRANSACTION = 'octap_agent_screen_parts_preview'
_OWNER = 'octap_screen_parts_owner'
_STATE = 'octap_screen_parts_state'
_KINDS = {'HEAD', 'HAND', 'SLEEVE', 'CLOTH', 'ROCK_EDGE', 'PROP'}
_MAX_VERTEX_FRAMES = 32768


def _fields(value, required, optional=()):
    if not isinstance(value, dict) or not set(required) <= value.keys() <= set(required) | set(optional):
        raise ValueError('局部白模字段缺失或含未知字段')


def _number(value, low, high):
    if type(value) not in (float, int) or not low <= value <= high or not math.isfinite(value):
        raise ValueError('局部白模数值超出有效范围')
    return float(value)


def _array(value, low, high):
    if not isinstance(value, list) or not low <= len(value) <= high:
        raise ValueError('局部白模数组长度无效')
    return value


def _frame(value, first, last):
    if type(value) != int or not first <= value <= last:
        raise ValueError('局部白模帧不在所选镜头内')
    return value


def _actor_material(scene, name, shot, kind):
    if not isinstance(name, str) or not name or len(name) > 128 or kind in {'ROCK_EDGE', 'PROP'}:
        raise ValueError('局部白模的角色指定无效')
    rig = scene.objects.get(name)
    if (rig is None or rig.type != 'ARMATURE' or str(rig.get(SHOT, '')) != str(shot['id'])
            or 'octap_previs_actor' not in rig):
        raise ValueError('角色不属于所选镜头')
    for obj in rig.children_recursive:
        if obj.type == 'MESH' and obj.material_slots and obj.material_slots[0].material:
            return obj.material_slots[0].material
    raise ValueError('角色没有可引用的网格材质')


def _simple(points):
    # Adjacent edges meet at a shared vertex; other intersections invalidate a face.
    n = len(points)
    x, y = points.T
    signed = np.sum(x*np.roll(y, -1) - y*np.roll(x, -1))
    edges = np.roll(points, -1, axis=0) - points
    if np.min(np.sum(edges*edges, axis=1)) <= 1e-14 or abs(signed) <= 1e-9:
        raise ValueError('轮廓包含重合点或没有面积')
    for i in range(n-2):
        j = np.arange(i+2, n-1 if i == 0 else n)
        if not len(j):
            continue
        a, b = points[i], points[i+1]
        c, d = points[j], points[(j+1) % n]
        overlap = np.all(np.maximum(np.minimum(a,b), np.minimum(c,d)) <=
                         np.minimum(np.maximum(a,b), np.maximum(c,d)) + 1e-10, axis=1)
        if not np.any(overlap):
            continue
        c, d = c[overlap], d[overlap]
        ab = b-a
        dc = d-c
        orient_c = ab[0]*(c[:,1]-a[1]) - ab[1]*(c[:,0]-a[0])
        orient_d = ab[0]*(d[:,1]-a[1]) - ab[1]*(d[:,0]-a[0])
        orient_a = dc[:,0]*(a[1]-c[:,1]) - dc[:,1]*(a[0]-c[:,0])
        orient_b = dc[:,0]*(b[1]-c[:,1]) - dc[:,1]*(b[0]-c[:,0])
        if np.any((orient_c*orient_d <= 1e-18) & (orient_a*orient_b <= 1e-18)):
            raise ValueError('实拍轮廓自交，请按相同方向环绕边缘采点')
    return signed > 0


def _normalize(scene, shot, spec):
    _fields(spec, ('parts',))
    first, last = max(shot['first']+1,scene.frame_start), min(shot['end'],scene.frame_end)
    if last < first:
        raise ValueError('镜头已不在当前场景时间轴内')
    names = set()
    budget = 0
    result = []
    for part in _array(spec['parts'], 1, 16):
        _fields(part, ('name','kind','depth','thickness','samples'), ('actor','color','visible_ranges'))
        name, kind = part['name'], part['kind']
        if (not isinstance(name, str) or not 1 <= len(name.strip()) <= 64 or not name.isprintable()
                or name.strip() in names or not isinstance(kind,str) or kind not in _KINDS):
            raise ValueError('请输入不同的部件名称及有效类型')
        names.add(name.strip())
        if 'actor' in part and 'color' in part:
            raise ValueError('指定角色后应直接沿用角色材质')
        mat = _actor_material(scene, part['actor'], shot, kind) if 'actor' in part else None
        color = part.get('color',[.08,.085,.09] if kind=='ROCK_EDGE' else [.40,.42,.44])
        color = tuple(_number(v,0,1) for v in _array(color,3,3))
        depth = _number(part['depth'], 1e-4, 100000.)
        thickness = _number(part['thickness'], 1e-5, 1000.)
        keys = []
        n = 0
        for row in _array(part['samples'],1,96):
            _fields(row, ('frame','points'), ('width','depth'))
            f = _frame(row['frame'], first, last)
            if keys and f <= keys[-1][0]:
                raise ValueError('部件的采样帧须严格递增')
            points = np.array([[_number(v,0,1) for v in _array(p,2,2)]
                               for p in _array(row['points'],2,32)])
            if n and len(points) != n:
                raise ValueError('同一部件各帧轮廓点数须一致')
            n = len(points)
            if kind == 'HEAD' and n < 3:
                raise ValueError('头部需要提供可见外轮廓')
            if (n == 2) != ('width' in row):
                raise ValueError('两点线段必须给定宽度，多点轮廓使用其自身边缘')
            width = _number(row['width'],1e-6,1) if n==2 else 0.
            z = _number(row.get('depth',depth),1e-4,100000.)
            keys.append((f,points,width,z))
        fs = [k[0] for k in keys]
        ranges = []
        for span in _array(part.get('visible_ranges',[[fs[0],fs[-1]]]),1,len(fs)):
            start,end = [_frame(v,first,last) for v in _array(span,2,2)]
            if start>end or start not in fs or end not in fs or (ranges and start<=ranges[-1][1]):
                raise ValueError('各显隐区间应顺序独立，区间两端均需提供原片采样')
            ranges.append((start,end))
        if any(not any(a<=f<=b for a,b in ranges) for f in fs):
            raise ValueError('采样帧位于可见区间之外')
        frames = sum(b-a+1 for a,b in ranges)
        budget += frames * (8 if n==2 else n)
        if frames>512 or budget>_MAX_VERTEX_FRAMES:
            raise ValueError('本次局部白模过长，请按动作或镜头分段提交')
        result.append(dict(name=name.strip(),kind=kind,mat=mat,color=color,thickness=thickness,
                           keys=keys,ranges=ranges))
    return result


def _cameras(scene, shot, parts):
    first = shot['first']+1
    markers = [m for m in scene.timeline_markers if m.frame==first and m.camera]
    if len(markers)!=1 or scene.objects.get(markers[0].camera.name) != markers[0].camera:
        raise ValueError('所选镜头在此场景没有唯一绑定相机')
    frames = sorted({f for p in parts for a,b in p['ranges'] for f in range(a,b+1)})
    old,sub,original_camera = scene.frame_current,scene.frame_subframe,scene.camera
    cameras = {}
    try:
        for f in frames:
            scene.frame_set(f)
            cam = scene.camera
            if (not cam or cam.type!='CAMERA' or cam.data.type not in ('PERSP','ORTHO')
                    or str(cam.get(SHOT,str(shot['id'])))!=str(shot['id'])):
                raise ValueError('该帧相机与所选镜头不匹配')
            fr = np.array(cam.data.view_frame(scene=scene),dtype=float)
            perspective = cam.data.type=='PERSP'
            xy = fr[:,:2]/-fr[:,2,None] if perspective else fr[:,:2]
            R = np.array(cam.matrix_world.to_quaternion().to_matrix())
            origin = np.array(cam.matrix_world.translation)
            cameras[f]=(xy.min(0),xy.max(0),perspective,R,origin,cam.data.clip_start,cam.data.clip_end)
    finally:
        scene.frame_set(old,subframe=sub)
        scene.camera=original_camera
    return cameras


def _sample(part):
    keys=part['keys']
    i=0
    for a,b in part['ranges']:
        for frame in range(a,b+1):
            while i+1<len(keys) and keys[i+1][0]<=frame:
                i+=1
            f,p,w,z=keys[i]
            if f==frame:
                yield frame,p,w,z
            else:
                g,q,v,h=keys[i+1];t=(frame-f)/(g-f)
                yield frame,p+(q-p)*t,w+(v-w)*t,z+(h-z)*t


def _world_geometry(part, cameras):
    frames = []
    winding = None
    rounded = part['kind'] == 'HEAD'
    for f,points,width,z in _sample(part):
        lo,hi,perspective,R,origin,near,far=cameras[f]
        if not near<z<z+part['thickness']<far:
            raise ValueError('深度或厚度超出该帧镜头的裁切范围')
        xy=lo+(hi-lo)*np.column_stack((points[:,0],1-points[:,1]))
        if perspective:
            xy*=z
        if len(xy)==2:
            direction=xy[1]-xy[0];length=np.linalg.norm(direction)
            if length<1e-8:
                raise ValueError('线段方向无法从重合的端点确定')
            side=np.array([-direction[1],direction[0]])/length
            w=width*(hi[0]-lo[0])*(z if perspective else 1.)
            ring=((0,-.27),(.14,-.48),(.78,-.45),(1,-.25),
                  (1,.25),(.78,.45),(.14,.48),(0,.27))
            xy=np.array([xy[0]+direction*u+side*w*v for u,v in ring])
        else:
            direct=_simple(points)
            if winding is not None and winding!=direct:
                raise ValueError('各帧轮廓须保持相同绕向')
            winding=direct
            if direct: xy=xy[::-1]
        front=np.column_stack([xy,np.full(len(xy),-z)])
        back=front.copy();back[:,2]-=part['thickness']
        rings = [front, back]
        if rounded:
            # For a partly hidden face keep the measured outline. A small dome
            # can be fitted only if its centre sees every edge of the outline.
            edge = np.roll(xy,-1,axis=0)-xy
            candidates = np.vstack([xy.mean(0), .7*xy.mean(0)+.3*xy])
            delta = candidates[:,None,:]-xy
            valid = np.all(edge[:,0]*delta[:,:,1]-edge[:,1]*delta[:,:,0] >= -1e-12, axis=1)
            if np.any(valid):
                center = candidates[np.flatnonzero(valid)[0]]
                bulge = min(.48*part['thickness'], .22*np.min(np.ptp(xy,axis=0)), .45*(z-near))
                for points_xy, lift in [(center + .72*(xy-center), .69*bulge), (center[None,:], bulge)]:
                    if perspective:points_xy=points_xy*(z-lift)/z
                    rings.append(np.column_stack([points_xy,np.full(len(points_xy),-z+lift)]))
            else:
                rounded = False
        frames.append((f,np.vstack(rings)@R.T+origin))
    if part['kind']=='HEAD' and not rounded:
        count = 2*len(part['keys'][0][1])
        frames = [(f,vertices[:count]) for f,vertices in frames]
    return frames


def _animation(owner, token, interpolation):
    anim=owner.animation_data
    if anim and anim.action:
        anim.action[_OWNER]=token
        for curve in action_curves(anim.action,anim.action_slot,require_slot=True):
            for key in curve.keyframe_points:
                key.interpolation=interpolation


def _make(collection, token, part, frames, material):
    frame,vertices=frames[0]
    center=vertices.mean(axis=0)
    points=len(part['keys'][0][1])
    n=8 if points==2 else points
    rounded=len(vertices)>2*n
    faces=[tuple(reversed(range(n,2*n)))]
    if rounded:
        faces.extend((i,(i+1)%n,2*n+(i+1)%n,2*n+i) for i in range(n))
        faces.extend((2*n+i,2*n+(i+1)%n,3*n) for i in range(n))
    else:faces.append(tuple(range(n)))
    faces.extend((i,i+n,(i+1)%n+n,(i+1)%n) for i in range(n))
    mesh=bpy.data.meshes.new(part['name']);mesh[_OWNER]=token
    mesh.from_pydata((vertices-center).tolist(),[],faces);mesh.materials.append(material);mesh.update()
    if rounded:
        for poly in list(mesh.polygons)[1:1+2*n]:poly.use_smooth=True
    obj=bpy.data.objects.new(part['name'],mesh);obj[_OWNER]=token;obj['octap_agent_part_kind']=part['kind']
    collection.objects.link(obj)
    obj.location=Vector(center)
    if len(frames)>1:
        base=obj.shape_key_add(name='F'+str(frame),from_mix=False)
        shapes=mesh.shape_keys;shapes.use_relative=False
        try:
            for f,coords in frames:
                key=base if f==frame else obj.shape_key_add(name='F'+str(f),from_mix=False)
                key.interpolation='KEY_LINEAR'
                key.data.foreach_set('co',(coords-center).astype('float32').ravel())
                shapes.eval_time=key.frame
                shapes.keyframe_insert(data_path='eval_time',frame=f)
        finally:
            _animation(shapes,token,'LINEAR')
    bounds=sorted({f for a,b in part['ranges'] for f in (a-1,a,b+1)})
    try:
        for f in bounds:
            obj.hide_viewport=obj.hide_render=not any(a<=f<=b for a,b in part['ranges'])
            obj.keyframe_insert(data_path='hide_viewport',frame=f)
            obj.keyframe_insert(data_path='hide_render',frame=f)
    finally:
        _animation(obj,token,'CONSTANT')
    return obj


def _cleanup(scene, collection,token):
    if collection.users>1:
        raise ValueError('此候选集合也已链接至其他场景，请先解除额外链接')
    for obj in list(collection.objects):
        if obj.get(_OWNER)==token:
            collection.objects.unlink(obj)
            if obj.users==0:bpy.data.objects.remove(obj)
    if not collection.objects and not collection.children:
        scene.collection.children.unlink(collection)
        if collection.users==0:bpy.data.collections.remove(collection)
    else:
        del collection[_OWNER]
        del collection[_STATE]
    # Preserve any data that the artist explicitly linked elsewhere.
    for group in (bpy.data.objects,bpy.data.meshes,bpy.data.materials,bpy.data.actions):
        for data in list(group):
            if data.get(_OWNER)==token and not data.users:group.remove(data)


def preview(scene, shot, spec, *, plugin_characters=False):
    if scene.get(TRANSACTION):
        raise ValueError('请先完成当前局部白模候选')
    parts=_normalize(scene,shot,spec)
    if plugin_characters and any(p['kind'] not in {'PROP', 'ROCK_EDGE'} for p in parts):
        raise ValueError('简化白模使用插件人物骨架。请延续或重算漏检人物，再用骨骼校准头手脚。局部网格只用于可见道具和环境。')
    cameras=_cameras(scene,shot,parts)
    geometries=[_world_geometry(p,cameras) for p in parts]
    token=uuid.uuid4().hex
    collection=bpy.data.collections.new('镜头 '+str(shot['id'])+' · 局部白模')
    collection[_OWNER]=token;collection[_STATE]='preview';collection[SHOT]=str(shot['id'])
    scene.collection.children.link(collection)
    names=[];materials={}
    try:
        for part,geo in zip(parts,geometries):
            material=part['mat']
            if material is None:
                color=part['color']
                if color not in materials:
                    material=solid_material('局部白模 · '+part['name'], (*color,1), roughness=.9)
                    material[_OWNER]=token
                    materials[color]=material
                material=materials[color]
            obj=_make(collection,token,part,geo,material)
            obj[SHOT]=str(shot['id']);names.append(obj.name)
        scene[TRANSACTION]=token
        active_camera=scene.camera
        try:
            scene.frame_set(scene.frame_current,subframe=scene.frame_subframe)
        finally:
            scene.camera=active_camera
    except BaseException:
        if scene.get(TRANSACTION)==token:del scene[TRANSACTION]
        _cleanup(scene,collection,token)
        raise
    return dict(kind='screen_parts',preview_id=token,shot_id=str(shot['id']),objects=names,status='preview')


def _owned(scene,token,state):
    if not isinstance(token,str) or len(token)!=32:
        raise ValueError('无效的局部白模候选 ID')
    collection=next((c for c in scene.collection.children if c.get(_OWNER)==token and c.get(_STATE)==state),None)
    if collection is None:
        raise ValueError('该局部白模候选不属于当前场景或状态已变更')
    return collection


def finish(scene,keep,preview_id):
    folder=_owned(scene,preview_id,'preview')
    if scene.get(TRANSACTION)!=preview_id or type(keep)!=bool:
        raise ValueError('当前局部白模候选已变化')
    if keep:folder[_STATE]='applied'
    else:_cleanup(scene,folder,preview_id)
    del scene[TRANSACTION]
    return dict(kind='screen_parts',preview_id=preview_id,status='applied' if keep else 'discarded')


def restore(scene,preview_id):
    if scene.get(TRANSACTION):
        raise ValueError('请先完成当前局部白模候选')
    folder=_owned(scene,preview_id,'applied')
    _cleanup(scene,folder,preview_id)
    return dict(kind='screen_parts',preview_id=preview_id,status='restored')
