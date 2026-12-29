"""Reversible, shot-local edits of native previs camera and lens animation."""
import json
import uuid

import bpy
import numpy as np
from mathutils import Euler, Matrix, Quaternion, Vector

from .compat import action_curves


TRANSACTION='octap_agent_camera_preview'
PREVIOUS='octap_camera_previous'
OWNER='octap_agent_camera_owner'
CHANNELS=('POSITION','ORIENTATION','LENS')
SHOT_OFFSET='octap_camera_shot_offset'


def _range(scene, shot):
    first,end=scene.frame_start+shot['first'],scene.frame_start+shot['end']-1
    marker=next((m for m in scene.timeline_markers if m.frame==first and m.camera),None)
    if marker is None:
        raise ValueError('镜头在当前场景没有关联相机')
    return first,end,marker


def _action(owner):
    data=owner.animation_data
    return data.action if data else None


def _copy_action(owner):
    data=owner.animation_data
    if data and data.action:
        slot=data.action_slot.identifier if data.action_slot else ''
        action=data.action.copy()
        data.action=action
        if slot:
            data.action_slot=next(s for s in action.slots if s.identifier==slot)


def _values(owner, path, frames):
    value=getattr(owner,path)
    vals=np.tile(np.atleast_1d(np.asarray(value,dtype=float)),(len(frames),1))
    action=_action(owner)
    if action:
        for curve in action_curves(action,owner.animation_data.action_slot,require_slot=True):
            if curve.data_path!=path:
                continue
            if curve.modifiers:
                raise ValueError('所选相机通道包含曲线修改器，请先烘焙该通道')
            if not curve.mute:
                vals[:,curve.array_index]=[curve.evaluate(t) for t in frames]
    return vals


def _sample(owner, path, frames, mode, anchor, radius, rotation):
    vals=_values(owner,path,frames)
    if mode=='LOCK':
        return np.repeat(vals[anchor:anchor+1],len(frames),axis=0)
    if rotation:
        if path.endswith('rotation_euler'):
            vals=np.array([list(Euler(v,owner.rotation_mode).to_quaternion()) for v in vals])
        for i in range(1,len(vals)):
            if np.dot(vals[i],vals[i-1])<0:
                vals[i]*=-1
    result=vals.copy()
    for i in range(1,len(vals)-1):
        half=min(radius,i,len(vals)-1-i)
        weights=half+1-np.abs(np.arange(-half,half+1))
        result[i]=np.average(vals[i-half:i+half+1],axis=0,weights=weights)
    if rotation:
        norm=np.linalg.norm(result,axis=1,keepdims=True)
        result/=np.maximum(norm,1e-9)
        if path.endswith('rotation_euler'):
            previous=Euler(getattr(owner,path),owner.rotation_mode)
            output=[]
            for q in result:
                previous=Quaternion(q).to_euler(owner.rotation_mode,previous)
                output.append(list(previous))
            return np.asarray(output)
    return result


def _write(owner,path,frames,values,guards):
    from .previs_keyframe_reduce import indices
    action=_action(owner)
    pinned=set()
    if action:
        for curve in action_curves(action,owner.animation_data.action_slot,require_slot=True):
            if curve.data_path!=path:
                continue
            for i in range(len(curve.keyframe_points)-1,-1,-1):
                key=curve.keyframe_points[i]
                if frames[0]<=key.co.x<=frames[-1]:
                    if key.type in {'BREAKDOWN','EXTREME','MOVING_HOLD'}:
                        pinned.add(key.co.x)
                    curve.keyframe_points.remove(key,fast=True)
            curve.update()
    samples=np.asarray(values).reshape(len(frames),-1)
    keep=sorted({int(i) for channel in samples.T for i in indices(frames,channel,1e-7,pinned)})
    for frame,value in list(guards)+[(frames[i],values[i]) for i in keep]:
        setattr(owner,path,float(value[0]) if path in {'lens','shift_x','shift_y'} else value.tolist())
        owner.keyframe_insert(data_path=path,frame=int(frame),group='镜头修整')
    for curve in action_curves(_action(owner),owner.animation_data.action_slot,require_slot=True):
        if curve.data_path==path:
            for key in curve.keyframe_points:
                if frames[0]<=key.co.x<=frames[-1]:
                    key.interpolation='LINEAR'


def _remove(camera):
    actions=[a for a in (_action(camera),_action(camera.data)) if a]
    data=camera.data
    parent = camera.parent
    bpy.data.objects.remove(camera,do_unlink=True)
    if parent and parent.get(SHOT_OFFSET) and not parent.children:
        bpy.data.objects.remove(parent, do_unlink=True)
    if data.users==0:
        bpy.data.cameras.remove(data)
    for action in actions:
        if action.users==0:
            bpy.data.actions.remove(action)


def _reframe(scene, source, keys, frames, guards):
    """Compose a smooth, measured image-space framing correction onto the original lens."""
    if source.data.type != 'PERSP' or not isinstance(keys,list) or not 1 <= len(keys) <= 64:
        raise ValueError('构图修整需要透视相机及 1–64 个原片锚帧')
    knots, offsets, zooms = [], [], []
    for row in keys:
        if not isinstance(row,dict) or set(row)!={'frame','from_xy','to_xy','scale'}:
            raise ValueError('请提供帧号、当前和目标画面坐标以及占幅倍率')
        f,z = row['frame'],row['scale']
        if (type(f)!=int or not frames[0]<=f<=frames[-1] or knots and f<=knots[-1]
                or type(z) not in (int,float) or not .5<=z<=2):
            raise ValueError('锚帧须位于所选区间内、严格递增，占幅倍率须在 0.5–2 之间')
        for xy in (row['from_xy'],row['to_xy']):
            if not isinstance(xy,list) or len(xy)!=2 or any(type(v) not in (int,float) or not 0<=v<=1 for v in xy):
                raise ValueError('构图坐标须为原片左上角起算的归一化坐标')
        # Store the image transform, not two separate point trajectories.
        knots.append(f);zooms.append(z)
        offsets.append(np.array(row['to_xy']) - z*np.array(row['from_xy']))
    pts = list(frames)
    zoom = np.interp(pts,knots,zooms)
    offset = np.column_stack([np.interp(pts,knots,col) for col in np.asarray(offsets).T])
    fields = ('lens','shift_x','shift_y')
    for path in fields:
        ad = source.data.animation_data
        if ad and (any(d.data_path==path for d in ad.drivers) or any(not tr.mute for tr in ad.nla_tracks)):
            raise ValueError('含驱动器或 NLA 的镜头需先烘焙')
    lens,x,y = [_values(source.data,path,frames)[:,0] for path in fields]
    width = scene.render.resolution_x*scene.render.pixel_aspect_x
    height = scene.render.resolution_y*scene.render.pixel_aspect_y
    fit = source.data.sensor_fit
    unit = height if fit=='VERTICAL' or (fit=='AUTO' and height>width) else width
    sx,sy = -unit/width, unit/height
    # Principal point for a shifted camera. Keeping the same world transform
    # preserves perspective, overlap and all character animation.
    center = np.column_stack((.5+sx*x,.5+sy*y))
    new_center = zoom[:,None]*center + offset
    values = (lens*zoom,(new_center[:,0]-.5)/sx,(new_center[:,1]-.5)/sy)
    if (values[0].min()<1 or values[0].max()>5000 or
            np.max(np.abs(values[1:]))>10):
        raise ValueError('修整后的镜头参数超出范围')
    return [(path,value[:,None],list(zip(guards,_values(source.data,path,guards))))
            for path,value in zip(fields,values)]


def _translate(camera, offset):
    # Add a constant to the delta channel on the private copy. Keep the main
    # path and all original tangents, including motion between integer frames.
    camera.delta_location = np.asarray(camera.delta_location) + offset
    action = _action(camera)
    if not action:
        return
    for curve in action_curves(action, camera.animation_data.action_slot, require_slot=True):
        if curve.data_path != 'delta_location':
            continue
        if curve.modifiers:
            raise ValueError('附加位移包含曲线修改器，请先烘焙')
        distance = offset[curve.array_index]
        for key in curve.keyframe_points:
            left, right = key.handle_left.copy(), key.handle_right.copy()
            key.co.y += distance
            key.handle_left = (left.x, left.y + distance)
            key.handle_right = (right.x, right.y + distance)
        for sample in curve.sampled_points:
            sample.co.y += distance
        curve.update()


def _split_at(curve,frame):
    """Insert a knot without changing the original Bezier segment on either side."""
    points=curve.keyframe_points
    i=next((i for i,k in enumerate(points) if k.co.x>=frame),len(points))
    if i<len(points) and abs(points[i].co.x-frame)<1.e-5:
        return points[i]
    value=curve.evaluate(frame)
    interpolation=points[i-1].interpolation if i else 'LINEAR'
    if i==len(points) and i:
        points[i-1].interpolation='LINEAR'
        interpolation='LINEAR'
    if interpolation not in {'LINEAR','CONSTANT','BEZIER'}:
        raise ValueError('相机使用缓动曲线，请先在当前帧为手摆机位插键，再调整镜头')
    bezier=0<i<len(points) and interpolation=='BEZIER'
    if bezier:
        a,b,c,d=(np.array(v) for v in (points[i-1].co,points[i-1].handle_right,points[i].handle_left,points[i].co))
        # Blender shortens overlapping handle lengths before evaluating the segment.
        dx=abs(b[0]-a[0])+abs(d[0]-c[0])
        if dx>d[0]-a[0]:
            ratio=(d[0]-a[0])/dx
            b=a+(b-a)*ratio
            c=d+(c-d)*ratio
        lo,hi=0.,1.
        for _ in range(28):
            t=(lo+hi)*.5
            ab,bc,cd=(1-t)*a+t*b,(1-t)*b+t*c,(1-t)*c+t*d
            left,right=(1-t)*ab+t*bc,(1-t)*bc+t*cd
            knot=(1-t)*left+t*right
            if knot[0]<frame:lo=t
            else:hi=t
    key=points.insert(frame,value,options={'FAST'})
    key.interpolation=interpolation
    key.handle_left_type=key.handle_right_type='FREE'
    if bezier:
        points[i-1].handle_right=ab
        points[i+1].handle_left=cd
        key.handle_left=left
        key.handle_right=right
    curve.update()
    return points[i]


def _keep_current_channels(scene, source, candidate, first, end):
    """Seed the private curves with the camera pose the user actually sees."""
    frame=scene.frame_current+scene.frame_subframe
    if not first<=frame<=end:
        return
    for owner,copy in ((source,candidate),(source.data,candidate.data)):
        ad=owner.animation_data
        if not ad or not ad.action or ad.use_tweak_mode or any(not t.mute for t in ad.nla_tracks):
            continue
        driven={d.data_path for d in ad.drivers}
        paths={'location','scale','delta_location','delta_scale','lens','shift_x','shift_y','ortho_scale'}
        if owner==source:
            rotation={'QUATERNION':'rotation_quaternion','AXIS_ANGLE':'rotation_axis_angle'}.get(source.rotation_mode,'rotation_euler')
            paths.update((rotation,'delta_'+rotation))
        curves={(c.data_path,c.array_index):c for c in action_curves(_action(copy),copy.animation_data.action_slot,require_slot=True)}
        for curve in action_curves(ad.action,ad.action_slot,require_slot=True):
            path=curve.data_path
            if path not in paths or path in driven or curve.mute or curve.modifiers or curve.sampled_points:
                continue
            value=getattr(owner,path)
            actual=float(value if isinstance(value,float) else value[curve.array_index])
            if np.isclose(actual,curve.evaluate(frame),rtol=1.e-6,atol=1.e-6):
                continue
            edited=curves[path,curve.array_index]
            # Keep auto handles from moving earlier sparse keys on this private curve.
            for key in edited.keyframe_points:
                left,right=key.handle_left.copy(),key.handle_right.copy()
                key.handle_left_type=key.handle_right_type='FREE'
                key.handle_left,key.handle_right=left,right
            for at in (np.ceil(frame)-1,np.floor(frame)+1):
                if first<=at<=end:
                    _split_at(edited,at)
            key=_split_at(edited,frame)
            change=actual-key.co.y
            left,right=key.handle_left.copy(),key.handle_right.copy()
            key.co.y=actual
            key.handle_left=(left.x,left.y+change)
            key.handle_right=(right.x,right.y+change)
            edited.update()


def preview(scene,shot,args):
    if scene.get(TRANSACTION):
        raise ValueError('请先应用或取消当前相机预览')
    first,end,marker=_range(scene,shot)
    source=marker.camera
    bpy.context.view_layer.update()
    start=args.get('start_frame',first);stop=args.get('end_frame',end)
    anchor=args.get('anchor_frame',start);mode=args.get('mode','LOCK' if 'anchor_frame' in args else 'SMOOTH')
    default_channels=CHANNELS if 'mode' in args or 'anchor_frame' in args else ('POSITION','ORIENTATION')
    channels=args.get('channels',list(default_channels));radius=args.get('radius',3)
    if (not all(type(v)==int for v in (start,stop,anchor,radius)) or
        not first<=start<=anchor<=stop<=end or not 1<=radius<=12):
        raise ValueError('相机帧范围或平滑半径无效；锚帧需位于所选镜头区间')
    if (mode not in {'LOCK','SMOOTH','REFRAME','TRANSLATE'} or not isinstance(channels,list) or not channels or
        not all(isinstance(v,str) and v in CHANNELS for v in channels) or len(set(channels))!=len(channels)):
        raise ValueError('请选择有效的相机模式和通道')
    if mode=='REFRAME':
        if any(key in args for key in ('channels','radius','anchor_frame')):
            raise ValueError('构图修整使用 framing_keys 和首尾帧')
        channels=['LENS']
    elif 'framing_keys' in args:
        raise ValueError('构图锚帧需要 REFRAME 模式')
    if mode=='TRANSLATE':
        offset=args.get('world_offset')
        if (not isinstance(offset,list) or len(offset)!=3 or
                any(type(v) not in (int,float) or not np.isfinite(float(v)) for v in offset)):
            raise ValueError('请提供三个有限的世界坐标位移分量')
        if start!=first or stop!=end or any(k in args for k in ('channels','radius','anchor_frame')):
            raise ValueError('整镜平移使用 world_offset，保留完整镜头轨迹')
        channels=['POSITION']
        ad=source.animation_data
        if ad and (any(d.data_path in ('location','delta_location') for d in ad.drivers)
                   or any(not track.mute for track in ad.nla_tracks)):
            raise ValueError('所选通道含驱动器或 NLA，请先烘焙该相机')
    elif 'world_offset' in args:
        raise ValueError('世界坐标位移需要 TRANSLATE 模式')
    if 'ORIENTATION' in channels and source.rotation_mode=='AXIS_ANGLE':
        raise ValueError('轴角相机需先转换为四元数或欧拉角')
    if ('POSITION' in channels or 'ORIENTATION' in channels) and (source.parent or source.constraints):
        raise ValueError('该相机含父级或约束，请先烘焙镜头运动')
    frames=list(range(start,stop+1))
    guard_frames=[f for f in (start-1,stop+1) if first<=f<=end]
    if mode=='REFRAME':
        # Inserting a boundary key can change neighboring automatic Bezier handles.
        # Preserve every outside frame of the camera actually used for this shot.
        guard_frames = list(range(first,start)) + list(range(stop+1,end+1))
    orig_rot='rotation_quaternion' if source.rotation_mode=='QUATERNION' else 'rotation_euler'
    paths={'POSITION':('location','delta_location'),'ORIENTATION':(orig_rot,'delta_'+orig_rot),'LENS':('lens',)}
    edit_paths=[] if mode in {'REFRAME','TRANSLATE'} else [path for channel in channels for path in paths[channel]]
    for path in edit_paths:
        owner=source.data if path=='lens' else source
        animation=owner.animation_data
        if animation and (any(d.data_path==path for d in animation.drivers) or any(not tr.mute for tr in animation.nla_tracks)):
            raise ValueError('所选通道含驱动器或 NLA，请先烘焙该相机')
    token=uuid.uuid4().hex
    copy=source.copy()
    try:
        copy.data=source.data.copy()
        scene.collection.objects.link(copy)
        copy.name=source.name+' · 相机修整'
        copy[OWNER]=token
        copy[PREVIOUS]=source
        _copy_action(copy)
        _copy_action(copy.data)
        _keep_current_channels(scene,source,copy,first,end)
        changes=_reframe(scene,copy,args.get('framing_keys'),frames,guard_frames) if mode=='REFRAME' else []
        for path in edit_paths:
            owner=copy.data if path=='lens' else copy
            changes.append((path,_sample(owner,path,frames,mode,anchor-start,radius,'rotation' in path),
                            list(zip(guard_frames,_values(owner,path,guard_frames)))))
        if mode=='TRANSLATE':
            _translate(copy, offset)
        for path,values,guards in changes:
            _write(copy.data if path in {'lens','shift_x','shift_y'} else copy,path,frames,values,guards)
        scene[TRANSACTION]=json.dumps(dict(id=token,shot=str(shot['id']),frame=first))
        marker.camera=copy
        if scene.camera==source and first<=scene.frame_current<=end:
            scene.camera=copy
        bpy.context.view_layer.update()
    except Exception:
        marker.camera=source
        if TRANSACTION in scene:del scene[TRANSACTION]
        _remove(copy)
        raise
    return dict(preview_id=token,shot_id=str(shot['id']),frames=[start,stop],mode=mode,
                channels=channels,source=source.name,camera=copy.name)


def finish(scene,keep,token):
    saved=json.loads(scene.get(TRANSACTION,'{}'))
    if not token or token!=saved.get('id'):
        raise ValueError('相机预览已变化')
    marker=next((m for m in scene.timeline_markers if m.frame==saved['frame'] and m.camera and m.camera.get(OWNER)==token),None)
    if marker is None or not marker.camera.get(PREVIOUS):
        raise ValueError('预演相机或镜头标记已变化')
    copy=marker.camera
    prev=copy[PREVIOUS]
    if not keep:
        marker.camera=prev
        if scene.camera==copy:scene.camera=prev
        _remove(copy)
    del scene[TRANSACTION]
    bpy.context.view_layer.update()
    return dict(applied=keep,shot_id=saved['shot'],camera=marker.camera.name)


def restore(scene,shot):
    if scene.get(TRANSACTION):
        raise ValueError('请先应用或取消当前相机预览')
    _,_,marker=_range(scene,shot)
    edited=marker.camera
    prev=edited.get(PREVIOUS)
    if not edited.get(OWNER) or not prev or prev.name not in scene.objects:
        raise ValueError('该镜头没有可恢复的相机修整')
    marker.camera=prev
    if scene.camera==edited:scene.camera=prev
    bpy.context.view_layer.update()
    return dict(shot_id=str(shot['id']),camera=prev.name,retained_copy=edited.name)


def select(context, camera):
    if camera is None or camera.name not in context.view_layer.objects:
        return False
    camera.hide_set(False, view_layer=context.view_layer)
    if camera.hide_select or not camera.visible_get(view_layer=context.view_layer):
        return False
    for obj in context.selected_objects:
        if obj != camera:
            obj.select_set(False)
    camera.select_set(True)
    context.view_layer.objects.active = camera
    return True


def edit_shot(context, shot, mode, offset=(), rotation=()):
    """Replace one marker's camera with an editable copy."""
    scene = context.scene
    first, last, marker = _range(scene, shot)
    source = marker.camera
    if scene.get(TRANSACTION) or scene.octap_motion.busy:
        raise ValueError('请先完成当前任务或相机预览')
    if not first <= scene.frame_current <= last or scene.camera != source:
        raise ValueError('请先跳到要编辑的镜头')
    if mode not in {'CLEAR','OFFSET'}:
        raise ValueError('未知的镜头操作')
    if mode == 'OFFSET':
        if (len(offset) != 3 or len(rotation) != 3
                or not all(np.isfinite(v) for v in (*offset, *rotation))):
            raise ValueError('请输入有效的位移与旋转')
        if not any(abs(v) > 1e-8 for v in (*offset, *rotation)):
            return False
        if source.constraints or (source.parent and not source.parent.get(SHOT_OFFSET)):
            raise ValueError('该摄影机含有现有约束或父级，需先烘焙')
        if source.animation_data and source.animation_data.drivers:
            raise ValueError('该摄影机含有驱动，需先烘焙')
    evaluated = source.evaluated_get(context.evaluated_depsgraph_get())
    world = evaluated.matrix_world.copy()
    lens = {key: getattr(evaluated.data,key) for key in
            ('lens','shift_x','shift_y','ortho_scale','clip_start','clip_end')}
    camera = source.copy()
    camera.data = source.data.copy()
    camera.name = source.name.split(' · ')[0] + (' · 固定机位' if mode == 'CLEAR' else ' · 整镜偏移')
    camera[OWNER] = uuid.uuid4().hex
    camera[PREVIOUS] = source
    scene.collection.objects.link(camera)
    try:
        from . import previs_sparse
        from .previs_keyframe_reduce import GENERATED_ACTION
        for owner in (camera, camera.data):
            for key in (previs_sparse.RAW,previs_sparse.EDIT,previs_sparse.DELTA,
                        previs_sparse.OLD_LAYERS,'octap_sparse_slot',GENERATED_ACTION):
                if key in owner:
                    del owner[key]
        if mode == 'CLEAR':
            camera.animation_data_clear()
            camera.data.animation_data_clear()
            camera.constraints.clear()
            camera.parent = None
            camera.delta_location = (0., 0., 0.)
            camera.delta_rotation_euler = (0., 0., 0.)
            camera.delta_rotation_quaternion = (1., 0., 0., 0.)
            camera.delta_scale = (1., 1., 1.)
            camera.matrix_world = world
            for key, value in lens.items():
                setattr(camera.data,key,value)
        else:
            _copy_action(camera)
            _copy_action(camera.data)
            pivot = world.translation
            change = (Matrix.Translation(pivot + Vector(offset)) @ Euler(rotation).to_matrix().to_4x4()
                      @ Matrix.Translation(-pivot))
            parent = bpy.data.objects.new(camera.name + '控制', None)
            scene.collection.objects.link(parent)
            parent[SHOT_OFFSET] = True
            parent.empty_display_size = .25
            if source.parent:
                change @= source.parent.matrix_world
            # Keep camera local animation and the original parent inverse.
            camera.parent = parent
            parent.matrix_world = change
        marker.camera = camera
        scene.camera = camera
        if all(m.camera != source for m in scene.timeline_markers):
            source.hide_set(True, view_layer=context.view_layer)
        context.view_layer.update()
        select(context, camera)
    except Exception:
        marker.camera = source
        scene.camera = source
        _remove(camera)
        raise
    return True

def projection(context, frame):
    """Camera rays at an actual evaluated output frame, in image-corner order."""
    scene=context.scene
    if type(frame) is not int or not scene.frame_start<=frame<=scene.frame_end:
        raise ValueError('帧号超出当前时间轴')
    old,sub=scene.frame_current,scene.frame_subframe
    try:
        if frame!=old:scene.frame_set(frame)
        context.view_layer.update()
        cam=scene.camera
        if cam is None or cam.data.type!='PERSP':
            raise ValueError('当前帧没有活动透视相机')
        corners=np.array([tuple(v) for v in cam.data.view_frame(scene=scene)])
        edges=corners[:,:2]/-corners[:,2,None]
        left,bottom=edges.min(0);right,top=edges.max(0)
        local=np.array([[left,top,-1],[right,top,-1],[right,bottom,-1],[left,bottom,-1]])
        world=np.array(cam.matrix_world)
        return dict(camera=cam.name,frame=frame,origin=world[:3,3].tolist(),lens_mm=float(cam.data.lens),
                    corner_rays=(local@world[:3,:3].T).tolist(),corner_order=['top_left','top_right','bottom_right','bottom_left'],
                    depth_axis=(-world[:3,2]).tolist(),units='Blender scene units along camera depth')
    finally:
        if frame!=old:scene.frame_set(old,subframe=sub)
        context.view_layer.update()
