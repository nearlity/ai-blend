"""Bounded local rotations on the native FK controllers of a generated Rigify actor."""
import json
import uuid

from mathutils import Quaternion

from . import agent_animation, previs_rigify
from .compat import action_curves


AXIAL=('hips','spine','chest','upper_chest','neck','head')


def limb_bones(target):
    side,part=target.split('_',1)
    chain=('upper_arm','forearm','hand') if part=='hand' else ('thigh','shin','foot')
    return [side+'_'+name for name in chain]


def _controls(rig,rows,first,last):
    anatomy=previs_rigify.control_mapping(rig)
    switches={n:previs_rigify.limb(rig,end)[0] for end in ('left_hand','right_hand','left_foot','right_foot')
              for n in limb_bones(end)}
    corrections={}
    for row in rows:
        name=row.get('name') if isinstance(row,dict) else None
        if not isinstance(name,str) or name in corrections or name not in anatomy or (name not in AXIAL and name not in switches):
            raise ValueError('请选择可编辑的躯干或手脚 FK 骨骼，每个部位只指定一次')
        control=rig.pose.bones[anatomy[name]]
        prop='rotation_quaternion' if control.rotation_mode=='QUATERNION' else 'rotation_euler'
        if (control.rotation_mode=='AXIS_ANGLE' or any(control.lock_rotation) or
                (control.rotation_mode=='QUATERNION' and control.lock_rotations_4d and control.lock_rotation_w) or
                any(not c.mute and c.influence>0 for c in control.constraints)):
            raise ValueError('控制器含锁定旋转、约束或轴角通道，请检查：'+control.name)
        path=control.path_from_id(prop)
        if any(c.data_path==path for c in rig.animation_data.drivers):
            raise ValueError('控制器旋转由驱动器控制：'+control.name)
        corrections[name]=(control,prop,switches.get(name),agent_animation._rotation_samples(row,first,last))
    return corrections


def _bezier_halves(left,right,time):
    p0,p1,p2,p3=left.co.copy(),left.handle_right.copy(),right.handle_left.copy(),right.co.copy()
    dx=p3.x-p0.x
    handles=abs(p1.x-p0.x)+abs(p3.x-p2.x)
    if handles>dx:
        p1=p0+(p1-p0)*(dx/handles)
        p2=p3+(p2-p3)*(dx/handles)
    low,high=0.,1.
    for _ in range(32):
        t=(low+high)*.5
        a,b,c=p0.lerp(p1,t),p1.lerp(p2,t),p2.lerp(p3,t)
        d,e=a.lerp(b,t),b.lerp(c,t)
        if d.lerp(e,t).x<time:
            low=t
        else:
            high=t
    return a,d,e,c


def _guard_curve(curve,source,first,last):
    """Keep original Bezier/linear/constant shapes up to the adjacent unedited exposures."""
    keys=list(source.keyframe_points)
    if not keys:
        return
    for tick in (first-1,last+1):
        value=source.evaluate(tick)
        curve.keyframe_points.insert(tick,value,options={'FAST'})
        if (tick==first-1 and tick<keys[0].co.x) or (tick==last+1 and tick>keys[-1].co.x):
            extra=tick-1 if tick==first-1 else tick+1
            curve.keyframe_points.insert(extra,source.evaluate(extra),options={'FAST'})
    curve.update()
    points={k.co.x:k for k in curve.keyframe_points}
    def handle(point,side,xy):
        attr='handle_'+side
        if (getattr(point,attr)-xy).length>1.e-7:
            setattr(point,attr+'_type','FREE')
            setattr(point,attr,xy)
    for old in keys:
        if old.co.x<=first-1 or old.co.x>=last+1:
            point=points[old.co.x]
            handle(point,'left',old.handle_left)
            handle(point,'right',old.handle_right)
    for tick,left_side in ((first-1,True),(last+1,False)):
        guard=points.get(tick)
        if guard is None:
            raise ValueError('边界附近已有小数帧，请把端点移到相邻关键姿态')
        if any(k.co.x==tick for k in keys):
            continue
        if tick<keys[0].co.x or tick>keys[-1].co.x:
            guard.interpolation='LINEAR'
            if (left_side and tick<keys[0].co.x) or (not left_side and tick>keys[-1].co.x):
                points[tick-1 if left_side else tick+1].interpolation='LINEAR'
            elif left_side:
                points[keys[-1].co.x].interpolation='LINEAR'
            continue
        idx=next(i for i,k in enumerate(keys) if k.co.x>tick)
        a,b=keys[idx-1],keys[idx]
        if a.interpolation not in {'BEZIER','LINEAR','CONSTANT'}:
            raise ValueError('窗口边界跨越特殊缓动曲线，请将端点选在现有关键帧旁')
        if not left_side:
            guard.interpolation=a.interpolation
        if a.interpolation=='BEZIER':
            outer_left,guard_left,guard_right,outer_right=_bezier_halves(a,b,tick)
            if left_side:
                handle(points[a.co.x],'right',outer_left)
                handle(guard,'left',guard_left)
            else:
                handle(guard,'right',guard_right)
                handle(points[b.co.x],'left',outer_right)
    curve.update()


def preview(context,rig,spec):
    if set(spec)-{'actor','first','last','fade','bones'}:
        raise ValueError('Rigify FK 使用 bones 的 rotation 或 keys。手脚 IK 位移请另行预览')
    scene=context.scene
    first=spec.get('first',scene.frame_current)
    last=spec.get('last',first)
    fade=spec.get('fade',0 if first==last else 4)
    if (any(type(v)!=int for v in (first,last,fade)) or not scene.frame_start<=first<=last<=scene.frame_end
            or last-first>3000 or not 0<=fade<=120):
        raise ValueError('动作修整帧范围无效')
    rows=spec.get('bones')
    if not isinstance(rows,list) or not rows:
        raise ValueError('请在 bones 中指定 FK 控制部位与局部旋转')
    ad=rig.animation_data
    if (len(rig.users_scene)!=1 or not ad or not ad.action or ad.use_tweak_mode or
            (ad.use_nla and any(t.strips and not t.mute for t in ad.nla_tracks))):
        raise ValueError('请选择单场景、有独立动作且未混合 NLA 的 Rigify 演员')
    controls=_controls(rig,rows,first,last)
    original=ad.action
    baseline={(c.data_path,c.array_index):c for c in action_curves(original,ad.action_slot)}
    channels={}
    for control,prop,_,_ in controls.values():
        path=control.path_from_id(prop)
        values=tuple(getattr(control,prop))
        for i in range(len(values)):
            curve=baseline.get((path,i))
            if curve and (curve.mute or curve.lock or curve.modifiers or curve.sampled_points):
                raise ValueError('控制器曲线已锁定、静音或包含修改器/采样，请使用独立可编辑动作：'+control.name)
        channels[path]=(control,prop,values)
    saved=agent_animation.capture_placements(scene)
    clock=(scene.frame_current,scene.frame_subframe)
    camera=scene.camera
    candidate=None
    changed=set()
    samples={}
    token=uuid.uuid4().hex
    try:
        for frame in range(first,last+1):
            if (scene.frame_current,scene.frame_subframe)!=(frame,0.):
                scene.frame_set(frame)
            if rig.hide_render or rig.hide_viewport:
                raise ValueError('所选范围包含隐藏的演员')
            for name,(control,prop,switch,offsets) in controls.items():
                if switch is not None and float(switch['IK_FK'])<.999:
                    raise ValueError('所选范围包含 IK 或混合曝光，请选择该肢体处于 FK 的连续帧段：'+name)
                ref=getattr(control,prop).copy()
                base=ref.copy() if prop=='rotation_quaternion' else ref.to_quaternion()
                strength=min(1.,(frame-first+1)/(fade+1),(last-frame+1)/(fade+1))
                rotation=base @ Quaternion().slerp(agent_animation._rotation_at(offsets,frame),strength)
                if rotation.dot(base)<0:
                    rotation.negate()
                samples[name,frame]=rotation if prop=='rotation_quaternion' else rotation.to_euler(ref.order,ref)
        candidate=agent_animation.begin_copy(scene,rig,spec,token)
        for name,(control,prop,_,_) in controls.items():
            for frame in range(first,last+1):
                setattr(control,prop,samples[name,frame])
                control.keyframe_insert(prop,frame=frame,group=control.name)
        for curve in action_curves(candidate,ad.action_slot):
            channel=channels.get(curve.data_path)
            if not channel:
                continue
            for point in curve.keyframe_points:
                if first<=point.co.x<=last:
                    point.interpolation='LINEAR'
            if (curve.data_path,curve.array_index) in baseline:
                _guard_curve(curve,baseline[curve.data_path,curve.array_index],first,last)
            else:
                for frame in (first-1,last+1):
                    if scene.frame_start<=frame<=scene.frame_end:
                        p=curve.keyframe_points.insert(frame,channel[2][curve.array_index],options={'FAST'})
                        p.interpolation='LINEAR'
                curve.update()
        transaction=json.loads(scene[agent_animation.TRANSACTION])
        transaction['placement_frame']=list(clock)
        transaction['channels']=[[control.name,prop,values,[i for i in range(len(values)) if (path,i) not in baseline]]
                                 for path,(control,prop,values) in channels.items()]
        scene[agent_animation.TRANSACTION]=json.dumps(transaction,ensure_ascii=False)
        if first<=clock[0]+clock[1]<=last:
            changed={(c,p) for c,p,_ in channels.values()}
        return dict(preview_id=token,actor=rig.name,original_action=original.name,action=candidate.name,
                    rig='RIGIFY',edit='FK',controls={name:entry[0].name for name,entry in controls.items()})
    except Exception:
        if candidate is not None:
            agent_animation.finish(context,False,token)
        raise
    finally:
        scene.frame_set(clock[0],subframe=clock[1])
        scene.camera=camera
        agent_animation.restore_placements(saved,changed)
        context.view_layer.update()
