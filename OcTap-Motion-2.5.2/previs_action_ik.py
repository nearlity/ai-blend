"""Bake the current FK performance to editable, native Blender IK targets."""
from contextlib import contextmanager
import json
import math

import bpy
from mathutils import Quaternion

from .compat import action_curves

FLAG = 'octap_ik_performance'
PREFIX = 'OcTap IK · '
BODY = PREFIX + '骨盆'
LIMBS = {'手': ('upper_arm', 'forearm', 'hand'), '脚': ('thigh', 'shin', 'foot')}
FULL_BODY_IK = True
CONTROL_GUARD = 'octap_ik_control_guard'
REACH = PREFIX + '骨盆可达'
REACH_LIMIT = PREFIX + '腿长'
REACH_FLAG = 'octap_ik_reach_enabled'


def handles():
    for side, label in (('left', '左'), ('right', '右')):
        for kind, parts in LIMBS.items():
            yield PREFIX + label + kind, [side + '_' + name for name in parts]


def bend_handle(name):
    # FBX names can be namespaced. The mapping code interprets a final colon
    # as the start of a deform-bone name; keep helpers out of that namespace.
    return PREFIX+'弯曲 · '+name.replace(':','_')


def ensure_bends(context,session):
    rig=session.rig
    names=[session.names[n] for _,parts in handles() for n in parts[:2]]
    present=[bend_handle(n) in rig.pose.bones for n in names]
    if all(present) and all(rig.pose.bones[n].constraints.get(PREFIX+'弯曲') for n in names):
        return
    if any(present):
        raise ValueError('角色包含不完整的同名 IK 调整骨，请先检查骨架')
    session.ik_setup_frame=session.scene.frame_current,session.scene.frame_subframe
    if rig.data.users>1 and not session.ik_old_data:
        session.ik_old_data=rig.data
        rig.data=rig.data.copy()
    session.ik_bends_created=True
    with editing(context,rig) as bones:
        for name in names:
            src=bones[name]
            ctrl=bones.new(bend_handle(name))
            ctrl.head,ctrl.tail,ctrl.roll=src.head.copy(),src.tail.copy(),src.roll
            ctrl.use_deform=False
    for name in names:
        owner=rig.pose.bones[name]
        ctrl=rig.pose.bones[bend_handle(name)]
        ctrl.custom_shape=owner.custom_shape
        ctrl.custom_shape_scale_xyz=(0,0,0)
        con=owner.constraints.new('COPY_TRANSFORMS')
        con.name=PREFIX+'弯曲'
        con.target,con.subtarget=rig,ctrl.name
        con.owner_space=con.target_space='LOCAL'
        con.mix_mode='BEFORE_FULL'
        influence(rig,con)
        owner.constraints.move(len(owner.constraints)-1,0)


def supported(session):
    rig = session.rig
    from .previs_widgets import standard_character
    return ((rig.get('octap_previs_character_family')=='BLOCK' or standard_character(rig))
            and all(key in session.names for _, parts in handles() for key in parts))


def active(session):
    bones = session.rig.pose.bones
    return bool(session.edit.get(FLAG)) and BODY in bones and all(name in bones for name, _ in handles())


@contextmanager
def editing(context, rig):
    layer = context.view_layer
    previous = layer.objects.active
    selected = list(context.selected_objects)
    mode = previous.mode if previous else 'OBJECT'
    if mode != 'OBJECT':
        bpy.ops.object.mode_set(mode='OBJECT')
    try:
        for obj in selected:
            obj.select_set(False)
        rig.select_set(True)
        layer.objects.active = rig
        bpy.ops.object.mode_set(mode='EDIT')
        yield rig.data.edit_bones
    finally:
        if rig.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')
        rig.select_set(False)
        for obj in selected:
            obj.select_set(True)
        layer.objects.active = previous
        if previous and mode != 'OBJECT':
            bpy.ops.object.mode_set(mode=mode)


def action_switch(rig, driver, flag=FLAG):
    driver.type = 'SUM'
    var = driver.variables.new()
    var.type = 'SINGLE_PROP'
    target = var.targets[0]
    target.id = rig
    target.data_path = 'animation_data.action["' + flag + '"]'
    target.use_fallback_value = True
    target.fallback_value = 0.


def influence(rig, constraint, flag=FLAG):
    # Switching back to any unconverted Action also switches its rig back to FK.
    constraint.influence = 0.
    action_switch(rig,constraint.driver_add('influence').driver,flag)


def protect_translations(session):
    if not FULL_BODY_IK or not supported(session) or session.rig.library:
        return
    movable = {'motion_root', session.names.get('hips'), BODY, *(name for name, _ in handles())}
    for bone in session.rig.pose.bones:
        if bone.name not in movable:
            bone.lock_location = (True, True, True)


def _existing_driver(owner, path, index=0):
    return owner.animation_data and owner.animation_data.drivers.find(path,index=index)


def protect_ik_controls(rig, names):
    if not FULL_BODY_IK or CONTROL_GUARD in rig or rig.data.users > 1 or rig.library:
        return False
    driven = {names[key] for _, chain in handles() for key in chain}
    hips = rig.pose.bones[names['hips']]
    driven.add(hips.name)
    select_paths = []
    for name in sorted(driven):
        bone = rig.data.bones[name]
        path = bone.path_from_id('hide_select')
        if not bone.hide_select and not _existing_driver(rig.data,path):
            action_switch(rig,rig.data.driver_add(path).driver)
            select_paths.append(path)
    lock_path = hips.path_from_id('lock_location')
    lock_axes = []
    for axis, locked in enumerate(hips.lock_location):
        if not locked and not _existing_driver(rig,lock_path,axis):
            action_switch(rig,rig.driver_add(lock_path,axis).driver)
            lock_axes.append(axis)
    rig[CONTROL_GUARD] = json.dumps(dict(select=select_paths, lock=lock_path, axes=lock_axes))
    return True


def _remove_ik_control_guard(rig):
    stored = rig.get(CONTROL_GUARD)
    if not stored:
        return
    record = json.loads(stored)
    for path in record['select']:
        rig.data.driver_remove(path)
        rig.data.path_resolve(path.rsplit('.',1)[0]).hide_select = False
    hips = rig.path_resolve(record['lock'].rsplit('.',1)[0])
    for axis in record['axes']:
        rig.driver_remove(record['lock'],axis)
        hips.lock_location[axis] = False
    del rig[CONTROL_GUARD]


def _reach_steps():
    legs = [(name, parts) for name, parts in handles() if parts[-1].endswith('_foot')]
    for index, (name, parts) in enumerate([*reversed(legs), *reversed(legs)]):
        step = REACH + f' {index+1}'
        yield step+' · 髋', step+' · 骨盆', name, parts


def _install_reach(context, session):
    rig, names = session.rig, session.names
    steps = list(_reach_steps())
    with editing(context, rig) as bones:
        pelvis = bones[names['hips']]
        axis = pelvis.tail - pelvis.head
        parent = bones[BODY]
        for hip_name, pelvis_name, _, (upper, _, _) in steps:
            hip = bones.new(hip_name)
            hip.head = bones[names[upper]].head
            hip.tail, hip.roll = hip.head+axis, pelvis.roll
            hip.parent, hip.use_deform = parent, False
            carrier = bones.new(pelvis_name)
            carrier.head, carrier.tail, carrier.roll = pelvis.head, pelvis.tail, pelvis.roll
            carrier.parent, carrier.use_deform = hip, False
            parent = carrier
    for hip_name, pelvis_name, target, (upper, lower, end) in steps:
        for name in (hip_name, pelvis_name):
            bone = rig.data.bones[name]
            bone.hide = True
            bone.hide_select = True
        bone = rig.pose.bones[hip_name]
        thigh, shin, ankle = (rig.data.bones[names[p]].head_local for p in (upper,lower,end))
        limit = bone.constraints.new('LIMIT_DISTANCE')
        limit.name = REACH_LIMIT
        limit.target, limit.subtarget = rig, target
        limit.distance = (shin-thigh).length+(ankle-shin).length
        limit.limit_mode = 'LIMITDIST_INSIDE'
        limit.owner_space = limit.target_space = 'POSE'
        influence(rig,limit,REACH_FLAG)
    hips = rig.pose.bones[names['hips']]
    location = hips.constraints.new('COPY_LOCATION')
    location.name = REACH
    location.target, location.subtarget = rig, steps[-1][1]
    location.owner_space = location.target_space = 'POSE'
    influence(rig,location,REACH_FLAG)


def _reach_bone_names():
    return [name for hip,carrier,_,_ in _reach_steps() for name in (hip,carrier)]


def _add_reach_to_existing(context, session):
    rig = session.rig
    if rig.data.users>1 and not session.ik_old_data:
        session.ik_old_data = rig.data
        rig.data = rig.data.copy()
    session.ik_setup_frame = session.scene.frame_current,session.scene.frame_subframe
    session.ik_reach_created = True
    _install_reach(context,session)


def _reach_sample_times(session):
    curves = action_curves(session.edit,session.rig.animation_data.action_slot)
    times = {float(key.co.x) for curve in curves for key in curve.keyframe_points}
    if times:
        times.update(range(math.ceil(min(times)),math.ceil(max(times))))
    else:
        times.add(session.scene.frame_current_final)
    return sorted(times)


def ensure_reach(context, session):
    """Upgrade an existing IK rig only if its authored pose remains intact."""
    if not FULL_BODY_IK or session.edit.get(REACH_FLAG) or not supported(session):
        return
    rig,scene,names = session.rig,session.scene,session.names
    hips = rig.pose.bones[names['hips']]
    body = hips.constraints.get(BODY)
    if rig.library or not rig.visible_get() or not body or body.mix_mode != 'REPLACE':
        return
    needs_install = REACH not in hips.constraints
    if needs_install and any(name in rig.data.bones for name in _reach_bone_names()):
        return
    frame,subframe = scene.frame_current,scene.frame_subframe
    landmarks = [names['hips'],*(names[k] for _,parts in handles()
                 for k in parts[1:] if parts[-1].endswith('_foot'))]
    baseline = {}
    previous_data = session.ik_old_data
    try:
        session.edit[REACH_FLAG] = 0.
        for time in _reach_sample_times(session):
            scene.frame_set(math.floor(time),subframe=time%1)
            if not rig.hide_render:
                baseline[time] = [rig.pose.bones[name].matrix.copy() for name in landmarks]
        if not baseline:
            del session.edit[REACH_FLAG]
            return
        scene.frame_set(frame,subframe=subframe)
        if needs_install:
            _add_reach_to_existing(context,session)
        session.edit[REACH_FLAG] = 1.
        session.edit.update_tag()
        rig.update_tag()
        for time,expected in baseline.items():
            scene.frame_set(math.floor(time),subframe=time%1)
            for name,old in zip(landmarks,expected):
                matrix = rig.pose.bones[name].matrix
                distance = (rig.matrix_world.to_3x3() @ (matrix.translation-old.translation)).length
                angle = matrix.to_quaternion().rotation_difference(old.to_quaternion()).angle
                angle = min(angle,math.tau-angle)
                if distance>.004 or angle>math.radians(2):
                    del session.edit[REACH_FLAG]
                    rig.update_tag()
                    scene.frame_set(frame,subframe=subframe)
                    if needs_install:
                        _drop_reach(context,rig)
                        session.ik_reach_created = False
                    if session.ik_old_data is not None and previous_data is None:
                        temporary = rig.data
                        rig.data = session.ik_old_data
                        session.ik_old_data = None
                        if not temporary.users:
                            bpy.data.armatures.remove(temporary)
                    rig['octap_ik_reach_migration'] = json.dumps(dict(state='kept',frame=time,bone=name,
                        distance_m=distance,angle_deg=math.degrees(angle)))
                    return
        rig['octap_ik_reach_migration'] = json.dumps(dict(state='installed',samples=len(baseline)))
    finally:
        scene.frame_set(frame,subframe=subframe)


def _drop_reach(context, rig):
    for bone in rig.pose.bones:
        for constraint in list(bone.constraints):
            if constraint.name in {REACH,REACH_LIMIT} and constraint.target==rig:
                constraint.driver_remove('influence')
                bone.constraints.remove(constraint)
    with editing(context,rig) as bones:
        for name in reversed(_reach_bone_names()):
            if name in bones:
                bones.remove(bones[name])


def synchronize_pelvis(session, changes):
    """Commit the reached pelvis before a later drag or Action key reads its control."""
    if not session.edit.get(REACH_FLAG) or not active(session):
        return
    names = {BODY, *(name for name, parts in handles() if parts[-1].endswith('_foot'))}
    if not any(bone.name in names and prop == 'location' for bone, prop, _ in changes):
        return
    rig = session.rig
    hips = rig.pose.bones[session.names['hips']]
    if REACH not in hips.constraints:
        return
    control = rig.pose.bones[BODY]
    matrix = control.matrix.copy()
    if (matrix.translation-hips.head).length < 1.e-6:
        return
    matrix.translation = hips.head
    location = rig.convert_space(pose_bone=control,matrix=matrix,from_space='POSE',to_space='LOCAL').translation
    prior = control.location.copy()
    control.location = location
    axes = {axis for bone,prop,axis in changes if bone == control and prop == 'location'}
    changes.extend((control,'location',i) for i in range(3)
                   if i not in axes and abs(prior[i]-location[i]) > 1.e-6)
    bpy.context.view_layer.update()


def seed_straight_chain(rig,names,parts,goal):
    # In a perfectly straight Mixamo T-pose a radial goal has zero Jacobian
    # in the bend direction, even with a Blender pole. Supply a small preferred
    # bend before the native solve, enabled only for this rig's IK actions.
    bones=rig.data.bones
    upper,lower,end=(bones[names[k]] for k in parts)
    axis=(end.head_local-upper.head_local).normalized()
    middle=lower.head_local-upper.head_local
    if (middle-axis*middle.dot(axis)).length>.003*middle.length:return
    left,right,head=(bones[names[key]].head_local for key in ('left_thigh','right_thigh','head'))
    forward=(left-right).cross(head-(left+right)*.5)
    bend=forward if parts[2].endswith('foot') else -forward
    hinge=lower.matrix_local.to_quaternion().inverted() @ axis.cross(-bend)
    if hinge.length<1.e-6:return
    delta=Quaternion(hinge.normalized(),math.radians(.45)).to_euler()
    hint=rig.pose.bones[lower.name].constraints.new('TRANSFORM')
    hint.name=PREFIX+'初始弯曲'
    hint.target,hint.subtarget=rig,goal
    hint.owner_space=hint.target_space='LOCAL'
    hint.map_to='ROTATION'
    hint.mix_mode_rot='AFTER'
    for index,letter in enumerate('xyz'):
        setattr(hint,'to_min_'+letter+'_rot',delta[index])
        setattr(hint,'to_max_'+letter+'_rot',delta[index])
    influence(rig,hint)


def display_handles(rig,names):
    # Older actions use a local additive pelvis handle. Draw that legacy handle
    # on the moving pelvis as well. Newly baked handles also move their actual pivot.
    ctrl=rig.pose.bones.get(BODY)
    if not ctrl or not all(name in rig.pose.bones for name,_ in handles()):return
    ctrl.custom_shape_transform=rig.pose.bones[names['hips']]
    if rig.get('octap_ik_handle_display')==1:return
    for bone in (ctrl,*(rig.pose.bones[n] for n,_ in handles())):
        for i in range(3):
            action_switch(rig,bone.driver_add('custom_shape_scale_xyz',i).driver)
    rig['octap_ik_handle_display']=1


def uninstall(context, session):
    if not (session.ik_created or session.ik_bends_created or session.ik_reach_created or session.ik_guard_created):
        return
    rig = session.rig
    if session.ik_created or session.ik_guard_created:
        _remove_ik_control_guard(rig)
    if session.ik_created and rig.get('octap_ik_handle_display'):
        for name in (BODY,*(name for name,_ in handles())):
            control=rig.pose.bones.get(name)
            if control:
                for i in range(3):control.driver_remove('custom_shape_scale_xyz',i)
        del rig['octap_ik_handle_display']
    remove={PREFIX+'弯曲'} if session.ik_bends_created else set()
    if session.ik_created:remove.update({PREFIX+'定位', PREFIX+'朝向', PREFIX+'初始弯曲', BODY, REACH, REACH_LIMIT})
    for bone in rig.pose.bones:
        for con in list(bone.constraints):
            if con.name in remove and con.target == rig:
                con.driver_remove('influence')
                bone.constraints.remove(con)
    scene = session.scene
    restore = scene.frame_current, scene.frame_subframe
    try:
        if not rig.visible_get() and session.ik_setup_frame:
            scene.frame_set(session.ik_setup_frame[0], subframe=session.ik_setup_frame[1])
        if session.ik_reach_created and not session.ik_created:
            _drop_reach(context,rig)
        with editing(context, rig) as bones:
            names=[bend_handle(session.names[n]) for _,parts in handles() for n in parts[:2]] if session.ik_bends_created else []
            if session.ik_created:
                names.extend([BODY,*(name for name,_ in handles())])
                names.extend(reversed(_reach_bone_names()))
            for name in names:
                if name in bones:bones.remove(bones[name])
    finally:
        scene.frame_set(restore[0], subframe=restore[1])
    if session.ik_old_data:
        temporary = rig.data
        rig.data = session.ik_old_data
        if not temporary.users:
            bpy.data.armatures.remove(temporary)
    session.ik_created = session.ik_bends_created = False
    session.ik_reach_created = session.ik_guard_created = False


def install(context, session):
    rig = session.rig
    names = session.names
    if not rig.visible_get() or rig.library:
        raise ValueError('请选中当前帧可见且可编辑的角色')
    session.ik_setup_frame=session.scene.frame_current,session.scene.frame_subframe
    if rig.data.users > 1:
        session.ik_old_data = rig.data
        rig.data = rig.data.copy()
    session.ik_created = True
    with editing(context, rig) as bones:
        pelvis = bones[names['hips']]
        control = bones.new(BODY)
        control.head, control.tail, control.roll = pelvis.head.copy(), pelvis.tail.copy(), pelvis.roll
        control.parent = pelvis.parent
        control.use_deform = False
        for name, parts in handles():
            tip = bones[names[parts[2]]]
            control = bones.new(name)
            control.head, control.tail, control.roll = tip.head.copy(), tip.tail.copy(), tip.roll
            control.use_deform = False
            control.parent = (bones[names[parts[0]]].parent if parts[2].endswith('hand')
                              else bones.get('motion_root'))
    pelvis = rig.pose.bones[names['hips']]
    control = rig.pose.bones[BODY]
    control.custom_shape = pelvis.custom_shape
    con = pelvis.constraints.new('COPY_TRANSFORMS')
    con.name = BODY
    con.target, con.subtarget = rig, BODY
    con.owner_space = con.target_space = 'LOCAL'
    con.mix_mode = 'REPLACE'
    influence(rig, con)
    for name, parts in handles():
        target = rig.pose.bones[name]
        end = rig.pose.bones[names[parts[2]]]
        target.custom_shape = end.custom_shape
        target.bone.color.palette = 'THEME04'
        seed_straight_chain(rig,names,parts,name)
        ik = rig.pose.bones[names[parts[1]]].constraints.new('IK')
        ik.name = PREFIX+'定位'
        ik.target, ik.subtarget = rig, name
        ik.chain_count = 2
        ik.use_stretch = False
        influence(rig, ik)
        orient = end.constraints.new('COPY_ROTATION')
        orient.name = PREFIX+'朝向'
        orient.target, orient.subtarget = rig, name
        orient.owner_space = orient.target_space = 'POSE'
        influence(rig, orient)
    display_handles(rig,names)
    if FULL_BODY_IK:
        _install_reach(context,session)
    protect_translations(session)
    protect_ik_controls(rig,names)


def linear_keys(curve, tolerance):
    """Keep endpoints and any departure from linear interpolation above tolerance."""
    points = curve.keyframe_points
    xy = [tuple(p.co) for p in points]
    if len(xy) < 2:
        return
    keep = {0, len(xy)-1}
    spans = [(0, len(xy)-1)]
    while spans:
        lo, hi = spans.pop()
        if hi-lo < 2:
            continue
        x0, y0 = xy[lo]
        x1, y1 = xy[hi]
        slope = (y1-y0)/(x1-x0)
        error, at = max((abs(y-y0-(x-x0)*slope), i)
                        for i in range(lo+1, hi) for x,y in (xy[i],))
        if error > tolerance:
            keep.add(at)
            spans.extend(((lo, at), (at, hi)))
    for i in reversed(range(len(xy))):
        if i not in keep:
            points.remove(points[i], fast=True)
    for p in points:
        p.interpolation = 'LINEAR'
    curve.update()


def convert(context, session):
    if not supported(session):
        raise ValueError('请选择内置方块人或预演标准小人')
    if active(session):
        return
    rig, scene = session.rig, session.scene
    frame, subframe = scene.frame_current, scene.frame_subframe
    old_flag = session.edit.get(FLAG)
    old_reach_flag = session.edit.get(REACH_FLAG)
    existing = [name in rig.pose.bones for name, _ in handles()]
    if (any(existing) or BODY in rig.pose.bones) and not (all(existing) and BODY in rig.pose.bones and all(
            rig.pose.bones[session.names[p[1]]].constraints.get(PREFIX+'定位') for _, p in handles())):
        raise ValueError('角色已有同名控制骨，请先检查骨架')
    sample_times = set(_reach_sample_times(session))
    saved = {}
    landmarks = [session.names[key] for _, parts in handles() for key in parts[1:]]+[session.names['hips']]
    reference = {}
    transforms=('location','rotation_quaternion','scale')
    try:
        # A user may have adjusted an animated bone here with auto-key disabled.
        # Capture that current pose before evaluating any other frame.
        if session.changed:
            pending = {bone.name: bone.matrix_basis.copy() for bone in rig.pose.bones
                       if any(key[0]==bone.name for key in session.keys)}
            scene.frame_set(frame, subframe=subframe)
            from .previs_pose_session import props
            for name, matrix in pending.items():
                bone = rig.pose.bones[name]
                evaluated = {p:tuple(getattr(bone,p)) for p in props(bone)}
                bone.matrix_basis = matrix
                for prop, values in evaluated.items():
                    for i,(old,new) in enumerate(zip(values,getattr(bone,prop))):
                        if abs(old-new)>1.e-6:
                            bone.keyframe_insert(prop,index=i,frame=frame+subframe)
            sample_times.add(frame+subframe)
        if not all(existing):
            install(context, session)
        elif FULL_BODY_IK:
            hips = rig.pose.bones[session.names['hips']]
            if (hips.constraints[BODY].mix_mode=='REPLACE' and REACH not in hips.constraints
                    and not any(name in rig.data.bones for name in _reach_bone_names())):
                _add_reach_to_existing(context,session)
            if protect_ik_controls(rig,session.names):
                session.ik_guard_created = True
        goals=[(name,session.names[parts[2]]) for name,parts in handles()]
        absolute_pelvis=rig.pose.bones[session.names['hips']].constraints[BODY].mix_mode=='REPLACE'
        if absolute_pelvis:goals.append((BODY,session.names['hips']))
        for name,_ in goals:
            bone = rig.pose.bones[name]
            saved[name] = bone.matrix_basis.copy()
        for t in sorted(sample_times):
            scene.frame_set(math.floor(t), subframe=t%1)
            if rig.get('octap_previs_actor') and rig.hide_render:
                continue
            reference[t] = [rig.pose.bones[n].matrix.copy() for n in landmarks]
            for name, tip_name in goals:
                target = rig.pose.bones[name]
                tip = rig.pose.bones[tip_name]
                basis = rig.convert_space(pose_bone=target, matrix=tip.matrix.copy(),
                                          from_space='POSE', to_space='LOCAL')
                old_rotation = target.rotation_quaternion.copy()
                target.matrix_basis = basis
                rot = target.rotation_quaternion.copy()
                rot.make_compatible(old_rotation)
                target.rotation_quaternion = rot
                for prop in (transforms if name==BODY else transforms[:2]):
                    target.keyframe_insert(prop, frame=t, group=name)
        if not reference:
            raise ValueError('此动作范围内角色没有出现')
        paths = {rig.pose.bones[n].path_from_id(p) for n in saved for p in transforms}
        for curve in action_curves(session.edit, rig.animation_data.action_slot):
            if curve.data_path not in paths:
                continue
            linear_keys(curve, .00005)
        session.edit[FLAG] = 1.
        if FULL_BODY_IK and REACH in rig.pose.bones[session.names['hips']].constraints:
            session.edit[REACH_FLAG] = 1.
        rig.update_tag()
        for t, baseline in reference.items():
            scene.frame_set(math.floor(t), subframe=t%1)
            for name,tip_name in goals:
                difference=rig.pose.bones[name].head-rig.pose.bones[tip_name].head
                if (rig.matrix_world.to_3x3() @ difference).length>.004:
                    raise ValueError(f'第 {t:g} 帧 {name} 偏离关节，已保留原动作')
            for name, expected in zip(landmarks,baseline):
                matrix = rig.pose.bones[name].matrix
                distance = (rig.matrix_world.to_3x3() @ (matrix.translation-expected.translation)).length
                angle = matrix.to_quaternion().rotation_difference(expected.to_quaternion()).angle
                if distance>.004 or min(angle, math.tau-angle)>math.radians(2):
                    raise ValueError(f'第 {t:g} 帧姿态未能匹配，已保留原动作')
        ensure_bends(context,session)
        protect_translations(session)
        session.changed = True
        session.keys.update((name,'location',0) for name in saved)
        rig.update_tag()
    except Exception:
        paths = {rig.pose.bones[n].path_from_id(p) for n in saved for p in transforms}
        for layer in session.edit.layers:
            for strip in layer.strips:
                for bag in strip.channelbags:
                    if bag.slot_handle != rig.animation_data.action_slot.handle:
                        continue
                    for curve in list(bag.fcurves):
                        if curve.data_path in paths:
                            bag.fcurves.remove(curve)
        if old_flag is None:
            session.edit.pop(FLAG, None)
        else:
            session.edit[FLAG] = old_flag
        if old_reach_flag is None:
            session.edit.pop(REACH_FLAG,None)
        else:
            session.edit[REACH_FLAG] = old_reach_flag
        for name, matrix in saved.items():
            rig.pose.bones[name].matrix_basis = matrix
        uninstall(context, session)
        raise
    finally:
        scene.frame_set(frame, subframe=subframe)


def target(session, key):
    if active(session):
        for name, parts in handles():
            if key in parts[1:]:
                return session.rig.pose.bones[name]
    return None


def bend_plane(context,rig,chain,offset,*,pole_offset=None,preferred=None):
    """Pose the two-link chain in its bend plane and let the keyed native goal hold its tip."""
    from .previs_pose_session import solve_ik
    constraint=chain[1].constraints.get(PREFIX+'定位')
    if constraint is None:return
    goal=chain[2].head.copy()+offset
    hint=chain[1].head.copy()+pole_offset if pole_offset is not None else None
    muted=constraint.mute
    try:
        constraint.mute=True
        context.view_layer.update()
        if hint is not None:
            preferred=hint-chain[0].head
        def adjust(ctx,armature,owner,rotation):
            matrix=rotation.to_matrix().to_4x4() @ owner.matrix
            matrix.translation=owner.head
            basis=armature.convert_space(pose_bone=owner,matrix=matrix,from_space='POSE',to_space='LOCAL')
            armature.pose.bones[bend_handle(owner.name)].matrix_basis=basis @ owner.matrix_basis.inverted_safe()
            ctx.view_layer.update()
        solve_ik(context,rig,chain,goal-chain[2].head,preferred=preferred,apply_rotation=adjust)
    finally:
        constraint.mute=muted
        context.view_layer.update()
