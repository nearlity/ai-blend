"""Bounded FK corrections on an Action copy, with durable apply/cancel state."""
import bisect, json, math, uuid
import bpy
from mathutils import Euler, Quaternion, Vector
from .base_bodies import NAMES

TRANSACTION='octap_agent_animation_preview'
_REF_PREFIX='octap_agent_preview_refs_'


def capture_placements(scene):
    """Frame sampling can replace unkeyed values even when returning to the same frame."""
    objects=set()
    bones=[]
    cameras=set()
    for obj in scene.objects:
        if obj.type not in {'ARMATURE','CAMERA'}:
            continue
        if obj.type=='ARMATURE':
            bones.extend(obj.pose.bones)
        else:
            cameras.add(obj.data)
        while obj is not None and obj not in objects:
            objects.add(obj)
            obj=obj.parent
    rows=[]
    for target in (*objects,*bones):
        rotation={'QUATERNION':'rotation_quaternion','AXIS_ANGLE':'rotation_axis_angle'}.get(target.rotation_mode,'rotation_euler')
        props=['location',rotation,'scale']
        if isinstance(target,bpy.types.Object):
            props.extend(('delta_location','delta_rotation_quaternion','delta_rotation_euler','delta_scale'))
        rows.extend((target,prop,tuple(getattr(target,prop))) for prop in props)
    for bone in bones:
        rows.extend((bone,'["'+key+'"]',bone[key]) for key in ('IK_FK','pole_vector') if key in bone)
    rows.extend((camera,prop,getattr(camera,prop)) for camera in cameras
                for prop in ('lens','shift_x','shift_y','ortho_scale'))
    return rows


def restore_placements(rows, edited=()):
    for target,prop,value in rows:
        if prop.startswith('["'):
            key=prop[2:-2]
            if (target,prop) not in edited and target[key]!=value:
                target[key]=value
                target.id_data.update_tag()
            continue
        current=getattr(target,prop)
        if (target,prop) not in edited and (tuple(current) if isinstance(value,tuple) else current)!=value:
            setattr(target,prop,value)


def begin_copy(scene, rig, spec, token):
    """Share the durable apply/discard transaction between the two FK editors."""
    if scene.get(TRANSACTION):
        raise ValueError('请先应用或取消动作修整')
    if 'intent' not in spec:
        from .agent_action_edit import require_legacy
        require_legacy(rig)
    # A freshly linked armature may not yet own a Pose. Blender 4.5 can
    # dereference it when assigning an Action slot before the first update.
    if rig.type == 'ARMATURE' and rig.pose is None:
        raise ValueError('骨架尚未更新，请稍后再试')
    ad = rig.animation_data
    original = ad.action
    slot = ad.action_slot
    index = list(original.slots).index(slot) if slot else 0
    saved_fake = original.use_fake_user
    refs = uuid.uuid4().hex
    candidate = original.copy()
    try:
        candidate.use_fake_user = False
        candidate.name = original.name+' · 助手修整'
        candidate['octap_agent_correction'] = token
        # Names and even copied Action tags can collide. ID pointers survive
        # renaming and save/reopen. Each half of a pair owns its own record.
        scene[_REF_PREFIX+refs] = dict(actor=rig, original=original, candidate=candidate)
        ad.action = candidate
        if candidate.slots:
            ad.action_slot = candidate.slots[index]
        scene[TRANSACTION] = json.dumps(dict(id=token, actor=rig.name, original=original.name,
            candidate=candidate.name, slot=index, slot_identifier=slot.identifier if slot else '',
            refs=refs, fake_user=saved_fake, spec=spec), ensure_ascii=False)
        original.use_fake_user = True
    except Exception:
        ad.action = original
        if slot:
            ad.action_slot = slot
        original.use_fake_user = saved_fake
        if scene.get(TRANSACTION):
            del scene[TRANSACTION]
        if _REF_PREFIX+refs in scene:
            del scene[_REF_PREFIX+refs]
        if not candidate.users:
            bpy.data.actions.remove(candidate,do_unlink=False)
        raise
    return candidate


def _vector(value, limit):
    if not isinstance(value,list) or len(value)!=3 or any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or abs(v)>limit for v in value):
        raise ValueError('修整坐标超出范围')
    return Vector(value)


def _rotation(value):
    return Euler([math.radians(x) for x in _vector(value,180)],'XYZ').to_quaternion()


def _rotation_samples(row, first, last):
    if set(row)=={'name','rotation'}:
        return (first,), (_rotation(row['rotation']),)
    if set(row)!={'name','keys'} or not isinstance(row['keys'],list) or not 1<=len(row['keys'])<=64:
        raise ValueError('骨骼需要旋转量或 1–64 个旋转采样')
    frames, values = [], []
    for key in row['keys']:
        if (not isinstance(key,dict) or set(key)!={'frame','rotation'} or type(key['frame'])!=int
                or not first<=key['frame']<=last or (frames and key['frame']<=frames[-1])):
            raise ValueError('骨骼旋转采样须在选定区间内且严格递增')
        rotation = _rotation(key['rotation'])
        if values and values[-1].dot(rotation)<0:
            rotation.negate()
        frames.append(key['frame'])
        values.append(rotation)
    return frames, values


def _rotation_at(samples, frame):
    frames, values = samples
    index = bisect.bisect_left(frames,frame)
    if index==0:
        return values[0]
    if index==len(frames):
        return values[-1]
    weight = (frame-frames[index-1])/(frames[index]-frames[index-1])
    return values[index-1].slerp(values[index],weight)


def _guard_interval(scene, original_curves, edited, first, last):
    source = original_curves.get((edited.data_path,edited.array_index))
    if source is None:
        return
    # A short visible track may have no original keys outside the shot. Sample
    # the Action itself, since a hidden rig need not evaluate its pose channels.
    for frame in (first-1,last+1):
        if scene.frame_start<=frame<=scene.frame_end:
            edited.keyframe_points.insert(frame, source.evaluate(frame), options={'FAST'})
    edited.update()
    # A boundary knot may affect automatic handles on adjacent sparse spans.
    times = [p.co.x for p in source.keyframe_points]
    lo = bisect.bisect_left(times,first-1)
    hi = bisect.bisect_right(times,last+1)
    start = max(scene.frame_start, math.floor(times[lo-2]) if lo>=2 else scene.frame_start)
    end = min(scene.frame_end, math.ceil(times[hi+1]) if hi+1<len(times) else scene.frame_end)
    for outer in (range(start,first),range(last+1,end+1)):
        if any(abs(edited.evaluate(f)-source.evaluate(f))>1.e-6 for f in outer):
            for f in outer:
                point=edited.keyframe_points.insert(f,source.evaluate(f),options={'FAST'})
                point.interpolation='LINEAR'
            edited.update()


def pose(scene, actor):
    from . import agent_rig
    rig=scene.objects.get(actor)
    if not rig or rig.type!='ARMATURE':raise ValueError('请选择角色骨架')
    visible=not rig.hide_render and not rig.hide_viewport
    route=agent_rig.describe(rig)
    evaluated=rig.evaluated_get(bpy.context.evaluated_depsgraph_get())
    bones=[]
    if visible:
        for name,raw in agent_rig.joints(rig).items():
            bone=evaluated.pose.bones[raw]
            rotation=bone.rotation_quaternion
            if route['control_mode']!='FK' or route['rig']=='RIGIFY' or bone.rotation_mode!='QUATERNION':
                local=evaluated.convert_space(pose_bone=bone,matrix=bone.matrix,from_space='POSE',to_space='LOCAL')
                rotation=local.to_quaternion()
            bones.append(dict(name=name,source_bone=raw,head=list(evaluated.matrix_world@bone.head),
                              tail=list(evaluated.matrix_world@bone.tail),rotation=list(rotation)))
    return dict(actor=actor,frame=scene.frame_current,visible=visible,bones=bones,**route)


def _ik_preview(context,rig,spec):
    from . import previs_rigify
    from .compat import action_curves
    if not previs_rigify.generated(rig) or set(spec)-{'actor','first','last','ik_targets'}:
        raise ValueError('手脚 IK 位移适用于已启用 IK 的 Rigify 人物')
    scene=context.scene
    first=spec.get('first',scene.frame_current)
    last=spec.get('last',first)
    if type(first)!=int or type(last)!=int or not scene.frame_start<=first<=last<=scene.frame_end or last-first>3000:
        raise ValueError('修整帧范围无效')
    targets={}
    entries=spec['ik_targets']
    if not isinstance(entries,list) or not 1<=len(entries)<=4:
        raise ValueError('请选择 1 至 4 个手脚 IK 控制器')
    for row in entries:
        if not isinstance(row,dict) or set(row)!={'name','offset'} or row['name'] not in ('left_hand','right_hand','left_foot','right_foot') or row['name'] in targets:
            raise ValueError('手脚 IK 目标无效或重复')
        targets[row['name']]=_vector(row['offset'],2.)
    ad=rig.animation_data
    if not ad or not ad.action or ad.use_tweak_mode or (ad.use_nla and any(t.strips and not t.mute for t in ad.nla_tracks)):
        raise ValueError('请选择有独立动作的 Rigify 人物')
    original,slot=ad.action,ad.action_slot
    curves={(c.data_path,c.array_index):c for c in action_curves(original,slot)}
    clock=scene.frame_current,scene.frame_subframe
    controls={k:previs_rigify.limb(rig,k) for k in targets}
    if len(rig.users_scene)!=1:
        raise ValueError('角色被多个场景共享，请先建立独立演员副本')
    placements=capture_placements(scene)
    changed=set()
    starts={k:tuple(entry[3].location) for k,entry in controls.items()}
    samples=[]
    token=uuid.uuid4().hex
    try:
        for f in range(first,last+1):
            scene.frame_set(f)
            if rig.hide_viewport or rig.hide_render or any(entry[0]['IK_FK']>.001 for entry in controls.values()):
                raise ValueError('选段包含隐藏人物或 FK，请选择可见的 IK 帧段')
            sample={}
            for key,entry in controls.items():
                bone=entry[3]
                m=bone.matrix.copy()
                m.translation+=rig.matrix_world.to_3x3().inverted_safe()@targets[key]
                sample[key]=rig.convert_space(pose_bone=bone,matrix=m,from_space='POSE',to_space='LOCAL').translation.copy()
            samples.append(sample)
        candidate=begin_copy(scene,rig,spec,token)
        for f,sample in enumerate(samples,first):
            for key,pos in sample.items():
                bone=controls[key][3]
                bone.location=pos
                bone.keyframe_insert('location',frame=f,group=bone.name)
        channels=[]
        paths={}
        for key,entry in controls.items():
            bone=entry[3]
            path=bone.path_from_id('location')
            paths[path]=starts[key]
            channels.append([bone.name,'location',starts[key],[i for i in range(3) if (path,i) not in curves]])
        for c in action_curves(candidate,ad.action_slot):
            if c.data_path not in paths:continue
            for p in c.keyframe_points:
                if first<=p.co.x<=last:p.interpolation='LINEAR'
            if (c.data_path,c.array_index) in curves:
                _guard_interval(scene,curves,c,first,last)
            else:
                for f in (first-1,last+1):
                    if scene.frame_start<=f<=scene.frame_end:c.keyframe_points.insert(f,paths[c.data_path][c.array_index],options={'FAST'})
                c.update()
        data=json.loads(scene[TRANSACTION])
        data.update(channels=channels,placement_frame=list(clock))
        scene[TRANSACTION]=json.dumps(data,ensure_ascii=False)
        changed={(entry[3],'location') for entry in controls.values()}
        return dict(preview_id=token,actor=rig.name,original_action=original.name,action=candidate.name)
    except Exception:
        if scene.get(TRANSACTION):finish(context,False,token)
        for key,entry in controls.items():entry[3].location=starts[key]
        raise
    finally:
        scene.frame_set(clock[0],subframe=clock[1])
        restore_placements(placements,changed)
        context.view_layer.update()


def preview(context, spec):
    from . import agent_pose_constraints as guard
    from .previs_characters import stable_shoulders
    scene=context.scene
    if scene.get(TRANSACTION):raise ValueError('请先应用或取消动作修整')
    if not isinstance(spec,dict):raise ValueError('动作修整参数无效')
    rig=scene.objects.get(spec.get('actor',''))
    if not rig or rig.type!='ARMATURE':raise ValueError('请选择角色骨架')
    from .agent_action_edit import managed, signed_fk_preview
    if managed(rig) or 'segment' in spec or 'action_signature' in spec:
        return signed_fk_preview(context,rig,spec)
    if 'octap_previs_actor' not in rig:raise ValueError('请选择预演中的独立演员副本')
    if set(spec)-{'actor','first','last','fade','smooth','bones','root_keys','lower_body','library_pose','hand_clearance','ik_targets'}:raise ValueError('动作修整参数无效')
    if 'ik_targets' in spec:return _ik_preview(context,rig,spec)
    from . import previs_rigify
    if previs_rigify.generated(rig):
        from . import agent_rig_fk
        return agent_rig_fk.preview(context,rig,spec)
    fixed = {'left_shoulder','right_shoulder'} if stable_shoulders(rig) else set()
    ad=rig.animation_data
    if not ad or not ad.action or ad.drivers or ad.nla_tracks or rig.constraints or any(b.constraints for b in rig.pose.bones):raise ValueError('人物包含约束或混合动画，不能直接修整')
    first=spec.get('first',scene.frame_current)
    last=spec.get('last',first)
    fade=spec.get('fade',0 if first==last else 4)
    if any(type(v)!=int for v in (first,last,fade)) or not scene.frame_start<=first<=last<=scene.frame_end or last-first>3000 or not 0<=fade<=120:raise ValueError('修整帧范围无效')
    smooth=spec.get('smooth',0.)
    if isinstance(smooth,bool) or not isinstance(smooth,(int,float)) or not 0<=smooth<=1:raise ValueError('平滑强度应为 0 至 1')
    corrections={}
    sampled=set()
    for row in spec.get('bones',[]):
        if not isinstance(row,dict) or row.get('name') not in NAMES or row['name'] not in rig.pose.bones or row['name'] in corrections:raise ValueError('骨骼修整参数无效')
        if row['name'] in fixed:raise ValueError('简化小人的肩固定在胸部，请调整对应上臂')
        corrections[row['name']]=_rotation_samples(row,first,last)
        if 'keys' in row:sampled.add(row['name'])
    keys=[]
    for key in spec.get('root_keys',[]):
        if set(key)!={'frame','offset'} or type(key['frame'])!=int or not first<=key['frame']<=last or (keys and key['frame']<=keys[-1][0]):raise ValueError('位移关键帧无效')
        keys.append((key['frame'],_vector(key['offset'],5)))
    constraints=guard.Constraints(context,rig,spec,first,last)
    if not corrections and not keys and not smooth and not (constraints.hands or constraints.mode=='HOLD' or constraints.source is not None):raise ValueError('没有动作修整内容')
    names=list(corrections) or ([n for n in NAMES if n in rig.pose.bones and n not in fixed] if smooth else [])
    if constraints.mode or constraints.source is not None:names=[n for n in names if n not in guard.LEG_NAMES]
    if keys and 'hips' not in names:names.append('hips')
    if any(rig.pose.bones[n].rotation_mode!='QUATERNION' for n in names):raise ValueError('仅支持四元数 FK 动作')
    original=ad.action
    placements=capture_placements(scene)
    edited=set()
    baseline = {bone.path_from_id(prop):tuple(getattr(bone,prop))
                for bone in rig.pose.bones for prop in ('location','rotation_quaternion')}
    old_frame=scene.frame_current;old_subframe=scene.frame_subframe;samples={n:[] for n in names}
    candidate=None;token=uuid.uuid4().hex
    try:
        # Snapshot before any edit; smoothing never feeds its own output back in.
        guards={}
        for frame in (first-1,last+1):
            if sampled and scene.frame_start<=frame<=scene.frame_end:
                scene.frame_set(frame)
                guards[frame]={n:rig.pose.bones[n].rotation_quaternion.copy() for n in names if n in sampled}
        for frame in range(first,last+1):
            if scene.frame_current!=frame:scene.frame_set(frame)
            constraints.remember(frame)
            for name in names:
                b=rig.pose.bones[name];samples[name].append((b.location.copy(),b.rotation_quaternion.copy()))
        constraints.anchor()
        candidate=begin_copy(scene,rig,spec,token)
        root_to_basis=rig.data.bones['hips'].matrix_local.to_3x3().inverted()@rig.matrix_world.to_3x3().inverted()
        previous=dict(guards.get(first-1,{}))
        for i,frame in enumerate(range(first,last+1)):
            weight=min(1.,(i+1)/(fade+1),(last-frame+1)/(fade+1)) if fade else 1.
            for name in names:
                loc,q=samples[name][i];q=q.copy()
                if smooth and 0<i<last-first:
                    a=samples[name][i-1][1];b=samples[name][i+1][1]
                    midpoint=a.slerp(b,.5)
                    # A real large gesture is not flattened by a jitter filter.
                    angle=q.rotation_difference(midpoint).angle
                    if angle<math.radians(25):q=q.slerp(midpoint,smooth*weight)
                if name in corrections:q=q@Quaternion().slerp(_rotation_at(corrections[name],frame),weight)
                bone=rig.pose.bones[name];bone.rotation_quaternion=q
                if name in previous and bone.rotation_quaternion.dot(previous[name])<0:bone.rotation_quaternion.negate()
                previous[name]=bone.rotation_quaternion.copy()
                bone.keyframe_insert('rotation_quaternion',frame=frame,group=name)
                if name=='hips' and keys:
                    before=next((k for k in reversed(keys) if k[0]<=frame),keys[0]);after=next((k for k in keys if k[0]>=frame),keys[-1])
                    t=(frame-before[0])/max(1,after[0]-before[0]);offset=before[1].lerp(after[1],t)
                    bone.location=loc+root_to_basis@offset*weight;bone.keyframe_insert('location',frame=frame,group=name)
        metrics=constraints.apply()
        from .compat import action_curves
        paths={rig.pose.bones[n].path_from_id('rotation_quaternion') for n in set(names)|constraints.names}
        if constraints.sample:paths.update(rig.pose.bones[n].path_from_id('location') for n in constraints.names)
        if keys:paths.add(rig.pose.bones['hips'].path_from_id('location'))
        original_slot=original.slots[list(candidate.slots).index(ad.action_slot)] if candidate.slots else None
        original_curves={(c.data_path,c.array_index):c for c in action_curves(original,original_slot)}
        for curve in action_curves(candidate,ad.action_slot):
            if curve.data_path in paths:
                for key in curve.keyframe_points:
                    if first<=key.co.x<=last:key.interpolation='LINEAR'
                if (curve.data_path,curve.array_index) in original_curves:
                    _guard_interval(scene,original_curves,curve,first,last)
                elif curve.data_path in baseline:
                    value=baseline[curve.data_path][curve.array_index]
                    for frame in (first-1,last+1):
                        if scene.frame_start<=frame<=scene.frame_end:
                            curve.keyframe_points.insert(frame,value,options={'FAST'})
                    curve.update()
        channels=[]
        for bone in rig.pose.bones:
            for prop in ('rotation_quaternion','location'):
                path=bone.path_from_id(prop)
                if path in paths:
                    values=baseline[path]
                    unanimated=[i for i in range(len(values)) if (path,i) not in original_curves]
                    channels.append([bone.name,prop,values,unanimated])
                    if first<=old_frame<=last:edited.add((bone,prop))
        transaction=json.loads(scene[TRANSACTION])
        transaction.update(placement_frame=[old_frame,old_subframe],channels=channels)
        scene[TRANSACTION]=json.dumps(transaction,ensure_ascii=False)
        return dict(preview_id=token,actor=rig.name,original_action=original.name,action=candidate.name,checks=metrics)
    except Exception:
        if scene.get(TRANSACTION):finish(context,False,token)
        elif candidate:bpy.data.actions.remove(candidate)
        raise
    finally:
        scene.frame_set(old_frame,subframe=old_subframe)
        restore_placements(placements,edited)
        context.view_layer.update()


def pending_actions(scene, saved):
    """Check both halves of a contact edit before detaching either Action."""
    if 'refs' in saved:
        refs = scene.get(_REF_PREFIX+saved['refs'], {})
        rig, original, candidate = (refs.get(k) for k in ('actor','original','candidate'))
    else:
        # Older saved previews contain names only.
        rig = scene.objects.get(saved['actor'])
        original = bpy.data.actions.get(saved['original'])
        candidate = bpy.data.actions.get(saved['candidate'])
    if (not isinstance(rig,bpy.types.Object) or rig.type != 'ARMATURE' or
            scene.objects.get(rig.name) != rig or not rig.animation_data or
            not candidate or rig.animation_data.action != candidate or
            candidate.get('octap_agent_correction') != saved['id']):
        raise ValueError('当前角色或动作已被替换，请先恢复预览动作')
    slot = saved['slot']
    if not isinstance(original, bpy.types.Action) or (original.slots and not 0 <= slot < len(original.slots)):
        raise ValueError('原动作或插槽已变化，请保留当前场景')
    if saved.get('slot_identifier') and (
            not original.slots or original.slots[slot].identifier != saved['slot_identifier']):
        raise ValueError('原动作插槽已改变，请先恢复插槽')
    return rig, original, candidate


def finish(context, keep, preview_id):
    scene=context.scene;raw=scene.get(TRANSACTION)
    if not raw:raise ValueError('没有动作修整预览')
    saved=json.loads(raw)
    if saved['id']!=preview_id:raise ValueError('动作预览已变化')
    if saved.get('partner'):
        from . import agent_action_edit
        return agent_action_edit.finish_group(context,keep,saved)
    rig,original,candidate=pending_actions(scene,saved)
    if keep and saved.get('action_edit'):
        from . import agent_action_edit
        agent_action_edit.validate(scene,rig,original,candidate,saved)
    if keep and saved.get('source_window'):
        from .agent_restore_animation import check_pending
        check_pending(context, dict(saved,actor=rig.name,original=original.name))
    acceptance=None
    spec=saved.get('spec',{})
    if keep and 'keys' in spec and 'shot' in spec:
        from . import agent_screen_pose
        acceptance=agent_screen_pose.assess(context,rig,spec)
        if not acceptance['can_apply']:
            row=next(row for row in acceptance['targets'] if row['status']!='passed')
            if row.get('width_residual_px',0)>row.get('width_tolerance_px',0):
                detail=f"头宽偏差 {row['width_residual_px']:.1f} px"
            elif 'residual_px' in row:
                detail=f"位置偏差 {row['residual_px']:.1f} px 或关节超出画面"
            else:
                detail=row.get('reason') or {'low_confidence':'原片置信度低于 0.65','cropped':'仅能看见裁剪轮廓','offscreen_edge':'实际关节未越过指定画边'}[row['evidence']]
            raise ValueError(f"屏幕姿势未通过：第 {row['frame']} 帧 {row['target']}，{detail}。已保留预览，可修整或取消")
    if keep:
        original.use_fake_user=True
        if saved.get('action_edit'):
            agent_action_edit.bind_variant(rig,original,candidate)
    else:
        placements=capture_placements(scene) if 'channels' in saved else []
        rig.animation_data.action=original
        if original.slots:rig.animation_data.action_slot=original.slots[saved['slot']]
        original.use_fake_user=saved['fake_user']
        scene.frame_set(scene.frame_current,subframe=scene.frame_subframe)
        edited=set()
        for name,prop,values,unanimated in saved.get('channels',[]):
            bone=rig.pose.bones.get(name)
            if bone is None:continue
            edited.add((bone,prop))
            if saved['placement_frame']==[scene.frame_current,scene.frame_subframe]:
                setattr(bone,prop,values)
            else:
                for i in unanimated:getattr(bone,prop)[i]=values[i]
        restore_placements(placements,edited)
    if 'refs' in saved:
        del scene[_REF_PREFIX+saved['refs']]
    if keep or candidate.users:
        # A second actor or NLA strip can start using this copy mid-preview.
        candidate['octap_original_action']=original.name
        candidate['octap_agent_source_action']=original
        candidate['octap_original_slot']=saved['slot']
        candidate['octap_original_fake_user']=saved['fake_user']
    else:
        bpy.data.actions.remove(candidate,do_unlink=False)
    del scene[TRANSACTION]
    context.view_layer.update()
    return dict(applied=keep,acceptance=acceptance) if acceptance is not None else dict(applied=keep)


def restore(context, actor):
    scene=context.scene
    if scene.get(TRANSACTION):raise ValueError('请先应用或取消当前动作预览')
    rig=scene.objects.get(actor)
    from .agent_action_edit import managed
    if not rig or rig.type!='ARMATURE' or ('octap_previs_actor' not in rig and not managed(rig)):raise ValueError('请选择有修整记录的演员')
    ad=rig.animation_data
    edited=ad.action if ad else None
    if not edited or not edited.get('octap_agent_correction'):raise ValueError('当前动作没有可恢复的助手修整')
    if edited.get('octap_contact_partners'):
        from . import agent_action_edit
        return agent_action_edit.restore_group(context,edited)
    old=edited.get('octap_agent_source_action') or bpy.data.actions.get(edited.get('octap_original_action',''))
    if not old:raise ValueError('找不到这一版修整前的动作')
    index=int(edited.get('octap_original_slot',0))
    if old.slots and not 0<=index<len(old.slots):raise ValueError('原动作插槽已改变')
    edited.use_fake_user=True
    if edited.get('octap_local_edits'):
        from . import agent_action_edit
        agent_action_edit.unbind_variant(rig,edited)
    ad.action=old
    if old.slots:ad.action_slot=old.slots[index]
    old.use_fake_user=bool(edited.get('octap_original_fake_user',True))
    scene.frame_set(scene.frame_current,subframe=scene.frame_subframe)
    return dict(actor=rig.name,action=old.name,edited_action=edited.name)


class OM_OT_AgentAnimation(bpy.types.Operator):
    bl_idname='octap_motion.agent_animation';bl_label='助手动作修整'
    keep:bpy.props.BoolProperty(default=False)
    def execute(self,context):
        try:
            from .compat import scene_undo
            saved=json.loads(context.scene[TRANSACTION])
            finish(context,self.keep,saved['id'])
            scene_undo(context,'应用助手动作修整' if self.keep else '取消助手动作修整')
            return {'FINISHED'}
        except Exception as exc:self.report({'ERROR'},str(exc));return {'CANCELLED'}


class OM_OT_AgentActionEdit(bpy.types.Operator):
    bl_idname = 'octap_motion.preview_action_edit'
    bl_label = '调整动作段'
    bl_description = '按已选主控的停顿或姿态预览修整，保留段外曲线与其他肢体'
    actor: bpy.props.StringProperty(options={'SKIP_SAVE'})
    control: bpy.props.StringProperty(name='四肢主控', options={'SKIP_SAVE'})
    first: bpy.props.IntProperty(name='开始帧', options={'SKIP_SAVE'})
    last: bpy.props.IntProperty(name='结束帧', options={'SKIP_SAVE'})
    anchor: bpy.props.IntProperty(name='动作锚帧', options={'SKIP_SAVE'})
    intent: bpy.props.EnumProperty(name='方式', items=[
        ('retime_release','调整停顿','移动停顿结束时刻，保留两端姿态'),
        ('pose_offset','调整姿态','FK 用局部旋转角度，IK 用局部米数')])
    shift: bpy.props.FloatProperty(name='时机变化（秒）', default=.08, min=-.5, max=.5, precision=3)
    offset: bpy.props.FloatVectorProperty(name='局部修正', default=(0.,0.,0.), precision=3)
    def invoke(self,context,event):
        from . import agent_action_edit
        from .previs_person import character
        rig = character(context.active_object)
        if not rig or not rig.animation_data or not rig.animation_data.action:
            self.report({'WARNING'},'请选择角色骨架')
            return {'CANCELLED'}
        scene = context.scene
        self.actor = rig.name
        if scene.use_preview_range:
            self.first,self.last = scene.frame_preview_start,scene.frame_preview_end
        else:
            self.first,self.last = max(scene.frame_start,scene.frame_current-12),min(scene.frame_end,scene.frame_current+12)
        self.anchor = scene.frame_current
        self.control = context.active_pose_bone.name if context.active_pose_bone else ''
        try:
            info = agent_action_edit.inspect(context,dict(actor=self.actor,first=self.first,last=self.last))
            names = [n for n,v in info['controls'].items() if not v['locked']]
            if self.control not in names and names:
                self.control = names[0]
            events = [e['frame'] for e in info['controls'].get(self.control,{}).get('events',[])
                      if e['event']=='hold_end' and self.first+2<=e['frame']<=self.last-2]
            if events:self.anchor=min(events,key=lambda f:abs(f-scene.frame_current))
            else:self.intent='pose_offset'
        except ValueError:
            self.intent='pose_offset'
        return context.window_manager.invoke_props_dialog(self,width=380)
    def draw(self,context):
        layout = self.layout
        obj = context.scene.objects.get(self.actor)
        if not obj:return
        layout.label(text=obj.name)
        layout.prop_search(self,'control',obj.pose,'bones')
        row=layout.row(align=True);row.prop(self,'first');row.prop(self,'last')
        layout.prop(self,'anchor')
        layout.prop(self,'intent')
        if self.intent=='retime_release':
            layout.prop(self,'shift')
        else:
            layout.prop(self,'offset')
            layout.label(text='FK 旋转用度，IK 位移用米')
    def execute(self,context):
        from . import agent_action_edit, licensing
        from .compat import scene_undo
        try:
            licensing.require_authorized()
            if context.scene.octap_motion.busy:raise ValueError('请等待当前任务完成')
            args = dict(actor=self.actor,controls=[self.control],first=self.first,last=self.last)
            info = agent_action_edit.inspect(context,args)
            args.update(segment=info['segment'],action_signature=info['action_signature'],intent=self.intent,
                        event_frame=self.anchor,preview_only=True)
            if self.intent=='retime_release':args['shift_seconds']=float(self.shift)
            else:args['offsets']={self.control:list(self.offset)}
            result = agent_action_edit.preview(context,args)
            scene_undo(context,'预览动作段')
            change = result['controllers'][self.control]
            self.report({'INFO'},f"主控时刻 {change['before']['count']} → {change['after']['count']}")
            return {'FINISHED'}
        except Exception as exc:
            self.report({'ERROR'},str(exc))
            return {'CANCELLED'}


def draw(layout,context):
    if context.scene.get(TRANSACTION):
        box=layout.box();box.label(text='助手动作修整预览')
        row=box.row(align=True);row.operator('octap_motion.agent_animation',text='应用修整').keep=True;row.operator('octap_motion.agent_animation',text='取消').keep=False
    elif context.active_object:
        from .previs_person import character
        rig=character(context.active_object)
        if rig and rig.animation_data and rig.animation_data.action and (
                'octap_previs_actor' in rig or rig.animation_data.action.get('octap_curve_version')):
            layout.operator(OM_OT_AgentActionEdit.bl_idname,text='调整动作段…',icon='KEY_HLT')


def register():
    bpy.utils.register_class(OM_OT_AgentAnimation)
    bpy.utils.register_class(OM_OT_AgentActionEdit)


def unregister():
    bpy.utils.unregister_class(OM_OT_AgentActionEdit)
    bpy.utils.unregister_class(OM_OT_AgentAnimation)
