"""Read the selected character's evaluated joints and its actual animation controls."""
from . import characters, previs_cast, previs_rigify
from .base_bodies import NAMES
from .previs_person import character


def joints(rig):
    kind = characters.rig_kind(rig)
    if kind == 'RIGIFY':
        return previs_rigify.mapping(rig)
    if kind == 'RIGIFY_META':
        return {}
    result = characters.auto_mapping(rig, fill_missing=True)
    for name in NAMES:
        if name in rig.pose.bones:
            result.setdefault(name, name)
    return result


def head_skin(rig, names):
    head = names.get('head')
    if not head:
        return ()
    if head.startswith('ORG-'):
        deform = 'DEF-' + head[4:]
        if deform in rig.data.bones and rig.data.bones[deform].use_deform:
            return (deform,)
    return (head,) if rig.data.bones[head].use_deform else ()


def _limb_mode(value):
    # Same tolerance and arithmetic as the final subframe validation.
    return 'IK' if abs(value) <= .001 else 'FK' if abs(value-1.) <= .001 else 'MIXED'


def segment_modes(rig, first, last, curves):
    """Read direct switch curves without evaluating or altering the user's scene."""
    modes = {}
    for end in ('left_hand','right_hand','left_foot','right_foot'):
        parent = previs_rigify.limb(rig, end)[0]
        path = parent.path_from_id() + '["IK_FK"]'
        if any(d.data_path == path and not d.mute for d in rig.animation_data.drivers):
            modes[end] = 'UNVERIFIED'
            continue
        curve = curves.get((path,0))
        if curve is None or curve.mute or (curve.group and curve.group.mute):
            modes[end] = _limb_mode(float(parent['IK_FK']))
        else:
            states = {_limb_mode(curve.evaluate(i/2.)) for i in range(first*2,last*2+1)}
            modes[end] = next(iter(states)) if len(states)==1 else 'SWITCHING'
    return modes


def describe(rig):
    kind = characters.rig_kind(rig)
    if kind == 'RIGIFY':
        limbs = previs_rigify.limb_controls(rig)
        for item in limbs.values():
            item['mode'] = _limb_mode(item['ik_fk'])
        modes = {item['mode'] for item in limbs.values()}
        axial=previs_rigify.control_mapping(rig)
        torso={name:axial[name] for name in ('hips','spine','chest','upper_chest','neck','head') if name in axial}
        return dict(rig=kind, control_mode=next(iter(modes)) if len(modes) == 1 else 'MIXED',
                    controls=dict(root='root', torso='torso', head='head', spine=torso, limbs=limbs))
    if kind == 'RIGIFY_META':
        return dict(rig=kind, control_mode='METARIG', controls={}, next='Generate Rig')
    names = joints(rig)
    if kind == 'CONTROL_RIG':
        return dict(rig=kind, control_mode='UNVERIFIED', controls={})
    # An external IK constraint does not imply an identifiable Rigify switch.
    ik = [c for bone in rig.pose.bones for c in bone.constraints if c.type == 'IK' and not c.mute]
    if ik:
        targets = [dict(object=c.target.name, bone=c.subtarget or None) for c in ik if c.target]
        return dict(rig=kind, control_mode='CONSTRAINED', controls=dict(ik_targets=targets))
    controls = {key:value for key,value in names.items() if key in NAMES}
    return dict(rig=kind, control_mode='FK', controls=controls)


def selected_target(context):
    active = context.view_layer.objects.active
    rig = character(active) if active and active.select_get() else None
    if rig is None:
        from .target_sync import is_valid_target
        target=context.scene.octap_motion.target
        if is_valid_target(context,target):
            active=rig=target
    if rig is None or 'octap_previs_actor' in rig:
        return None
    if previs_rigify.metarig(rig):
        raise ValueError('当前选中 Rigify 元骨架，请 Generate Rig 后选择已绑定的控制骨架')
    if active.type == 'MESH' and active not in previs_cast.source_parts(context.scene, rig):
        return None
    # Keep an explicitly selected, bound character. Ignore ordinary armature props.
    if previs_cast.source_parts(context.scene, rig):
        previs_cast.character_source(context.scene, rig)
        return rig
    if previs_rigify.generated(rig):
        raise ValueError('当前 Rigify 控制骨架尚无绑定网格，请先绑定角色')
    return None


def actors(scene, active):
    settings = scene.octap_motion_shots
    selected = character(active) if active and active.select_get() else None
    bound = set(previs_cast.scene_rigs(scene))
    assigned = {slot.target for slot in settings.cast_overrides if slot.target}
    if settings.cast_source == 'SCENE' and settings.cast_target:
        assigned.add(settings.cast_target)
    rows = []
    for rig in scene.objects:
        if rig.type != 'ARMATURE':
            continue
        project_actor = 'octap_previs_actor' in rig
        if not (project_actor or rig in bound or rig in assigned or
                previs_rigify.metarig(rig) or previs_rigify.generated(rig)):
            continue
        rows.append(dict(name=rig.name, shot=str(rig.get('octap_previs_shot_id','')),
                         project_actor=project_actor, cast_target=rig in assigned, selected=rig==selected,
                         skinned=bool(previs_cast.source_parts(scene,rig)),
                         source_character=rig.get('octap_custom_character'),
                         library_character_id=rig.get('octap_library_character_id'),
                         **describe(rig)))
    return rows


def link_cast(scene, original, targets):
    """Give an independent source scene read access to the selected rigs and bound skins."""
    for rig in targets:
        sources = (original, original.octap_motion_shots.original_scene)
        source = next((s for s in sources if s and previs_cast.source_parts(s, rig)), None)
        if source is None:
            raise ValueError('指定角色的绑定网格不在来源场景中：' + rig.name)
        _, parts, _ = previs_cast.character_source(source, rig)
        for obj in (rig, *parts):
            if obj.name not in scene.objects:
                scene.collection.objects.link(obj)


def project_cast(scene):
    """Recover named custom assignments in a portable project without its old source scene."""
    sources={}
    source_names={}
    original=scene.octap_motion_shots.original_scene or scene
    for rig in scene.objects:
        if rig.type!='ARMATURE' or 'octap_previs_actor' not in rig or not rig.get('octap_custom_character'):
            continue
        identity=str(rig.get('octap_previs_identity') or rig['octap_previs_actor'])
        if not identity.isdecimal() or not 1<=int(identity)<=30:
            continue
        name=rig['octap_custom_character']
        if identity in source_names and source_names[identity]!=name:
            raise ValueError('此工程同一人物编号使用多个角色，请在预演选角中指定新版本的角色')
        source_names[identity]=name
        template=original.objects.get(name)
        if not template or template.type!='ARMATURE' or not previs_cast.source_parts(original,template):
            template=rig
        sources.setdefault(int(identity),template)
    return sorted(sources.items())


def native_edit_route(scene, rig, frames, joint, *, holds=()):
    """Group visible exposures by the currently active native control on each limb."""
    from .agent_animation import capture_placements, restore_placements
    from .agent_rig_fk import AXIAL, limb_bones
    targets=('left_hand','right_hand','left_foot','right_foot') if joint=='AUTO' else (joint,)
    animation=rig.animation_data
    if animation.use_tweak_mode or (animation.use_nla and any(t.strips and not t.mute for t in animation.nla_tracks)):
        return dict(status='requires_native_controls',actor=rig.name,rig='RIGIFY',next='motion_actor_pose',
                    ik_windows={},reason='当前 NLA 在混合动作。请在独立动作副本上编辑原生控制器。')
    switches={target:previs_rigify.limb(rig,target)[0] for target in targets}
    windows={mode:{name:[] for name in targets} for mode in ('IK','FK','MIXED')}
    clock=(scene.frame_current,scene.frame_subframe)
    camera=scene.camera
    saved=capture_placements(scene)
    try:
        for frame in frames:
            if (scene.frame_current,scene.frame_subframe)!=(frame,0.):
                scene.frame_set(frame)
            for name,switch in switches.items():
                if rig.hide_render or rig.hide_viewport:
                    continue
                if any(r['target']==name and r['first']<=frame<=r['last'] for r in holds):
                    continue
                value=float(switch['IK_FK'])
                mode=_limb_mode(value)
                spans=windows[mode][name]
                if spans and spans[-1][1]==frame-1:
                    spans[-1][1]=frame
                else:
                    spans.append([frame,frame])
    finally:
        if (scene.frame_current,scene.frame_subframe)!=clock:
            scene.frame_set(clock[0],subframe=clock[1])
        scene.camera=camera
        restore_placements(saved)
    return dict(status='requires_native_controls',actor=rig.name,rig='RIGIFY',
                reason='按当前 Rigify 开关将帧段对应到原生控制器，保留原动作。',
                next='motion_adjust_animation' if any(windows['IK'].values()) or any(windows['FK'].values()) else 'motion_actor_pose',
                hand_contacts=[r for r in holds if r['target'] in targets],
                ik_windows=windows['IK'],fk_windows=windows['FK'],mixed_windows=windows['MIXED'],
                fk_bones={name:limb_bones(name) for name in targets},independent_bones=list(AXIAL),
                pose_tool='motion_actor_pose',review_tool='motion_review_previs',
                instructions='在对应可见帧段提交 spec.actor、first、last。FK 用 bones 的规范名和局部角度 rotation 或 keys。IK 用 ik_targets 的 name 和世界空间位移 offset（米）。混合肢体先核对，独立头和躯干仍可局部旋转。')
