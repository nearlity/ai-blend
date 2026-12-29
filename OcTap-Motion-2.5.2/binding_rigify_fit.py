"""Fit a bundled Rigify human to a user's rest skeleton and preserve skin weights."""
import json

import bpy
from mathutils import Matrix, Vector

from . import characters, previs_rigify


def ensure_rigify():
    import addon_utils
    if not addon_utils.check('rigify')[1]:
        try:
            enabled = addon_utils.enable('rigify', default_set=True, persistent=False)
            if enabled is None:
                raise ValueError('Rigify 未完成注册')
        except Exception as exc:
            raise ValueError('无法启用 Rigify。请在偏好设置 → 插件中启用 Rigify；找不到时请安装官方完整 Blender') from exc
    if not hasattr(bpy.types, 'POSE_OT_rigify_generate'):
        raise ValueError('此 Blender 缺少 Rigify。请安装官方完整 Blender，并在偏好设置中启用 Rigify')


def _fit(context, source, mapping, meshes):
    world = source.matrix_world
    joints = {key: world @ source.data.bones[name].head_local for key, name in mapping.items()}
    ends = {key: world @ source.data.bones[name].tail_local for key, name in mapping.items()}
    up = (joints['head'] - joints['hips']).normalized()
    across = joints['left_upper_arm'] - joints['right_upper_arm']
    back = up.cross(across).normalized()
    if back.length < .9 or up.length < .9:
        raise ValueError('头、髋和双肩位置重合，请调整关节后重试')
    across = back.cross(up).normalized()
    pelvis = joints['hips']
    floor = min((v-pelvis).dot(up) for key,v in (*joints.items(),*ends.items())
                if key.endswith(('_foot','_toe')))
    origin = pelvis + up*floor
    basis = Matrix((across, back, up)).transposed().to_4x4()
    basis.translation = origin
    inv = basis.inverted()
    joints = {k: inv @ v for k,v in joints.items()}
    ends = {k: inv @ v for k,v in ends.items()}
    bpy.ops.object.armature_basic_human_metarig_add()
    meta = context.object
    meta.matrix_world = basis
    bpy.ops.object.mode_set(mode='EDIT')
    bones = meta.data.edit_bones
    rest = {b.name: (b.head.copy(), b.tail.copy(), b.z_axis.copy(), b.use_connect) for b in bones}
    ref = rest['spine'][0]
    height = (joints['head'] - joints['hips']).length
    scale = height / (rest['spine.006'][0] - ref).length
    for b in bones:
        b.use_connect = False
    fitted = {n: (joints['hips']+(h-ref)*scale,joints['hips']+(t-ref)*scale) for n,(h,t,_,_) in rest.items()}
    head = joints['head']
    neck = joints.get('neck', joints['spine'].lerp(head,.78))
    chest = joints.get('chest', joints['spine'].lerp(neck,.35))
    upper = joints.get('upper_chest', chest.lerp(neck,.5))
    spine = [joints['hips'],joints['spine'],chest,upper,neck,neck.lerp(head,.5),head,ends['head']]
    for i,(h,t) in enumerate(zip(spine,spine[1:])):
        fitted['spine'+(f'.{i:03}' if i else '')] = h,t
    for side,suffix in (('left_','.L'),('right_','.R')):
        arm,leg = joints[side+'upper_arm'],joints[side+'thigh']
        wrist,foot = joints[side+'hand'],joints[side+'foot']
        toe = joints.get(side+'toe',ends[side+'foot'])
        fitted['shoulder'+suffix] = joints.get(side+'shoulder',upper.lerp(arm,.35)),arm
        # A perfectly straight two-link chain has no Rigify pole plane.
        # Give only a degenerate elbow/knee a small anatomical preferred bend.
        for start,middle,end,sign in ((arm,'forearm',wrist,1),(leg,'shin',foot,-1)):
            line=(end-start).normalized()
            mid=joints[side+middle]
            perpendicular=mid-start-line*(mid-start).dot(line)
            epsilon=(end-start).length*.002
            if perpendicular.length < epsilon:
                hint=Vector((0,sign,0))
                if abs(line.dot(hint))>.92: hint=Vector((0,0,sign))
                hint=(hint-line*hint.dot(line)).normalized()
                joints[side+middle]=mid-perpendicular+hint*epsilon
        fitted['upper_arm'+suffix] = arm,joints[side+'forearm']
        fitted['forearm'+suffix] = joints[side+'forearm'],wrist
        fitted['hand'+suffix] = wrist,ends[side+'hand']
        fitted['thigh'+suffix] = leg,joints[side+'shin']
        fitted['shin'+suffix] = joints[side+'shin'],foot
        fitted['foot'+suffix] = foot,toe
        fitted['toe'+suffix] = toe,ends.get(side+'toe',toe+(toe-foot)*.35)
        heel = 'heel.02'+suffix
        if heel in fitted:
            h,t = fitted[heel]
            delta = foot-joints['hips']-(rest['foot'+suffix][0]-ref)*scale
            fitted[heel] = h+delta,t+delta
    for name,(h,t) in fitted.items():
        a,b,z,_ = rest[name]
        if (t-h).length <= height*1.e-6:
            raise ValueError('Rigify 关节重合，请检查 '+name+' 的骨骼映射和位置')
        bone = bones[name]
        bone.head, bone.tail = h,t
        bone.align_roll((b-a).rotation_difference(t-h) @ z)
    for b in bones:
        b.use_connect = rest[b.name][3]
    fingers=[]
    for side,suffix in (('left_','.L'),('right_','.R')):
        for key,stem in (('thumb','thumb'),('index','f_index'),('middle','f_middle'),('ring','f_ring'),('pinky','f_pinky')):
            keys=[side+key+'_'+str(i) for i in (1,2,3)]
            if not all(k in joints and (ends[k]-joints[k]).length>height*1.e-6 for k in keys):
                continue
            group=meta.data.collections.get('Fingers') or meta.data.collections.new('Fingers')
            parent=bones['hand'+suffix]
            for i,k in enumerate(keys):
                bone=bones.new(f'{stem}.0{i+1}{suffix}')
                bone.head=joints[k]
                bone.tail=joints[keys[i+1]] if i<2 else ends[k]
                bone.parent=parent
                bone.use_connect=i>0
                bone.align_roll((inv @ world).to_3x3() @ source.data.bones[mapping[k]].matrix_local.col[2].xyz)
                group.assign(bone)
                parent=bone
                if i==0: fingers.append(bone.name)
    # Auxiliary bones must live in the template as well so regenerating the
    # native rig still produces every deform group used by the user's meshes.
    body = {'hips':'spine','spine':'spine.001','chest':'spine.002','upper_chest':'spine.003',
            'neck':'spine.004','head':'spine.006'}
    for side,suffix in (('left_','.L'),('right_','.R')):
        for part in ('shoulder','upper_arm','forearm','hand','thigh','shin','foot','toe'):
            body[side+part]=part+suffix
        for key,stem in (('thumb','thumb'),('index','f_index'),('middle','f_middle'),('ring','f_ring'),('pinky','f_pinky')):
            for i in (1,2,3):
                name=f'{stem}.0{i}{suffix}'
                if name in bones: body[f'{side}{key}_{i}']=name
    template={src:body[key] for key,src in mapping.items() if key in body}
    groups={g.name for obj in meshes for g in obj.vertex_groups}
    extras=sorted((b for b in source.data.bones if b.use_deform and b.name in groups and b.name not in template),
                  key=lambda b:len(b.parent_recursive))
    accessory=[]
    for index,original in enumerate(extras):
        # Short unique ASCII keys reserve room for Rigify prefixes and mirror
        # suffixes even when the source uses the entire Blender name limit.
        bone=bones.new(f'OcTapAux{index+1:03d}')
        bone.head,bone.tail=inv @ world @ original.head_local,inv @ world @ original.tail_local
        bone.align_roll((inv @ world).to_3x3() @ original.matrix_local.col[2].xyz)
        parent=next((p for p in original.parent_recursive if p.name in template),None)
        if parent: bone.parent=bones[template[parent.name]]
        template[original.name]=bone.name
        accessory.append(bone.name)
    bpy.ops.object.mode_set(mode='OBJECT')
    for name in accessory:
        pose=meta.pose.bones[name]
        pose.rigify_type='basic.super_copy'
        pose.rigify_parameters.make_deform=True
        pose.rigify_parameters.make_control=False
    for name in fingers:
        meta.pose.bones[name].rigify_type='limbs.super_finger'
    for suffix in ('.L','.R'):
        for stem in ('upper_arm','thigh'):
            params = meta.pose.bones[stem+suffix].rigify_parameters
            params.segments = params.bbones = 1
            params.rotation_axis = 'automatic'
    if bpy.ops.pose.rigify_generate() != {'FINISHED'}:
        raise ValueError('Rigify 生成失败，请检查髋、膝、肩和肘的关节点')
    rig = meta.data.rigify_target_rig
    if not previs_rigify.generated(rig):
        raise ValueError('Rigify 未生成完整的双手、双脚控制器')
    previs_rigify.bind_limb_twist(rig,new_rig=True)
    # Rigify may generate an object at world origin even for an offset metarig.
    rig.matrix_world = basis
    meta.name = source.name+' · Rigify 模板'
    meta.hide_set(True)
    meta.hide_render = True
    rig['octap_binding_metarig'] = meta
    conversion={name:'DEF-'+fitted for name,fitted in template.items()}
    if any(name not in rig.data.bones or not rig.data.bones[name].use_deform for name in conversion.values()):
        raise ValueError('Rigify 未保留全部蒙皮组，请检查模板和附属骨骼')
    return rig,conversion


def edit_controls(context, rig):
    if not previs_rigify.generated(rig):
        raise ValueError('请选择已生成的 Rigify 人形骨架')
    if context.object and context.object.mode != 'OBJECT':
        bpy.ops.object.mode_set(mode='OBJECT')
    if previs_rigify.unanimated_mannequin(rig):
        previs_rigify.bind_limb_twist(rig)
    characters._select(context,[rig],rig)
    bpy.ops.object.mode_set(mode='POSE')
    hand = rig.data.bones['hand_ik.L']
    rig.data.bones.active = hand
    if hasattr(hand,'select'):
        hand.select = True
    else:
        rig.pose.bones[hand.name].select = True


def _remove_objects(objects):
    for obj in objects:
        data = obj.data
        bpy.data.objects.remove(obj,do_unlink=True)
        if data and data.users == 0:
            if isinstance(data,bpy.types.Mesh): bpy.data.meshes.remove(data)
            elif isinstance(data,bpy.types.Armature): bpy.data.armatures.remove(data)


def upgrade(context, source, *, stage=False):
    ensure_rigify()
    if source is None or source.type != 'ARMATURE':
        raise ValueError('请先选择已绑定的人形骨架或它的网格')
    if previs_rigify.generated(source):
        edit_controls(context,source)
        return source
    mapping = characters.validate_mapping(source,characters.auto_mapping(source))
    meshes = [obj for obj in context.scene.objects if obj.type=='MESH' and obj.find_armature()==source]
    if not meshes or not all(any(m.type=='ARMATURE' and m.object==source and m.use_vertex_groups for m in o.modifiers)
                             and any(g.name in source.data.bones for g in o.vertex_groups) for o in meshes):
        raise ValueError('请先给角色网格绑定顶点组权重，再创建 Rigify 副本')
    if context.object and context.object.mode != 'OBJECT': bpy.ops.object.mode_set(mode='OBJECT')
    active, selection = context.view_layer.objects.active,list(context.selected_objects)
    before = set(bpy.data.objects)
    raw = {o: (characters.source_for_copy(context.scene,o) if stage else o) for o in meshes}
    visibility = json.loads(source['octap_source_visibility']) if stage else dict(
        version=1,view_layer=context.view_layer.name,sources=[
            dict(name=o.name,hide_render=o.hide_render,hide_viewport=o.hide_viewport,hide_layer=o.hide_get()) for o in meshes])
    try:
        rig,conversion = _fit(context,source,mapping,meshes)
        rig.name = (source.name+' · Rigify IK') if not stage else 'OcTap 绑定角色 · Rigify IK'
        rig.show_in_front = True
        for obj in meshes:
            clone = obj.copy()
            clone.data = obj.data.copy()
            context.collection.objects.link(clone)
            clone.name = raw[obj].name+' · Rigify IK'
            world = obj.matrix_world.copy()
            clone.parent = rig
            clone.parent_type = 'OBJECT'
            clone.matrix_world = world
            for modifier in clone.modifiers:
                if modifier.type=='ARMATURE' and modifier.object==source: modifier.object=rig
            renames = [(g, conversion[g.name]) for g in clone.vertex_groups if g.name in conversion and conversion[g.name]!=g.name]
            for index,(g,_) in enumerate(renames): g.name=f'__octap_bind_{index}__'
            for g,name in renames:
                if clone.vertex_groups.get(name): raise ValueError('顶点组重名，请先区分蒙皮组与遮罩组：'+name)
                g.name=name
            clone['octap_source'] = raw[obj].name
            clone['octap_source_object'] = raw[obj]
            clone.hide_viewport=obj.hide_viewport
            clone.hide_render=obj.hide_render
            clone.hide_set(obj.hide_get())
        for bone in rig.pose.bones:
            if 'IK_FK' in bone: bone['IK_FK']=0.
        for bc in rig.data.collections_all:
            if bc.name.endswith((' (FK)',' (Tweak)')): bc.is_visible=False
        rig['octap_source_visibility'] = json.dumps(visibility,ensure_ascii=False)
        rig['octap_mapping'] = json.dumps(previs_rigify.mapping(rig))
        if stage: rig['octap_binding_guides']=source['octap_binding_guides']
        else: rig['octap_source_armature']=source
        edit_controls(context,rig)
        characters.save_profile(rig)
        if stage:
            _remove_objects([*meshes,source])
        else:
            for o in (source,*meshes):
                o.hide_set(True)
                o.hide_render=True
        return rig
    except Exception:
        if context.object and context.object.mode!='OBJECT': bpy.ops.object.mode_set(mode='OBJECT')
        _remove_objects(set(bpy.data.objects)-before)
        characters._select(context,selection,active)
        raise


def build_from_guides(context):
    ensure_rigify()
    guides = characters.find_guides(context)
    markers = characters.visible_binding_markers(context.view_layer,guides)
    selected,active = list(context.selected_objects),context.view_layer.objects.active
    stage = characters.build_rig(context,guides,register_profile=False)
    try:
        return upgrade(context,stage,stage=True)
    except Exception:
        chars = characters.binding_copies(context.scene,stage)
        characters._restore_visibility(context.scene,json.loads(stage['octap_source_visibility']))
        _remove_objects([*chars,stage])
        for obj in markers: obj.hide_set(False)
        characters._select(context,selected,active)
        raise
