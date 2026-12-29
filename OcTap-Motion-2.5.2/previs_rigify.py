"""Match the saved Rigify limb controls using evaluated pose and rest transforms."""
from contextlib import contextmanager
import math

from mathutils import Matrix,Quaternion,Vector


def generated(rig):
    """Identify a generated two-arm/two-leg Rigify human, including older files."""
    if not rig or rig.type!='ARMATURE' or not rig.data.get('rig_id'):
        return False
    bones=rig.pose.bones
    if not all(n in bones for n in ('torso','root','head','neck','ORG-spine','DEF-spine','ORG-spine.006',
                                    'spine_fk.001','spine_fk.002','spine_fk.003',
                                    'tweak_spine','tweak_spine.001','tweak_spine.002','tweak_spine.003')):
        return False
    return all(limb(rig,k) for k in ('left_hand','right_hand','left_foot','right_foot'))


def metarig(rig):
    if not rig or rig.type!='ARMATURE' or rig.data.get('rig_id'):return False
    bones=rig.pose.bones
    marker=bones.get('upper_arm.L')
    if marker is None:return False
    if not hasattr(marker,'rigify_type') and 'rigify_type' not in marker:
        # Blender 5 hides typed add-on RNA on reopening with Rigify disabled.
        # Both shipped metarigs retain their authored collection layout.
        collections=rig.data.collections
        return (all(name in bones for name in ('spine','spine.006','upper_arm.R','forearm.L','forearm.R',
                                                'thigh.L','thigh.R','shin.L','shin.R'))
                and all(f'{limb}.{side} ({role})' in collections for limb in ('Arm','Leg')
                        for side in ('L','R') for role in ('IK','FK','Tweak'))
                and 'Torso (Tweak)' in collections and 'root' not in bones)
    for name,rig_type in [('upper_arm.L','limbs.arm'),('upper_arm.R','limbs.arm'),
                          ('thigh.L','limbs.leg'),('thigh.R','limbs.leg')]:
        bone=bones.get(name)
        if not bone or (getattr(bone,'rigify_type','') or bone.get('rigify_type',''))!=rig_type:
            return False
    return True


def mapping(rig):
    """Anatomical endpoints for reading the actual constrained performance."""
    body={'hips':'spine','spine':'spine.001','chest':'spine.002','upper_chest':'spine.003',
          'neck':'spine.004','head':'spine.006'}
    for side,suffix in (('left','.L'),('right','.R')):
        for part in ('shoulder','upper_arm','forearm','hand','thigh','shin','foot','toe'):
            body[side+'_'+part]=part+suffix
        for finger,stem in (('thumb','thumb'),('index','f_index'),('middle','f_middle'),
                            ('ring','f_ring'),('pinky','f_pinky')):
            for level in range(1,4):
                body[f'{side}_{finger}_{level}']=f'{stem}.0{level}{suffix}'
    return {k:'ORG-'+v for k,v in body.items() if 'ORG-'+v in rig.pose.bones}


def control_mapping(rig):
    result={'hips':'torso','spine':'spine_fk.001','chest':'spine_fk.002','upper_chest':'spine_fk.003',
            'neck':'neck','head':'head'}
    for key,original in mapping(rig).items():
        prefix,sep,part=key.partition('_')
        if not sep or prefix not in ('left','right'):continue
        base=original[4:]
        stem,suffix=base.rsplit('.',1)
        control=stem+'_fk.'+suffix if part in ('upper_arm','forearm','hand','thigh','shin','foot','toe') else base
        if control in rig.pose.bones:result[key]=control
    return result


def unanimated_mannequin(rig):
    """Old Actions can already contain baked twist compensation on tweak controls."""
    ad=rig.animation_data
    return (not rig.library and not rig.data.library and not rig.override_library and not rig.data.override_library
            and rig.get('octap_block_preset')=='RIGIFY' and rig.get('octap_rigify_native')
            and bool(rig.get('octap_rigify_source_sha256')) and generated(rig)
            and not (ad and (ad.action or ad.nla_tracks)))


def _isolate_limb_scale(rig,upper,lower,end,suffix):
    """Keep intrarig constraints in armature space on a fresh single-segment limb.

    A non-uniform object scale introduces shear when Rigify tracks the pole and
    stretches the skin in world space. Treat this chain as one unit. Changing
    only the parent scale can flip the bend plane by half a turn.
    """
    parent='MCH-'+upper+'_parent'+suffix
    bones=rig.pose.bones
    chain=[
        (parent,'COPY_SCALE','root'),
        ('MCH-'+end+'_fk'+suffix,'COPY_SCALE',parent),
        ('MCH-'+upper+'_ik_swing'+suffix,'DAMPED_TRACK','MCH-'+upper+'_ik_target'+suffix),
        ('DEF-'+upper+suffix,'STRETCH_TO',lower+'_tweak'+suffix),
        ('DEF-'+lower+suffix,'STRETCH_TO',end+'_tweak'+suffix),
    ]
    if end=='foot':
        chain.append(('DEF-foot'+suffix,'STRETCH_TO','ORG-toe'+suffix))
    matched=[]
    for name,kind,target in chain:
        if name not in bones or target not in bones:
            return
        items=[c for c in bones[name].constraints if c.type==kind]
        if len(items)!=1:
            return
        c=items[0]
        if (c.target!=rig or c.subtarget!=target or c.mute or c.influence!=1.
                or c.owner_space!='WORLD' or c.target_space!='WORLD'):
            return
        matched.append(c)
    for c in matched:
        c.owner_space=c.target_space='POSE'


def bind_limb_twist(rig,*,new_rig=False):
    """Keep the roll of the evaluated limb on OcTap's single-segment Rigify skins.

    Rigify normally distributes twist over several segments. Damped Track
    aims the first tweak along the limb but discards roll about that axis.
    Apply the full pose rotation before the editable tweak, leaving its own
    offsets, inherited scale, IK targets and the original constraints intact.
    """
    bones=rig.pose.bones
    drivers=rig.animation_data.drivers if rig.animation_data else ()
    added=[]
    for suffix in ('.L','.R'):
        for part,lower in (('upper_arm','forearm'),('thigh','shin')):
            org=bones.get('ORG-'+part+suffix)
            base=bones.get('MCH-'+part+'_tweak'+suffix)
            tweak=bones.get(part+'_tweak'+suffix)
            deform=bones.get('DEF-'+part+suffix)
            if not (org and base and tweak and deform and tweak.parent==base
                    and deform.bone.bbone_segments==1 and deform.name+'.001' not in bones
                    and not tweak.constraints and len(base.constraints)==3 and len(deform.constraints)==2):
                continue
            # Only extend the default, unmodified Rigify setup. Repeated loads
            # and user-authored constraints or driven tweaks are left alone.
            scale,loc,aim=base.constraints
            copy,stretch=deform.constraints
            if (scale.type!='COPY_SCALE' or scale.subtarget!='MCH-'+part+'_parent'+suffix
                    or loc.type!='COPY_LOCATION' or loc.subtarget!=org.name or loc.head_tail!=0.
                    or aim.type!='DAMPED_TRACK' or aim.subtarget!=org.name or aim.head_tail!=1.
                    or aim.track_axis!='TRACK_Y' or copy.type!='COPY_TRANSFORMS' or copy.subtarget!=tweak.name
                    or stretch.type!='STRETCH_TO' or stretch.subtarget!=lower+'_tweak'+suffix
                    or any(c.target!=rig or c.mute or c.influence!=1. or c.owner_space!='WORLD'
                           or c.target_space!='WORLD' for c in (scale,loc,aim,copy,stretch))):
                continue
            paths=tuple(b.path_from_id() for b in (base,tweak,deform))
            if (any(d.data_path.startswith(paths) for d in drivers)
                    or any(not b.matrix_basis.is_identity for b in (base,tweak,deform))
                    or abs(base.bone.matrix_local.to_quaternion().dot(org.bone.matrix_local.to_quaternion()))<.999999):
                continue
            turn=base.constraints.new('COPY_ROTATION')
            turn.name='OcTap · Limb Roll'
            turn.target=rig
            turn.subtarget=org.name
            turn.owner_space=turn.target_space='POSE'
            added.append((base,turn))
            if new_rig:
                _isolate_limb_scale(rig,part,lower,'hand' if part=='upper_arm' else 'foot',suffix)
    return added


@contextmanager
def fk_proxy(context,target):
    """Temporary, unskinned target rest skeleton for the existing Motion-v1 solver."""
    import bpy
    from .motion_asset import JOINTS,PARENTS
    active=context.view_layer.objects.active
    selected=list(context.selected_objects)
    mode=active.mode if active else 'OBJECT'
    data=bpy.data.armatures.new('OcTap · Rigify rest')
    proxy=bpy.data.objects.new(data.name,data)
    context.scene.collection.objects.link(proxy)
    try:
        if mode!='OBJECT':bpy.ops.object.mode_set(mode='OBJECT')
        for o in selected:o.select_set(False)
        proxy.select_set(True);context.view_layer.objects.active=proxy
        proxy.matrix_world=target.matrix_world.copy()
        anatomical=mapping(target)
        bpy.ops.object.mode_set(mode='EDIT')
        for i,key in enumerate(JOINTS):
            if key not in anatomical:continue
            src=target.data.bones[anatomical[key]]
            bone=data.edit_bones.new(key)
            bone.head,bone.tail=src.head_local,src.tail_local
            bone.align_roll(src.matrix_local.col[2].xyz)
            if PARENTS[i]>=0:bone.parent=data.edit_bones.get(JOINTS[PARENTS[i]])
        bpy.ops.object.mode_set(mode='OBJECT')
        yield proxy
    finally:
        if proxy.mode!='OBJECT':bpy.ops.object.mode_set(mode='OBJECT')
        bpy.data.objects.remove(proxy,do_unlink=True)
        if not data.users:bpy.data.armatures.remove(data)
        for o in selected:o.select_set(True)
        context.view_layer.objects.active=active
        if active and mode!='OBJECT':bpy.ops.object.mode_set(mode=mode)


def bake_from_actor(context,source,target,frames,*,name='OcTap · Rigify',source_mapping=None,use_ik=None,
                    subframe_bones=None):
    """Return a detached Action on native controls, sampled in scene frame coordinates."""
    import bpy
    from . import characters, compat, motion
    if source==target or not generated(target):
        raise ValueError('请选择独立的 Rigify 生成人形控制骨架')
    times=tuple(map(float,frames))
    if (not times or len(times)>36000 or not all(math.isfinite(t) for t in times)
            or any(a>=b for a,b in zip(times,times[1:]))):
        raise ValueError('Rigify 采样帧必须递增且有效')
    source_names=characters.validate_mapping(source,{k:v for k,v in source_mapping.items() if k in characters.ALIASES}
                                             if source_mapping else characters.auto_mapping(source))
    controls={key:value for key,value in control_mapping(target).items() if key in source_names}
    anatomy=mapping(target)
    scene=context.scene
    saved=motion.capture_animation(target)
    clock=scene.frame_current,scene.frame_subframe
    pose=target.pose.bones
    ground=pose['root'] if target.get('octap_block_preset')=='RIGIFY' else None
    # The stock mannequin uses one rigid mesh segment per bone. Fit its
    # longitudinal skin rotation using Rigify's editable local-Y tweak controls.
    twists=[]
    if ground:
        for side,suffix in (('left_','.L'),('right_','.R')):
            for part in ('upper_arm','forearm','thigh','shin','foot'):
                key=side+part
                if key in controls:
                    deform=pose['DEF-'+part+suffix]
                    tweak=pose[part+'_tweak'+suffix]
                    rest=pose[controls[key]].bone.matrix_local.to_quaternion().inverted()@deform.bone.matrix_local.to_quaternion()
                    twists.append((key,deform,tweak,rest))
    master=source.pose.bones.get('motion_root') if ground else None
    ad=source.animation_data
    keyed_ground=bool(master and ad and ad.action and any(
        c.data_path==master.path_from_id('location') and any(abs(k.co.y)>1.e-6 for k in c.keyframe_points)
        for c in compat.action_curves(ad.action,ad.action_slot,require_slot=True)))
    limbs=[limb(target,key) for key in ('left_hand','right_hand','left_foot','right_foot')]
    switches=[(parent,float(parent['IK_FK'])) for parent,*_ in limbs]
    world_parents={parent:parent['IK_parent'] for parent,_,_,goal,_ in limbs if ground
                   and 'IK_parent' in parent and goal.parent and not goal.parent.parent
                   and any(c.type=='ARMATURE' and c.name=='SWITCH_PARENT' and
                           any(t.subtarget=='root' for t in c.targets) for c in goal.parent.constraints)}
    subframe_controls={}
    if subframe_bones is not None:
        by_source={bone:{controls[key]} for key,bone in source_names.items() if key in controls}
        for key in ('hips','spine','chest','upper_chest'):
            if key in source_names and key in anatomy:
                by_source.setdefault(source_names[key],set()).add('tweak_'+anatomy[key][4:])
        for parent,org,fk,goal,pole in limbs:
            side='left_' if parent.name.endswith('.L') else 'right_'
            parts=('thigh','shin','foot','toe') if parent.name.startswith('thigh') else ('upper_arm','forearm','hand')
            driven={goal.name,pole.name,org[0].name[4:-2]+'_ik'+org[0].name[-2:]}
            driven.update(key for name in parts if (key:=f'{name}_tweak{org[0].name[-2:]}') in pose)
            if parts[0]=='thigh':driven.add('toe_ik'+org[0].name[-2:])
            for part in parts:
                if side+part in source_names:
                    by_source.setdefault(source_names[side+part],set()).update(driven)
        if ground and master:
            by_source.setdefault(master.name,set()).add(ground.name)
        subframe_controls={tick:set().union(*(by_source.get(bone,set()) for bone in bones))
                           for tick,bones in subframe_bones.items()}
    modes=[value if use_ik is None else float(not use_ik) for _,value in switches]
    output=bpy.data.actions.new(name)
    complete=False
    prior={}
    peak_end=peak_joint=peak_angle=0.
    def key_transform(bone,prop,tick):
        if tick in subframe_controls and bone.name not in subframe_controls[tick]:
            return
        if prop=='rotation_quaternion':
            q=bone.rotation_quaternion.copy()
            if bone.name in prior:q.make_compatible(prior[bone.name])
            bone.rotation_quaternion=q;prior[bone.name]=q
        elif prop=='rotation_euler':
            e=bone.rotation_euler.copy()
            if bone.name in prior:e.make_compatible(prior[bone.name])
            bone.rotation_euler=e;prior[bone.name]=e
        bone.keyframe_insert(prop,frame=tick,group=bone.name)
    def orientation(bone):
        return {'QUATERNION':'rotation_quaternion','AXIS_ANGLE':'rotation_axis_angle'}.get(bone.rotation_mode,'rotation_euler')
    # Each row depends only on controls established in earlier rows.
    levels=[['hips'],['spine'],['chest'],['upper_chest'],
            ['neck','left_shoulder','right_shoulder','left_thigh','right_thigh'],
            ['head','left_upper_arm','right_upper_arm','left_shin','right_shin'],
            ['left_forearm','right_forearm','left_foot','right_foot'],['left_hand','right_hand','left_toe','right_toe']]
    levels.extend([k for k in controls if k.endswith('_'+str(i))] for i in range(1,4))
    spine_keys=('hips','spine','chest','upper_chest')
    try:
        motion._set_action(target,output)
        for parent,_ in switches:
            parent['IK_FK']=1.
            parent.keyframe_insert('["IK_FK"]',frame=times[0],group=parent.name)
        for parent in world_parents:
            parent['IK_parent']=0
            parent.keyframe_insert('["IK_parent"]',frame=times[0],group=parent.name)
        target.update_tag()
        for tick in times:
            scene.frame_set(math.floor(tick),subframe=tick%1)
            for parent,value in switches:parent['IK_FK']=1.
            target.update_tag();context.view_layer.update()
            src=source.evaluated_get(context.evaluated_depsgraph_get())
            relative=target.matrix_world.inverted_safe()@src.matrix_world
            axes=relative.to_quaternion()
            rotations={}
            for key,n in controls.items():
                b=src.pose.bones[source_names[key]]
                delta=b.matrix.to_quaternion()@b.bone.matrix_local.to_quaternion().inverted()
                rotations[key]=axes@delta@axes.inverted()@pose[n].bone.matrix_local.to_quaternion()
            root=pose[controls['hips']]
            hip=relative@src.pose.bones[source_names['hips']].head
            if ground:
                if keyed_ground:
                    ground_pos=relative@src.pose.bones[master.name].head
                else:
                    # Older source Actions keep horizontal travel on the pelvis.
                    # Preserve jumps on the torso, and put ground travel on root.
                    ground_world=src.matrix_world@(master.bone.head_local if master else ground.bone.head_local)
                    pelvis=src.pose.bones[source_names['hips']]
                    travel=src.matrix_world.to_3x3()@(pelvis.head-pelvis.bone.head_local)
                    ground_world.x+=travel.x;ground_world.y+=travel.y
                    ground_pos=target.matrix_world.inverted_safe()@ground_world
                ground_matrix=ground.matrix.copy();ground_matrix.translation=ground_pos
                ground.matrix=ground_matrix
                key_transform(ground,'location',tick)
                context.view_layer.update()
            upper=None
            for level in levels:
                if level[0:1]==['neck']:
                    # Rigify's lower spine FK chain runs from the torso pivot down,
                    # and its two halves blend at the middle tweak. Set the four
                    # anatomical pivots on these native, independent tweak controls.
                    pos=hip.copy();previous=None
                    for key in spine_keys:
                        if key not in controls:continue
                        original=pose[anatomy[key]]
                        tweak=pose.get('tweak_'+anatomy[key][4:])
                        if not tweak:continue
                        delta=rotations[key]@pose[controls[key]].bone.matrix_local.to_quaternion().inverted()
                        if previous:
                            prev_bone,prev_rot=previous
                            pos+=prev_rot@(original.bone.head_local-prev_bone.head_local)
                        tw_pos=pos+delta@(tweak.bone.head_local-original.bone.head_local)
                        tweak.matrix=Matrix.LocRotScale(tw_pos,delta@tweak.bone.matrix_local.to_quaternion(),tweak.matrix.to_scale())
                        key_transform(tweak,'location',tick);key_transform(tweak,orientation(tweak),tick)
                        previous=(original.bone,delta)
                    if previous:upper=(*previous,pos)
                    context.view_layer.update()
                for key in level:
                    if key not in controls:continue
                    b=pose[controls[key]]
                    m=Matrix.LocRotScale(b.head.copy(),rotations[key],b.matrix.to_scale())
                    if key=='hips':
                        offset=root.bone.head_local-target.data.bones[anatomy['hips']].head_local
                        m.translation=hip+rotations[key]@root.bone.matrix_local.to_quaternion().inverted()@offset
                    elif key in ('neck','head') and upper:
                        previous,delta,pos=upper
                        origin=pose[anatomy[key]].bone
                        desired=pos+delta@(origin.head_local-previous.head_local)
                        turn=rotations[key]@b.bone.matrix_local.to_quaternion().inverted()
                        m.translation=desired+turn@(b.bone.head_local-origin.head_local)
                        upper=origin,turn,desired
                    b.matrix=m
                    key_transform(b,orientation(b),tick)
                    if key in ('hips','neck','head'):key_transform(b,'location',tick)
                context.view_layer.update()
            snapped=[]
            for index,(parent,org,fk,goal,pole) in enumerate(limbs):
                reference=[b.matrix.copy() for b in org]
                goal.matrix=org[-1].matrix@org[-1].bone.matrix_local.inverted_safe()@goal.bone.matrix_local
                h,k,a=[b.head.copy() for b in org]
                axis=(a-h).normalized();bend=k-h-axis*(k-h).dot(axis)
                if bend.length>1.e-6:
                    p=pole.matrix.copy();p.translation=k+bend.normalized()*(k-h).length
                    pole.matrix=p
                if modes[index]<1:
                    stem=org[0].name[4:]
                    base=pose[stem[:-2]+'_ik'+stem[-2:]]
                    base.scale=(1.,1.,1.)
                    toe=pose.get('toe_ik'+stem[-2:]) if stem.startswith('thigh.') else None
                    toe_org=pose.get('ORG-toe'+stem[-2:]) if toe else None
                    toe_ref=toe_org.matrix.copy() if toe_org else None
                    snapped.append((org,base,goal,pole,reference,toe,toe_org,toe_ref))
                    parent['pole_vector']=True
                parent['IK_FK']=0. if modes[index]<1 else 1.
            if snapped:
                target.update_tag();context.view_layer.update()
                _solve_native_ik(context,[row[:5] for row in snapped])
                for org,base,goal,pole,ref,toe,toe_org,toe_ref in snapped:
                    key_transform(base,'location',tick);key_transform(base,'scale',tick)
                    if toe:
                        toe.matrix=toe_ref@toe_org.bone.matrix_local.inverted_safe()@toe.bone.matrix_local
                        key_transform(toe,orientation(toe),tick)
                    error=[(target.matrix_world.to_3x3()@(p.head-m.translation)).length for p,m in zip(org,ref)]
                    angle=[math.degrees(2*math.acos(min(1.,abs(p.matrix.to_quaternion().dot(m.to_quaternion())))))
                           for p,m in zip(org,ref)]
                    peak_end=max(peak_end,error[-1]);peak_joint=max(peak_joint,*error);peak_angle=max(peak_angle,*angle)
            for key,deform,tweak,rest in twists:
                desired=rotations[key]@rest
                delta=deform.matrix.to_quaternion().inverted()@desired
                _,angle=delta.to_swing_twist('Y')
                turn=tweak.matrix_basis.to_quaternion()@Quaternion((0,1,0),angle)
                prop=orientation(tweak)
                if prop=='rotation_quaternion':tweak.rotation_quaternion=turn
                elif prop=='rotation_euler':tweak.rotation_euler=turn.to_euler(tweak.rotation_mode)
                else:
                    axis,angle=turn.to_axis_angle()
                    tweak.rotation_axis_angle=(angle,*axis)
                key_transform(tweak,prop,tick)
            for _,_,_,goal,pole in limbs:
                key_transform(goal,'location',tick);key_transform(goal,orientation(goal),tick)
                key_transform(pole,'location',tick)
        for i,(parent,_) in enumerate(switches):
            parent['IK_FK']=modes[i]
            parent.keyframe_insert('["IK_FK"]',frame=times[0],group=parent.name)
            if modes[i]<1:
                parent['pole_vector']=True
                parent.keyframe_insert('["pole_vector"]',frame=times[0],group=parent.name)
        for curve in compat.action_curves(output,target.animation_data.action_slot,require_slot=True):
            for k in curve.keyframe_points:k.interpolation='CONSTANT' if '["IK_FK"]' in curve.data_path else 'LINEAR'
        output['octap_rigify_native']=True
        if ground:output['octap_rigify_ground_control']='root'
        output['octap_rigify_ik_limbs']=sum(v<1 for v in modes)
        output['octap_rigify_ik_error']=[peak_end,peak_joint,peak_angle]
        output['octap_target_fingerprint']=characters.rest_fingerprint(target)
        complete=True
        return output
    finally:
        motion.restore_animation(target,saved)
        scene.frame_set(clock[0],subframe=clock[1])
        # Restoring the clock reevaluates keyed switches. Restore an unkeyed
        # choice the animator may have just made at that very frame as well.
        for owner,props in saved['rigify_switches'].items():
            for prop,value in props.items():pose[owner][prop]=value
        for parent,value in world_parents.items():parent['IK_parent']=value
        target.update_tag()
        context.view_layer.update()
        if not complete:bpy.data.actions.remove(output)

def limb(rig,key):
    side,sep,part=key.partition('_')
    if not sep or side not in ('left','right'):return None
    arm=part in ('upper_arm','forearm','hand')
    if not arm and part not in ('thigh','shin','foot'):return None
    suffix='.L' if side=='left' else '.R'
    chain=('upper_arm','forearm','hand') if arm else ('thigh','shin','foot')
    bones=rig.pose.bones
    parent=bones.get(chain[0]+'_parent'+suffix)
    if not parent or 'IK_FK' not in parent:return None
    org=[bones.get('ORG-'+p+suffix) for p in chain]
    fk=[bones.get(p+'_fk'+suffix) for p in chain]
    target=bones.get(chain[2]+'_ik'+suffix)
    pole=bones.get(chain[0]+'_ik_target'+suffix)
    if not all([*org,*fk,target,pole]):return None
    return parent,org,fk,target,pole


def limb_controls(rig):
    """Report switch values and controls from the currently evaluated limb pose."""
    result = {}
    for key in ('left_hand','right_hand','left_foot','right_foot'):
        parent, _, fk, target, pole = limb(rig,key)
        value = float(parent['IK_FK'])
        mode = 'IK' if value <= 1.e-5 else 'FK' if value >= 1.-1.e-5 else 'MIXED'
        result[key] = dict(mode=mode, ik_fk=value, switch=parent.name, fk=[b.name for b in fk],
                           ik=target.name, pole=pole.name, pole_enabled=bool(parent.get('pole_vector',False)))
    return result


def assign(context,b,mat):
    b.matrix=mat
    context.view_layer.update()


def _solve_native_ik(context,chains):
    """Calibrate pole, base scale and reach against each evaluated native IK chain."""
    for _ in range(8):
        changed=False
        for org,base,goal,pole,ref in chains:
            h,k,a=(m.translation for m in ref)
            axis=(a-h).normalized()
            want=k-h-axis*(k-h).dot(axis)
            got=org[1].head-h;got-=axis*got.dot(axis)
            if min(want.length,got.length)>1.e-6:
                angle=math.atan2(axis.dot(got.cross(want)),got.dot(want))
                if abs(angle)>1.e-4:
                    p=pole.matrix.copy();p.translation=h+Quaternion(axis,angle)@(p.translation-h)
                    pole.matrix=p;changed=True
            # The native IK solver can compress both physical segments.
            # Calibrate its base control against their measured FK lengths.
            lengths=[(org[i+1].head-org[i].head).length for i in (0,1)]
            desired=(k-h).length+(a-k).length
            ratio=desired/max(sum(lengths),1.e-8)
            if abs(ratio-1.)>.00005:
                base.scale*=min(1.25,max(.8,ratio));changed=True
            for ctrl,shift in ((base,h-org[0].head),(goal,a-org[-1].head)):
                if shift.length>1.e-5:
                    m=ctrl.matrix.copy();m.translation+=shift;ctrl.matrix=m;changed=True
        if not changed:break
        context.view_layer.update()


def _align_pole(context,org,pole,actual):
    """Match the active bend plane before turning on the pole constraint."""
    h,k,a=(m.translation for m in actual)
    axis=(a-h).normalized()
    bend=k-h-axis*(k-h).dot(axis)
    if bend.length<1.e-6:
        # A straight limb still has roll. Recover its preferred flexion
        # direction from the rest plane in the current upper bone's frame.
        first,middle,last=(b.bone.head_local for b in org)
        line=(last-first).normalized()
        rest=middle-first-line*(middle-first).dot(line)
        bend=actual[0].to_quaternion() @ org[0].bone.matrix_local.to_quaternion().inverted() @ rest
        bend-=axis*bend.dot(axis)
    if bend.length<1.e-6:return False
    m=pole.matrix.copy()
    m.translation=k+bend.normalized()*max((pole.head-k).length,(k-h).length)
    assign(context,pole,m)
    return True


def switch(context,rig,key,ik):
    entry=limb(rig,key)
    if not entry:return
    parent,org,fk,target,pole=entry
    desired=0. if ik else 1.
    if abs(parent['IK_FK']-desired)<.00001:return
    actual=[b.matrix.copy() for b in org]
    def matched(b,i):
        return actual[i] @ org[i].bone.matrix_local.inverted_safe() @ b.bone.matrix_local
    if ik:
        assign(context,target,matched(target,2))
        if _align_pole(context,org,pole,actual) and 'pole_vector' in parent:parent['pole_vector']=True
    parent['IK_FK']=desired
    rig.update_tag();context.view_layer.update()
    if ik:
        stem=org[0].name[4:]
        base=rig.pose.bones[stem[:-2]+'_ik'+stem[-2:]]
        _solve_native_ik(context,[(org,base,target,pole,actual)])
    else:
        for i,b in enumerate(fk):assign(context,b,matched(b,i))


def move(context,rig,key,offset):
    entry=limb(rig,key)
    if not entry:return False
    parent,org,fk,target,pole=entry
    p=pole if key.endswith(('forearm','shin')) else target
    if p==pole and 'pole_vector' in parent and not parent['pole_vector']:
        actual=[b.matrix.copy() for b in org]
        if not _align_pole(context,org,pole,actual):return False
        parent['pole_vector']=True;rig.update_tag();context.view_layer.update()
    m=p.matrix.copy();m.translation+=offset;assign(context,p,m)
    return True
