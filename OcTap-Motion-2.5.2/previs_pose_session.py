"""Transactional pose edits on per-character Action copies."""
import math
import bpy
from mathutils import Euler, Matrix, Quaternion, Vector
from .previs_cast import mapping
from .previs_person import root_for, with_ground_travel
from .previs_widgets import animated_master

SIDES=('left','right')
FINGERS=('thumb','index','middle','ring','pinky')
RIGIFY={'hips':'torso','spine':'hips','chest':'chest','upper_chest':'chest','neck':'neck','head':'head',
        'shoulder':'shoulder','upper_arm':'upper_arm_fk','forearm':'forearm_fk','hand':'hand_fk',
        'thigh':'thigh_fk','shin':'shin_fk','foot':'foot_fk','toe':'toe'}


def props(b):
    rot={'QUATERNION':'rotation_quaternion','AXIS_ANGLE':'rotation_axis_angle'}.get(b.rotation_mode,'rotation_euler')
    return ('location',rot,'scale')


def raw(b):
    values = {p:tuple(getattr(b,p)) for p in props(b)}
    for key in ('IK_FK', 'pole_vector'):
        if key in b:
            values[f'["{key}"]'] = (b[key],)
    return values


def restore_channels(b,saved):
    for p,value in saved.items():
        if p.startswith('['):
            b[p[2:-2]] = value[0]
            b.id_data.update_tag()
        else:
            setattr(b,p,value)


def controls(rig):
    from . import previs_rigify
    if previs_rigify.generated(rig):return previs_rigify.control_mapping(rig)
    result=mapping(rig)
    if rig.pose.bones.get('upper_arm_parent.L'):
        for k in list(result):
            parts=k.split('_',1)
            if parts[0] in SIDES:
                alias=RIGIFY.get(parts[1],'')+('.L' if parts[0]=='left' else '.R')
            else:alias=RIGIFY.get(k,'')
            if alias in rig.pose.bones:result[k]=alias
    return {k:n for k,n in result.items() if n in rig.pose.bones}


def edit_issue(rig):
    """Keep the palette on editable actors, including when switching in the overlay."""
    if not rig or rig.type != 'ARMATURE' or not rig.pose or not rig.data.bones:
        return '请选择已绑定的角色'
    if rig.library or rig.data.library:
        return '链接角色请先创建本地副本'
    ad = rig.animation_data
    if ad and ad.use_tweak_mode:
        return '请先退出 NLA 调整模式'
    from . import previs_rigify, rig_adapter
    if previs_rigify.generated(rig):
        return ''
    if previs_rigify.metarig(rig):
        return '请先生成 Rigify 控制骨架'
    if rig_adapter.is_arp(rig):
        return '请先用「使用选中角色」创建动作副本'
    from .previs_action_ik import BODY
    from .previs_widgets import standard_character
    if (rig.get('octap_previs_character_family') == 'BLOCK' or standard_character(rig)):
        # Converted OcTap actors drive their own IK switches.
        if BODY in rig.pose.bones or not ad or not ad.drivers:
            return ''
    names = controls(rig)
    if ad and any(f.data_path.startswith('pose.bones[') for f in ad.drivers):
        return '请使用适配后的角色副本'
    if any(not c.mute and c.influence > 0 for name in names.values() for c in rig.pose.bones[name].constraints):
        return '目标受约束，请使用角色副本'
    if not any(k in names for k in ('hips', 'spine', 'head')):
        return '请先检查角色骨骼对应'
    return ''


def weighted_fingers(scene,rig,names):
    from . import previs_rigify
    used=set()
    for o in scene.objects:
        if o.type!='MESH' or o.find_armature()!=rig:continue
        groups={g.index:g.name for g in o.vertex_groups}
        used.update(groups.get(w.group) for v in o.data.vertices for w in v.groups if w.weight>.0001)
    # Rigify's finger controllers drive a parallel DEF chain through ORG/MCH
    # constraints. The weighted joints are not children of the controllers.
    native=previs_rigify.generated(rig)
    def weighted(name):
        bone=rig.data.bones.get(name)
        return bone and (name in used or any(b.name in used for b in bone.children_recursive))
    return {k:n for k,n in names.items() if any('_'+f+'_' in k for f in FINGERS)
            and (weighted(n) or native and weighted('DEF-'+n))}


def channel_locks(bone,prop):
    if prop=='location':return bone.lock_location
    if prop=='scale':return bone.lock_scale
    if len(getattr(bone,prop))==4:
        return (bone.lock_rotations_4d and bone.lock_rotation_w,*bone.lock_rotation)
    return bone.lock_rotation


def set_basis(bone,basis):
    before=raw(bone)
    bone.matrix_basis=basis
    for prop in props(bone):
        values = before[prop]
        for i,locked in enumerate(channel_locks(bone,prop)):
            if locked:getattr(bone,prop)[i]=values[i]


def rotate(context,rig,bone,rotation):
    old=bone.matrix.copy()
    new=rotation.to_matrix().to_4x4() @ old
    new.translation=old.translation
    basis=rig.convert_space(pose_bone=bone,matrix=new,from_space='POSE',to_space='LOCAL')
    loc,scale=bone.location.copy(),bone.scale.copy()
    set_basis(bone,basis)
    bone.location, bone.scale = loc, scale
    context.view_layer.update()


def solve_ik(context,rig,chain,offset,pole=False,preferred=None,apply_rotation=rotate):
    upper,lower,end=chain
    h,k,a=(b.head.copy() for b in chain)
    target=a if pole else a+offset
    axis=target-h
    if axis.length<1.e-7:return
    l1=(k-h).length;l2=(a-k).length
    length=min(max(axis.length,abs(l1-l2)+1.e-5),l1+l2-1.e-5);axis.normalize()
    bend=k+(offset if pole else Vector())-h
    bend-=axis*bend.dot(axis)
    if preferred is not None:
        forward=preferred-axis*preferred.dot(axis)
        if forward.length > 1.e-5:
            bend=forward
    if bend.length<1.e-5:bend=axis.orthogonal()
    bend.normalize()
    along=(l1*l1-l2*l2+length*length)/(2*length)
    knee=h+axis*along+bend*math.sqrt(max(0,l1*l1-along*along))
    apply_rotation(context,rig,upper,(k-h).rotation_difference(knee-h))
    apply_rotation(context,rig,lower,(end.head-lower.head).rotation_difference(h+axis*length-lower.head))


class PoseSession:
    def __init__(self,context,rig,*,preview_limb_roll=False):
        from . import previs_rigify
        preview_limb_roll=preview_limb_roll and previs_rigify.unanimated_mannequin(rig)
        self.rig=rig;self.scene=context.scene;self.names=controls(rig)
        from .previs_widgets import attach, standard_character
        if standard_character(rig) and not rig.library:
            attach(rig,self.names)
        self.fingers=weighted_fingers(self.scene,rig,self.names)
        self.before={b.name:raw(b) for b in rig.pose.bones}
        self.frame=(self.scene.frame_current,self.scene.frame_subframe)
        self.ad_existed=rig.animation_data is not None
        ad=rig.animation_data_create()
        self.original=ad.action
        self.reference=rig.get('octap_pose_reference_action') if self.original and self.original==rig.get('octap_pose_applied_action') else self.original
        self.ident=ad.action_slot.identifier if ad.action_slot else None
        prepared=with_ground_travel(rig,self.original,self.ident)
        self.temporary_reference=None
        if prepared != self.original:
            grounded=prepared if self.reference==self.original else with_ground_travel(rig,self.reference,self.ident)
            if grounded!=self.reference:
                self.reference=self.temporary_reference=grounded
        self.edit=prepared.copy() if prepared else bpy.data.actions.new(rig.name+' · 姿势')
        if prepared != self.original and prepared != self.temporary_reference:
            bpy.data.actions.remove(prepared)
        self.edit.name=rig.name+' · 姿势'
        self.edit.use_fake_user=False
        self.assign(self.edit)
        from .previs_action_ik import BODY, display_handles
        if (BODY in rig.pose.bones and 'hips' in self.names and not rig.library and
                rig.pose.bones[self.names['hips']].constraints.get(BODY)):
            display_handles(rig,self.names)
        context.view_layer.update()
        self.master=rig.pose.bones['root'] if previs_rigify.generated(rig) else animated_master(rig)
        self.root=None;self.root_edit=None;self.root_action=None
        self.root_ad_existed=False
        self.root_bases={};self.root_curves=None;self.object_base=None
        self.root_slot=None;self.root_pose=None;self.root_created=False
        self.keys=set();self.changed=False
        self.ik_created=False;self.ik_bends_created=False;self.ik_old_data=None;self.ik_setup_frame=None
        self.ik_reach_created=False;self.ik_guard_created=False
        self.switches={b.name:{p:b[p] for p in ('IK_FK','pole_vector') if p in b} for b in rig.pose.bones if 'IK_FK' in b}
        from .previs_characters import preview_legacy_block_skin
        self.legacy_skin=preview_legacy_block_skin(rig)
        self.legacy_roll=previs_rigify.bind_limb_twist(rig) if preview_limb_roll else ()
        if self.legacy_roll:context.view_layer.update()
        from .previs_action_ik import active,ensure_bends,ensure_reach,protect_ik_controls,protect_translations,supported
        if active(self):
            try:
                ensure_bends(context,self)
                ensure_reach(context,self)
            except Exception:
                self.finish(context,False)
                raise
            if supported(self):
                self.ik_guard_created=protect_ik_controls(rig,self.names)
            protect_translations(self)
        elif supported(self):
            # Keep the anti-stretch guard on stock FK limbs, but preserve
            # explicit per-axis locks when the animator reopens the palette.
            partial = {b.name: tuple(b.lock_location) for b in rig.pose.bones
                       if any(b.lock_location) and not all(b.lock_location)}
            protect_translations(self)
            for name, locks in partial.items():
                rig.pose.bones[name].lock_location = locks

    def assign(self,action):
        ad=self.rig.animation_data_create();ad.action=action
        if action and self.ident:
            slot=next((s for s in action.slots if s.identifier==self.ident),None)
            if slot:ad.action_slot=slot

    def global_control(self,context):
        if self.root is not None:return self.root
        rig=self.rig
        if self.master:
            self.root=root_for(context,rig)
            return self.root
        self.root_created=not (rig.parent and rig.parent.get('octap_previs_root'))
        if self.root_created:
            children = [rig, *(o for o in context.scene.objects if o.type=='MESH' and
                                o.find_armature()==rig and o not in rig.children_recursive)]
            self.parents = [(o, o.parent, o.matrix_parent_inverse.copy(), o.matrix_basis.copy()) for o in children]
        self.root=root_for(context,rig)
        self.root_pose=raw(self.root)
        ref=self.root.get('octap_root_reference')
        self.object_base=Matrix([ref[i:i+4] for i in range(0,16,4)]) if ref is not None else self.root.matrix_basis.copy()
        self.root_action=self.root.animation_data.action if self.root.animation_data else None
        self.root_ad_existed=self.root.animation_data is not None
        if self.root_action:
            ad=self.root.animation_data;self.root_slot=ad.action_slot.identifier if ad.action_slot else None
            self.root_edit=self.root_action.copy();ad.action=self.root_edit
            if self.root_slot:
                ad.action_slot=next(slot for slot in self.root_edit.slots if slot.identifier==self.root_slot)
        return self.root

    @property
    def base_root(self):
        if self.master is None:
            return self.object_base
        frame = (self.scene.frame_current, self.scene.frame_subframe)
        if frame not in self.root_bases:
            self.root_bases[frame] = self.reference_root(*frame)
        return self.root_bases[frame]

    def reference_root(self, frame, subframe):
        """Read the unedited trajectory at this frame, including after a re-open."""
        from .compat import action_curves
        master = self.master
        ad = self.rig.animation_data
        if (not self.reference or ad.use_tweak_mode or
                ad.use_nla and any(not track.mute and track.strips for track in ad.nla_tracks)):
            return master.matrix_basis.copy()
        if self.root_curves is None:
            slot = next((s for s in self.reference.slots if s.identifier == self.ident), None)
            self.root_curves = {}
            if slot:
                paths = {master.path_from_id(p): p for p in props(master)}
                self.root_curves = {(paths[curve.data_path], curve.array_index): curve
                                    for curve in action_curves(self.reference, slot)
                                    if curve.data_path in paths and not curve.mute}
        if not self.root_curves:
            return master.matrix_basis.copy()
        values = {p: list(v) for p,v in raw(master).items()}
        for (name, index), curve in self.root_curves.items():
            values[name][index] = curve.evaluate(frame + subframe)
        if 'rotation_quaternion' in values:
            rot = Quaternion(values['rotation_quaternion']).normalized()
        elif 'rotation_axis_angle' in values:
            angle, *axis = values['rotation_axis_angle']
            rot = Quaternion(axis, angle)
        else:
            rot = Euler(values['rotation_euler'], master.rotation_mode).to_quaternion()
        return Matrix.LocRotScale(Vector(values['location']), rot, Vector(values['scale']))

    def root_axes(self):
        if self.master:
            return (self.rig.matrix_world @ self.master.bone.matrix_local).to_3x3()
        root = self.root
        return (root.parent.matrix_world @ root.matrix_parent_inverse).to_3x3() if root.parent else Matrix.Identity(3)

    def root_displacement(self):
        return self.root_axes() @ (self.root.location - self.base_root.translation)

    def root_angles(self):
        original = self.base_root.to_quaternion()
        return (original.inverted() @ self.root.matrix_basis.to_quaternion()).to_euler('XYZ')

    def move_root(self, world_offset):
        displacement = self.root_displacement() + world_offset
        self.root.location = self.base_root.translation + self.root_axes().inverted_safe() @ displacement

    def turn_root(self, index, radians):
        angles = self.root_angles()
        angles[index] += radians
        root = self.root
        rotation = self.base_root.to_quaternion() @ angles.to_quaternion()
        root.matrix_basis = Matrix.LocRotScale(root.location.copy(), rotation, root.scale.copy())

    def body_action(self):
        from .compat import action_curves
        action=self.reference or self.edit
        slot=self.rig.animation_data.action_slot
        match=next((s for s in action.slots if slot and s.identifier==slot.identifier),None)
        if not match:return None
        return action if any(c.data_path.startswith('pose.bones[') for c in action_curves(action,match)) else None

    def frame_channels(self):
        """Read the opening take at the current frame without changing other live edits."""
        from .compat import action_curves
        frame = self.scene.frame_current, self.scene.frame_subframe
        if frame == self.frame or not self.original or not self.ident:
            return self.before
        slot = next((s for s in self.original.slots if s.identifier == self.ident), None)
        if not slot:
            return self.before
        curves = {(c.data_path, c.array_index):c for c in action_curves(self.original, slot)
                  if not c.mute and not (c.group and c.group.mute) and not c.is_empty}
        result = {}
        for name, values in self.before.items():
            bone = self.rig.pose.bones.get(name)
            if not bone:
                continue
            result[name] = {}
            for prop, previous in values.items():
                path = bone.path_from_id()+prop if prop.startswith('[') else bone.path_from_id(prop)
                result[name][prop] = tuple(c.evaluate(sum(frame)) if (c:=curves.get((path,i))) else v
                                           for i,v in enumerate(previous))
        return result

    def restore_pose(self,context,frame_action):
        rig=self.rig
        source=self.body_action() if frame_action else None
        if frame_action and source is None:return
        if source:
            self.assign(source)
            for n,vals in self.before.items():restore_channels(rig.pose.bones[n],vals)
            self.scene.frame_set(self.scene.frame_current,subframe=self.scene.frame_subframe)
            values={b.name:raw(b) for b in rig.pose.bones}
            self.assign(self.edit)
            self.scene.frame_set(self.scene.frame_current,subframe=self.scene.frame_subframe)
            for name,vals in values.items():restore_channels(rig.pose.bones[name],vals)
        else:
            from . import characters
            import json
            reference=self.rig.get('octap_reference_pose')
            mapped=json.loads(reference).get('mapping',{}) if reference else {}
            matrix=characters.reference_matrices(rig,mapped) if mapped else {}
            pelvis=rig.pose.bones.get(self.names.get('hips',''))
            position=pelvis.location.copy() if pelvis else None
            for name in set(self.names.values()):
                bone=rig.pose.bones[name];set_basis(bone,Matrix.Identity(4))
            if matrix:
                context.view_layer.update()
                targets={mapped[k]:m for k,m in matrix.items()}
                for b in sorted(rig.pose.bones,key=lambda b:len(b.parent_recursive)):
                    if b.name in targets:
                        # Calibration aligns orientations. Copying absolute rest positions
                        # after turning a parent dislocates the child's joint pivot.
                        delta=targets[b.name].to_quaternion() @ b.matrix.to_quaternion().inverted()
                        rotate(context,rig,b,delta)
            if pelvis:pelvis.location=position
        context.view_layer.update()

    def write(self,before,auto=False):
        targets=[*self.rig.pose.bones,*([self.root] if self.root and self.master is None else [])]
        self.write_targets(((bone,before[bone.name]) for bone in targets if bone.name in before),auto)

    def write_targets(self,targets,auto):
        scene=self.scene;changed=[]
        for bone,old in targets:
            for prop,v in raw(bone).items():
                for i,(a,b) in enumerate(zip(old[prop],v)):
                    if abs(a-b)>1.e-6:changed.append((bone,prop,i))
        if not changed:return
        from .previs_action_ik import synchronize_pelvis
        synchronize_pelvis(self,changed)
        self.changed=True
        ids={(b.name,p,i) for b,p,i in changed}
        self.keys.update(ids)
        if auto or scene.tool_settings.use_keyframe_insert_auto:self.insert(changed)

    def key_selected(self,targets):
        channels=[]
        for bone,properties in targets:
            for prop in properties:
                if prop.startswith('['):
                    channels.append((bone,prop,0))
                    continue
                channels.extend((bone,prop,i) for i,lock in enumerate(channel_locks(bone,prop)) if not lock)
        from .previs_action_ik import synchronize_pelvis
        synchronize_pelvis(self,channels)
        return self.insert(channels,manual=True)

    def insert(self,changed,manual=False):
        scene=self.scene
        options={'INSERTKEY_REPLACE'} if not manual and scene.tool_settings.auto_keying_mode=='REPLACE_KEYS' else set()
        active=scene.keying_sets.active if not manual and scene.tool_settings.use_keyframe_insert_keyingset else None
        inserted=0
        for bone,prop,i in changed:
            if bone is None:continue
            if active and active.paths:
                path=bone.path_from_id(prop)
                if not any(k.data_path==path and (k.use_entire_array or k.array_index==i) for k in active.paths):continue
            if bone.keyframe_insert(data_path=prop,index=-1 if prop.startswith('[') else i,frame=scene.frame_current+scene.frame_subframe,options=options):
                inserted+=1
                if manual:
                    self.changed=True
                    self.keys.add((bone.name,prop,i))
        return inserted

    def snapshot(self):
        from .previs_action_ik import BODY, handles
        names=set(self.names.values())
        names.add(BODY)
        names.update(name for name,_ in handles())
        values={b.name:raw(b) for b in self.rig.pose.bones if b.name in names or b.custom_shape is not None or 'IK_FK' in b}
        if self.root:values[self.root.name]=raw(self.root)
        return values

    def finish(self,context,keep):
        rig=self.rig
        if self.legacy_roll:
            if not (keep and self.changed):
                for owner,turn in self.legacy_roll:
                    owner.constraints.remove(turn)
            self.legacy_roll=()
        if self.legacy_skin:
            obj,original,corrected=self.legacy_skin
            if keep and any(name in {'spine','chest','upper_chest'} for name,_,_ in self.keys):
                obj['octap_original_torso_mesh']=original
            else:
                obj.data=original
                if not corrected.users:bpy.data.meshes.remove(corrected)
            self.legacy_skin=None
        if keep and self.changed:
            if self.original:
                rig['octap_pose_reference_action'] = self.reference or self.original
                rig['octap_pose_applied_action'] = self.edit
                from .previs_sparse import EDIT
                if rig.get(EDIT) == self.original:
                    rig[EDIT] = self.edit
            elif not self.edit.slots or not self.keys:
                self.assign(None)
                if not self.edit.users:bpy.data.actions.remove(self.edit)
            return
        self.assign(self.original)
        if self.ik_created or self.ik_bends_created or self.ik_reach_created or self.ik_guard_created:
            from . import previs_action_ik
            previs_action_ik.uninstall(context,self)
        if self.root and self.master is None:
            ad=self.root.animation_data
            if ad:
                work=ad.action
                ad.action=self.root_action
                if self.root_action and self.root_slot:
                    ad.action_slot=next((s for s in self.root_action.slots if s.identifier==self.root_slot),None)
                if work and work!=self.root_action and not work.users:bpy.data.actions.remove(work)
                if not self.root_ad_existed:self.root.animation_data_clear()
            restore_channels(self.root,self.root_pose)
            if self.root_created:
                root=self.root;context.view_layer.update()
                for child,parent,inverse,basis in self.parents:
                    child.parent = parent
                    child.matrix_parent_inverse = inverse
                    child.matrix_basis = basis
                bpy.data.objects.remove(root,do_unlink=True)
        for name,values in self.before.items():
            if name in rig.pose.bones:restore_channels(rig.pose.bones[name],values)
        self.scene.frame_set(self.frame[0],subframe=self.frame[1])
        if not self.ad_existed:rig.animation_data_clear()
        if self.edit.users==0:bpy.data.actions.remove(self.edit)
        if self.temporary_reference and not self.temporary_reference.users:
            bpy.data.actions.remove(self.temporary_reference)
        context.view_layer.update()
