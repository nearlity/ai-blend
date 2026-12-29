"""Draggable 3D View overlay with live FK/IK, hand and root edits."""
import math
import json
import bpy
import gpu
import numpy as np
from bpy.props import BoolProperty
from mathutils import Quaternion, Vector, Matrix, Euler
from gpu_extras.batch import batch_for_shader
from . import previs_pose_layout as layout, viewport_notice
from .previs_pose_map import FrontMap
from .base_bodies import NAMES
from .previs_person import character
from . import previs_pose_session as edit, previs_rigify, previs_action_ik, previs_waist


_SHOULDER_BACKUP = 'octap_shoulder_previous_action'
_SHOULDER_EDIT = 'octap_shoulder_repaired_action'
_SHOULDER_STATE = 'octap_shoulder_previous_controls'


def _fold_shoulder_curves(rig, curves, scene):
    """Compose local shoulder turns into the upper arm in its own rest axes."""
    from .previs_keyframe_reduce import indices
    plans = []
    for side in ('left', 'right'):
        shoulder = rig.pose.bones[side + '_shoulder']
        arm = rig.pose.bones[side + '_upper_arm']
        if arm.parent != shoulder or shoulder.constraints or arm.constraints:
            raise ValueError('该臂受约束或已切换到 IK，请在 FK 动作上修复')
        if any(b.rotation_mode != 'QUATERNION' for b in (shoulder, arm)):
            raise ValueError('请选择使用原生四元数 FK 通道的简化小人动作')
        paths = [b.path_from_id('rotation_quaternion') for b in (shoulder, arm)]
        channels = [[curves.get((path, j)) for j in range(4)] for path in paths]
        active = [f for row in channels for f in row if f]
        if any(f.modifiers or f.sampled_points for f in active):
            raise ValueError('手臂通道含采样或修改器，请先在动作副本中烘焙')
        loc_scale = {(b.path_from_id(prop), j): expected for b in (shoulder, arm)
                     for prop, expected in (('location', 0.), ('scale', 1.)) for j in range(3)}
        for b in (shoulder, arm):
            if b.location.length > 1e-5 or any(abs(v - 1.) > 1e-5 for v in b.scale):
                raise ValueError('肩或上臂带有独立平移或缩放，无法同时保留骨长和支点')
        for key, expected in loc_scale.items():
            f = curves.get(key)
            if not f:
                continue
            points = list(f.keyframe_points)
            curved = any(a.interpolation == 'BEZIER' and
                         max(abs(a.handle_right.y-expected),abs(b.handle_left.y-expected)) > 1e-5
                         for a,b in zip(points, points[1:]))
            if f.modifiers or f.sampled_points or curved or any(abs(k.co.y-expected) > 1e-5 for k in points):
                raise ValueError('肩或上臂有单独的位移或缩放动画，请先保留这些通道')
        keys = sorted({float(k.co.x) for f in active for k in f.keyframe_points})
        if not keys:
            keys = [float(scene.frame_current) + scene.frame_subframe]
        # Sample subframes before thinning the result. Two curved rotations composed
        # at integer frames alone can differ visibly during motion blur or retiming.
        samples = np.arange(math.ceil(keys[0]*16), math.floor(keys[-1]*16)+1, dtype=float)/16.
        steps = [float(b.co.x)-.002 for f in active for a,b in
                 zip(f.keyframe_points,list(f.keyframe_points)[1:]) if a.interpolation == 'CONSTANT' and b.co.x-a.co.x>.002]
        times = np.unique(np.r_[samples, keys, steps])
        rest = (shoulder.bone.matrix_local.inverted() @ arm.bone.matrix_local).to_quaternion()
        rest_inv = rest.inverted()
        rotations = []
        for t in times:
            qs = [Quaternion(tuple(f.evaluate(float(t)) if f else default[j]
                    for j,f in enumerate(row))).normalized()
                  for row,default in zip(channels,(shoulder.rotation_quaternion,arm.rotation_quaternion))]
            folded = (rest_inv @ qs[0] @ rest @ qs[1]).normalized()
            if rotations and folded.dot(rotations[-1]) < 0:
                folded.negate()
            rotations.append(folded)
        values = np.asarray(rotations)
        knots = sorted(set().union(*(indices(times, values[:,j], .00015) for j in range(4))))
        plans.append((paths, times[knots], values[knots]))
    return plans


def _shoulder_controls(rig):
    state = {}
    for side in ('left', 'right'):
        p = rig.pose.bones[side + '_shoulder']
        state[side] = [list(p.lock_rotation), p.lock_rotation_w, p.lock_rotations_4d,
                       p.bone.hide, p.bone.hide_select, p.custom_shape.name if p.custom_shape else '']
    return state


def _restore_shoulders(rig):
    old = rig.get(_SHOULDER_BACKUP)
    candidate = rig.get(_SHOULDER_EDIT)
    ad = rig.animation_data
    if not old or not candidate or not ad or ad.action != candidate or not ad.action_slot:
        raise ValueError('动作已切换，请选回肩部修复副本再恢复')
    state = json.loads(rig[_SHOULDER_STATE])
    slot = next((s for s in old.slots if s.identifier == ad.action_slot.identifier), None)
    if slot is None:
        raise ValueError('原动作槽已被修改，请恢复原动作槽后再试')
    ad.action = old
    ad.action_slot = slot
    # Blender keeps the last evaluated pose for components absent from the restored action.
    for name, components in state.get('unkeyed', {}).items():
        for i, value in components:
            rig.pose.bones[name].rotation_quaternion[i] = value
    for side, (locks,w,four,hidden,disabled,shape) in state.get('controls', state).items():
        p = rig.pose.bones[side + '_shoulder']
        p.lock_rotation,p.lock_rotation_w,p.lock_rotations_4d = locks,w,four
        p.bone.hide,p.bone.hide_select = hidden,disabled
        shape_key = 'octap_shoulder_widget_' + side
        p.custom_shape = rig.get(shape_key) or (bpy.data.objects.get(shape) if shape else None)
        if shape_key in rig:
            del rig[shape_key]
    for key in (_SHOULDER_BACKUP, _SHOULDER_EDIT, _SHOULDER_STATE, 'octap_stable_shoulders'):
        if key in rig:
            del rig[key]


def _repair_shoulders(rig, scene):
    from .previs_characters import lock_block_shoulders, simplified_block
    if not simplified_block(rig) or rig.get('octap_stable_shoulders'):
        raise ValueError('请选择需要修复肩部的参考小人或经典小人')
    ad = rig.animation_data
    if not ad or not ad.action or not ad.action_slot:
        raise ValueError('该小人没有可修复的当前动作')
    if (ad.use_tweak_mode or (ad.use_nla and any(not t.mute and any(not s.mute for s in t.strips)
                                               for t in ad.nla_tracks))):
        raise ValueError('请在独立的 FK 动作上修复肩部，当前正在混合其他动作')
    if any(any(name in f.data_path for name in ('_shoulder"', '_upper_arm"')) for f in ad.drivers if not f.mute):
        raise ValueError('肩或上臂有用户驱动，请先在动作副本中烘焙')
    original = ad.action
    slot = ad.action_slot
    def bags(action):
        return [b for layer in action.layers for strip in layer.strips if strip.type == 'KEYFRAME'
                for b in strip.channelbags if b.slot_handle == slot.handle]
    source_bags = bags(original)
    if len(source_bags) != 1:
        raise ValueError('请选择单层 FK 动作，当前有多个动作层或缺少关键帧')
    source_curves = {(f.data_path, f.array_index): f for f in source_bags[0].fcurves
                     if not f.mute and not (f.group and f.group.mute)
                     and (f.keyframe_points or f.sampled_points or f.modifiers)}
    plans = _fold_shoulder_curves(rig, source_curves, scene)
    state = _shoulder_controls(rig)
    unkeyed = {}
    for side in state:
        for part in ('shoulder', 'upper_arm'):
            bone = rig.pose.bones[side + '_' + part]
            path = bone.path_from_id('rotation_quaternion')
            values = [(i, v) for i, v in enumerate(bone.rotation_quaternion) if (path, i) not in source_curves]
            if values:
                unkeyed[bone.name] = values
    duplicate = original.copy()
    duplicate.name = original.name + ' · 肩部修复'
    armature = rig.data
    try:
        bag = bags(duplicate)[0]
        for (shoulder_path, arm_path), times, values in plans:
            for f in list(bag.fcurves):
                if f.data_path in (shoulder_path, arm_path):
                    bag.fcurves.remove(f)
            for j in range(4):
                neutral = bag.fcurves.new(data_path=shoulder_path,index=j)
                neutral.keyframe_points.insert(float(times[0]), float(j==0))
                curve = bag.fcurves.new(data_path=arm_path, index=j)
                curve.keyframe_points.add(len(times))
                curve.keyframe_points.foreach_set('co',np.column_stack((times,values[:,j])).astype('f').ravel())
                for point in curve.keyframe_points:
                    point.interpolation='LINEAR'
                curve.update()
        new_slot = next(s for s in duplicate.slots if s.identifier == slot.identifier)
        if armature.users > 1:
            rig.data = armature.copy()
        ad.action = duplicate
        ad.action_slot = new_slot
        rig[_SHOULDER_BACKUP] = original
        rig[_SHOULDER_EDIT] = duplicate
        rig[_SHOULDER_STATE] = json.dumps(dict(controls=state, unkeyed=unkeyed), ensure_ascii=False)
        for side in state:
            shape = rig.pose.bones[side+'_shoulder'].custom_shape
            if shape:
                rig['octap_shoulder_widget_'+side] = shape
        lock_block_shoulders(rig)
    except Exception:
        if rig.get(_SHOULDER_STATE) and ad.action == duplicate:
            _restore_shoulders(rig)
        elif ad.action == duplicate:
            ad.action = original
            ad.action_slot = slot
            for key in (_SHOULDER_BACKUP, _SHOULDER_EDIT):
                if key in rig:
                    del rig[key]
        if rig.data != armature:
            private_armature = rig.data
            rig.data = armature
            if not private_armature.users:
                bpy.data.armatures.remove(private_armature)
        if not duplicate.users:
            bpy.data.actions.remove(duplicate)
        raise


class OM_OT_RepairBlockShoulders(bpy.types.Operator):
    bl_idname = 'octap_motion.repair_block_shoulders'
    bl_label = '修复小人肩部'
    bl_description = '把当前动作的肩部转动移入上臂；再次执行可恢复原动作'
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        rig = character(context.active_object) or context.scene.octap_motion.target
        if not rig:
            self.report({'WARNING'}, '请先选择简化小人')
            return {'CANCELLED'}
        try:
            if rig.get(_SHOULDER_BACKUP):
                _restore_shoulders(rig)
                message = '已恢复肩部修复前的动作'
            else:
                _repair_shoulders(rig, context.scene)
                message = '已创建肩部修复动作副本'
            context.scene.frame_set(context.scene.frame_current, subframe=context.scene.frame_subframe)
        except (ValueError, RuntimeError) as exc:
            self.report({'WARNING'}, str(exc))
            return {'CANCELLED'}
        self.report({'INFO'}, message)
        return {'FINISHED'}


class OM_OT_PoseBoard(bpy.types.Operator):
    bl_idname='octap_motion.pose_board'
    bl_label='骨骼调节'
    bl_options={'REGISTER','UNDO'}
    _area_token=None

    def invoke(self,context,event):
        if type(self)._area_token is not None:
            self.report({'INFO'},'姿势控制器已打开');return {'CANCELLED'}
        rig=self.visible_actor(context, character(context.active_object) or context.scene.octap_motion.target)
        if not rig:
            self.report({'INFO'},'请先选择一个已绑定角色');return {'CANCELLED'}
        issue=edit.edit_issue(rig)
        if issue:
            self.report({'WARNING'},issue);return {'CANCELLED'}
        self.area=context.area
        if not self.area or self.area.type!='VIEW_3D':
            self.report({'INFO'},'请在 3D 视图打开骨骼调节');return {'CANCELLED'}
        self.region=next((r for r in self.area.regions if r.type=='WINDOW'),None)
        if not self.region:return {'CANCELLED'}
        self.chooser=None;self.poses_ui={};self.maps={};self.input_axis=0;self.sessions={};self.buttons={};self.points={};self.leaders=[];self.tris=None;self.cache=None
        self.hover=None;self.slider_span=None
        self.drag=None;self.auto=False;self.mirror=False;self.ik=False
        self.viewport_edit=None;self.viewport_timer=None
        self.page='BODY';self.side='left';self.finger='all';self.numeric=None;self.axis='FREE';self.restore_menu=False
        self.configure_grid(context)
        self.select(context,rig)
        self.handle=bpy.types.SpaceView3D.draw_handler_add(self.draw_overlay,(), 'WINDOW','POST_PIXEL')
        type(self)._area_token=self.area.as_pointer();context.window_manager.modal_handler_add(self)
        self.area.tag_redraw();return {'RUNNING_MODAL'}

    def select(self,context,rig):
        if rig not in self.sessions:
            # Build geometry before taking a working copy of the user's Action.
            self.maps[rig]=FrontMap(context.scene,rig,edit.controls(rig))
            self.sessions[rig]=edit.PoseSession(context,rig,preview_limb_roll=True)
        if hasattr(self,'rig'):
            self.poses_ui[self.rig]=(self.angle,self.amount,self.selected)
        self.angle,self.amount,saved=self.poses_ui.get(rig,(0.,0.,'hips'))
        self.s=self.sessions[rig];self.rig=rig
        self.front=self.maps[rig]
        self.ik=previs_action_ik.active(self.s)
        self.selected=saved if saved in self.available() else saved.replace('toe','foot') if 'toe' in saved else 'hips'
        if self.selected not in self.available():self.selected=next(iter(self.available()),'move')
        if not any(key.startswith(self.side+'_') for key in self.s.fingers):
            self.side=next((side for side in edit.SIDES if any(k.startswith(side+'_') for k in self.s.fingers)),'left')
        if self.finger!='all' and not any(k.startswith(self.side+'_'+self.finger+'_') for k in self.s.fingers):
            self.finger='all'
        self.page='BODY';self.cache=None;self.restore_menu=False

    def available(self):
        block = self.rig.get('octap_previs_character_family') == 'BLOCK'
        # A rigid figure exposes its torso and limb segments as controls.
        hidden = {'chest', 'upper_chest', 'left_shoulder', 'right_shoulder',
                  'left_hand', 'right_hand', 'left_foot', 'right_foot'} if block else set()
        return [name for name in NAMES if name in self.s.names and name not in hidden and 'palm' not in name
                and (not name.endswith('toe') or not block and self.rig.data.bones[self.s.names[name]].use_deform)]

    def choices(self,context):
        return sorted((o for o in context.view_layer.objects if o.type=='ARMATURE' and o.data.bones
                       and o.visible_get(view_layer=context.view_layer) and not edit.edit_issue(o)),key=lambda o:o.name)

    def visible_actor(self, context, rig):
        if not rig or rig.visible_get(view_layer=context.view_layer):
            return rig
        if not rig.get('octap_previs_actor'):
            return None
        candidates = [o for o in self.choices(context) if o.get('octap_previs_actor') and
                      o.get('octap_previs_owner') == rig.get('octap_previs_owner')]
        return next((o for o in candidates if o['octap_previs_actor'] == rig['octap_previs_actor']),
                    candidates[0] if candidates else None)

    def role_label(self):
        family=self.rig.get('octap_previs_character_family')
        if self.rig.get('octap_block_preset')=='RIGIFY':return 'Rigify 白模角色'
        if family=='BLOCK':
            return '经典小人' if self.rig.get('octap_block_preset','CLASSIC')=='CLASSIC' else '简化白模'
        kind=self.rig.get('octap_previs_character_model','')
        if family in {'BOTS','BASE'} and kind:
            return '标准人体 · '+{'X_BOT':'X Bot','Y_BOT':'Y Bot','BASE_1':'基础 1','BASE_2':'基础 2'}.get(kind,kind)
        if self.rig.get('octap_previs_actor') and self.rig.get('octap_custom_character'):
            return self.rig['octap_custom_character']
        return self.rig.name

    def root_changed(self):
        if self.s.master:
            return not np.allclose(self.s.master.matrix_basis,self.s.base_root,atol=1.e-5)
        root=self.s.root or (self.rig.parent if self.rig.parent and self.rig.parent.get('octap_previs_root') else None)
        if root is None:return False
        ref=root.get('octap_root_reference')
        return ref is not None and not np.allclose(root.matrix_basis,np.array(ref).reshape(4,4),atol=1.e-6)

    def ik_target(self):
        return self.ik and self.selected.endswith(('hand','foot','shin','forearm'))

    def is_position(self):
        return self.selected=='move' or self.ik_target() or self.waist_height()

    def waist_height(self):
        return self.selected=='spine' and self.axis=='HEIGHT' and previs_waist.supported(self.rig,self.s.names)

    def hand_amount(self,side,finger):
        ids=[n for key,n in self.s.fingers.items() if key.startswith(side+'_') and
             (finger=='all' or '_'+finger+'_' in key)]
        if not ids:return 0.
        angles=[self.rig.pose.bones[n].matrix_basis.to_euler('XYZ').x for n in ids]
        return float(np.clip(math.degrees(np.mean(angles))/.85,0,100))

    def display_values(self):
        key=self.selected
        if key in ('move','turn'):
            root=self.s.root
            if root is None:return (0.,0.,0.)
            if key=='turn':return np.rad2deg(self.s.root_angles())
            return np.array(self.s.root_displacement())*100
        name=self.s.names.get(key)
        if name is None:return (0.,0.,0.)
        # Read the solved limb in both modes. The FK channel can be stale in
        # IK, and snapping it must not change the slider's zero reference.
        limb=previs_rigify.limb(self.rig,key)
        if limb:
            name=next((org.name for org,fk in zip(limb[1],limb[2]) if fk.name==name),name)
        frame=(self.s.scene.frame_current,self.s.scene.frame_subframe)
        if frame not in self.front.baselines:self.front.matrices(frame)
        bone=self.rig.pose.bones[name];idx=self.front.index[name]
        base=Matrix(self.front.baselines[frame][idx])
        parent=bone.parent.matrix if bone.parent else Matrix.Identity(4)
        reference=parent@base
        if self.waist_height():
            hip=self.rig.pose.bones[self.s.names['hips']]
            baseline=Matrix(self.front.baselines[frame][self.front.index[hip.name]])
            parent=hip.parent.matrix if hip.parent else Matrix.Identity(4)
            return np.array(self.rig.matrix_world.to_3x3() @ (hip.head-(parent@baseline).translation))*100
        if key=='spine' and previs_waist.supported(self.rig,self.s.names):
            hips=self.rig.pose.bones[self.s.names['hips']]
            if bone.parent==hips:
                base_hips=Matrix(self.front.baselines[frame][self.front.index[hips.name]])
                upper_parent=hips.parent.matrix if hips.parent else Matrix.Identity(4)
                reference=upper_parent@base_hips@base
        if self.is_position():return np.array(self.rig.matrix_world.to_3x3() @ (bone.head-reference.translation))*100
        change=bone.matrix.to_quaternion()@reference.to_quaternion().inverted()
        space=self.rig.matrix_world.to_quaternion()
        return np.rad2deg((space @ change @ space.inverted()).to_euler('XYZ'))

    def nudge(self,context,index,delta):
        axis=Vector(tuple(float(j==index) for j in range(3)))
        if self.selected in ('move','turn'):
            self.s.global_control(context)
            if self.selected=='move':
                if index<2:
                    self.s.move_root(axis*(delta/100))
            else:self.s.turn_root(index,math.radians(delta))
        elif self.waist_height():
            step=self.rig.matrix_world.to_3x3().inverted_safe() @ (axis*(delta/100))
            previs_waist.edit(context,self.rig,self.s.names,displacement=step,native_ik=previs_action_ik.active(self.s))
        elif self.ik_target():
            self.move_ik(context,axis*(delta/100))
        elif self.selected in self.s.names:
            # Numeric edits must affect a live control rather than dormant FK.
            previs_rigify.switch(context,self.rig,self.selected,False)
            angles=Euler(tuple(math.radians(v) for v in self.display_values()),'XYZ')
            previous=angles.to_quaternion()
            angles[index]+=math.radians(delta)
            self.rotate_bone(context,angles.to_quaternion()@previous.inverted())
        context.view_layer.update();self.cache=None

    def rotate_bone(self,context,rot):
        key=self.selected
        space=self.rig.matrix_world.to_quaternion()
        rot=space.inverted() @ rot @ space
        if key=='spine' and previs_waist.supported(self.rig,self.s.names):
            previs_waist.edit(context,self.rig,self.s.names,rotation=rot,native_ik=previs_action_ik.active(self.s))
            return
        if key=='hips' and previs_action_ik.active(self.s):
            control=self.rig.pose.bones[previs_action_ik.BODY]
            edit.rotate(context,self.rig,control,rot)
            return
        edit.rotate(context,self.rig,self.rig.pose.bones[self.s.names[key]],rot)
        other=key.replace('left_','right_',1) if key.startswith('left_') else key.replace('right_','left_',1)
        if self.mirror and other!=key and other in self.s.names:
            previs_rigify.switch(context,self.rig,other,False)
            mirror=Matrix.Diagonal(Vector((-1,1,1)))
            edit.rotate(context,self.rig,self.rig.pose.bones[self.s.names[other]],(mirror@rot.to_matrix()@mirror).to_quaternion())

    def move_ik(self,context,offset):
        key=self.selected;side=key.partition('_')[0]
        offset=self.rig.matrix_world.to_3x3().inverted_safe() @ offset
        chain=('upper_arm','forearm','hand') if key.endswith(('hand','forearm')) else ('thigh','shin','foot')
        sides=(side,'right' if side=='left' else 'left') if self.mirror else (side,)
        for target_side in sides:
            if not all(target_side+'_'+p in self.s.names for p in chain):continue
            target=target_side+key[len(side):]
            d=offset.copy()
            if side!=target_side:d.x*=-1
            control=previs_action_ik.target(self.s,target)
            if control:
                if target.endswith(('shin','forearm')) and self.rig.get('octap_previs_character_family')!='BLOCK':
                    bones=[self.rig.pose.bones[self.s.names[target_side+'_'+p]] for p in chain]
                    previs_action_ik.bend_plane(context,self.rig,bones,Vector(),pole_offset=d)
                    continue
                mat=control.matrix.copy();mat.translation+=d
                control.matrix=mat
                context.view_layer.update()
                continue
            previs_rigify.switch(context,self.rig,target,True)
            if not previs_rigify.move(context,self.rig,target,d):
                edit.solve_ik(context,self.rig,[self.rig.pose.bones[self.s.names[target_side+'_'+p]] for p in chain],
                              d,target.endswith(('shin','forearm')))

    def grid_bounds(self,context):
        scale = context.preferences.system.ui_scale
        bounds = viewport_notice.content_rect(self.area,self.region,self.area.spaces.active,scale,sidebar_full=True)
        return (*bounds, scale)

    def configure_grid(self,context):
        self.dimensions = self.grid_bounds(context)
        left,bottom,right,top,ui_scale = self.dimensions
        self.grid=layout.Grid(right-left,top-bottom,ui_scale)
        self.scale=self.grid.unit
        self.width,self.height=self.grid.width*self.scale,self.grid.height*self.scale
        self.x,self.y=left+self.grid.left,bottom+self.grid.bottom
        self.cache=None

    def screen_rect(self,x,y,w,h):
        return (self.x+x*self.scale,self.y+(self.grid.height-y-h)*self.scale,w*self.scale,h*self.scale)

    def map_position(self,x,y):
        return self.screen_rect(*self.grid.art(x,layout.HEIGHT-y),0,0)[:2]

    def axis_range(self,index,value):
        if self.drag and self.drag[0]=='slider'+str(index) and self.slider_span:return self.slider_span
        base=100. if self.is_position() else 180.
        return max(base,math.ceil(abs(value)/base)*base)

    def scrub_slider(self,context,kind,x,fine=False):
        i=int(kind[-1]);left,_,width,_=self.buttons[kind]
        if fine:target=self.start_value+(x-self.drag[1])*self.slider_span*.2/max(width,1)
        else:target=(max(0.,min(1.,(x-left)/max(width,1)))*2-1)*self.slider_span
        self.nudge(context,i,target-self.start_value)

    def slider_value(self,x):
        left,_,width,_=self.buttons['curl']
        return max(0,min(100,((x-left)/width*195-5)/187*100))

    def draw_overlay(self):
        context=bpy.context
        if context.area!=self.area or context.region!=self.region:return
        try:
            if self.rig.name not in context.scene.objects:return
        except ReferenceError:return
        if self.dimensions!=self.grid_bounds(context):
            self.configure_grid(context)
        layout.draw(self,context)

    def hit(self,x,y):
        for name,(a,b,w,h) in reversed(list(self.buttons.items())):
            if self.restore_menu and name not in {'restore','rest','restore_disabled','reset_menu'}:
                continue
            if a<=x<=a+w and b<=y<=b+h:return name
        if self.restore_menu or self.chooser is not None:return None
        u,v=x,y
        if self.page=='HAND':
            choices=[(math.dist(self.map_position(px,layout.HEIGHT-py),(u,v))/self.scale,side,finger)
                     for (side,finger),(px,py) in self.hand_hits.items()]
            distance,side,finger=min(choices,default=(999,'',''))
            if distance<17:return 'digit:'+side+':'+finger
        else:
            choices=[(math.dist(self.map_position(px,py),(u,v))/self.scale,name) for name,(px,py) in self.points.items()]
            distance,name=min(choices,default=(999,''))
            if distance<12:return '@'+name
        return None

    def apply_drag(self,context,dx,dy,right=False):
        s=self.s;key=self.selected
        if self.page=='HAND':
            for n,name in s.fingers.items():
                sides=edit.SIDES if self.mirror else (self.side,)
                if n.split('_',1)[0] not in sides or self.finger!='all' and '_'+self.finger+'_' not in n:continue
                bone=self.rig.pose.bones[name]
                loc,rotation,scale=bone.matrix_basis.decompose()
                euler=rotation.to_euler('XYZ');euler.x=math.radians(self.amount*.85)
                edit.set_basis(bone,Matrix.LocRotScale(loc,euler.to_quaternion(),scale))
        elif key in ('move','turn'):
            s.global_control(context)
            if key=='move':
                s.move_root(Vector((dx*.007,dy*.007,0)))
            else:s.turn_root(2,dx*.009)
        elif key in s.names:
            if self.waist_height():
                self.nudge(context,2,dy*.4)
            elif self.ik_target():
                self.move_ik(context,Vector((dx*.004,0,dy*.004)))
            else:
                previs_rigify.switch(context,self.rig,key,False)
                bone=self.rig.pose.bones[s.names[key]]
                if right:rot=Quaternion((0,1,0),dx*.012)
                elif self.axis=='BEND':rot=Quaternion((1,0,0),(dx-dy)*.012)
                elif self.axis=='TWIST':rot=Quaternion((self.rig.matrix_world.to_3x3() @ (bone.tail-bone.head)).normalized(),(dx-dy)*.012)
                else:rot=Quaternion((0,0,1),dx*.012)@Quaternion((1,0,0),-dy*.012)
                self.rotate_bone(context,rot)
        context.view_layer.update();self.cache=None

    def close(self,context,keep):
        try:
            self.finish_viewport_edit(context, keep)
            for rig,s in self.sessions.items():
                try:
                    if rig and rig.name in context.scene.objects:s.finish(context,keep)
                except ReferenceError:continue
        finally:
            bpy.types.SpaceView3D.draw_handler_remove(self.handle,'WINDOW')
            type(self)._area_token=None;self.area.tag_redraw()
        return {'FINISHED'} if keep else {'CANCELLED'}

    def key_targets(self,context,prefer_native=True):
        session=self.s
        if prefer_native and self.page!='HAND' and context.mode=='POSE' and context.active_object==self.rig:
            native=[b for b in (context.selected_pose_bones or ()) if b.id_data==self.rig]
            if native:
                for bone in native:yield bone,edit.props(bone)
                return
        if self.page=='HAND':
            for name,actual in session.fingers.items():
                if not self.mirror and not name.startswith(self.side+'_'):continue
                if self.finger!='all' and '_'+self.finger+'_' not in name:continue
                bone=self.rig.pose.bones[actual]
                yield bone,(edit.props(bone)[1],)
            return
        if self.selected in ('move','turn'):
            root=session.global_control(context)
            yield root,(('location' if self.selected=='move' else edit.props(root)[1]),)
            return
        if self.selected=='hips' and previs_action_ik.active(session):
            control=self.rig.pose.bones[previs_action_ik.BODY]
            yield control,(edit.props(control)[1],)
            return
        keys=[self.selected]
        if self.selected=='spine' and previs_waist.supported(self.rig,session.names):
            keys+=['hips']
            if previs_action_ik.active(session):
                yield self.rig.pose.bones[previs_action_ik.BODY],('location','rotation_quaternion')
                for side in edit.SIDES:
                    for part in ('thigh','shin'):
                        ctrl=self.rig.pose.bones[previs_action_ik.bend_handle(session.names[side+'_'+part])]
                        yield ctrl,(edit.props(ctrl)[1],)
            else:keys += [prefix+'_'+part for prefix in ('left','right') for part in ('thigh','shin','foot')]
        side,_,part=self.selected.partition('_')
        if self.mirror and side in edit.SIDES:
            keys.append(('right' if side=='left' else 'left')+'_'+part)
        for key in keys:
            if key not in session.names:continue
            if self.ik_target():
                control=previs_action_ik.target(session,key)
                if control:
                    if key.endswith(('shin','forearm')) and self.rig.get('octap_previs_character_family')!='BLOCK':
                        chain=('thigh','shin') if key.endswith('shin') else ('upper_arm','forearm')
                        for part in chain:
                            b=self.rig.pose.bones[previs_action_ik.bend_handle(session.names[key.partition('_')[0]+'_'+part])]
                            yield b,(edit.props(b)[1],)
                    else:yield control,('location',)
                    continue
                limb=previs_rigify.limb(self.rig,key)
                if limb:
                    parent,_,_,target,pole=limb
                    yield (pole if key.endswith(('forearm','shin')) else target),('location',)
                    yield parent,tuple(prop for prop in ('["IK_FK"]','["pole_vector"]') if prop[2:-2] in parent)
                    continue
                side=key.partition('_')[0]
                chain=('upper_arm','forearm') if key.endswith(('hand','forearm')) else ('thigh','shin')
                for segment in chain:
                    actual=session.names.get(side+'_'+segment)
                    if actual:
                        bone=self.rig.pose.bones[actual]
                        yield bone,(edit.props(bone)[1],)
                continue
            bone=self.rig.pose.bones[session.names[key]]
            yield bone,(('location',edit.props(bone)[1]) if key=='hips' and self.selected=='spine' else (edit.props(bone)[1],))

    def key_selection(self,context):
        if not self.s.key_selected(self.key_targets(context)):
            self.report({'INFO'},'当前选择没有可插帧的通道')
        self.area.tag_redraw()

    def select_timeline_channels(self,context):
        targets=[bone for bone,_ in self.key_targets(context, prefer_native=False)]
        if not targets:return
        active=targets[0].id_data
        if context.mode=='POSE' and context.active_object!=active:
            bpy.ops.object.mode_set(mode='OBJECT')
        if context.active_object!=active or not active.select_get():
            for obj in context.selected_objects:obj.select_set(False)
            active.select_set(True)
            context.view_layer.objects.active=active
        bones=[b for b in targets if isinstance(b,bpy.types.PoseBone)]
        if bones:
            if context.mode=='OBJECT' and (self.auto or context.scene.tool_settings.use_keyframe_insert_auto):
                bpy.ops.object.mode_set(mode='POSE')
            selected={b.name for b in bones}
            for b in self.rig.pose.bones:
                if hasattr(b,'select'):b.select=b.name in selected
                else:b.bone.select=b.name in selected
            self.rig.data.bones.active=bones[0].bone
        for area in context.screen.areas:
            if area.type in {'DOPESHEET_EDITOR','GRAPH_EDITOR'}:area.tag_redraw()

    def start_viewport_edit(self,context):
        session=self.s
        if context.mode=='POSE' and context.active_object==session.rig:
            targets=(b for b in (context.selected_pose_bones or ()) if b.id_data==session.rig)
        elif (context.mode=='OBJECT' and context.active_object is not None and
              context.active_object==session.rig.parent and context.active_object.get('octap_previs_root')
              and session.master is None):
            targets=(session.global_control(context),)
        else:return
        before=[(b,edit.raw(b)) for b in targets]
        if before:
            self.viewport_edit=(session,before,context.scene.frame_current_final)
            self.viewport_timer=context.window_manager.event_timer_add(.08,window=context.window)

    def finish_viewport_edit(self,context,record):
        if self.viewport_edit is None:return
        session,before,frame=self.viewport_edit
        self.viewport_edit=None
        context.window_manager.event_timer_remove(self.viewport_timer)
        self.viewport_timer=None
        # A timeline evaluation can change every animated channel. Only compare
        # the selected transform targets on the frame where G/R began.
        if record and context.scene==session.scene and context.scene.frame_current_final==frame:
            session.write_targets(before,self.auto)
            self.cache=None

    angle=0.;amount=0.
    def modal(self,context,event):
        try:
            if self.rig.name not in context.scene.objects:return self.close(context,False)
        except ReferenceError:return self.close(context,False)
        if self.viewport_edit is not None:
            if any(op.bl_idname in {'TRANSFORM_OT_translate','TRANSFORM_OT_rotate','TRANSFORM_OT_trackball'}
                   for op in context.window.modal_operators):
                return {'PASS_THROUGH'}
            self.finish_viewport_edit(context,True)
        x,y=event.mouse_x-self.region.x,event.mouse_y-self.region.y
        self.area.tag_redraw()
        if event.type=='TAB' and event.ctrl and not self.drag and self.numeric is None:
            return {'PASS_THROUGH'}
        if not self.drag:
            self.hover=self.hit(x,y) if self.x<=x<=self.x+self.width and self.y<=y<=self.y+self.height else None
        if event.type=='ESC' and event.value=='PRESS':
            if self.restore_menu:self.restore_menu=False;return {'RUNNING_MODAL'}
            if self.chooser is not None:self.chooser=None;return {'RUNNING_MODAL'}
            if self.numeric is not None:self.numeric=None;return {'RUNNING_MODAL'}
            if self.drag:
                self.undo_drag(context)
                if self.drag[0]!='header':self.angle,self.amount=self.old_angle,self.old_amount
                self.drag=None;return {'RUNNING_MODAL'}
            return self.close(context,False)
        if self.rig.get('octap_previs_actor') and not self.rig.visible_get(view_layer=context.view_layer):
            # Scrubbing the timeline can leave Blender's active rig on an old cut.
            # Switch before taking any new input so hidden actors cannot be edited.
            if self.hover in {'close','cancel','apply'} and event.type=='LEFTMOUSE' and event.value=='PRESS':
                return self.close(context,self.hover=='apply')
            rig = self.visible_actor(context, self.rig)
            if self.drag:
                self.drag=None
            self.numeric=None
            if rig:
                self.select(context,rig)
                return {'RUNNING_MODAL'}
            return {'PASS_THROUGH'}
        if self.numeric is not None:
            if event.value=='PRESS':
                if event.type in {'RET','NUMPAD_ENTER'}:
                    try:v=float(self.numeric)
                    except ValueError:
                        self.numeric=None;return {'RUNNING_MODAL'}
                    if not math.isfinite(v):
                        self.numeric=None;return {'RUNNING_MODAL'}
                    before=self.s.snapshot()
                    self.nudge(context,self.input_axis,v-self.display_values()[self.input_axis])
                    self.s.write(before,self.auto);self.angle=v;self.numeric=None
                elif event.type=='BACK_SPACE':self.numeric=self.numeric[:-1]
                elif event.unicode and event.unicode in '-.0123456789':self.numeric+=event.unicode
            return {'RUNNING_MODAL'}
        if self.drag:
            kind,ox,oy,before=self.drag
            if event.type=='MOUSEMOVE':
                if kind=='header':
                    left,bottom,right,top,_=self.dimensions
                    self.x=max(left,min(right-self.width,self.start_xy[0]+x-ox))
                    self.y=max(bottom,min(top-self.height,self.start_xy[1]+y-oy))
                else:
                    self.undo_drag(context)
                    if kind.startswith('axis'):
                        amount=(x-ox)/self.scale*(.22 if self.is_position() else .45)
                        self.nudge(context,int(kind[-1]),amount*(.1 if event.shift else 1.))
                    elif kind.startswith('slider'):
                        self.scrub_slider(context,kind,x,event.shift)
                    else:
                        if kind=='curl':self.amount=self.slider_value(x)
                        self.apply_drag(context,(x-ox)/self.scale,(y-oy)/self.scale,kind=='right')
                    self.angle=self.old_angle+(x-ox)*self.value_scale()/self.scale
                return {'RUNNING_MODAL'}
            if event.type in {'LEFTMOUSE','RIGHTMOUSE'} and event.value=='RELEASE':
                if kind!='header':
                    self.s.write(before,self.auto)
                    if before!=self.s.snapshot():bpy.ops.ed.undo_push(message='调整角色姿势')
                self.drag=None;return {'RUNNING_MODAL'}
            return {'RUNNING_MODAL'}
        if not (self.x<=x<=self.x+self.width and self.y<=y<=self.y+self.height):
            if self.restore_menu and event.type=='LEFTMOUSE' and event.value=='PRESS':
                self.restore_menu=False
            selected=self.visible_actor(context,character(context.active_object))
            if selected and selected!=self.rig and not edit.edit_issue(selected):self.select(context,selected)
            if (event.type in {'G','R'} and event.value=='PRESS' and not (event.alt or event.ctrl or event.oskey)
                    and 0<=x<self.region.width and 0<=y<self.region.height):
                self.start_viewport_edit(context)
            return {'PASS_THROUGH'}
        hit=self.hover
        if (event.type in {'I','K'} and not (event.ctrl or event.alt or event.shift or event.oskey)
                and self.chooser is None and not self.restore_menu):
            if event.value=='PRESS' and not event.is_repeat:self.key_selection(context)
            return {'RUNNING_MODAL'}
        if self.restore_menu and hit=='restore_disabled':
            return {'RUNNING_MODAL'}
        if event.type in {'WHEELUPMOUSE','WHEELDOWNMOUSE'} and hit and hit.startswith(('axis','slider')):
            before=self.s.snapshot()
            self.nudge(context,int(hit[-1]),(1 if event.type=='WHEELUPMOUSE' else -1)*(.1 if event.shift else 1.))
            self.s.write(before,self.auto)
            if before!=self.s.snapshot():bpy.ops.ed.undo_push(message='微调姿势数值')
            return {'RUNNING_MODAL'}
        if event.type not in {'LEFTMOUSE','RIGHTMOUSE'} or event.value not in {'PRESS','DOUBLE_CLICK'}:return {'RUNNING_MODAL'}
        if hit in {'close','cancel','apply'}:return self.close(context,hit=='apply')
        if hit=='cycle':
            self.chooser = 0 if self.chooser is None else None
        elif self.chooser is not None:
            if hit and hit.startswith('actor:'):
                rig=context.scene.objects.get(hit[6:])
                if rig and rig in self.choices(context):
                    if context.mode=='POSE' and context.active_object!=rig:bpy.ops.object.mode_set(mode='OBJECT')
                    for o in context.selected_objects:o.select_set(False)
                    rig.select_set(True);context.view_layer.objects.active=rig
                    self.select(context,rig)
                self.chooser=None
            elif hit=='next':self.chooser+=1
            elif hit=='previous':self.chooser=max(0,self.chooser-1)
        elif hit in {'body','hands'}:
            self.page='BODY' if hit=='body' else 'HAND'
            self.amount=self.hand_amount(self.side,self.finger)
        elif hit and hit.startswith('digit:'):
            _,self.side,self.finger=hit.split(':')
            self.amount=self.hand_amount(self.side,self.finger)
        elif self.restore_menu and hit not in {'rest','restore','reset_menu'}:self.restore_menu=False
        elif hit in edit.SIDES:self.side=hit
        elif hit and hit.startswith('finger_'):self.finger=hit[7:]
        elif hit=='auto':self.auto=not self.auto
        elif hit=='mirror':self.mirror=not self.mirror
        elif hit=='convert_ik':
            try:
                previs_action_ik.convert(context,self.s)
                self.ik=True;self.cache=None
            except (RuntimeError,ValueError) as error:
                self.report({'WARNING'},str(error))
        elif hit in {'ik','fk'}:
            self.ik=hit=='ik'
            previous=self.s.snapshot();previs_rigify.switch(context,self.rig,self.selected,self.ik)
            self.s.write(previous,self.auto);self.cache=None
        elif hit in {'FREE','BEND','TWIST','HEIGHT'}:self.axis=hit
        elif hit in {'reset_menu','done_reset'}:self.restore_menu=not self.restore_menu if hit=='reset_menu' else False
        elif hit=='key':self.key_selection(context)
        elif hit in {'rest','restore','single','root_reset'}:
            before=self.s.snapshot()
            if hit in {'rest','restore'}:
                try:self.s.restore_pose(context,hit=='restore')
                except (ValueError,KeyError,TypeError,AttributeError) as exc:
                    self.report({'WARNING'},str(exc));return {'RUNNING_MODAL'}
                self.restore_menu=False;self.angle=0.
            elif hit=='root_reset' or self.selected in {'move','turn'}:
                root=self.s.global_control(context)
                if hit=='root_reset':root.matrix_basis=self.s.base_root
                elif self.selected=='move':root.location=self.s.base_root.translation
                else:root.matrix_basis=Matrix.LocRotScale(root.location.copy(),self.s.base_root.to_quaternion(),root.scale.copy())
            elif self.selected in self.s.names:
                saved_pose=self.s.frame_channels()
                related=[self.selected]
                side,_,part=self.selected.partition('_')
                if self.mirror and side in edit.SIDES:
                    other=('right' if side=='left' else 'left')+'_'+part
                    if other in self.s.names:related.append(other)
                if self.ik_target():
                    # FK-backed IK manipulates the chain above a wrist or ankle.
                    # Restore the actual affected channels, not just the endpoint.
                    for bone,_ in self.key_targets(context,prefer_native=False):
                        if bone.name in saved_pose:edit.restore_channels(bone,saved_pose[bone.name])
                if self.selected=='hips' and previs_action_ik.active(self.s):
                    body=self.rig.pose.bones[previs_action_ik.BODY]
                    saved=saved_pose.get(body.name)
                    if saved is None and self.rig.pose.bones[self.s.names['hips']].constraints[body.name].mix_mode=='REPLACE':
                        saved=saved_pose[self.s.names['hips']]
                    if saved:edit.restore_channels(body,saved)
                    else:body.matrix_basis=Matrix.Identity(4)
                if self.selected=='spine' and previs_waist.supported(self.rig,self.s.names):
                    related.append('hips')
                    if previs_action_ik.active(self.s):
                        controls=[previs_action_ik.BODY]+[previs_action_ik.bend_handle(self.s.names[side+'_'+part])
                                 for side in edit.SIDES for part in ('thigh','shin')]
                        for name in controls:
                            control=self.rig.pose.bones[name]
                            if name in saved_pose:edit.restore_channels(control,saved_pose[name])
                            elif name==previs_action_ik.BODY and self.rig.pose.bones[self.s.names['hips']].constraints[name].mix_mode=='REPLACE':
                                edit.restore_channels(control,saved_pose[self.s.names['hips']])
                            else:control.matrix_basis=Matrix.Identity(4)
                    else:related.extend(side+'_'+part for side in edit.SIDES for part in ('thigh','shin','foot'))
                for key in related:
                    name=self.s.names[key];edit.restore_channels(self.rig.pose.bones[name],saved_pose[name])
                context.view_layer.update()
            self.s.write(before,self.auto);self.cache=None
        elif hit and hit.startswith('axis') and (event.ctrl or event.value=='DOUBLE_CLICK'):
            self.input_axis=int(hit[-1]);self.numeric=''
        elif hit and hit.startswith('slider'):
            i=int(hit[-1]);self.start_value=self.display_values()[i]
            self.slider_span=self.axis_range(i,self.start_value);self.old_angle,self.old_amount=self.angle,self.amount
            self.drag=(hit,x,y,self.s.snapshot());self.scrub_slider(context,hit,x,event.shift)
        elif hit and (hit.startswith(('@','axis')) or hit in {'move','turn','curl'}):
            if hit.startswith('@'):self.selected=hit[1:];self.angle=0.
            if hit in {'move','turn'}:
                try:self.s.global_control(context)
                except ValueError as exc:
                    self.report({'WARNING'},str(exc));return {'RUNNING_MODAL'}
                if self.selected!=hit:self.angle=0.
                self.selected=hit
            if hit.startswith('@') or hit in {'move','turn'}:
                self.select_timeline_channels(context)
            self.old_angle,self.old_amount=self.angle,self.amount
            if hit=='curl':self.amount=self.slider_value(x)
            self.drag=('right' if event.type=='RIGHTMOUSE' and hit.startswith('@') else hit,x,y,self.s.snapshot())
            if hit=='curl':self.apply_drag(context,0.,0.,False)
        elif y>self.y+self.height-40*self.scale:
            self.start_xy=(self.x,self.y);self.drag=('header',x,y,{})
        return {'RUNNING_MODAL'}

    def value_scale(self):
        if self.selected=='move':return .007
        if self.selected=='turn':return math.degrees(.009)
        if self.ik and self.selected.endswith(('hand','foot','forearm','shin')):return .004
        return math.degrees(.012)

    def undo_drag(self,context):
        if self.drag[0]=='header':self.x,self.y=self.start_xy;return
        for name,values in self.drag[3].items():
            target=self.rig.pose.bones.get(name) or self.s.root
            if target:edit.restore_channels(target,values)
        context.view_layer.update();self.cache=None
