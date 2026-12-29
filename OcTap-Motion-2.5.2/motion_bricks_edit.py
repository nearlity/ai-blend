"""Preview a MotionBricks transition on one generated FK Action."""
import json
import math
import uuid

import numpy as np
from mathutils import Matrix

from . import agent_animation, motion_asset, motion_asset_blender as native
from . import previs_project, text_adapter as soma
from .compat import action_curves


BODY = motion_asset.JOINTS[:22]


def _source(scene, actor, first, last, locks):
    rig = scene.objects.get(actor) if isinstance(actor, str) else None
    if not rig or rig.type != 'ARMATURE' or 'octap_previs_actor' not in rig:
        raise ValueError('请选择本镜头已经生成的 FK 预演人物')
    if scene.octap_motion.busy or any(scene.get(k) for k in (
            agent_animation.TRANSACTION, 'octap_agent_camera_preview', 'octap_previs_transaction',
            'octap_blockout_transaction', 'octap_previs_replacement', 'octap_agent_actor_range_preview',
            'octap_agent_screen_parts_preview', 'octap_agent_cast_color_preview')):
        raise ValueError('请先结束当前任务或预览')
    if type(first) != int or type(last) != int or first >= last:
        raise ValueError('请选择起点和终点帧')
    fps = scene.render.fps / scene.render.fps_base
    if not isinstance(locks, list) or any(type(f) != int or not first < f < last for f in locks):
        raise ValueError('需要保留的姿态帧须位于起点与终点之间')
    from .motionbricks_client import transition_anchors
    anchors = transition_anchors(first, last, locks, fps)
    shot_id = str(rig.get('octap_previs_shot_id', ''))
    data = previs_project.load(scene) or {}
    shot = next((s for s in data.get('shots', ()) if str(s['id']) == shot_id), None)
    context = math.ceil(3*fps/30 - 1.e-8)
    lo, hi = first-context, last+context
    if not shot or lo < scene.frame_start+shot['first'] or hi >= scene.frame_start+shot['end']:
        raise ValueError('起终点及两侧各 0.1 秒的参考动作须位于同一个镜头')
    ad = rig.animation_data
    if (rig.library or len(rig.users_scene) != 1 or not ad or not ad.action or
            ad.drivers or ad.action_influence != 1 or ad.action_blend_type != 'REPLACE' or
            any(not t.mute and t.strips for t in ad.nla_tracks) or
            len(ad.action.layers) != 1 or len(ad.action.layers[0].strips) != 1):
        raise ValueError('请选择使用单一可编辑动作的本地 FK 人物')
    if any(n not in rig.pose.bones or rig.pose.bones[n].rotation_mode != 'QUATERNION' for n in BODY):
        raise ValueError('此人物缺少预演身体骨骼或未使用四元数 FK')
    curves = list(action_curves(ad.action, ad.action_slot, require_slot=True))
    affected = {rig.pose.bones[n].path_from_id('rotation_quaternion') for n in BODY}
    affected.add(rig.pose.bones['hips'].path_from_id('location'))
    if any(fc.data_path in affected and (fc.lock or fc.mute or fc.modifiers or fc.sampled_points) for fc in curves):
        raise ValueError('身体曲线包含锁定、修改器或采样，请选择可编辑的 FK 动作')
    if any(any(rig.pose.bones[n].lock_rotation) or rig.pose.bones[n].lock_rotation_w
           and rig.pose.bones[n].lock_rotations_4d for n in BODY) or any(rig.pose.bones['hips'].lock_location):
        raise ValueError('已锁定身体通道，请选择可编辑的 FK 人物')
    return rig, shot_id, fps, lo, hi, anchors


class BodySpace:
    def __init__(self, scene, rig):
        mapping = {n:n for n in BODY}
        native._assert_rigid_rig(rig, mapping)
        self.unit = native._unit_scale(scene)
        _, self.axes, points, rotations = native._reference(rig, mapping, self.unit)
        self.reference = np.array([rotations[n] for n in BODY])
        self.origin = points['hips']
        skeleton, self.offsets, self.rest, _ = soma._load_skeleton()
        self.parents = skeleton['parents']
        self.indices = [skeleton['names'].index(n) for n in soma.SOMA_BODY]
        reference, locations = soma._fk(self.rest[None], self.offsets[:1], self.parents, self.offsets)
        self.soma_reference = reference[0]
        self.proportion = (native._leg_length([points[n] for n in BODY], set(BODY)) /
                           native._leg_length(locations[0,self.indices], set(BODY)))
        self.body_parents = []
        for n in BODY:
            parent = rig.pose.bones[n].parent
            while parent and parent.name not in BODY:
                parent = parent.parent
            self.body_parents.append(BODY.index(parent.name) if parent else None)

    def capture(self, rig):
        world = rig.matrix_world
        bones = [rig.pose.bones[n] for n in BODY]
        posed = np.array([(self.axes @ (world @ b.matrix).to_quaternion()).normalized() for b in bones])
        basis = np.array([b.rotation_quaternion for b in bones])
        hip = bones[0]
        world_root = world @ hip.head
        root = np.array((self.axes @ (world_root*self.unit) - self.origin)/self.proportion)
        root = root @ soma.SOURCE_TO_CANONICAL + self.offsets[0]
        nonbasis = (hip.parent.matrix @ hip.parent.bone.matrix_local.inverted() if hip.parent else
                    Matrix.Identity(4)) @ hip.bone.matrix_local
        loc_from_model = (np.array((world @ nonbasis).to_3x3().inverted() @ self.axes.inverted().to_matrix())
                          @ soma.SOURCE_TO_CANONICAL * self.proportion/self.unit)
        return root, posed, basis, np.array(hip.location), loc_from_model

    def to_soma(self, posed):
        mul, inv = soma._multiply, soma._inverse
        change = mul(posed, inv(self.reference))
        change = mul(mul(inv(soma.CANONICAL_Q), change), soma.CANONICAL_Q)
        targets = mul(change, self.soma_reference[self.indices])
        local = np.broadcast_to(self.rest, (len(posed),30,4)).copy()
        world = np.empty_like(local)
        for i, parent in enumerate(self.parents):
            if i in self.indices:
                world[:,i] = targets[:,self.indices.index(i)]
                local[:,i] = world[:,i] if parent < 0 else mul(inv(world[:,parent]), world[:,i])
            else:
                world[:,i] = local[:,i] if parent < 0 else mul(world[:,parent], local[:,i])
        return local[:,:,[1,2,3,0]]

    def from_soma(self, rotations, posed, original):
        mul, inv = soma._multiply, soma._inverse
        local = soma._unit_quaternions(rotations[:,:,[3,0,1,2]])
        world, _ = soma._fk(local, np.zeros((len(local),3)), self.parents, self.offsets)
        delta = mul(world[:,self.indices], inv(self.soma_reference[self.indices]))
        desired = mul(mul(mul(soma.CANONICAL_Q, delta), inv(soma.CANONICAL_Q)), self.reference)
        changes = mul(desired, inv(posed))
        result = np.empty_like(original)
        for i, parent in enumerate(self.body_parents):
            relative = changes[:,i] if parent is None else mul(inv(changes[:,parent]), changes[:,i])
            result[:,i] = mul(original[:,i], mul(mul(inv(posed[:,i]), relative), posed[:,i]))
        return soma._unit_quaternions(result)


def preview(context, actor, first, last, locked_frames=None):
    from .motionbricks_client import refine_motion
    scene = context.scene
    rig, shot, fps, lo, hi, anchors = _source(scene, actor, first, last, [] if locked_frames is None else locked_frames)
    space = BodySpace(scene, rig)
    ad = rig.animation_data
    source = ad.action
    original_curves = {(c.data_path,c.array_index):c for c in action_curves(source, ad.action_slot)}
    placements = agent_animation.capture_placements(scene)
    old, sub = scene.frame_current, scene.frame_subframe
    baseline = {n:tuple(rig.pose.bones[n].rotation_quaternion) for n in BODY}
    root_base = tuple(rig.pose.bones['hips'].location)
    edited = set()
    token = uuid.uuid4().hex
    try:
        samples = []
        for f in range(lo, hi+1):
            if (scene.frame_current,scene.frame_subframe) != (f,0):
                scene.frame_set(f)
            if rig.hide_viewport or rig.hide_render:
                raise ValueError(f'第 {f} 帧人物隐藏，需选用连续可见的本人动作')
            samples.append(space.capture(rig))
        roots, poses, bases, locations, root_maps = map(np.asarray, zip(*samples))
        locals_xyzw = space.to_soma(poses)
        out_q, out_roots = locals_xyzw.copy(), roots.copy()
        diagnostic = []
        for a, b in zip(anchors,anchors[1:]):
            # Continue automatic segments from the preceding generated motion.
            # User-locked anchors start a fresh transition from the authored approach.
            c = first-lo
            sl = slice(a-c-lo, b+c-lo+1)
            ctx_root, ctx_q = roots[sl].copy(), locals_xyzw[sl].copy()
            if a != first and a not in (locked_frames or ()):
                ctx_root[:c] = out_roots[a-c-lo:a-lo]
                ctx_q[:c] = out_q[a-c-lo:a-lo]
            result = refine_motion(ctx_root, ctx_q, fps, c, b-a+c)
            r, q = np.asarray(result['root_positions']), np.asarray(result['local_quaternions'])
            if r.shape != roots[sl].shape or q.shape != locals_xyzw[sl].shape or not np.isfinite(r).all():
                raise ValueError('MotionBricks 返回的动作长度或坐标无效')
            soma._unit_quaternions(q)
            out_roots[a+1-lo:b-lo] = r[c+1:c+b-a]
            out_q[a+1-lo:b-lo] = q[c+1:c+b-a]
            diagnostic.append(result.get('diagnostics', {}))
        solved = space.from_soma(out_q,poses,bases)
        root_values = locations + np.einsum('fij,fj->fi',root_maps,out_roots-roots)
        spec = dict(actor=actor,first=first,last=last,locked_frames=anchors[1:-1],method='motionbricks')
        candidate = agent_animation.begin_copy(scene,rig,spec,token)
        bag = candidate.layers[0].strips[0].channelbag(ad.action_slot,ensure=True)
        channels = []
        # Preserve the original components, including their quaternion signs, at all anchors.
        for n, values, raw, prop, default in [
                *((n,solved[:,i],bases[:,i],'rotation_quaternion',baseline[n]) for i,n in enumerate(BODY)),
                ('hips',root_values,locations,'location',root_base)]:
            bone = rig.pose.bones[n]
            path = bone.path_from_id(prop)
            vals = values.copy()
            if prop=='rotation_quaternion':
                vals[np.sum(vals*raw,axis=1)<0] *= -1
            for f in anchors:
                vals[f-lo] = raw[f-lo]
            if np.max(abs(vals-raw)) < 1.e-7:
                continue
            missing = []
            for idx in range(vals.shape[1]):
                old_curve = original_curves.get((path,idx))
                curve = bag.fcurves.find(path,index=idx) or bag.fcurves.new(path,index=idx)
                if old_curve is None:
                    missing.append(idx)
                    for f in (first-1,last+1):
                        curve.keyframe_points.insert(f,default[idx],options={'FAST'})
                for f in range(first,last+1):
                    k = curve.keyframe_points.insert(f,vals[f-lo,idx],options={'FAST'})
                    k.interpolation = 'LINEAR'
                curve.update()
                if old_curve:
                    agent_animation._guard_interval(scene,original_curves,curve,first,last)
            channels.append([n,prop,default,missing])
            if first <= old <= last:
                edited.add((bone,prop))
        if not channels:
            raise ValueError('模型没有产生可测的动作变化')
        transaction = json.loads(scene[agent_animation.TRANSACTION])
        transaction.update(placement_frame=[old,sub],channels=channels)
        scene[agent_animation.TRANSACTION] = json.dumps(transaction,ensure_ascii=False)
        return dict(preview_id=token,kind='animation',actor=actor,shot_id=shot,
                    original_action=source.name,action=candidate.name,first=first,last=last,
                    preserved_frames=anchors,diagnostics=diagnostic)
    except Exception:
        if scene.get(agent_animation.TRANSACTION):
            agent_animation.finish(context,False,token)
        raise
    finally:
        scene.frame_set(old,subframe=sub)
        agent_animation.restore_placements(placements,edited)
        context.view_layer.update()
