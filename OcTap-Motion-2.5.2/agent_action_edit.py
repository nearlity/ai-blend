"""Signed controller edits shared by the Blender panel and the MCP client."""
import hashlib
import json
import math
import uuid

import numpy as np
from mathutils import Euler, Quaternion

from . import agent_animation, agent_limb_roll, agent_rig, previs_rigify
from .compat import action_curves
from .previs_keyframe_reduce import action_signature, GENERATED_ACTION


def _hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _fps(scene):
    return scene.render.fps / scene.render.fps_base


def _rig(scene, actor):
    rig = scene.objects.get(actor) if isinstance(actor, str) else None
    if not rig or rig.type != 'ARMATURE' or not rig.animation_data or not rig.animation_data.action:
        raise ValueError('请选择有动作的独立演员')
    return rig


def managed(rig):
    return bool(rig and rig.animation_data and rig.animation_data.action and
                rig.animation_data.action.get('octap_curve_version'))


def require_legacy(rig):
    if managed(rig):
        raise ValueError('当前是可编辑主控动作，请用 motion_inspect_action 和 motion_preview_action_edit 按段修整')


def _curves(rig, action=None):
    ad = rig.animation_data
    action = action or ad.action
    slot = action.slots[list(ad.action.slots).index(ad.action_slot)] if ad.action_slot else None
    return {(c.data_path, c.array_index): c for c in action_curves(action, slot, require_slot=True)}


def _constraints(rig):
    # Include protected channels, IK mode and the actual constraint stack, not just the pose at this frame.
    rows = []
    for bone in rig.pose.bones:
        rows.append((bone.name, bone.rotation_mode, tuple(bone.lock_rotation), tuple(bone.lock_location),
                     bone.lock_rotation_w, bone.lock_rotations_4d,
                     [(c.name, c.type, c.mute, c.influence, getattr(getattr(c, 'target', None), 'name', ''),
                       getattr(c, 'subtarget', '')) for c in bone.constraints]))
    return _hash([rows, [(d.data_path, d.array_index, d.mute) for d in rig.animation_data.drivers]])


def _slot_hash(rig, action):
    # Both source and candidate must survive save/reopen. Never swap actions to inspect the source.
    result = hashlib.sha256()
    for (path, axis), c in sorted(_curves(rig, action).items()):
        result.update(repr((path, axis, c.extrapolation, c.lock, c.mute, len(c.modifiers),
                            bool(c.group and c.group.lock), len(c.keyframe_points))).encode())
        for prop, width, dtype in (('co', 2, np.float32), ('handle_left', 2, np.float32),
                                   ('handle_right', 2, np.float32), ('handle_left_type', 1, np.int32),
                                   ('handle_right_type', 1, np.int32), ('interpolation', 1, np.int32),
                                   ('type', 1, np.int32)):
            raw = np.empty(len(c.keyframe_points)*width, dtype=dtype)
            c.keyframe_points.foreach_get(prop, raw)
            result.update(raw.tobytes())
    result.update(repr([(m.name, m.frame) for m in action.pose_markers]).encode())
    result.update(str(action.get('octap_curve_events', '')).encode())
    return result.hexdigest()


def _safe(rig):
    ad = rig.animation_data
    action = ad.action
    if rig.library or action.library or len(rig.users_scene) != 1 or ad.use_tweak_mode or (
            ad.use_nla and any(t.strips and not t.mute for t in ad.nla_tracks)):
        return '共享、链接或 NLA 动作需要独立副本'
    if rig.get('octap_sparse_action') and action == rig.get('octap_dense_action'):
        return '当前为解算原版，请先切回可编辑副本'
    if rig.get('octap_custom_character'):
        return '自定义绑定尚无经过核对的主控映射'
    proof = action.get('octap_sparse_signature')
    if not proof and 'octap_previs_actor' in rig:
        proof = rig.get(GENERATED_ACTION)
    if not proof or proof != action_signature(rig):
        return '动作含手改或来源未知，已保护原键'
    if action.get('octap_edit_proof') and action['octap_edit_proof'] != _slot_hash(rig, action):
        return '控制器或切线已经手动修改'
    return ''


def _source(scene, rig, first, last):
    from .agent_api import _current_result
    from .previs_source_joints import bound_observations, bound_runs
    result = dict(source_sha256=None, shot_id=str(rig.get('octap_previs_shot_id', '')),
                  identity=str(rig.get('octap_previs_identity', '')), contacts=[], evidence='unavailable')
    try:
        _, data = _current_result(scene, verify_source=False, allow_embedded=True)
    except (ValueError, AttributeError, KeyError, OSError):
        data = json.loads(scene.get('octap_previs_project', '{}'))
    shot = next((v for v in data.get('shots', ()) if str(v['id']) == result['shot_id']), None)
    if not shot:
        return result
    origin = scene.frame_start + shot['first']
    if first < origin or last >= scene.frame_start + shot['end']:
        raise ValueError('动作段超出角色所属镜头')
    times = data.get('source_pts_s') or data.get('timestamps_s')
    result['source_sha256'] = data.get('source_sha256')
    if times and last-scene.frame_start < len(times):
        result['seconds'] = [times[f-scene.frame_start] for f in (first, last)]
        result['time_basis'] = 'pts' if data.get('source_pts_s') else 'timeline'
    ident = str(rig.get('octap_previs_actor', ''))
    from .agent_default_review import hand_contacts
    protected = hand_contacts(shot, rig, first, last, start=scene.frame_start)
    if protected:
        result['hand_contacts'] = protected
    aliases = {ident}
    if rig.get('octap_manual_actor_join'):
        aliases.update(str(shot['actors'][i]['id']) for i, a, b in bound_runs(shot, rig)
                       if max(first, a+scene.frame_start-1) <= min(last, b+scene.frame_start-1))
    for group in shot.get('contact_groups', ()):
        members = [str(v) for v in group['members']]
        if aliases.isdisjoint(members):
            continue
        spans = group.get('construction_ranges') or group.get('adopted_ranges') or ()
        for lo, end in spans:
            if max(first, origin+lo) <= min(last, origin+end-1):
                result['contacts'].append(dict(members=members, first=origin+lo, last=origin+end-1))
    actor = next((a for a in shot.get('actors', ()) if str(a['id']) == ident), None)
    if actor:
        points = bound_observations(shot, rig, actor, (data['width'], data['height']), data['fps'])
        result['evidence'] = 'source_keypoints' if np.any(points[first-origin:last-origin+1, :, 2] > 0) else 'unavailable'
        result['observed'] = {}
        for i, part in enumerate(('shoulder', 'elbow', 'wrist', 'hip', 'knee', 'ankle')):
            for side, j in (('left', 5), ('right', 6)):
                span = points[first-origin:last-origin+1, i*2+j, 2]
                result['observed'][side+'_'+part] = [int(f+first) for f in np.where(span > 0)[0]]
    return result


def _channels(rig, requested):
    from .agent_rig_fk import limb_bones
    generated = previs_rigify.generated(rig)
    mapping = previs_rigify.control_mapping(rig) if generated else agent_rig.joints(rig)
    curves = _curves(rig)
    names = {}
    for target in ('right_hand', 'left_hand', 'right_foot', 'left_foot'):
        for part in limb_bones(target):
            if part in mapping:
                names[mapping[part]] = (part, target, 'FK')
        if generated:
            controller = previs_rigify.limb(rig, target)[3]
            names[controller.name] = (target, target, 'IK')
            roll = agent_limb_roll.control(rig, target)
            if roll:
                names[roll[0]] = (roll[1], target, 'ROLL')
    if requested is not None and (not isinstance(requested, list) or not 1 <= len(requested) <= 6 or
                                  any(not isinstance(n, str) or n not in names for n in requested) or
                                  len(requested) != len(set(requested))):
        raise ValueError('请从 motion_inspect_action 返回的四肢主控中选择 1–6 个')
    for name in requested or names:
        part, target, mode = names[name]
        bone = rig.pose.bones[name]
        prop = 'location' if mode == 'IK' else (
            'rotation_quaternion' if bone.rotation_mode == 'QUATERNION' else 'rotation_euler')
        path = bone.path_from_id(prop)
        reason = ''
        if ((mode == 'IK' and any(bone.lock_location)) or (mode == 'FK' and
                (any(bone.lock_rotation) or bone.rotation_mode == 'AXIS_ANGLE' or
                 (bone.lock_rotations_4d and bone.lock_rotation_w)))):
            reason = '控制器通道锁定'
        if any(d.data_path == path for d in rig.animation_data.drivers) or any(
                not c.mute and c.influence > 0 for c in bone.constraints):
            reason = '控制器受约束或驱动'
        channels = [curves.get((path, i)) for i in range(4 if prop == 'rotation_quaternion' else 3)]
        if any(c is None or not c.keyframe_points or c.mute or c.lock or (c.group and c.group.lock) or
               c.modifiers or c.sampled_points for c in channels):
            reason = '主控曲线缺失、锁定或有修改器'
        yield name, part, target, mode, prop, channels, reason


def _events(channels, first, last, fps):
    """Distinguish holds from slow arcs by local angular or translation speed."""
    ticks = range(first, last+1)
    values = np.array([[c.evaluate(f) for c in channels] for f in ticks])
    if len(channels) == 4:
        values /= np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1.e-8)
        speed = 2*np.arccos(np.clip(np.abs(np.sum(values[:-1]*values[1:], axis=1)), 0, 1))
    else:
        speed = np.linalg.norm(np.diff(values, axis=0), axis=1)
    if not speed.size or speed.max() < 1.e-5:
        return []
    result = []
    quiet = speed <= max(1.e-5, np.percentile(speed, 90)*.16)
    for a, b in np.flatnonzero(np.diff(np.r_[False, quiet, False])).reshape(-1, 2):
        if b-a >= max(2, round(.09*fps)) and b+2 < len(values):
            result.append(('hold_end', int(first+b)))
    # A relaxed arm can drift before a distinct release. Use the sustained speed
    # ratio across the transition, ignoring a lone peak or duplicate exposure.
    span = max(3, round(.13*fps))
    for j in range(span, len(speed)-span+1):
        old = speed[j-span:j]
        new = speed[j:j+span]
        if (speed[j] >= np.percentile(speed, 80) and speed[j] > 2*max(np.mean(old), 1.e-5)
                and np.median(new) > 2.4*max(np.mean(old), 1.e-5)
                and not any(abs(t-(first+j)) < span for _, t in result)):
            result.append(('hold_end', first+j))
    peak = int(first + np.argmax(speed) + 1)
    if first < peak < last:
        result.append(('velocity_peak', peak))
    return result


def inspect(context, args):
    from .agent_api import revision
    scene = context.scene
    rig = _rig(scene, args.get('actor'))
    first, last = args.get('first'), args.get('last')
    if (type(first) != int or type(last) != int or not scene.frame_start <= first < last <= scene.frame_end
            or last-first > 240):
        raise ValueError('请指定同镜连续 2–241 帧')
    action = rig.animation_data.action
    fps = _fps(scene)
    provenance = _source(scene, rig, first, last)
    recorded = json.loads(rig.get('octap_motion_events', '{}'))
    if recorded.get('clock') == 'scene_frame':
        provenance['events'] = [entry for entry in recorded.get('entries', ())
                                if entry['first'] <= last and entry['last'] >= first]
    protected = _safe(rig)
    controls = {}
    anchors = json.loads(action.get('octap_curve_events', '{}'))
    modes = agent_rig.segment_modes(rig, first, last, _curves(rig)) if previs_rigify.generated(rig) else {}
    holds = {entry['target'] for entry in provenance.get('hand_contacts', ())}
    for name, part, target, mode, prop, curves, reason in _channels(rig, args.get('controls')):
        row = dict(part=part, target=target, mode=mode, property=prop, locked=reason or protected,
                   key_times=[], events=[], protected_times=[])
        active_mode = modes.get(target, 'FK')
        row['active'] = mode == active_mode or (mode == 'ROLL' and active_mode in ('IK', 'FK'))
        if not row['active'] and not row['locked']:
            row['locked'] = '本段该肢体主控未激活或包含 IK/FK 切换'
        if target in holds and not row['locked']:
            row['locked'] = '该侧手臂处于已确认的握持或承托段'
        controls[name] = row
        if reason:
            continue
        times = sorted({k.co.x for c in curves for k in c.keyframe_points if first <= k.co.x <= last})
        row['key_times'] = times
        locks = {float(t) for t in anchors.get(name, ()) if first < t < last}
        row['events'] = [dict(event=event, frame=t, evidence='controller_motion')
                         for event, t in _events(curves, first, last, fps)]
        hard = {k.co.x for c in curves for k in c.keyframe_points if first < k.co.x < last and
                k.type not in {'GENERATED', 'KEYFRAME'}}
        hard.update(m.frame for m in [*action.pose_markers, *scene.timeline_markers] if first < m.frame < last)
        for entry in provenance.get('events', ()):
            if entry['control'] != target:
                continue
            if entry['kind'] in ('plant','interaction') and (entry['kind']=='plant' or not provenance['contacts']):
                row['locked'] = '承重脚或尚未核实对象的接触段'
            if entry['kind']=='hold' and first < entry['last'] < last:
                row['events'].append(dict(event='hold_end', frame=entry['last'], evidence=entry['source']))
        row['protected_times'] = sorted(locks | hard)
        row['hard_locks'] = sorted(hard)
        row['events'].sort(key=lambda ev:ev['frame'])
    signature = _slot_hash(rig, action)
    segment = _hash([rig.name, first, last, fps, signature, _context_hash(scene, rig), provenance])[:24]
    frames = sorted({first, last, (first+last)//2, *(ev['frame'] for row in controls.values() for ev in row['events'])})
    return dict(schema='octap-action-segment-1', actor=rig.name, first=first, last=last, fps=fps,
                action=action.name, action_signature=signature, segment=segment, revision=revision(scene),
                binding=agent_rig.describe(rig), source=provenance, controls=controls, locked=protected,
                review_frames=frames, holdout_frames=sorted({t+delta for t in frames for delta in (-1, 1)
                                                             if first <= t+delta <= last} - set(frames)))


def _move(scene, event, args):
    intent = args.get('intent')
    if intent == 'retime_release':
        shift = args.get('shift_seconds')
        if type(shift) not in (float, int) or not math.isfinite(shift) or not 0 < abs(shift) <= .5:
            raise ValueError('请输入 0 至半秒的非零时机调整量')
        return event + round(shift * _fps(scene), 4)
    if intent != 'pose_offset':
        raise ValueError('仅支持调整时机或局部主控姿态')
    return event


def _write(scene, old, curve, x, y, indices, slopes, lines):
    from .agent_rig_fk import _guard_curve
    # An existing integer key can round to e.g. 167.999985 in Blender.
    # Use its actual time for both halves of the guard and keep its handles.
    def boundary(tick):
        nearest = min((float(k.co.x) for k in old.keyframe_points), key=lambda f: abs(f-tick))
        return nearest if abs(nearest-tick) < min(.001, max(.00004, abs(tick)*1.5e-7)) else float(tick)
    first, last = boundary(x[0]), boundary(x[-1])
    if old.keyframe_points[0].co.x > first or old.keyframe_points[-1].co.x < last:
        raise ValueError('请将选段限制在原动作的有效范围内')
    outside = [tuple(k.co) for k in old.keyframe_points if not first <= k.co.x <= last]
    points = curve.keyframe_points
    for i in reversed(range(len(points))):
        if first < points[i].co.x < last:
            points.remove(points[i], fast=True)
    curve.update()
    for i in indices[1:-1]:
        k = points.insert(float(x[i]), float(y[i]), options={'FAST'})
        k.type = 'GENERATED'
    _guard_curve(curve, old, first+1, last-1)
    # Restore only the handles inside our interval. The two outer halves belong to the old action.
    covered = [k for k in curve.keyframe_points if first <= k.co.x <= last]
    if len(covered) != len(indices):
        raise ValueError('原控制器时间点过近，无法安全地保留边界')
    for i, j in enumerate(indices):
        if abs(covered[i].co.x-x[j]) > .001:
            raise ValueError('关键帧时刻冲突')
    for i, (a, b) in enumerate(zip(indices[:-1], indices[1:])):
        left, right = covered[i:i+2]
        left.interpolation = 'LINEAR' if (a, b) in lines else 'BEZIER'
        left.handle_right_type = right.handle_left_type = 'FREE'
        dt = (x[b]-x[a])/3.
        left.handle_right = (x[a]+dt, y[a]+slopes[a]*dt)
        right.handle_left = (x[b]-dt, y[b]-slopes[b]*dt)
    curve.update()
    now = [tuple(k.co) for k in curve.keyframe_points if not first <= k.co.x <= last]
    if now != outside:
        raise ValueError('选段外的键发生变化，已中止')
    sides = (np.arange(max(scene.frame_start, math.floor(old.range()[0])), first, .5),
             np.arange(last+.5, min(scene.frame_end, math.ceil(old.range()[1]))+.5, .5))
    drift = max((abs(curve.evaluate(t)-old.evaluate(t)) for side in sides for t in side), default=0.)
    if drift > 2.e-6:
        raise ValueError('选段外插值发生变化，请选取已有姿态作为端点')
    return drift


def _offset(values, prop, bone, delta, weights):
    limit = .1 if prop == 'location' else 25.
    raw = agent_animation._vector(delta, limit)
    if prop == 'location':
        return values + weights[:, None]*np.array(raw)
    rot = Euler([math.radians(x) for x in raw], 'XYZ').to_quaternion()
    result = []
    for value, weight in zip(values, weights):
        old = Quaternion(value) if prop == 'rotation_quaternion' else Euler(value, bone.rotation_mode).to_quaternion()
        q = old @ Quaternion().slerp(rot, float(weight))
        result.append(list(q if prop == 'rotation_quaternion' else q.to_euler(bone.rotation_mode, Euler(value, bone.rotation_mode))))
    return np.array(result)


def _fit(scene, rig, src, spec, event, moved, first, last):
    from .motion_curve_fit import fit, key_stats
    fps = _fps(scene)
    curves = _curves(rig)
    targets = spec.get('offsets', {})
    if not isinstance(targets, dict) or set(targets) != (set(spec['controls']) if spec['intent']=='pose_offset' else set()):
        raise ValueError('局部姿态需逐个指定所选控制器的修正量')
    checks = {}
    for name, part, target, mode, prop, channels, reason in _channels(rig, spec['controls']):
        old = [src[c.data_path, c.array_index] for c in channels]
        old_times = {round(k.co.x, 4) for c in old for k in c.keyframe_points if first <= k.co.x <= last}
        if any(k.interpolation not in {'BEZIER', 'LINEAR'} for c in old for k in c.keyframe_points
               if first <= k.co.x < last):
            raise ValueError('选段含阶梯或特殊插值，已保护')
        ticks = np.unique(np.r_[np.arange(first, last+1), moved])
        query = np.interp(ticks, [first, moved, last], [first, event, last])
        original = np.array([[c.evaluate(t) for c in old] for t in ticks])
        values = np.array([[c.evaluate(t) for c in old] for t in query])
        if prop == 'rotation_quaternion':
            for j in range(1, len(values)):
                if np.dot(values[j-1], values[j]) < 0:
                    values[j] *= -1
            if np.dot(values[-1], original[-1]) < 0:
                raise ValueError('跨越四元数符号接缝，请以相邻稳定姿态为界')
        elif prop == 'rotation_euler':
            if np.any(np.abs(np.diff(values, axis=0)) > math.pi):
                raise ValueError('选段跨越欧拉绕回，请先检查旋转连续性')
        if targets:
            weight = np.interp(ticks, [first, event, last], [0, 1, 0])
            smooth = weight*weight*(3.-2.*weight)
            if mode == 'ROLL':
                x, y, z = agent_animation._vector(targets[name], 25.)
                if x or z or not y:
                    raise ValueError('白模肢段扭转只接受局部 Y 轴角度')
                values[:, 1] += math.radians(y)*smooth
            else:
                values = _offset(values, prop, rig.pose.bones[name], targets[name], smooth)
        if np.max(abs(values-original)) < 1.e-6:
            continue
        tol = .0006 if prop == 'location' else .004
        keep, slopes, lines = fit(ticks, values, tol, (first, moved, last))
        if len(keep) >= len(ticks)-1 or len(keep) > max(5, len(old_times)+3):
            raise ValueError('该段需要过多补键，请选取明确的动作转折或缩小修正量')
        drift = 0.
        for col, c in enumerate(old):
            if mode == 'ROLL' and col != 1:
                continue
            if np.ptp(values[:, col]) < 1.e-7 and np.max(abs(values[:, col]-original[:, col])) < 1.e-7:
                continue
            curve = curves[c.data_path, c.array_index]
            drift = max(drift, _write(scene, c, curve, ticks, values[:, col], keep, slopes[:, col], lines))
        after = {round(k.co.x, 4) for c in channels for k in c.keyframe_points if first <= k.co.x <= last}
        current = np.array([[c.evaluate(t) for c in channels] for t in ticks])
        error = float(np.max(abs(current-values)))
        if error > tol + 2.e-5:
            raise ValueError('实际主控插值未达到目标，候选已撤销')
        checks[name] = dict(before=key_stats(old_times, fps, first, last), after=key_stats(after, fps, first, last),
                            key_times=sorted(after), outside_max=drift, max_component_error=error,
                            anchor_before=original[np.searchsorted(ticks, event)].tolist(),
                            anchor_after=current[np.searchsorted(ticks, moved)].tolist())
    if not checks:
        raise ValueError('该时机没有产生有效动作变化')
    return checks


def _sample(context, rig, first, last, selected):
    """Evaluate locks and the rendered shell at exposures and midpoints."""
    from .agent_restore_animation import _contacts
    scene = context.scene
    names = agent_rig.joints(rig)
    locks = ['hips'] + [p for p in ('left_foot','right_foot','left_hand','right_hand')
                        if p not in {entry[2] for entry in selected}]
    targets = set(entry[2] for entry in selected)
    roll = next((row[0] for row in selected if row[3] == 'ROLL'), None)
    skin = agent_limb_roll.probe(context, rig, roll) if roll else None
    samples = []
    result = []
    contacts = {}
    for i in range(first*2, last*2+1):
        scene.frame_set(i//2, subframe=.5*(i%2))
        if rig.hide_render or rig.hide_viewport:
            raise ValueError('动作段跨越人物显隐，请缩小范围')
        for name, part, end, mode, prop, curves, reason in selected:
            if mode == 'ROLL':
                if agent_limb_roll.control(rig, end) != (name, part):
                    raise ValueError('所选肢段不再使用内置扭转绑定')
            elif previs_rigify.generated(rig):
                switch = previs_rigify.limb(rig, end)[0]['IK_FK']
                if abs(switch-(1. if mode == 'FK' else 0.)) > .001:
                    raise ValueError('选段含 IK/FK 切换或当前主控未激活')
        row = []
        for part in locks + sorted(targets):
            if part not in names:
                raise ValueError('角色缺少可复核的手、脚或躯干')
            bone = rig.pose.bones[names[part]]
            row.extend([tuple(rig.matrix_world @ bone.head), tuple(rig.matrix_world @ bone.tail)])
        result.append(row)
        if skin:
            samples.append(skin())
        contacts[i/2.] = _contacts(context, rig)
    return np.array(result), len(locks)*2, contacts, samples


def _check_motion(before, after, first, last, event, moved, intent):
    previous, locks, old_hits, *before_roll = before
    current, _, hits, *after_roll = after
    if not np.isfinite(current).all():
        raise ValueError('蒙皮评估出现无效坐标')
    delta = np.linalg.norm(current-previous, axis=-1)
    fixed_mm = float(np.max(delta[:, :locks])) * 1000
    changed_mm = float(np.max(delta[:, locks:])) * 1000
    if fixed_mm > .02 or delta[[0, -1]].max() > .00002:
        raise ValueError('根、锁定肢体或区间端姿发生变化')
    extra = {}
    if before_roll and before_roll[0]:
        if changed_mm > .02:
            raise ValueError('肢段扭转引起末端漂移')
        extra = agent_limb_roll.verify(before_roll[0], after_roll[0])
    elif changed_mm < .01:
        raise ValueError('实际末端未随目标变化，请检查当前主控')
    added = [f for f in hits if hits[f] - old_hits[f]]
    if added:
        raise ValueError(f'第 {added[0]} 帧出现新增三角面相交，请缩小修正量')
    return dict(frame_count=last-first+1, half_frames=last-first, max_locked_mm=fixed_mm,
                max_endpoint_change_mm=changed_mm, new_triangle_contacts=added,
                original_event=event, revised_event=moved, intent=intent, **extra)


def _context_hash(scene, rig):
    neighbors = [(o.name, action_signature(o)) for o in scene.objects if o.type == 'ARMATURE' and
                 o != rig and o.get('octap_previs_shot_id') == rig.get('octap_previs_shot_id')]
    return _hash([_constraints(rig), sorted(neighbors), _fps(scene),
                  [(m.name, m.frame) for m in scene.timeline_markers]])


def validate(scene, rig, original, candidate, saved):
    receipt = saved['action_edit']
    if (_slot_hash(rig, original) != receipt['original'] or
            _slot_hash(rig, candidate) != receipt['candidate'] or
            _context_hash(scene, rig) != receipt['context']):
        raise ValueError('原动作、修整曲线、邻近角色或绑定已改变，请取消后重新检查')


def _prepare(context, args):
    scene = context.scene
    if any(scene.get(k) for k in (agent_animation.TRANSACTION, 'octap_agent_camera_preview',
                                  'octap_previs_transaction', 'octap_blockout_transaction')):
        raise ValueError('请先完成当前编辑预览')
    if (args.get('intent')=='retime_release' and 'offsets' in args or
            args.get('intent')=='pose_offset' and 'shift_seconds' in args):
        raise ValueError('每次预览请选择一种修整方式')
    if args.get('preview_only') is not True:
        raise ValueError('本接口仅创建可取消的动作预览')
    first, last = args.get('first'), args.get('last')
    info = inspect(context, args)
    if info['action_signature'] != args.get('action_signature') or info['segment'] != args.get('segment'):
        raise ValueError('动作段、曲线或约束已变化，请重新读取 motion_inspect_action')
    if info['locked']:
        raise ValueError(info['locked'])
    if not 7 <= last-first+1 <= 96:
        raise ValueError('请选择同镜连续 7–96 帧，不接受单帧连写')
    controls = args.get('controls')
    if not controls:
        raise ValueError('请选择需要修改的原生控制器')
    event = args.get('event_frame')
    if type(event) != int or not first+2 <= event <= last-2:
        raise ValueError('动作锚须在段内并为两侧留出过渡')
    moved = _move(scene, event, args)
    if not first+1 <= moved <= last-1:
        raise ValueError('调整后没有足够的过渡时间，已保留结束姿态')
    if args.get('intent') == 'retime_release' and not any(
            abs(ev['frame']-event) <= 1 and ev['event']=='hold_end'
            for row in info['controls'].values() for ev in row['events']):
        raise ValueError('该处没有可信的停顿结束事件，请先读取控制器事件')
    rig = _rig(scene, args['actor'])
    selected = list(_channels(rig, controls))
    if any(row[3] == 'ROLL' for row in selected) and (
            len(selected) != 1 or args.get('intent') != 'pose_offset' or info['source']['contacts']):
        raise ValueError('仅支持单独调整一个未接触肢段的局部 Y 轴扭转')
    for name, _, _, _, _, _, reason in selected:
        if reason:
            raise ValueError(name+' '+reason)
        entry = info['controls'][name]
        if entry['locked']:
            raise ValueError(name+' '+entry['locked'])
        # Only a specifically requested move may retime the inferred hold.
        if entry['hard_locks'] or any(abs(t-event)>.0001 or args['intent'] != 'retime_release'
                                      for t in entry['protected_times']):
            raise ValueError(name+' 包含锁定姿态或事件，请缩小选段')
    action = rig.animation_data.action
    history = json.loads(action.get('octap_local_edits', '[]'))
    for row in history:
        if not set(controls).intersection(row['controls']) or row['last'] < first or row['first'] > last:
            continue
        if (row['first'], row['last']) != (first, last):
            raise ValueError('与已采用的动作段交叠，请在原段内调整同一事件')
        if abs(event-row['anchor']) > 1.:
            raise ValueError('请沿用该段已确认的主姿态，不能连续逐帧追加')
    history = [row for row in history if row['controls'] != controls or (row['first'], row['last']) != (first, last)]
    history.append(dict(first=first, last=last, anchor=moved, controls=controls))
    spec = {k: args[k] for k in ('controls','intent','offsets','first','last','event_frame','shift_seconds') if k in args}
    return dict(rig=rig, selected=selected, spec=spec, event=event, moved=moved, history=history, info=info)


def _prepare_group(context, args):
    plans = [_prepare(context, args)]
    peer = args.get('partner')
    contacts = plans[0]['info']['source']['contacts']
    if peer is None:
        if contacts:
            raise ValueError('共享接触需要 partner 中对方同段的签名、控制器与修正量')
        return plans
    if not contacts or not isinstance(peer, dict) or set(peer)-{'actor','controls','segment','action_signature','offsets'}:
        raise ValueError('请选择已确认的双人接触对象')
    request = {k: args[k] for k in ('first','last','intent','event_frame','shift_seconds','preview_only') if k in args}
    plans.append(_prepare(context, {**request, **peer}))
    ids = {str(p['rig'].get('octap_previs_actor')) for p in plans}
    shots = {p['info']['source']['shot_id'] for p in plans}
    if (len(ids) != 2 or len(shots) != 1 or
            any(not p['info']['source']['contacts'] or
                any(ids != set(g['members']) for g in p['info']['source']['contacts']) for p in plans)):
        raise ValueError('两名角色与接触记录不符')
    if any(not row[2].endswith('_hand') for p in plans for row in p['selected']):
        raise ValueError('共享接触的姿态修整仅允许上肢，保护站位与支撑')
    return plans


def _stage(scene, plan, token):
    rig, spec = plan['rig'], plan['spec']
    src = _curves(rig)
    candidate = agent_animation.begin_copy(scene, rig, spec, token)
    plan['saved'] = json.loads(scene[agent_animation.TRANSACTION])
    if 'octap_contact_partners' in candidate:
        del candidate['octap_contact_partners']
    event, moved = plan['event'], plan['moved']
    plan['changes'] = _fit(scene, rig, src, spec, event, moved, spec['first'], spec['last'])
    candidate['octap_local_edits'] = json.dumps(plan['history'])
    candidate['octap_curve_version'] = 1
    if candidate.get('octap_curve_events'):
        anchors = json.loads(candidate['octap_curve_events'])
        for name in plan['changes']:
            anchors[name] = [moved if abs(t-event)<.0001 else t for t in anchors.get(name, ())]
        candidate['octap_curve_events'] = json.dumps(anchors)
    candidate['octap_sparse_signature'] = action_signature(rig)
    candidate['octap_edit_proof'] = _slot_hash(rig, candidate)


def preview(context, args):
    scene = context.scene
    plans = _prepare_group(context, args)
    first, last = args['first'], args['last']
    clock = scene.frame_current, scene.frame_subframe, scene.camera
    places = agent_animation.capture_placements(scene)
    token = uuid.uuid4().hex
    try:
        for plan in plans:
            plan['before'] = _sample(context, plan['rig'], first, last, plan['selected'])
        for i, plan in enumerate(plans):
            if i:
                del scene[agent_animation.TRANSACTION]
            _stage(scene, plan, token)
        reports = []
        for plan in plans:
            rig, info = plan['rig'], plan['info']
            event, moved = plan['event'], plan['moved']
            candidate = rig.animation_data.action
            after = _sample(context, rig, first, last, plan['selected'])
            checks = _check_motion(plan['before'], after, first, last, event, moved, args['intent'])
            if len(plans) > 1 and checks['max_endpoint_change_mm'] > 4.:
                raise ValueError('共享接触端点变化超过 4 毫米，请缩小修正量')
            plan['saved']['action_edit'] = dict(original=info['action_signature'], candidate=candidate['octap_edit_proof'],
                                               context=_context_hash(scene, rig))
            reports.append(dict(actor=rig.name, checks=checks, controllers=plan['changes'],
                                source=info['source'], action_signature=candidate['octap_edit_proof']))
        saved = plans[0]['saved']
        if len(plans) > 1:
            saved['partner'] = plans[1]['saved']
            reports[0]['partner'] = reports[1]
        scene[agent_animation.TRANSACTION] = json.dumps(saved, ensure_ascii=False)
        return dict(status='preview', kind='animation', preview_id=token, first=first, last=last,
                    review_frames=sorted({first, last, event, round(moved), event-1, event+1}), **reports[0])
    except Exception:
        for plan in reversed(plans):
            if 'saved' in plan:
                scene[agent_animation.TRANSACTION] = json.dumps(plan['saved'])
                agent_animation.finish(context, False, token)
        raise
    finally:
        scene.frame_set(clock[0], subframe=clock[1])
        scene.camera = clock[2]
        protected = {(p['rig'].pose.bones[k], p['info']['controls'][k]['property'])
                     for p in plans for k in p['spec']['controls']}
        agent_animation.restore_placements(places, protected if scene.get(agent_animation.TRANSACTION) else ())
        context.view_layer.update()


def finish_group(context, keep, saved):
    """Preflight both sides before changing either. All mutations are on the main thread."""
    scene = context.scene
    records = [dict(saved), saved['partner']]
    records[0].pop('partner')
    members = []
    for data in records:
        if data['id'] != saved['id']:
            raise ValueError('接触组成员或动作已经变化')
        rig, old, current = agent_animation.pending_actions(scene, data)
        if keep:
            validate(scene, rig, old, current, data)
        members.append((rig, old, current, data))
    if members[0][1] == members[1][1]:
        # The first preview already pinned this shared source when the second began.
        records[1]['fake_user'] = records[0]['fake_user']
    for rig, old, current, data in members:
        if keep:
            current['octap_contact_partners'] = json.dumps([m[0].name for m in members])
        scene[agent_animation.TRANSACTION] = json.dumps(data)
        agent_animation.finish(context, keep, data['id'])
    return dict(applied=keep, actors=[m[0].name for m in members])


def restore_group(context, action):
    scene = context.scene
    names = json.loads(action['octap_contact_partners'])
    old = []
    for name in names:
        rig = _rig(scene, name)
        candidate = rig.animation_data.action
        base = candidate.get('octap_agent_source_action')
        slot = candidate.get('octap_original_slot', 0)
        if (not base or candidate.get('octap_agent_correction') != action.get('octap_agent_correction') or
                (base.slots and not 0 <= slot < len(base.slots))):
            raise ValueError('请先撤回后续修整，再一起恢复双人接触')
        old.append((rig, candidate, base, slot))
    for rig, candidate, base, slot in old:
        candidate.use_fake_user = True
        unbind_variant(rig, candidate)
        rig.animation_data.action = base
        if base.slots:
            rig.animation_data.action_slot = base.slots[slot]
        base.use_fake_user = bool(candidate.get('octap_original_fake_user', True))
    scene.frame_set(scene.frame_current, subframe=scene.frame_subframe)
    return dict(actors=names, restored=True)


def bind_variant(rig, original, candidate):
    """RAW/EDITABLE switches should return to the artist's adopted revision."""
    from .previs_sparse import RAW, EDIT
    if 'octap_previs_actor' not in rig:
        return
    if rig.get(EDIT):
        candidate['octap_edit_prior'] = rig[EDIT]
    elif 'octap_edit_prior' in candidate:
        del candidate['octap_edit_prior']
    if not rig.get(RAW):
        rig[RAW] = original
        rig['octap_sparse_slot'] = rig.animation_data.action_slot.identifier
    rig[EDIT] = candidate


def unbind_variant(rig, candidate):
    from .previs_sparse import RAW, EDIT
    if rig.get(EDIT) != candidate:
        return
    previous = candidate.get('octap_edit_prior')
    if previous:
        rig[EDIT] = previous
    else:
        for key in (RAW, EDIT, 'octap_sparse_slot'):
            if key in rig:
                del rig[key]


def signed_fk_preview(context, rig, spec):
    """Accept one signed pose from an older FK client without ever baking the interval."""
    if (set(spec) != {'actor', 'first', 'last', 'segment', 'action_signature', 'bones'} or
            not isinstance(spec.get('bones'), list) or not 1 <= len(spec['bones']) <= 6):
        raise ValueError('可编辑动作请先用 motion_inspect_action 读段，再提交签名与一处过渡姿态')
    mapping = previs_rigify.control_mapping(rig) if previs_rigify.generated(rig) else {}
    frame = None
    offsets = {}
    for row in spec['bones']:
        if (not isinstance(row, dict) or set(row) != {'name','keys'} or not isinstance(row['name'], str)
                or not isinstance(row['keys'], list) or len(row['keys']) != 1):
            raise ValueError('可编辑主控每段只接收一处 FK 姿态，调节停顿请用 motion_preview_action_edit')
        name = mapping.get(row['name'], row['name'])
        key = row['keys'][0]
        if (not isinstance(key, dict) or set(key) != {'frame','rotation'} or type(key['frame']) != int or
                name in offsets or (frame is not None and frame != key['frame'])):
            raise ValueError('请选择同一处过渡姿态，不要重复主控')
        offsets[name] = key['rotation']
        frame = key['frame']
    controls = list(offsets)
    if any(channel[3] != 'FK' for channel in _channels(rig, controls)):
        raise ValueError('此入口只接受 FK 主控，IK 位移请用 motion_preview_action_edit')
    args = {k:v for k,v in spec.items() if k != 'bones'}
    return preview(context, dict(args, controls=controls, offsets=offsets, preview_only=True,
                                 event_frame=frame, intent='pose_offset'))

