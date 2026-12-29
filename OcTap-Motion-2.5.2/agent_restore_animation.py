"""Bounded source-guided FK window preview. Edits a copy and uses independent exposures to accept it."""

import hashlib
import json

import bpy
import numpy as np
from mathutils.bvhtree import BVHTree

from . import agent_animation, agent_previs_review, agent_screen_pose
from .compat import action_curves
from .previs_temporal_review import reversals
from .render_template import _renderable_objects
from .agent_restore_animation_protocol import MODES
from .agent_default_review import opposite_bend


TORSO = ("left_upper_arm", "right_upper_arm", "left_thigh", "right_thigh")


def _measure(scene, data, shot, rig, ticks, *, whole=False):
    rows = {}
    segments = set()
    for index in range(0, len(ticks), 6):
        batch = agent_previs_review.live_joints(scene, data, str(shot["id"]), ticks[index : index + 6])
        for row in batch["samples"]:
            if row["actor"] != rig.name:
                continue
            if row["frame"] in rows:
                raise ValueError("同一曝光有多条人物来源，已保留原动作")
            joints = dict(row["joints"])
            if whole:
                if row.get("competing_face_actors"):
                    raise ValueError(f"第 {row['frame']} 帧多个角色共用脸部观测，请先按相邻机位核对前景肢体与主体归属")
                anchors = [joints[n] for n in TORSO if n in joints]
                if len(anchors) >= 3:
                    joints["body_center"] = {k: np.mean([a[k] for a in anchors], axis=0).tolist()
                                             for k in ("source_px", "current_px")}
            rows[row["frame"]] = joints
            segments.add(row["segment"])
    if len(segments) != 1:
        raise ValueError("动作时间窗须属于同一条可辨的原片人物轨迹")
    return rows


def _coordinates(rows, frames, name):
    source = np.full((len(frames), 2), np.nan)
    actual = source.copy()
    for i, f in enumerate(frames):
        value = rows.get(f, {}).get(name)
        if value is not None:
            source[i] = value["source_px"]
            actual[i] = value["current_px"]
    return source, actual


def _auto_target(rows, frames, held, height):
    """Rank only training observations. A common translation takes precedence over a limb error."""
    tolerance = max(3., .02 * height)
    common = []
    for f in frames:
        if f in held:
            continue
        row = rows.get(f, {})
        if "body_center" in row:
            delta = np.array([np.subtract(row[n]["source_px"], row[n]["current_px"]) for n in TORSO if n in row])
            center = delta.mean(axis=0)
            common.append(np.linalg.norm(center) > tolerance and
                          np.max(np.linalg.norm(delta-center, axis=1)) < max(tolerance, .35*np.linalg.norm(center)))
    if len(common) >= 3 and np.mean(common) >= .75:
        return "body_center", "body_center"
    candidates = []
    for end, chain in agent_screen_pose.CHAINS.items():
        start, bend, _ = chain
        for name in (end, bend):
            source, current = _coordinates(rows, frames, name)
            valid = np.isfinite(source).all(axis=1) & np.isfinite(current).all(axis=1)
            training = valid & np.array([f not in held for f in frames])
            idx = np.flatnonzero(training)
            if len(idx) < 3 or not valid[[0,-1]].all() or idx[0] > 1 or idx[-1] < len(frames)-2 or np.diff(idx).max() > 4:
                continue
            error = float(np.median(np.linalg.norm(source[training]-current[training], axis=1)))
            if error <= tolerance:
                continue
            reversed_frames = 0
            if name == bend:
                for i in idx:
                    row = rows[frames[i]]
                    if start not in row or end not in row:
                        continue
                    reversed_frames += opposite_bend(row, chain, tolerance)
            candidates.append((reversed_frames >= 2, error, end, name))
    if candidates:
        return max(candidates)[2:]
    return None


def _root_spec(scene, rig, keys, rows, size):
    offsets = []
    for key in keys:
        f = key["frame"]
        scene.frame_set(f)
        projection = agent_screen_pose.Projection(scene, scene.camera)
        _, depth = projection.project(rig.matrix_world @ rig.pose.bones["hips"].head)
        current = np.asarray(rows[f]["body_center"]["current_px"])/size
        delta = projection.unproject(np.asarray(key["body_center"])/size, depth) - projection.unproject(current, depth)
        delta.z = 0.0  # Keep the supporting feet at their original height.
        offsets.append(dict(frame=f, offset=list(delta)))
    return dict(actor=rig.name, first=keys[0]["frame"], last=keys[-1]["frame"], fade=0, root_keys=offsets)


def _metrics(rows, frames, held, joint, height, fps):
    source, current = _coordinates(rows, frames, joint)
    error = current - source
    valid = np.isfinite(error).all(axis=1)
    selected = np.array([f in held for f in frames])
    delta = np.linalg.norm(error, axis=1)
    excursion = reversals(source[:, None], error[:, None], fps, frames)[:, 0]
    threshold = max(1.5, 0.005 * height)
    fast = np.linalg.norm(np.diff(source, axis=0), axis=1) >= max(4.0, 0.02 * height)
    velocity_error = np.linalg.norm(np.diff(error, axis=0), axis=1)

    def median(mask):
        return float(np.median(delta[mask])) if np.any(mask) else None

    fast_pairs = {
        str(frames[i + 1]): round(float(velocity_error[i]), 3)
        for i in np.flatnonzero(fast & np.isfinite(velocity_error))
    }
    return {
        "fit_median_px": median(valid & ~selected),
        "holdout_median_px": median(valid & selected),
        "holdout_errors_px": {
            str(f): float(delta[i]) for i, f in enumerate(frames) if selected[i] and valid[i]
        },
        "measured_frames": [int(frames[i]) for i in np.flatnonzero(valid)],
        "measured_triplets": int(np.isfinite(excursion).sum()),
        "unsupported_reversal_frames": [int(frames[i]) for i in np.flatnonzero(excursion > threshold)],
        "fast_source_velocity_error_px": fast_pairs,
    }


def _keys(rows, frames, held, joint, size, gain):
    source, pose = _coordinates(rows, frames, joint)
    # Exposure selection precedes solving. No source coordinate from the held set enters this system.
    train = np.isfinite(source).all(axis=1) & np.isfinite(pose).all(axis=1)
    train &= np.array([f not in held for f in frames])
    idx = np.flatnonzero(train)
    if len(idx) < 3 or idx[0] > 1 or idx[-1] < len(frames) - 2 or np.diff(idx).max() > 4:
        raise ValueError("原片可信关节不足以约束整个时间窗")
    # Jointly solve the corrections. Smoothing the source trajectory itself would erase fast motion.
    n = len(frames)
    second = np.diff(np.eye(n), n=2, axis=0)
    lhs = np.diag(train.astype(float) + 0.05) + 2.5 * (second.T @ second)
    rhs = np.zeros((n, 2))
    rhs[idx] = source[idx] - pose[idx]
    delta = 0.55 * np.linalg.solve(lhs, rhs)
    limit = 0.035 * size[1]
    length = np.linalg.norm(delta, axis=1)
    delta *= np.minimum(1, limit / np.maximum(length, 1.0e-6))[:, None]
    if not np.isfinite(pose[[0, -1]]).all():
        raise ValueError("时间窗两端缺少可核实的接缝")
    keys = []
    for i in sorted(set(idx) | {0, len(frames) - 1}):
        ramp = min(1.0, i / 2.0, (len(frames) - 1 - i) / 2.0)
        keys.append({"frame": int(frames[i]), joint: (pose[i] + ramp * gain * delta[i]).tolist()})
    return keys


def _curve_certificate(scene, rig, original, first, last, *, guard_sparse=False):
    ad = rig.animation_data
    active = ad.action
    index = list(active.slots).index(ad.action_slot) if ad.action_slot else None
    slot = original.slots[index] if index is not None else None
    old = {(c.data_path, c.array_index): c for c in action_curves(original, slot, require_slot=True)}
    current = {
        (c.data_path, c.array_index): c for c in action_curves(active, ad.action_slot, require_slot=True)
    }
    if set(old) != set(current):
        raise ValueError("原动作未对目标通道完整设键，无法保护窗外编辑")
    outside = list(range(scene.frame_start, first)) + list(range(last + 1, scene.frame_end + 1))
    worst = 0.0
    guarded = 0
    for key, before in old.items():
        after = current[key]
        if guard_sparse:
            # A guard key that splits an old decimated Bézier span may perturb the last float bit
            # at preceding integer exposures. Insert original values only at affected *unkeyed* times.
            # Never overwrite an existing artist-authored knot. Reject on any remaining difference.
            knot_times = [p.co.x for p in before.keyframe_points]
            for _ in range(3):
                drift = [f for f in outside if after.evaluate(f) != before.evaluate(f)]
                if not drift or len(drift) > 12:
                    break
                wrote = False
                for f in drift:
                    if any(abs(t - f) < 0.001 for t in knot_times):
                        continue
                    k = after.keyframe_points.insert(f, before.evaluate(f), options={"FAST"})
                    k.handle_left_type = k.handle_right_type = "FREE"
                    derivative = (before.evaluate(f + 0.01) - before.evaluate(f - 0.01)) / 0.02
                    for h in (k.handle_left, k.handle_right):
                        h.y = k.co.y + derivative * (h.x - k.co.x)
                    guarded += 1
                    wrote = True
                if not wrote:
                    break
                after.update()
        for f in outside:
            worst = max(worst, abs(after.evaluate(f) - before.evaluate(f)))
    return {"frames_checked": len(outside), "max_curve_error": worst, "guarded_sparse_samples": guarded}


class _ContactExposure:
    """Geometry snapshots for one evaluated scene exposure and its current Actions."""

    def __init__(self, context):
        scene = context.scene
        self.scene = scene
        self.exposure = scene.frame_current, scene.frame_subframe
        self.graph = context.evaluated_depsgraph_get()
        visible = set()
        for layer in scene.view_layers:
            if layer.use:
                visible.update(_renderable_objects(layer.layer_collection))
        self.visible = sorted((obj for obj in visible if obj.type == "MESH" and not obj.hide_render),
                              key=lambda obj: obj.name)
        self.face_budget = sum(len(obj.data.polygons) for obj in self.visible)
        self._owners = {}
        self._actions = {}
        self._evaluations = {}
        self._geometry = {}
        self._shapes = {}
        self._bones = {}
        self._overlaps = {}

    def owner(self, obj):
        if obj not in self._owners:
            self._owners[obj] = obj.find_armature()
        return self._owners[obj]

    def _check_actions(self, obj):
        for owner in (obj, self.owner(obj)):
            if owner is None:
                continue
            animation = owner.animation_data
            action = animation.action if animation else None
            token = ((action.as_pointer() if action else 0),
                     (getattr(animation, 'action_slot_handle', 0) if animation else 0))
            if self._actions.setdefault(owner, token) != token:
                raise ValueError("网格缓存不属于当前动作")
    def _record(self, obj, evaluated, mesh):
        mesh.calc_loop_triangles()
        faces = [tuple(triangle.vertices) for triangle in mesh.loop_triangles]
        if not faces:
            return None
        coords = [evaluated.matrix_world @ vertex.co for vertex in mesh.vertices]
        points = np.asarray(coords)
        options = self._geometry.setdefault(obj, [])
        for previous, surface in options:
            if faces == surface[3] and np.array_equal(previous, points):
                return surface
        bounds = np.stack((points.min(axis=0), points.max(axis=0)))
        surface = (BVHTree.FromPolygons(coords, faces, all_triangles=True), coords, bounds, faces)
        options.append((points, surface))
        return surface

    def evaluated_surface(self, obj):
        """The collision finisher's evaluated-data geometry."""
        self._check_actions(obj)
        key = obj, 'evaluated'
        if key not in self._shapes:
            target = self._evaluated(obj)
            self._shapes[key] = self._record(obj, target, target.data)
        return self._shapes[key]

    def _evaluated(self, obj):
        if obj not in self._evaluations:
            self._evaluations[obj] = obj.evaluated_get(self.graph)
        return self._evaluations[obj]

    def contact_surface(self, obj, rig):
        """Keep the contact review's two original mesh layer requests."""
        self._check_actions(obj)
        body = self.owner(obj) == rig
        key = obj, body
        if key not in self._shapes:
            evaluated = self._evaluated(obj)
            mesh = evaluated.to_mesh(preserve_all_data_layers=body, depsgraph=self.graph)
            try:
                self._shapes[key] = self._record(obj, evaluated, mesh)
                if body and self._shapes[key] is not None:
                    self._bones[obj] = self._dominant_bones(obj, rig, mesh, self._shapes[key][3])
            finally:
                evaluated.to_mesh_clear()
        return self._shapes[key], self._bones.get(obj) if body else None

    @staticmethod
    def _dominant_bones(obj, rig, mesh, faces):
        groups = {group.index: group.name for group in obj.vertex_groups}
        names = set(rig.pose.bones.keys())
        # The per-vertex order matters in an equal-weight triangle vote.
        weights = [[(groups[group.group], group.weight) for group in vertex.groups
                    if group.group in groups and groups[group.group] in names]
                   for vertex in mesh.vertices]
        result = []
        for face in faces:
            votes = {}
            for index in face:
                for name, value in weights[index]:
                    votes[name] = votes.get(name, 0.) + value
            result.append(max(votes, key=votes.get) if votes else None)
        return result

    def overlap(self, source, target):
        # Keep the ordered Blender query in case nearly degenerate triangles
        # have orientation-specific floating point effects.
        key = id(source), id(target)
        if key not in self._overlaps:
            self._overlaps[key] = source.overlap(target)
        return self._overlaps[key]


def _contacts(context, rig, *, exposure=None):
    """Intersect actual triangles. Exclude touching faces and normal joint seams."""
    exposure = exposure if exposure is not None else _ContactExposure(context)
    scene = context.scene
    if exposure.scene != scene or exposure.exposure != (scene.frame_current, scene.frame_subframe):
        raise ValueError("网格缓存不属于当前曝光")
    if exposure.face_budget > 350000:
        raise ValueError("当前场景的网格超过时间窗逐面验证上限")
    surfaces, skinned = {}, {}
    for obj in exposure.visible:
        surface, bones = exposure.contact_surface(obj, rig)
        if surface is None:
            continue
        surfaces[obj.name] = surface
        if bones is not None:
            if any(bone is None for bone in bones):
                raise ValueError("角色蒙皮存在无法判定归属的表面")
            skinned[obj.name] = (surface[3], bones)
    if not skinned:
        raise ValueError("缺少可检查穿插的角色蒙皮")
    parent = {bone.name: bone.parent.name if bone.parent else None for bone in rig.pose.bones}

    def normal_seam(a, b):
        return a == b or parent.get(a) == b or parent.get(b) == a

    hits = set()
    for name, (own_faces, own_bones) in skinned.items():
        tree, _, box, _ = surfaces[name]
        for other, (target, _, bounds, _) in surfaces.items():
            if other in skinned and other < name:
                continue
            if ((box[1] < bounds[0]) | (bounds[1] < box[0])).any():
                continue
            for i, j in exposure.overlap(tree, target):
                if name == other and (i >= j or set(own_faces[i]).intersection(own_faces[j])):
                    continue
                if other in skinned and normal_seam(own_bones[i], skinned[other][1][j]):
                    continue
                hits.add((name, i, other, j))
    return hits




def _scan(context, rig, frames):
    hits = {}
    for f in frames:
        context.scene.frame_set(f)
        hits[f] = _contacts(context, rig)
    return hits


def _new_contacts(before, after):
    return {str(f): len(after[f] - before[f]) for f in before if after[f] - before[f]}


def _placements(scene):
    saved = agent_animation.capture_placements(scene)
    for ob in scene.objects:
        if ob.type == "CAMERA":
            saved.extend((ob.data, key, getattr(ob.data, key)) for key in ("clip_start", "clip_end"))
        if ob.type != "MESH":
            continue
        rotation = {"QUATERNION": "rotation_quaternion", "AXIS_ANGLE": "rotation_axis_angle"}.get(
            ob.rotation_mode, "rotation_euler"
        )
        saved.extend(
            (ob, prop, tuple(getattr(ob, prop)))
            for prop in (
                "location",
                rotation,
                "scale",
                "delta_location",
                "delta_rotation_euler",
                "delta_rotation_quaternion",
                "delta_scale",
            )
        )
        saved.extend((ob, prop, getattr(ob, prop)) for prop in ("hide_render", "hide_viewport"))
        if ob.data.shape_keys:
            saved.extend((k, "value", k.value) for k in ob.data.shape_keys.key_blocks)
    return saved


def _signature(rows, hits):
    payload = [rows, {str(f): sorted(v) for f, v in hits.items()}]
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def check_pending(context, saved):
    """The animation transaction calls this before accepting a window preview, including after reopening."""
    item = saved.get("source_window")
    if item is None:
        return
    from .agent_api import _current_result

    scene = context.scene
    _, data = _current_result(scene)
    _, shot = agent_previs_review.shot_for(data, str(item["shot"]))
    rig = scene.objects[saved["actor"]]
    ticks = item["witness_frames"]
    window = item["edit_frames"]
    placements = _placements(scene)
    old, sub, cam = scene.frame_current, scene.frame_subframe, scene.camera
    try:
        now = _measure(scene, data, shot, rig, ticks, whole=item.get("whole", False))
        actual = _scan(context, rig, window)
        old_action = bpy.data.actions.get(saved["original"])
        if (
            old_action is None
            or _curve_certificate(scene, rig, old_action, window[0], window[-1])["max_curve_error"] != 0
            or _signature(now, actual) != item["sha256"]
        ):
            raise ValueError("动作、原片观测或附近表面已变化，请取消并重新复核该窗口")
    finally:
        scene.frame_set(old, subframe=sub)
        scene.camera = cam
        agent_animation.restore_placements(placements)
        context.view_layer.update()


def _request(scene, shot, args):
    first, last = args.get("first"), args.get("last")
    if (
        type(first) != int
        or type(last) != int
        or not int(shot["first"]) < first <= last <= int(shot["end"])
        or not 6 <= last - first + 1 <= 60
    ):
        raise ValueError("请选择同一镜头内连续 6–60 帧")
    frames = list(range(first, last + 1))
    span = last-first
    held = args.get("holdout_frames", [first+span//3, first+2*span//3])
    if shot.get("repeated_exposures"):
        from .agent_default_review import independent_frames
        independent = set(independent_frames(int(shot["first"])+1, int(shot["end"]),
                                             shot["repeated_exposures"])).intersection(frames)
        if "holdout_frames" not in args:
            chosen = []
            for target in held:
                available = independent.difference(chosen, (first, last))
                if available:
                    chosen.append(min(available, key=lambda t: (abs(t-target),t)))
            held = sorted(chosen)
        if isinstance(held, list) and any(type(f) is not int or f not in independent for f in held):
            raise ValueError("留出帧与其他帧共用同一原片曝光，请选择未重复的曝光")
    if (
        not isinstance(held, list)
        or any(type(f) != int or f not in frames for f in held)
        or len(set(held)) != len(held)
        or len(held) < 2
    ):
        raise ValueError("请选择至少两处不同的原片留出曝光")
    mode = args.get("mode", "FIT_SOURCE")
    joint = args.get("joint", "AUTO")
    if mode not in MODES or (joint != "AUTO" and joint not in agent_screen_pose.CHAINS):
        raise ValueError("该修整模式或关节尚不能验证")
    actor = args.get("actor")
    rig = scene.objects.get(actor) if isinstance(actor, str) else None
    if not rig or rig.type != "ARMATURE" or not rig.animation_data or not rig.animation_data.action:
        raise ValueError("请选择有当前动作的预演人物")
    return frames, set(held), mode, joint, rig


def _check(before, after):
    reasons = []
    if before["measured_frames"] != after["measured_frames"] or set(before["holdout_errors_px"]) != set(
        after["holdout_errors_px"]
    ):
        reasons.append("原片关节的可复核范围发生变化")
    if not after["measured_triplets"] or after["measured_triplets"] != before["measured_triplets"]:
        reasons.append("缺少同一曝光的连续时间证据")
    for metric in ("fit_median_px", "holdout_median_px"):
        a, b = before[metric], after[metric]
        if a is None or b is None or b > a - 0.5:
            reasons.append("拟合或留出关节偏差没有改善")
            break
    if any(
        after["holdout_errors_px"][k] > v + 0.25
        for k, v in before["holdout_errors_px"].items()
        if k in after["holdout_errors_px"]
    ):
        reasons.append("个别留出曝光变差")
    old, new = map(set, (before["unsupported_reversal_frames"], after["unsupported_reversal_frames"]))
    if new - old:
        reasons.append("出现新增往返")
    if any(
        after["fast_source_velocity_error_px"].get(k, float("inf")) > v + 0.25
        for k, v in before["fast_source_velocity_error_px"].items()
    ):
        reasons.append("原片快速运动的速度误差增加")
    return reasons


def _managed_route(context, rig, frames, joint):
    """A managed take requires a signed controller segment. Never start a second preview here."""
    from .agent_action_edit import inspect
    first, last = frames[0], frames[-1]
    result = dict(status='requires_native_controls', actor=rig.name, first=first, last=last,
                  next='motion_inspect_action', preview=False, controls={})
    if len(frames) < 7:
        return dict(result, next='motion_actor_pose', reason='动作段修整至少需要 7 个连续可见帧，请先核对相邻曝光。')
    info = inspect(context, dict(actor=rig.name, first=first, last=last))
    if info['locked']:
        return dict(result, next='motion_actor_pose', reason=info['locked'])
    for name, row in info['controls'].items():
        if (joint != 'AUTO' and row['target'] != joint) or row['locked'] or not row['active']:
            continue
        if row.get('protected_times') or (row['mode']=='ROLL' and info['source']['contacts']):
            continue
        result['controls'][name] = dict(target=row['target'], mode=row['mode'], property=row['property'],
                                        unit='local_m' if row['property']=='location' else
                                             'local_y_deg' if row['mode']=='ROLL' else 'local_deg')
    if not result['controls']:
        return dict(result, next='motion_actor_pose', reason='本段没有已确认可用的当前主控，请核对开关、握持、接触或缩小帧段。')
    return dict(result, reason='可编辑动作需按签名修整。先检查同一演员和帧段，再用当前主控预览并复核留出曝光。',
                preview_tool='motion_preview_action_edit', partner_required=bool(info['source']['contacts']))


def preview(context, shot, data, args):
    scene = context.scene
    frames, held, mode, joint, rig = _request(scene, shot, args)
    if scene.get(agent_animation.TRANSACTION) or scene.get('octap_agent_camera_preview'):
        raise ValueError("请先采用或取消已有动作或摄影机预览")
    if len(rig.users_scene) != 1:
        raise ValueError("角色被多个场景共享，请先建立独立演员副本")
    from . import agent_rig, previs_rigify
    if previs_rigify.metarig(rig):
        raise ValueError('请选择已生成并绑定的 Rigify 演员。元骨架仅用于 Generate Rig')
    from .agent_action_edit import managed
    from .agent_default_review import hand_contacts
    if managed(rig) or previs_rigify.generated(rig):
        if 'octap_previs_actor' not in rig or str(rig.get('octap_previs_shot_id'))!=str(shot['id']):
            raise ValueError('请选择本镜头内已绑定的独立演员副本')
        if managed(rig):
            return _managed_route(context,rig,frames,joint)
        holds = hand_contacts(shot, rig, frames[0], frames[-1], start=scene.frame_start)
        return agent_rig.native_edit_route(scene,rig,frames,joint,holds=holds)
    first, last = frames[0], frames[-1]
    old_frame, sub, cam = scene.frame_current, scene.frame_subframe, scene.camera
    placements = _placements(scene)
    edited = set()
    token = None
    try:
        surrounding = list(range(max(first - 2, int(shot["first"]) + 1), min(last + 2, int(shot["end"])) + 1))
        whole = joint == "AUTO"
        rows = _measure(scene, data, shot, rig, surrounding, whole=whole)
        measured = joint
        if whole:
            target = _auto_target(rows, frames, held, data["height"])
            if target is None:
                return dict(status="unchanged", actor=rig.name, reason="没有可由连续原片关节约束的整体或肢体偏差")
            joint, measured = target
        holds = hand_contacts(shot, rig, first, last, start=scene.frame_start)
        if holds and (joint == 'body_center' or any(row['target'] == joint for row in holds)):
            return dict(status='unchanged', actor=rig.name, hand_contacts=holds,
                        reason='该修整会带动已确认的握持或承托手臂，请核对接触时段。')
        before = _metrics(rows, frames, held, measured, data["height"], data["fps"])
        if len(before["holdout_errors_px"]) != len(held) or not before["measured_triplets"]:
            raise ValueError("留出曝光或连续三帧缺少原片可信关节")
        original = rig.animation_data.action
        hits = _scan(context, rig, frames)
        training = [f for f in frames if f not in held]
        steps = []
        for gain in (1.0, 0.5, 0.25, 0.125, 0.0625):
            size = np.array([data["width"], data["height"]])
            keys = _keys(rows, frames, held, measured, size, gain)
            if measured != joint:
                pole = joint.split("_")[0] + ("_elbow" if joint.endswith("_hand") else "_knee")
                for key in keys:
                    key[pole] = key.pop(measured)
            root = joint == "body_center"
            root_spec = _root_spec(scene, rig, keys, rows, size) if root else None
            scene.frame_set(old_frame, subframe=sub)
            agent_animation.restore_placements(placements)
            spec = {
                "actor": rig.name,
                "shot": int(shot["id"]),
                "first": first,
                "last": last,
                "fade": 3,
                "preserve_lower_body": joint.endswith("_hand"),
                "coordinates": "PIXELS",
                "source_size": [data["width"], data["height"]],
                "keys": keys,
            }
            trial = agent_animation.preview(context, root_spec) if root else agent_screen_pose.preview(context, spec)
            token = trial["preview_id"]
            current = _scan(context, rig, training)
            introduced = _new_contacts({f: hits[f] for f in training}, current)
            steps.append({"gain": gain, "training_new_intersections": introduced})
            if not introduced or gain == 0.0625:
                break
            agent_animation.finish(context, False, token)
            token = None
        protected = _curve_certificate(scene, rig, original, first, last, guard_sparse=True)
        changed = _measure(scene, data, shot, rig, surrounding, whole=whole)
        after = _metrics(changed, frames, held, measured, data["height"], data["fps"])
        reasons = _check(before, after)
        other_drift = {}
        for other in sorted({key for row in rows.values() for key in row if key != measured}):
            a = _metrics(rows, frames, held, other, data["height"], data["fps"])
            b = _metrics(changed, frames, held, other, data["height"], data["fps"])
            if a["measured_frames"] != b["measured_frames"]:
                reasons.append("其他原片关节可核范围发生变化")
            if set(b["unsupported_reversal_frames"]) - set(a["unsupported_reversal_frames"]):
                reasons.append("其他原片关节新增往返")
            if any(
                b["fast_source_velocity_error_px"].get(k, float("inf")) > v + 0.25
                for k, v in a["fast_source_velocity_error_px"].items()
            ):
                reasons.append("其他原片关节的快速动作速度误差增加")
            signed = [
                value - a["holdout_errors_px"][f]
                for f, value in b["holdout_errors_px"].items()
                if f in a["holdout_errors_px"]
            ]
            if signed:
                other_drift[other] = max(signed)
                if max(signed) > 0.5:
                    reasons.append("其他原片留出关节退步")
        final_hits = _scan(context, rig, frames)
        collisions = _new_contacts(hits, final_hits)
        boundary_before = _metrics(rows, surrounding, held, measured, data["height"], data["fps"])
        boundary_after = _metrics(changed, surrounding, held, measured, data["height"], data["fps"])
        if set(boundary_after["unsupported_reversal_frames"]) - set(
            boundary_before["unsupported_reversal_frames"]
        ):
            reasons.append("窗边接缝新增了原片以外的往返")
        if protected["max_curve_error"] != 0:
            reasons.append("窗外曲线发生变化")
        if collisions:
            reasons.append("角色出现新增三角面穿插")
        if not root and not trial["checks"]["acceptance"]["can_apply"]:
            reasons.append("基于原片的曲线目标无法稳定到达")
        report = {
            "mode": mode,
            "actor": rig.name,
            "joint": joint,
            "measured_target": measured,
            "first": first,
            "last": last,
            "holdout_frames": sorted(held),
            "before": before,
            "after": after,
            "protected": protected,
            "other_joint_max_holdout_change_px": other_drift,
            "new_intersections": collisions,
            "training_geometry_line_search": steps,
            "boundary_reversals_before": boundary_before["unsupported_reversal_frames"],
            "boundary_reversals_after": boundary_after["unsupported_reversal_frames"],
            "reasons": sorted(set(reasons)),
        }
        if reasons:
            agent_animation.finish(context, False, token)
            token = None
            return dict(status="rejected", restored=True, checks=report)
        saved = json.loads(scene[agent_animation.TRANSACTION])
        if not root:
            chain = agent_screen_pose.CHAINS[joint]
            selected = {rig.pose.bones[n] for n in (chain[:2] if joint == measured else chain[:1])}
            saved["channels"] = [[bone.name, prop, list(value), []] for bone, prop, value in placements
                                 if bone in selected and prop == "rotation_quaternion"]
        edited = {(rig.pose.bones[name], prop) for name, prop, *_ in saved.get("channels", [])}
        saved["source_window"] = {
            "shot": shot["id"],
            "whole": whole,
            "edit_frames": frames,
            "witness_frames": surrounding,
            "sha256": _signature(changed, final_hits),
        }
        saved["placement_frame"] = [old_frame, sub]
        scene[agent_animation.TRANSACTION] = json.dumps(saved, ensure_ascii=False)
        return dict(status="preview", preview_id=token, kind="animation", checks=report)
    except Exception:
        if token and scene.get(agent_animation.TRANSACTION):
            agent_animation.finish(context, False, token)
        raise
    finally:
        scene.frame_set(old_frame, subframe=sub)
        if scene.camera != cam:
            scene.camera = cam
        agent_animation.restore_placements(placements, edited)
        context.view_layer.update()
