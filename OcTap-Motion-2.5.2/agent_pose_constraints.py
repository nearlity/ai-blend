"""Pose samples, lower-body protection and mesh-based hand clearance for FK previews."""

from math import atan2

import bpy
import numpy as np
from mathutils import Matrix, Vector

from .base_bodies import NAMES

LEG_NAMES = tuple(
    n
    for n in NAMES
    if n == "hips" or n.split("_")[-1] in {"thigh", "shin", "foot", "toe"}
)
SIDES = ("left", "right")
TRUNK = {"hips", "spine", "chest", "upper_chest"}


def find_actions(context, query, limit):
    from . import library_actions, library_index

    if (
        not isinstance(query, str)
        or not 1 <= len(query.strip()) <= 100
        or type(limit) != int
        or not 1 <= limit <= 50
    ):
        raise ValueError("请提供动作名称及 1–50 条结果数量")
    root = library_actions.root(context)
    items = []
    queries = [query.strip()]
    if any(s in query for s in ("跪", "单膝")):
        queries.append("kneel")
    for term in queries:
        rows = library_index.page(root, query=term, page_size=100, sort="NAME")["items"]
        for row in rows:
            if (
                row.get("asset_kind") == "character"
                or not row.get("available")
                and not row.get("canonical_recoverable")
            ):
                continue
            if any(i["asset_id"] == row["id"] for i in items):
                continue
            items.append(
                {
                    "asset_id": row["id"],
                    "title": row["title"],
                    "samples": row.get("frame_count"),
                    "fps": row.get("fps"),
                    "category": row.get("category", ""),
                }
            )
    # Literal standalone names are more useful than matching a substring in a longer title.
    items.sort(
        key=lambda i: (
            i["title"].casefold().strip()
            not in {"kneel", "kneeling", *(s.casefold() for s in queries)},
            i["title"].casefold(),
        )
    )
    return {"actions": items[:limit]}


def _one_pose(context, rig, source):
    from . import asset_library, library_actions, motion_asset_blender

    if not isinstance(source, dict) or set(source) - {"asset_id", "sample", "region"}:
        raise ValueError("动作库姿势参数无效")
    identity, index = source.get("asset_id"), source.get("sample")
    if (
        not isinstance(identity, str)
        or not 1 <= len(identity) <= 120
        or type(index) != int
        or index < 1
    ):
        raise ValueError("请先搜索动作库并选择资产 ID 和从 1 开始的采样帧")
    if source.get("region", "LOWER_BODY") not in {"LOWER_BODY", "FULL_BODY"}:
        raise ValueError("姿势区域须为 LOWER_BODY 或 FULL_BODY")
    record = asset_library.get_asset(
        identity, root=library_actions.root(context), verify=True
    )
    if (
        not record
        or record.get("asset_kind") == "character"
        or not (record.get("available") or record.get("canonical_recoverable"))
    ):
        raise ValueError("动作库资产缺失或校验失败")
    meta, arrays = library_actions._canonical(record, context)
    if index > len(arrays["timestamps_s"]):
        raise ValueError("所选采样帧超出动作范围")
    sampled = {
        k: v if k.startswith("reference_") else v[index - 1 : index]
        for k, v in arrays.items()
    }
    sampled["timestamps_s"] = np.zeros(1, dtype=np.float64)
    timing = dict(meta["timing"], sampling="single", fps_num=None, fps_den=None)
    metadata = dict(meta, timing=timing)
    canonical = motion_asset_blender.apply_asset(
        context,
        rig,
        metadata,
        sampled,
        root_policy="RECENTER",
        settings={"foot_lock": False, "foot_ik": False},
    )
    return canonical, record["title"]


def _bound_meshes(context, rig):
    return [
        o
        for o in context.scene.objects
        if o.type == "MESH"
        and any(m.type == "ARMATURE" and m.object == rig for m in o.modifiers)
    ]


class Geometry:
    """Gather evaluated skin vertices attached to the torso, hands and supporting legs."""

    def __init__(self, context, rig):
        self.context, self.rig = context, rig
        self.groups = []
        for mesh in _bound_meshes(context, rig):
            indices = {k: [] for k in ("trunk", "support", *SIDES)}
            groups = {g.index: g.name for g in mesh.vertex_groups}
            to_local = rig.matrix_world.inverted() @ mesh.matrix_world
            for vertex in mesh.data.vertices:
                if not vertex.groups:
                    continue
                largest = max(vertex.groups, key=lambda item: item.weight)
                name = groups.get(largest.group)
                if largest.weight < 0.2 or not name:
                    continue
                if name in TRUNK:
                    indices["trunk"].append(vertex.index)
                if name in LEG_NAMES and name != "hips":
                    indices["support"].append(vertex.index)
                side = name.split("_")[0]
                if side not in SIDES:
                    continue
                if name in (side + "_palm", side + "_hand"):
                    indices[side].append(vertex.index)
                elif name == side + "_forearm":
                    # The reference block uses one rigid forearm/hand mesh.
                    elbow, wrist = [
                        rig.data.bones[side + n].head_local
                        for n in ("_forearm", "_hand")
                    ]
                    axis = wrist - elbow
                    if (to_local @ vertex.co - elbow).dot(
                        axis
                    ) > 0.78 * axis.length_squared:
                        indices[side].append(vertex.index)
            self.groups.append(
                (mesh, {k: np.array(v, dtype=int) for k, v in indices.items()})
            )

    def points(self, *names):
        rig = self.rig
        values = {k: [] for k in names}
        graph = self.context.evaluated_depsgraph_get()
        for mesh, groups in self.groups:
            if not any(len(groups[k]) for k in names):
                continue
            obj = mesh.evaluated_get(graph)
            coords = np.empty(len(obj.data.vertices) * 3, np.float32)
            obj.data.vertices.foreach_get("co", coords)
            coords = coords.reshape(-1, 3)
            mat = np.asarray(obj.matrix_world)
            if len(coords) != len(mesh.data.vertices):
                raise ValueError("当前蒙皮的拓扑会变化，无法验证接触")
            for k in names:
                ids = groups[k]
                if len(ids):
                    values[k].append(coords[ids] @ mat[:3, :3].T + mat[:3, 3])
        for side in set(names) & set(SIDES):
            joints = [
                rig.matrix_world @ rig.pose.bones[side + "_hand"].head,
                rig.matrix_world @ rig.pose.bones[side + "_palm"].head,
            ]
            values[side].append(np.array(joints))
        if any(not values[k] for k in names):
            raise ValueError("缺少可验证的人体蒙皮分组")
        return {k: np.concatenate(v) for k, v in values.items()}


def _world(rig, name):
    return rig.matrix_world @ rig.pose.bones[name].matrix


def _heading(rig):
    delta = (
        _world(rig, "left_thigh").translation - _world(rig, "right_thigh").translation
    )
    return atan2(delta.y, delta.x)


def _set_world(context, rig, name, matrix):
    bone = rig.pose.bones[name]
    bone.matrix = rig.matrix_world.inverted() @ matrix
    context.view_layer.update()


def _basis(rig):
    hips = np.array(_world(rig, "hips").translation)
    up = np.array(_world(rig, "neck").translation) - hips
    side = np.array(
        _world(rig, "left_upper_arm").translation
        - _world(rig, "right_upper_arm").translation
    )
    up /= max(1e-9, np.linalg.norm(up))
    side -= up * side.dot(up)
    side /= max(1e-9, np.linalg.norm(side))
    return np.stack([side, np.cross(up, side), up], axis=1)


def _hand_bounds(g, side, basis):
    points = g.points("trunk", side)
    body = points["trunk"] @ basis
    hand = points[side] @ basis
    return body.min(0), body.max(0), hand.min(0), hand.max(0)


def _clear_hand(context, rig, geometry, side):
    basis = _basis(rig)
    low, high, handlo, handhi = _hand_bounds(geometry, side, basis)
    if np.any((handlo >= high) | (handhi <= low)):
        return 0.0
    center = (handlo + handhi) * 0.5
    radius = (handhi - handlo) * 0.5
    name = side + "_upper_arm"
    matrix = _world(rig, name)
    shoulder = np.array(matrix.translation) @ basis
    delta = center - shoulder
    length = np.linalg.norm(delta)
    if length < 0.001:
        raise ValueError("手部贴近肩轴，请先调整肘部")
    direction = delta / length
    choices = []
    # Try the smallest shoulder swing that separates the real hand vertices.
    for axis in range(3):
        axial = np.eye(3)[axis]
        other = direction - direction[axis] * axial
        if np.linalg.norm(other) < 1e-6:
            continue
        other /= np.linalg.norm(other)
        for sign in (-1.0, 1.0):
            for margin in (0.008, 0.025, 0.055):
                limit = high[axis] if sign > 0 else -low[axis]
                goal = (limit + radius[axis] + margin - sign * shoulder[axis]) / length
                if goal > 1 or goal <= sign * direction[axis]:
                    continue
                component = sign * max(-1.0, goal)
                target = component * axial + np.sqrt(max(0.0, 1 - component**2)) * other
                rotation = Vector(basis @ direction).rotation_difference(
                    Vector(basis @ target)
                )
                choices.append((rotation.angle, rotation))
    for angle, rotation in sorted(choices, key=lambda p: p[0]):
        result = rotation.to_matrix().to_4x4() @ matrix
        result.translation = matrix.translation
        _set_world(context, rig, name, result)
        _, _, lo, hi = _hand_bounds(geometry, side, basis)
        if np.any((lo >= high) | (hi <= low)):
            return float(angle)
    _set_world(context, rig, name, matrix)
    raise ValueError("当前手肘姿势无法保证手与躯干分开；请调整肘部再预览")


def _leg_positions(rig):
    return np.array([list(_world(rig, name).translation) for name in LEG_NAMES])


def _options(rig, spec, first, last):
    lower = spec.get("lower_body", {})
    if not isinstance(lower, dict) or set(lower) - {"mode", "reference_frame"}:
        raise ValueError("下半身保护参数无效")
    mode = lower.get("mode")
    if lower and mode not in {"PRESERVE", "HOLD"}:
        raise ValueError("下半身保护须为 PRESERVE 或 HOLD")
    ref = lower.get("reference_frame", first)
    if (
        type(ref) != int
        or not first <= ref <= last
        or mode == "PRESERVE"
        and "reference_frame" in lower
    ):
        raise ValueError("固定姿态参考帧无效")
    source = spec.get("library_pose")
    if mode == "PRESERVE" and source is not None:
        raise ValueError("保留原有腿部动作不能同时替换为动作库下半身姿势")
    hands = spec.get("hand_clearance", False)
    if type(hands) is not bool:
        raise ValueError("手部避让参数须为布尔值")
    if (lower or source) and (
        spec.get("root_keys")
        or any(b.get("name") in LEG_NAMES for b in spec.get("bones", []))
    ):
        raise ValueError("腿部与根控制已保护，请移除冲突的下半身或位移修整")
    if (lower or hands or source is not None) and any(
        n not in rig.pose.bones for n in NAMES
    ):
        raise ValueError("人体骨架缺少脚、手或身体通道，无法验证指定保护")
    return mode, ref, source, hands


class Constraints:
    def __init__(self, context, rig, spec, first, last):
        self.context, self.rig = context, rig
        self.first, self.last = first, last
        self.mode, self.ref, self.source, self.hands = _options(rig, spec, first, last)
        self.active = bool(self.mode or self.source is not None or self.hands)
        self.protected = {}
        self.pose_names = set()
        self.geometry = (
            Geometry(context, rig) if self.source is not None or self.hands else None
        )
        self.report = {}
        self.sample = None
        if self.mode:
            self.report["lower_body"] = self.mode
        if self.mode == "HOLD" or self.source is not None:
            self.pose_names.update(LEG_NAMES)
        if self.source is not None:
            if not isinstance(self.source, dict):
                raise ValueError("动作库姿势须为对象")
            if self.source.get("region") == "FULL_BODY":
                if spec.get("bones") or spec.get("smooth"):
                    raise ValueError("请先应用全身库姿势，再对具体骨骼修整")
                self.pose_names.update(NAMES)
        self.names = set(self.pose_names)
        if self.hands:
            self.names.update(side + "_upper_arm" for side in SIDES)
        if self.source is not None:
            self.names.update(("neck", "head"))
        if any(rig.pose.bones[n].rotation_mode != "QUATERNION" for n in self.names):
            raise ValueError("保护和姿势采样仅支持四元数 FK 人物")

    def remember(self, frame):
        if self.mode == "PRESERVE":
            self.protected[frame] = _leg_positions(self.rig)

    def anchor(self):
        if not self.pose_names:
            return
        from . import motion

        ctx, rig = self.context, self.rig
        ctx.scene.frame_set(self.ref)
        original = _world(rig, "hips").copy()
        yaw = _heading(rig)
        saved = motion.capture_animation(rig)
        action = None
        try:
            if self.source is not None:
                self.floor = float(
                    self.geometry.points("support")["support"][:, 2].min()
                )
                action, title = _one_pose(ctx, rig, self.source)
                rig.animation_data.action = action
                rig.animation_data.action_slot = action.slots[0]
                ctx.scene.frame_set(1)
                model = _world(rig, "hips").copy()
                turn = Matrix.Rotation(yaw - _heading(rig), 4, "Z")
                matrix = turn @ model
                matrix.translation = original.translation
                self.report["library_pose"] = dict(title=title, **self.source)
            else:
                matrix = original
            self.sample = (
                matrix,
                {
                    n: (
                        rig.pose.bones[n].location.copy(),
                        rig.pose.bones[n].rotation_quaternion.copy(),
                    )
                    for n in self.pose_names
                    if n != "hips"
                },
            )
        finally:
            motion.restore_animation(rig, saved)
            if action:
                bpy.data.actions.remove(action)
            ctx.scene.frame_set(self.ref)

    def apply(self):
        if not self.active:
            return {}
        ctx, rig = self.context, self.rig
        scene = ctx.scene
        bones = rig.pose.bones
        loc_names = (
            self.pose_names
            if self.mode == "HOLD" and self.source is None
            else {"hips"} & self.pose_names
        )
        if self.source is not None:
            loc_names = loc_names | {"neck", "head"}
        # Edited poses must not extrapolate into adjacent unedited frames on sparse Actions.
        frames = range(self.first, self.last + 1)
        neighbors = [
            f
            for f in (self.first - 1, self.last + 1)
            if scene.frame_start <= f <= scene.frame_end
        ]
        baseline = {}
        for f in (*neighbors, *frames) if self.names else ():
            scene.frame_set(f)
            baseline[f] = {
                n: (bones[n].location.copy(), bones[n].rotation_quaternion.copy())
                for n in self.names
            }
        for f in neighbors:
            for n in self.names:
                bone = bones[n]
                bone.rotation_quaternion = baseline[f][n][1]
                bone.keyframe_insert("rotation_quaternion", frame=f, group=n)
                if n in loc_names:
                    bone.location = baseline[f][n][0]
                    bone.keyframe_insert("location", frame=f, group=n)
        moved = 0
        head_fixed = 0
        head_error = 0.0
        max_drift = 0.0
        anchor_legs = None
        previous = {}
        for f in frames:
            scene.frame_set(f)
            for n, (loc, rot) in baseline.get(f, {}).items():
                bones[n].rotation_quaternion = rot
                if n in loc_names:
                    bones[n].location = loc
            if self.sample:
                matrix, rotations = self.sample
                for n, (loc, rot) in rotations.items():
                    bones[n].rotation_quaternion = rot
                    if n in loc_names:
                        bones[n].location = loc
                _set_world(ctx, rig, "hips", matrix)
                if self.source and f == self.first:
                    # The temporary retarget Action may also animate an upstream root control.
                    # Match support height on the actual candidate with its original controls.
                    delta = (
                        self.floor
                        - self.geometry.points("support")["support"][:, 2].min()
                    )
                    pos = matrix.translation.copy()
                    pos.z += float(delta)
                    matrix.translation = pos
                    _set_world(ctx, rig, "hips", matrix)
                    self.report["support_height_m"] = (
                        self.floor * scene.unit_settings.scale_length
                    )
            elif self.names:
                ctx.view_layer.update()
            if self.source is not None:
                # Generated FK actors turn their neck and head about their attached pivots.
                # A copied local translation here would slide the skin away from its body.
                for n in ("neck", "head"):
                    bone = bones[n]
                    if bone.location.length > 0.00001:
                        bone.location = (0.0, 0.0, 0.0)
                        head_fixed += 1
                ctx.view_layer.update()
                for n in ("neck", "head"):
                    bone = bones[n]
                    expected = (
                        rig.matrix_world
                        @ bone.parent.matrix
                        @ bone.parent.bone.matrix_local.inverted()
                        @ bone.bone.head_local
                    )
                    actual = rig.matrix_world @ bone.head
                    head_error = max(head_error, (actual - expected).length)
            if self.hands:
                for side in SIDES:
                    moved += bool(_clear_hand(ctx, rig, self.geometry, side))
            for n in self.names:
                bone = bones[n]
                q = bone.rotation_quaternion
                if n in previous and q.dot(previous[n]) < 0:
                    q.negate()
                previous[n] = q.copy()
                bone.keyframe_insert("rotation_quaternion", frame=f, group=n)
                if n in loc_names:
                    bone.keyframe_insert("location", frame=f, group=n)
            if self.mode or self.source is not None:
                legs = _leg_positions(rig)
                if anchor_legs is None:
                    anchor_legs = legs.copy()
                target = self.protected[f] if self.mode == "PRESERVE" else anchor_legs
                max_drift = max(
                    max_drift, float(np.linalg.norm(legs - target, axis=1).max())
                )
        if max_drift > 0.0003:
            raise ValueError("下半身世界位置校验未通过，已取消本次修整")
        if self.mode or self.source is not None:
            self.report["max_leg_drift_m"] = (
                max_drift * scene.unit_settings.scale_length
            )
        if self.source is not None:
            if head_error > 0.0003:
                raise ValueError("头颈连接校验未通过，已取消本次姿势预览")
            self.report.update(
                head_attachment_error_m=head_error * scene.unit_settings.scale_length,
                repaired_head_channels=head_fixed,
            )
        if self.hands:
            self.report.update(
                hand_frame_checks=2 * len(frames), corrected_hand_frames=moved
            )
        return self.report
