"""Register a generated reference head to separately observed near/far faces using the actual Blender camera."""

from pathlib import Path
import numpy as np


def _metrics(camera, scene, graph, mesh, head_vertices, center, width, height):
    body = mesh.evaluated_get(graph)
    positions = np.zeros(len(body.data.vertices) * 3, "f4")
    body.data.vertices.foreach_get("co", positions)
    points = positions.reshape(-1, 3)[head_vertices]
    view = np.array(camera.matrix_world.inverted())
    projection = np.array(
        camera.calc_matrix_camera(
            graph, x=width, y=height, scale_x=scene.render.pixel_aspect_x, scale_y=scene.render.pixel_aspect_y
        )
    )
    local = np.c_[points, np.ones(len(points))] @ np.array(body.matrix_world).T @ view.T
    projected = local @ projection.T
    if projected[:, 3].min() <= 0.02:
        return None
    scale = np.array([width, -height]) * 0.5
    half = np.array([width, height]) * 0.5
    visible = projected[:, :2] / projected[:, 3:4] * scale + half
    midpoint = (visible.min(0) + visible.max(0)) * 0.5
    center_view = np.append(center, 1) @ view.T
    point = center_view @ projection.T
    if point[3] <= 0.02:
        return None
    return midpoint, float(np.ptp(visible[:, 0])), point[:2] / point[3] * scale + half, -center_view[2]


def _point(camera, scene, x, y, depth, width, height):
    from mathutils import Vector

    frame = camera.data.view_frame(scene=scene)
    uv = np.array([(p.x / -p.z, p.y / -p.z) for p in frame])
    lower, upper = uv.min(0), uv.max(0)
    u = lower[0] + x / width * (upper[0] - lower[0])
    v = upper[1] - y / height * (upper[1] - lower[1])
    return camera.matrix_world.normalized() @ Vector((u * depth, v * depth, -depth))


def _cropped_crown_weights(shot, actor, targets, spans, size, fps):
    """Bound an unmeasurable crown using the same person's independently registered face."""
    from . import previs_closeup, previs_source_joints
    from .previs_close_face_scale import _without_other_faces

    frames = np.arange(len(targets))
    observed = previs_closeup.observations(shot, actor, frames, fps)
    weights = np.zeros(len(frames))
    if observed is None:
        return weights
    boxes, raw = observed
    joints = previs_source_joints.observations(shot, actor, size, fps)[:, 1:5]
    # The face center must be outside competing boxes and both kinds of
    # landmark must retain independent evidence of ownership.
    ears = raw[:, 3:5, :2]
    ear_width = np.abs(ears[:, 0, 0] - ears[:, 1, 0])
    size_px = targets[:, 2]
    verified = (np.isfinite(targets).all(1) & np.isfinite(spans)
                & (boxes[:, 1] < .025 * size[1]) & (raw[:, 1:5, 2].min(1) >= .60)
                & (joints[:, :2, 2].max(1) >= .60) & (joints[:, 2:, 2].max(1) >= .60)
                & (ear_width > .75 * size_px) & (ear_width < size_px)
                & (np.linalg.norm(ears.mean(1) - targets[:, :2], axis=1) < .25 * size_px))
    known = joints[:, :, 2] >= .60
    displacement = np.linalg.norm(joints[:, :, :2] - raw[:, 1:5, :2], axis=2)
    verified &= np.all(~known | (displacement < .06 * size_px[:, None]), axis=1)
    verified = _without_other_faces(shot, actor, frames, fps, targets[:, :2], size_px, verified)
    # One discontinuous diagnostic spike or a duplicated source exposure is not
    # consecutive evidence. A short transition may use only verified neighbors.
    repeats = np.isin(frames, shot.get('repeated_exposures', ()))
    anchors = np.flatnonzero(verified & ~repeats)
    ramp = max(2, round(.30 * fps))
    for band in np.split(anchors, np.flatnonzero(np.diff(anchors) > 1) + 1):
        narrow = np.flatnonzero(spans[band] < ear_width[band])
        for run in np.split(narrow, np.flatnonzero(np.diff(narrow) > 1) + 1):
            if len(run) < max(3, round(.10 * fps)):
                continue
            # Fade back before the same person's last measured location.
            position = np.arange(len(band))
            margin = np.minimum(position, len(band) - 1 - position)
            distance = np.maximum(0, np.maximum(run[0] - position, position - run[-1]))
            fade = np.clip(np.minimum(margin, ramp - distance) / ramp, 0, 1)
            weights[band] = np.maximum(weights[band], (spans[band] < size_px[band]) * fade)
    return weights


def apply(scene, camera, rig, shot, actor, size):
    import bpy
    from mathutils import Vector
    from . import previs_paired_heads

    pair = shot.get("paired_head_framing")
    if (
        camera.data.type != "PERSP"
        or rig.parent
        or rig.constraints
        or rig.get("octap_custom_character")
        or any(
            shot.get(k) for k in ("near_seats", "cabin_partition", "pavement_support")
        )
        or (pair and actor["id"] in previs_paired_heads.members(pair, shot["actors"]))
        or any(
            actor.get(k)
            for k in (
                "interaction_heads",
                "schematic",
                "support",
                "deck_contact",
                "foreground_pass",
                "occluded_faces",
            )
        )
        or (actor.get("presence") or {}).get("occluded_exchange")
    ):
        return
    file = Path(actor["layered_face_reference"])
    if not file.is_file():
        return
    try:
        with np.load(file, allow_pickle=False) as doc:
            targets = doc["reference"]
            overlap = bool(doc.get("measured_overlap", False))
    except (OSError, KeyError, ValueError):
        return
    if targets.shape != (shot["end"] - shot["first"], 3):
        return
    head = rig.pose.bones.get("head")
    hips = rig.pose.bones.get("hips")
    mesh = next((o for o in rig.children if o.type == "MESH" and o.vertex_groups.get("head")), None)
    if not mesh or not head or not hips or not rig.animation_data or not rig.animation_data.action:
        return
    group = mesh.vertex_groups["head"].index
    vertices = [
        v.index for v in mesh.data.vertices if any(g.group == group and g.weight > 0.5 for g in v.groups)
    ]
    if len(vertices) < 4:
        return
    first = shot["first"] + 1
    w, h = size
    old = (scene.frame_current, scene.frame_subframe)
    ct = Vector(rig["octap_previs_head_center"])
    rows = []
    spans = np.full(len(targets), np.nan)
    try:
        for i in np.flatnonzero(np.isfinite(targets).all(1) & (targets[:, 2] > 2)):
            frame = first + int(i)
            scene.frame_set(frame)
            if rig.hide_render:
                continue
            graph = bpy.context.evaluated_depsgraph_get()
            center = rig.matrix_world @ head.matrix @ head.bone.matrix_local.inverted() @ ct
            measured = _metrics(camera, scene, graph, mesh, vertices, center, w, h)
            if measured is None:
                continue
            mid, span, point, depth = measured
            spans[i] = span
            goal = targets[i]
            ratio = span / max(1.0, goal[2])
            wrong = np.linalg.norm(mid - goal[:2]) / goal[2] > 0.44 or not 0.74 < ratio < 1.35
            ratio = np.clip(ratio, 0.30 if overlap else 0.55, 2.30)
            goal_xy = goal[:2] + (point - mid) / ratio
            world = _point(camera, scene, *goal_xy, depth * ratio, w, h) - _point(
                camera, scene, *point, depth, w, h
            )
            delta = hips.bone.matrix_local.to_3x3().inverted() @ rig.matrix_world.to_3x3().inverted() @ world
            size_xy = mid + (point - mid) / ratio
            size_world = _point(camera, scene, *size_xy, depth * ratio, w, h) - _point(
                camera, scene, *point, depth, w, h
            )
            size_delta = hips.bone.matrix_local.to_3x3().inverted() @ rig.matrix_world.to_3x3().inverted() @ size_world
            rows.append((frame, wrong, hips.location.copy(), delta, size_delta))
        if len(rows) < 7:
            return
        weights = None
        if sum(row[1] for row in rows) < (3 if overlap else 0.48 * len(rows)):
            if overlap or not rig.get("octap_closeup_face_samples"):
                return
            weights = _cropped_crown_weights(shot, actor, targets, spans, size, scene.render.fps / scene.render.fps_base)
            if not np.any(weights):
                return
            # Compact generated curves can contain only two endpoint keys.
            # Keep the original location on both sides of each local change.
            selected = weights > 0
            borders = np.flatnonzero(~selected & (np.r_[False, selected[:-1]] | np.r_[selected[1:], False]))
            originals = {}
            for border in borders:
                frame = first + int(border)
                scene.frame_set(frame)
                originals[frame] = hips.location.copy()
            for frame, location in originals.items():
                hips.location = location
                hips.keyframe_insert("location", frame=frame, group=hips.name)
        by_frame = {row[0]: row for row in rows}
        frames = np.array(sorted(by_frame))
        groups = np.split(frames, np.flatnonzero(np.diff(frames) > 1) + 1)
        applied = 0
        for group in groups:
            if len(group) < 3:
                continue
            for j, item in enumerate(group):
                f = int(item)
                _, _, location, delta, size_delta = by_frame[f]
                enter = 1.0 if group[0] <= first + 1 else min(1.0, (j + 1) / 4)
                leave = 1.0 if group[-1] >= shot["end"] - 1 else min(1.0, (len(group) - j) / 4)
                weight = min(enter, leave) if weights is None else weights[f - first]
                if weight == 0:
                    continue
                hips.location = location + (delta if weights is None else size_delta) * weight
                hips.keyframe_insert("location", frame=f, group=hips.name)
                applied += 1
        if applied:
            rig["octap_visible_layer_face_samples"] = applied
    finally:
        scene.frame_set(old[0], subframe=old[1])
        bpy.context.view_layer.update()
