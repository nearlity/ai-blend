"""Fit a source-confirmed partial entrance behind the actual generated foreground mesh."""

import numpy as np


def _depth(scene, camera, rig, frame, width, height):
    import bpy
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree

    scene.frame_set(frame)
    children = [o for o in rig.children if o.type == "MESH" and o.find_armature() == rig]
    if not children:
        return
    group = [rig, *children]
    visibility = [obj.hide_viewport for obj in group]
    try:
        for obj in group:
            obj.hide_viewport = False
        bpy.context.view_layer.update()
        graph = bpy.context.evaluated_depsgraph_get()
        vertices = []
        triangles = []
        for child in children:
            ob = child.evaluated_get(graph)
            mesh = ob.data
            mesh.calc_loop_triangles()
            offset = len(vertices)
            vertices.extend([tuple(ob.matrix_world @ v.co) for v in mesh.vertices])
            triangles.extend([tuple(offset + j for j in t.vertices) for t in mesh.loop_triangles])
        if not triangles:
            return
        target = BVHTree.FromPolygons(vertices, triangles, all_triangles=True)
        for obj in group:
            obj.hide_viewport = True
        bpy.context.view_layer.update()
        graph = bpy.context.evaluated_depsgraph_get()
        view = camera.data.view_frame(scene=scene)
        x0, x1 = min(v.x for v in view), max(v.x for v in view)
        y0, y1 = min(v.y for v in view), max(v.y for v in view)
        z = view[0].z
        M = camera.matrix_world.normalized()
        origin = M.translation
        fx = -width * z / (x1 - x0)
        fy = -height * z / (y1 - y0)
        cx = -width * x0 / (x1 - x0)
        cy = height * y1 / (y1 - y0)
        target_z = np.full((height, width), np.inf, np.float32)
        other_z = target_z.copy()
        rival = np.zeros((height, width), bool)
        us = np.asarray(vertices)
        inv = np.asarray(M.inverted())
        cam = us @ inv[:3, :3].T + inv[:3, 3]
        valid = cam[:, 2] < -0.04
        if not valid.any():
            return
        projection_x = cx - fx * cam[valid, 0] / cam[valid, 2]
        left = max(0, int(np.floor(projection_x.min())) - 1)
        right = min(width - 1, int(np.ceil(projection_x.max())) + 1)
        rot = M.to_3x3()
        arms = {o.name: o.find_armature() for o in scene.objects if o.type == "MESH"}
        for y in range(height):
            for x in range(width):
                v = Vector(
                    (x0 + (x + 0.5) * (x1 - x0) / width, y1 - (y + 0.5) * (y1 - y0) / height, z)
                ).normalized()
                ray = rot @ v
                if left <= x <= right:
                    pt, _, _, dist = target.ray_cast(origin, ray)
                    if pt is not None:
                        target_z[y, x] = dist * (-v.z)
                start = origin
                for _ in range(8):
                    hit, pt, n, face, obj, _ = scene.ray_cast(graph, start, ray)
                    if not hit:
                        break
                    if not obj.hide_render and obj.type == "MESH":
                        other_z[y, x] = (pt - origin).length * (-v.z)
                        arm = arms.get(obj.name)
                        rival[y, x] = arm is not None and arm != rig
                        break
                    start = pt + ray * 0.0003
        return target_z, other_z, rival, np.asarray(M), [fx, fy, cx, cy]
    finally:
        for obj, hidden in zip(group, visibility):
            obj.hide_viewport = hidden
        bpy.context.view_layer.update()


def _bands(mask, rows):
    result = []
    for y in rows:
        xs = np.flatnonzero(mask[y])
        runs = np.split(xs, np.flatnonzero(np.diff(xs) > 2) + 1)
        a = max(runs, key=len)
        result.append([a[0], a[-1]] if len(a) >= 2 else None)
    return result


def _edge_cost(candidate, reference, width):
    cost = 0.0
    for a, b in zip(candidate, reference):
        if a is None and b is None:
            continue
        if a is None or b is None:
            q = a if b is None else b
            cost += min(0.22 * width, 2.0 + 1.1 * (q[1] - q[0]))
            continue
        cost += 0.68 * abs(a[0] - b[0]) + 0.37 * abs(a[1] - b[1]) + 0.3 * abs((a[1] - a[0]) - (b[1] - b[0]))
    return cost / len(reference)


def _entry(layers, record, width, height):
    old = record["previous"]
    first = record["first"]
    ys = np.clip(np.rint(np.asarray(record["rows"]) * height).astype(int), 0, height - 1)
    samples = {t: np.asarray(b) * width for t, b in record["samples"]}
    keys = sorted(samples)
    z, other, _, _, _ = layers[old]
    old_area = np.count_nonzero(z < other - 0.012)
    if old_area < 0.012 * width * height:
        return
    old_edges = samples[min(keys, key=lambda t: abs(t - old))]
    old_span = max(1.0, np.mean(np.diff(old_edges, axis=1)))
    yy, xx = np.indices((height, width), dtype=np.float32)
    choices = []
    for t in range(first, old):
        z, other, rival, M, (fx, fy, cx, cy) = layers[t]
        on = np.isfinite(z)
        if not on.any():
            return
        z0 = float(np.median(z[on]))
        forward = -M[:3, 2].copy()
        across = M[:3, 0].copy()
        forward[2] = 0.0
        across[2] = 0.0
        forward /= max(1e-6, np.linalg.norm(forward))
        across /= max(1e-6, np.linalg.norm(across))
        ref = np.asarray(
            [[np.interp(t, keys, [samples[k][j, i] for k in keys]) for i in range(2)] for j in range(len(ys))]
        )
        area = old_area * np.mean(np.diff(ref, axis=1)) / old_span
        options = []
        # Test ground-plane movement and optical depth. An entrant may never remove a
        # pre-existing passenger's visible pixels merely to fit their own silhouette.
        for dz in (0.0, 0.22, 0.50, 0.85, 1.2, 1.6, 2.1):
            for dx in range(-round(0.11 * width), round(0.15 * width) + 1):
                shift = across * (dx * z0 / fx) + forward * dz
                ax, ay, az = M[:3, :3].T @ shift
                ratio = z0 / (z0 - az)
                sx = np.rint(cx + (xx - cx - fx * ax / (z0 - az)) / ratio).astype(int)
                sy = np.rint(cy + (yy - cy + fy * ay / (z0 - az)) / ratio).astype(int)
                valid = (sx >= 0) & (sx < width) & (sy >= 0) & (sy < height)
                shifted = z[np.clip(sy, 0, height - 1), np.clip(sx, 0, width - 1)] - az
                shown = valid & (shifted < other - 0.012)
                if np.any(shown & rival):
                    continue
                total = int(shown.sum())
                score = _edge_cost(_bands(shown, ys), ref, width)
                expected = np.mean(np.diff(ref, axis=1)) * height
                score += (
                    0.11 * max(0, total - expected * 1.65) / (1 + height)
                    + 0.05 * abs(dx)
                    + 0.65 * dz
                    + 1.65 * abs(total - area) / height
                )
                options.append((score, shift, total))
        if not options:
            return
        choices.append(sorted(options, key=lambda a: a[0])[:45])
    cost = np.asarray([o[0] for o in choices[0]])
    links = []
    for prev, nxt in zip(choices, choices[1:]):
        a, b = np.array([q[1] for q in prev]), np.array([q[1] for q in nxt])
        area = np.array([q[2] for q in nxt])[None, :] - np.array([q[2] for q in prev])[:, None]
        step = (
            cost[:, None]
            + 2.5 * np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)
            + 0.9 * abs(area) / height
            + 2 * np.maximum(0.0, -area) / height
        )
        back = step.argmin(axis=0)
        links.append(back)
        cost = step[back, np.arange(len(nxt))] + np.array([q[0] for q in nxt])
    j = int(np.argmin(cost + 2.5 * np.linalg.norm(np.array([o[1] for o in choices[-1]]), axis=1)))
    selected = [j]
    for link in reversed(links):
        j = int(link[j])
        selected.append(j)
    return {first + i: opts[idx][1] for i, (opts, idx) in enumerate(zip(choices, reversed(selected)))}


def _gap(layers, record, width, height):
    first = record["first"]
    old = record["previous"]
    known = {int(t): np.asarray(pts) for t, pts in record["evidence"]}
    estimates = {}
    position = {}
    for t in range(first, old):
        z, other, rival, M, (fx, _, _, _) = layers[t]
        band = np.isfinite(z[round(0.12 * height) : round(0.49 * height)])
        xs = np.where(band)[1]
        if not len(xs):
            return
        target = np.interp(t, [first - 1, old], record["centers"]) * width
        estimate = target - np.median(xs)
        radius = round(record["width"] * width * 0.15)
        points = known.get(t)
        scores = []
        for dx in range(round(estimate) - radius - 1, round(estimate) + radius + 2):
            shifted = np.full_like(z, np.inf)
            if dx == 0:
                shifted = z
            elif 0 < dx < width:
                shifted[:, dx:] = z[:, :-dx]
            elif -width < dx < 0:
                shifted[:, :dx] = z[:, -dx:]
            mask = shifted < other - 0.015
            if np.any(mask & rival):
                continue
            overlap = 0.0
            if points is not None:
                x = np.clip((points[:, 0] * width).astype(int), 0, width - 1)
                y = np.clip((points[:, 1] * height).astype(int), 0, height - 1)
                overlap = float(mask[y, x].mean())
            scores.append((0.5 * abs(dx - estimate) - 7 * overlap, dx))
        if not scores:
            return
        if points is not None or t == first:
            estimates[t] = min(scores)[1]
        z0 = float(np.median(z[np.isfinite(z)]))
        across = M[:3, 0].copy()
        across[2] = 0.0
        across /= max(1e-6, np.linalg.norm(across))
        position[t] = across * z0 / fx
    if len(estimates) < 3:
        return
    keys = sorted(estimates)
    return {t: position[t] * np.interp(t, [*keys, old], [*[estimates[k] for k in keys], 0.0]) for t in position}


def fit(scene, camera, rig, shot, actor, size):
    from .compat import action_curves
    from mathutils import Vector

    record = actor.get("source_exposed_entry") or actor.get("source_crossing_gap")
    if not record or rig.get("octap_custom_character") or rig.get("octap_block_preset") != "REFERENCE":
        return
    if rig.get("octap_src_crossing_fit") or not rig.animation_data or not rig.animation_data.action:
        return
    curves = list(action_curves(rig.animation_data.action, rig.animation_data.action_slot))
    if any(c.data_path == "delta_location" for c in curves) or np.linalg.norm(rig.delta_location) > 0.000001:
        return
    targets = [rig, *[child for child in rig.children if child.type == "MESH" and child.find_armature() == rig]]
    if any(len(obj.users_scene) != 1 or obj.users_scene[0] != scene for obj in targets):
        return
    if rig.parent and not rig.parent.get("octap_travel_actor"):
        return
    # A user can link an existing action slot into a separate body. Mutating the
    # actor's visibility keys would then edit both objects, even across scenes.
    import bpy

    owners = {
        (obj.animation_data.action, obj.animation_data.action_slot)
        for obj in targets
        if obj.animation_data and obj.animation_data.action
    }
    if any(
        obj not in targets
        and obj.animation_data
        and (obj.animation_data.action, obj.animation_data.action_slot) in owners
        for obj in bpy.data.objects
    ):
        return
    first, old = int(record["first"]), int(record["previous"])
    if not 0 <= first < old < shot["end"] - shot["first"]:
        return
    start = shot["first"] + 1
    owner = scene.frame_current
    width = 240
    height = round(width * size[1] / size[0])
    layers = {}
    try:
        for t in range(first, old + 1):
            layer = _depth(scene, camera, rig, start + t, width, height)
            if layer is None:
                return
            layers[t] = layer
        placements = (_entry if actor.get("source_exposed_entry") else _gap)(layers, record, width, height)
        if not placements:
            return
        objects = [rig, *[c for c in rig.children if c.type == "MESH" and c.find_armature() == rig]]
        edits = []
        for obj in objects:
            animation = obj.animation_data
            if animation is None or not animation.action:
                return
            for curve in action_curves(animation.action, animation.action_slot):
                if curve.data_path not in ("hide_render", "hide_viewport"):
                    continue
                for key in curve.keyframe_points:
                    if round(key.co.x) == start + old and key.co.y < 0.5:
                        edits.append((curve, key, start + first))
                    elif round(key.co.x) == start + old - 1 and key.co.y >= 0.5:
                        edits.append((curve, key, start + first - 1))
        if not edits:
            return
        for curve, key, value in edits:
            key.co.x = value
        for curve in set(row[0] for row in edits):
            curve.update()
        for t in range(first - 1, old + 1):
            scene.frame_set(start + t)
            v = Vector(placements.get(t, (0.0, 0.0, 0.0)))
            if rig.parent:
                v = (rig.parent.matrix_world @ rig.matrix_parent_inverse).to_3x3().inverted() @ v
            rig.delta_location = v
            rig.keyframe_insert("delta_location", frame=start + t, group="原片人物交汇")
        for curve in action_curves(rig.animation_data.action, rig.animation_data.action_slot):
            if curve.data_path == "delta_location":
                for key in curve.keyframe_points:
                    key.interpolation = "LINEAR"
        rig["octap_src_crossing_fit"] = [first, old]
        return dict(start=first, formerly_started=old, frames=len(placements))
    finally:
        scene.frame_set(owner)
