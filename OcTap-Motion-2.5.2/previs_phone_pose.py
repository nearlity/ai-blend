"""Fit the visible end of a block forearm to a witnessed telephone gesture."""

from itertools import islice

import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from .agent_screen_pose import Projection


def _unit(values):
    return values / np.maximum(np.linalg.norm(values, axis=-1, keepdims=True), 1.0e-8)


def _project(points, camera, rig, size):
    matrix = np.asarray(camera.view @ rig.matrix_world)
    view = points @ matrix[:3, :3].T + matrix[:3, 3]
    depth = np.maximum(-view[..., 2], camera.near)
    x = (view[..., 0] * camera.unit / depth - camera.left) / camera.span_x
    y = (camera.top - view[..., 1] * camera.unit / depth) / camera.span_y
    return np.stack((x, y), axis=-1) * size


def _end_geometry(verts, faces, axis, wrist_distance):
    """Sample only the part of the forearm mesh which extends into the hand."""
    v = np.asarray(verts, dtype=float)
    along = v @ axis
    distal = v[along >= wrist_distance]
    if len(distal) < 3:
        return None
    cap_length = float(np.mean(along[along >= wrist_distance]))
    samples = list(distal)
    for face in faces:
        poly = v[face]
        for p, q in zip(poly, np.roll(poly, -1, axis=0)):
            a, b = p @ axis, q @ axis
            if (a < wrist_distance) != (b < wrist_distance):
                samples.append(p + (q - p) * ((wrist_distance - a) / (b - a)))
        for fraction in (0.25, 0.50, 0.75):
            for p in poly:
                sample = (1.0 - fraction) * p + fraction * poly.mean(axis=0)
                if sample @ axis >= wrist_distance:
                    samples.append(sample)
    return cap_length, np.unique(np.round(samples, 6), axis=0)


def _candidate_poses(
    camera,
    rig,
    size,
    joints,
    shoulder,
    lengths,
    head_points,
    head_center,
    anatomical_side,
    head_up,
    camera_direction,
    previous,
    previous_tip,
    compact=False,
):
    ear, _, elbow, wrist = joints
    upper, lower, tip_length = lengths
    directions = _unit(head_points - head_center)
    visible = directions @ camera_direction
    side = directions @ anatomical_side
    bottom = -0.52 if compact else -0.72
    candidates = np.flatnonzero(
        (visible > 0.12)
        & (side > 0.30)
        & ((directions @ head_up > bottom) & (directions @ head_up < 0.52))
    )
    if not len(candidates):
        return []
    hp = _project(head_points, camera, rig, size)
    head_width = max(15.0, np.ptp(hp[:, 0]))
    # The actor holds the handset between ear and wrist. Look down the cheek
    # from the observed ear, with an upper-cheek fallback for tighter head fits.
    side_pixel = _project(np.array([head_center + 0.1 * anatomical_side]), camera, rig, size)[0]
    ear_target = ear[:2].copy()
    ear_target[0] = 0.38 * ear[0] + 0.62 * wrist[0]
    ear_target[1] = (
        0.28 * ear_target[1] + 0.72 * side_pixel[1]
        if compact
        else 0.35 * ear_target[1] + 0.34 * side_pixel[1] + 0.31 * wrist[1]
    )
    ear_error = np.linalg.norm(hp[candidates] - ear_target, axis=1) / head_width
    # A frontal silhouette and a visible three-quarter cheek can both be an ear.
    # Take spatially distinct possibilities instead of snapping to a mesh vertex.
    rank = ear_error + 0.10 * (1.0 - side[candidates]) + 0.035 * (1.0 - visible[candidates])
    chosen = []
    for idx in candidates[np.argsort(rank)]:
        if all(directions[idx] @ directions[j] < 0.986 for j in chosen):
            chosen.append(idx)
        if len(chosen) == (10 if compact else 20):
            break
    radius = np.median(np.linalg.norm(head_points - head_center, axis=1))
    offsets = radius * np.array([0.015, 0.12, 0.23, 0.34, 0.45, 0.57])
    normals = directions[chosen]
    tips = (head_points[chosen, None] + normals[:, None] * offsets[None, :, None]).reshape(-1, 3)
    ear_distance = np.repeat(np.linalg.norm(hp[chosen] - ear_target, axis=1), len(offsets))
    if previous_tip is not None:
        normal = _unit(np.asarray(previous_tip) - head_center)
        tangent = _unit(np.cross(normal, head_up))
        nearby = np.array(
            [
                np.asarray(previous_tip) + normal * r + tangent * t
                for r in (-0.007, -0.003, 0.0, 0.003, 0.007)
                for t in (-0.005, 0.0, 0.005)
            ]
        )
        tips = np.vstack((tips, nearby))
        ear_distance = np.append(
            ear_distance, np.linalg.norm(_project(nearby, camera, rig, size) - ear_target, axis=-1)
        )
    direction = tips - shoulder
    distance = np.linalg.norm(direction, axis=1)
    reachable = (distance < upper + tip_length - 1.0e-5) & (
        distance > abs(upper - tip_length) + 1.0e-5
    )
    if not np.any(reachable):
        return []
    tips, direction, distance, ear_distance = (
        v[reachable] for v in (tips, direction, distance, ear_distance)
    )
    axis = direction / distance[:, None]
    # The pole starts down in the camera. The full circle permits a profile arm
    # which bends into depth, even when the measured elbow is cropped.
    down = np.array(
        rig.matrix_world.inverted().to_3x3() @ camera.world.to_3x3() @ Vector((0, -1, 0))
    )
    preferred = previous["arm"] if previous is not None else down
    toward = preferred - axis * (axis @ preferred)[:, None]
    near = np.linalg.norm(toward, axis=1) < 0.02
    if np.any(near):
        toward[near] = np.cross(axis[near], np.array([1.0, 0.0, 0.0]))
    pole = _unit(toward)
    across = np.cross(axis, pole)
    along = (upper**2 - tip_length**2 + distance**2) / (2 * distance)
    ring = np.sqrt(np.maximum(0.0, upper**2 - along**2))
    theta = np.arange(48) * (2 * np.pi / 48)
    elbows = (
        shoulder
        + axis[:, None] * along[:, None, None]
        + ring[:, None, None]
        * (
            pole[:, None] * np.cos(theta)[None, :, None]
            + across[:, None] * np.sin(theta)[None, :, None]
        )
    )
    wrists = elbows + (tips[:, None] - elbows) * (lower / tip_length)
    ep = _project(elbows, camera, rig, size)
    wp = _project(wrists, camera, rig, size)
    cropped = elbow[1] >= 0.95 * size[1]
    measured_elbow = elbow[2] >= (0.5 if cropped else 0.3) and np.all(np.isfinite(elbow))
    if measured_elbow:
        ed = ep - elbow[:2]
        if cropped:
            ed[..., 1] = np.minimum(ep[..., 1] - 0.98 * size[1], 0.0) + 0.22 * np.maximum(
                ep[..., 1] - size[1], 0.0
            )
    else:
        # No elbow inside the crop. Continue the observed ear-to-wrist direction
        # without forcing an artificial detector point at the image edge.
        delta = _unit(wrist[:2] - ear[:2])
        ed = ep - (wrist[:2] + delta * max(0.55 * head_width, np.linalg.norm(wrist[:2] - ear[:2])))
        ed[..., 1] = np.minimum(ed[..., 1], 0.0)
    cost = (
        0.86 * np.linalg.norm(wp - wrist[:2], axis=-1)
        + 1.18 * np.linalg.norm(ed, axis=-1)
        + 0.82 * ear_distance[:, None]
    ) / head_width
    if measured_elbow or cropped:
        source_axis = _unit(wrist[:2] - elbow[:2]) if measured_elbow else _unit(ear[:2] - wrist[:2])
        # The mitten is rigidly part of this forearm. The camera must see the
        # measured forearm direction, not an elbow thrown across the chest.
        cost += 2.3 * np.linalg.norm(_unit(wp - ep) - source_axis, axis=-1)
    if previous is not None:
        # Transport the previous bend with real source motion. These residuals
        # can remain stable while the actor moves in the camera.
        dw = wp - wrist[:2] - previous["wrist_residual"]
        de = ep - elbow[:2] - previous["elbow_residual"]
        cost += (2.3 * np.linalg.norm(dw, axis=-1) + 1.1 * np.linalg.norm(de, axis=-1)) / head_width
        cost += 0.90 * np.linalg.norm(elbows - shoulder - previous["arm"], axis=-1) / upper
    # Several nearby wrist placements can have nearly equal projection but
    # different real mesh clearance. Keep alternatives for the surface check.
    order = np.argsort(cost, axis=None)
    rows, cols = np.unravel_index(order, cost.shape)
    return (
        (float(cost[r, c]), Vector(elbows[r, c]), Vector(wrists[r, c])) for r, c in zip(rows, cols)
    )


def _transform(reference, rotation, origin):
    matrix = rotation.to_matrix().to_4x4() @ reference
    matrix.translation = origin
    return matrix


def refine(scene, camera_obj, rig, shot, side, weights, points, size, shells):
    """Write FK rotations for supported frames. Bone lengths and scales stay native."""
    if not rig.animation_data or not rig.animation_data.action:
        return 0
    if camera_obj is None or camera_obj.data.type != "PERSP":
        return 0
    bones = rig.pose.bones
    upper, lower, hand = (bones.get(side + "_" + key) for key in ("upper_arm", "forearm", "hand"))
    head = bones.get("head")
    if (
        any(b is None for b in (upper, lower, hand, head))
        or not {"head", upper.name, lower.name} <= shells.keys()
    ):
        return 0
    upper_v, upper_f = shells[upper.name]
    lower_v, lower_f = shells[lower.name]
    original_axis = _unit(np.array(lower.bone.matrix_local.inverted() @ hand.bone.head_local))
    tip = _end_geometry(
        lower_v, lower_f, original_axis, (hand.bone.head_local - lower.bone.head_local).length
    )
    if tip is None:
        return 0
    tip_length, cap = tip
    head_v, head_f = shells["head"]
    hv = np.asarray(head_v, dtype=float)
    # The midpoint of bounds is not biased by tessellation at the poles.
    center = (np.min(hv, axis=0) + np.max(hv, axis=0)) * 0.5
    head_tree = BVHTree.FromPolygons(head_v, head_f)
    side_sign = (
        1.0 if upper.bone.head_local.x > (head.bone.matrix_local @ Vector(center)).x else -1.0
    )
    ids = np.array([3, 5, 7, 9]) + (side == "right")
    start = (scene.frame_current, scene.frame_subframe)
    prior = None
    records = []
    try:
        for i in np.flatnonzero(weights > 0.1):
            row = points[i, ids]
            if not np.isfinite(row[[0, 1, 3]]).all() or min(row[[0, 1, 3], 2]) < 0.42:
                prior = None
                continue
            if not np.isfinite(row[2]).all():
                row = row.copy()
                row[2] = [0.0, 0.0, 0.0]
            frame = int(shot["first"]) + int(i) + 1
            scene.frame_set(frame)
            if rig.hide_render:
                prior = None
                continue
            pr = Projection(scene, camera_obj)
            hm = np.asarray(head.matrix)
            verts = hv @ hm[:3, :3].T + hm[:3, 3]
            hc = center @ hm[:3, :3].T + hm[:3, 3]
            orientation = (head.matrix @ head.bone.matrix_local.inverted()).to_3x3()
            side_axis = _unit(np.array(orientation @ Vector((side_sign, 0, 0))))
            head_up = _unit(np.array(orientation @ Vector((0, 0, 1))))
            front = _unit(np.array(rig.matrix_world.inverted() @ pr.world.translation) - hc)
            shoulder = upper.head.copy()
            a = lower.head - shoulder
            b = hand.head - lower.head
            prior_tip = head.matrix @ prior["tip"] if prior is not None else None
            args = (
                pr,
                rig,
                size,
                row,
                np.asarray(shoulder),
                (a.length, b.length, tip_length),
                verts,
                hc,
                side_axis,
                head_up,
                front,
                prior,
                prior_tip,
            )

            def candidates():
                yield from islice(_candidate_poses(*args), 1200)
                if best is None:
                    yield from islice(_candidate_poses(*args, compact=True), 450)

            inv = head.matrix.inverted()
            upper_ref, lower_ref = (
                (upper.matrix.copy(), lower.matrix.copy()) if prior is None else prior["matrices"]
            )
            a_ref = a if prior is None else Vector(prior["arm"])
            b_ref = b if prior is None else prior["lower_axis"]
            eye = inv @ rig.matrix_world.inverted() @ pr.world.translation
            blockers = [head_tree]
            for name in ("upper_chest", "chest"):
                if name in shells:
                    vs, fs = shells[name]
                    m = inv @ bones[name].matrix
                    blockers.append(BVHTree.FromPolygons([m @ v for v in vs], fs))
            best = None
            # Score projected joints first, then test actual triangles in head
            # space. Only the distal mitten counts as evidence of cheek contact.
            for fit, elbow, wrist in candidates():
                if best is not None and fit > best[0]:
                    break
                r1 = a_ref.rotation_difference(elbow - shoulder)
                r2 = b_ref.rotation_difference(wrist - elbow)
                solved_lower = _transform(lower_ref, r2, elbow)
                m2 = inv @ solved_lower
                poly = [m2 @ v for v in lower_v]
                lower_tree = BVHTree.FromPolygons(poly, lower_f)
                if any(tree.overlap(lower_tree) for tree in blockers):
                    continue
                solved_upper = _transform(upper_ref, r1, shoulder)
                m1 = inv @ solved_upper
                upper_tree = BVHTree.FromPolygons([m1 @ v for v in upper_v], upper_f)
                if head_tree.overlap(upper_tree):
                    continue
                mat = np.asarray(m2)
                samples = cap @ mat[:3, :3].T + mat[:3, 3]
                gap = min(head_tree.find_nearest(Vector(p))[3] for p in samples)
                if not 0.0015 <= gap <= 0.014:
                    continue
                visible = 0
                probes = samples[:: max(1, len(samples) // 12)]
                for p in probes:
                    ray = Vector(p) - eye
                    if not any(
                        tree.ray_cast(eye, ray.normalized(), ray.length - 0.002)[0] is not None
                        for tree in (*blockers, upper_tree)
                    ):
                        visible += 1
                coverage = visible / len(probes)
                if coverage < 0.48:
                    continue
                penalty = fit + 30.0 * abs(gap - 0.006) + 0.14 * (1.0 - coverage)
                if best is None or penalty < best[0]:
                    best = (penalty, elbow, wrist, solved_upper, solved_lower)
            if best is None:
                continue
            _, elbow, wrist, solved_upper, solved_lower = best
            ep, wp = _project(np.array([elbow, wrist]), pr, rig, size)
            prior = (
                {
                    "arm": np.asarray(elbow - shoulder),
                    "lower_axis": wrist - elbow,
                    "tip": inv @ (elbow + (wrist - elbow) * (tip_length / b.length)),
                    "matrices": (solved_upper, solved_lower),
                    "wrist_residual": wp - row[3, :2],
                    "elbow_residual": ep - row[2, :2],
                }
                if weights[i] > 0.7
                else None
            )
            blend = float(weights[i])
            # Blend only at evidence boundaries; preserve scales in both modes.
            m1 = upper.matrix.lerp(solved_upper, blend)
            m2 = lower.matrix.lerp(solved_lower, blend)
            m2.translation = m1 @ (upper.matrix.inverted() @ lower.head)
            # PoseBone.matrix uses the evaluated parent, so set the parent's
            # rotation before converting the forearm's desired armature matrix.
            upper.matrix = m1
            lower.matrix_basis = lower.bone.convert_local_to_pose(
                m2,
                lower.bone.matrix_local,
                parent_matrix=m1,
                parent_matrix_local=upper.bone.matrix_local,
                invert=True,
            )
            records.append(
                (frame, upper.rotation_quaternion.copy(), lower.rotation_quaternion.copy())
            )
        _write_rotation_samples(rig, upper, lower, records)
        if records:
            _repair_pickup(scene, camera_obj, rig, shot, side, weights, points, size, shells)
    finally:
        scene.frame_set(start[0], subframe=start[1])
    return len(records)


def _write_rotation_samples(rig, upper, lower, records):
    # The previous contact bake can hold a collision correction at 0.5.
    # Keep its timestamp but refit the subframe with the new adjacent poses.
    from .compat import action_curves

    anim = rig.animation_data
    subframes = {}
    paths = {upper.path_from_id("rotation_quaternion"), lower.path_from_id("rotation_quaternion")}
    for curve in action_curves(anim.action, anim.action_slot):
        if curve.data_path not in paths:
            continue
        for key in curve.keyframe_points:
            time = key.co.x
            if time != int(time):
                subframes.setdefault(int(time), set()).add(time)
    previous = [None, None]
    last_frame = None
    for frame, *rotations in records:
        for k, (bone, q) in enumerate(zip((upper, lower), rotations)):
            if previous[k] is not None:
                q.make_compatible(previous[k])
            if last_frame == frame - 1:
                for time in subframes.get(last_frame, ()):
                    bone.rotation_quaternion = previous[k].slerp(q, time - last_frame)
                    bone.keyframe_insert(
                        data_path="rotation_quaternion", frame=time, group=bone.name
                    )
            bone.rotation_quaternion = q
            bone.keyframe_insert(data_path="rotation_quaternion", frame=frame, group=bone.name)
            previous[k] = q
        last_frame = frame


def _pickup_ranges(weights, fps):
    """Only a witnessed rise into sustained contact can contain a pickup."""
    for onset in np.flatnonzero((weights[:-1] <= 0.10) & (weights[1:] > 0.10)) + 1:
        limit = min(len(weights), onset + max(4, int(np.ceil(0.30 * fps))))
        stable = next((i for i in range(onset, limit) if weights[i] >= 0.90), None)
        if stable is None or np.any(np.diff(weights[onset : stable + 1]) < 0):
            continue
        hold = max(2, round(0.10 * fps))
        if stable + hold > len(weights) or np.min(weights[stable : stable + hold]) < 0.90:
            continue
        margin = max(1, round(0.07 * fps))
        yield max(0, onset - margin), min(len(weights) - 1, stable + margin)


def _pickup_sample(scene, camera, rig, bones, shells, distal, head_tree, time, size):
    """Sample the moving real surfaces and their position in the original camera."""
    frame = int(time)
    scene.frame_set(frame, subframe=time - frame)
    if rig.hide_render or rig.hide_viewport:
        return None
    upper, fore, head = bones
    inv = head.matrix.inverted()
    tw = inv @ fore.matrix

    def surface(name, matrix):
        verts, faces = shells[name]
        return BVHTree.FromPolygons([matrix @ p for p in verts], faces)

    arm = surface(fore.name, tw)
    body = [
        surface(name, inv @ rig.pose.bones[name].matrix)
        for name in ("upper_chest", "chest")
        if name in shells
    ]
    collision = (
        bool(arm.overlap(head_tree))
        or any(arm.overlap(t) for t in body)
        or bool(surface(upper.name, inv @ upper.matrix).overlap(head_tree))
    )
    tip = sum((fore.matrix @ p for p in distal), Vector()) / len(distal)
    projection = Projection(scene, camera)
    try:
        xy = projection.project(rig.matrix_world @ tip)[0]
        head_xy = projection.project(rig.matrix_world @ head.head)[0]
    except ValueError:
        return None
    if not np.all((0 <= xy) & (xy <= 1)):
        return None
    eye = inv @ rig.matrix_world.inverted() @ projection.world.translation
    blockers = (head_tree, *body)
    visible = False
    for p in distal:
        ray = tw @ p - eye
        if not any(
            tree.ray_cast(eye, ray.normalized(), ray.length - 0.002)[0] is not None
            for tree in blockers
        ):
            visible = True
            break
    gap = min(head_tree.find_nearest(tw @ p)[3] for p in distal)
    return collision, (xy - head_xy) * size, visible, gap


def _pickup_key_changes(rig, bones, first, last, rotations):
    """Prepare reversible value edits for a dense, existing quaternion interval."""
    from .compat import action_curves

    action = rig.animation_data.action
    curves = {
        (c.data_path, c.array_index): c
        for c in action_curves(action, rig.animation_data.action_slot)
    }
    changes = []
    for index, bone in enumerate(bones):
        start, end = rotations[0][index], rotations[1][index]
        # Changing the sign of an untouched boundary key would affect the next interval.
        if start.dot(end) <= 0:
            return []
        path = bone.path_from_id("rotation_quaternion")
        for component in range(4):
            curve = curves.get((path, component))
            if curve is None:
                return []
            keyed = set()
            for key in curve.keyframe_points:
                time = key.co.x
                if abs(time - round(time)) < 1.0e-4:
                    time = float(round(time))
                if first <= time <= last:
                    keyed.add(time)
                if first < time < last:
                    t = (time - first) / (last - first)
                    q = start.slerp(end, t * t * (3 - 2 * t))
                    changes.append(
                        (key, key.co.y, key.handle_left.y, key.handle_right.y, q[component])
                    )
            if not set(range(first, last + 1)).issubset(keyed):
                return []
    return changes


def _try_pickup(scene, rig, bones, first, last, old, sample):
    # Use the character's own poses, actual cheek position, and camera motion.
    # A nearly stationary or invisible endpoint cannot attest a raised hand.
    if not old[first * 8][2] or not old[last * 8][2]:
        return False
    path = np.array([old[i][1] for i in range(first * 8, last * 8 + 1)])
    if old[last * 8][3] >= old[first * 8][3] - 0.005:
        return False
    rotations = []
    for f in (first, last):
        scene.frame_set(f)
        rotations.append([b.rotation_quaternion.copy() for b in bones])
    changes = _pickup_key_changes(rig, bones, first, last, rotations)
    if not changes:
        return False
    accept = False
    action = rig.animation_data.action
    try:
        for key, old, left, right, value in changes:
            key.co.y = value
            key.handle_left.y = left + value - old
            key.handle_right.y = right + value - old
        action.update_tag()
        checked = [sample(i / 8) for i in range(first * 8, last * 8 + 1)]
        if any(value is None or value[0] or not value[2] for value in checked):
            return False
        trial = np.array([value[1] for value in checked])
        travel = path[-1] - path[0]
        length = np.linalg.norm(travel)
        if length < 1 or max(np.linalg.norm(trial[[0, -1]] - path[[0, -1]], axis=1)) > 0.03:
            return False
        advance = (trial - path[0]) @ (travel / length)
        speeds = np.linalg.norm(np.diff(trial, axis=0), axis=1)
        old_speeds = np.linalg.norm(np.diff(path, axis=0), axis=1)
        accept = (
            advance.min() >= -0.10 * length
            and advance.max() <= 1.10 * length
            and -np.minimum(np.diff(advance), 0.0).sum() < 0.20 * length
            and speeds.max() < max(1.2 * old_speeds.max(), 2.6 * length / len(speeds))
        )
        return accept
    finally:
        if not accept:
            for key, old_y, left_y, right_y, _ in changes:
                key.co.y = old_y
                key.handle_left.y = left_y
                key.handle_right.y = right_y
            rig.animation_data.action.update_tag()


def _repair_pickup(scene, camera, rig, shot, side, weights, points, size, shells):
    """Clear a short collision run bounded by visible, contact-free poses."""
    ranges = list(_pickup_ranges(weights, scene.render.fps / scene.render.fps_base))
    if not ranges or not ("upper_chest" in shells or "chest" in shells):
        return 0
    b = rig.pose.bones
    upper, fore, hand, head = (
        b[side + "_upper_arm"],
        b[side + "_forearm"],
        b[side + "_hand"],
        b["head"],
    )
    axis = (fore.bone.matrix_local.inverted() @ hand.bone.head_local).normalized()
    wrist = (hand.bone.head_local - fore.bone.head_local).length
    distal = [v for v in shells[fore.name][0] if v.dot(axis) >= wrist]
    if not distal:
        return 0
    head_tree = BVHTree.FromPolygons(*shells[head.name])

    def sample(f):
        return _pickup_sample(
            scene, camera, rig, (upper, fore, head), shells, distal, head_tree, f, size
        )

    offset = int(shot["first"]) + 1
    changed = 0
    for lo, hi in ranges:
        # The source hand must move towards the observed ear on this same side.
        idx = int(side == "right")
        pairs = points[lo : hi + 1, [3 + idx, 9 + idx]]
        if not np.isfinite(pairs).all() or np.min(pairs[:, :, 2]) <= 0.42:
            continue
        distance = np.linalg.norm(pairs[:, 0, :2] - pairs[:, 1, :2], axis=1)
        if distance[-1] >= 0.90 * distance[0]:
            continue
        lo, hi = lo + offset, hi + offset
        observed = {i: sample(i / 8) for i in range(lo * 8, hi * 8 + 1)}
        if any(v is None for v in observed.values()):
            continue
        bad = [i for i, v in observed.items() if v[0]]
        if not bad or bad[-1] - bad[0] + 1 != len(bad):
            continue
        # Use the smallest safe bracket first. One more clear neighbour on either
        # side allows the ease curve to follow the original raising trajectory.
        a = (bad[0] - 1) // 8
        bframe = bad[-1] // 8 + 1
        for first, last in ((a, bframe), (a - 1, bframe), (a, bframe + 1), (a - 1, bframe + 1)):
            if first < lo or last > hi or last - first < 2:
                continue
            if _try_pickup(scene, rig, (upper, fore), first, last, observed, sample):
                changed += last - first - 1
                break
    return changed
