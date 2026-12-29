"""Resolve rigid reference sleeves around an already measured writing grip."""
import math

import numpy as np


def _twist(bone, inherited, own):
    """Limb rest orientations differ. Undo the parent's twist in this bone's basis."""
    from mathutils import Quaternion
    bind = bone.parent.bone.matrix_local.to_quaternion().rotation_difference(
        bone.bone.matrix_local.to_quaternion())
    left = bind.inverted() @ Quaternion((0, 1, 0), -math.radians(inherited)) @ bind
    return left, Quaternion((0, 1, 0), math.radians(own))


def _updates(rig, frames, side, upper, fore):
    """A constant orthogonal transform of all four channels preserves their interpolant."""
    from mathutils import Quaternion
    from .previs_prop_posture import _curves
    changes = []
    for name, inherited, own in [('upper_arm', 0, upper), ('forearm', upper, fore), ('hand', fore, 0)]:
        if not inherited and not own:
            continue
        bone = rig.pose.bones[side+'_'+name]
        curves = _curves(rig, bone)
        if (bone.rotation_mode != 'QUATERNION' or bone.constraints or len(curves) != 4
                or len({len(c.keyframe_points) for c in curves}) != 1 or not curves[0].keyframe_points
                or any(c.modifiers or c.mute or c.lock for c in curves)):
            return None
        left, right = _twist(bone, inherited, own)
        values = []
        for row in zip(*(c.keyframe_points for c in curves)):
            if len({k.co.x for k in row}) != 1 or any(k.interpolation != 'LINEAR' for k in row):
                return None
            if frames[0] <= row[0].co.x <= frames[-1]:
                q = left @ Quaternion([k.co.y for k in row]) @ right
                values.extend((k.co, v) for k, v in zip(row, q))
        if not values or values[0][0].x != frames[0] or values[-1][0].x != frames[-1]:
            return None
        changes.append((curves, values))
    return changes


def _block(verts, faces):
    from mathutils.bvhtree import BVHTree
    return BVHTree.FromPolygons(verts.tolist(), faces, all_triangles=True)


def _surface(mesh, graph, cache):
    from .previs_contact_shells import _components
    src = mesh.evaluated_get(graph)
    data = src.data
    if not cache:
        groups = {g.index: g.name for g in mesh.vertex_groups}
        for indices, faces, closed in _components([tuple(x.vertices) for x in data.loop_triangles]):
            weights = {groups.get(g.group) for i in indices for g in data.vertices[i].groups if g.weight > 0.}
            if not closed or not weights:
                return None
            if weights <= {'hips', 'chest', 'upper_chest', 'spine'}:
                name = 'body'
            elif len(weights) == 1 and None not in weights:
                name = next(iter(weights))
            else:
                return None
            if name in cache or 'arm' in name and len(indices) != 8:
                return None
            cache[name] = (indices, faces)
    vertices = np.empty(len(data.vertices)*3, np.float32)
    data.vertices.foreach_get('co', vertices)
    transform = np.asarray(src.matrix_world)
    points = vertices.reshape(-1, 3) @ transform[:3, :3].T + transform[:3, 3]
    return {name: (points[indices], faces) for name, (indices, faces) in cache.items()}


def _sleeve(rig, name, parts):
    bone = rig.pose.bones[name]
    bind = np.asarray(rig.matrix_world @ bone.matrix)
    origin, axes = bind[:3, 3], bind[:3, :3]
    vertices, faces = parts[name]
    local = (vertices-origin) @ axes
    radius = float(np.max(np.linalg.norm(local[:, [0, 2]], axis=1)))
    return origin, axes, local, faces, radius


def _turned(state, angle):
    from mathutils import Quaternion
    origin, axes, points, faces, _ = state
    turn = np.asarray(Quaternion((0, 1, 0), math.radians(angle)).to_matrix())
    verts = points @ (axes @ turn).T + origin
    return _block(verts, faces), verts


def _socket_clear(arm, vertices, state, body):
    """Intersect each sleeve triangle beyond the measured shoulder cap."""
    from .previs_finish_collision import _distal_polygon
    from mathutils.bvhtree import BVHTree
    origin, axes, _, faces, radius = state
    overlaps = arm.overlap(body)
    if not overlaps:
        return False
    for face in {pair[0] for pair in overlaps}:
        tri = vertices[list(faces[face])]
        distance = (tri-origin) @ axes[:, 1] - radius
        polygon = _distal_polygon(tri, distance)
        if len(polygon) >= 3 and BVHTree.FromPolygons(
                polygon, [list(range(len(polygon)))]).overlap(body):
            return False
    return True


def _gripped(tree, tip, axis, length):
    entry = tree.ray_cast(tip, axis, length)[3]
    exit_dist = tree.ray_cast(tip+axis*length, -axis, length)[3]
    return (entry is not None and exit_dist is not None and entry >= .003
            and exit_dist >= .018 and length-entry-exit_dist >= .015)


def _choose(rows, paper, length):
    """One roll over the entire shot. No frame-by-frame branch changes."""
    # Keep an already clear take and reject any missing shoulder attachment.
    conflict = False
    for body, up, fore, _, _, tip, axis in rows:
        a, v = _turned(up, 0)
        b, _ = _turned(fore, 0)
        if not a.overlap(body):
            return None
        conflict |= bool(b.overlap(body)) or not _socket_clear(a, v, up, body)
    if not conflict:
        return None
    # Keep the bending plane close to the rig's forward axis. Reduce the
    # roll of each sleeve independently, then verify the elbow still joins.
    upper = lower = None
    for angle in (0, *(sign*n for n in range(5, 46, 5) for sign in (1, -1))):
        if upper is None and all(abs(flex-angle) <= 35. for _, _, _, _, flex, *_ in rows):
            for body, up, _, _, _, *_ in rows:
                tree, verts = _turned(up, angle)
                if verts[:, 2].min() <= paper or not _socket_clear(tree, verts, up, body):
                    break
            else:
                upper = angle
        if lower is None:
            for body, _, fore, _, _, tip, axis in rows:
                tree, verts = _turned(fore, angle)
                if (tree.overlap(body) or verts[:, 2].min() <= paper
                        or tip is not None and not _gripped(tree, tip, axis, length)):
                    break
            else:
                lower = angle
        if upper is not None and lower is not None:
            break
    if upper is None or lower is None or not (upper or lower):
        return None
    for _, up, fore, peers, *_ in rows:
        a, v = _turned(up, upper)
        b, w = _turned(fore, lower)
        if not a.overlap(b):
            return None
        for points, faces in peers:
            for arm, verts in ((a, v), (b, w)):
                if ((points.max(0) >= verts.min(0)).all() and (verts.max(0) >= points.min(0)).all()
                        and arm.overlap(_block(points, faces))):
                    return None
    return upper, lower


def clear_sleeves(scene, rig, frames, hand, pencil, paper, length):
    """Called on the newly generated writing take, after fitting both arms."""
    import bpy
    from mathutils import Vector
    if (not frames or hand not in ('left', 'right') or not pencil or pencil.get('octap_dialogue_part') != 'pencil'
            or pencil.get('octap_previs_shot_id') != rig.get('octap_previs_shot_id')
            or rig.get('octap_block_preset') != 'REFERENCE' or rig.get('octap_custom_character')
            or rig.parent or rig.constraints or not rig.animation_data or not rig.animation_data.action
            or rig.animation_data.action.get('octap_curve_version') or rig.animation_data.nla_tracks
            or not np.allclose(rig.matrix_world.to_scale(), 1.) or bpy.context.scene != scene
            or any(o != rig and o.animation_data and o.animation_data.action == rig.animation_data.action
                   for o in bpy.data.objects)):
        return {}
    meshes = [o for o in rig.children if o.type == 'MESH' and o.find_armature() == rig]
    if len(meshes) != 1:
        return {}
    sides = ('left', 'right')
    names = {s+'_'+part for s in sides for part in ('upper_arm', 'forearm')}
    cache, samples = {}, {s: [] for s in sides}
    if any(not rig.pose.bones.get(s+'_'+part) for s in sides for part in ('upper_arm', 'forearm', 'hand')):
        return {}
    for frame in frames:
        scene.frame_set(frame)
        tip = pencil.matrix_world.translation.copy()
        axis = pencil.matrix_world.to_quaternion() @ Vector((0, 0, 1))
        parts = _surface(meshes[0], bpy.context.evaluated_depsgraph_get(), cache)
        if not parts or not (names | {'body'}) <= parts.keys():
            return {}
        body = _block(*parts['body'])
        for side in sides:
            a, b = (side+'_'+part for part in ('upper_arm', 'forearm'))
            upper, fore = _sleeve(rig, a, parts), _sleeve(rig, b, parts)
            local = upper[1].T @ fore[1][:, 1]
            flex = math.degrees(math.atan2(local[0], local[2]))
            peers = [v for k, v in parts.items() if k not in (a, b, 'body')]
            if side == hand and not _gripped(_turned(fore, 0)[0], tip, axis, length):
                return {}
            samples[side].append((body, upper, fore, peers, flex, tip if side == hand else None, axis))
    result, changes = {}, []
    for side in sides:
        angles = _choose(samples[side], paper, length)
        if angles:
            updates = _updates(rig, frames, side, *angles)
            if updates:
                changes.extend(updates)
                result[side] = angles
    if len(result) == 2:
        # Each proposal was checked against the original opposite sleeve.
        # Also check the two proposed poses against each other.
        for left, right in zip(samples['left'], samples['right']):
            one = [_turned(s, a)[0] for s, a in zip(left[1:3], result['left'])]
            two = [_turned(s, a)[0] for s, a in zip(right[1:3], result['right'])]
            if any(a.overlap(b) for a in one for b in two):
                return {}
    for curves, edits in changes:
        for point, value in edits:
            point.y = value
        for curve in curves:
            curve.update()
    if changes:
        rig.update_tag(refresh={'OBJECT'})
    return result
