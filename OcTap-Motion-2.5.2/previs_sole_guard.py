"""Keep visible standing feet above the shot floor after the final pose fit."""
import numpy as np

from .previs_block_motion import align
from .previs_floor_contact import general_support, observed_points
from .previs_limb_ground import solve_chain


def _extended_legs(obs, width, height):
    """Find extended support legs in the measured source image, per side."""
    shoulder, hip, knee, ankle = [obs[:, i:i+2] for i in (5, 11, 13, 15)]
    valid = np.logical_and.reduce([observed_points(p, width, height, margin=0.)
                                   for p in (shoulder, hip, knee, ankle)])
    thigh = knee[..., :2] - hip[..., :2]
    shin = ankle[..., :2] - knee[..., :2]
    lengths = np.linalg.norm(thigh, axis=-1) * np.linalg.norm(shin, axis=-1)
    torso = np.linalg.norm(hip[..., :2] - shoulder[..., :2], axis=-1)
    return (valid & (torso > max(5., .015 * height))
            & (thigh[..., 1] > .25 * torso) & (shin[..., 1] > .25 * torso)
            & (ankle[..., 1] - hip[..., 1] > 1.15 * torso)
            & ((thigh * shin).sum(axis=-1) > np.cos(np.deg2rad(30.)) * lengths))


def _leg_solution(hip, knee, ankle, shin_skin, foot_skin, floor, forward, *, extended=False):
    """Solve against the rendered rigid shin and shoe, retaining ankle orientation."""
    gap = min(points[:, 2].min() for points in (shin_skin, foot_skin) if len(points)) - floor
    if gap >= -.001 or gap < -.40:
        return None
    axis = ankle - hip
    bend = knee - (hip + axis * ((knee - hip) @ axis) / max(axis @ axis, 1e-9))
    # A straight leg has no measured bend plane. Use the character's facing
    # direction there; a nearly straight knee must not flip across the hip.
    fallback = forward - axis * (forward @ axis) / max(axis @ axis, 1e-9)
    bend += fallback * max(0., .065 - np.linalg.norm(bend))
    pole = knee + bend
    lift = .002 - gap
    for _ in range(8):
        goal = ankle + [0., 0., lift]
        pair = solve_chain(hip, knee, ankle, goal, pole, floor)
        if pair is None:
            return None
        middle, end = pair
        if extended:
            # A high inferred floor must not turn an observed stance into a
            # squat. Allow for the existing 3D bend and small shoe clearance.
            upper, lower = knee - hip, ankle - knee
            lengths = np.linalg.norm(upper) * np.linalg.norm(lower)
            bend_angle = np.arccos(np.clip((upper @ lower) / max(lengths, 1e-9), -1., 1.))
            min_dot = np.cos(min(np.pi, bend_angle + np.deg2rad(15.))) * lengths
            if (middle - hip) @ (end - middle) < min_dot:
                return None
        thigh_rot = align(knee - hip, middle - hip)
        shin_rot = align(ankle - knee, end - middle)
        shell = []
        if len(shin_skin):
            shell.append((shin_skin - knee) @ shin_rot.T + middle)
        if len(foot_skin):
            shell.append(foot_skin + end - ankle)
        clearance = min(points[:, 2].min() for points in shell) - floor
        if -.0001 <= clearance <= .006:
            return thigh_rot, shin_rot
        lift += .002 - clearance
        if not 0 < lift < .45:
            break
    return None


def _bounded_deltas(vectors, rate, angular_speed):
    """Limit changes in the correction, independently of the source motion."""
    bounded = np.array(vectors, dtype=float)
    # A missing candidate marks a protected exposure. Taper only inside
    # the corrected run from both sides to avoid jumping out at its end.
    limit = np.deg2rad(angular_speed) / rate
    for order in (range(1, len(bounded)), range(len(bounded)-2, -1, -1)):
        step = order.step
        for i in order:
            if not np.any(vectors[i]):
                continue
            diff = bounded[i] - bounded[i-step]
            length = np.linalg.norm(diff)
            if length > limit[i]:
                bounded[i] = bounded[i-step] + diff * (limit[i] / length)
    return bounded


def _skin_at(groups, graph):
    skin = {}
    for mesh, side, shin, foot in groups:
        if mesh.hide_render:
            continue
        ev = mesh.evaluated_get(graph)
        coords = np.empty(3 * len(ev.data.vertices), np.float32)
        ev.data.vertices.foreach_get('co', coords)
        mat = np.asarray(ev.matrix_world)
        points = coords.reshape(-1, 3) @ mat[:3, :3].T + mat[:3, 3]
        a, b = skin.setdefault(side, ([], []))
        a.append(points[shin])
        b.append(points[foot])
    return {side: (np.vstack(a), np.vstack(b)) for side, (a, b) in skin.items()}


def _small_residual(scene, rig, groups, frames, floor, data):
    """Finish a millimetric shell correction without forcing a straight knee to swivel."""
    import bpy
    if not frames or rig.parent:
        return set()
    lo, hi = min(frames) - 1, max(frames) + 1
    lift = np.zeros(hi - lo + 1)
    base = np.zeros_like(lift)
    allowed = np.zeros_like(lift)
    for f in range(lo, hi + 1):
        scene.frame_set(f)
        idx = f - lo
        base[idx] = rig.delta_location.z
        if f not in frames:
            continue
        skin = _skin_at(groups, bpy.context.evaluated_depsgraph_get())
        soles = [pts[:, 2].min() for side in frames[f] if side in skin for pts in skin[side] if len(pts)]
        if not soles:
            continue
        allowed[idx] = .04
        lift[idx] = np.clip(floor + .002 - min(soles), 0., allowed[idx])
    if not lift.any():
        return set()
    # Anticipate a dip for at most a few frames so that the pelvis does not pop.
    step = .45 / data['fps']
    for order in (range(1, len(lift)), range(len(lift) - 2, -1, -1)):
        for i in order:
            lift[i] = max(lift[i], min(allowed[i], lift[i-order.step] - step))
    for i in range(len(lift)):
        if lift[i] or (i and lift[i-1]) or (i+1 < len(lift) and lift[i+1]):
            rig.delta_location.z = base[i] + lift[i]
            rig.keyframe_insert('delta_location', index=2, frame=lo+i, group='地面接触')
    return {lo + int(i) for i in np.flatnonzero(lift)}


def _skin_groups(rig):
    # Stock characters have rigid shin segments. External weighted skins
    # can blend across this joint and need their own evaluated solve.
    groups = []
    for mesh in rig.children_recursive:
        if mesh.type != 'MESH' or mesh.find_armature() != rig:
            continue
        names = {g.index: g.name for g in mesh.vertex_groups}
        indices = {}
        for vertex in mesh.data.vertices:
            for g in vertex.groups:
                if g.weight > .99:
                    indices.setdefault(names.get(g.group), []).append(vertex.index)
        for side in ('left', 'right'):
            shin = indices.get(side + '_shin', [])
            foot = indices.get(side + '_foot', []) + indices.get(side + '_toe', [])
            if shin or foot:
                groups.append((mesh, side, shin, foot))
    return groups


def _rendered_floor(obj):
    # A cut's floor is hidden at other cuts. _visibility writes constant
    # hide_render keys, while replacing the set detaches the old action.
    if not obj.hide_render:
        return True
    anim = obj.animation_data
    if not anim or not anim.action:
        return False
    from .compat import action_curves
    return any(key.co[1] < .5
               for curve in action_curves(anim.action, anim.action_slot)
               if curve.data_path == 'hide_render' and not curve.mute
               for key in curve.keyframe_points)


def _ground_object(scene, shot_id):
    floors = [o for o in scene.objects if o.type == 'MESH'
              and str(o.get('octap_blockout_shot')) == str(shot_id)
              and (o.get('octap_detail_floor') or o.name.split('.')[0] == '地面')
              and len(o.data.polygons) and _rendered_floor(o)]
    replacements = [o for o in floors if o.get('octap_detail_floor')]
    if replacements:
        floors = replacements
    return floors[0] if len(floors) == 1 else None


def _constructed_frames(shot, actor):
    from .people_contact_groups import construction_mask
    return construction_mask(shot,actor,np.arange(shot['end']-shot['first']))


def _floor_surface(scene, shot_id):
    floor = _ground_object(scene, shot_id)
    if floor is None or not len(floor.data.vertices):
        return None
    top = max((floor.matrix_world @ v.co).z for v in floor.data.vertices)
    from mathutils import Vector
    up = floor.matrix_world.to_3x3() @ Vector((0., 0., 1.))
    if up.normalized().z < .99999:
        return None
    return floor, top


def _local_quaternions(rig, bones, rotate):
    from mathutils import Matrix
    world = rig.matrix_world.to_3x3().normalized()
    targets = []
    for bone, rotation in zip(bones, (*rotate, np.eye(3))):
        matrix = bone.matrix.copy()
        orient = world.inverted() @ Matrix(rotation.tolist()) @ world @ matrix.to_3x3()
        target = orient.to_4x4()
        target.translation = matrix.translation
        parent = targets[-1] if targets else bone.parent.matrix
        local = bone.bone.convert_local_to_pose(target, bone.bone.matrix_local, invert=True,
                    parent_matrix=parent, parent_matrix_local=bone.parent.bone.matrix_local)
        quat = local.to_quaternion()
        quat.make_compatible(bone.rotation_quaternion)
        targets.append(target)
        yield quat


def _fit_actor(scene, rig, shot, actor, data, surface):
    import bpy
    from mathutils import Quaternion, Vector
    from .previs_source_joints import observations
    groups = _skin_groups(rig)
    if not groups:
        return 0
    obs = observations(shot, actor, (data['width'], data['height']), data['fps'])
    extended = _extended_legs(obs, data['width'], data['height'])
    seen = observed_points(obs[:, 15:17], data['width'], data['height'], confidence=.65, margin=0.)
    # Leave unobserved legs to the joint hip and sole solve in the ground pass.
    floor, top = surface
    inverse = floor.matrix_world.inverted()
    down = inverse.to_3x3() @ Vector((0., 0., -1.))
    fixes = {}
    contact = {}
    from .people_contact_groups import legacy_support_envelope
    weight = legacy_support_envelope(shot,actor,np.arange(len(seen)),data['fps'])
    for i in np.flatnonzero(seen.any(1) & (weight>=1.)):
        frame = shot['first'] + int(i) + 1
        scene.frame_set(frame)
        if rig.hide_render:
            continue
        pose = rig.pose.bones
        world = rig.matrix_world
        if (world @ pose['head'].head).z - (world @ pose['hips'].head).z < .28:
            continue
        direction = np.asarray(world.to_3x3() @ pose['hips'].matrix.to_3x3()
                               @ pose['hips'].bone.matrix_local.to_3x3().inverted() @ Vector((0., -1., 0.)))
        skin = _skin_at(groups, bpy.context.evaluated_depsgraph_get())
        for side, (shin, foot) in skin.items():
            side_index = int(side == 'right')
            if not seen[i, side_index]:
                continue
            bones = [pose[side + '_' + name] for name in ('thigh', 'shin', 'foot')]
            hip, knee, ankle = [np.asarray(world @ bone.head) for bone in bones]
            # A seated thigh is close to horizontal. Respect seat, crouch
            # and kneeling poses even when the inferred ankle is low.
            if hip[2] - knee[2] < .62 * np.linalg.norm(hip - knee) or hip[2] - ankle[2] < .45:
                continue
            points = np.vstack((shin, foot))
            sole = points[np.argmin(points[:, 2])]
            if sole[2] >= top + .035:
                continue
            hit, loc, _, _ = floor.ray_cast(inverse @ Vector((sole[0], sole[1], top + 1)), down)
            if not hit or abs((floor.matrix_world @ loc).z - top) > .0001:
                continue
            contact.setdefault(frame, set()).add(side)
            if sole[2] >= top - .001:
                continue
            solved = _leg_solution(hip, knee, ankle, shin, foot, top - .008,
                                   direction, extended=extended[i, side_index])
            if solved is None:
                continue
            for bone, quat in zip(bones, _local_quaternions(rig, bones, solved)):
                original = bone.rotation_quaternion.copy()
                delta = original.rotation_difference(quat)
                if delta.w < 0:
                    delta.negate()
                fixes.setdefault(bone.name, {})[frame] = original, np.asarray(delta.axis) * delta.angle
    # Read the original neighbours before inserting any keys. Compact
    # actions may not have a key at either end of a corrected interval.
    samples = {}
    for name, keys in fixes.items():
        hidden_edges = []
        edges = {f + step for f in keys for step in (-1, 1) if f + step not in keys}
        for f in sorted(edges):
            scene.frame_set(f)
            keys[f] = rig.pose.bones[name].rotation_quaternion.copy(), np.zeros(3)
            if rig.hide_render or f <= shot['first'] or f > shot['end']:
                hidden_edges.append(f)
        begin, end = min(keys), max(keys)
        vectors = np.zeros((end - begin + 1, 3))
        for f, (_, v) in keys.items():
            vectors[f - begin] = v
        for f in hidden_edges:
            # No interpolation into a hidden rig is visible. Hold the last
            # correction at this boundary while limiting the visible curve.
            neighbor = next((n for n in (f-1, f+1) if n in keys and n not in edges), None)
            if neighbor is not None:
                vectors[f-begin] = vectors[neighbor-begin]
        speed = np.array([480. if f in contact else 240. for f in range(begin, end + 1)])
        bounded = _bounded_deltas(vectors, data['fps'], speed)
        samples[name] = {}
        for f, (original, _) in keys.items():
            vec = np.zeros(3) if f in edges else bounded[f - begin]
            angle = np.linalg.norm(vec)
            samples[name][f] = original @ Quaternion(Vector(vec / angle), angle) if angle > 1e-7 else original
    for name, keys in samples.items():
        bone = rig.pose.bones[name]
        for f, q in sorted(keys.items()):
            bone.rotation_quaternion = q
            bone.keyframe_insert('rotation_quaternion', frame=f, group=name)
    lifted = _small_residual(scene, rig, groups, contact, top, data)
    return len(lifted | {f for keys in fixes.values() for f, (_, v) in keys.items() if np.any(v)})


def apply(scene, cast, data, blockout):
    import bpy
    from . import previs_walk_support

    saved = scene.frame_current, scene.frame_subframe
    try:
        for camera, rig, shot, actor in cast:
            if (not rig.get('octap_block_preset') or rig.get('octap_custom_character')
                    or any(actor.get(k) for k in ('schematic', 'support', 'complete_partial', 'role_type'))
                    or not general_support(shot, blockout)):
                continue
            surface = _floor_surface(scene, shot['id'])
            if surface:
                if previs_walk_support.apply(bpy.context, camera, rig, shot, actor, data, blockout):
                    continue
                count = _fit_actor(scene, rig, shot, actor, data, surface)
                if count:
                    rig['octap_sole_clearance_frames'] = count
    finally:
        scene.frame_set(saved[0], subframe=saved[1])
