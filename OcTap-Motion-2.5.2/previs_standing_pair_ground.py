"""Recover an unresolved common camera height for a standing pair on open ground."""
import numpy as np

from .compat import action_curves
from .previs_ground_camera import unresolved_translation
from .previs_sole_guard import _floor_surface
from .storage import read_json


def _standing_pair(shot, observation):
    actors = shot.get('actors') or []
    if len(actors) != 2 or not all(a.get('contact_pair_view') for a in actors):
        return False
    if (observation.get('layout') or {}).get('space') != 'open_ground':
        return False
    temporal = observation.get('temporal_observations') or []
    anchors = [row for row in temporal if len(row.get('people', [])) == 2]
    if len(anchors) < 2 or any(p.get('posture') != 'standing'
                              for row in temporal for p in row.get('people', [])):
        return False
    if max(row['frame'] for row in anchors) - min(row['frame'] for row in anchors) < .6 * (shot['end'] - shot['first']):
        return False
    return unresolved_translation(read_json(shot.get('quality') or '', {}) or {})


def _shoe_vertices(rig, side=None):
    """Use evaluated stocking/shoe/shin vertices on both native naming conventions."""
    names = {'left_foot', 'right_foot', 'left_shin', 'right_shin', 'left_toe', 'right_toe',
             'DEF-foot.L', 'DEF-foot.R', 'DEF-shin.L', 'DEF-shin.R', 'DEF-toe.L', 'DEF-toe.R'}
    if side:
        suffix = '.L' if side == 'left' else '.R'
        names = {n for n in names if n.startswith(side + '_') or n.endswith(suffix)}
    meshes = []
    for obj in rig.children_recursive:
        if obj.type != 'MESH' or obj.find_armature() != rig or any(
                mod.type != 'ARMATURE' for mod in obj.modifiers):
            continue
        groups = {g.index for g in obj.vertex_groups if g.name in names}
        indices = [v.index for v in obj.data.vertices if any(g.group in groups and g.weight > .5 for g in v.groups)]
        if indices:
            meshes.append((obj, indices, np.empty(len(obj.data.vertices) * 3, dtype=np.float32)))
    return meshes


def _sole(meshes, deps, surface=None, *, point=False):
    bottom = np.inf
    lowest = np.full(3, np.nan)
    for mesh, indices, coords in meshes:
        obj = mesh.evaluated_get(deps)
        if obj.hide_render:
            continue
        obj.data.vertices.foreach_get('co', coords)
        matrix = np.asarray(obj.matrix_world)[2]
        points = coords.reshape(-1, 3)[indices]
        z = points @ matrix[:3] + matrix[3]
        low = z.argmin()
        if surface is not None:
            from mathutils import Vector
            floor, top = surface
            world = obj.matrix_world @ Vector(points[low])
            world.z = top + 1.
            inverse = floor.matrix_world.inverted()
            hit, local, _, _ = floor.ray_cast(inverse @ world, inverse.to_3x3() @ Vector((0., 0., -1.)))
            if not hit or abs((floor.matrix_world @ local).z - top) > .001:
                return np.full(3, np.nan) if point else np.nan
        if z[low] < bottom:
            bottom = z[low]
            if point:
                mat = np.asarray(obj.matrix_world)
                lowest = mat[:3, :3] @ points[low] + mat[:3, 3]
    return lowest if point else bottom


def _leg_controls(rig, side):
    from .previs_rigify import limb
    native = limb(rig, side + '_foot')
    if native:
        parent, joints, _, target, pole = native
        stem = joints[0].name[4:]
        base = rig.pose.bones.get(stem[:-2] + '_ik' + stem[-2:])
        return (joints, (base, target, pole)) if base and parent['IK_FK'] < .00001 else (None, None)
    bones = [rig.pose.bones.get(side + '_' + k) for k in ('thigh', 'shin', 'foot')]
    return (bones, None) if all(b and b.rotation_mode == 'QUATERNION' for b in bones) else (None, None)


def _plant_leg(context, rig, joints, target, shell, desired_z):
    """Reach a measured support with the native ankle, retaining the original knee plane."""
    from mathutils import Vector
    from .previs_limb_ground import solve_chain
    from .previs_block_motion import align
    from .previs_sole_guard import _local_quaternions
    world = rig.matrix_world
    hip, knee, ankle = [np.array(world @ b.head) for b in joints]
    lengths = np.linalg.norm([knee - hip, ankle - knee], axis=1)
    if lengths.min() < .1:
        return {}
    dz = desired_z - _sole(shell, context.evaluated_depsgraph_get())
    if dz < 0:
        # A planted but unreachable target must not pin the knee at full extension.
        reach = np.linalg.norm(ankle + [0., 0., dz] - hip)
        if reach ** 2 > lengths @ lengths + 2 * lengths.prod() * np.cos(np.deg2rad(10.)):
            return {}
    if target:
        from .previs_rigify import _solve_native_ik
        base, goal, pole = target
        original_goal = goal.matrix.copy()
        originals = [b.matrix_basis.copy() for b in target]
        reference = [b.matrix.copy() for b in joints]
        inverse = world.inverted()
    original_bones = [bone.matrix_basis.copy() for bone in joints] if not target else []
    group = {}
    shift = 0.
    graph = context.evaluated_depsgraph_get()
    for _ in range(5):
        error = desired_z - _sole(shell, graph)
        if abs(error) < .001 or not np.isfinite(error):
            break
        shift += error
        if abs(shift) > .55:
            break
        if target:
            pair = solve_chain(hip, knee, ankle, ankle + [0., 0., shift], knee, desired_z)
            if pair is None:
                break
            middle, end = pair
            mat = original_goal.copy()
            mat.translation += world.to_3x3().inverted() @ Vector(end - ankle)
            goal.matrix = mat
            context.view_layer.update()
            reference[1].translation = inverse @ Vector(middle)
            reference[2].translation = inverse @ Vector(end)
            _solve_native_ik(context, [(joints, base, goal, pole, reference)])
            reached = [np.array(world @ b.head) for b in joints]
            if (np.abs(np.linalg.norm(np.diff(reached, axis=0), axis=1) - lengths) > .001).any():
                # Native Rigify can stretch even a nominally reachable goal.
                # Fall back to the measured unmodified stance on this exposure.
                for bone, orig in zip(target, originals):
                    bone.matrix_basis = orig
                context.view_layer.update()
                return {}
            for bone in target:
                group[bone.name, 'location'] = bone.location.copy()
            group[base.name, 'scale'] = base.scale.copy()
        else:
            for b, base in zip(joints, original_bones):
                b.matrix_basis = base
            context.view_layer.update()
            end = ankle + [0., 0., shift]
            pair = solve_chain(hip, knee, ankle, end, knee, desired_z)
            if pair is None:
                break
            middle, tip = pair
            rotations = align(knee - hip, middle - hip), align(ankle - knee, tip - middle)
            rotations = list(_local_quaternions(rig, joints, rotations))
            for b, q in zip(joints, rotations):
                b.rotation_quaternion = q
                group[b.name, 'rotation_quaternion'] = q
        context.view_layer.update()
    return group


def _leg_keys(scene, shot, rigs, camera, frames, floor, gaps, required):
    import bpy
    from bpy_extras.object_utils import world_to_camera_view
    sides = ('left', 'right')
    legs = [[(_leg_controls(r, side), _shoe_vertices(r, side)) for side in sides] for r in rigs]
    if any(not joint or not shell for row in legs for (joint, _), shell in row):
        return required
    pending = [{} for rig in rigs]
    residual = required.copy()
    for i, frame in enumerate(frames):
        scene.frame_set(frame)
        graph = bpy.context.evaluated_depsgraph_get()
        anchors = [[_sole(shell, graph) for _, shell in row] for row in legs]
        # As the ankles leave the shot, share the unknown camera lift with
        # the hidden legs. Retain the observed stance during the approach.
        lower_actor = int(gaps[i].argmin())
        ankles = [world_to_camera_view(scene, camera, rigs[lower_actor].matrix_world @ joints[2].head).y
                  for (joints, _), _shell in legs[lower_actor]]
        cropped = float(np.clip((-max(ankles) + .02) / .12, 0., 1.))
        difference = float(np.ptp(gaps[i]))
        lift = required[i] - min(.46, difference) * cropped
        restored = []
        for j, (rig, row) in enumerate(zip(rigs, legs)):
            grounded = min(anchors[j])
            for k, ((joints, target), shell) in enumerate(row):
                # Keep the swing foot free; both feet may carry weight in a stand.
                relative = max(0., anchors[j][k] - grounded)
                wanted = floor + .002 - lift + relative
                if wanted < anchors[j][k]:
                    # Plant a high support by extending the existing chain,
                    # never keying a compression on the visible walk.
                    wanted = max(wanted, anchors[j][k] - min(.24, max(0., gaps[i,j] + lift)))
                if abs(wanted - anchors[j][k]) < .001:
                    continue
                restored.extend((b, b.matrix_basis.copy()) for b in (target or joints))
                writes = _plant_leg(bpy.context, rig, joints, target, shell, wanted)
                for key, value in writes.items():
                    pending[j].setdefault(key, {})[frame] = value
        bottoms = [min(_sole(shell, graph) for _,shell in row) for row in legs]
        residual[i] = max(lift, floor + .002 - min(bottoms))
        for b, matrix in restored:
            b.matrix_basis = matrix
    # Fetch all guard values from the unedited action before adding any keys.
    for rig, channels in zip(rigs, pending):
        for (name, prop), keys in channels.items():
            edges = {n for f in keys for n in (f-1, f+1) if n not in keys and n in frames}
            for f in sorted(edges):
                scene.frame_set(f)
                keys[f] = getattr(rig.pose.bones[name], prop).copy()
        for (name, prop), keys in channels.items():
            bone = rig.pose.bones[name]
            for f, value in sorted(keys.items()):
                setattr(bone, prop, value)
                bone.keyframe_insert(prop, frame=f, group=name)
    return residual


def _fit(scene, shot, rigs, camera, rate):
    import bpy

    surface = _floor_surface(scene, shot['id'])
    if not surface or surface[0].get('octap_blockout_kind') != 'BOX':
        return None
    floor, top = surface
    floor_anim = floor.animation_data
    if floor_anim and floor_anim.action and any(fc.data_path not in ('hide_viewport', 'hide_render')
                for fc in action_curves(floor_anim.action, floor_anim.action_slot)):
        return None
    # The far silhouette is a camera-derived matte; its angular height is observed.
    skyline = [o for o in scene.objects if o.get('octap_blockout_kind') == 'HULL'
               and o.name.split('.')[0] == '远山轮廓'
               and str(o.get('octap_blockout_shot')) == str(shot['id'])]
    targets = [camera, *rigs, *skyline]
    if any(obj.parent or obj.constraints or obj.animation_data is None or obj.animation_data.action is None
           for obj in targets):
        return None
    feet = [_shoe_vertices(rig) for rig in rigs]
    if not all(feet):
        return None
    frames = range(shot['first'] + 1, shot['end'] + 1)
    if not frames:
        return None
    bases = np.empty((len(frames), len(targets)))
    supports = np.empty((len(frames), len(rigs), 3))
    for i, frame in enumerate(frames):
        scene.frame_set(frame)
        deps = bpy.context.evaluated_depsgraph_get()
        bases[i] = [o.delta_location.z for o in targets]
        supports[i] = [_sole(m, deps, surface, point=True) for m in feet]
    if not np.isfinite(supports).all():
        return None
    gaps = supports[:, :, 2] - top
    # Establish common support at the visible approach before attributing a
    # substantial, sustained simultaneous sink to the camera's missing height.
    supported = (abs(gaps) <= .11).all(axis=1)
    sinking = (gaps < -.095).all(axis=1)
    if supported[:max(1, len(frames)//3)].sum() < .25 * rate or sinking.sum() < .5 * rate:
        return None
    needed = np.maximum(0., .002 - gaps.min(axis=1))
    if needed.max() > 1.5:
        return None
    minima = gaps.min(axis=0).tolist()
    edges = {}
    for f in (frames.start-1, frames.stop):
        if scene.frame_start <= f <= scene.frame_end:
            scene.frame_set(f)
            edges[f] = [o.delta_location.z for o in targets]
    for obj in targets:
        animation = obj.animation_data
        slot = animation.action_slot
        if slot and any(owner != obj for owner in slot.users()):
            copied = animation.action.copy()
            animation.action = copied
            animation.action_slot = copied.slots[slot.identifier]
    set_meshes = [o for o in scene.objects if o.type == 'MESH'
                  and str(o.get('octap_blockout_shot')) == str(shot['id'])]
    tilt = False
    if set(set_meshes) == {floor, *skyline} and all(o.rotation_mode != 'AXIS_ANGLE' for o in targets):
        from . import previs_pair_camera_tilt
        tilt = previs_pair_camera_tilt.fit(scene, frames, supports, targets, rate)
    if tilt:
        for i, f in enumerate(frames):
            scene.frame_set(f)
            deps = bpy.context.evaluated_depsgraph_get()
            gaps[i] = [_sole(m, deps) - top for m in feet]
        needed = np.maximum(0., .002 - gaps.min(axis=1))
    lift = _leg_keys(scene, shot, rigs, camera, frames, top, gaps, needed)
    # The shared translation cancels in the camera view. Anticipating a future
    # dip here would instead lift both planted feet off the ground together.
    for j, obj in enumerate(targets):
        for f, values in edges.items():
            obj.delta_location.z = values[j]
            obj.keyframe_insert('delta_location', index=2, frame=f, group='双人站立接地')
        for i, frame in enumerate(frames):
            obj.delta_location.z = float(bases[i, j] + lift[i])
            obj.keyframe_insert('delta_location', index=2, frame=frame, group='双人站立接地')
        for fc in action_curves(obj.animation_data.action, obj.animation_data.action_slot):
            if fc.data_path == 'delta_location' and fc.array_index == 2:
                for key in fc.keyframe_points:
                    if frames.start <= key.co.x < frames.stop:
                        key.interpolation = 'LINEAR'
    return dict(shot=shot['id'], frames=len(frames), floor=floor.name, floor_z_m=float(top),
                open_ground_tilt=tilt,
                minimum_before_m=minima,
                maximum_shared_lift_m=float(lift.max()))


def apply(scene, data, shots=None):
    """Apply to newly assembled or reopened stock-rig shots; preserve edited casts and custom floors."""
    evidence = data.get('scene_continuity', {}).get('performance_candidates', {}).get('shots', [])
    observed = {str(row['shot']): row for row in evidence}
    reports = []
    first_frame, subframe = scene.frame_current, scene.frame_subframe
    try:
        for shot in (data['shots'] if shots is None else shots):
            sid = str(shot['id'])
            if not _standing_pair(shot, observed.get(sid, {})):
                continue
            objs = [obj for obj in scene.objects if str(obj.get('octap_previs_shot_id', '')) == sid]
            cameras = [obj for obj in objs if obj.type == 'CAMERA']
            rigs = [obj for obj in objs if obj.type == 'ARMATURE' and obj.get('octap_previs_actor')]
            if len(cameras) != 1 or len(rigs) != 2 or any(
                    r.get('octap_custom_character') or r.get('octap_rigify_template') for r in rigs):
                continue
            result = _fit(scene, shot, rigs, cameras[0], data['fps'])
            if result:
                reports.append(result)
    finally:
        scene.frame_set(first_frame, subframe=subframe)
    return reports


def finish_rigify(scene, data, reports):
    """Recover small skin displacements introduced by publishing the native IK rig."""
    import bpy
    wanted = {str(row['shot']) for row in reports}
    saved = scene.frame_current, scene.frame_subframe
    fixed = []
    try:
        for shot in data['shots']:
            sid = str(shot['id'])
            if sid not in wanted:
                continue
            rigs = [o for o in scene.objects if o.type == 'ARMATURE' and o.get('octap_previs_actor')
                    and str(o.get('octap_previs_shot_id')) == sid]
            if len(rigs) != 2 or not any(o.get('octap_previs_character_model') == 'RIGIFY' for o in rigs):
                continue
            cameras = [o for o in scene.objects if o.type == 'CAMERA' and str(o.get('octap_previs_shot_id')) == sid]
            matte = [o for o in scene.objects if o.get('octap_blockout_kind') == 'HULL' and
                     o.name.split('.')[0] == '远山轮廓' and str(o.get('octap_blockout_shot')) == sid]
            surface = _floor_surface(scene, sid)
            if not surface or len(cameras) != 1:
                continue
            targets = [*rigs, *cameras, *matte]
            shells = [_shoe_vertices(o) for o in rigs]
            if not all(shells):
                continue
            frames = range(shot['first'] + 1, shot['end'] + 1)
            bases = np.empty((len(frames), len(targets)))
            lift = np.zeros(len(frames))
            for i, f in enumerate(frames):
                scene.frame_set(f)
                graph = bpy.context.evaluated_depsgraph_get()
                low = min(_sole(shell, graph, surface) for shell in shells)
                bases[i] = [o.delta_location.z for o in targets]
                lift[i] = max(0., surface[1] + .002 - low) if np.isfinite(low) else 0.
            if not lift.size or lift.max() < .001 or lift.max() > .04:
                continue
            active = lift > .00005
            needed = active | np.r_[False, active[:-1]] | np.r_[active[1:], False]
            for j, obj in enumerate(targets):
                for i in np.flatnonzero(needed):
                    obj.delta_location.z = bases[i,j] + lift[i]
                    obj.keyframe_insert('delta_location', index=2, frame=frames[i], group='双人站立接地')
            fixed.append(dict(shot=shot['id'], frames=int(active.sum()), native_skin_lift_m=float(lift.max())))
    finally:
        scene.frame_set(saved[0], subframe=saved[1])
    return fixed

