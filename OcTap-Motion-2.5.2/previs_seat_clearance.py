"""Clear observed arm-to-trunk contacts during single-person seated transitions."""
import numpy as np
from .previs_walk_support import _unit, _turn
from .previs_block_motion import align
from . import previs_finish_collision as finish
from .previs_sole_guard import _local_quaternions


def _surface(parts, name, start=None, elbow=None):
    from mathutils.bvhtree import BVHTree
    part = parts[name]
    vertices, triangles = part['vertices'], part['topology']
    if start is not None:
        along = elbow-start
        cutoff = min(.12, .42*np.linalg.norm(along))
        # Match the unmodified shoulder seam definition of the final scanner.
        distance = (vertices-start)@_unit(along)-cutoff
        clipped = []
        for face in triangles:
            indices = list(face)
            polygon = finish._distal_polygon(vertices[indices], distance[indices])
            if len(polygon)>=3:
                clipped.extend((polygon[0], polygon[j], polygon[j+1]) for j in range(1, len(polygon)-1))
        if not clipped:
            raise ValueError('No distal upper-arm surface')
        vertices = np.asarray(clipped).reshape(-1, 3)
        triangles = np.arange(len(vertices)).reshape(-1, 3).tolist()
    def build(turn=None, origin=None, moved=None):
        posed = vertices if turn is None else (vertices-origin)@turn.T+moved
        return BVHTree.FromPolygons(posed.tolist(), triangles, all_triangles=True)
    return build


def _geometry(rig, bones, peer, side):
    world = rig.matrix_world
    points = np.array([world@bone.head for bone in bones])
    outward = _unit(points[1]-np.asarray(world@peer.head))
    up = _unit(np.asarray(world@rig.pose.bones['neck'].head)-np.asarray(world@rig.pose.bones['hips'].head))
    front = _unit(np.cross(outward, up))*(1. if side=='left' else -1.)
    return points, outward, front


def _turns(info, angle, clearance):
    """Protract the clavicle, abduct the upper link and aim back at the wrist."""
    points, outward, front = info
    origin, shoulder, elbow, wrist = points
    upper, lower = elbow-shoulder, wrist-elbow
    clav = _turn(_unit(np.cross(shoulder-origin, front))*(.55*angle))
    swung = _turn(_unit(np.cross(upper, outward))*angle)
    lifted = origin+clav@(shoulder-origin)
    pushed = lifted+swung@upper
    target = wrist+outward*clearance
    follow = align(lower.copy(), target-pushed)
    return (clav, swung, follow), (lifted, pushed, pushed+follow@lower)


def _required(parts, info, side):
    _, shoulder, elbow, _ = info[0]
    body = _surface(parts, 'upper_chest')()
    upper = _surface(parts, side+'_upper_arm', shoulder, elbow)
    lower = _surface(parts, side+'_forearm')
    for angle in np.linspace(0., .18, 19):
        turns, moved = _turns(info, angle, 0.)
        if not upper(turns[1], shoulder, moved[0]).overlap(body):
            break
    else:
        return None
    if angle > 0.:
        angle += .006
    for margin in np.linspace(0., .035, 8):
        turns, moved = _turns(info, angle, margin)
        if not lower(turns[2], elbow, moved[1]).overlap(body):
            return angle, margin+.002 if margin>0. else 0.
    return None


def _curve(limits, fps):
    """Spread only the required opening over a short local transition."""
    from .previs_finish_ground_smoothing import _bounded_curve
    strength = 90.*(fps/30.)**4
    result = np.zeros_like(limits)
    for k in (0, 1):
        active = np.flatnonzero(limits[:, k]>0.)
        if not len(active):
            continue
        radius = max(3, round(.34*fps))
        distance = np.abs(np.arange(len(limits))[:, None]-active)
        near = distance.min(1)<radius
        high = near*limits[:, k].max()
        result[:, k] = _bounded_curve(limits[:, k], high, strength)
    return result


def _plan(context, rig, mesh, report, fps):
    from .agent_restore_animation import _ContactExposure
    scene = context.scene
    first, last = report['first'], report['last']
    sides = ('left', 'right')
    samples, cache = {}, {}
    for k, side in enumerate(sides):
        frames = [row['frame'] for row in report['contacts'] if row['kind']=='self' and row['side']==side]
        if not frames:
            continue
        bounds = np.zeros((last-first+1, 2))
        bones = [rig.pose.bones[side+'_'+name] for name in ('shoulder', 'upper_arm', 'forearm', 'hand')]
        peer = rig.pose.bones[sides[1-k]+'_upper_arm']
        if (not peer or any(not b.parent or b.constraints or b.rotation_mode != 'QUATERNION' for b in bones)):
            return {}
        for frame in frames:
            scene.frame_set(int(frame))
            pose = _geometry(rig, bones, peer, side)
            exposure = _ContactExposure(context)
            surface = exposure.evaluated_surface(mesh)
            if not surface or rig.hide_render:
                return {}
            parts = {p['part']:p for p in finish._closed_parts(mesh, surface, exposure.graph, cache)}
            if any(name not in parts or not parts[name]['closed'] for name in
                   ('upper_chest', side+'_upper_arm', side+'_forearm')):
                return {}
            needed = _required(parts, pose, side)
            if needed is not None:
                bounds[frame-first] = needed
        values = _curve(bounds, fps)
        for i in np.flatnonzero(values.any(1)):
            frame = first+int(i)
            scene.frame_set(frame)
            info = _geometry(rig, bones, peer, side)
            turns, new = _turns(info, *values[i])
            if np.any(np.linalg.norm(info[0][1:]-new, axis=1)>[.024, .065, .025]):
                return {}
            for bone, quat in zip(bones, _local_quaternions(rig, bones, turns)):
                samples.setdefault(bone.name, {})[frame] = (tuple(bone.rotation_quaternion), tuple(quat))
    return samples


def _eligible(shot, actor, report, fps, name):
    """Only the measured seated subject. Protect interactions and held objects."""
    from .previs_walk_support import eligible
    event = actor.get('seat_event') or {}
    span = event.get('transition_range')
    if (not eligible(shot, actor) or event.get('transition')!='sit'
            or not isinstance(span,(list,tuple)) or len(span)!=2
            or not 0<=span[0]<span[1]<shot['end']-shot['first']
            or any(shot.get(k) for k in ('mobile_support', 'fixed_support', 'hand_detail', 'seat_crop',
                                         'lane_release', 'stack_contact', 'foot_contact_mode'))
            or report.get('unmeasured') or not report.get('contacts')
            or report['first']!=shot['first']+1 or report['last']!=shot['end']):
        return False
    return all(row['kind']=='self' and row['objects']==[name] and row.get('side') in ('left', 'right')
               and row['frame']-report['first']>=span[0]-.45*fps for row in report['contacts'])


def _measured(report, points, size):
    from .previs_floor_contact import observed_points
    trusted = observed_points(points, *size, confidence=.65, margin=0.)
    for side, j in (('left', 7), ('right', 8)):
        active = [row['frame']-report['first'] for row in report['contacts'] if row['side']==side]
        if not active:
            continue
        # A hidden wrist is allowed in individual exposures, never as an
        # entirely inferred gesture. Keep most elbows source-backed.
        seen = trusted[active, j:j+3:2]
        if len(active)<2 or seen[:, 0].mean()<.75 or seen[:, 1].mean()<.5:
            return False
    return True


def _other_contacts(context, mesh, frames):
    """Protect the other arm and both legs, outside the torso self scan."""
    from .agent_restore_animation import _ContactExposure
    from .previs_contact_shells import deepest

    cache = {}
    contacts = {}
    for frame in sorted(frames):
        context.scene.frame_set(int(frame))
        exposure = _ContactExposure(context)
        surface = exposure.evaluated_surface(mesh)
        if not surface:
            return None
        parts = finish._closed_parts(mesh, surface, exposure.graph, cache)
        arms = [p for p in parts if finish._arm_side(p['part'])]
        peers = [p for p in parts if not finish._torso(p['part'])]
        for a, b in finish._shell_candidates(arms, peers):
            if finish._arm_side(a['part']) == finish._arm_side(b['part']):
                continue
            depth = deepest(a, b)
            if depth > 1.e-6:
                contacts[frame, a['part'], b['part']] = depth
    return contacts


def attempt(context, cast, data, cut, before):
    """Use the existing projection and measured contact gates on an isolated action."""
    from .previs_finish_ground_smoothing import _hinge_failures
    from .previs_pose_constraints import _save_curve_samples, _restore
    from .previs_source_joints import observations
    from .previs_finish_ground import _mesh_samples

    members = [entry for entry in cast if str(entry[2]['id'])==cut]
    if len(members)!=1:
        return before, None
    entry = members[0]
    _, rig, shot, actor = entry
    scene, fps = context.scene, data['fps']
    report = before[cut]
    if (rig.get('octap_sitting_transition')!='sit' or not rig.get('octap_seated_contact_id')
            or rig.get('octap_block_preset')!='REFERENCE' or rig.get('octap_walk_support')
            or not finish._editable(rig) or not rig.animation_data or not rig.animation_data.action_slot
            or not _eligible(shot, actor, report, fps, rig.name)):
        return before, None
    size = (data['width'], data['height'])
    source = observations(shot, actor, size, fps)
    meshes = list(_mesh_samples(rig))
    if len(meshes)!=1 or not _measured(report, source, size):
        return before, None
    saved = scene.frame_current, scene.frame_subframe
    try:
        try:
            keys = _plan(context, rig, meshes[0][0], report, fps)
        except (KeyError, ValueError, IndexError):
            return before, None
        if not keys:
            return before, None
        frames = {f+d for samples in keys.values() for f in samples for d in (-1, 0, 1)
                  if report['first']<=f+d<=report['last']}
        affected = {cut:frames}
        windows = {(cut, rig.name):frames}
        prior = finish._source_errors(scene, cast, windows, data)
        hinges = _hinge_failures(scene, entry, fps)
        prior_other = _other_contacts(context, meshes[0][0], frames)
        if prior_other is None:
            return before, None
        info = dict(shot=cut, objects=[rig.name], method='seat_arm_clearance',
                    first=min(frames), last=max(frames))
        saved_action = _save_curve_samples(rig, keys)
        accepted = False
        try:
            after = finish.scan(context, cast, data, frames_by_shot=affected)
            if not finish._accept(before, after, affected):
                return before, dict(info, rollback='contacts_unchanged_or_new')
            current = finish._source_errors(scene, cast, windows, data)
            if (not prior or not finish._projection_passes(prior, current, size[1], fps)
                    or any(current.get(k, np.inf)>old+.01*size[1] for k, old in prior.items())):
                return before, dict(info, rollback='source_projection_degraded')
            if not _hinge_failures(scene, entry, fps)<=hinges:
                return before, dict(info, rollback='new_hinge_failure')
            other = _other_contacts(context, meshes[0][0], frames)
            if other is None or any(k not in prior_other or d>prior_other[k]+.001 for k, d in other.items()):
                return before, dict(info, rollback='new_arm_contact')
            result = finish._replace_checked(before, after, affected)
            accepted = True
            return result, info
        finally:
            if not accepted:
                _restore(rig, *saved_action)
    finally:
        scene.frame_set(saved[0], subframe=saved[1])
