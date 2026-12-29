"""Identify unsupported duplicate and fragment rigs before final motion checks."""

from itertools import combinations

import numpy as np

from .previs_source_joints import observations
from .previs_assembly_motion import lowpass


def _ratio(left, right):
    low = np.maximum(left[..., :2], right[..., :2])
    high = np.minimum(left[..., 2:], right[..., 2:])
    shared = (high-low).clip(0.).prod(-1)
    area = (left[..., 2:]-left[..., :2]).prod(-1)
    other = (right[..., 2:]-right[..., :2]).prod(-1)
    return shared / np.maximum(area + other - shared, 1.e-8)


def _supported(count, frames, fps):
    # Require repeated source measurements. A brief appearance need not last
    # a full second, and a longer occlusion may leave only one clear interval.
    return count >= max(3, .25 * min(frames, fps))


def _confirmed_subject(actor, frames, fps):
    subject = actor.get('continuity_subject')
    if isinstance(subject, dict) and subject.get('kind') in ('portrait_pair', 'crowd'):
        count = subject.get('confirmed')
        if type(count) is int and _supported(count, frames, fps):
            return subject['kind']
    return None


def _confirmed_contact(shot, actor, frames, fps):
    """A short reappearance can have sparse verified joints but a distinct moving torso."""
    record = actor.get('interaction_witness') or {}
    peer = record.get('peer')
    if not peer or str(peer) == str(actor.get('id')):
        return False
    own = set(map(str,actor.get('source_person_ids', ())))
    other = {str(k) for a in shot.get('actors', ()) if str(a.get('id')) == str(peer)
             for k in a.get('source_person_ids', ())}
    if not own or not other or own & other:
        return False
    observed = {t + shot['first'] + 1 for t in record.get('contact_ticks', ()) if type(t) is int}
    return _supported(len(observed.intersection(frames)),len(frames),fps)


def _upright_source(points):
    """Check the projected torso and visible legs independently of the rig."""
    torso = points[:, [5, 6, 11, 12]]
    valid = np.min(torso[...,2], axis=1) >= .55
    shoulder, hip = torso[:, :2, :2].mean(1), torso[:, 2:, :2].mean(1)
    down = hip-shoulder
    upright = valid & (down[:, 1] > .65*np.linalg.norm(down, axis=1)) & (down[:, 1] > 3.)
    legs = points[:, [11, 13, 15, 12, 14, 16]].reshape(-1, 2, 3, 3)
    known = (legs[..., 2] >= .55).all(2)
    first, second = np.diff(legs[..., :2], axis=2).transpose(2, 0, 1, 3)
    cosine = (first*second).sum(-1) / np.maximum(1.e-6, np.linalg.norm(first, axis=-1)*np.linalg.norm(second, axis=-1))
    source_low = (known & (cosine < .76)).all(1)
    return upright & ~source_low

def _hide(rig):
    from .compat import action_curves

    for obj in (rig, *rig.children_recursive):
        ad = obj.animation_data
        for curve in action_curves(ad.action, ad.action_slot) if ad and ad.action else ():
            if curve.data_path in {'hide_render', 'hide_viewport'}:
                for point in curve.keyframe_points:
                    point.co.y = 1.
                curve.update()
        obj.hide_render = True
        obj.hide_viewport = True



def _ray_settle(scene, camera, rig, names, frames, floating, height, size, fps):
    """Move unsupported depth along the source bearing and verify its projection."""
    from bpy_extras.object_utils import world_to_camera_view
    from mathutils import Vector
    from .previs_step_guard import AssemblyTrace

    if rig.parent or rig.constraints or rig.get('octap_custom_character'):
        return False
    bones = [rig.pose.bones.get(names.get(key, '')) for key in ('hips','left_foot','right_foot')]
    if not all(bones) or len(floating) < max(3, .15*fps):
        return False
    affected = set(floating)
    rows = np.arange(frames[0], frames[-1]+1)
    exists = set(frames)
    shift = np.zeros((len(rows), 3))
    requested = []
    old = []
    samples = [b for b in rig.pose.bones if b.name.endswith(('head', 'thigh', 'upper_arm', 'foot'))]
    if not samples:
        return False
    for i, frame in enumerate(rows):
        if frame not in affected:
            continue
        scene.frame_set(int(frame))
        matrix = rig.matrix_world
        hip, left, right = (matrix @ bone.head for bone in bones)
        bottom = min(left.z, right.z)-.05
        ray = hip-camera.matrix_world.translation
        if abs(ray.z) < .01:
            continue
        fraction = (height+.008-bottom)/ray.z
        if not -.30 < fraction < .65 or abs(fraction)*ray.length > 3.:
            continue
        shift[i] = tuple(ray*fraction)
        requested.append(i)
        old.append([tuple(world_to_camera_view(scene,camera,matrix @ part.head)) for part in samples])
    if len(requested) < .85*len(floating):
        return False
    smoothed = lowpass(shift, max(1, int(np.ceil(.125*fps))))
    keys = {}
    for i, frame in enumerate(rows):
        if frame in exists and np.linalg.norm(smoothed[i]) > 1.e-6:
            scene.frame_set(int(frame))
            keys[int(frame)] = rig.delta_location + Vector(smoothed[i])
    backup = AssemblyTrace._snapshot(rig)
    applied = False
    try:
        for frame, value in keys.items():
            rig.delta_location = value
            rig.keyframe_insert('delta_location', frame=frame, group='人物落位')
        projected, gaps = [], []
        for i in requested:
            scene.frame_set(int(rows[i]))
            matrix = rig.matrix_world
            projected.append([tuple(world_to_camera_view(scene,camera,matrix @ part.head)) for part in samples])
            gaps.append(min((matrix @ bone.head).z for bone in bones[1:])-.05-height)
        distance = np.linalg.norm((np.asarray(projected)[..., :2]-np.asarray(old)[..., :2])*size, axis=-1)
        applied = bool(np.median(distance) <= .01*size[1] and np.quantile(gaps, .9) <= .30
                       and min(gaps) >= -.015)
    finally:
        AssemblyTrace._dispose(backup, not applied)
    return applied

def assess(context, cast, data, *, repair=False):
    from bpy_extras.object_utils import world_to_camera_view

    scene = context.scene
    saved = scene.frame_current, scene.frame_subframe
    by_cut, discarded, actor_rows, names = {}, set(), [], {}
    fps = data['fps']
    for camera, rig, shot, actor in cast:
        mapping = {'hips':'hips','head':'head','left_foot':'left_foot','right_foot':'right_foot'}
        if rig.get('octap_rigify_native'):
            from .previs_rigify import mapping as native_mapping
            mapping = native_mapping(rig)
        if mapping.get('hips') in rig.pose.bones and rig.animation_data and rig.animation_data.action:
            names[rig] = mapping
            by_cut.setdefault(str(shot['id']), []).append((camera, rig, shot, actor))
    try:
        for cut, members in by_cut.items():
            shot = members[0][2]
            samples = {rig: {} for _, rig, _, _ in members}
            observed, identities, upright_source = {}, {}, {}
            for _, rig, shot, actor in members:
                evidence = observations(shot, actor, (data['width'], data['height']), fps)
                observed[rig] = frozenset(np.flatnonzero((evidence[..., 2] >= .65).sum(1) >= 4)
                                          + shot['first'] + 1)
                track = (shot.get('layered_profiles') or {}).get(actor['id'])
                if track and rig.get('octap_layered_profile') and not rig.get('octap_custom_character'):
                    # A cropped shoulder is independently confirmed by its ear,
                    # tracked boundary and round-trip garment texture motion.
                    observed[rig] |= frozenset(shot['first']+1+t for t in track.get('edge_observations',())
                                               if type(t) is int and 0<=t<shot['end']-shot['first'])
                identities[rig] = {str(track) for track in actor.get('source_person_ids', ())}
                upright_source[rig] = frozenset(np.flatnonzero(_upright_source(evidence)) + shot['first'] + 1)
            from .previs_sole_guard import _floor_surface
            surface = _floor_surface(scene, cut)
            for frame in range(shot['first']+1, shot['end']+1):
                scene.frame_set(frame)
                for camera, rig, _, actor in members:
                    if rig.hide_render:
                        continue
                    basis = rig.matrix_world
                    bones = rig.pose.bones
                    world = [basis @ bone.head for bone in bones if bone.bone.use_deform]
                    uv = [world_to_camera_view(scene, camera, point) for point in world]
                    screen = np.asarray([(point.x, point.y) for point in uv if point.z > .01])
                    if len(screen) < 4:
                        continue
                    pelvis = (basis @ bones[names[rig]['hips']].head).z
                    feet = [basis @ bones[names[rig][name]].head for name in ('left_foot', 'right_foot')
                            if names[rig].get(name) in bones]
                    soles = min((point.z for point in feet), default=np.nan) - .05
                    head = bones.get(names[rig].get('head', ''))
                    rise = (basis @ head.head).z-pelvis if head else np.nan
                    samples[rig][frame] = (np.r_[screen.min(0), screen.max(0)], pelvis, soles, rise)
            confirmed = {rig: _confirmed_subject(actor, len(samples[rig]), fps)
                         or _confirmed_contact(shot, actor, samples[rig], fps)
                         for _, rig, _, actor in members}
            duplicates = {}
            for (_, left, _, a), (_, right, _, b) in combinations(members, 2):
                common = sorted(samples[left].keys() & samples[right].keys())
                if len(common) < max(3, .2*fps):
                    continue
                ratio = _ratio(np.stack([samples[left][f][0] for f in common]),
                               np.stack([samples[right][f][0] for f in common]))
                if np.count_nonzero(ratio > .70) < .70 * len(common):
                    continue
                for candidate, other in ((left, right), (right, left)):
                    same_track = identities[candidate] and identities[candidate].issubset(identities[other])
                    # An independently tracked pair of faces may share one
                    # body detection. Crowd tracks still need distinct origins.
                    if confirmed[candidate] == 'portrait_pair' or (confirmed[candidate] and not same_track):
                        continue
                    common_set = set(common)
                    own_count = len(observed[candidate] & common_set)
                    other_count = len(observed[other] & common_set)
                    no_witness = own_count < max(3, .15 * len(common))
                    if (same_track or no_witness) and other_count > own_count:
                        duplicates[candidate] = other.name
                        break
            for camera, rig, _, actor in members:
                frames = sorted(samples[rig])
                if not frames:
                    continue
                reason = None
                if rig in duplicates:
                    reason = 'duplicate_without_independent_observation'
                elif (shot['end']-shot['first'] >= fps and len(frames) < fps and not actor.get('schematic')
                      and not confirmed[rig] and not _supported(len(observed[rig].intersection(frames)), len(frames), fps)):
                    reason = 'short_visible_fragment'
                float_frames = []
                if surface and not actor.get('support') and not actor.get('seated_profile'):
                    _, floor = surface
                    for frame in frames:
                        _, pelvis, sole, rise = samples[rig][frame]
                        nearby = max(1, round(.25*fps))
                        neighbours = [samples[rig][tick][1] for tick in range(frame-nearby, frame+nearby+1)
                                      if tick in samples[rig]]
                        # A short airborne phase or a low torso is not
                        # evidence that a standing person was placed too high.
                        stable_vertical = len(neighbours) >= nearby and np.ptp(neighbours) <= .20
                        peers = [values[frame][1] for other, values in samples.items()
                                 if other != rig and frame in values and values[frame][2]-floor < .25
                                 and values[frame][3] > .22]
                        over_peers = bool(peers and pelvis-np.median(peers) > 1.)
                        upright = rise > .22 or frame in upright_source[rig]
                        if frame in observed[rig] and upright and stable_vertical and (sole-floor > .30 or over_peers):
                            float_frames.append(frame)
                from .people_contact_groups import construction_intervals
                protected = construction_intervals(shot,actor)
                editable = {f for f in frames if not any(
                            a <= f-shot['first']-1 < b for a,b in protected)}
                editable_float = [f for f in float_frames if f in editable]
                recovery = None
                if repair and editable_float and reason is None:
                    recovery = ('source_ray' if _ray_settle(scene, camera, rig, names[rig], sorted(editable), editable_float,
                                                           floor, (data['width'], data['height']), fps)
                                else 'reverted_source_ray')
                    if recovery == 'source_ray':
                        float_frames = [f for f in float_frames if f not in editable_float]
                actor_rows.append(dict(shot=cut, actor=str(actor['id']), rig=rig.name,
                                       first=int(frames[0]), last=int(frames[-1]), frames=len(frames),
                                       suspected_float_frames=float_frames, duplicate_of=duplicates.get(rig),
                                       reason=reason, recovery=recovery,
                                       discarded=bool(reason and repair and not protected and not rig.get('octap_custom_character'))))
                if actor_rows[-1]['discarded']:
                    discarded.add(rig)
                    _hide(rig)
    finally:
        scene.frame_set(saved[0], subframe=saved[1])
    return {'actors':actor_rows, 'discarded':[rig.name for rig in discarded]}
