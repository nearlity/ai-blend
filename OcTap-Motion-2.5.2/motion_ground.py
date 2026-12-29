"""Target-only contact evidence and measured-sole, vertical grounding.

Numerical helpers need only NumPy. Geometry is admitted conservatively: ordinary
linear skinning with unchanged topology. Unsupported geometry never gets an
approximate correction. No target geometry is written into a Motion asset.
"""
from __future__ import annotations

import numpy as np

VERSION = 'target-ground-2'
SEMANTICS = ('left_ankle_static', 'left_foot_static', 'right_ankle_static', 'right_foot_static')


class UnsupportedSurface(ValueError):
    pass


def runs(mask):
    values = np.r_[False, np.asarray(mask, bool), False].astype(np.int8)
    return [(int(a),int(b)) for a,b in zip(np.flatnonzero(np.diff(values) == 1), np.flatnonzero(np.diff(values) == -1))]


def contact_probabilities(metadata, timestamps, *, speed=1., mirror=False):
    """Resample model probabilities, never reinterpret source anchors as truth."""
    entry = metadata.get('processing', {}).get('target_contact_evidence')
    if not isinstance(entry, dict) or entry.get('available') is False:
        return None, 'unavailable; target low/slow estimates only'
    try:
        times = np.asarray(entry['timestamps_s'], float)
        values = np.asarray(entry['probabilities'], float)
        if (entry.get('version') != 1 or tuple(entry['semantics']) != SEMANTICS
                or times.ndim != 1 or not len(times) or values.shape != (len(times), 4)
                or not np.isfinite(times).all() or not np.isfinite(values).all()
                or np.any(np.diff(times) <= 0) or np.any((values < 0) | (values > 1))):
            raise ValueError('Invalid contact evidence')
        target = np.asarray(timestamps, float) * float(speed)
        if target[0] < times[0]-1e-6 or target[-1] > times[-1]+1e-6:
            raise ValueError('Contact evidence does not cover the output')
        result = np.column_stack([np.interp(target, times, values[:, i]) for i in range(4)])
        if mirror:
            result = result[:, [2, 3, 0, 1]]
        return result, 'GVHMR model ankle/foot static estimates; target heel/toe correspondence is a proxy'
    except (KeyError, TypeError, ValueError, IndexError):
        return None, 'invalid; target low/slow estimates only'


def knee_budget(before, after, *, p95_limit=3., max_limit=8.):
    difference = np.abs(np.asarray(after, float)-np.asarray(before, float))
    per_side_p95 = np.percentile(difference, 95, axis=0) if difference.size else np.zeros(2)
    p95 = float(np.max(per_side_p95))
    maximum = float(difference.max()) if difference.size else 0.
    return {'accepted': bool(np.isfinite(difference).all() and p95 <= p95_limit+1e-6 and maximum <= max_limit+1e-6),
            'p95_degrees': p95, 'max_degrees': maximum,
            'per_side_p95_degrees': np.asarray(per_side_p95).tolist(),
            'p95_limit_degrees': p95_limit, 'max_limit_degrees': max_limit}


def safe_height_envelope(heights, timestamps, proposal, *, floor=0., max_speed=.35, clearance=.0001):
    """Least speed-bounded majorant of the measured all-frame floor constraint.

    The maximum with an already speed-bounded proposal remains speed-bounded.
    This safety projection can introduce corners; it is not strictly bandlimited.
    It has no contact labels or action-specific time windows.
    """
    z, times, proposed = np.asarray(heights,float), np.asarray(timestamps,float), np.asarray(proposal,float)
    if (z.shape != (len(times),2) or proposed.shape != times.shape or len(times)<2
            or not np.isfinite(z).all() or not np.isfinite(proposed).all()
            or not np.isfinite(times).all() or np.any(np.diff(times)<=0)
            or not np.isfinite(max_speed) or max_speed<=0):
        raise ValueError('Invalid floor safety trajectory')
    lower = floor+clearance-z.min(axis=1)
    envelope = lower.copy()
    for i in range(1,len(times)):
        envelope[i] = max(envelope[i],envelope[i-1]-max_speed*(times[i]-times[i-1]))
    for i in range(len(times)-2,-1,-1):
        envelope[i] = max(envelope[i],envelope[i+1]-max_speed*(times[i+1]-times[i]))
    safe = np.maximum(proposed,envelope)
    return safe, {'method':'minimum Lipschitz majorant of all-frame measured-sole lower bound',
        'clearance_m':clearance,'speed_limit_m_s':max_speed,
        'adjusted_frames':int(np.count_nonzero(safe>proposed+1e-9)),
        'maximum_raise_m':float(np.max(safe-proposed)),
        'proposal_minimum_sole_m':(z+proposed[:,None]).min(axis=0).tolist(),
        'safe_minimum_sole_m':(z+safe[:,None]).min(axis=0).tolist(),
        'frequency_limit':'low-frequency proposal plus safety envelope; active constraints can introduce corners'}


def height_correction(heights, timestamps, support, probabilities, *, floor=0., max_speed=.35, cutoff_hz=1.):
    """Low-frequency bias from support, interpolated across flight, in metres.

    Flight adds no observations: a line between support-side bias estimates is
    subtracted, preserving the original airborne height relative to that line.
    Forward/backward limiting bounds correction speed, not the original jump.
    """
    z, times, mask = np.asarray(heights, float), np.asarray(timestamps, float), np.asarray(support, bool)
    if z.shape != mask.shape or z.shape != (len(times), 2) or len(times) < 3:
        raise ValueError('Expected aligned two-foot heights and support')
    if not np.isfinite(z).all() or np.any(np.diff(times) <= 0):
        raise ValueError('Invalid height trajectory')
    if probabilities is None:
        raise ValueError('missing_contact_evidence')
    valid = mask.any(axis=1)
    if valid.sum() < 3:
        raise ValueError('insufficient_support')
    observed = np.min(np.where(mask, z, np.inf), axis=1)
    raw = np.interp(times, times[valid], (floor-observed)[valid])
    # Time-aware zero-phase first-order low pass; no SciPy in Blender.
    filtered = raw.copy()
    for order in (range(1, len(times)), range(len(times)-2, -1, -1)):
        for i in order:
            j = i-1 if isinstance(order, range) and order.step == 1 else i+1
            alpha = 1.-np.exp(-2.*np.pi*cutoff_hz*abs(times[i]-times[j]))
            filtered[i] = filtered[j]+alpha*(filtered[i]-filtered[j])
    flight = np.max(np.asarray(probabilities, float), axis=1) < .25
    for start, stop in runs(flight):
        a, b = max(0, start-1), min(len(times)-1, stop)
        filtered[start:stop] = np.interp(times[start:stop], times[[a,b]], filtered[[a,b]]) if a != b else filtered[a]
    for order in (range(1,len(times)), range(len(times)-2,-1,-1)):
        for i in order:
            j = i-1 if order.step == 1 else i+1
            bound = max_speed*abs(times[i]-times[j])
            filtered[i] = np.clip(filtered[i], filtered[j]-bound, filtered[j]+bound)
    filtered, safety = safe_height_envelope(z,times,filtered,floor=floor,max_speed=max_speed)
    return filtered, {'cutoff_hz': cutoff_hz, 'max_speed_m_s': max_speed, 'support_frames': int(valid.sum()),
        'safety_envelope':safety,
        'flight_frames': int(flight.sum()), 'flight_policy': 'support-boundary bias interpolation; no airborne height observations',
        'maximum_correction_m': float(abs(filtered).max()),
        'maximum_correction_speed_m_s': float(np.max(abs(np.diff(filtered)/np.diff(times))))}


def surface_model(armature, mapping, unit, *, scene=None):
    """Measure stable foot material vertices for ordinary LBS targets."""
    import bpy
    scene = scene or bpy.context.scene
    models = []
    for obj in scene.objects:
        modifiers = [m for m in obj.modifiers if m.show_viewport] if obj.type == 'MESH' else []
        bindings = [m for m in modifiers if m.type == 'ARMATURE' and m.object == armature]
        if not bindings:
            continue
        groups = {g.index: g.name for g in obj.vertex_groups}
        deform = {b.name for b in armature.data.bones if b.use_deform}
        side_bones = [{mapping[side+'_foot'], mapping[side+'_toe']} for side in ('left','right')]
        selected = [[], []]
        for vertex in obj.data.vertices:
            weights = {groups[g.group]: float(g.weight) for g in vertex.groups if g.group in groups and groups[g.group] in deform and g.weight > 1e-7}
            total = sum(weights.values())
            if not total:
                continue
            for side, names in enumerate(side_bones):
                if sum(weights.get(b, 0.) for b in names)/total >= .7:
                    selected[side].append((vertex, {b:w/total for b,w in weights.items()}))
        if not any(selected):
            continue
        modifier = bindings[0]
        if (len(bindings) != 1 or len(modifiers) != 1 or modifier.use_deform_preserve_volume
                or modifier.use_bone_envelopes or not modifier.use_vertex_groups):
            raise UnsupportedSurface('unsupported_modifiers_or_dual_quaternion')
        if modifier.vertex_group or modifier.invert_vertex_group:
            raise UnsupportedSurface('armature_modifier_vertex_mask')
        if obj.data.shape_keys:
            raise UnsupportedSurface('shape_keys')
        transform = armature.matrix_world.inverted() @ obj.matrix_world
        for side, records in enumerate(selected):
            for vertex, weights in records:
                point = transform @ vertex.co
                models.append((side, obj.name, vertex.index, np.array([*point,1.]), weights))
    result = {'sides': [], 'unit': unit}
    for side in range(2):
        records = [r for r in models if r[0] == side]
        if not 4 <= len(records) <= 20000:
            raise UnsupportedSurface('missing_or_excessive_foot_surface')
        points = np.array([r[3] for r in records])
        world = np.asarray(armature.matrix_world)
        rest = (points@world.T)[:,:3]
        side_name = ('left','right')[side]
        direction = armature.matrix_world.to_3x3() @ (armature.data.bones[mapping[side_name+'_toe']].head_local-armature.data.bones[mapping[side_name+'_foot']].head_local)
        direction.z = 0.
        if direction.length < 1e-7:
            raise UnsupportedSurface('degenerate_foot_axis')
        direction.normalize()
        low = rest[:,2] <= rest[:,2].min()+.008/unit
        if low.sum() < 4:
            low = rest[:,2] <= np.percentile(rest[:,2],12)
        depth = rest@np.asarray(direction)
        split = np.median(depth[low]); heel = low&(depth<=split); toe = low&(depth>split)
        if not heel.any() or not toe.any():
            raise UnsupportedSurface('degenerate_sole_markers')
        bones = sorted({b for r in records for b in r[4]})
        weights = np.array([[r[4].get(b,0.) for b in bones] for r in records])
        result['sides'].append({'points': points, 'bones': bones, 'weights': weights,
            'inverse_bind': [np.asarray(armature.data.bones[b].matrix_local.inverted()) for b in bones],
            'heel': heel, 'toe': toe, 'vertices': [(r[1],r[2]) for r in records]})
    return result


def sample_surface(armature, mapping, frames, model, *, sole_markers=False):
    from .motion import _compose
    world = np.asarray(armature.matrix_world)
    minima, markers = [], []
    for frame in frames:
        pose = _compose(armature, frame['rotations'], mapping['hips'], frame['root'])
        low, pair = [], []
        for side in model['sides']:
            points = np.zeros((len(side['points']),4))
            for col,bone in enumerate(side['bones']):
                transform = np.asarray(pose[bone])@side['inverse_bind'][col]
                points += (side['points']@transform.T)*side['weights'][:,col,None]
            positions = (points@world.T)[:,:3]
            low.append(float(positions[:,2].min()))
            markers_for_side = []
            for region in (side['heel'], side['toe']):
                material = positions[region]
                if sole_markers:
                    # A centroid above the bottom is not a ground contact.
                    # Average only the lowest material vertices of this patch.
                    material = material[material[:,2] <= material[:,2].min()+1e-8/model['unit']]
                markers_for_side.append(material.mean(axis=0))
            pair.append(markers_for_side)
        minima.append(low); markers.append(pair)
    return np.asarray(minima), np.asarray(markers)


def refine_ground_contacts(armature, mapping, frames, model, locks, segments, before_knees,
                           *, floor, unit, diagnostics=None):
    """Try floor anchors after root-Z grounding, with whole-segment rollback.

    Only L2-accepted transactions are eligible. The knee reference is the pose
    before the first lock, not the pose after grounding. No root compensation
    is allowed here. Each proposed sole contact is checked against the complete
    measured foot surfaces, including the opposite foot and toe-weighted mesh.
    """
    from mathutils import Vector
    from .motion import _compose, _solve_leg, _knee_angles
    world = armature.matrix_world.copy()
    inverse = world.inverted()
    world_rotation = world.to_quaternion()
    report = {'version': 'target-floor-anchors-1', 'enabled': True,
              'status': 'no_accepted_contacts', 'segments': [], 'accepted_frames': [],
              'knee_reference': 'before first target lock', 'root_unchanged': True,
              'marker_policy': 'lowest measured heel/forefoot material vertices',
              'floor_m': float(floor*unit), 'numerical_clearance_m': 1e-5,
              'max_iterations': 4}
    original_roots = np.array([list(row['root']) for row in frames])
    if diagnostics is not None:
        names = sorted(frames[0]['rotations'])
        diagnostics['refinement_knee_before_degrees'] = _knee_angles(armature,mapping,frames).tolist()
        diagnostics['refinement_rotation_names'] = names
        diagnostics['refinement_rotations_before_wxyz'] = [[list(row['rotations'][name]) for name in names] for row in frames]
        diagnostics['refinement_root_before_world_m'] = (np.array([world.to_3x3()@row['root'] for row in frames])*unit).tolist()
    # Freeze material anchors before refinement. Each transaction is independent
    # and restoration never leaks a rejected side into the following segment.
    initial_heights, all_points = sample_surface(armature,mapping,frames,model,sole_markers=True)
    if diagnostics is not None:
        diagnostics['refinement_sole_before_m'] = (initial_heights*unit).tolist()
    accepted_frames = []
    for start, stop in segments:
        original = [{'root':f['root'].copy(),'rotations':{k:v.copy() for k,v in f['rotations'].items()}}
                    for f in frames[start:stop]]
        anchors = {}
        for side_index, side in enumerate(('left','right')):
            for marker in range(2):
                active = [i for i in range(start,stop) if any(
                    record[0] == side and marker in record[4] for record in locks.get(i,()))]
                if active:
                    point = np.median(all_points[active,side_index,marker],axis=0)
                    point[2] = floor+1e-5/unit
                    anchors[(side,marker)] = point
        reachable, contacts = True, 0
        for i in range(start,stop):
            row = frames[i]
            for side, _, _, weight, selected in locks.get(i,()):
                side_index = ('left','right').index(side)
                initial = all_points[i,side_index,selected]
                target = np.array([anchors[(side,j)] for j in selected])
                target = initial+(target-initial)*weight
                foot_name = mapping[side+'_foot']
                for _ in range(report['max_iterations']):
                    _, measured = sample_surface(armature,mapping,[row],model,sole_markers=True)
                    current = measured[0,side_index,selected]
                    pose = _compose(armature,row['rotations'],mapping['hips'],row['root'])
                    if len(selected)==2:
                        before_vector = Vector(current[1]-current[0])
                        after_vector = Vector(target[1]-target[0])
                        if min(before_vector.length,after_vector.length)>1e-8:
                            correction = before_vector.rotation_difference(after_vector)
                            row['rotations'][foot_name] = world_rotation.inverted()@correction@world_rotation@pose[foot_name].to_quaternion()
                    # Resample after the foot rotation: the sole offsets are not
                    # the bind-skeleton marker offsets used by the first lock.
                    _, measured = sample_surface(armature,mapping,[row],model,sole_markers=True)
                    current = measured[0,side_index,selected]
                    pose = _compose(armature,row['rotations'],mapping['hips'],row['root'])
                    goal = world@pose[foot_name].translation+Vector((target-current).mean(axis=0))
                    reachable &= _solve_leg(armature,mapping,row['rotations'],row['root'],side,inverse@goal)
                contacts += 1
        budget = knee_budget(np.asarray(before_knees)[start:stop],_knee_angles(armature,mapping,frames[start:stop]))
        heights, _ = sample_surface(armature,mapping,frames[start:stop],model)
        minimum = float((heights*unit-floor*unit).min())
        finite = bool(np.isfinite(heights).all())
        accepted = bool(budget['accepted'] and finite and minimum>=0.)
        entry = dict(budget,accepted=accepted,start_frame=start+1,end_frame=stop,
                     contact_frames=contacts,reach_all_iterations=bool(reachable),
                     minimum_sole_above_floor_m=minimum)
        if accepted:
            accepted_frames.extend(range(start+1,stop+1))
        else:
            frames[start:stop] = original
            entry['reason'] = 'knee_angle_budget' if not budget['accepted'] else 'sole_penetration_or_invalid_surface'
        report['segments'].append(entry)
    assert np.array_equal(original_roots,np.array([list(row['root']) for row in frames]))
    report['accepted_frames'] = accepted_frames
    report['accepted_segments'] = sum(row['accepted'] for row in report['segments'])
    report['rejected_segments'] = len(report['segments'])-report['accepted_segments']
    if report['segments']:
        report['status'] = 'applied' if report['accepted_segments'] else 'all_segments_rejected'
    final_heights, _ = sample_surface(armature,mapping,frames,model)
    report['minimum_sole_above_floor_m'] = ((final_heights-floor)*unit).min(axis=0).tolist()
    if diagnostics is not None:
        diagnostics['refinement_knee_after_degrees'] = _knee_angles(armature,mapping,frames).tolist()
        diagnostics['refinement_accepted_frames'] = accepted_frames
        diagnostics['refinement_rotations_after_wxyz'] = [[list(row['rotations'][name]) for name in names] for row in frames]
        diagnostics['refinement_root_after_world_m'] = (np.array([world.to_3x3()@row['root'] for row in frames])*unit).tolist()
        diagnostics['refinement_sole_after_m'] = (final_heights*unit).tolist()
    return report


def apply_grounding(armature, mapping, frames, timestamps, probabilities, *, floor, unit, diagnostics=None, scene=None):
    """Whole-clip fallback; only world-Z root translation can change."""
    from mathutils import Vector
    from .motion import _height
    report = {'enabled': True, 'status': 'bypassed', 'version': VERSION, 'floor_m': float(floor*unit)}
    try:
        if probabilities is None:
            raise UnsupportedSurface('missing_contact_evidence')
        model = surface_model(armature, mapping, unit, scene=scene)
        heights, points = sample_surface(armature, mapping, frames, model)
        times = np.asarray(timestamps, float); height = _height(armature,mapping)
        step = np.linalg.norm(np.diff(points,axis=0),axis=3)/np.diff(times)[:,None,None]
        velocity = np.maximum(np.concatenate([step[:1],step]),np.concatenate([step,step[-1:]]))
        low = heights <= np.percentile(heights, 20, axis=0)+height*.025
        support = low & (velocity.min(axis=2)<height*.14) & (np.asarray(probabilities).reshape(-1,2,2).max(axis=2)>.5)
        for side in range(2):
            for a,b in runs(support[:,side]):
                if b-a < 3 or times[b-1]-times[a] < .06:
                    support[a:b,side] = False
        correction, detail = height_correction(heights*unit,times,support,probabilities,floor=floor*unit)
    except (UnsupportedSurface, ValueError, KeyError, IndexError, FloatingPointError) as exc:
        report['reason'] = str(exc)
        return report, None
    inverse = armature.matrix_world.to_3x3().inverted()
    before = np.array([armature.matrix_world.to_3x3()@f['root'] for f in frames])*unit
    if diagnostics is not None:
        names = sorted(frames[0]['rotations'])
        diagnostics['grounding_rotation_names'] = names
        diagnostics['grounding_rotations_before_wxyz'] = [[list(f['rotations'][n]) for n in names] for f in frames]
    for row, amount in zip(frames,correction):
        row['root'] += inverse @ Vector((0.,0.,float(amount/unit)))
    after = np.array([armature.matrix_world.to_3x3()@f['root'] for f in frames])*unit
    if diagnostics is not None:
        diagnostics['grounding_root_offset_before_world_m'] = before.tolist()
        diagnostics['grounding_root_offset_after_world_m'] = after.tolist()
        diagnostics['grounding_correction_m'] = correction.tolist()
        diagnostics['grounding_support'] = support.tolist()
        diagnostics['grounding_rotations_after_wxyz'] = [[list(f['rotations'][n]) for n in names] for f in frames]
        diagnostics['grounding_angles_unchanged'] = True
    report.update(detail,status='applied',geometry='measured current target LBS material vertices',
        surface_vertex_counts=[len(s['points']) for s in model['sides']],horizontal_root_unchanged=True,rotations_unchanged=True)
    return report, model
