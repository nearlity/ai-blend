"""Character-independent leg composition, filtering and contact evidence.

Classic legs retain the position solver's world deltas. Contact reconstruction
labels source proxies only: target soles, grounding and IK belong to application.
No Blender, model inference or file writes are performed here.
"""
from __future__ import annotations

import copy
import hashlib
import json
import numpy as np
from scipy.spatial.transform import Rotation

try:
    from . import motion_filters, motion_smplx, motion_asset
except ImportError:
    import motion_filters, motion_smplx, motion_asset

VERSION = 'legs-2'
SELECTED = tuple(range(14, 22))
STRENGTH = .2
CONTACT_SEMANTICS = ('left_ankle_static', 'left_foot_static',
                     'right_ankle_static', 'right_foot_static')


def parameters(leg_source='smplx', leg_smoothing='off', *, classic_pelvis='off',
               classic_pelvis_mode='full', classic_pelvis_smoothing=True, static_pose=False):
    if leg_source not in ('classic', 'smplx'):
        raise ValueError('Unknown leg source')
    if leg_smoothing not in ('off', 'one_euro', 'zero_phase'):
        raise ValueError('Unknown leg smoothing')
    if classic_pelvis not in ('off', 'on'):
        raise ValueError('Unknown classic pelvis setting')
    if classic_pelvis_mode not in ('full', 'swing'):
        raise ValueError('Unknown classic pelvis mode')
    pelvis = classic_pelvis if leg_source == 'classic' and not static_pose else 'off'
    return {'version': VERSION, 'leg_source': 'smplx' if static_pose else leg_source,
            'leg_smoothing': 'off' if static_pose else leg_smoothing,
            'classic_pelvis': pelvis, 'classic_pelvis_mode': classic_pelvis_mode,
            'classic_pelvis_smoothing': bool(classic_pelvis_smoothing),
            'strength': STRENGTH, 'selected_joints': list(SELECTED),
            'root_normalization': 'canonical_head_to_ankles_height',
            'static_pose': bool(static_pose)}


def _matrices(arrays):
    q = arrays['delta_world_quat'][:, :22]
    return Rotation.from_quat(q[..., [1, 2, 3, 0]].reshape(-1, 4)).as_matrix().reshape(len(q), 22, 3, 3)


def _probability(evidence, count):
    try:
        value = np.asarray(evidence['static_probability'], dtype=np.float64)
    except (KeyError, TypeError, ValueError):
        return None
    if value.shape != (count, 4) or not np.isfinite(value).all() or np.any((value < 0) | (value > 1)):
        return None
    return value


def target_contact_evidence(metadata, arrays, evidence):
    """Store versioned model observations without changing the Motion NPZ schema."""
    document = copy.deepcopy(metadata)
    count = len(arrays['timestamps_s'])
    probability = _probability(evidence, count)
    report = {'version': 1, 'available': probability is not None,
              'probability_precision_decimals': 6, 'max_quantization_error': 5e-7,
              'semantics': list(CONTACT_SEMANTICS),
              'source': 'GVHMR sigmoid static_conf_logits',
              'interpretation': 'model static estimates; ankle/foot are not measured heel/forefoot contact'}
    if probability is not None:
        report.update(timestamps_s=arrays['timestamps_s'].tolist(), probabilities=probability.round(6).tolist())
    else:
        report['reason'] = 'missing_or_invalid_model_probability'
    document.setdefault('processing', {})['target_contact_evidence'] = report
    # Called after quality summaries. Keep room for archive checksum and small
    # delivery annotations; do not let optional observations break publication.
    budget = motion_asset.MAX_JSON_BYTES - 65536
    size = len(json.dumps(document, ensure_ascii=False, sort_keys=True,
                          separators=(',', ':'), allow_nan=False).encode('utf8'))
    if report['available'] and size > budget:
        report.pop('timestamps_s', None)
        report.pop('probabilities', None)
        report.update(available=False, reason='metadata_budget_exceeded',
                      metadata_budget_bytes=budget, estimated_full_metadata_bytes=size)
    return document


def _update_leg_points(arrays):
    if 'joints_world_m' not in arrays:
        return
    matrix = _matrices(arrays)
    reference = arrays['reference_positions_m']
    # Hip heads are determined by the preserved pelvis rotation. Keeping them
    # avoids rounding unrelated upper-body/finger positions through another FK.
    for joint in (15, 16, 17, 19, 20, 21):
        parent = motion_asset.PARENTS[joint]
        arrays['joints_world_m'][:, joint] = arrays['joints_world_m'][:, parent] + np.einsum(
            'tij,j->ti', matrix[:, parent], reference[joint] - reference[parent])


def rebuild_contacts(arrays, evidence, *, static_camera=True):
    """Replace stale labels/anchors with observations of the final source pose.

    Does not rotate a leg or move the root. Missing evidence remains unknown.
    Arrays are caller-owned copies; evidence is returned as a new dictionary.
    """
    times = arrays['timestamps_s']
    count = len(times)
    probability = _probability(evidence, count)
    try:
        kp = np.asarray(evidence['kp2d'], dtype=np.float64)
        valid_keypoints = kp.shape == (count, 17, 3) and np.isfinite(kp).all()
    except (KeyError, TypeError, ValueError):
        valid_keypoints = False
    arrays['foot_contacts'].fill(-1)
    arrays['foot_anchors_m'].fill(0)
    arrays['foot_anchor_valid'].fill(False)
    updated = dict(evidence or {})
    updated['processed_rotations'] = _matrices(arrays)
    report = {'method': 'source_proxy_evidence_no_ik_v1', 'leg_ik_reapplied': False,
              'anchor_segments': 0, 'floor_m': None,
              'marker_definition': 'estimated heel/forefoot proxies, not measured soles'}
    if probability is None or not valid_keypoints:
        updated.update(contact_mask=np.zeros((count, 2, 2), bool), floor_m=None)
        report['reason'] = 'missing_or_invalid_contact_evidence'
        return updated, report
    contact = motion_smplx.contact_evidence(updated['processed_rotations'], arrays['root_position_m'],
        arrays['reference_positions_m'], times, probability, kp, static_camera)
    if contact['floor_m'] is not None:
        arrays['foot_contacts'][:] = contact['static'].reshape(count, 4).astype(np.int8)
        for side, marker, start, stop in contact['segments']:
            channel = side * 2 + marker
            anchor = contact['points'][start, side, marker].copy()
            anchor[2] = contact['floor_m']
            arrays['foot_anchors_m'][start:stop, channel] = anchor
            arrays['foot_anchor_valid'][start:stop, channel] = True
    updated.update(contact_mask=contact['static'], floor_m=contact['floor_m'])
    report.update(anchor_segments=len(contact['segments']), floor_m=contact['floor_m'])
    return updated, report


def compose(metadata, arrays, evidence, *, positions=None, leg_source='smplx',
            static_camera=True, static_pose=False):
    """Replace only the eight leg world rotations before arm refinement."""
    options = parameters(leg_source, static_pose=static_pose)
    document = copy.deepcopy(metadata)
    processing = document.setdefault('processing', {})
    processing['leg_source'] = options['leg_source']
    processing['leg_composition'] = dict(options, status='unchanged')
    if options['leg_source'] == 'smplx':
        return document, arrays, evidence
    if positions is None:
        raise ValueError('Classic legs require the position-solver asset')
    for field in ('timestamps_s', 'reference_positions_m'):
        if not np.array_equal(arrays[field], positions[field]):
            raise ValueError('Classic leg reference/timing mismatch: ' + field)
    for field in ('reference_world_quat', 'reference_valid'):
        if not np.array_equal(arrays[field][list(SELECTED)], positions[field][list(SELECTED)]):
            raise ValueError('Classic leg reference mismatch: ' + field)
    if not np.all(positions['rotation_valid'][:, SELECTED]):
        raise ValueError('Classic leg rotations are incomplete')
    result = {key: value.copy() for key, value in arrays.items()}
    for field in ('delta_world_quat', 'rotation_valid', 'confidence', 'confidence_valid'):
        result[field][:, SELECTED] = positions[field][:, SELECTED]
    _update_leg_points(result)
    updated, contacts = rebuild_contacts(result, evidence, static_camera=static_camera)
    processing['foot_lock'] = False
    processing['contacts'] = contacts
    for joint in SELECTED:
        processing.get('limb_axis_calibration', {}).pop(motion_asset.JOINTS[joint], None)
    processing['leg_composition'].update(status='applied',
        raw_leg_quaternion_sha256=hashlib.sha256(np.ascontiguousarray(result['delta_world_quat'][:, SELECTED]).tobytes()).hexdigest(),
        raw_eight_slots_exact=True, reference_positions_exact=True, reference_leg_axes_exact=True,
        source='position adapter 1.0.3; canonical world delta', root_unchanged=True,
        other_world_rotations_unchanged=True, contacts_reestimated=True)
    coverage = document.setdefault('coverage', {})
    coverage['leg_rotations'] = 'position-solver aim and inferred axial twist; toes inherit foot rotation'
    coverage['foot_contacts'] = 'reestimated source proxy labels; target contact must be independently checked'
    return document, result, updated


def _transport_hip_points(result, previous_hip):
    """Move each root-child subtree by its changed attachment point only.

    All descendants have world rotations, so a hip edit translates their
    positions without rotating their limb chains. This also transports any
    already attached fingers while retaining their relative trajectories.
    """
    if 'joints_world_m' not in result:
        return
    old = Rotation.from_quat(previous_hip[:, [1, 2, 3, 0]]).as_matrix()
    new = Rotation.from_quat(result['delta_world_quat'][:, 0, [1, 2, 3, 0]]).as_matrix()
    reference = result['reference_positions_m']
    for child in (1, 14, 18):
        delta = np.einsum('tij,j->ti', new-old, reference[child]-reference[0])
        descendants = []
        for joint in range(1, len(motion_asset.PARENTS)):
            ancestor = joint
            while motion_asset.PARENTS[ancestor] > 0:
                ancestor = motion_asset.PARENTS[ancestor]
            if ancestor == child:
                descendants.append(joint)
        result['joints_world_m'][:, descendants] += delta[:, None]


def _twist(quaternion, axis):
    """Right-factor twist about the canonical rest-up axis, in wxyz order."""
    values = np.asarray(quaternion, dtype=np.float64)
    vector = np.einsum('ti,i->t', values[:, 1:], axis)[:, None]*axis
    twist = np.concatenate((values[:, :1], vector), axis=1)
    norm = np.linalg.norm(twist, axis=1, keepdims=True)
    # At a 180-degree swing twist is unobservable. Identity is a deterministic
    # decomposition; the complete swing still reproduces that orientation.
    twist = np.divide(twist, norm, out=np.zeros_like(twist), where=norm > 1e-10)
    twist[norm[:, 0] <= 1e-10] = [1, 0, 0, 0]
    return Rotation.from_quat(twist[:, [1, 2, 3, 0]])


def compose_pelvis(metadata, arrays, evidence, *, positions=None, classic_pelvis='off',
                   classic_pelvis_mode='full', classic_pelvis_smoothing=True,
                   static_camera=True, static_pose=False):
    """Compose hips after arms v8 and before wrist-relative finger attachment."""
    source = metadata.get('processing', {}).get('leg_source', 'smplx')
    options = parameters(source, classic_pelvis=classic_pelvis,
        classic_pelvis_mode=classic_pelvis_mode,
        classic_pelvis_smoothing=classic_pelvis_smoothing, static_pose=static_pose)
    document = copy.deepcopy(metadata)
    report = document.setdefault('processing', {}).setdefault('leg_composition', {})
    report.update(version=VERSION, classic_pelvis=options['classic_pelvis'],
        classic_pelvis_mode=classic_pelvis_mode,
        classic_pelvis_smoothing=bool(classic_pelvis_smoothing),
        pelvis_status='bypassed', pelvis_order='after_arms_before_fingers')
    if options['classic_pelvis'] == 'off':
        return document, arrays, evidence
    if positions is None:
        raise ValueError('Classic pelvis requires the position-solver asset')
    for field in ('timestamps_s', 'reference_positions_m'):
        if not np.array_equal(arrays[field], positions[field]):
            raise ValueError('Classic pelvis reference/timing mismatch: '+field)
    for field in ('reference_world_quat', 'reference_valid'):
        if not np.array_equal(arrays[field][0], positions[field][0]):
            raise ValueError('Classic pelvis reference mismatch: '+field)
    if not np.all(positions['rotation_valid'][:, 0]):
        raise ValueError('Classic pelvis rotations are incomplete')
    result = {key: value.copy() for key, value in arrays.items()}
    old = arrays['delta_world_quat'][:, 0]
    classic = positions['delta_world_quat'][:, 0]
    for field in ('delta_world_quat', 'rotation_valid', 'confidence', 'confidence_valid'):
        result[field][:, 0] = positions[field][:, 0]
    if classic_pelvis_mode == 'swing':
        axis = np.asarray(arrays['reference_positions_m'][1]-arrays['reference_positions_m'][0], dtype=float)
        if np.linalg.norm(axis) < 1e-8:
            raise ValueError('Classic pelvis requires a nonzero rest-up axis')
        axis /= np.linalg.norm(axis)
        classic_rotation = Rotation.from_quat(classic[:, [1, 2, 3, 0]])
        combined = classic_rotation*_twist(classic, axis).inv()*_twist(old, axis)
        result['delta_world_quat'][:, 0] = combined.as_quat()[:, [3, 0, 1, 2]]
        report['pelvis_twist_axis_canonical'] = axis.tolist()
        report['pelvis_twist_policy'] = 'right-factor twist about canonical rest-up retained from SMPL-X'
    _transport_hip_points(result, old)
    updated, contacts = rebuild_contacts(result, evidence, static_camera=static_camera)
    document['processing']['contacts'] = contacts
    displacement = np.linalg.norm(result['joints_world_m'][:, 1:14]-arrays['joints_world_m'][:, 1:14], axis=-1)
    report.update(pelvis_status='applied', pelvis_source='position adapter 1.0.3',
        pelvis_raw_quaternion_sha256=hashlib.sha256(np.ascontiguousarray(result['delta_world_quat'][:, 0]).tobytes()).hexdigest(),
        pelvis_full_source_exact=classic_pelvis_mode == 'full',
        root_unchanged=True, other_world_rotations_unchanged=True, contacts_reestimated=True,
        upper_position_change_p95_mm=float(np.percentile(displacement, 95)*1000),
        upper_position_change_max_mm=float(displacement.max()*1000))
    return document, result, updated


def _filter(values, times, method, *, quaternion=False):
    forward = motion_filters.one_euro(values, times, strength=STRENGTH, quaternion=quaternion)
    if method == 'one_euro':
        return forward
    backward = motion_filters.one_euro(values[::-1], times[-1]-times[::-1],
        strength=STRENGTH, quaternion=quaternion)[::-1]
    if quaternion:
        backward *= np.where(np.sum(forward*backward, axis=-1, keepdims=True) < 0, -1., 1.)
        # Geodesic midpoint = normalized sum after hemisphere alignment.
        result = forward + backward
        return result / np.linalg.norm(result, axis=-1, keepdims=True)
    return (forward + backward) * .5


def smooth(metadata, arrays, evidence, *, leg_smoothing='off', classic_pelvis_smoothing=True,
           static_camera=True, static_pose=False):
    """Filter only legs and root, AFTER arm refinement/finger attachment.

    Root filtering shifts every derived position, but never changes an upper,
    wrist or finger world rotation. Zero phase is a time-symmetric two-direction
    One Euro midpoint; its adaptive response is not a fixed-cutoff Butterworth.
    """
    options = parameters(leg_smoothing=leg_smoothing, static_pose=static_pose)
    method = options['leg_smoothing']
    document = copy.deepcopy(metadata)
    pelvis_enabled = metadata.get('processing', {}).get('leg_composition', {}).get('pelvis_status') == 'applied'
    selected = (0,)+SELECTED if pelvis_enabled and classic_pelvis_smoothing else SELECTED
    report = {'version': VERSION, 'method': method, 'strength': STRENGTH,
              'selected_joints': list(selected), 'root_axes': 'XYZ', 'status': 'bypassed'}
    document.setdefault('processing', {})['leg_smoothing'] = report
    if method == 'off' or len(arrays['timestamps_s']) < 3:
        report['reason'] = 'static_pose' if static_pose else 'disabled' if method == 'off' else 'short_clip'
        return document, arrays, evidence
    times = arrays['timestamps_s']
    result = {key: value.copy() for key, value in arrays.items()}
    for joint in selected:
        result['delta_world_quat'][:, joint] = _filter(arrays['delta_world_quat'][:, joint], times, method, quaternion=True)
    if 0 in selected:
        _transport_hip_points(result, arrays['delta_world_quat'][:, 0])
    reference = np.asarray(arrays['reference_positions_m'], dtype=np.float64)
    size = max(float(np.linalg.norm(reference[5]-(reference[16]+reference[20])*.5)), .001)
    result['root_position_m'][:] = _filter(np.asarray(arrays['root_position_m'],dtype=np.float64)/size, times, method)*size
    displacement = result['root_position_m'] - arrays['root_position_m']
    if 'joints_world_m' in result:
        result['joints_world_m'] += displacement[:, None]
    _update_leg_points(result)
    updated, contacts = rebuild_contacts(result, evidence, static_camera=static_camera)
    document['processing']['contacts'] = contacts
    report.update(status='applied', phase='causal' if method == 'one_euro' else 'time_symmetric_midpoint',
        contact_policy='reestimated_after_leg_and_root_filter', leg_ik_reapplied=False,
        other_world_rotations_unchanged=True, timing_unchanged=True,
        root_normalization='canonical_head_to_ankles_height', root_normalization_m=size,
        max_root_change_m=float(np.linalg.norm(displacement, axis=-1).max()))
    return document, result, updated
