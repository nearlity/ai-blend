"""Shared, NumPy-only motion measurements; no inference or acceptance policy.

Positions are meters; time is seconds; quaternions are wxyz. World means the
sampled Blender world (Z up). Root-relative removes translation only and is NOT
parent-local. Parent-local rotations must be requested with explicit parents.
Finite differences live at interval midpoints and use actual timestamps.
Projection measurements are observations/proxies, never anatomical ground truth.
"""
from __future__ import annotations

import numpy as np

VERSION = 'motion-metrics-2'
LEGS = (14, 15, 16, 17, 18, 19, 20, 21)
BODY_LEG_POINTS = (14, 18, 15, 19, 16, 20, 7, 11)
COCO_LEG_POINTS = (11, 12, 13, 14, 15, 16, 5, 6)


def statistics(values):
    """Missing observations stay missing, rather than becoming a zero error."""
    values = np.asarray(values, dtype=float).reshape(-1)
    valid = values[np.isfinite(values)]
    result = {'samples': int(len(valid)), 'missing': int(len(values)-len(valid))}
    result.update({key: None for key in ('mean', 'median', 'p95', 'max', 'min')})
    if len(valid):
        result.update(mean=float(valid.mean()), median=float(np.median(valid)),
                      p95=float(np.percentile(valid, 95)), max=float(valid.max()), min=float(valid.min()))
    return result


def bootstrap_block_tolerance(values, *, statistic='p95', block_frames=30,
                              repetitions=4000, seed=26026, minimum_fraction=.05):
    """A-only temporal-block uncertainty; never observes a candidate.

    Input keeps the original time axis; unknown observations are NaN. Blocks
    are non-overlapping, with the last short block retained. Resampling whole
    blocks preserves within-block correlation and does not invent contact
    edges. Tolerance is max(fraction * A, half width of the percentile 95% CI)
    in the metric's own units, including when A happens to be zero.
    """
    data = np.asarray(values, dtype=float)
    if data.ndim != 1 or np.isinf(data).any() or np.any(data[np.isfinite(data)] < 0):
        raise ValueError('Expected nonnegative per-frame values with NaN for unknowns')
    if statistic not in ('mean', 'p95') or block_frames < 1 or repetitions < 100 or minimum_fraction < 0:
        raise ValueError('Invalid block bootstrap parameters')
    blocks = [data[i:i+block_frames] for i in range(0, len(data), block_frames)]
    valid = data[np.isfinite(data)]
    observed_blocks = sum(bool(np.isfinite(block).any()) for block in blocks)
    result = {'statistic': statistic, 'frames': len(data), 'valid_samples': len(valid),
              'blocks': len(blocks), 'block_frames': block_frames, 'repetitions': repetitions,
              'observed_blocks': observed_blocks, 'minimum_observed_blocks': 3,
              'seed': seed, 'minimum_fraction': minimum_fraction, 'status': 'REVIEW'}
    if observed_blocks < 3 or not len(valid):
        result['reason'] = 'insufficient_baseline_blocks_or_observations'
        return result
    measure = (lambda x: float(np.mean(x))) if statistic == 'mean' else (lambda x: float(np.percentile(x, 95)))
    point = measure(valid)
    rng = np.random.default_rng(seed)
    draws = []
    for indices in rng.integers(0, len(blocks), size=(repetitions, len(blocks))):
        row = np.concatenate([blocks[index] for index in indices])
        row = row[np.isfinite(row)]
        if len(row):
            draws.append(measure(row))
    result['valid_repetitions'] = len(draws)
    if len(draws) < .95*repetitions:
        result['reason'] = 'insufficient_valid_bootstrap_draws'
        return result
    low, high = np.percentile(draws, [2.5, 97.5])
    half_width = float((high-low)/2)
    tolerance = max(minimum_fraction*point, half_width)
    result.update(status='PASS', baseline=point, ci95=[float(low), float(high)],
                  ci_half_width=half_width, tolerance_absolute=tolerance,
                  tolerance_fraction=tolerance/point if point > 0 else None,
                  upper_acceptance_limit=point+tolerance)
    return result


def timebase(timestamps_s):
    times = np.asarray(timestamps_s, dtype=float)
    if times.ndim != 1 or not len(times) or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError('Expected finite, nonempty, strictly increasing timestamps in seconds')
    dt = np.diff(times)
    return {'frames': len(times), 'duration_s': float(times[-1]-times[0]),
            'median_fps': float(1/np.median(dt)) if len(dt) else None,
            'uniform': bool(not len(dt) or np.allclose(dt, np.median(dt), rtol=1e-5, atol=1e-8))}


def _difference(values, times):
    data = np.asarray(values, dtype=float)
    t = np.asarray(times, dtype=float)
    if len(data) != len(t) or not np.isfinite(data).all():
        raise ValueError('Values must be finite and have the same frame count as timestamps')
    dt = np.diff(t).reshape((-1,)+(1,)*(data.ndim-1))
    return np.diff(data, axis=0)/dt, (t[1:]+t[:-1])/2


def linear_kinematics(positions_m, timestamps_s, *, space='world', root_world_m=None):
    """Velocity/acceleration vectors and their norms; no endpoint padding."""
    info = timebase(timestamps_s)
    points = np.asarray(positions_m, dtype=float)
    if points.ndim < 2 or points.shape[-1] != 3 or space not in ('world', 'root_relative'):
        raise ValueError('Expected [...,3] positions and world or root_relative space')
    if space == 'root_relative':
        root = np.asarray(root_world_m, dtype=float)
        if root.shape != (len(points), 3):
            raise ValueError('Root-relative positions require one world root per frame')
        points = points-root.reshape((len(root),)+(1,)*(points.ndim-2)+(3,))
    velocity, vt = _difference(points, timestamps_s)
    acceleration, at = _difference(velocity, vt)
    return {'space': space, 'timebase': info, 'velocity_times_s': vt,
            'acceleration_times_s': at, 'velocity_m_s': velocity,
            'acceleration_m_s2': acceleration, 'speed_m_s': np.linalg.norm(velocity, axis=-1),
            'acceleration_norm_m_s2': np.linalg.norm(acceleration, axis=-1)}


def _multiply(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return np.concatenate((a[..., :1]*b[..., :1]-np.sum(a[..., 1:]*b[..., 1:], axis=-1, keepdims=True),
                           a[..., :1]*b[..., 1:]+b[..., :1]*a[..., 1:]+np.cross(a[..., 1:], b[..., 1:])), axis=-1)


def _inverse(q):
    result = q.copy()
    result[..., 1:] *= -1
    return result


def angular_kinematics(quaternions_wxyz, timestamps_s, *, space='world', parents=None):
    """Shortest-arc angular velocity, then vector acceleration, in degrees.

    Parent-local derives q_parent^-1*q_child from WORLD input quaternions.
    Scalar angular-speed differences are not angular acceleration.
    """
    info = timebase(timestamps_s)
    q = np.asarray(quaternions_wxyz, dtype=float)
    if q.ndim < 2 or q.shape[-1] != 4 or len(q) != info['frames'] or not np.isfinite(q).all():
        raise ValueError('Expected finite [frames,...,4] world quaternions')
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    if np.any(norm < 1e-10):
        raise ValueError('Zero quaternion has no orientation')
    q = q/norm
    if space == 'parent_local':
        if q.ndim != 3 or parents is None or len(parents) != q.shape[1]:
            raise ValueError('Parent-local requires [frames,joints,4] and one parent per joint')
        local = q.copy()
        for child, parent in enumerate(parents):
            if parent < -1 or parent >= q.shape[1] or parent == child:
                raise ValueError('Invalid parent index')
            if parent >= 0:
                local[:, child] = _multiply(_inverse(q[:, parent]), q[:, child])
        q = local
    elif space != 'world':
        raise ValueError('Rotation space must be world or parent_local')
    delta = _multiply(q[1:], _inverse(q[:-1]))
    delta *= np.where(delta[..., :1] < 0, -1., 1.)
    length = np.linalg.norm(delta[..., 1:], axis=-1, keepdims=True)
    angle = 2*np.arctan2(length, np.clip(delta[..., :1], 0, 1))
    vector = delta[..., 1:]*np.divide(angle, length, out=np.full_like(length, 2.), where=length > 1e-12)
    dt = np.diff(np.asarray(timestamps_s, dtype=float)).reshape((-1,)+(1,)*(vector.ndim-1))
    velocity = np.degrees(vector/dt)
    vt = (np.asarray(timestamps_s)[1:]+np.asarray(timestamps_s)[:-1])/2
    acceleration, at = _difference(velocity, vt)
    return {'space': space, 'timebase': info, 'velocity_times_s': vt, 'acceleration_times_s': at,
            'angular_velocity_deg_s': velocity, 'angular_acceleration_deg_s2': acceleration,
            'angular_speed_deg_s': np.linalg.norm(velocity, axis=-1),
            'angular_acceleration_norm_deg_s2': np.linalg.norm(acceleration, axis=-1)}


def interior_angle(a, vertex, b):
    a, b = np.asarray(a, dtype=float)-vertex, np.asarray(b, dtype=float)-vertex
    length = np.linalg.norm(a, axis=-1)*np.linalg.norm(b, axis=-1)
    cosine = np.divide(np.sum(a*b, axis=-1), length, out=np.full_like(length, np.nan), where=length > 1e-10)
    return np.degrees(np.arccos(np.clip(cosine, -1, 1)))


def knee_angles(joints_world_m):
    """Motion-v1 first 22 joint heads; straight knee = 180 degrees."""
    joints = np.asarray(joints_world_m, dtype=float)
    if joints.ndim != 3 or joints.shape[1] < 22 or joints.shape[2] != 3:
        raise ValueError('Expected [frames,22+,3] world joint heads')
    return np.stack([interior_angle(joints[:, h], joints[:, h+1], joints[:, h+2]) for h in (14, 18)], axis=-1)


def knee_budget(before_world_m, after_world_m, *, frame_mask=None, p95_limit_deg=3., max_limit_deg=8.):
    before, after = knee_angles(before_world_m), knee_angles(after_world_m)
    if before.shape != after.shape:
        raise ValueError('Before/after knee sample counts differ')
    mask = np.ones(len(before), bool) if frame_mask is None else np.asarray(frame_mask, dtype=bool)
    if mask.shape != (len(before),):
        raise ValueError('Expected a candidate-independent frame mask')
    rows = []
    for side in range(2):
        value = statistics(abs(after[mask, side]-before[mask, side]))
        passed = value['samples'] == int(mask.sum()) and value['samples'] > 0
        passed = passed and value['p95'] <= p95_limit_deg and value['max'] <= max_limit_deg
        rows.append({'side': ('left', 'right')[side], **value, 'passed': bool(passed)})
    return {'units': 'degrees', 'straight_knee_deg': 180., 'p95_limit_deg': p95_limit_deg,
            'max_limit_deg': max_limit_deg, 'sides': rows, 'passed': all(r['passed'] for r in rows)}


def foot_metrics(material_center_world_m, minimum_world_z_m, timestamps_s, support_mask, *, floor_m=0.):
    """Fixed world-XY material displacement; support needs BOTH edge frames.

    Contact masks must be frozen source evidence shared by all candidates, not
    each candidate's own predicted contacts. No support yields missing metrics.
    """
    kin = linear_kinematics(material_center_world_m, timestamps_s)
    points = np.asarray(material_center_world_m, dtype=float)
    z, support = np.asarray(minimum_world_z_m, dtype=float), np.asarray(support_mask, dtype=bool)
    if points.ndim != 2 or z.shape != (len(points),) or support.shape != z.shape or not np.isfinite(z).all() or not np.isfinite(floor_m):
        raise ValueError('Expected one finite center, sole height and support flag per frame')
    valid = support[:-1] & support[1:]
    distance = np.linalg.norm(np.diff(points[:, :2], axis=0), axis=-1)
    height = z-float(floor_m)
    return {'space': 'world_XY/world_Z', 'timebase': kin['timebase'], 'floor_m': float(floor_m),
            'support_frames': int(support.sum()), 'support_edges': int(valid.sum()),
            'slip_cm_per_frame': statistics(distance[valid]*100),
            'slip_m_s': statistics(distance[valid]/np.diff(timestamps_s)[valid]),
            'minimum_height_cm': float(height.min()*100), 'penetration_depth_cm': statistics(np.maximum(0, -height)*100),
            'penetration_frames_below_minus_1_5cm': int((height < -.015).sum()),
            'support_height_cm': statistics(height[support]*100),
            'support_hover_cm': statistics(np.maximum(0, height[support])*100),
            'support_hover_frames_above_2cm': int((height[support] > .02).sum())}


def project_points(points_m, camera_rotation, camera_translation_m, intrinsics):
    """Project points ALREADY in the camera calibration's world coordinates.

    Caller owns a fixed target-to-source transform, identical for A-D; never
    independently fit each candidate. Points behind the camera are unknown.
    """
    points = np.asarray(points_m, dtype=float)
    rotation, translation, k = (np.asarray(x, dtype=float) for x in (camera_rotation, camera_translation_m, intrinsics))
    count = len(points)
    if points.ndim != 3 or points.shape[-1] != 3:
        raise ValueError('Expected [frames,joints,3] points')
    rotation = np.broadcast_to(rotation, (count, 3, 3))
    translation = np.broadcast_to(translation, (count, 3))
    k = np.broadcast_to(k, (count, 3, 3))
    camera = np.einsum('tij,tkj->tki', rotation, points)+translation[:, None]
    homogeneous = np.einsum('tij,tkj->tki', k, camera)
    valid = (camera[..., 2] > 1e-8) & np.isfinite(homogeneous).all(axis=-1)
    pixels = np.divide(homogeneous[..., :2], homogeneous[..., 2:],
                       out=np.full_like(homogeneous[..., :2], np.nan), where=valid[..., None])
    return pixels


def leg_shape_2d(pixels, *, indices=BODY_LEG_POINTS, confidence=None, min_confidence=.65, min_torso_px=20., min_hip_px=5.):
    """Apparent stance width and signed projected knee bend.

    Width = ankle separation / shoulder-to-hip midpoint length. Positive knee
    deviation points medially towards the other hip; negative is outward.
    This is a 2D image proxy, NOT medical valgus/varus or a 3D knee angle.
    """
    data = np.asarray(pixels, dtype=float)
    if data.ndim != 3 or data.shape[-1] != 2 or len(indices) != 8:
        raise ValueError('Expected [frames,joints,2] and eight semantic indices')
    chosen = data[:, indices]
    valid = np.isfinite(chosen).all(axis=(1, 2))
    if confidence is not None:
        confidence = np.asarray(confidence, dtype=float)
        if confidence.shape != data.shape[:2]:
            raise ValueError('Confidence shape must match pixel joints')
        valid &= np.isfinite(confidence[:, indices]).all(axis=1) & (confidence[:, indices] >= min_confidence).all(axis=1)
    hips, knees, ankles, shoulders = (chosen[:, i:i+2] for i in (0, 2, 4, 6))
    torso = np.linalg.norm(shoulders.mean(axis=1)-hips.mean(axis=1), axis=-1)
    hip_width = np.linalg.norm(hips[:, 1]-hips[:, 0], axis=-1)
    valid &= (torso >= min_torso_px) & (hip_width >= min_hip_px)
    medial = hips[:, ::-1]-hips
    medial /= np.maximum(hip_width[:, None, None], 1e-12)
    line = ankles-hips
    projection = np.divide(np.sum((knees-hips)*line, axis=-1), np.sum(line*line, axis=-1),
                           out=np.full(line.shape[:2], np.nan), where=np.sum(line*line, axis=-1) > 1e-10)
    offset = knees-hips-projection[..., None]*line
    signed = np.sum(offset*medial, axis=-1)
    angle = (180-interior_angle(hips, knees, ankles))*np.sign(signed)
    width = np.linalg.norm(ankles[:, 1]-ankles[:, 0], axis=-1)/np.maximum(torso, 1e-12)
    offset = signed/np.maximum(torso[:, None], 1e-12)
    valid &= np.isfinite(angle).all(axis=1) & np.isfinite(offset).all(axis=1)
    return {'valid': valid, 'stance_width_torso': np.where(valid, width, np.nan),
            'knee_medial_offset_torso': np.where(valid[:, None], offset, np.nan),
            'knee_medial_bend_deg': np.where(valid[:, None], angle, np.nan)}


def compare_leg_projection(baseline_pixels, candidate_pixels, observed_coco_xy, observed_confidence, *, numeric_tolerance=1e-6):
    """A and candidate use the same observation and INTERSECTION validity mask."""
    observed = leg_shape_2d(observed_coco_xy, indices=COCO_LEG_POINTS, confidence=observed_confidence)
    before, after = leg_shape_2d(baseline_pixels), leg_shape_2d(candidate_pixels)
    if len(before['valid']) != len(observed['valid']) or len(after['valid']) != len(observed['valid']):
        raise ValueError('Projection frame counts differ')
    valid = observed['valid'] & before['valid'] & after['valid']
    report = {'interpretation': '2D estimated keypoints; anatomy, occlusion and camera uncertainty remain',
              'common_valid_frames': int(valid.sum()), 'unknown_frames': int((~valid).sum()), 'metrics': {}}
    for key in ('stance_width_torso', 'knee_medial_offset_torso', 'knee_medial_bend_deg'):
        a = statistics(abs(before[key][valid]-observed[key][valid]))
        b = statistics(abs(after[key][valid]-observed[key][valid]))
        passed = a['samples'] > 0 and all(b[x] <= a[x]+numeric_tolerance for x in ('mean', 'p95'))
        row = {'baseline_absolute_error': a, 'candidate_absolute_error': b}
        if before[key].ndim == 2:
            row['sides'] = {}
            for index, side in enumerate(('left', 'right')):
                prior = statistics(abs(before[key][valid, index]-observed[key][valid, index]))
                current = statistics(abs(after[key][valid, index]-observed[key][valid, index]))
                side_pass = prior['samples'] > 0 and all(current[x] <= prior[x]+numeric_tolerance for x in ('mean', 'p95'))
                row['sides'][side] = {'baseline_absolute_error': prior, 'candidate_absolute_error': current,
                                      'status': 'REVIEW' if not prior['samples'] else 'PASS' if side_pass else 'FAIL'}
                passed = passed and side_pass
        row['status'] = 'REVIEW' if not a['samples'] else 'PASS' if passed else 'FAIL'
        report['metrics'][key] = row
    return report


def wrist_peak_comparison(baseline_speed, candidate_speed, speed_times_s, events, *, frame_seconds, half_window_s=.18):
    """Fixed source event windows; caller compares failure IDs to its baseline."""
    timebase(speed_times_s)
    before, after = np.asarray(baseline_speed, dtype=float), np.asarray(candidate_speed, dtype=float)
    times = np.asarray(speed_times_s, dtype=float)
    if before.shape != after.shape or before.shape != (len(times), 2) or not np.isfinite([before, after]).all() or frame_seconds <= 0:
        raise ValueError('Expected finite matching [speed_samples,2] wrist speeds')
    rows = []
    for event in events:
        side = ('left', 'right').index(event['side'])
        mask = np.flatnonzero(abs(times-event['time_s']) <= half_window_s)
        if not len(mask):
            rows.append({'event': event, 'status': 'REVIEW', 'reason': 'outside_sample_range'})
            continue
        ia, ib = (mask[np.argmax(value[mask, side])] for value in (before, after))
        a, b = float(before[ia, side]), float(after[ib, side])
        amplitude = .9*a <= b <= 1.15*a
        shift = float(times[ib]-times[ia])
        timing = abs(shift) <= frame_seconds+1e-8
        rows.append({'event': event, 'baseline_m_s': a, 'candidate_m_s': b,
                     'ratio': b/a if a > 1e-10 else None, 'time_shift_s': shift,
                     'amplitude_pass': amplitude, 'timing_pass': timing,
                     'status': 'REVIEW' if a < .1 else 'PASS' if amplitude and timing else 'FAIL'})
    return {'events': rows, 'failures': [r['event']['id'] for r in rows if r['status'] == 'FAIL'],
            'frame_seconds': float(frame_seconds), 'half_window_s': half_window_s}
