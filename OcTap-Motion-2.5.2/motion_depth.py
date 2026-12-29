"""Optional fixed-camera root-depth filtering and renewed contact evidence.

Only canonical Y root translation is filtered. Body rotations, X/Z translation,
timestamps and finger channels retain their exact source values. New root motion
requires new contact labels/anchors; this module does not silently alter leg IK.
"""
from __future__ import annotations

import copy
import numpy as np
from scipy.signal import butter, sosfiltfilt
from scipy.spatial.transform import Rotation

try:
    from . import motion_smplx
except ImportError:
    import motion_smplx

VERSION = 'root-depth-1'


def parameters(enabled=False, cutoff_hz=3.0, *, static_camera=True, static_pose=False):
    cutoff = float(cutoff_hz)
    if not np.isfinite(cutoff) or cutoff <= 0:
        raise ValueError('根纵深稳定截止频率必须大于零。')
    if enabled and not static_camera and not static_pose:
        raise ValueError('根纵深稳定仅支持固定机位视频。')
    return {'enabled': bool(enabled and not static_pose), 'cutoff_hz': cutoff,
            'order': 2, 'version': VERSION, 'axis': 'canonical Y',
            'phase': 'zero', 'static_camera': bool(static_camera)}


def apply(metadata, arrays, evidence, *, enabled=False, cutoff_hz=3.0,
          static_camera=True, static_pose=False):
    """Return metadata, arrays and contact evidence without changing inputs."""
    options = parameters(enabled, cutoff_hz, static_camera=static_camera, static_pose=static_pose)
    document = copy.deepcopy(metadata)
    document.setdefault('processing', {})['depth_stabilization'] = dict(options)
    if not options['enabled']:
        return document, arrays, evidence
    times = np.asarray(arrays['timestamps_s'], dtype=np.float64)
    if len(times) < 3:
        raise ValueError('根纵深稳定至少需要三帧。')
    dt = np.diff(times)
    if np.any(dt <= 0) or not np.allclose(dt, np.median(dt), rtol=1e-6, atol=1e-9):
        raise ValueError('根纵深稳定需要均匀采样时间轴。')
    fps = 1.0 / float(np.median(dt))
    if options['cutoff_hz'] >= fps / 2:
        raise ValueError('根纵深稳定截止频率必须低于采样频率的一半。')
    result = {name: values.copy() for name, values in arrays.items()}
    sos = butter(options['order'], options['cutoff_hz'], fs=fps, output='sos')
    result['root_position_m'][:, 1] = sosfiltfilt(sos,
        np.asarray(arrays['root_position_m'][:, 1], dtype=np.float64),
        padlen=min(9, len(times)-1)).astype(arrays['root_position_m'].dtype)
    displacement = result['root_position_m'] - arrays['root_position_m']
    if 'joints_world_m' in result:
        result['joints_world_m'] += displacement[:, None]
    q = result['delta_world_quat'][:, :22]
    rotations = Rotation.from_quat(q[..., [1, 2, 3, 0]].reshape(-1, 4)).as_matrix().reshape(len(q), 22, 3, 3)
    contact = motion_smplx.contact_evidence(rotations, result['root_position_m'],
        result['reference_positions_m'], times, evidence['static_probability'], evidence['kp2d'], static_camera)
    result['foot_contacts'][:] = -1
    result['foot_anchors_m'][:] = 0
    result['foot_anchor_valid'][:] = False
    if contact['floor_m'] is not None:
        result['foot_contacts'][:] = contact['static'].reshape(len(times), 4).astype(np.int8)
        for side, marker, start, stop in contact['segments']:
            channel = side * 2 + marker
            anchor = contact['points'][start, side, marker].copy()
            anchor[2] = contact['floor_m']
            result['foot_anchors_m'][start:stop, channel] = anchor
            result['foot_anchor_valid'][start:stop, channel] = True
    updated_evidence = dict(evidence, contact_mask=contact['static'], floor_m=contact['floor_m'])
    report = document['processing']['depth_stabilization']
    report.update(sample_rate_hz=fps, contact_policy='reestimated_from_filtered_trajectory',
        anchor_segments=len(contact['segments']), floor_m=contact['floor_m'],
        body_rotations_unchanged=True, x_z_unchanged=True, timing_unchanged=True,
        leg_ik_reapplied=False, max_depth_change_m=float(np.max(np.abs(displacement[:, 1]))))
    return document, result, updated_evidence
