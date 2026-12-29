"""Stabilize cached finger rotations without inventing hand observations.

Detector observations stay in the original cache. Only the Motion conversion
uses this filter; body inference and hand detection do not need to run again.
"""
import numpy as np


VERSION = 'finger-temporal-v1'
_SMOOTH_SECONDS = .04
_TRANSITION_SECONDS = .167


def _angle(a, b):
    return 2 * np.arccos(np.clip(abs(np.dot(a, b)), 0., 1.))


def _slerp(a, b, weight):
    if np.dot(a, b) < 0:
        b = -b
    dot = np.clip(np.dot(a, b), -1., 1.)
    if dot > .9995:
        value = a * (1 - weight) + b * weight
    else:
        angle = np.arccos(dot)
        value = (np.sin((1 - weight) * angle) * a + np.sin(weight * angle) * b) / np.sin(angle)
    return value / np.linalg.norm(value)


def _runs(mask):
    edges = np.diff(np.r_[False, mask, False].astype(np.int8))
    return zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))


def stabilize(quaternions, rotation_valid, timestamps):
    """Return filtered wxyz rotations, playable validity, and an audit report.

    An observed island shorter than 0.067 seconds cannot establish a gesture,
    so its rotation is relaxed. Coherent motion (including fast motion) is left
    alone. No filter crosses an unknown interval. Short transitions into those
    intervals are explicitly inferred, never new observed/confident samples.
    """
    source = np.asarray(quaternions)
    valid = np.asarray(rotation_valid, dtype=bool)
    times = np.asarray(timestamps, dtype=np.float64)
    if (source.ndim != 3 or source.shape[-1] != 4 or valid.shape != source.shape[:2]
            or times.shape != (len(source),) or not len(source)
            or not np.isfinite(source).all() or not np.isfinite(times).all()
            or np.any(np.diff(times) <= 0)):
        raise ValueError('Invalid frame-aligned finger rotations')
    norms = np.linalg.norm(source, axis=-1)
    if np.any(norms < 1e-8):
        raise ValueError('Degenerate finger quaternion')
    result = source.astype(np.float64, copy=True) / norms[..., None]
    output_valid = valid.copy()
    identity = np.array([1., 0., 0., 0.])
    result[~valid] = identity
    report = {'algorithm': VERSION, 'smooth_seconds': _SMOOTH_SECONDS,
              'transition_max_seconds': _TRANSITION_SECONDS,
              'spike_channel_frames': 0, 'isolated_channel_frames': 0,
              'smoothed_channel_frames': 0, 'transition_channel_frames': 0,
              'observations_changed': False, 'confidence_changed': False,
              'static_pose_bypass': len(source) == 1}
    if len(source) == 1:
        return source.copy(), output_valid, report
    sample_seconds = float(np.median(np.diff(times)))
    for joint in range(source.shape[1]):
        for start, stop in _runs(valid[:, joint]):
            count = int(stop - start)
            # A one/two-frame detection flash surrounded by missing data must
            # not repeatedly open and close the hand. A short whole clip is
            # retained; this rule concerns intermittent detector islands.
            if (start > 0 or stop < len(source)) and times[stop - 1] - times[start] < .067 - sample_seconds:
                result[start:stop, joint] = identity
                report['isolated_channel_frames'] += count
                continue
            before = result[start:stop, joint].copy()
            for index in range(1, count - 1):
                left, current, right = before[index - 1:index + 2]
                if (min(_angle(left, current), _angle(current, right)) > np.deg2rad(45)
                        and _angle(left, right) < np.deg2rad(35)):
                    frame = start + index
                    weight = (times[frame] - times[frame - 1]) / (times[frame + 1] - times[frame - 1])
                    result[frame, joint] = _slerp(left, right, weight)
                    report['spike_channel_frames'] += 1
            before = result[start:stop, joint].copy()
            # Constant angular velocity has zero midpoint residual, whatever
            # its speed. Do not turn a reliable quick gesture into slow motion.
            residuals = []
            for index in range(1, count - 1):
                frame = start + index
                weight = (times[frame] - times[frame - 1]) / (times[frame + 1] - times[frame - 1])
                residuals.append(_angle(before[index], _slerp(before[index - 1], before[index + 1], weight)))
            if not residuals or max(residuals) <= np.deg2rad(10):
                continue
            # Both passes use timestamps, not a frame-count smoothing strength.
            # This removes frame-to-frame detector noise without a causal lag.
            for frame in range(start + 1, stop):
                alpha = 1 - np.exp(-(times[frame] - times[frame - 1]) / _SMOOTH_SECONDS)
                result[frame, joint] = _slerp(result[frame - 1, joint], result[frame, joint], alpha)
            for frame in range(stop - 2, start - 1, -1):
                alpha = 1 - np.exp(-(times[frame + 1] - times[frame]) / _SMOOTH_SECONDS)
                result[frame, joint] = _slerp(result[frame + 1, joint], result[frame, joint], alpha)
            report['smoothed_channel_frames'] += count
        # Fade a fixed endpoint through missing frames. Fading each changing
        # observed quaternion toward rest instead can introduce an antipodal
        # flip and unnecessarily weaken an otherwise visible gesture.
        for start, stop in _runs(~valid[:, joint]):
            left, right = start - 1, stop
            have_left, have_right = left >= 0, right < len(source)
            if not have_left and not have_right:
                continue
            duration = _TRANSITION_SECONDS
            if have_left and have_right:
                duration = min(duration, (times[right] - times[left]) / 2)
            for frame in range(start, stop):
                left_distance = times[frame] - times[left] if have_left else float('inf')
                right_distance = times[right] - times[frame] if have_right else float('inf')
                distance = min(left_distance, right_distance)
                if distance >= duration - 1e-8:
                    continue
                endpoint = left if left_distance <= right_distance else right
                if _angle(result[endpoint, joint], identity) < 1e-6:
                    continue
                weight = np.clip(1 - distance / duration, 0., 1.)
                weight = weight * weight * (3 - 2 * weight)
                result[frame, joint] = _slerp(identity, result[endpoint, joint], weight)
                output_valid[frame, joint] = True
                report['transition_channel_frames'] += 1
    result[~output_valid] = identity
    return result.astype(np.result_type(source.dtype, np.float32)), output_valid, report
