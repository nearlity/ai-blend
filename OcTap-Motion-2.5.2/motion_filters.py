"""Time-aware motion filters, without Blender or AI runtime dependencies.

One Euro formulation: Casiez, Roussel and Vogel, CHI 2012,
https://gery.casiez.net/1euro/ . Quaternion interpolation follows the shortest
geodesic; quaternion component signs are not interpreted as motion.
"""
from __future__ import annotations

import math
import numpy as np


def cubic_resample(values, timestamps, sample_times, *, quaternion=False):
    """C1 Hermite resampling with bounded endpoints and exact source samples.

    Quaternion signs are unrolled before estimating derivatives. Their tangents
    are projected onto the unit sphere and output is normalized. This is a local
    quaternion-component spline, not a smoothing filter or extrapolation policy.
    Arbitrary channel dimensions are allowed; quaternion's last dimension is 4.
    """
    data = np.asarray(values, dtype=np.float64)
    times = np.asarray(timestamps, dtype=np.float64)
    samples = np.asarray(sample_times, dtype=np.float64)
    if data.ndim < 2 or times.shape != (len(data),) or samples.ndim != 1 or not len(data):
        raise ValueError('Expected nonempty values, source times and sample times')
    if not np.isfinite(data).all() or not np.isfinite(times).all() or not np.isfinite(samples).all():
        raise ValueError('Resampling values and times must be finite')
    if np.any(np.diff(times) <= 0) or np.any(np.diff(samples) < 0):
        raise ValueError('Source times must increase and samples must not decrease')
    if len(samples) and (samples[0] < times[0]-1e-10 or samples[-1] > times[-1]+1e-10):
        raise ValueError('Resampling cannot extrapolate beyond the source interval')
    data = data.copy()
    if quaternion:
        norms = np.linalg.norm(data, axis=-1, keepdims=True)
        if data.shape[-1] != 4 or np.any(norms < 1e-8):
            raise ValueError('Expected nonzero wxyz quaternions')
        data /= norms
        for row in range(1, len(data)):
            signs = np.where(np.sum(data[row]*data[row-1], axis=-1, keepdims=True) < 0, -1., 1.)
            data[row] *= signs
    if len(data) == 1:
        return np.repeat(data, len(samples), axis=0)
    shape = (-1,) + (1,)*(data.ndim-1)
    dt = np.diff(times)
    slopes = np.diff(data, axis=0)/dt.reshape(shape)
    tangent = np.empty_like(data)
    tangent[0], tangent[-1] = slopes[0], slopes[-1]
    if len(data) > 2:
        tangent[1:-1] = (slopes[:-1]*dt[1:].reshape(shape) + slopes[1:]*dt[:-1].reshape(shape))/(dt[:-1]+dt[1:]).reshape(shape)
    if quaternion:
        tangent -= data*np.sum(tangent*data,axis=-1,keepdims=True)
    segment = np.clip(np.searchsorted(times, samples, side='right')-1, 0, len(times)-2)
    span = (times[segment+1]-times[segment]).reshape(shape)
    u = np.clip((samples-times[segment])/(times[segment+1]-times[segment]), 0, 1).reshape(shape)
    result = ((2*u**3-3*u**2+1)*data[segment] + (u**3-2*u**2+u)*span*tangent[segment]
              + (-2*u**3+3*u**2)*data[segment+1] + (u**3-u**2)*span*tangent[segment+1])
    if quaternion:
        norm = np.linalg.norm(result,axis=-1,keepdims=True)
        if np.any(norm < 1e-8):
            raise ValueError('Quaternion spline became degenerate')
        result /= norm
    return result


def _alpha(cutoff, dt):
    return 1.0 / (1.0 + 1.0 / (2.0 * math.pi * cutoff * dt))


def one_euro(values, timestamps, *, strength=.3, quaternion=False):
    values = np.asarray(values, dtype=np.float64)
    times = np.asarray(timestamps, dtype=np.float64)
    if values.ndim != 2 or times.shape != (len(values),) or not len(values):
        raise ValueError('Expected nonempty [frames, components] and [frames] arrays')
    if not np.isfinite(values).all() or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError('Motion and strictly increasing timestamps must be finite')
    if not math.isfinite(strength) or not 0 <= strength <= 1:
        raise ValueError('Smoothing strength must be in [0, 1]')
    data = values.copy()
    if quaternion:
        if data.shape[1] != 4 or np.any(np.linalg.norm(data, axis=1) < 1e-8):
            raise ValueError('Expected nonzero wxyz quaternions')
        data /= np.linalg.norm(data, axis=1)[:, None]
        for i in range(1, len(data)):
            if np.dot(data[i], data[i-1]) < 0:
                data[i] *= -1
    if strength == 0 or len(data) == 1:
        return data
    result = data.copy()
    velocity = 0.
    minimum = .8 + 7.2 * (1. - strength)
    for i in range(1, len(data)):
        dt = times[i] - times[i-1]
        if quaternion:
            speed = 2 * math.acos(float(np.clip(abs(np.dot(data[i], data[i-1])), 0, 1))) / dt
        else:
            speed = np.linalg.norm(data[i] - data[i-1]) / dt
        a_derivative = _alpha(1., dt)
        velocity = velocity + a_derivative * (speed - velocity)
        alpha = _alpha(minimum + 2. * velocity, dt)
        previous, current = result[i-1], data[i]
        if quaternion:
            dot = float(np.dot(previous, current))
            if dot < 0:
                current, dot = -current, -dot
            angle = math.acos(min(dot, 1.))
            if angle > 1e-5:
                result[i] = (math.sin((1-alpha)*angle)*previous + math.sin(alpha*angle)*current) / math.sin(angle)
            else:
                result[i] = previous + alpha * (current-previous)
            result[i] /= np.linalg.norm(result[i])
        else:
            result[i] = previous + alpha * (current-previous)
    return result


def contact_segments(points, timestamps, *, height, floor=None):
    """Conservative estimated contacts with eased boundaries; never ground truth.

    Points are world-space heel/forefoot positions, [T, 2, 3]. Thresholds scale
    with character height. A sustained low/slow pair is required for full lock.
    Returns (start, stop_exclusive, anchors, per-frame weights) per segment.
    """
    points = np.asarray(points, dtype=np.float64)
    times = np.asarray(timestamps, dtype=np.float64)
    if points.shape != (len(times), 2, 3) or len(times) < 2:
        return []
    if height <= 0 or not np.isfinite(points).all() or np.any(np.diff(times) <= 0):
        raise ValueError('Invalid contact trajectory')
    floor = float(np.percentile(points[..., 2], 2)) if floor is None else float(floor)
    step_speed = np.linalg.norm(np.diff(points, axis=0), axis=2) / np.diff(times)[:, None]
    speed = np.maximum(np.vstack((step_speed[:1], step_speed)), np.vstack((step_speed, step_speed[-1:])))
    low = np.max(points[..., 2] - floor, axis=1) < height * .025
    slow = np.max(speed, axis=1) < height * .14
    mask = low & slow
    results, start = [], None
    for i in range(len(times) + 1):
        active = i < len(times) and mask[i]
        if active and start is None:
            start = i
        if not active and start is not None:
            stop = i
            if stop-start >= 3 and times[stop-1]-times[start] >= .06:
                # Use the middle to avoid a transient contact at touchdown.
                anchors = np.median(points[start:stop], axis=0)
                elapsed = times[start:stop] - times[start]
                remaining = times[stop-1] - times[start:stop]
                fade = np.clip(np.minimum(elapsed, remaining) / .10, 0, 1)
                weights = fade * fade * (3 - 2 * fade)
                results.append((start, stop, anchors, weights))
            start = None
    return results
