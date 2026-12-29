"""Measure per-part motion and bound source-relative assembly corrections."""

import numpy as np

# COCO witnesses for the 24 canonical world rotations. An endpoint and its
# attachment provide evidence of a rapid limb movement in the source.
_WITNESSES = (
    (5, 6, 11, 12), (11, 13), (12, 14), (5, 6, 11, 12), (13, 15), (14, 16),
    (5, 6, 11, 12), (15,), (16,), (5, 6, 11, 12), (15,), (16,),
    (0, 5, 6), (5, 7), (6, 8), (0, 1, 2, 3, 4), (5, 7), (6, 8),
    (7, 9), (8, 10), (9,), (10,), (9,), (10,),
)


def contiguous(indices):
    return np.split(np.arange(len(indices)), np.flatnonzero(np.diff(indices) != 1) + 1)


def lowpass(values, radius):
    """Symmetric triangular filter with edge extension within a continuous run."""
    if len(values) <= 1:
        return values.copy()
    pad = [(radius, radius), *([(0, 0)] * (values.ndim - 1))]
    weights = radius + 1 - np.abs(np.arange(-radius, radius + 1))
    samples = np.pad(values, pad, mode='edge')
    windows = np.lib.stride_tricks.sliding_window_view(samples, len(weights), axis=0)
    return windows @ (weights / weights.sum())


def _rotvec(matrices):
    skew = np.stack((matrices[..., 2, 1] - matrices[..., 1, 2],
                     matrices[..., 0, 2] - matrices[..., 2, 0],
                     matrices[..., 1, 0] - matrices[..., 0, 1]), axis=-1) * .5
    sine = np.linalg.norm(skew, axis=-1)
    cosine = (np.trace(matrices, axis1=-2, axis2=-1) - 1.) * .5
    angle = np.arctan2(sine, cosine)
    vector = skew * np.divide(angle, sine, out=np.ones_like(angle), where=sine > 1.e-8)[..., None]
    # Near 180 degrees the antisymmetric part cannot determine a stable axis.
    half_turn = (cosine < 0.) & (sine < 1.e-5)
    if np.any(half_turn):
        subset = matrices[half_turn]
        _, axes = np.linalg.eigh((subset + subset.swapaxes(-1, -2)) * .5)
        axis = axes[..., -1]
        sign = np.where(np.sum(axis * skew[half_turn], axis=-1) < 0, -1., 1.)
        vector[half_turn] = axis * (sign * angle[half_turn])[..., None]
    return vector


def source_rapid(indices, points, size, fps):
    """Exempt witnessed rapid motion, excluding one-frame detector spikes."""
    rapid = np.zeros((len(indices), len(_WITNESSES)), dtype=bool)
    visible = ((points[..., 2] >= .65) & np.isfinite(points).all(axis=-1)
               & (points[..., :2] >= 0).all(axis=-1)
               & (points[..., :2] < size).all(axis=-1))
    for run in contiguous(indices):
        if len(run) < 3:
            continue
        xy = points[run, :, :2]
        velocity = np.diff(xy, axis=0)
        speed = np.linalg.norm(velocity, axis=-1)
        fast = (speed[:-1] > .0125 * size[1] * 30 / fps) & (speed[1:] > .0125 * size[1] * 30 / fps)
        coherent = (velocity[:-1] * velocity[1:]).sum(axis=-1) > 0
        evidence = fast & coherent & visible[run[:-2]] & visible[run[1:-1]] & visible[run[2:]]
        for joint, witnesses in enumerate(_WITNESSES):
            rapid[run[1:-1], joint] = np.any(evidence[:, witnesses], axis=1)
    return rapid


def _rms(total, counts):
    return np.sqrt(np.divide(total, counts, out=np.zeros_like(total), where=counts > 0))


def jitter(rotations, roots, indices, rapid=None):
    """Five-exposure high-pass rotation-vector and root velocity RMS."""
    rapid = np.zeros(rotations.shape[:2], dtype=bool) if rapid is None else rapid
    total = np.zeros(rotations.shape[1])
    counts = np.zeros_like(total)
    root_total = root_count = 0
    for run in contiguous(indices):
        if len(run) < 3:
            continue
        r = rotations[run].astype(float)
        velocity = np.degrees(_rotvec(r[:-1].swapaxes(-1, -2) @ r[1:]))
        delta = np.diff(roots[run], axis=0)
        weights = np.ones(5) / 5
        smooth = lambda values: np.lib.stride_tricks.sliding_window_view(
            np.pad(values, [(2, 2), *([(0, 0)] * (values.ndim - 1))], mode='edge'), 5, axis=0) @ weights
        include = ~(rapid[run[1:]] | rapid[run[:-1]])
        include_root = include[:, 0]
        total += np.sum(((velocity - smooth(velocity)) ** 2).sum(axis=-1) * include, axis=0)
        counts += include.sum(axis=0)
        root_total += ((delta - smooth(delta)) ** 2).sum(axis=-1)[include_root].sum()
        root_count += include_root.sum()
    return _rms(total, counts), float(np.sqrt(root_total / max(1, root_count)))


def smooth_offsets(before, after, old_root, new_root, indices, rapid, radius):
    """Smooth a world-space pose delta and keep measured fast exposures intact."""
    rotation = after.copy()
    root = new_root.copy()
    delta = after @ before.swapaxes(-1, -2)
    active = np.any(np.abs(after - before) > 1.e-6, axis=(0, 2, 3))
    for run in contiguous(indices):
        if not len(run):
            continue
        rows = np.ix_(run, np.flatnonzero(active))
        if np.any(active):
            mean = lowpass(delta[rows], radius)
            left, _, right = np.linalg.svd(mean)
            left[..., :, -1] *= np.linalg.det(left @ right)[..., None]
            filtered = (left @ right) @ before[rows]
            rotation[rows] = np.where(rapid[rows][..., None, None], after[rows], filtered)
        filtered_root = old_root[run] + lowpass(new_root[run] - old_root[run], radius)
        root[run] = np.where(rapid[run, 0, None], new_root[run], filtered_root)
    return rotation, root


def constrain(before, after, old_root, new_root, indices, rapid, baseline, fps, projection_passes):
    """Keep a filtered correction only when it passes angular and image limits."""
    raw = jitter(after, new_root, indices, rapid)
    prior = jitter(before, old_root, indices, rapid)
    limit = baseline[0] * 1.5 + .1
    root_limit = baseline[1] * 1.5 + .001
    radius = max(1, int(np.ceil(.125 * fps)))
    # A prior change that already improved a failing part can be kept while
    # trying a later repair. It remains flagged at final measurement.
    cap = np.maximum(limit, prior[0])
    root_cap = max(root_limit, prior[1])
    for strength in (1, 2):
        rotation, root = smooth_offsets(before, after, old_root, new_root, indices, rapid, radius * strength)
        measured = jitter(rotation, root, indices, rapid)
        over = measured[0] > cap + 1.e-6
        over_root = measured[1] > root_cap + 1.e-7
        if not (over.any() or over_root) and projection_passes(rotation, root):
            return rotation, root, raw, measured, 'filtered' if strength == 1 else 'filtered_again', [], False
    rotation[:, over] = before[:, over]
    if over_root:
        root = old_root
    rejected = np.flatnonzero(over).tolist()
    if not projection_passes(rotation, root):
        return before, old_root, raw, prior, 'reverted_projection', rejected, bool(over_root)
    return rotation, root, raw, jitter(rotation, root, indices, rapid), 'reverted_parts', rejected, bool(over_root)
