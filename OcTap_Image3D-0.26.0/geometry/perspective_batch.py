"""Equivalent bounded batches for the original single-face search gates.

Candidate order, tolerances and the 97 edge samples match the scalar path.
No scene state or persistent input cache is retained by this module.
"""
import numpy as np
from .cutout import points_in_domain


def sample_pair(first, second, x, y):
    """The original bilinear formula, sharing coordinates across gradients."""
    h, w = first.shape
    x, y = np.clip(x, 0., w-1.), np.clip(y, 0., h-1.)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    x1, y1 = np.minimum(x0+1, w-1), np.minimum(y0+1, h-1)
    tx, ty = x-x0, y-y0
    i00, i01, i10, i11 = y0*w+x0, y0*w+x1, y1*w+x0, y1*w+x1
    return tuple((1.-ty)*((1.-tx)*array[i00]+tx*array[i01])
                 +ty*((1.-tx)*array[i10]+tx*array[i11])
                 for array in (first.ravel(), second.ravel()))


def contains_quads(path, quads):
    """Exact polygon-boundary test for many convex CCW quads at once."""
    from .perspective import _cross
    path, quads = np.asarray(path, float), np.asarray(quads, float)
    starts, steps = path, np.roll(path, -1, axis=0)-path
    low = np.zeros((len(quads), len(path)))
    high = np.ones_like(low)
    possible = np.ones(low.shape, bool)
    for index in range(4):
        a, b = quads[:, index], quads[:, (index+1) % 4]
        edge = b-a
        length = np.linalg.norm(edge, axis=1)[:, None]
        distance = _cross(edge[:, None], starts[None]-a[:, None])/length
        delta = _cross(edge[:, None], steps[None])/length
        rising, falling = delta > 1e-14, delta < -1e-14
        parallel = ~(rising | falling)
        possible[parallel] &= distance[parallel] > 1e-10
        low[rising] = np.maximum(low[rising], (1e-10-distance[rising])/delta[rising])
        high[falling] = np.minimum(high[falling], (1e-10-distance[falling])/delta[falling])
    cut = np.any(possible & (high-low > 1e-12), axis=1)
    return ~cut & points_in_domain(quads.mean(axis=1), [path])


def candidate_quads(gx, gy, mask, lines, local_path, rect, path, thresholds):
    """Return accepted (quad, score) in input order; batches are at most 512."""
    from .perspective import _cross, _sample
    lines = np.asarray(lines, float)
    thresholds = np.asarray(thresholds, float)
    if not len(lines):
        return []
    if len(lines) > 512:
        raise ValueError('单面候选批次超过上限')
    h, w = mask.shape
    crossed = np.cross(lines, np.roll(lines, -1, axis=1))
    valid = np.all(abs(crossed[:, :, 2]) >= 1e-8, axis=1)
    pixels = crossed[:, :, :2]/np.where(abs(crossed[:, :, 2:]) >= 1e-8,
                                       crossed[:, :, 2:], 1.)
    corners = (pixels+.5)/(w, h)
    lo, hi = np.min(local_path, axis=0), np.max(local_path, axis=0)
    tolerance = 2./np.asarray((w, h))
    valid &= ~np.any((corners < lo-tolerance) | (corners > hi+tolerance), axis=(1, 2))
    quads = corners*rect[2:]+rect[:2]
    valid &= np.isfinite(quads).all(axis=(1, 2)) & ~np.any((quads < 0.) | (quads > 1.), axis=(1, 2))
    edges = np.roll(quads, -1, axis=1)-quads
    lengths = np.linalg.norm(edges, axis=2)
    turns = _cross(edges, np.roll(edges, -1, axis=1))
    valid &= (lengths.min(axis=1) >= 1e-5)
    valid &= np.all(turns > 1e-8, axis=1) | np.all(turns < -1e-8, axis=1)
    area = abs(np.sum(_cross(quads, np.roll(quads, -1, axis=1)), axis=1))/2.
    extent = np.ptp(quads, axis=1)
    valid &= (area >= 1e-6) & (area/np.maximum(np.prod(extent, axis=1), 1e-12) >= .12)
    valid &= np.min(abs(turns)/np.maximum(lengths*np.roll(lengths, -1, axis=1), 1e-30), axis=1) >= .08
    path_area = abs(float(np.sum(_cross(path, np.roll(path, -1, axis=0)))))/2.
    ratio = area/max(path_area, 1e-12)
    valid &= (ratio >= .20) & (ratio <= 1.03)
    if not valid.any():
        return []
    quads, pixels, lines, thresholds, turns = (value[valid] for value in (quads, pixels, lines, thresholds, turns))
    quads = np.where((turns[:, 0] < 0)[:, None, None], quads[:, ::-1], quads)
    midpoint = (quads+np.roll(quads, -1, axis=1))*.5
    bottom = np.argmin(midpoint[:, :, 1], axis=1)
    order = (np.arange(4)[None]+bottom[:, None]) % 4
    quads = np.take_along_axis(quads, order[:, :, None], axis=1)
    valid = contains_quads(path, quads)
    if not valid.any():
        return []
    quads, pixels, lines, thresholds = (value[valid] for value in (quads, pixels, lines, thresholds))
    normal = lines[:, :, :2]/np.linalg.norm(lines[:, :, :2], axis=2)[:, :, None]
    t = np.linspace(.06, .94, 97)[None, None, :, None]
    # Intersection i joins line i and i+1, so line i runs from i-1 to i.
    start, end = np.roll(pixels, 1, axis=1), pixels
    points = start[:, :, None]*(1.-t)+end[:, :, None]*t
    responses = []
    for shift in (-1., 0., 1.):
        shifted = points+shift*normal[:, :, None]
        dx, dy = sample_pair(gx, gy, shifted[..., 0], shifted[..., 1])
        responses.append(abs(dx*normal[:, :, 0, None]+dy*normal[:, :, 1, None]))
    strength = np.maximum.reduce(responses)
    supported = (strength >= thresholds[:, :, None]) & (_sample(mask.astype(float), points[..., 0], points[..., 1]) > .25)
    coverage = np.mean(supported, axis=2)
    indices = np.arange(97)
    previous_support = np.maximum.accumulate(np.where(supported, indices, -1), axis=2)
    longest_gap = np.max(indices-previous_support, axis=2)
    valid = np.all((coverage >= .68) & (longest_gap <= .24*97), axis=1)
    return [(quad, float(score)) for quad, score in zip(quads[valid], coverage[valid].min(axis=1))]
