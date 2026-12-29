"""Per-control sparse curve fitting in source time, without a Blender dependency."""
import numpy as np


def key_stats(times, fps, first, last):
    """Count unique controller times separately from component key points."""
    ts = np.unique(np.asarray(list(times), dtype=float))
    ticks = np.rint(ts[np.abs(ts - np.rint(ts)) < 1.e-5]).astype(int)
    ticks = np.unique(ticks)
    runs = np.split(ticks, np.flatnonzero(np.diff(ticks) != 1) + 1)
    longest = max(runs, key=len)
    return dict(count=int(len(ts)), per_second=round(len(ts)*fps/max(1., last-first+1.), 4),
                longest_run=int(len(longest)),
                longest_range=[int(longest[0]), int(longest[-1])] if len(longest) else [])


def hold_edges(times, values, tolerance, fps):
    """Only anchor a sustained rest. Don't interpret low-amplitude jitter as intent."""
    if len(times) < 3:
        return set()
    v = np.asarray(values, dtype=float)
    threshold = np.broadcast_to(np.asarray(tolerance), v.shape[1:]) * .12
    still = np.all(np.abs(np.diff(v, axis=0)) <= threshold, axis=1)
    edges = np.flatnonzero(np.diff(np.r_[False, still, False])).reshape(-1, 2)
    return {float(times[k]) for a, b in edges if times[b]-times[a] >= max(2., .09*fps)
            and np.all(np.ptp(v[a:b+1], axis=0) <= threshold*2) for k in (a, b)}


def _slopes(t, y):
    """Shape-preserving Hermite derivatives, including zero speed on both sides of a hold."""
    h = np.diff(t)[:, None]
    d = np.diff(y, axis=0) / h
    m = np.zeros_like(y)
    left, right = d[:-1], d[1:]
    a, b = 2*h[1:] + h[:-1], h[1:] + 2*h[:-1]
    np.divide((a+b)*left*right, a*right+b*left, out=m[1:-1], where=left*right > 0)
    for i, j in ((0, 1), (-1, -2)):
        edge = ((2*h[i]+h[j])*d[i]-h[i]*d[j]) / (h[i]+h[j])
        m[i] = np.sign(d[i])*np.clip(edge*np.sign(d[i]), 0., 3.*np.abs(d[i]))
    return m


def fit(times, values, tolerances, pinned=(), *, linear=False):
    """Fit one transform. Returns source indices, slopes at all inputs and linear index pairs.

    Try monotone cubic then straight tangents before inserting the worst offending
    source key per interval. Verify both original samples and the intervening half
    samples. Blender evaluates the resulting rig separately after publication.
    """
    t = np.asarray(times, dtype=float)
    y = np.asarray(values, dtype=float)
    if y.ndim == 1:
        y = y[:, None]
    tol = np.broadcast_to(np.asarray(tolerances, dtype=float), (y.shape[1],))
    if (t.ndim != 1 or not t.size or y.shape[0] != t.size or not np.all(np.diff(t) > 0)
            or not np.all(tol > 0) or not all(np.isfinite(v).all() for v in (t, y, tol))):
        raise ValueError('Expected finite samples in increasing time and positive tolerances')
    if len(t) <= 2:
        return np.arange(len(t)), np.zeros_like(y), {(0, 1)} if len(t) == 2 else set()
    m = np.zeros_like(y) if linear else _slopes(t, y)
    keep = np.isin(t, list(pinned))
    keep[[0, -1]] = True
    x = np.empty(2*len(t)-1)
    x[::2], x[1::2] = t, .5*(t[:-1]+t[1:])
    expected = np.empty((len(x), y.shape[1]))
    expected[::2], expected[1::2] = y, .5*(y[:-1]+y[1:])
    # Each round splits independent spans concurrently. Restrict pathological,
    # heavily skewed inputs to splitting the failing spans at the median.
    iteration = 0
    while True:
        keys = np.flatnonzero(keep)
        spans = np.maximum(0, np.searchsorted(t[keys], x, side='left')-1)
        lo, hi = keys[:-1], keys[1:]
        a, b = lo[spans], hi[spans]
        h = (t[b]-t[a])[:, None]
        u = (x-t[a])[:, None] / h
        straight = (1-u)*y[a] + u*y[b]
        err = (np.abs(straight-expected)/tol).max(axis=1)
        starts = np.r_[0, 2*lo[1:]+1]
        straight_err = np.maximum.reduceat(err, starts)
        if linear:
            simple = np.ones(len(lo), dtype=bool)
        else:
            cubic = ((1+2*u)*(1-u)**2*y[a] + (3-2*u)*u**2*y[b]
                      + u*(1-u)*h*((1-u)*m[a]-u*m[b]))
            cubic_err = (np.abs(cubic-expected)/tol).max(axis=1)
            # Prevent a long interval from overshooting either endpoint.
            secant = (y[hi]-y[lo]) / (t[hi]-t[lo])[:, None]
            allowed = ((np.minimum(m[lo]*secant, m[hi]*secant) >= 0)
                       & (np.maximum(abs(m[lo]), abs(m[hi])) <= 3*abs(secant)+1.e-12)).all(1)
            simple = (np.maximum.reduceat(cubic_err, starts) > 1.) | ~allowed
        failed = np.flatnonzero(simple & (straight_err > 1.) & (hi-lo > 1))
        if not len(failed):
            return keys, m, set(zip(lo[simple].tolist(), hi[simple].tolist()))
        worst = np.full(len(lo), len(x))
        at = np.flatnonzero(err == straight_err[spans])
        np.minimum.at(worst, spans[at], at)
        split = (lo+hi)//2 if iteration >= 16 else (worst+1)//2
        keep[np.clip(split[failed], lo[failed]+1, hi[failed]-1)] = True
        iteration += 1

