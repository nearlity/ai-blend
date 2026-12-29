"""Estimate a dolly for a dark shot with sustained radial background travel."""

from pathlib import Path

import cv2
import numpy as np


def _translation(old, new, before, after, depth, intrinsic):
    height, width = old.shape
    points = cv2.goodFeaturesToTrack(old, 600, .005, 3, mask=before)
    if points is None or len(points) < 20:
        return None
    tracked, st, _ = cv2.calcOpticalFlowPyrLK(old, new, points, None, winSize=(21, 21), maxLevel=3)
    if tracked is None:
        return None
    back, valid, _ = cv2.calcOpticalFlowPyrLK(new, old, tracked, None, winSize=(21, 21), maxLevel=3)
    if back is None:
        return None
    a, b = points[:, 0], tracked[:, 0]
    xy = np.rint(b).astype(int).clip([0, 0], [width-1, height-1])
    keep = (st[:, 0].astype(bool) & valid[:, 0].astype(bool) &
            (np.linalg.norm(back[:, 0] - a, axis=1) < .9) & (after[xy[:, 1], xy[:, 0]] > 0))
    dh, dw = depth.shape
    xy = np.rint(a * [dw/width, dh/height]).astype(int).clip([0, 0], [dw-1, dh-1])
    z = depth[xy[:, 1], xy[:, 0]]
    keep &= np.isfinite(z) & (z > .01)
    a, b, z = a[keep], b[keep], z[keep]
    if len(z) < 18:
        return None
    f = intrinsic.diagonal()[:2]
    source = (a-intrinsic[:2, 2])/f * z[:, None]
    bearing = (b-intrinsic[:2, 2])/f
    rhs = bearing*z[:, None]-source
    # Two separated bearings constrain (tx, ty, tz) for a stationary surface.
    # Deterministic sampling allows repeatable verification and excludes a
    # large moving silhouette unless independent background regions agree.
    i, j = np.random.default_rng(724).integers(0, len(z), (280, 2)).T
    du = bearing[i]-bearing[j]
    den = np.sum(du**2, axis=1)
    tz = np.sum(du*(rhs[j]-rhs[i]), axis=1)/np.maximum(den, 1.e-6)
    usable = (den > .016) & (abs(tz) < .15*np.median(z))
    if not usable.any():
        return None
    tz = tz[usable]
    txy = rhs[i[usable]]+bearing[i[usable]]*tz[:, None]
    predicted = (source[None, :, :]+txy[:, None, :]) / np.maximum(.01, z[None, :, None]+tz[:, None, None])
    err = np.linalg.norm((predicted-bearing)*f, axis=2)
    ix = np.flatnonzero(err[np.argmax((err < 2.3).sum(1))] < 2.3)
    if len(ix) < max(13, .28*len(z)) or min(np.ptp(a[ix], axis=0)/[width, height]) < .20:
        return None
    eq = np.zeros((len(ix), 2, 3))
    eq[:, :2, :2] = np.eye(2)
    eq[:, :, 2] = -bearing[ix]
    shift = np.linalg.lstsq(eq.reshape(-1, 3), rhs[ix].ravel(), rcond=None)[0]
    moved = (source[ix]+shift[:2]) / np.maximum(.01, z[ix, None]+shift[2])
    residual = np.median(np.linalg.norm((moved-bearing[ix])*f, axis=1))
    motion = np.median(np.linalg.norm(a[ix]-b[ix], axis=1))
    if motion < .6 or residual > .59*motion or np.linalg.norm(shift) > .16*np.median(z[ix]):
        return None
    return shift


def measure(video, people, intrinsic, count, fps, cancel):
    from scipy.ndimage import gaussian_filter1d, median_filter
    try:
        from . import previs_dim_camera as dim
    except ImportError:
        import previs_dim_camera as dim
    src = Path(video).with_name('da3-raw.npz')
    if count < 2.2*fps or not src.is_file() or not dim._dark(video, count) or dim.inner_cuts(video, cancel):
        return {}
    with np.load(src, allow_pickle=False) as archive:
        depths, sampled = archive['depth'], archive['indices']
    if len(sampled) < 4:
        return {}
    cap = cv2.VideoCapture(str(video))
    try:
        original = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        if original <= 0:
            return {}
        w = min(480, int(original))
        h = round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)*w/original)
        k = intrinsic.copy()
        k[:2] *= w/original
        ticks = np.unique(np.r_[np.arange(0, count, max(1, round(fps/14))), count-1])
        rows, good = [], []
        for j, tick in enumerate(ticks):
            cancel()
            for _ in range(int(tick-ticks[j-1]-1) if j else 0):
                cap.grab()
            ok, image = cap.read()
            if not ok:
                return {}
            gray, mask = dim._frame(image, people, tick, fps, w, h)
            mask[:round(.12*h)] = 0
            mask[round(.86*h):] = 0
            if j:
                depth = depths[np.argmin(abs(sampled-ticks[j-1]))]
                shift = _translation(previous, gray, old_mask, mask, depth, k)
                if shift is not None:
                    rows.append(shift/(tick-ticks[j-1]))
                    good.append(j-1)
            previous, old_mask = gray, mask
    finally:
        cap.release()
    if len(good) < max(12, .44*(len(ticks)-1)):
        return {}
    velocity = np.asarray(rows)
    direction = np.sign(np.median(velocity[:, 2]))
    if ((direction*velocity[:, 2] > .001*np.median(depths)).mean() < .78 or
            np.median(abs(velocity[:, 2])) < 1.55*np.linalg.norm(np.median(velocity[:, :2], axis=0))):
        return {}
    # Keep short, coherent gaps continuous. Hold through longer gaps where
    # an occluded actor or blank wall provides no camera constraint.
    good = np.asarray(good)
    increments = np.zeros((len(ticks)-1, 3))
    for group in np.split(np.arange(len(good)), np.flatnonzero(np.diff(ticks[good]) > .85*fps)+1):
        if len(group) < 3:
            continue
        at = good[group]
        span = np.arange(at[0], at[-1]+1)
        v = median_filter(velocity[group], size=(3, 1), mode='nearest')
        v = np.column_stack([np.interp(span, at, col) for col in v.T])
        increments[span] = gaussian_filter1d(v, 1.15, axis=0, mode='nearest') * np.diff(ticks)[span, None]
    track = np.vstack([np.zeros(3), np.cumsum(increments, axis=0)])
    if np.ptp(track[:, 2]) < .35*np.median(depths):
        return {}
    return dict(ticks=ticks.tolist(), translation=track.tolist(), supported_steps=len(good),
                tested_steps=len(ticks)-1, distance_unit='monocular depth scale')
