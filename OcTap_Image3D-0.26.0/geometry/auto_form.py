"""Choose an observable construction strategy, never an image's semantic class.

Only bounded alpha/depth measurements are used. The selector neither removes
components nor invents a ground orientation; builders retain the selected UVs.
"""
import numpy as np

from .cutout import area_downsample, rasterize_path

VERSION = 1


def _erode(mask):
    padded = np.pad(mask, 1)
    return (padded[1:-1, 1:-1] & padded[:-2, 1:-1] & padded[2:, 1:-1]
            & padded[1:-1, :-2] & padded[1:-1, 2:])


def _dilate(mask):
    padded = np.pad(mask, 1)
    return (padded[1:-1, 1:-1] | padded[:-2, 1:-1] | padded[2:, 1:-1]
            | padded[1:-1, :-2] | padded[1:-1, 2:])


def _shape_features(mask):
    yy, xx = np.nonzero(mask)
    if not len(xx):
        raise ValueError('选区没有有效像素')
    cropped = mask[yy.min():yy.max()+1, xx.min():xx.max()+1]
    height, width = cropped.shape
    distance = np.zeros(mask.shape, np.uint16)
    inner = mask.copy()
    # Each erosion consumes a row/column; at most 96 on the default 192 grid.
    while np.any(inner):
        distance += inner
        inner = _erode(inner)
    radius = int(distance.max())
    core = distance >= max(1, radius * .55)
    for _ in range(int(np.ceil(radius * .9))):
        core = _dilate(core)
    remote_thin = mask & ~core & (distance <= max(1, radius * .3))
    starts = np.diff(np.pad(cropped.astype(np.int8), ((0, 0), (1, 1))), axis=1) == 1
    active_rows = np.any(cropped, axis=1)
    return dict(aspect=width / max(height, 1), fill=float(cropped.mean()),
                appendage_fraction=float(remote_thin.sum() / len(xx)),
                split_row_fraction=float(np.mean(starts.sum(axis=1)[active_rows] > 1)),
                pixel_count=int(len(xx)), max_radius=radius)


def _depth_features(mask, payload, uv_rect=(0., 0., 1., 1.)):
    if payload is None:
        return dict(depth_available=False)
    raw = np.asarray(payload['raw_z'], dtype=float)
    valid = np.asarray(payload['valid'], dtype=bool)
    if raw.ndim != 2 or raw.shape != valid.shape or not raw.size:
        raise ValueError('深度有效域尺寸不匹配')
    crop = np.asarray(payload.get('crop_uv', (0, 0, 1, 1)), dtype=float)
    if crop.shape != (4,) or not np.isfinite(crop).all() or min(crop[2:]) <= 0:
        raise ValueError('深度范围无效')
    yy, xx = np.indices(mask.shape)
    u = uv_rect[0] + (xx + .5) / mask.shape[1] * uv_rect[2]
    v = uv_rect[1] + (yy + .5) / mask.shape[0] * uv_rect[3]
    pu, pv = (u-crop[0])/crop[2], (v-crop[1])/crop[3]
    ix = np.clip((pu*raw.shape[1]).astype(int), 0, raw.shape[1]-1)
    iy = np.clip((pv*raw.shape[0]).astype(int), 0, raw.shape[0]-1)
    z = raw[iy, ix]
    good = mask & (pu >= 0) & (pu <= 1) & (pv >= 0) & (pv <= 1)
    good &= valid[iy, ix] & np.isfinite(z) & (z > 1e-8)
    coverage = float(good.sum() / max(1, mask.sum()))
    output = dict(depth_available=True, depth_coverage=coverage, depth_trend=0.,
                  boundary_depth_range=0., depth_step=1.)
    if good.sum() < 32:
        return output
    values = z[good]
    low, high = np.quantile(values, (.05, .95))
    span = float(high-low)
    if span <= max(1e-8, abs(float(np.median(values))) * 1e-5):
        return output
    design = np.column_stack((u[good], v[good], np.ones(good.sum())))
    keep = (values >= low) & (values <= high)
    for _ in range(2):
        coef = np.linalg.lstsq(design[keep], values[keep], rcond=None)[0]
        residual = np.abs(values-design@coef)
        keep = residual <= max(span*.015, float(np.quantile(residual, .8)))
    # Explained variation is geometric evidence for an oblique height field,
    # not evidence that the material is rock or that camera-up is gravity.
    baseline = np.mean((values[keep]-np.mean(values[keep]))**2)
    trend = 1. - np.mean((values[keep]-design[keep]@coef)**2) / max(baseline, 1e-16)
    rim = good & ~_erode(mask)
    rim_range = float(np.ptp(np.quantile(z[rim], (.05, .95)))) / span if rim.sum() >= 8 else 0.
    steps = []
    for axis in (0, 1):
        pairs = np.take(good, range(good.shape[axis]-1), axis=axis) & np.take(good, range(1, good.shape[axis]), axis=axis)
        steps.extend(np.abs(np.diff(z, axis=axis))[pairs])
    output.update(depth_trend=float(np.clip(trend, 0., 1.)),
                  boundary_depth_range=rim_range,
                  depth_step=float(np.median(steps))/span if steps else 1.)
    return output


def select_form(alpha, path_uv, *, payload=None, analysis=None,
                alpha_threshold=.1, max_side=192):
    """Return PROFILE/SURFACE/ORGANIC plus a stable explanation and measurements.

    `analysis` may contain an existing conservative body analysis. It is optional
    for tiny valid shapes; no body fitter runs for a rejected surface/organic.
    Selection never returns or modifies a replacement alpha mask.
    """
    alpha = np.asarray(alpha)
    if alpha.ndim != 2 or not alpha.size or not np.isfinite(alpha).all():
        raise ValueError('图片透明度无效')
    # Crop before sampling: tiny hand selections still have a useful grid,
    # and path rasterization is bounded even on a 32-megapixel source.
    h, w = alpha.shape
    path = np.asarray(path_uv, dtype=float)
    lower, upper = np.clip(path.min(axis=0), 0., 1.), np.clip(path.max(axis=0), 0., 1.)
    x0, y0 = np.floor(lower * (w, h)).astype(int)
    x1, y1 = np.ceil(upper * (w, h)).astype(int)
    if x1 <= x0 or y1 <= y0:
        raise ValueError('选区没有有效像素')
    uv_rect = (x0/w, y0/h, (x1-x0)/w, (y1-y0)/h)
    local_path = (path - uv_rect[:2]) / uv_rect[2:]
    coverage = area_downsample((alpha[y0:y1, x0:x1] > alpha_threshold).astype(np.float32), max_side)
    mask = rasterize_path(local_path, coverage.shape[1], coverage.shape[0]) & (coverage > 0.)
    features = _shape_features(mask)
    features.update(_depth_features(mask, payload, uv_rect))
    scores = (analysis or {}).get('scores', {})
    features.update({key: float(scores[key]) for key in
        ('symmetry', 'profile_fill', 'discarded_fraction', 'profile_turns') if key in scores})
    appendages = features['appendage_fraction'] > .12
    profile_safe = (analysis is not None and scores.get('discarded_fraction', 1.) <= .002
                    and scores.get('profile_fill', 0.) >= .98 and not appendages)
    strategy, reason, kind = 'ORGANIC', '保留分枝、孔洞与分离轮廓，按局部宽度鼓起', None
    if profile_safe and not analysis.get('fallback', True):
        strategy, reason, kind = 'PROFILE', '连续轮廓符合旋转或球面体块，保留边缘起伏', analysis['resolved_kind']
    elif profile_safe and features['aspect'] <= .45 and scores.get('convex_fill', 0.) >= .55:
        radii = np.asarray(analysis['profile_radius'])
        centers = np.asarray(analysis.get('profile_center', [0.]))
        drift = float(np.ptp(centers)) / max(float(radii.max())*2, 1e-8)
        variation = float(np.ptp(np.quantile(radii, (.1, .9)))) / max(float(radii.max()), 1e-8)
        features.update(profile_center_drift=drift, profile_width_variation=variation)
        if drift <= .65 and .08 <= variation <= .65 and 4 <= scores.get('profile_turns', 99) <= 14:
            strategy, reason, kind = 'PROFILE', '窄长主体的宽度与中轴连续变化，按实测轮廓成体', 'ROUND'
    if strategy != 'PROFILE':
        broad = features['aspect'] >= 1.15 and features['fill'] >= .4
        continuous_depth = (features.get('depth_coverage', 0.) >= .75
            and features.get('depth_trend', 0.) >= .5
            and features.get('boundary_depth_range', 0.) >= .55
            and features.get('depth_step', 1.) <= .1)
        flat_patch = (not features['depth_available'] and features['aspect'] >= 2.8
            and features['fill'] >= .75 and features['split_row_fraction'] < .1)
        if not appendages and ((broad and continuous_depth) or flat_patch):
            strategy = 'SURFACE'
            reason = ('宽展轮廓与连续深度趋势支持起伏表面' if continuous_depth else
                      '宽扁连续区域按薄壳保留；无深度时不推测地形起伏')
        elif not appendages:
            reason = '缺少可靠截面或表面证据，按局部宽度保守成体'
        if strategy == 'ORGANIC' and profile_safe and features.get('depth_coverage', 0.) >= .75:
            # This permits, but does not assert, a fitted body. The host uses
            # the existing depth fitter plus its independent silhouette guard;
            # a rejected fit returns to ORGANIC before any object is committed.
            strategy, reason = 'PROFILE', '连续单体轮廓可检查深度截面；拟合不可靠时保留局部体积'
    return dict(strategy=strategy, reason=reason, body_kind=kind,
                features=features, version=VERSION)
