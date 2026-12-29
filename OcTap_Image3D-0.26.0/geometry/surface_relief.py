"""Bounded, deterministic separation of a dominant surface trend from relief.

Only an affine trend is returned: no new depth, UV changes or normalization.
The caller retains the original field and blends correction non-destructively.
"""
import numpy as np


def surface_trend(points, heights, supported=None):
    xy = np.asarray(points, dtype=np.float64)
    z = np.asarray(heights, dtype=np.float64)
    if (xy.ndim != 2 or xy.shape[1] != 2 or z.shape != (len(xy),)
            or not 1 <= len(xy) <= 65536 or not np.isfinite(xy).all()
            or not np.isfinite(z).all()):
        raise ValueError('表面深度数据无效')
    good = np.ones(len(z), bool) if supported is None else np.asarray(supported, dtype=bool)
    if good.shape != z.shape:
        raise ValueError('表面深度支持域无效')
    report = dict(version=1, applied=False, reason='有效表面不足', supported_fraction=float(good.mean()))
    zero = np.zeros(len(z), np.float32)
    if good.sum() < 64 or good.mean() < .8:
        return zero, report
    ids = np.flatnonzero(good)
    ids = ids[np.linspace(0, len(ids)-1, min(len(ids), 4096), dtype=int)]
    center = np.median(xy[ids], axis=0)
    extent = np.ptp(xy[ids], axis=0)
    if min(extent) <= max(extent)*.05 or min(extent) <= 1e-10:
        return zero, dict(report, reason='表面过窄，不估计倾斜')
    design = np.column_stack(((xy-center)/extent, np.ones(len(z))))
    values = z[ids]
    span = float(np.ptp(np.quantile(values, (.05, .95))))
    if span <= max(1., float(np.max(abs(values))))*1e-7:
        return zero, dict(report, reason='近乎平坦，保留原深度')
    keep = np.ones(len(ids), bool)
    for _ in range(3):
        coef = np.linalg.lstsq(design[ids][keep], values[keep], rcond=None)[0]
        residual = values-design[ids]@coef
        keep = abs(residual-np.median(residual)) <= max(span*.01, float(np.quantile(abs(residual-np.median(residual)), .9)))
    trend = design@coef
    residual = values-trend[ids]
    r2 = float(1.-np.var(residual)/max(float(np.var(values)), 1e-16))
    detail = float(np.std(residual))/span
    report.update(explained_variance=r2, residual_ratio=detail, samples=len(ids))
    # A true plane has no relief to recover; a curved object has no reliable
    # dominant plane. Neither should be flattened automatically.
    if r2 < .70 or not .015 <= detail <= .32:
        return zero, dict(report, reason='缺少可靠的倾斜加起伏证据')
    # Choose the offset so full correction retains the original minimum.
    # A 0..1 blend remains nonnegative whenever the original field is so.
    trend += float(np.min(z-trend)-np.min(z))
    report.update(applied=True, reason='部分分离主趋势，保留局部起伏幅度',
                  default_amount=.35, trend_range=float(np.ptp(trend)))
    return trend.astype(np.float32), report
