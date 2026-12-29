"""Bounded deterministic patch quilting from observed pixels, never new detail."""
import numpy as np


def _seam(error):
    """Minimum-error vertical cut; bounded by the small observed patch size."""
    # These rows have <=8 entries. Small Python lists avoid allocating several
    # NumPy arrays for every row of every seam.
    costs = np.asarray(error, np.float32).tolist()
    width = len(costs[0])
    choices = [[0]*width for _ in costs]
    for row in range(1, len(costs)):
        previous = costs[row-1]
        for column in range(width):
            chosen = column
            if column and previous[column-1] < previous[chosen]:
                chosen = column-1
            if column+1 < width and previous[column+1] < previous[chosen]:
                chosen = column+1
            choices[row][column] = chosen
            costs[row][column] += previous[chosen]
    cut = np.empty(len(costs), int)
    cut[-1] = min(range(width), key=costs[-1].__getitem__)
    for row in range(len(costs)-1, 0, -1):
        cut[row-1] = choices[row][cut[row]]
    return cut


def synthesize(rgb, alpha=None, *, size=256, patch=32, overlap=8, channels=3):
    source = np.asarray(rgb, dtype=np.float32)
    if source.ndim != 3 or source.shape[2] < 3 or not np.isfinite(source).all():
        raise ValueError('侧壁取样图像无效')
    if max(source.shape[:2]) > 256 or not 16 <= size <= 256:
        raise ValueError('侧壁取样超过预算')
    if channels not in (3,4) or source.shape[2]<channels:
        raise ValueError('侧壁取样通道无效')
    source = source[:, :, :channels]
    h, w = source.shape[:2]
    if type(patch) is not int or type(overlap) is not int or patch < 4 or not 1 <= overlap < patch:
        raise ValueError('侧壁取样块与重叠范围无效')
    patch = min(patch, h, w)
    if patch < 4:
        raise ValueError('可见区域太小，无法取样平铺')
    mask = np.ones((h, w), bool) if alpha is None else np.asarray(alpha) > .8
    if mask.shape != (h, w):
        raise ValueError('侧壁取样透明度尺寸不匹配')
    # Candidate patches must be wholly observed; no background padding enters them.
    candidates = []
    # Thin selections still get the largest fully observed patch available.
    while patch >= 4 and not candidates:
        for y in np.linspace(0, h-patch, min(12, h-patch+1), dtype=int):
            for x in np.linspace(0, w-patch, min(12, w-patch+1), dtype=int):
                if mask[y:y+patch, x:x+patch].all():
                    candidates.append(source[y:y+patch, x:x+patch])
        if not candidates:
            patch //= 2
    if not candidates:
        raise ValueError('没有足够连续的可见纹理，请使用边缘延展')
    size = min(size, max(32, patch*8))
    # Side fill has no recovered orientation. Rotate whole observed patches,
    # without interpolation, so one prominent mark does not form aligned rows.
    candidates = np.asarray([np.rot90(value, index % 4)
                             for index, value in enumerate(candidates)])
    reuse_cost = float(np.var(candidates)) * .3
    overlap = min(overlap, max(1, patch//4))
    step = patch-overlap
    output = np.zeros((size+patch, size+patch, channels), np.float32)
    weights = np.zeros(output.shape[:2], np.float32)
    usage = np.zeros(len(candidates), int)
    features = {}
    for left, top in ((True, False), (False, True), (True, True)):
        region = np.zeros((patch, patch), bool)
        if left: region[:, :overlap] = True
        if top: region[:overlap] = True
        features[left, top] = (region, np.ascontiguousarray(candidates[:, region]).reshape(len(candidates), -1))
    starts = range(0, max(1, size-patch+step), step)
    for y in starts:
        for x in starts:
            old = output[y:y+patch, x:x+patch]
            weight = weights[y:y+patch, x:x+patch]
            known = weight > 0
            if known.any():
                region, values = features[bool(x), bool(y)]
                delta = values-old[region].reshape(1, -1)
                errors = np.einsum('ij,ij->i', delta, delta)/delta.shape[1]
                # Reusing the same patch has a contrast-relative cost. A flat
                # sample needs no variation; detailed samples keep the seam
                # objective but stop selecting one distinctive mark repeatedly.
                chosen = int(np.argmin(errors + usage*reuse_cost))
            else:
                chosen = len(candidates)//2
            selected = candidates[chosen]
            usage[chosen] += 1
            keep = np.zeros((patch, patch), bool)
            if x:
                cut = _seam(np.mean((old[:, :overlap]-selected[:, :overlap])**2, axis=2))
                keep[:, :overlap] |= np.arange(overlap)[None, :] < cut[:, None]
            if y:
                cut = _seam(np.mean((old[:overlap]-selected[:overlap])**2, axis=2).T)
                keep[:overlap] |= np.arange(overlap)[:, None] < cut[None, :]
            old[~keep] = selected[~keep]
            weight[:] = 1.
    tile = output[:size, :size].copy()
    # Equal opposing boundaries make repeated box projections seamless.
    for offset in range(min(2, overlap)):
        t = (min(2, overlap)-offset)/min(2, overlap)*.5
        a, b = tile[offset].copy(), tile[-1-offset].copy()
        tile[offset] = a*(1-t)+b*t; tile[-1-offset] = b*(1-t)+a*t
        a, b = tile[:, offset].copy(), tile[:, -1-offset].copy()
        tile[:, offset] = a*(1-t)+b*t; tile[:, -1-offset] = b*(1-t)+a*t
    return np.clip(tile, 0., 1.)
