"""Bounded image-alpha cutouts, independent of Blender and external packages.

Image rows and UV use a bottom-left origin. Distances/edge_length are measured
relative to the image's longest side, so rectangular images retain isotropic
sampling. Returned coordinates remain ordinary image UV. No third-party add-on code or assets are used.
"""

import json
import math
from numbers import Real
import time

import numpy as np

try:
    from . import cache as _cache
except ImportError:  # Keep standalone pure-function consumers compatible.
    _cache = None


MAX_SOURCE_PIXELS = 32 * 1024 * 1024
MAX_PATH_POINTS = 4096
MAX_PATH_CHARACTERS = 131072
PATH_UV_PRECISION = 6
MAX_PATH_UV = 1e6
MAX_RAW_BOUNDARY = 131072
MAX_RINGS = 512
MAX_FRONT_VERTICES = 16384
MAX_TERRAIN_FRONT_VERTICES = 32768
_INSIDE_PAIR_CHUNK = 262144


class VertexBudgetError(ValueError):
    """A valid cutout requires fewer samples, not different source pixels."""

_SEGMENTS = {1: ((0, 3),), 2: ((1, 0),), 3: ((1, 3),), 4: ((2, 1),),
             5: ((0, 3), (2, 1)), 6: ((2, 0),), 7: ((2, 3),), 8: ((3, 2),),
             9: ((0, 2),), 10: ((1, 0), (3, 2)), 11: ((1, 2),),
             12: ((3, 1),), 13: ((0, 1),), 14: ((3, 0),)}


def _path_point(point):
    try:
        if len(point) != 2 or any(isinstance(v, (bool, np.bool_)) or not isinstance(v, Real) for v in point):
            raise ValueError
        values = tuple(float(v) for v in point)
        if any(not math.isfinite(v) or abs(v) > MAX_PATH_UV for v in values):
            raise ValueError
        # A 16384-pixel image moves by at most .012 pixels. Compact JSON keeps
        # normal 4096-point strokes well below the separate character budget.
        return tuple(round(v, PATH_UV_PRECISION) or 0.0 for v in values)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError('圈选坐标必须为有限 UV 数值，且不能离图片过远') from exc


def _compact_path(points, *, closed):
    """Remove duplicates and exactly collinear points on the rounded UV grid.

    Integer cross/dot products avoid an accumulating approximation tolerance.
    Corners, reversals, narrow features and self-crossings remain unchanged.
    """
    result, grid = [], []
    scale = 10 ** PATH_UV_PRECISION
    for point in points:
        if result and point == result[-1]:
            continue
        q = tuple(round(v * scale) for v in point)
        while len(result) >= 2:
            a, b = grid[-2:]
            ab = (b[0] - a[0], b[1] - a[1])
            bq = (q[0] - b[0], q[1] - b[1])
            if ab[0] * bq[1] != ab[1] * bq[0] or ab[0] * bq[0] + ab[1] * bq[1] < 0:
                break
            result.pop(); grid.pop()
        result.append(point); grid.append(q)
    if closed and len(result) > 1 and result[-1] == result[0]:
        result.pop()
    return result


def normalize_path(points):
    """Validate a public path before allocation or use, with shared budgets."""
    if isinstance(points, (str, bytes, dict)):
        raise ValueError('圈选路径无效')
    try:
        if not 3 <= len(points) <= MAX_PATH_POINTS:
            raise ValueError('圈选路径需要 3–4096 个点')
    except TypeError as exc:
        raise ValueError('圈选路径无效') from exc
    result = _compact_path([_path_point(point) for point in points], closed=True)
    if len(result) < 3:
        raise ValueError('圈选至少需要三个不同的有效点')
    return result


def encode_path(points):
    payload = json.dumps(normalize_path(points), separators=(',', ':'), allow_nan=False)
    if len(payload) > MAX_PATH_CHARACTERS:
        raise ValueError('圈选数据超过预算')
    return payload


def decode_path(payload, *, allow_empty=False):
    if not isinstance(payload, str) or len(payload) > MAX_PATH_CHARACTERS:
        raise ValueError('圈选数据超过预算')
    try:
        points = json.loads(payload)
    except (ValueError, RecursionError) as exc:
        raise ValueError('圈选数据格式无效') from exc
    if allow_empty and isinstance(points, list) and not points:
        return []
    return normalize_path(points)


def append_path_point(points, point):
    """Bound a live stroke; simplify only redundant straight segments.

    Deliberately refuse a still-complex path instead of dropping every Nth
    point, which could erase a narrow branch or change a self-crossing lasso.
    """
    if len(points) > MAX_PATH_POINTS:
        raise ValueError('圈选路径超过 4096 点，请分次剪出')
    point = _path_point(point)
    if points and point == points[-1]:
        return points
    result = [*points, point]
    if len(result) > MAX_PATH_POINTS:
        result = _compact_path(result, closed=False)
        if len(result) > MAX_PATH_POINTS:
            raise ValueError('圈选路径超过 4096 点，请分次剪出')
    return result


def _points(points, *, minimum=0, maximum=None):
    try:
        values = np.asarray(points, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("轮廓坐标必须为有限的 UV 数值") from exc
    if values.size == 0 and minimum == 0:
        return np.empty((0, 2), dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 2 or not np.isfinite(values).all():
        raise ValueError("轮廓坐标必须为有限的 UV 数值")
    if len(values) < minimum or maximum is not None and len(values) > maximum:
        raise ValueError("轮廓点数超出支持范围")
    return values


def signed_area(points):
    values = _points(points)
    return float(np.sum(values[:, 0] * np.roll(values[:, 1], -1)
                        - values[:, 1] * np.roll(values[:, 0], -1)) * .5)


def _inside(points, ring):
    """Even-odd membership; callers avoid evaluating exactly on boundaries."""
    result = np.zeros(len(points), dtype=bool)
    if not len(points):
        return result
    starts, ends = ring, np.roll(ring, -1, axis=0)
    active = starts[:, 1] != ends[:, 1]
    starts, ends = starts[active], ends[active]
    if not len(starts):
        return result
    # Containment tests often compare only a few points with thousands of
    # outline edges. Batch those crossings instead of looping in Python once
    # per edge; both dimensions stay bounded for dense mesh queries as well.
    query_chunk = max(1, _INSIDE_PAIR_CHUNK // len(starts))
    for offset in range(0, len(points), query_chunk):
        query = points[offset:offset+query_chunk]
        x, y = query[:, 0, None], query[:, 1, None]
        edge_chunk = max(1, _INSIDE_PAIR_CHUNK // len(query))
        for first in range(0, len(starts), edge_chunk):
            a, b = starts[first:first+edge_chunk], ends[first:first+edge_chunk]
            crossing = (a[None, :, 1] > y) != (b[None, :, 1] > y)
            position = (a[None, :, 0] + (y-a[None, :, 1])
                        * (b-a)[None, :, 0] / (b-a)[None, :, 1])
            result[offset:offset+len(query)] ^= (
                np.count_nonzero(crossing & (x < position), axis=1) % 2).astype(bool)
    return result


def points_in_domain(points, rings):
    """Return boolean membership using all outer/hole/island rings (even-odd).

    Suitable for filtering CDT output triangle centroids regardless of how CDT
    merges, splits, or reorders input vertices. Rings may be records or arrays.
    """
    points = _points(points)
    result = np.zeros(len(points), dtype=bool)
    for ring in rings:
        result ^= _inside(points, _points(ring["points"] if isinstance(ring, dict) else ring))
    return result


def boundary_distance(points, rings, metric_scale=(1.0, 1.0)):
    """Euclidean point-to-segment distance in caller-selected physical scale."""
    points = _points(points) * np.asarray(metric_scale, dtype=np.float64)
    best = np.full(len(points), np.inf)
    for ring in rings:
        coordinates = _points(ring["points"] if isinstance(ring, dict) else ring) * metric_scale
        for a, b in zip(coordinates, np.roll(coordinates, -1, axis=0)):
            direction = b - a
            norm = float(direction @ direction)
            if norm <= 1e-24:
                continue
            parameter = np.clip((points - a) @ direction / norm, 0, 1)
            delta = points - (a + parameter[:, None] * direction)
            best = np.minimum(best, np.einsum("ij,ij->i", delta, delta))
    return np.sqrt(best)


def _area_resize_axis(values, target, axis):
    """Exact piecewise-constant area integration, including fractional bins."""
    if values.shape[axis] == target:
        return values
    moved = np.moveaxis(values, axis, 0)
    source = len(moved)
    positions = np.linspace(0, source, target + 1)
    lower = np.floor(positions).astype(np.int64)
    fraction = positions - lower
    # Write the prefix once instead of copying the entire float64 cumulative
    # image into a second array. Preserve the input's stride order and exactly
    # the same per-column cumulative addition sequence.
    # Boolean coverage prefixes are exact integers. Each prefix is bounded by
    # MAX_SOURCE_PIXELS (<2**31), so int32 halves storage without rounding.
    accumulator = np.int32 if moved.dtype == np.bool_ else np.float64
    sums = np.empty_like(moved, dtype=accumulator,
                         shape=(source + 1,) + moved.shape[1:], order='K')
    sums[0] = 0
    np.cumsum(moved, axis=0, dtype=accumulator, out=sums[1:])
    integral = sums[lower] + fraction.reshape((-1,) + (1,) * (moved.ndim - 1)) * moved[np.minimum(lower, source - 1)]
    return np.moveaxis(np.diff(integral, axis=0) / (source / target), 0, axis)


def area_downsample(alpha, max_side=1024):
    """Validate normalized alpha and return an area-averaged bounded array."""
    values = np.asarray(alpha)
    if values.ndim != 2 or not min(values.shape) or values.size > MAX_SOURCE_PIXELS:
        raise ValueError("Alpha 必须为二维数组，且总像素不超过 33554432")
    if not 8 <= max_side <= 1024 or int(max_side) != max_side:
        raise ValueError("轮廓分析长边必须在 8–1024 像素范围内")
    if not np.issubdtype(values.dtype, np.number) and values.dtype != np.bool_:
        raise ValueError("Alpha 必须为数值数组")
    minimum, maximum = np.min(values), np.max(values)
    if not np.isfinite(values).all() or minimum < 0 or maximum > 1:
        raise ValueError("Alpha 必须在 0–1 范围内且不能包含 NaN/Inf")
    factor = min(1.0, float(max_side) / max(values.shape))
    height, width = (max(1, int(round(dimension * factor))) for dimension in values.shape)
    if minimum == maximum:
        # Opaque photographs are common. Exact constant area integration needs
        # neither a full float64 prefix image nor a second content digest/cache.
        # Validate every source pixel above; a later edit still takes this path
        # only if the current content is constant.
        return np.full((height, width), minimum, dtype=np.float32)
    key = _cache.array_key('area', (values,), (max_side,)) if _cache is not None else None
    cached = _cache.get(key) if _cache is not None else None
    if cached is not None:
        return cached
    # Reduce the larger source dimension first to limit intermediate memory.
    if values.dtype != np.bool_:
        values = values.astype(np.float32, copy=False)
    axes = (0, 1) if values.shape[0] >= values.shape[1] else (1, 0)
    for axis in axes:
        values = _area_resize_axis(values, (height, width)[axis], axis)
    result = np.asarray(values, dtype=np.float32)
    if _cache is not None:
        _cache.put(key, result)
    return result


def rasterize_path(path_uv, width, height):
    """Scan-line even-odd fill at pixel centers; self-crossing lassos are valid."""
    path = _points(path_uv, minimum=3, maximum=MAX_PATH_POINTS)
    if np.max(np.abs(path)) > MAX_PATH_UV:
        raise ValueError("套索坐标离图片范围过远")
    mask = np.zeros((height, width), dtype=bool)
    starts, ends = path, np.roll(path, -1, axis=0)
    rows_per_chunk = max(1, min(128, _INSIDE_PAIR_CHUNK // len(path)))
    for first in range(0, height, rows_per_chunk):
        y = (np.arange(first, min(height, first + rows_per_chunk)) + .5)[:, None] / height
        active = (starts[:, 1] > y) != (ends[:, 1] > y)
        with np.errstate(divide='ignore', invalid='ignore'):
            intersections = starts[:, 0] + (y - starts[:, 1]) * (ends[:, 0] - starts[:, 0]) / (ends[:, 1] - starts[:, 1])
        intersections = np.sort(np.where(active, intersections, np.inf), axis=1)
        pairs = intersections.shape[1] // 2
        # Clamp before integer conversion so inactive infinities stay bounded.
        bounds = np.ceil(np.clip(intersections[:, :pairs * 2] * width - .5, 0, width)).astype(np.intp)
        changes = np.zeros((len(y), width + 1), dtype=np.int32)
        row = np.arange(len(y))[:, None]
        np.add.at(changes, (row, bounds[:, ::2]), 1)
        np.add.at(changes, (row, bounds[:, 1::2]), -1)
        mask[first:first + len(y)] = np.cumsum(changes[:, :-1], axis=1) > 0
    return mask


def _filter_fragments(mask, minimum_area):
    """4-connected run labeling; no per-pixel Python flood fill or scipy."""
    changes = np.diff(np.pad(mask.astype(np.int8), ((0, 0), (1, 1))), axis=1)
    rows, low = np.nonzero(changes == 1)
    end_rows, high = np.nonzero(changes == -1)
    assert np.array_equal(rows, end_rows)
    if len(rows) > MAX_RAW_BOUNDARY:
        raise ValueError("图片含过多碎片；请降低分析分辨率或圈选更小范围")
    parents = list(range(len(rows)))

    def find(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    row_offsets = np.searchsorted(rows, np.arange(mask.shape[0] + 1))
    for row in range(1, mask.shape[0]):
        current, previous = int(row_offsets[row]), int(row_offsets[row - 1])
        while current < row_offsets[row + 1] and previous < row_offsets[row]:
            if low[current] < high[previous] and low[previous] < high[current]:
                a, b = find(current), find(previous)
                if a != b:
                    parents[max(a, b)] = min(a, b)
            if high[current] < high[previous]:
                current += 1
            else:
                previous += 1
    roots = np.fromiter((find(index) for index in range(len(rows))), dtype=np.int64, count=len(rows))
    areas = np.bincount(roots, weights=high - low, minlength=len(rows))
    discarded = int(np.count_nonzero((areas > 0) & (areas < minimum_area)))
    result = mask.copy()
    for index in np.flatnonzero(areas[roots] < minimum_area):
        result[rows[index], low[index]:high[index]] = False
    return result, discarded


def _marching_rings(field, mask):
    """Interpolated marching squares; ambiguous saddles separate 4-neighbors."""
    height, width = mask.shape
    # Padding is reflected from the border's magnitude, placing image-edge
    # crossings exactly at UV 0/1 even for low thresholds or soft alpha.
    scalar = np.pad(field, 1, mode="edge")
    scalar[0, :] = -np.maximum(np.abs(scalar[1, :]), 1e-7)
    scalar[-1, :] = -np.maximum(np.abs(scalar[-2, :]), 1e-7)
    scalar[:, 0] = -np.maximum(np.abs(scalar[:, 1]), 1e-7)
    scalar[:, -1] = -np.maximum(np.abs(scalar[:, -2]), 1e-7)
    positive = np.pad(mask, 1)
    cases = (positive[:-1, :-1].astype(np.uint8) + 2 * positive[:-1, 1:]
             + 4 * positive[1:, 1:] + 8 * positive[1:, :-1])
    segments = []
    horizontal_count = (height + 2) * (width + 1)
    # Only boundary cells can emit segments. Keep row-major order within each
    # case, while avoiding fourteen full-image scans for sparse silhouettes.
    active_y, active_x = np.nonzero((cases != 0) & (cases != 15))
    active_cases = cases[active_y, active_x]
    for case, connections in _SEGMENTS.items():
        selected = active_cases == case
        yy, xx = active_y[selected], active_x[selected]
        edge_ids = (yy * (width + 1) + xx,
                    horizontal_count + yy * (width + 2) + xx + 1,
                    (yy + 1) * (width + 1) + xx,
                    horizontal_count + yy * (width + 2) + xx)
        for start, end in connections:
            segments.append(np.column_stack((edge_ids[start], edge_ids[end])))
    segments = np.concatenate(segments)
    if not len(segments) or len(segments) > MAX_RAW_BOUNDARY:
        raise ValueError("图片轮廓为空或边界过于复杂；请降低分析分辨率或关闭精细轮廓")
    ids = np.unique(segments)
    horizontal = ids < horizontal_count
    yy = np.where(horizontal, ids // (width + 1), (ids - horizontal_count) // (width + 2))
    xx = np.where(horizontal, ids % (width + 1), (ids - horizontal_count) % (width + 2))
    xx = xx.astype(np.int64)
    yy = yy.astype(np.int64)
    endpoint_x = xx + horizontal
    endpoint_y = yy + ~horizontal
    first, second = scalar[yy, xx], scalar[endpoint_y, endpoint_x]
    weight = np.clip(first / (first - second), 0, 1)
    coordinates = np.column_stack(((xx - .5 + horizontal * weight) / width,
                                   (yy - .5 + ~horizontal * weight) / height))
    coordinates = np.clip(coordinates, 0, 1)
    id_index = {int(key): index for index, key in enumerate(ids)}
    following = {int(a): int(b) for a, b in segments}
    if len(following) != len(segments):
        raise ValueError("轮廓边界存在歧义，请调整 Alpha 阈值")
    result = []
    while following:
        start = next(iter(following))
        current, ring = start, []
        while True:
            ring.append(coordinates[id_index[current]])
            current = following.pop(current)
            if current == start:
                break
        points = np.asarray(ring)
        points = points[np.any(np.abs(points - np.roll(points, 1, axis=0)) > 1e-12, axis=1)]
        if len(points) >= 3 and abs(signed_area(points)) > 1e-12:
            result.append(points)
        if len(result) > MAX_RINGS:
            raise ValueError("图片含过多独立轮廓；请关闭精细轮廓或圈选更小范围")
    return result, len(segments)


def _rdp_open(points, tolerance):
    keep = {0, len(points) - 1}
    stack = [(0, len(points) - 1)]
    while stack:
        first, last = stack.pop()
        if last <= first + 1:
            continue
        direction = points[last] - points[first]
        norm = float(direction @ direction)
        between = points[first + 1:last]
        parameter = np.clip((between - points[first]) @ direction / norm, 0, 1) if norm > 1e-24 else np.zeros(len(between))
        delta = between - (points[first] + parameter[:, None] * direction)
        distance = np.einsum("ij,ij->i", delta, delta)
        index = int(np.argmax(distance))
        if distance[index] > tolerance * tolerance:
            index += first + 1
            keep.add(index)
            stack.extend(((first, index), (index, last)))
    return points[sorted(keep)]


def _simplify_ring(points, tolerance, scale):
    physical = points * scale
    opposite = int(np.argmax(np.sum((physical - physical[0]) ** 2, axis=1)))
    if opposite in (0, len(points) - 1):
        return points
    first = _rdp_open(physical[:opposite + 1], tolerance)
    second = _rdp_open(np.concatenate((physical[opposite:], physical[:1])), tolerance)
    result = np.concatenate((first[:-1], second[:-1])) / scale
    if len(result) < 3 or signed_area(result) * signed_area(points) <= 0:
        return points
    return result


def _cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _has_crossings(rings):
    starts, ends, group, indices = [], [], [], []
    for index, ring in enumerate(rings):
        starts.extend(ring)
        ends.extend(np.roll(ring, -1, axis=0))
        group.extend([index] * len(ring))
        indices.extend(range(len(ring)))
    starts, ends = np.asarray(starts), np.asarray(ends)
    group, indices = np.asarray(group), np.asarray(indices)
    if not len(starts):
        return False
    low, high = np.minimum(starts, ends), np.maximum(starts, ends)
    lengths = np.asarray([len(ring) for ring in rings])[group]
    ids = np.arange(len(starts))
    chunk = max(1, min(128, _INSIDE_PAIR_CHUNK // len(starts)))
    for first in range(0, len(starts), chunk):
        rows = ids[first:first+chunk]
        # Exactly the old pair predicates, bounded to 262144 pairs. Removing
        # one Python/NumPy dispatch per edge does not change the intersection
        # epsilon or exempt neighbouring edges of different rings.
        candidate = ((rows[:, None] < ids) &
            (high[rows, 0, None] + 1e-12 >= low[None, :, 0]) &
            (high[None, :, 0] + 1e-12 >= low[rows, 0, None]) &
            (high[rows, 1, None] + 1e-12 >= low[None, :, 1]) &
            (high[None, :, 1] + 1e-12 >= low[rows, 1, None]))
        same = group[rows, None] == group
        adjacent = ((np.abs(indices[rows, None] - indices) == 1) |
            ((indices[rows, None] == 0) & (indices == lengths[rows, None] - 1)))
        left, right = np.nonzero(candidate & ~(same & adjacent))
        if not len(left):
            continue
        left = rows[left]
        a, b, c, d = starts[left], ends[left], starts[right], ends[right]
        ab_c, ab_d = _cross(b - a, c - a), _cross(b - a, d - a)
        cd_a, cd_b = _cross(d - c, a - c), _cross(d - c, b - c)
        if np.any((ab_c * ab_d <= 1e-24) & (cd_a * cd_b <= 1e-24)):
            return True
    return False


def _containment(rings):
    samples = np.asarray([ring[0] for ring in rings])
    matrix = np.column_stack([_inside(samples, ring) for ring in rings])
    np.fill_diagonal(matrix, False)
    return matrix


def _resample_boundaries(rings, edge_length, scale, budget):
    counts = [np.maximum(1, np.ceil(np.linalg.norm((np.roll(ring, -1, axis=0) - ring) * scale, axis=1) / edge_length).astype(np.int64)) for ring in rings]
    if sum(int(values.sum()) for values in counts) > budget:
        raise VertexBudgetError("轮廓超过顶点预算；请增大边长或关闭精细轮廓")
    output = []
    for ring, lengths in zip(rings, counts):
        output.append(np.concatenate([a + (b - a) * (np.arange(count) / count)[:, None]
                                      for a, b, count in zip(ring, np.roll(ring, -1, axis=0), lengths)]))
    return output


def _uniform_outline(points, spacing):
    """Arc-length samples used only for fitting and bounded-distance checks."""
    delta = np.roll(points, -1, axis=0) - points
    lengths = np.linalg.norm(delta, axis=1)
    cumulative = np.concatenate(([0.], np.cumsum(lengths)))
    count = max(4, int(math.ceil(cumulative[-1] / spacing)))
    distance = np.arange(count) * cumulative[-1] / count
    index = np.minimum(np.searchsorted(cumulative, distance, side="right") - 1, len(points) - 1)
    fraction = (distance - cumulative[index]) / np.maximum(lengths[index], 1e-15)
    return points[index] + delta[index] * fraction[:, None]


def _circle_outline(points, edge_length):
    centered = points - points.mean(axis=0)
    matrix = np.column_stack((2 * centered, np.ones(len(points))))
    fitted, _, rank, _ = np.linalg.lstsq(matrix, np.sum(centered ** 2, axis=1), rcond=None)
    center = fitted[:2] + points.mean(axis=0)
    radius_squared = fitted[2] + fitted[:2] @ fitted[:2]
    if rank != 3 or radius_squared < 12 ** 2:
        return None
    radius = math.sqrt(radius_squared)
    # A nearly straight arc can have tiny residuals and an enormous fitted
    # radius. A complete circle must span approximately its full diameter.
    if radius > .55 * float(np.ptp(points, axis=0).max()):
        return None
    relative = points - center
    residual = np.linalg.norm(relative, axis=1) - radius
    if np.max(np.abs(residual)) > .7 or np.mean(residual ** 2) > .3 ** 2:
        return None
    # Reject coherent ellipticity even when a small ellipse has sub-pixel error.
    angles = np.arctan2(relative[:, 1], relative[:, 0])
    harmonics = np.column_stack((np.cos(2 * angles), np.sin(2 * angles), np.ones(len(angles))))
    ellipticity = np.linalg.lstsq(harmonics, residual, rcond=None)[0]
    if np.linalg.norm(ellipticity[:2]) > .15:
        return None
    # Bound the actual polygon's chord error, not merely its vertices' radii.
    count = max(32, int(math.ceil(math.pi / math.acos(1 - .15 / radius))),
                int(math.ceil(2 * math.pi * radius / edge_length)))
    if count > MAX_FRONT_VERTICES:
        return None
    theta = np.arange(count) * (2 * math.pi / count)
    return center + radius * np.column_stack((np.cos(theta), np.sin(theta)))


def _rectangle_outline(points):
    simple = _simplify_ring(points, .8, np.ones(2))
    delta = np.roll(simple, -1, axis=0) - simple
    lengths = np.linalg.norm(delta, axis=1)
    # Natural shapes without four long edges never enter the line fitter.
    longest = np.argsort(lengths)[-4:]
    if len(longest) != 4 or min(lengths[longest]) < max(8., lengths.max() * .2):
        return None
    best = None
    for index in longest:
        angle = math.atan2(delta[index, 1], delta[index, 0])
        direction = np.array((math.cos(angle), math.sin(angle)))
        for _ in range(4):
            rotation = np.column_stack((direction, (-direction[1], direction[0])))
            local = points @ rotation
            bounds = np.array((local[:, 0].min(), local[:, 0].max(), local[:, 1].min(), local[:, 1].max()))
            distance = np.abs(local[:, (0, 0, 1, 1)] - bounds)
            groups = np.argmin(distance, axis=1)
            if min(np.count_nonzero(groups == side) for side in range(4)) < 8:
                break
            covariance = np.zeros((2, 2))
            for side in range(4):
                selected = points[groups == side]
                centered = selected - selected.mean(axis=0)
                covariance += (1 if side < 2 else -1) * (centered.T @ centered)
            direction = np.linalg.eigh(covariance)[1][:, 0]
        else:
            rotation = np.column_stack((direction, (-direction[1], direction[0])))
            local = points @ rotation
            bounds = np.array((local[:, 0].min(), local[:, 0].max(), local[:, 1].min(), local[:, 1].max()))
            groups = np.argmin(np.abs(local[:, (0, 0, 1, 1)] - bounds), axis=1)
            if min(np.count_nonzero(groups == side) for side in range(4)) < 8:
                continue
            bounds = np.array([local[groups == side, 0 if side < 2 else 1].mean() for side in range(4)])
            left, right, bottom, top = bounds
            if min(right - left, top - bottom) < 24:
                continue
            corners = np.array(((left, bottom), (right, bottom), (right, top), (left, top))) @ rotation.T
            residual = boundary_distance(points, [corners])
            score = float(np.mean(residual ** 2))
            if residual.max() <= .7 and score <= .3 ** 2 and (best is None or score < best[0]):
                best = (score, corners)
    return None if best is None else best[1]


def _regular_outline(rings, mask, lasso, scale, edge_length):
    """Conservative sub-pixel cleanup of complete circles and rectangles only.

    No semantic/3D classification: a single uncut, hole-free alpha boundary must
    already agree with the fitted primitive. All other contours retain the old
    path. Distances are in isotropic analysis-pixel units, including rectangular
    images. Sampling both boundaries at <= .5 px and limiting sample distances
    to .74 px bounds their continuous Hausdorff distance by < 1 analysis pixel.
    """
    if len(rings) != 1 or signed_area(rings[0]) <= 0 or len(rings[0]) > 8192:
        return None, None
    if mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any():
        return None, None
    # A one-pixel moat inside the lasso prevents straight lasso cuts from being
    # mistaken for object edges, including diagonal/sub-pixel cuts.
    protected = np.pad(lasso, 1)
    safe = np.ones_like(lasso)
    for dy in range(3):
        for dx in range(3):
            safe &= protected[dy:dy + mask.shape[0], dx:dx + mask.shape[1]]
    if np.any(mask & ~safe):
        return None, None
    pixel_scale = np.asarray(scale) * max(mask.shape)
    original = rings[0] * pixel_scale
    samples = _uniform_outline(original, .5)
    # Detail-rich silhouettes are declined before any expensive fitting.
    if len(samples) > 16384:
        return None, None
    fitted = _circle_outline(samples, edge_length * max(mask.shape))
    kind = "circle"
    if fitted is None:
        fitted = _rectangle_outline(samples)
        kind = "rectangle"
    if fitted is None:
        return None, None
    # Boundary distance alone cannot distinguish a very thin, almost closed
    # C/U-shaped strip from the filled disk/box. Preserve the original domain.
    area = signed_area(original)
    if abs(signed_area(fitted) - area) > .01 * area:
        return None, None
    candidate = _uniform_outline(fitted, .5)
    if (boundary_distance(samples, [fitted]).max() > .74
            or boundary_distance(candidate, [original]).max() > .74):
        return None, None
    return fitted / pixel_scale, kind


def _analytic_selection(path_uv):
    """Clip a simple convex four-corner selection to the source image exactly."""
    ring = np.asarray(path_uv, dtype=float)
    if ring.shape != (4, 2):
        return None
    sides = np.roll(ring, -1, axis=0) - ring
    turns = _cross(sides, np.roll(sides, -1, axis=0))
    if not (np.all(turns > 1e-12) or np.all(turns < -1e-12)):
        return None
    for axis, bound, sign in ((0, 0., 1.), (0, 1., -1.), (1, 0., 1.), (1, 1., -1.)):
        clipped = []
        if len(ring) < 3:
            return None
        previous = ring[-1]
        previous_inside = sign * (previous[axis] - bound) >= 0.
        for point in ring:
            inside = sign * (point[axis] - bound) >= 0.
            if inside != previous_inside:
                fraction = (bound - previous[axis]) / (point[axis] - previous[axis])
                crossing = previous + fraction * (point - previous)
                crossing[axis] = bound
                clipped.append(crossing)
            if inside:
                clipped.append(point)
            previous, previous_inside = point, inside
        ring = np.asarray(clipped)
    if len(ring) < 3:
        return None
    ring = ring[np.any(abs(ring-np.roll(ring, 1, axis=0)) > 1e-12, axis=1)]
    if len(ring) < 3 or abs(signed_area(ring)) <= 1e-12:
        return None
    return ring if signed_area(ring) > 0 else ring[::-1]


def analyze_cutout(alpha, path_uv, *, max_side=1024, alpha_threshold=.1,
                   fine_outline=True, edge_length=.02, max_vertices=MAX_FRONT_VERTICES,
                   preserve_holes=False, refine_edges=False, edge_guidance=None):
    """Analyze a lasso/alpha intersection and prepare constrained CDT inputs.

    ``rings`` carry CCW outer/CW hole points, signed UV area and component id.
    ``vertices`` starts with boundary points then contains isotropic grid points;
    ``edges`` indexes only boundary constraints. These are input IDs, NOT a
    promise that Blender CDT output keeps them. Use points_in_domain on output
    triangle centroids and derive output boundary edges from kept triangles.
    """
    started = time.perf_counter()
    if not math.isfinite(alpha_threshold) or not 0 <= alpha_threshold < 1:
        raise ValueError("Alpha 阈值必须大于等于 0 且小于 1")
    if not math.isfinite(edge_length) or not .0001 <= edge_length <= 1:
        raise ValueError("边长必须在 0.0001–1 范围内")
    if not 16 <= max_vertices <= MAX_TERRAIN_FRONT_VERTICES or int(max_vertices) != max_vertices:
        raise ValueError("正面顶点预算必须在 16–32768 范围内")
    cache_key = (_cache.analysis_key('cutout', alpha, path_uv, edge_guidance,
        (max_side, alpha_threshold, fine_outline, edge_length, max_vertices, preserve_holes, refine_edges))
        if _cache is not None else None)
    cached = _cache.get(cache_key) if _cache is not None else None
    if cached is not None:
        cached['stats']['seconds'] = time.perf_counter() - started
        return cached
    reduced = area_downsample(alpha, max_side)
    if refine_edges:
        from .image_features import refine_alpha
        reduced = refine_alpha(reduced, edge_guidance, threshold=alpha_threshold)
    source_height, source_width = np.shape(alpha)
    scale = np.asarray((source_width / max(source_width, source_height), source_height / max(source_width, source_height)))
    height, width = reduced.shape
    lasso = rasterize_path(path_uv, width, height)
    mask = lasso & (reduced > alpha_threshold)
    if int(mask.sum()) < 4:
        raise ValueError("圈选区域没有足够的可见像素；请扩大范围或降低 Alpha 阈值")
    discarded = 0
    if not fine_outline:
        mask, discarded = _filter_fragments(mask, max(4, float(mask.sum()) * .001))
        if not mask.any():
            raise ValueError("圈选区域过小或仅有碎片；请扩大范围或打开精细轮廓")
    signed = np.where(lasso, reduced - alpha_threshold, -max(alpha_threshold, 1e-7))
    signed = np.where(mask, np.maximum(signed, 1e-7), np.minimum(signed, -1e-7))
    # Only the complete original alpha can prove there are no image boundaries
    # inside the selection. A reduced image may already have lost a tiny hole.
    analytic = (_analytic_selection(path_uv)
                if fine_outline and np.min(alpha) > alpha_threshold else None)
    if analytic is not None:
        rings, raw_count = [analytic], len(analytic)
    else:
        rings, raw_count = _marching_rings(signed, mask)
    if not fine_outline and not preserve_holes:
        # Removing negative rings fills holes. Nested positive islands then
        # belong to the filled outer region and must not toggle parity again.
        outers = [ring for ring in rings if signed_area(ring) > 0]
        hierarchy = _containment(outers)
        area_floor = max(4 / (width * height), float(mask.sum()) / (width * height) * .001)
        retained = [ring for i, ring in enumerate(outers) if not hierarchy[i].any() and signed_area(ring) >= area_floor]
        discarded += len(outers) - len(retained)
        rings = retained
    if not rings:
        raise ValueError("圈选区域过小或仅有碎片；请扩大范围或打开精细轮廓")
    original_rings = rings
    # Fine outlines keep sub-pixel fidelity (smooth curves are not reduced to
    # a few long chords); coarse outlines simplify at half the edge length.
    tolerance = .6 / max(width, height) if fine_outline else edge_length * .5
    regular, regular_kind = (_regular_outline(rings, mask, lasso, scale, edge_length)
                             if fine_outline and analytic is None else (None, None))
    simplified = ([analytic] if analytic is not None else [regular] if regular is not None
                  else [_simplify_ring(ring, tolerance, scale) for ring in rings])
    if sum(len(ring) for ring in simplified) > max_vertices:
        raise VertexBudgetError("轮廓超过顶点预算；请增大边长或关闭精细轮廓")
    # Narrow shapes/holes can make RDP chords cross or change nesting. Preserve
    # the original boundary rather than silently changing domain topology.
    fallback = (_has_crossings(simplified) or not np.array_equal(_containment(simplified), _containment(rings)))
    rings = original_rings if fallback else simplified
    rings = _resample_boundaries(rings, edge_length, scale, max_vertices)
    boundary_count = sum(len(ring) for ring in rings)
    if boundary_count > max_vertices:
        raise VertexBudgetError("轮廓超过顶点预算；请增大边长或关闭精细轮廓")
    areas = [signed_area(ring) for ring in rings]
    positive_ids = [index for index, value in enumerate(areas) if value > 0]
    component_ids = {ring_id: index for index, ring_id in enumerate(positive_ids)}
    hierarchy = _containment(rings)
    records = []
    for index, ring in enumerate(rings):
        if areas[index] > 0:
            component = component_ids[index]
        else:
            parents = [candidate for candidate in positive_ids if hierarchy[index, candidate]]
            if not parents:
                raise ValueError("孔洞没有可用外边界；请调整轮廓设置")
            component = component_ids[min(parents, key=lambda parent: areas[parent])]
        records.append({"points": ring.tolist(), "is_hole": areas[index] < 0,
                        "component": component, "area": areas[index]})
    vertices, edges = [], []
    for ring in rings:
        base = len(vertices)
        vertices.extend(ring.tolist())
        edges.extend((base + index, base + (index + 1) % len(ring)) for index in range(len(ring)))
    boundaries = np.asarray(vertices)
    minimum, maximum = boundaries.min(axis=0), boundaries.max(axis=0)
    steps = edge_length / scale
    counts = np.maximum(0, np.ceil((maximum - minimum) / steps).astype(np.int64))
    if int(counts[0]) * int(counts[1]) > max_vertices * 8:
        raise VertexBudgetError("网格采样超过预算；请增大边长")
    xx = minimum[0] + (np.arange(counts[0]) + .5) * steps[0]
    yy = minimum[1] + (np.arange(counts[1]) + .5) * steps[1]
    grid = np.stack(np.meshgrid(xx, yy), axis=-1).reshape(-1, 2)
    interior = grid[points_in_domain(grid, rings)]
    interior = interior[boundary_distance(interior, rings, scale) > edge_length * .5]
    if len(vertices) + len(interior) > max_vertices:
        raise VertexBudgetError(f"剪出网格超过 {max_vertices} 个正面顶点预算；请增大边长")
    vertices.extend(interior.tolist())
    if not fine_outline and not preserve_holes:
        mask = np.zeros((height, width), dtype=bool)
        for ring in rings:
            mask ^= rasterize_path(ring, width, height)
    result = {"rings": records, "vertices": vertices, "edges": edges, "boundary_count": boundary_count,
            "mask": mask, "resolution": (width, height), "metric_scale": tuple(float(x) for x in scale),
            "stats": {"source_resolution": (source_width, source_height), "analysis_resolution": (width, height),
                      "raw_boundary_vertices": raw_count, "boundary_vertices": boundary_count,
                      "interior_vertices": len(interior), "components": len(positive_ids),
                      "holes": sum(area < 0 for area in areas), "discarded_islands": discarded,
                      "simplification_fallback": fallback, "regularized": regular_kind if not fallback else None,
                      "edge_refinement": bool(refine_edges),
                      "analytic_selection": analytic is not None,
                      "seconds": time.perf_counter() - started}}
    if _cache is not None:
        _cache.put(cache_key, result)
    return result
