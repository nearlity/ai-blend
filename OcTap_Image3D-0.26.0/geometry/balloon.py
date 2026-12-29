"""Bounded per-island round-section balloon field; no Blender or external solver."""
import math

import numpy as np

try:
    from . import cache as _cache
except ImportError:  # Standalone pure-function callers do not need a cache.
    _cache = None

MAX_VERTICES = 65536
MAX_DISTANCE_PAIRS = 128_000_000
PAIR_CHUNK = 262144


def continue_depth_on_mesh(points, triangles, values, valid):
    """Extend unsupported depth through this mesh, never across alpha gaps.

    Measured samples are immutable anchors, including cliffs. Image-space
    hole filling may borrow depth across an occlusion; only unsupported mesh
    vertices are replaced here. A component without anchors keeps a constant
    local median, rather than borrowing from another object part.
    """
    xy = np.asarray(points, dtype=float)
    original = np.asarray(values, dtype=float)
    known = np.asarray(valid, dtype=bool).copy()
    faces = np.asarray(triangles, dtype=np.intp)
    if (xy.ndim != 2 or xy.shape[1] < 2 or not 1 <= len(xy) <= MAX_VERTICES
            or original.shape != (len(xy),) or known.shape != original.shape
            or faces.ndim != 2 or faces.shape[1] != 3
            or np.any(faces < 0) or np.any(faces >= len(xy))
            or not np.isfinite(xy).all() or not np.isfinite(original).all()):
        raise ValueError('深度延拓网格无效')
    result = original.copy()
    report = dict(unsupported_vertices=int((~known).sum()), changed_vertices=0,
                  unseeded_components=0, unseeded_vertices=0, propagation_fallback_vertices=0,
                  max_change=0.)
    if known.all():
        return result, report
    cache_key = (_cache.array_key('mesh_depth_continuation_v1', (xy, faces, original, known))
                 if _cache is not None else None)
    cached = _cache.get(cache_key) if _cache is not None else None
    if cached is not None:
        return cached
    edges = np.unique(np.sort(np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]],
                                             faces[:, [2, 0]])), axis=1), axis=0)
    parent = np.arange(len(xy))
    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index
    for a, b in edges:
        parent[find(b)] = find(a)
    groups = {}
    for index in range(len(xy)):
        groups.setdefault(find(index), []).append(index)
    fixed = known.copy()
    for members in groups.values():
        ids = np.asarray(members)
        if known[ids].all():
            continue
        if not known[ids].any():
            result[ids] = float(np.median(original[ids]))
            fixed[ids] = known[ids] = True
            report['unseeded_components'] += 1
            report['unseeded_vertices'] += len(ids)
            continue
        # Affine input needs no repair, including a valid planar slope through
        # a masked sample. Preserve its exact floating-point values.
        design = np.column_stack((xy[ids, :2], np.ones(len(ids))))
        anchors = known[ids]
        coefficient, _, rank, _ = np.linalg.lstsq(design[anchors], original[ids[anchors]], rcond=None)
        plane = design @ coefficient
        if rank == 3 and np.max(abs(plane-original[ids])) <= max(1., float(np.ptp(original[ids]))) * 1e-9:
            fixed[ids] = known[ids] = True
    a = np.r_[edges[:, 0], edges[:, 1]]
    b = np.r_[edges[:, 1], edges[:, 0]]
    distance = np.linalg.norm(xy[a, :2]-xy[b, :2], axis=1)
    weight = 1. / np.maximum(distance, max(float(np.ptp(xy[:, :2], axis=0).max()), 1.) * 1e-9)
    for _ in range(64):
        if known.all():
            break
        active = weight * known[b]
        total = np.bincount(a, weights=active, minlength=len(xy))
        summed = np.bincount(a, weights=active*result[b], minlength=len(xy))
        grow = ~known & (total > 0)
        if not grow.any():
            break
        result[grow] = summed[grow]/total[grow]
        known[grow] = True
    # Very long unsupported branches have a fixed work budget. Their fallback
    # is still local to their own connected component and is explicitly reported.
    for members in groups.values():
        ids = np.asarray(members)
        missing = ids[~known[ids]]
        if len(missing):
            result[missing] = float(np.median(result[ids[known[ids]]]))
            report['propagation_fallback_vertices'] += len(missing)
    total = np.bincount(a, weights=weight, minlength=len(xy))
    movable = ~fixed & (total > 0)
    for _ in range(12):
        summed = np.bincount(a, weights=weight*result[b], minlength=len(xy))
        result[movable] = summed[movable]/total[movable]
    report.update(changed_vertices=int(np.count_nonzero(result != original)),
                  max_change=float(np.max(abs(result-original))))
    if _cache is not None:
        _cache.put(cache_key, (result, report))
    return result, report


def depth_guided_radius(relief, base, radius, supported=None, *, preserve_cavities=False):
    """Reduce pillow-like inflation on locally shallow observed surfaces.

    Width still bounds the volume. Depth can reduce this prior by at most 45%,
    never enlarge a thin appendage or erase it; unsupported samples retain it.
    A globally uninformative field cannot establish local thickness differences.
    """
    relief, base, radius = (np.asarray(value, dtype=np.float32) for value in (relief, base, radius))
    if relief.shape != base.shape or relief.shape != radius.shape or not all(np.isfinite(v).all() for v in (relief,base,radius)) or np.any(radius<0):
        raise ValueError('局部体积数据无效')
    good=np.ones(radius.shape,bool) if supported is None else np.asarray(supported,dtype=bool)
    if good.shape!=radius.shape:raise ValueError('局部体积支持域无效')
    active=good & (radius>1e-8)
    signal=abs(relief-base)
    if not active.any() or np.quantile(signal[active]/radius[active],.9)<.025:
        return radius.copy()
    if preserve_cavities:
        # A depression is evidence of lower thickness. Treating it as a
        # protrusion adds radius under ear hollows and between limbs.
        signal = np.maximum(relief - base, 0.)
    weight=.55+.45*np.divide(signal,signal+.15*radius,out=np.zeros_like(radius),where=(signal+.15*radius)>1e-12)
    return np.where(good,radius*weight,radius).astype(np.float32)


def local_depth_relief(relief, base, radius, *, signed=False):
    """Bound AI detail by local width, retaining the legacy positive-only default.

    New signed-depth callers keep both depressions and protrusions within
    40% of the local radius. Zero-width outline samples always retain the seam.
    """
    relief, base, radius = (np.asarray(value, dtype=np.float32) for value in (relief, base, radius))
    if (relief.shape != base.shape or relief.shape != radius.shape
            or not all(np.isfinite(value).all() for value in (relief, base, radius))
            or np.any(radius < 0)):
        raise ValueError('局部深度与轮廓半径无效')
    residual = relief-base
    magnitude = np.abs(residual) if signed else np.maximum(residual, 0.)
    limited = np.divide(radius*magnitude, radius+magnitude,
        out=np.zeros_like(radius), where=(radius+magnitude)>1e-12)
    if signed:
        limited *= np.sign(residual)
    return base + .4*limited


def refine_boundary_chords(points, triangles, *, max_vertices=MAX_VERTICES // 2):
    """Split pinched symmetric seams before assigning per-point height fields.

    A triangulation may connect two boundary points through an interior chord.
    Pinning both endpoints to z=0 would join four mirrored faces on that chord.
    Shared chord midpoints and a local face center avoid those interior zero
    seams while preserving the original outline, holes, winding and UV domain.
    The front budget defaults to half the total double-layer vertex limit.
    """
    vertices = [tuple(float(value) for value in point) for point in points]
    faces = [tuple(int(index) for index in face) for face in triangles]
    if not vertices or any(len(point) not in (2, 3) or not all(math.isfinite(value) for value in point) for point in vertices):
        raise ValueError("鼓起细分顶点无效")
    if len({len(point) for point in vertices}) != 1:
        raise ValueError("鼓起细分顶点维度不一致")
    edges = {}
    for face in faces:
        if len(face) != 3 or len(set(face)) != 3 or any(not 0 <= index < len(vertices) for index in face):
            raise ValueError("鼓起细分三角索引无效")
        for a, b in zip(face, face[1:] + face[:1]):
            edge = tuple(sorted((a, b)))
            edges[edge] = edges.get(edge, 0) + 1
            if edges[edge] > 2:
                raise ValueError("鼓起细分不支持非流形边")
    boundary = {index for edge, count in edges.items() if count == 1 for index in edge}
    chords = {edge for edge, count in edges.items() if count == 2 and all(index in boundary for index in edge)}
    affected = [face for face in faces if all(index in boundary for index in face)
                or any(tuple(sorted((a, b))) in chords for a, b in zip(face, face[1:] + face[:1]))]
    predicted = len(vertices) + len(chords) + len(affected)
    if predicted > max_vertices:
        raise ValueError(f"鼓起闭合细分需要 {predicted:,} 个前表面顶点，超过 {max_vertices:,}；请增加边长")
    midpoints = {}
    for a, b in sorted(chords):
        midpoints[(a, b)] = len(vertices)
        vertices.append(tuple((first + second) * .5 for first, second in zip(vertices[a], vertices[b])))
    affected = set(affected)
    refined = []
    for face in faces:
        if face not in affected:
            refined.append(face)
            continue
        center = len(vertices)
        vertices.append(tuple(sum(vertices[index][axis] for index in face) / 3. for axis in range(len(vertices[0]))))
        ring = []
        for a, b in zip(face, face[1:] + face[:1]):
            ring.append(a)
            middle = midpoints.get(tuple(sorted((a, b))))
            if middle is not None:
                ring.append(middle)
        refined.extend((a, b, center) for a, b in zip(ring, ring[1:] + ring[:1]))
    return vertices, refined


def _local_envelope(coordinates, distances):
    """Union of interior inscribed balls; a thick torso cannot inflate a remote leg.

    Every sample contributes its own ball. A bounded spatial selection supplies
    the other balls, with the largest inscribed radius in each square cell.
    Falling back to the sample's own radius preserves thin parts even when the
    seed budget is exhausted. No image classification or inferred back geometry.
    """
    count = len(coordinates)
    budget = max(1, min(2048, 16_000_000 // max(1, count)))
    seeds = np.arange(count)
    if count > budget:
        low = coordinates.min(axis=0)
        extent = np.maximum(np.ptp(coordinates, axis=0), 1e-12)
        cell = math.sqrt(float(np.prod(extent)) / budget)
        bins = np.floor((coordinates-low) / max(cell, 1e-12)).astype(np.int64)
        # Stable deterministic ordering: each occupied cell retains its largest ball.
        order = np.lexsort((-distances, bins[:, 1], bins[:, 0]))
        ordered = bins[order]
        first = np.r_[True, np.any(ordered[1:] != ordered[:-1], axis=1)]
        seeds = order[first]
        if len(seeds) > budget:
            seeds = seeds[np.linspace(0, len(seeds)-1, budget, dtype=int)]
    centers, radii2 = coordinates[seeds], distances[seeds] ** 2
    result = distances ** 2
    chunk = max(1, PAIR_CHUNK // max(1, len(seeds)))
    for start in range(0, count, chunk):
        query = coordinates[start:start+chunk]
        # A ball outside this block's bounding box cannot add positive height.
        # Keep the same seeds and exact envelope, with no spatial approximation.
        gap = np.maximum(np.maximum(query.min(axis=0)-centers,
                                    centers-query.max(axis=0)), 0.)
        possible = radii2 >= np.sum(gap*gap, axis=1)
        selected = centers[possible]
        if not len(selected):
            continue
        # Separate coordinates avoid the larger (query, seed, 2) temporary.
        dx = query[:, 0, None] - selected[None, :, 0]
        dy = query[:, 1, None] - selected[None, :, 1]
        np.square(dx, out=dx)
        np.square(dy, out=dy)
        dx += dy
        np.subtract(radii2[possible][None, :], dx, out=dx)
        result[start:start+len(query)] = np.maximum(result[start:start+len(query)],
            np.max(dx, axis=1))
    return np.sqrt(np.maximum(result, 0.))


def balloon_field(points, triangles, boundary_edges=None, *, max_distance_pairs=MAX_DISTANCE_PAIRS,
                  return_radius=False, local=False):
    """Return h=sqrt(d*(2R-d))/R using each connected island's own maximum d.

    XY coordinates are physical coordinates (not necessarily square image UVs).
    Distances are to boundary segments, including hole boundaries. Triangles
    determine island membership. The result is zero on every boundary vertex.
    A component with no interior samples stays flat; callers should add interior
    points during triangulation to obtain visible inflation.

    ``local=True`` uses the envelope of local inscribed balls, keeping thin
    limbs and necks proportional to their own width. The legacy default is
    retained for saved recipes and independent callers.
    ``return_radius`` additionally returns each vertex's island radius R in the
    same physical units, so callers can build size-relative inflation h*R.
    """
    coordinates = np.asarray(points, dtype=np.float64)
    if coordinates.ndim != 2 or coordinates.shape[1] not in (2, 3) or not 3 <= len(coordinates) <= MAX_VERTICES:
        raise ValueError("鼓起场需要 3–65,536 个二维或三维顶点")
    coordinates = coordinates[:, :2]
    if not np.all(np.isfinite(coordinates)):
        raise ValueError("鼓起顶点坐标必须有限")
    count = len(coordinates)
    faces = list(triangles)
    if not faces:
        raise ValueError("鼓起场需要非空三角网格")
    if boundary_edges is not None:
        boundary_edges = list(boundary_edges)
    cache_key = None
    if _cache is not None:
        try:
            cache_key = _cache.array_key('balloon', (coordinates, faces, boundary_edges),
                                   (max_distance_pairs, local))
        except (TypeError, ValueError):
            pass  # Ragged or invalid topology still reaches the original checks.
        cached = _cache.get(cache_key)
        if cached is not None:
            heights, radii = cached
            return (heights.tolist(), radii.tolist()) if return_radius else heights.tolist()
    parent = list(range(count))
    used = set()
    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index
    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra
    occurrences = {}
    for face in faces:
        if len(face) != 3 or any(not isinstance(index, (int, np.integer)) or not 0 <= index < count for index in face) or len(set(face)) != 3:
            raise ValueError("鼓起三角网格索引无效")
        a, b, c = (int(index) for index in face)
        used.update((a, b, c))
        union(a, b)
        union(a, c)
        for first, second in ((a, b), (b, c), (c, a)):
            edge = tuple(sorted((first, second)))
            occurrences[edge] = occurrences.get(edge, 0) + 1
            if occurrences[edge] > 2:
                raise ValueError("鼓起场不支持非流形边")
    if len(used) != count:
        raise ValueError("鼓起场包含不属于三角形的孤立顶点")
    actual_boundary = {edge for edge, instances in occurrences.items() if instances == 1}
    if boundary_edges is not None:
        supplied = set()
        for edge in boundary_edges:
            if len(edge) != 2 or any(not isinstance(index, (int, np.integer)) or not 0 <= index < count for index in edge):
                raise ValueError("鼓起边界索引无效")
            supplied.add(tuple(sorted(int(index) for index in edge)))
        if supplied != actual_boundary:
            raise ValueError("鼓起边界与三角网格不一致")
    components, boundaries = {}, {}
    for index in range(count):
        components.setdefault(find(index), []).append(index)
    for edge in sorted(actual_boundary):
        boundaries.setdefault(find(edge[0]), []).append(edge)
    work = sum(len(vertices) * len(boundaries.get(key, [])) for key, vertices in components.items())
    if type(max_distance_pairs) is not int or max_distance_pairs < 1 or work > max_distance_pairs:
        raise ValueError(f"鼓起距离计算需要 {work:,} 次比较，超过预算；请增加边长或简化轮廓")
    heights = np.zeros(count, dtype=np.float64)
    radii = np.zeros(count, dtype=np.float64)
    for key, vertices in components.items():
        edges = boundaries.get(key)
        if not edges:
            raise ValueError("鼓起区域没有边界")
        boundary_vertices = {index for edge in edges for index in edge}
        interior = np.asarray([index for index in vertices if index not in boundary_vertices], dtype=np.intp)
        if not len(interior):
            continue
        segments = np.asarray(edges, dtype=np.intp)
        a, b = coordinates[segments[:, 0]], coordinates[segments[:, 1]]
        delta = b - a
        lengths_squared = np.einsum("ij,ij->i", delta, delta)
        if not np.all(np.isfinite(lengths_squared)) or np.any(lengths_squared <= 0):
            raise ValueError("鼓起边界含退化或过大线段")
        nearest = np.full(len(interior), np.inf, dtype=np.float64)
        point_chunk = min(512, len(interior))
        edge_chunk = max(1, PAIR_CHUNK // point_chunk)
        for start in range(0, len(interior), point_chunk):
            query = coordinates[interior[start:start + point_chunk]]
            distances = np.full(len(query), np.inf, dtype=np.float64)
            for first in range(0, len(edges), edge_chunk):
                stops = slice(first, first + edge_chunk)
                offset = query[:, None, :] - a[stops][None, :, :]
                factor = np.clip(np.einsum("ijk,jk->ij", offset, delta[stops]) / lengths_squared[stops], 0., 1.)
                offset -= factor[:, :, None] * delta[stops][None, :, :]
                squared = np.einsum("ijk,ijk->ij", offset, offset)
                distances = np.minimum(distances, np.min(squared, axis=1))
            nearest[start:start + len(query)] = np.sqrt(np.maximum(distances, 0.))
        maximum = float(np.max(nearest))
        if not math.isfinite(maximum):
            raise ValueError("鼓起距离计算产生非有限值")
        if maximum > 0:
            ratio = np.clip(nearest / maximum, 0., 1.)
            heights[interior] = (_local_envelope(coordinates[interior], nearest) / maximum
                if local else np.sqrt(np.maximum(ratio * (2. - ratio), 0.)))
            radii[np.asarray(vertices, dtype=np.intp)] = maximum
    if _cache is not None:
        _cache.put(cache_key, (heights, radii))
    if return_radius:
        return heights.tolist(), radii.tolist()
    return heights.tolist()


def boundary_interpolation(points, triangles, values, *, max_distance_pairs=MAX_DISTANCE_PAIRS, power=2.):
    """Smoothly extend each island's boundary values into its interior.

    Inverse-distance weighting uses only boundary vertices of the same connected
    island, so separate islands never borrow each other's rim. Boundary
    vertices keep their own value exactly. Used as the symmetric-depth seam
    reference: (depth - base) is zero on the outline and smooth inside.
    """
    coordinates = np.asarray(points, dtype=np.float64)
    if coordinates.ndim != 2 or coordinates.shape[1] not in (2, 3) or not 3 <= len(coordinates) <= MAX_VERTICES:
        raise ValueError("边界插值需要 3–65,536 个顶点")
    coordinates = coordinates[:, :2]
    data = np.asarray(values, dtype=np.float64)
    if data.shape != (len(coordinates),) or not np.isfinite(data).all() or not np.isfinite(coordinates).all():
        raise ValueError("边界插值输入必须为有限数值")
    count = len(coordinates)
    parent = list(range(count))
    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index
    occurrences = {}
    for face in triangles:
        a, b, c = (int(index) for index in face)
        for first, second in ((a, b), (b, c), (c, a)):
            ra, rb = find(first), find(second)
            if ra != rb:
                parent[rb] = ra
            edge = (min(first, second), max(first, second))
            occurrences[edge] = occurrences.get(edge, 0) + 1
    boundary = {index for edge, total in occurrences.items() if total == 1 for index in edge}
    groups = {}
    for index in range(count):
        groups.setdefault(find(index), []).append(index)
    result = data.copy()
    work = 0
    for members in groups.values():
        rim = [index for index in members if index in boundary]
        work += len(members) * len(rim)
    if work > max_distance_pairs:
        raise ValueError("边界插值计算量超过预算")
    for members in groups.values():
        rim = np.asarray([index for index in members if index in boundary], dtype=np.intp)
        inner = np.asarray([index for index in members if index not in boundary], dtype=np.intp)
        if not len(rim) or not len(inner):
            continue
        rim_xy, rim_value = coordinates[rim], data[rim]
        chunk = max(1, PAIR_CHUNK // max(1, len(rim)))
        for start in range(0, len(inner), chunk):
            query = inner[start:start + chunk]
            delta = coordinates[query][:, None, :] - rim_xy[None, :, :]
            squared = np.maximum(np.einsum("ijk,ijk->ij", delta, delta), 1e-24)
            weight = squared ** (-power * .5)
            result[query] = (weight @ rim_value) / weight.sum(axis=1)
    return result.tolist()
