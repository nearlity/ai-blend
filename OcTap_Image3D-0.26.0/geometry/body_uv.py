"""Per-face color charts; source projection remains a separate, immutable UV set."""
import hashlib
import math

import numpy as np

LAYOUT_VERSION = 10
PADDING = 3


def atlas_input_signature(rgba, analysis, result, *, width, height, fit=None,
                          payload=None, parameters=None, max_size=4096):
    """Hash all bake inputs before doing any surface rasterization."""
    fit, payload = fit or {}, payload or {}
    # Layout v10 owns this generated-cache namespace; image/job/package SHA256
    # identities remain unchanged. BLAKE2 reads the same complete input bytes.
    signature = hashlib.blake2b(digest_size=32)
    for value in (np.asarray(rgba, np.float32), np.asarray(analysis['mask'], bool),
                  np.asarray(result['vertices'], float), np.asarray(result['uv'], float),
                  np.asarray(result['surface']), np.asarray(result.get('face_smooth', [])),
                  np.asarray([] if fit.get('camera_transform') is None else fit['camera_transform']),
                  np.asarray([] if payload.get('intrinsics') is None else payload['intrinsics'])):
        value = np.ascontiguousarray(value)
        signature.update(str((value.shape, value.dtype.str)).encode())
        signature.update(memoryview(value).cast('B'))
    signature.update(repr((LAYOUT_VERSION, width, height, max_size,
        [tuple(face) for face in result['faces']], list(result.get('face_regions', [])),
        result.get('stats', {}).get('kind', analysis.get('resolved_kind', '')),
        tuple(payload.get('crop_uv', (0, 0, 1, 1))), parameters or {})).encode())
    return signature.hexdigest()


def _normal(points):
    # Scalar components avoid repeated NumPy axis dispatch for 3/4-corner
    # facets while retaining the same triangle-fan area and rejection gate.
    value = np.zeros(3)
    for i in range(1, len(points) - 1):
        a, b = points[i] - points[0], points[i + 1] - points[0]
        value += (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])
    length = np.linalg.norm(value)
    if length < 1e-14:
        raise ValueError('体块包含退化面，无法展开颜色坐标')
    return value / length


def _chart_batch(vertices, faces, semantics, eye):
    """Bounded facet setup, retaining scalar dot/norm evaluation order."""
    charts = [None] * len(faces)
    groups = {}
    for index, face in enumerate(faces):
        groups.setdefault(len(face), []).append(index)
    for corners, indices in groups.items():
        points = vertices[np.asarray([faces[index] for index in indices])]
        normal = np.zeros((len(indices), 3))
        for corner in range(1, corners-1):
            a, b = points[:, corner]-points[:, 0], points[:, corner+1]-points[:, 0]
            normal += np.stack((a[:, 1]*b[:, 2]-a[:, 2]*b[:, 1],
                a[:, 2]*b[:, 0]-a[:, 0]*b[:, 2], a[:, 0]*b[:, 1]-a[:, 1]*b[:, 0]), axis=1)
        length = np.asarray([np.linalg.norm(value) for value in normal])
        if np.any(length < 1e-14):
            raise ValueError('体块包含退化面，无法展开颜色坐标')
        normal /= length[:, None]
        edges = np.empty_like(points)
        edges[:, :-1] = points[:, 1:] - points[:, :-1]
        edges[:, -1] = points[:, 0] - points[:, -1]
        u = edges[np.arange(len(indices)), np.argmax(np.linalg.norm(edges, axis=2), axis=1)]
        u /= np.asarray([np.linalg.norm(value) for value in u])[:, None]
        v = np.stack((normal[:, 1]*u[:, 2]-normal[:, 2]*u[:, 1],
            normal[:, 2]*u[:, 0]-normal[:, 0]*u[:, 2],
            normal[:, 0]*u[:, 1]-normal[:, 1]*u[:, 0]), axis=1)
        delta = points - points[:, :1]
        local = np.empty((len(indices), corners, 2))
        for row in range(len(indices)):
            local[row, :, 0], local[row, :, 1] = delta[row] @ u[row], delta[row] @ v[row]
        minimum = local.min(axis=1)
        extent = local.max(axis=1) - minimum
        if np.any(extent <= 1e-14):
            raise ValueError('体块颜色面无法展开')
        for row, index in enumerate(indices):
            view = np.array((0., 0., 1.)) if eye is None else eye - points[row].mean(0)
            view /= np.linalg.norm(view)
            charts[index] = dict(points=points[row], normal=normal[row], local=local[row],
                minimum=minimum[row], extent=extent[row], facing=float(normal[row] @ view),
                semantic=str(semantics[index]))
    return charts


def _project(points, width, height, camera=None, intrinsic=None, crop=(0, 0, 1, 1)):
    points = np.asarray(points, float)
    if camera is None:
        return np.stack((points[..., 0] / width + .5, points[..., 1] / height + .5), -1), -points[..., 2]
    camera_points = points @ camera[:3, :3].T + camera[:3, 3]
    depth = -camera_points[..., 2]
    safe = np.maximum(depth, 1e-10)
    uv = np.stack((intrinsic[0, 0] * camera_points[..., 0] / safe + intrinsic[0, 2],
                   intrinsic[1, 1] * camera_points[..., 1] / safe + 1 - intrinsic[1, 2]), -1)
    return uv * np.asarray(crop[2:]) + np.asarray(crop[:2]), depth


def _barycentric(points, triangle):
    a, b, c = triangle
    e, f = b - a, c - a
    determinant = e[0] * f[1] - e[1] * f[0]
    if abs(determinant) < 1e-18:
        return None
    q = points - a
    u = (q[..., 0] * f[1] - q[..., 1] * f[0]) / determinant
    v = (e[0] * q[..., 1] - e[1] * q[..., 0]) / determinant
    return np.stack((1 - u - v, u, v), -1)


def _depth_buffer(vertices, faces, projection, shape, perspective):
    return _consume(_depth_buffer_steps(vertices, faces, projection, shape, perspective))


def _consume(steps):
    while True:
        try:
            next(steps)
        except StopIteration as done:
            return done.value


def _depth_buffer_steps(vertices, faces, projection, shape, perspective):
    """Rasterize bounded triangle batches with deterministic nearest ownership."""
    height, width = shape
    uv, depths = projection(vertices)
    raster = np.full(height*width, np.inf)
    owner = np.full(height*width, -1, np.int32)
    triangles, values = [], []
    triangle_offset = 0
    for start in range(0, len(faces), 256):
        end = min(start+256, len(faces))
        indices = np.asarray([[face[0], face[i], face[i+1]]
            for face in faces[start:end] for i in range(1,len(face)-1)])
        p = uv[indices]*(width,height)-.5
        z = depths[indices]
        lo = np.maximum(np.ceil(p.min(1)).astype(int), (0,0))
        hi = np.minimum(np.floor(p.max(1)).astype(int), (width-1,height-1))
        e, f = p[:,1]-p[:,0], p[:,2]-p[:,0]
        det = e[:,0]*f[:,1]-e[:,1]*f[:,0]
        valid = np.all(hi >= lo, -1) & (abs(det) >= 1e-18)
        if perspective:
            valid &= np.all(z > 0, -1)
        p,z,lo,hi,e,f,det = [value[valid] for value in (p,z,lo,hi,e,f,det)]
        triangles.extend(p); values.extend(1/z if perspective else z)
        sizes = hi-lo+1
        counts = sizes.prod(-1)
        batch_start = 0
        while batch_start < len(p):
            # Bound temporary pixel matrices independently of atlas resolution.
            batch_end = batch_start+1
            count = int(counts[batch_start])
            while batch_end < len(p) and count+counts[batch_end] <= 131072:
                count += int(counts[batch_end]); batch_end += 1
            offsets = np.concatenate(([0], np.cumsum(counts[batch_start:batch_end])))
            ids = np.repeat(np.arange(batch_start,batch_end), counts[batch_start:batch_end])
            pixel = np.arange(offsets[-1])-offsets[ids-batch_start]
            tw = sizes[ids,0]
            xy = np.stack((pixel % tw, pixel // tw), -1)+lo[ids]
            q = xy-p[ids,0]
            u = (q[:,0]*f[ids,1]-q[:,1]*f[ids,0])/det[ids]
            v = (e[ids,0]*q[:,1]-e[ids,1]*q[:,0])/det[ids]
            weights = np.stack((1-u-v,u,v), -1)
            if perspective:
                measured = 1/np.maximum(np.sum(weights/z[ids],-1),1e-12)
            else:
                measured = np.einsum('ij,ij->i', weights, z[ids])
            inside = np.all(weights >= -1e-7, -1)
            linear = (xy[:,1]*width+xy[:,0])[inside]
            measured = measured[inside]
            chosen = ids[inside]+triangle_offset
            # Pixel, depth, then input triangle order preserve strict '<'
            # ownership, including perfectly coplanar adjacent triangles.
            order = np.lexsort((chosen, measured, linear))
            linear, measured, chosen = linear[order], measured[order], chosen[order]
            first = np.concatenate(([True], linear[1:] != linear[:-1])) if len(linear) else np.empty(0,bool)
            linear, measured, chosen = linear[first], measured[first], chosen[first]
            nearer = measured < raster[linear]
            raster[linear[nearer]] = measured[nearer]
            owner[linear[nearer]] = chosen[nearer]
            batch_start = batch_end
        triangle_offset += len(p)
        yield end
    return owner.reshape(height,width), np.asarray(triangles), np.asarray(values), perspective


def _depth_at(buffer, uv):
    """Evaluate the raster's winning surface at the actual projected point.

    Pixel-center depth is not a valid occluder depth for a sloping surface.
    Its triangle must also contain this point, rather than be extrapolated
    across a silhouette or a shared edge into a neighbouring chart.
    """
    owner, triangles, values, perspective = buffer
    height, width = owner.shape
    xy = np.clip((uv * (width, height)).astype(int), (0, 0), (width-1, height-1))
    ids = owner[xy[..., 1], xy[..., 0]]
    if not len(triangles):
        return np.full(ids.shape, np.inf)
    chosen = np.maximum(ids, 0)
    triangle = triangles[chosen]
    point = uv * (width, height) - .5
    a = triangle[..., 0, :]
    e, f, q = triangle[..., 1, :] - a, triangle[..., 2, :] - a, point - a
    determinant = e[..., 0] * f[..., 1] - e[..., 1] * f[..., 0]
    u = (q[..., 0] * f[..., 1] - q[..., 1] * f[..., 0]) / determinant
    v = (e[..., 0] * q[..., 1] - e[..., 1] * q[..., 0]) / determinant
    contained = (ids >= 0) & (u >= -1e-7) & (v >= -1e-7) & (u + v <= 1 + 1e-7)
    # The same barycentric coordinates already test containment. Interpolating
    # vertex depth directly avoids a second, poorly conditioned plane solve
    # for a valid surface seen edge-on in the source camera.
    corners = values[chosen]
    value = (1 - u - v) * corners[..., 0] + u * corners[..., 1] + v * corners[..., 2]
    if perspective:
        value = 1 / np.maximum(value, 1e-12)
    return np.where(contained, value, np.inf)


def _sample(image, uv):
    height, width = image.shape[:2]
    xy = np.clip(uv * (width, height) - .5, (0, 0), (width - 1, height - 1))
    start = np.floor(xy).astype(int)
    end = np.minimum(start + 1, (width - 1, height - 1))
    weight = (xy - start)[..., None]
    a = image[start[..., 1], start[..., 0]] * (1 - weight[..., 0, :]) + image[start[..., 1], end[..., 0]] * weight[..., 0, :]
    b = image[end[..., 1], start[..., 0]] * (1 - weight[..., 0, :]) + image[end[..., 1], end[..., 0]] * weight[..., 0, :]
    return a * (1 - weight[..., 1, :]) + b * weight[..., 1, :]


def _extend_colors(image, selected, radius=8):
    """Extend only the selected boundary; never label the fill as observed.

    Raster silhouettes and an independently fitted surface cannot coincide at
    every subpixel. A bounded gutter prevents those small gaps from becoming
    repeated solid-color teeth when the hidden hemisphere is reflected.
    """
    pixels = image.copy()
    known = selected.copy()
    for _ in range(radius):
        weights = np.pad(known, 1)
        neighbours = ((0,0),(0,1),(0,2),(1,0),(1,2),(2,0),(2,1),(2,2))
        adjacent = np.zeros_like(known)
        for dy, dx in neighbours:
            adjacent |= weights[dy:dy+known.shape[0], dx:dx+known.shape[1]]
        grow = ~known & adjacent
        if not grow.any():
            break
        # Only the narrow newly reached boundary needs RGB interpolation.
        # Keep neighbour addition order identical to the full-image stencil.
        yy,xx = np.nonzero(grow)
        total = np.zeros((len(xx),3), pixels.dtype)
        count = np.zeros(len(xx), np.float32)
        for dy,dx in neighbours:
            valid = weights[yy+dy,xx+dx]
            y = np.clip(yy+dy-1,0,known.shape[0]-1)
            x = np.clip(xx+dx-1,0,known.shape[1]-1)
            total += pixels[y,x,:3]*valid[:,None]
            count += valid
        pixels[grow, :3] = total/count[:,None]
        known |= grow
    return pixels, known


def _trusted_color_mask(image, selected):
    """Use opaque interior RGB for generated fill, never an alpha fringe.

    Relative opacity also supports a uniformly translucent source. The small
    erosion concerns inferred color only; observed color/normal coverage still
    uses the original selection without erosion.
    """
    opaque = selected & (image[:, :, 3] >= float(image[selected, 3].max()) * .99)
    padded = np.pad(opaque, 1)
    interior = opaque.copy()
    for dy, dx in ((0,0),(0,1),(0,2),(1,0),(1,2),(2,0),(2,1),(2,2)):
        interior &= padded[dy:dy+opaque.shape[0], dx:dx+opaque.shape[1]]
    return interior if interior.any() else opaque


def _clean_edge_colors(image, extended, known):
    """Remove low-alpha fringe RGB before baking an opaque color atlas.

    Only a bounded reachable fringe changes. Opaque source RGB and all source
    alpha values are exact, and the caller's image array is never modified.
    """
    observed = image.copy()
    fringe = known & (image[:, :, 3] < .99)
    observed[fringe, :3] = extended[fringe, :3]
    return observed


def _pack(charts, density, limit):
    """Deterministic shelf packing with bounded total allocation."""
    for _attempt in range(32):
        sizes = [(max(2, int(math.ceil(c['extent'][0] * density))) + 2 * PADDING,
                  max(2, int(math.ceil(c['extent'][1] * density))) + 2 * PADDING) for c in charts]
        area = sum(w*h for w, h in sizes)
        widest = max(w for w, _h in sizes)
        width = min(limit, 2 ** math.ceil(math.log2(max(8, widest, math.sqrt(area) * 1.1))))
        positions = [None] * len(charts)
        x = y = row = 0
        for index in sorted(range(len(charts)), key=lambda i: (-sizes[i][1], i)):
            w, h = sizes[index]
            if x + w > width:
                y += row; x = row = 0
            positions[index] = (x, y, w, h)
            x += w; row = max(row, h)
        height = 2 ** math.ceil(math.log2(max(8, y + row)))
        if widest <= width and height <= limit:
            return (width, height), positions, density
        density *= .75
    raise ValueError('体块颜色图块超过预算')


def _surface_points(chart, width, height, rows=None):
    """Atlas pixel -> local face coordinate -> actual piecewise planar surface."""
    begin, end = rows if rows is not None else (0, height)
    yy, xx = np.mgrid[begin:end, 0:width]
    local = np.stack((xx / (width - 1), yy / (height - 1)), -1) * chart['extent'] + chart['minimum']
    best = np.full((end-begin, width), np.inf)
    points = np.zeros((end-begin, width, 3))
    polygon = np.zeros((end-begin, width), bool)
    for i in range(1, len(chart['points']) - 1):
        ids = [0, i, i + 1]
        weights = _barycentric(local, chart['local'][ids])
        if weights is None:
            continue
        inside = np.all(weights >= -1e-7, -1)
        polygon |= inside
        # Extend the nearest triangle's colors into the rectangle corners;
        # subsequent isolated padding cannot bleed from a neighbouring chart.
        bounded = np.maximum(weights, 0)
        bounded /= np.maximum(bounded.sum(-1, keepdims=True), 1e-12)
        distance = np.sum((bounded @ chart['local'][ids] - local) ** 2, -1)
        use = distance < best
        points[use] = (bounded @ chart['points'][ids])[use]
        best[use] = distance[use]
    return points, polygon


def _batch_surface_points(charts, positions, rows=None):
    """Evaluate many small charts together without changing their resolution.

    Per-chart NumPy dispatch dominated small body facets. Flattening only a
    bounded batch retains each triangle's interpolation and isolated gutters.
    """
    sizes = np.asarray([(p[2] - 2 * PADDING, p[3] - 2 * PADDING) for p in positions])
    if rows is not None:
        assert len(charts) == 1
        w, h = sizes[0]
        points, polygon = _surface_points(charts[0], int(w), int(h), rows)
        count = points.shape[0]*points.shape[1]
        return (points.reshape(-1,3), polygon.reshape(-1), np.zeros(count, int),
                np.array([0,count]), np.array([[w, rows[1]-rows[0]]]))
    counts = sizes.prod(axis=1)
    ids = np.repeat(np.arange(len(charts)), counts)
    offsets = np.concatenate(([0], np.cumsum(counts)))
    # Large charts already amortize NumPy dispatch. Avoid repeating each
    # triangle's corner matrix for their many pixels. Poles keep the scalar
    # interpolation order at exact image-pixel boundaries.
    if len(charts) == 1 or counts.max() > 1024 or any(len(c['points']) != 4 for c in charts):
        surfaces = (_grouped_surface_points(charts, sizes) if len(charts) > 1 and counts.max() <= 1024
            else [_surface_points(c, int(w), int(h)) for c, (w,h) in zip(charts, sizes)])
        return (np.concatenate([p.reshape(-1,3) for p,_ in surfaces]),
                np.concatenate([p.reshape(-1) for _,p in surfaces]), ids, offsets, sizes)
    pixel = np.arange(offsets[-1]) - offsets[ids]
    w, h = sizes[ids].T
    unit = np.stack(((pixel % w) / (w - 1), (pixel // w) / (h - 1)), -1)
    local = unit * np.asarray([c['extent'] for c in charts])[ids] + np.asarray([c['minimum'] for c in charts])[ids]
    lengths = np.asarray([len(c['points']) for c in charts])
    max_corners = lengths.max()
    corners = np.asarray([c['points'] for c in charts])
    flat = np.asarray([c['local'] for c in charts])
    points = np.zeros((len(ids), 3))
    polygon = np.zeros(len(ids), bool)
    best = np.full(len(ids), np.inf)
    for i in range(1, max_corners - 1):
        triangle = flat[:, [0, i, i+1]][ids]
        a = triangle[:, 0]
        e, f, q = triangle[:, 1]-a, triangle[:, 2]-a, local-a
        det = e[:, 0]*f[:, 1]-e[:, 1]*f[:, 0]
        valid = (lengths[ids] > i+1) & (np.abs(det) >= 1e-18)
        safe = np.where(valid, det, 1.)
        u = (q[:, 0]*f[:, 1]-q[:, 1]*f[:, 0])/safe
        v = (e[:, 0]*q[:, 1]-e[:, 1]*q[:, 0])/safe
        weights = np.stack((1-u-v, u, v), -1)
        polygon |= valid & np.all(weights >= -1e-7, -1)
        bounded = np.maximum(weights, 0)
        bounded /= np.maximum(bounded.sum(-1, keepdims=True), 1e-12)
        distance = np.sum((np.einsum('ij,ijk->ik', bounded, triangle)-local)**2, -1)
        use = valid & (distance < best)
        points[use] = np.einsum('ij,ijk->ik', bounded[use], corners[:, [0,i,i+1]][ids[use]])
        best[use] = distance[use]
    return points, polygon, ids, offsets, sizes


def _grouped_surface_points(charts, sizes):
    """Batch matching small facets without changing scalar matmul shapes."""
    groups = {}
    for index, (chart, (w, h)) in enumerate(zip(charts, sizes)):
        groups.setdefault((int(w), int(h), len(chart['points'])), []).append(index)
    output = [None] * len(charts)
    for (w, h, corners), indices in groups.items():
        if len(indices) == 1:
            output[indices[0]] = _surface_points(charts[indices[0]], w, h)
            continue
        yy, xx = np.mgrid[0:h, 0:w]
        unit = np.stack((xx/(w-1), yy/(h-1)), -1)
        flat = np.asarray([charts[index]['local'] for index in indices])
        vertices = np.asarray([charts[index]['points'] for index in indices])
        local = (unit[None] * np.asarray([charts[index]['extent'] for index in indices])[:, None, None]
            + np.asarray([charts[index]['minimum'] for index in indices])[:, None, None])
        best = np.full((len(indices), h, w), np.inf)
        points = np.zeros((len(indices), h, w, 3))
        polygon = np.zeros((len(indices), h, w), bool)
        for corner in range(1, corners-1):
            ids = [0, corner, corner+1]
            triangle = flat[:, ids]
            a = triangle[:, 0, None, None]
            e, f = triangle[:, 1, None, None]-a, triangle[:, 2, None, None]-a
            determinant = e[..., 0]*f[..., 1]-e[..., 1]*f[..., 0]
            valid = np.abs(determinant) >= 1e-18
            q = local-a
            safe = np.where(valid, determinant, 1.)
            u = (q[..., 0]*f[..., 1]-q[..., 1]*f[..., 0])/safe
            v = (e[..., 0]*q[..., 1]-e[..., 1]*q[..., 0])/safe
            weights = np.stack((1-u-v, u, v), -1)
            polygon |= valid & np.all(weights >= -1e-7, -1)
            bounded = np.maximum(weights, 0)
            bounded /= np.maximum(bounded.sum(-1, keepdims=True), 1e-12)
            # Keep H batches of W-by-3 matrix products, exactly as each
            # original _surface_points call, rather than einsum reordering.
            distance = np.sum((bounded @ triangle[:, None]-local)**2, -1)
            use = valid & (distance < best)
            points[use] = (bounded @ vertices[:, None, ids])[use]
            best[use] = distance[use]
        for row, index in enumerate(indices):output[index] = points[row], polygon[row]
    return output


def _bake_chart_batch(charts, positions, *, project, depth, tolerance, rgba,
                      valid_source, extended, extended_mask, solid, center, eye,
                      kind, parameters, rows=None):
    points, polygon, ids, offsets, sizes = _batch_surface_points(charts, positions, rows)
    source_h, source_w = rgba.shape[:2]
    uv, distance = project(points)
    xy = np.clip((uv * (source_w, source_h)).astype(int), (0,0), (source_w-1, source_h-1))
    visible = (np.asarray([c['facing'] for c in charts])[ids] > .03)
    visible &= np.all((uv >= 0) & (uv <= 1), -1) & valid_source[xy[:, 1], xy[:, 0]]
    visible &= distance <= _depth_at(depth, uv) + tolerance
    coverage = np.bincount(ids, weights=(polygon & visible), minlength=len(charts))
    counts = np.bincount(ids, weights=polygon, minlength=len(charts))
    fractions = coverage / np.maximum(1, counts)
    unused = np.asarray(['_shared_uv' in chart for chart in charts]) & (fractions >= .98)
    # These complete charts will use the shared source UV, including gutters.
    # Keep exact visibility/normal metadata; only omit colors never sampled by
    # any face. Per-row large-chart batches cannot make a whole-chart promise.
    if rows is not None:unused[:] = False
    unused_pixels = unused[ids]
    pixels = np.ones((len(ids), 4), np.float32)
    pixels[:, :3] = solid
    walls = [abs(c['normal'][1]) < .85 and not any(word in c['semantic'].lower()
        for word in ('roof','cap','eave','bottom','top','inner')) for c in charts]
    outer = [not any(word in c['semantic'].lower()
        for word in ('roof','cap','eave','bottom','top','inner','rim')) for c in charts]
    mirror_chart = (np.asarray(walls) | ((kind == 'SPHERE') & np.asarray(outer)))
    mirror_chart &= parameters.get('back_mode', 'MIRROR') != 'PURE'
    mirror = mirror_chart[ids] & ~unused_pixels
    curved = kind in {'ROUND', 'SPHERE', 'CYLINDER', 'CONE'}
    mirror_policy = 'corresponding_surface_reflection' if curved else 'corresponding_wall_rotation'
    policies = [mirror_policy if enabled else 'selected_source_solid' for enabled in mirror_chart]
    if mirror.any():
        view = np.array((0.,0.,1.)) if eye is None else eye-center
        if curved:
            if kind != 'SPHERE':
                view[1] = 0.
            view /= max(np.linalg.norm(view), 1e-12)
            delta = points[mirror]-center
            mirrored_points = points[mirror]-2*np.minimum(delta @ view, 0)[:, None]*view
        else:
            normals = np.asarray([c['normal'] for c in charts])[ids[mirror]]
            angle = math.atan2(view[0], view[2])-np.arctan2(normals[:, 0], normals[:, 2])
            c, s = np.cos(angle), np.sin(angle)
            delta = points[mirror]-center
            mirrored_points = np.stack((c*delta[:, 0]+s*delta[:, 2], delta[:, 1], -s*delta[:, 0]+c*delta[:, 2]), -1)+center
        mirrored_uv, _ = project(mirrored_points)
        mx = np.clip((mirrored_uv*(source_w, source_h)).astype(int), (0,0), (source_w-1,source_h-1))
        usable = np.all((mirrored_uv >= 0) & (mirrored_uv <= 1), -1) & extended_mask[mx[:, 1], mx[:, 0]]
        selected = np.flatnonzero(mirror)[usable]
        pixels[selected, :3] = _sample(extended, mirrored_uv[usable])[:, :3]
    sampled = visible & ~unused_pixels
    pixels[sampled, :3] = _sample(rgba, uv[sampled])[:, :3]
    return pixels, offsets, sizes, fractions, policies, coverage, counts


def _proven_observed_faces(vertices, faces, semantics, project, depth, selected,
                           tolerance, max_size, *, reflected_mask=None, kind=None, parameters=None):
    """Conservatively prove projected boxes before chart setup.

    Unlike the later 98% sampled chart gate this fast path requires every source
    pixel in the face's box to be selected and its farthest depth to be no farther
    than every occluder's pixel-wide lower bound. Sloped, partial, grazing and
    ambiguous faces retain the regular chart path. No image evidence is invented.
    """
    sy, sx = np.flatnonzero(selected.any(axis=1)), np.flatnonzero(selected.any(axis=0))
    if not len(sx) or not len(sy):return {}
    x0, y0 = max(0, int(sx[0])-8), max(0, int(sy[0])-8)
    x1, y1 = min(selected.shape[1], int(sx[-1])+9), min(selected.shape[0], int(sy[-1])+9)
    if x1-x0+2*PADDING > max_size//2 or y1-y0+2*PADDING > max_size:
        return {}
    mirror_allowed = (reflected_mask is not None and kind in {'ROUND','SPHERE','CYLINDER','CONE'}
        and (parameters or {}).get('back_mode','MIRROR') != 'PURE'
        and 2*(x1-x0+2*PADDING)+max_size//2 <= max_size)
    mirrored_invalid = None
    if mirror_allowed:
        mirrored_invalid = np.pad((~reflected_mask[y0:y1,x0:x1]).astype(np.int32),((1,0),(1,0)))
        mirrored_invalid = mirrored_invalid.cumsum(0,dtype=np.int32).cumsum(1,dtype=np.int32)
    owner, triangles, values, perspective = depth
    if perspective or not len(triangles):return {}
    a = triangles[:, 0]
    e, f = triangles[:, 1]-a, triangles[:, 2]-a
    det = e[:, 0]*f[:, 1]-e[:, 1]*f[:, 0]
    du, dv = values[:, 1]-values[:, 0], values[:, 2]-values[:, 0]
    gx, gy = (du*f[:, 1]-dv*e[:, 1])/det, (e[:, 0]*dv-f[:, 0]*du)/det
    constant = values[:, 0]-gx*a[:, 0]-gy*a[:, 1]
    invalid = np.pad((~selected[y0:y1,x0:x1]).astype(np.int32), ((1,0),(1,0)))
    invalid = invalid.cumsum(0,dtype=np.int32).cumsum(1,dtype=np.int32)
    source_h, source_w = selected.shape
    dh, dw = owner.shape
    observed = {}
    for first in range(0, len(faces), 128):
        indices = list(range(first, min(first+128, len(faces))))
        for corners in {len(faces[index]) for index in indices}:
            group = np.asarray([index for index in indices if len(faces[index]) == corners])
            points = vertices[np.asarray([faces[index] for index in group])]
            normals = np.zeros((len(group),3))
            for corner in range(1,corners-1):
                normals += np.cross(points[:,corner]-points[:,0],points[:,corner+1]-points[:,0])
            length = np.linalg.norm(normals,axis=1)
            normals /= np.maximum(length[:,None],1e-30)
            uv, distance = project(points)
            lo, hi = uv.min(1), uv.max(1)
            valid = (length >= 1e-14) & (normals[:,2] > .03)
            valid &= np.all((lo >= (x0/source_w,y0/source_h)) & (hi <= (x1/source_w,y1/source_h)),axis=1)
            valid &= np.all((lo >= 0) & (hi <= 1),axis=1)
            source_lo = np.clip((lo*(source_w,source_h)).astype(int),(0,0),(source_w-1,source_h-1))
            source_hi = np.clip((hi*(source_w,source_h)).astype(int),(0,0),(source_w-1,source_h-1))+1
            crop_contained = np.all(source_lo >= (x0,y0),axis=1) & np.all(source_hi <= (x1,y1),axis=1)
            valid &= crop_contained
            source_lo -= (x0,y0);source_hi -= (x0,y0)
            source_lo = np.clip(source_lo,(0,0),(x1-x0-1,y1-y0-1))
            source_hi = np.clip(source_hi,(1,1),(x1-x0,y1-y0))
            left,bottom = source_lo.T;right,top = source_hi.T
            if mirror_allowed:
                # Orthographic reflection in the XY plane leaves source XY
                # exactly affine. This is inferred fill, never observed color
                # or valid source normals. Every touched source pixel must be
                # inside the existing bounded extension, including endpoints.
                mirror = (length >= 1e-14) & (normals[:,2] < -.03) & crop_contained
                mirror &= np.all((lo >= (x0/source_w,y0/source_h)) & (hi <= (x1/source_w,y1/source_h)),axis=1)
                mirror &= np.all((lo >= 0) & (hi <= 1),axis=1)
                for corner in range(1,corners-1):
                    e,f = uv[:,corner]-uv[:,0],uv[:,corner+1]-uv[:,0]
                    mirror &= abs(e[:,0]*f[:,1]-e[:,1]*f[:,0]) >= 1e-18
                # Bilinear source sampling touches the neighboring texel too;
                # prove that complete footprint, not just floor(uv*size).
                bilinear_lo = np.clip(np.floor(lo*(source_w,source_h)-.5).astype(int),(0,0),(source_w-1,source_h-1))
                bilinear_hi = np.clip(np.floor(hi*(source_w,source_h)-.5).astype(int)+2,(1,1),(source_w,source_h))
                mirror &= np.all(bilinear_lo >= (x0,y0),axis=1) & np.all(bilinear_hi <= (x1,y1),axis=1)
                bilinear_lo = np.clip(bilinear_lo-(x0,y0),(0,0),(x1-x0-1,y1-y0-1))
                bilinear_hi = np.clip(bilinear_hi-(x0,y0),(1,1),(x1-x0,y1-y0))
                lx,ly = bilinear_lo.T;hx,hy = bilinear_hi.T
                mirror &= (mirrored_invalid[hy,hx]-mirrored_invalid[ly,hx]
                    -mirrored_invalid[hy,lx]+mirrored_invalid[ly,lx]) == 0
                for local in np.flatnonzero(mirror):
                    index = int(group[local]);semantic=str(semantics[index]);words=semantic.lower()
                    wall = abs(normals[local,1]) < .85 and not any(word in words for word in ('roof','cap','eave','bottom','top','inner'))
                    outer = not any(word in words for word in ('roof','cap','eave','bottom','top','inner','rim'))
                    if not (wall or (kind == 'SPHERE' and outer)):continue
                    observed[index] = dict(points=points[local],normal=normals[local],
                        facing=float(normals[local,2]),semantic=semantic,shared_inferred=True)
            valid &= (invalid[top,right]-invalid[bottom,right]-invalid[top,left]+invalid[bottom,left]) == 0
            box_lo = np.clip((lo*(dw,dh)).astype(int),(0,0),(dw-1,dh-1))
            box_hi = np.clip((hi*(dw,dh)).astype(int),(0,0),(dw-1,dh-1))+1
            sizes = box_hi-box_lo
            counts = sizes.prod(1)
            valid &= counts <= 16384
            choices = np.flatnonzero(valid)
            while len(choices):
                stop = max(1,int(np.searchsorted(np.cumsum(counts[choices]),131072,side='right')))
                selected_faces,choices = choices[:stop],choices[stop:]
                sizes_here, counts_here = sizes[selected_faces],counts[selected_faces]
                offsets = np.r_[0,np.cumsum(counts_here)]
                ids = np.repeat(np.arange(len(selected_faces)),counts_here)
                cell = np.arange(offsets[-1])-offsets[ids]
                x = cell%sizes_here[ids,0]+box_lo[selected_faces[ids],0]
                y = cell//sizes_here[ids,0]+box_lo[selected_faces[ids],1]
                winning = owner[y,x];known = winning >= 0;winning = np.maximum(winning,0)
                accepted = np.ones(len(ids),bool)
                projected = uv[selected_faces]*(dw,dh)-.5
                depths = distance[selected_faces]
                # Compare both affine planes over every whole raster cell.
                # Max over all fan planes conservatively covers nonplanar quads;
                # extrapolation outside a triangle can only reject extra faces.
                for corner in range(1,corners-1):
                    t = projected[:,[0,corner,corner+1]]
                    z = depths[:,[0,corner,corner+1]]
                    e,f = t[:,1]-t[:,0],t[:,2]-t[:,0]
                    det = e[:,0]*f[:,1]-e[:,1]*f[:,0]
                    plane_valid = abs(det) >= 1e-18
                    safe_det = np.where(plane_valid,det,1.)
                    du,dv = z[:,1]-z[:,0],z[:,2]-z[:,0]
                    fx = (du*f[:,1]-dv*e[:,1])/safe_det
                    fy = (e[:,0]*dv-f[:,0]*du)/safe_det
                    fc = z[:,0]-fx*t[:,0,0]-fy*t[:,0,1]
                    dx,dy = fx[ids]-gx[winning],fy[ids]-gy[winning]
                    upper = dx*x+dy*y+fc[ids]-constant[winning]+.5*(abs(dx)+abs(dy))+1e-12
                    accepted &= plane_valid[ids] & (~known | (upper <= tolerance))
                passed = np.logical_and.reduceat(accepted,offsets[:-1])
                for local in selected_faces[passed]:
                    index = int(group[local])
                    observed[index] = dict(points=points[local],normal=normals[local],
                        facing=float(normals[local,2]),semantic=str(semantics[index]))
    return observed


def _projection_budget_extents(charts):
    """Only projected extents for the original density budget, no chart/UV bake.

    Removing shared faces must not silently spend their saved CPU on a denser
    hidden hemisphere. These small vector results preserve the established
    preview density while the real charts are packed into a new smaller layout.
    """
    for first in range(0,len(charts),256):
        block = charts[first:first+256]
        for corners in {len(chart['points']) for chart in block}:
            group = [chart for chart in block if len(chart['points']) == corners]
            points = np.asarray([chart['points'] for chart in group])
            normals = np.asarray([chart['normal'] for chart in group])
            edges = np.roll(points,-1,axis=1)-points
            u = edges[np.arange(len(group)),np.argmax(np.linalg.norm(edges,axis=2),axis=1)]
            u /= np.linalg.norm(u,axis=1)[:,None]
            v = np.cross(normals,u)
            delta = points-points[:,:1]
            local = np.stack(((delta@u[:,:,None])[...,0],(delta@v[:,:,None])[...,0]),-1)
            extents = np.ptp(local,axis=1)
            for chart,extent in zip(group,extents):chart['extent'] = extent


def build_color_atlas(rgba, analysis, result, **kwargs):
    return _consume(build_color_atlas_steps(rgba, analysis, result, **kwargs))


def build_color_atlas_steps(rgba, analysis, result, *, width, height, fit=None, payload=None,
                            parameters=None, max_size=4096):
    """Return opaque RGBA pixels and the loop-layout contract without changing inputs.

    Unobserved curved walls reflect the complete surface about one view plane;
    planar walls use an explicitly rotated corresponding front wall. Caps,
    roof undersides and unsupported regions use a solid selected-source color.
    Neither policy claims to reconstruct an unseen photograph.
    """
    rgba = np.asarray(rgba, np.float32)
    vertices = np.asarray(result['vertices'], float)
    faces = result['faces']
    original_uv = np.asarray(result['uv'], float)
    if (rgba.ndim != 3 or rgba.shape[2] != 4 or not np.isfinite(rgba).all()
            or vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all()
            or original_uv.shape != (len(vertices), 2) or not faces or len(faces) > 65536
            or min(width, height) <= 0 or max_size not in (512, 1024, 2048, 4096)):
        raise ValueError('体块颜色布局输入无效')
    fit, payload, parameters = fit or {}, payload or {}, parameters or {}
    camera = intrinsic = None
    if fit.get('camera_transform') is not None and payload.get('intrinsics') is not None:
        camera = np.asarray(fit['camera_transform'], float)
        intrinsic = np.asarray(payload['intrinsics'], float)
        if camera.shape != (4, 4) or intrinsic.shape != (3, 3) or not np.isfinite(camera).all() or not np.isfinite(intrinsic).all():
            raise ValueError('体块颜色投影相机无效')
        eye = np.linalg.solve(camera[:3, :3], -camera[:3, 3])
    else:
        eye = None
    crop = payload.get('crop_uv', (0, 0, 1, 1))
    project = lambda points: _project(points, width, height, camera, intrinsic, crop)
    center = (vertices.max(0) + vertices.min(0)) * .5
    kind = result.get('stats', {}).get('kind', analysis.get('resolved_kind', ''))
    semantics = result.get('face_regions', [''] * len(faces))
    total = 3 * len(faces)
    yield dict(completed=0, total=total, stage='可见面检查')
    source_h, source_w = rgba.shape[:2]
    shared_projection = camera is None and parameters.get('_projection_detail', False)
    scale = min(1., 1024 / max(source_w, source_h))
    depth_steps = _depth_buffer_steps(vertices, faces, project,
        (max(1, round(source_h*scale)), max(1, round(source_w*scale))), camera is not None)
    while True:
        try:
            complete = next(depth_steps)
        except StopIteration as done:
            depth = done.value
            break
        yield dict(completed=complete, total=total, stage='可见面检查')
    tolerance = max(float(np.ptp(vertices, axis=0).max()) * .004, 1e-7)
    source_mask = np.asarray(analysis['mask'], bool)
    yy = np.minimum(source_mask.shape[0] - 1, ((np.arange(source_h)+.5)*source_mask.shape[0]/source_h).astype(int))
    xx = np.minimum(source_mask.shape[1] - 1, ((np.arange(source_w)+.5)*source_mask.shape[1]/source_w).astype(int))
    valid_source = source_mask[yy[:, None], xx] & (rgba[:, :, 3] > 0)
    if not valid_source.any():
        raise ValueError('体块贴图没有有效颜色')
    solid = np.median(rgba[valid_source, :3], axis=0)
    extended, extended_mask = _extend_colors(rgba, _trusted_color_mask(rgba, valid_source))
    observed_source = _clean_edge_colors(rgba, extended, extended_mask)
    proven = (_proven_observed_faces(vertices, faces, semantics, project, depth,
        valid_source, tolerance, max_size, reflected_mask=extended_mask,
        kind=kind, parameters=parameters) if shared_projection else {})
    charts = [proven.get(index) for index in range(len(faces))]
    bake_indices = [index for index in range(len(faces)) if index not in proven]
    bake_charts = []
    for first in range(0, len(bake_indices), 64):
        indices = bake_indices[first:first+64]
        batch = _chart_batch(vertices, [faces[index] for index in indices],
                             [semantics[index] for index in indices], eye)
        bake_charts.extend(batch)
        for index, chart in zip(indices,batch):charts[index] = chart
        yield dict(completed=len(faces)+len(proven)+first+len(indices),total=total,stage='贴图布局')
    density = 2*max(source_w/width,source_h/height)
    pack_limit = max_size//2 if shared_projection else max_size
    if proven:
        _projection_budget_extents(list(proven.values()))
        _budget_size, _budget_positions, density = _pack(charts,density,pack_limit)
    atlas_size, positions, density = (_pack(bake_charts,density,pack_limit)
        if bake_charts else ((8,8),[],0.))
    atlas_w, atlas_h = atlas_size
    atlas = np.zeros((atlas_h,atlas_w,4),np.float32);atlas[:,:,3] = 1
    shared_window = (_shared_projection_plan(charts, observed_source, valid_source,
        atlas_size, max_size, project) if shared_projection else None)
    if proven and shared_window is None:
        raise ValueError('可见面共享投影超出图集预算')
    color_uv, normal_valid, records = [None]*len(faces), [0.]*len(faces), [None]*len(faces)
    for index, chart in proven.items():
        color_uv[index] = np.zeros((len(faces[index]),2)).tolist()
        inferred = chart.get('shared_inferred',False)
        normal_valid[index] = 0. if inferred else 1.
        records[index] = dict(face=index,semantic=chart['semantic'],visible_fraction=0. if inferred else 1.,
            fallback='corresponding_surface_reflection' if inferred else 'observed_source_projection',
            rectangle=[0,0,0,0], visibility_proof='affine_reflection_extended_box' if inferred else 'selected_box_depth_lower_bound')
    bake_options = dict(project=project, depth=depth, tolerance=tolerance,
        rgba=observed_source, valid_source=valid_source, extended=extended,
        extended_mask=extended_mask, solid=solid, center=center, eye=eye,
        kind=kind, parameters=parameters)
    start = 0
    while start < len(bake_charts):
        end, pixels_count = start, 0
        while end < len(bake_charts) and end - start < 256:
            pos = positions[end]
            count = (pos[2] - 2*PADDING)*(pos[3] - 2*PADDING)
            if end > start and pixels_count + count > 16384:
                break
            pixels_count += count
            end += 1
        if end == start+1 and pixels_count > 16384:
            x,y,padded_w,padded_h = positions[start]
            w,h = padded_w-2*PADDING, padded_h-2*PADDING
            step = max(1,16384//w)
            covered = count = 0.
            for row_start in range(0,h,step):
                row_end = min(h,row_start+step)
                pixels, offsets, sizes, fractions, policies, coverage, counts = _bake_chart_batch(
                    bake_charts[start:end], positions[start:end], rows=(row_start,row_end), **bake_options)
                atlas[y+PADDING+row_start:y+PADDING+row_end,x+PADDING:x+PADDING+w] = pixels.reshape(row_end-row_start,w,4)
                covered += coverage[0]; count += counts[0]
                yield dict(completed=2*len(faces)+len(proven)+start+row_end/h, total=total, stage='贴图烘焙')
            fractions = [covered/max(1,count)]
            sizes = [(w,h)]
            pixels = None
        else:
            pixels, offsets, sizes, fractions, policies, _coverage, _counts = _bake_chart_batch(
                bake_charts[start:end], positions[start:end], **bake_options)
        for batch_index, index in enumerate(range(start, end)):
            chart = bake_charts[index]
            face_index = bake_indices[index]
            x, y, padded_w, padded_h = positions[index]
            w, h = sizes[batch_index]
            destination = atlas[y:y+padded_h, x:x+padded_w]
            if pixels is not None:
                destination[PADDING:-PADDING, PADDING:-PADDING] = pixels[offsets[batch_index]:offsets[batch_index+1]].reshape(h,w,4)
            tile = destination[PADDING:-PADDING, PADDING:-PADDING]
            destination[:PADDING, PADDING:-PADDING] = tile[0]
            destination[-PADDING:, PADDING:-PADDING] = tile[-1]
            destination[:, :PADDING] = destination[:, PADDING:PADDING+1]
            destination[:, -PADDING:] = destination[:, -PADDING-1:-PADDING]
            local = (chart['local'] - chart['minimum']) / chart['extent']
            color_uv[face_index] = ((local * (w-1, h-1) + (x+PADDING+.5, y+PADDING+.5)) / (atlas_w, atlas_h)).tolist()
            fraction = float(fractions[batch_index])
            normal_valid[face_index] = float(fraction >= .98)
            records[face_index] = {'face':face_index, 'semantic':chart['semantic'], 'visible_fraction':fraction,
                'fallback':policies[batch_index], 'rectangle':[x,y,padded_w,padded_h]}
        yield dict(completed=2*len(faces)+len(proven)+end, total=total, stage='贴图烘焙')
        start = end
    color_uv = [point for face in color_uv for point in face]
    if shared_projection:
        atlas, color_uv, records, atlas_size = _preserve_projection(
            atlas, color_uv, records, charts, observed_source, extended,
            extended_mask, valid_source, solid, project, max_size, window=shared_window)
    smooth = result.get('face_smooth')
    if smooth is None:
        smooth = [kind in {'ROUND', 'SPHERE', 'CYLINDER', 'CONE'} and (kind == 'SPHERE' or int(tag) != 2) for tag in result['surface']]
    transform = np.eye(3) if camera is None else camera[:3, :3].T
    signature = hashlib.blake2b(digest_size=32)
    for value in (rgba, vertices, original_uv, np.asarray(color_uv), transform, source_mask, atlas):
        signature.update(memoryview(np.ascontiguousarray(value)).cast('B'))
    signature.update(repr((LAYOUT_VERSION, faces, crop, parameters, records)).encode())
    return atlas, {'color_loop_uv':np.asarray(color_uv, np.float32), 'face_regions':np.arange(len(faces), dtype=np.int32),
        'face_smooth':np.asarray(smooth, bool), 'normal_valid':np.asarray(normal_valid, np.float32),
        'normal_transform':transform, 'atlas_size':atlas_size, 'layout_version':LAYOUT_VERSION,
        'source_signature':signature.hexdigest(), 'charts':records, 'density':density,
        'projection':'camera' if camera is not None else 'orthographic'}


def _shared_projection_plan(charts, observed, selected, atlas_size, max_size, project):
    """Plan exact shared UV before baking; no visibility gate is weakened."""
    sy, sx = np.nonzero(selected)
    x0, y0 = max(0, int(sx.min())-8), max(0, int(sy.min())-8)
    x1, y1 = min(observed.shape[1], int(sx.max())+9), min(observed.shape[0], int(sy.max())+9)
    old_w, old_h = atlas_size
    patch_count = 2 if any(chart.get('shared_inferred') for chart in charts) else 1
    new_w = 2**math.ceil(math.log2(old_w+patch_count*(x1-x0+2*PADDING)))
    new_h = 2**math.ceil(math.log2(max(old_h, y1-y0+2*PADDING)))
    if max(new_w, new_h) > max_size:return None
    eligible = [index for index, chart in enumerate(charts) if chart['facing'] > .03 or chart.get('shared_inferred')]
    for first in range(0, len(eligible), 128):
        indices = eligible[first:first+128]
        lengths = np.asarray([len(charts[index]['points']) for index in indices])
        starts = np.concatenate(([0], np.cumsum(lengths)))
        uv, _ = project(np.concatenate([charts[index]['points'] for index in indices]))
        source_xy = uv*(observed.shape[1], observed.shape[0])
        within = np.all((source_xy >= (x0, y0)) & (source_xy <= (x1, y1)), axis=1)
        accepted = np.logical_and.reduceat(within, starts[:-1])
        projected = (source_xy-(x0, y0)+(old_w+PADDING, PADDING))/(new_w, new_h)
        for local_index in np.flatnonzero(accepted):
            chart = charts[indices[local_index]]
            values = projected[starts[local_index]:starts[local_index+1]]
            if chart.get('shared_inferred'):
                values = values+((x1-x0+2*PADDING)/new_w,0.)
            chart['_shared_uv'] = values
    return x0, y0, x1, y1, new_w, new_h


def _preserve_projection(atlas, color_uv, records, charts, observed, extended,
                         extended_mask, selected, solid, project, max_size, *, window=None):
    """One shared observed crop avoids thousands of front-chart resamplings.

    Only faces already verified as >=98% source-visible use it. Hidden faces,
    perspective projections and unsupported edge patches retain baked charts.
    Orthographic UV interpolation is affine, so it preserves the original
    per-pixel image detail without changing mesh geometry or source-image UVs.
    """
    old_h, old_w = atlas.shape[:2]
    if window is None:
        window = _shared_projection_plan(charts, observed, selected, (old_w, old_h), max_size, project)
    if window is None:
        # Extremely broad source crops keep the bounded prior layout.
        return atlas, color_uv, records, (old_w, old_h)
    x0, y0, x1, y1, new_w, new_h = window
    crop = observed[y0:y1, x0:x1].copy()
    mask = selected[y0:y1, x0:x1]
    known = extended_mask[y0:y1, x0:x1]
    crop[~mask, :3] = solid
    crop[~mask & known, :3] = extended[y0:y1, x0:x1][~mask & known, :3]
    crop[:, :, 3] = 1
    ch, cw = crop.shape[:2]
    output = np.empty((new_h, new_w, 4), np.float32)
    output[:, :, :3] = solid; output[:, :, 3] = 1
    output[:old_h, :old_w] = atlas
    patch = np.pad(crop, ((PADDING, PADDING), (PADDING, PADDING), (0, 0)), mode='edge')
    output[:len(patch), old_w:old_w+patch.shape[1]] = patch
    if any(chart.get('shared_inferred') for chart in charts):
        inferred = extended[y0:y1,x0:x1].copy()
        inferred[~known,:3] = solid;inferred[:,:,3] = 1
        inferred = np.pad(inferred,((PADDING,PADDING),(PADDING,PADDING),(0,0)),mode='edge')
        start = old_w+patch.shape[1]
        output[:len(inferred),start:start+inferred.shape[1]] = inferred
    loops = np.asarray(color_uv, float)*(old_w/new_w, old_h/new_h)
    offsets = np.concatenate(([0], np.cumsum([len(chart['points']) for chart in charts])))
    for index, (record, chart) in enumerate(zip(records, charts)):
        inferred = chart.get('shared_inferred',False)
        if (record['visible_fraction'] >= .98 or inferred) and '_shared_uv' in chart:
            loops[offsets[index]:offsets[index+1]] = chart['_shared_uv']
            records[index]['shared_inferred_projection' if inferred else 'shared_observed_projection'] = True
            records[index]['rectangle'] = [old_w+(cw+2*PADDING if inferred else 0),0,cw+2*PADDING,ch+2*PADDING]
    return output, loops.tolist(), records, (new_w, new_h)
