"""Conservative silhouette fitting and closed body meshes, using only NumPy.

Image rows use bottom-left UV. Angles are radians. Profiles use units of the
source image's longest side; output vertices use reference-object units.
"""
import math
import time

import numpy as np

from .cutout import area_downsample, rasterize_path

KINDS = ('FREE', 'AUTO', 'ROUND', 'SPHERE', 'SQUARE', 'HOUSE', 'CYLINDER', 'CONE', 'PRISM')
ROUND_KINDS = {'ROUND', 'CYLINDER', 'CONE'}


def _island_runs(mask):
    changes = np.diff(np.pad(mask.astype(np.int8), ((0, 0), (1, 1))), axis=1)
    rows, starts = np.nonzero(changes == 1)
    _, ends = np.nonzero(changes == -1)
    if not len(rows):
        raise ValueError('选区没有有效像素')
    if len(rows) > 131072:
        raise ValueError('轮廓碎片过多，请缩小选区')
    parent = list(range(len(rows)))
    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index
    offsets = np.searchsorted(rows, np.arange(mask.shape[0] + 1))
    for y in range(1, mask.shape[0]):
        a, b = int(offsets[y]), int(offsets[y - 1])
        while a < offsets[y + 1] and b < offsets[y]:
            if starts[a] < ends[b] and starts[b] < ends[a]:
                ra, rb = find(a), find(b)
                if ra != rb:
                    parent[max(ra, rb)] = min(ra, rb)
            if ends[a] < ends[b]:
                a += 1
            else:
                b += 1
    roots = np.fromiter((find(i) for i in range(len(rows))), np.int64, len(rows))
    areas = np.bincount(roots, weights=ends - starts)
    return rows, starts, ends, roots, areas


def _largest_island(mask):
    rows, starts, ends, roots, areas = _island_runs(mask)
    selected = int(np.argmax(areas))
    count = int(np.count_nonzero(areas))
    if count == 1:
        return mask, count
    result = np.zeros_like(mask)
    for i in np.flatnonzero(roots == selected):
        result[rows[i], starts[i]:ends[i]] = True
    return result, count


def _axis(mask):
    h, w = mask.shape
    step = max(1, int(math.ceil(max(h, w) / 160)))
    small = mask[::step, ::step]
    yy, xx = np.nonzero(small)
    # Pixel coordinates retain equal scale on rectangular source images.
    x, y = xx.astype(float), yy.astype(float)
    cx, cy = float(x.mean()), float(y.mean())
    x, y = x - cx, y - cy
    def score(angle):
        co, si = math.cos(2 * angle), math.sin(2 * angle)
        rx = np.rint(-co * x - si * y + cx).astype(int)
        ry = np.rint(-si * x + co * y + cy).astype(int)
        valid = (rx >= 0) & (rx < small.shape[1]) & (ry >= 0) & (ry < small.shape[0])
        overlap = np.count_nonzero(small[ry[valid], rx[valid]]) / len(x)
        return overlap / max(1e-12, 2 - overlap)
    candidates = np.deg2rad(np.arange(-20., 20.001, 2.))
    best = max(candidates, key=lambda a: score(a) - abs(a) * .0002)
    candidates = np.deg2rad(np.arange(max(-20., math.degrees(best) - 2),
                                    min(20., math.degrees(best) + 2) + .001, .25))
    best = float(max(candidates, key=lambda a: score(a) - abs(a) * .0002))
    if score(0.) >= score(best) - .01:
        best = 0.
    return best, float(score(best))


def _soft_outer_notches(mask, alpha, threshold, split_rows):
    """Recognize sparse near-threshold edge samples, never transparent gaps.

    A strict Alpha cut can split an antialiased exterior edge across several
    pixels. Scale the old small-raster allowance with the occupied height, not
    the source canvas, while bounding both the gap count and foreground area.
    The caller has excluded holes/islands; no source pixels/mask are changed.
    """
    rows = np.flatnonzero(split_rows)
    if threshold < .05 or not len(rows):
        return 0
    yy, xx = np.nonzero(mask)
    height = int(np.ptp(yy)) + 1
    if np.ptp(xx) > np.ptp(yy) * .45:
        return 0
    scale = max(1., height / 256.)
    max_rows = int(math.ceil(2 * scale))
    max_gap = int(math.ceil((2 if threshold >= .9 else 3) * scale))
    edge_band = int(math.ceil(3 * scale))
    area_budget = max(4, int(np.count_nonzero(mask) * .001))
    if len(rows) > max_rows:
        return 0
    # Segmented PNGs have soft coverage at the default .1 threshold too.
    # A handful of these exterior samples must not discard an otherwise valid
    # entire column. Keep the strict near-opaque allowance unchanged, and never
    # admit fully transparent holes, large gaps or persistent branching rows.
    minimum_alpha = threshold - .03 if threshold >= .9 else max(threshold-.05, threshold*.5)
    total = 0
    for row in rows:
        occupied = np.flatnonzero(mask[row])
        missing = np.flatnonzero(~mask[row, occupied[0]:occupied[-1]+1]) + occupied[0]
        # The gap stays close to the exterior and almost fully opaque. Real
        # transparent notches and long near-opaque leg gaps still fail.
        if (not 1 <= len(missing) <= max_gap
                or np.any(np.minimum(missing-occupied[0], occupied[-1]-missing) > edge_band)
                or np.any(alpha[row, missing] < minimum_alpha)):
            return 0
        total += len(missing)
        if total > area_budget:
            return 0
    return total


def analyze_body(alpha, path_uv, *, kind='AUTO', alpha_threshold=.1, max_side=1024,
                 preserve_topology=False, refine_edges=False, edge_guidance=None,
                 components=False):
    """Content-cached fit; returned recipes/arrays belong to each caller."""
    from . import cache
    started = time.perf_counter()
    key = cache.analysis_key('body', alpha, path_uv, edge_guidance,
        (kind, alpha_threshold, max_side, preserve_topology, refine_edges, components))
    result = cache.get(key)
    if result is None:
        result = _analyze_body(alpha, path_uv, kind=kind, alpha_threshold=alpha_threshold,
            max_side=max_side, preserve_topology=preserve_topology, refine_edges=refine_edges,
            edge_guidance=edge_guidance, components=components)
        cache.put(key, result)
    result['seconds'] = time.perf_counter() - started
    return result


def _analyze_body(alpha, path_uv, *, kind='AUTO', alpha_threshold=.1, max_side=1024,
                  preserve_topology=False, refine_edges=False, edge_guidance=None,
                  components=False):
    """Fit a largest-island outer profile, returning full-source UV metadata.

    AUTO intentionally rejects rectangles/trapezoids: their silhouettes cannot
    distinguish a cylinder/cone from a prism. Manual ROUND/SQUARE remain useful.
    The host opts into preserve_topology for new work. A single axial section
    cannot express holes, separated parts or split rows; those selections must
    use the complete original alpha in the local builder, even after a manual
    shape choice. The legacy pure-function default is retained for old callers.
    """
    started = time.perf_counter()
    if kind not in KINDS:
        raise ValueError('未知形状')
    if not isinstance(alpha_threshold, (int, float)) or not 0 <= alpha_threshold < 1:
        raise ValueError('Alpha 阈值无效')
    if type(preserve_topology) is not bool:
        raise ValueError('轮廓拓扑保留参数无效')
    original = np.asarray(alpha)
    reduced = area_downsample(original, max_side)
    source_coverage = reduced
    if refine_edges:
        from .image_features import refine_alpha
        reduced = refine_alpha(reduced,edge_guidance,threshold=alpha_threshold)
    h, w = reduced.shape
    selected_mask = rasterize_path(path_uv, w, h) & (reduced > alpha_threshold)
    component_plan = None
    if components and kind in {'AUTO','ROUND','CYLINDER'}:
        from .body_components import vessel_partition
        component_plan = vessel_partition(selected_mask)
    mask, islands = _largest_island(selected_mask)
    discarded_fraction = 1. - np.count_nonzero(mask) / max(1, np.count_nonzero(selected_mask))
    topology = {}
    if preserve_topology:
        # Padding joins all exterior background into one component. Remaining
        # background components are true holes, independent of their area.
        _, background_components = _largest_island(np.pad(~selected_mask, 1, constant_values=True))
        holes = background_components - 1
        starts = np.diff(np.pad(selected_mask.astype(np.int8), ((0, 0), (1, 1))), axis=1) == 1
        split = starts.sum(axis=1) > 1
        split_rows = int(np.count_nonzero(split))
        # Refinement interpolates edge positions, not foreground coverage.
        # Judge near-opacity on the source alpha before RGB-guided filtering.
        soft_notches = (_soft_outer_notches(selected_mask, source_coverage, alpha_threshold, split)
                        if islands == 1 and holes == 0 else 0)
        topology = dict(islands=islands, holes=holes, split_rows=split_rows,
                        discarded_fraction=discarded_fraction, soft_outer_notch_pixels=soft_notches)
        if islands > 1 or holes or (split_rows and not soft_notches):
            reasons = []
            if islands > 1:
                reasons.append('分离部分')
            if holes:
                reasons.append('内部孔洞')
            elif split_rows:
                reasons.append('腿间或分叉空隙')
            reason = '轮廓包含' + '、'.join(reasons) + '；单轴体块会填平空隙，已保留完整轮廓并改用局部体积'
            yy, xx = np.nonzero(selected_mask)
            original_h, original_w = original.shape
            bounds = np.array(((xx.min()/w, yy.min()/h), ((xx.max()+1)/w, (yy.max()+1)/h)))
            crop = (int(math.floor(bounds[0, 0]*original_w)), int(math.floor(bounds[0, 1]*original_h)),
                    int(math.ceil(bounds[1, 0]*original_w)), int(math.ceil(bounds[1, 1]*original_h)))
            return dict(requested_kind=kind, resolved_kind='FREE', fallback=True,
                        requires_local_geometry=True, reason=reason, warnings=[reason],
                        mask=selected_mask, bounds_uv=bounds, crop_pixels=crop,
                        image_size=(original_w, original_h), scores=topology,
                        component_plan=component_plan,
                        seconds=time.perf_counter()-started)
    yy, xx = np.nonzero(mask)
    if len(xx) < 16 or min(np.ptp(xx), np.ptp(yy)) < 3:
        raise ValueError('轮廓过小，无法拟合体块')
    warnings = ['已使用最大主体'] if islands > 1 else []
    if topology.get('soft_outer_notch_pixels'):
        warnings.append('透明边缘的微小采样缺口按轮廓拟合；原图与真孔洞未改动')
    angle, symmetry = _axis(mask)
    if kind=='HOUSE':
        angle=0.  # Wall edges define vertical; a shed roof is not a tilted axis.
    scale = float(max(h, w))
    x, y = (xx + .5) / scale, (yy + .5) / scale
    origin = np.array((x.mean(), y.mean()))
    co, si = math.cos(angle), math.sin(angle)
    qx = co * (x - origin[0]) + si * (y - origin[1])
    qy = -si * (x - origin[0]) + co * (y - origin[1])
    low, high = float(qy.min() - .5 / scale), float(qy.max() + .5 / scale)
    rows = max(4, int(round((high - low) * scale)))
    index = np.clip(((qy - low) / (high - low) * rows).astype(int), 0, rows - 1)
    left, right = np.full(rows, np.inf), np.full(rows, -np.inf)
    np.minimum.at(left, index, qx)
    np.maximum.at(right, index, qx)
    valid = np.isfinite(left)
    position = np.arange(rows)
    left = np.interp(position, position[valid], left[valid]) - .5 / scale
    right = np.interp(position, position[valid], right[valid]) + .5 / scale
    if refine_edges:
        # Use the same interpolated iso-contour as cutout geometry. Filtering
        # without this step would leave a body on its old integer-pixel edge.
        from .cutout import _marching_rings
        signed=np.where(mask,np.maximum(reduced-alpha_threshold,1e-7),
                        -np.maximum(abs(reduced-alpha_threshold),1e-7))
        rings,_=_marching_rings(signed,mask)
        contour=max(rings,key=lambda ring:len(ring))*np.array((w/scale,h/scale))-origin
        contour=np.column_stack((co*contour[:,0]+si*contour[:,1],
                                 -si*contour[:,0]+co*contour[:,1]))
        low,high=float(contour[:,1].min()),float(contour[:,1].max())
        a,b=contour,np.roll(contour,-1,axis=0)
        for i,level in enumerate(np.linspace(low,high,rows,endpoint=False)+(high-low)/(2*rows)):
            active=(a[:,1]>level)!=(b[:,1]>level)
            if not active.any():continue
            aa,bb=a[active],b[active]
            crossings=aa[:,0]+(level-aa[:,1])*(bb[:,0]-aa[:,0])/(bb[:,1]-aa[:,1])
            left[i],right[i]=crossings.min(),crossings.max()
    offset_x = float(np.median((left + right) * .5))
    offset_y = (low + high) * .5
    radius = (right - left) * .5
    # Median filtering removes pixel/AA jitter without rounding a bottle lip.
    pad = np.pad(radius, 1, mode='edge')
    radius = np.median(np.stack((pad[:-2], pad[1:-1], pad[2:])), axis=0)
    # Filtered renders may leave a sparse, partly covered first/last row along
    # an otherwise flat cap. Do not interpret that one raster row as a cone
    # tip. Continue a stable local edge through at most two cap rows; real
    # tapered tips and curved shoulders keep their measured profile.
    for end in (False, True):
        values = radius[::-1] if end else radius
        if len(values) >= 8:
            slope, intercept = np.polyfit(np.arange(2, 7), values[2:7], 1)
            residual = np.max(np.abs(values[2:7] - (intercept + slope * np.arange(2, 7))))
            if (intercept > (high - low) * .04 and residual < (high - low) * .004
                    and abs(values[0] - intercept) > (high - low) * .02):
                values[:2] = np.maximum(0., intercept + slope * np.arange(2))
    t = np.linspace(low, high, rows, endpoint=False) + (high - low) / (2 * rows) - offset_y
    t = np.concatenate(([low - offset_y], t, [high - offset_y]))
    radius = np.concatenate(([radius[0]], radius, [radius[-1]]))
    center = origin + np.array((co * offset_x - si * offset_y, si * offset_x + co * offset_y))
    center_uv = center * np.array((scale / w, scale / h))
    full_radius, half_height = float(radius.max()), (high - low) * .5
    inner = np.abs(t) < half_height * .93
    ellipse_basis = np.sqrt(np.maximum(0, 1 - (t / half_height) ** 2))
    ellipse_radius = float(np.median(radius[inner] / np.maximum(ellipse_basis[inner], 1e-9)))
    ellipse_error = float(np.sqrt(np.mean((radius[inner] - ellipse_radius * ellipse_basis[inner]) ** 2)) / half_height)
    straight = np.polyval(np.polyfit(t, radius, 1), t)
    straight_error = float(np.sqrt(np.mean((radius - straight) ** 2)) / half_height)
    silhouette_area = float(np.sum((radius[:-1]+radius[1:])*np.diff(t)))
    fill = min(1., len(xx) / (scale * scale) / max(silhouette_area, 1e-12))
    # Convex-envelope fill and significant profile turns keep bilaterally
    # symmetric foliage/star shapes out of the bottle suggestion.
    envelope = []
    for i in range(len(t)):
        while len(envelope) >= 2:
            a, b = envelope[-2:]
            if ((radius[b]-radius[a])*(t[i]-t[b]) >=
                    (radius[i]-radius[b])*(t[b]-t[a])):
                break
            envelope.pop()
        envelope.append(i)
    convex_r=radius[envelope]
    convex_area = float(np.sum((convex_r[:-1]+convex_r[1:])*np.diff(t[envelope])))
    convex_fill = min(1., silhouette_area / max(convex_area, 1e-12))
    keys = _profile_keys(t, radius, half_height * .015)
    changes = np.diff(radius[keys])
    directions = np.sign(changes[np.abs(changes) > half_height * .025])
    turns = int(np.count_nonzero(np.diff(directions)))
    end_radius_ratio = float(max(radius[0], radius[-1]) / max(full_radius, 1e-12))
    ellipse_iou = 0.
    ellipse_tip_extension = None
    if ellipse_error < .04 and end_radius_ratio < .35 and turns <= 1:
        # A slightly carved/rough ball need not be a perfect ellipse. Check
        # the complete mask as well as the inner profile: a cropped ellipse,
        # jar lip or short cylinder must not lose its flat ends as a sphere.
        gy, gx = np.ogrid[:h, :w]
        dx, dy = (gx + .5) / scale - center[0], (gy + .5) / scale - center[1]
        ex, ey = co * dx + si * dy, -si * dx + co * dy
        ellipse = (ex / ellipse_radius) ** 2 + (ey / half_height) ** 2 <= 1.
        ellipse_iou = float(np.count_nonzero(mask & ellipse) / np.count_nonzero(mask | ellipse))
        # A nearly round jar can still overlap an ellipse while its neck/base
        # cuts off a pole. Extrapolate the inner squared-radius profile to
        # detect a missing end independently of the observed bounding box.
        inside = np.abs(t) < half_height * .9
        quadratic = np.polyfit(t[inside], radius[inside] ** 2, 2)
        if quadratic[0] < 0 and np.polyval(quadratic, -quadratic[1] / (2 * quadratic[0])) > 0:
            poles = np.sort(np.roots(quadratic))
            ellipse_tip_extension = float(max(0., t[0] - poles[0], poles[-1] - t[-1]) / half_height)
    scores = {'symmetry': symmetry, 'ellipse_error': ellipse_error, 'straight_error': straight_error,
              'profile_fill': fill, 'convex_fill': convex_fill, 'profile_turns': turns,
              'ellipse_iou': ellipse_iou, 'end_radius_ratio': end_radius_ratio,
              'ellipse_tip_extension': ellipse_tip_extension,
              'aspect': half_height / max(full_radius, 1e-12), 'islands': islands,
              'discarded_fraction':discarded_fraction}
    resolved, reason = kind, ''
    if kind == 'AUTO':
        if discarded_fraction > .002 or fill < .98:
            resolved, reason = 'FREE', '轮廓包含分离部分或凹入结构'
        elif symmetry < .94:
            resolved, reason = 'FREE', '轮廓不够对称'
        elif ellipse_iou >= .95 and ellipse_tip_extension is not None and ellipse_tip_extension <= .02:
            resolved = 'SPHERE'
        elif straight_error < .018:
            resolved, reason = 'FREE', '轮廓无法区分圆柱与方柱'
        elif .55 <= scores['aspect'] <= 8. and straight_error >= .025 and convex_fill >= .55 and turns <= 3:
            resolved = 'ROUND'
        else:
            resolved, reason = 'FREE', '轮廓不确定'
    if symmetry < .85 and kind not in {'FREE', 'AUTO', 'HOUSE'}:
        warnings.append('轮廓不对称，已按轴拟合')
    if fill < .92:
        warnings.append('体块按外轮廓生成')
    if resolved == 'FREE' and kind == 'AUTO':
        warnings.append('自动：未识别，按鼓起')
    requires_local_geometry = bool(preserve_topology and fill < .98)
    if requires_local_geometry:
        resolved = 'FREE'
        reason = '轮廓存在轴向凹入空隙；单轴体块会填平空隙，已保留完整轮廓并改用局部体积'
        warnings.append(reason)
    scores.update(topology)
    # End rows smaller than a raster pixel are true cone/ellipsoid poles.
    if radius[0] < 1.6 / scale:
        radius[0] = 0.
    if radius[-1] < 1.6 / scale:
        radius[-1] = 0.
    original_h, original_w = original.shape
    bounds = np.array(((xx.min() / w, yy.min() / h), ((xx.max() + 1) / w, (yy.max() + 1) / h)))
    crop = (int(math.floor(bounds[0, 0] * original_w)), int(math.floor(bounds[0, 1] * original_h)),
            int(math.ceil(bounds[1, 0] * original_w)), int(math.ceil(bounds[1, 1] * original_h)))
    columns=np.arange(int(xx.min()),int(xx.max())+1)
    top_rows=h-1-np.argmax(mask[::-1,columns],axis=0)
    central=(columns>=np.quantile(columns,.1))&(columns<=np.quantile(columns,.9))
    line=np.polyfit(columns[central],top_rows[central],1)
    line_error=float(np.max(np.abs(np.polyval(line,columns[central])-top_rows[central])))
    if line_error<=1.5:
        roof_hint='SHED' if abs(line[0])>.05 else 'FLAT'
    else:
        roof_hint='GABLE' if radius[-1]/full_radius<.15 else 'HIP'
    wide=np.flatnonzero(radius>=full_radius*.98)
    roof_fraction=float((t[-1]-t[wide[-1]])/np.ptp(t)) if len(wide) else .25
    row_center = (left + right) * .5 - offset_x
    row_center = np.concatenate(([row_center[0]], row_center, [row_center[-1]]))
    return {'requested_kind': kind, 'resolved_kind': resolved,
            'fallback': (kind == 'AUTO' and resolved == 'FREE') or requires_local_geometry,
            'requires_local_geometry': requires_local_geometry,
            'reason': reason, 'mask': mask, 'crop_pixels': crop, 'axis_angle': angle,
            'center_uv': center_uv, 'profile_t': t, 'profile_radius': radius,
            'profile_center': row_center, 'bounds_uv': bounds,
            'scores': scores, 'warnings': warnings, 'image_size': (original_w, original_h),
            'ellipse_radius': ellipse_radius, 'half_height': half_height,
            'roof_hint':roof_hint,'roof_height':roof_fraction,
            'seconds': time.perf_counter() - started}


def _finite(name, value, minimum, maximum):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not minimum <= value <= maximum:
        raise ValueError(name + '超出范围')
    return float(value)


def _profile_keys(t, r, tolerance):
    """Piecewise-linear corner preservation; independent of regular density."""
    keep = {0, len(t) - 1}
    pending = [(0, len(t) - 1)]
    while pending:
        a, b = pending.pop()
        if b - a < 2:
            continue
        estimate = r[a] + (r[b] - r[a]) * (t[a+1:b] - t[a]) / (t[b] - t[a])
        errors = np.abs(r[a+1:b] - estimate)
        at = int(np.argmax(errors)) + a + 1
        if errors[at-a-1] > tolerance:
            keep.add(at)
            pending.extend(((a, at), (at, b)))
    return np.array(sorted(keep))


def _profile_levels(t, keys, rows):
    """Sample the profile without float-neighbour rings, preferring corners.

    A profile corner and a linspace point may differ only by rounding. Keeping
    both creates zero-area walls after Blender converts vertices to float32.
    The tolerance is well below a source pixel and preserves the traced ends.
    """
    anchors = np.asarray(t[keys], dtype=float)
    tolerance = float(np.ptp(t)) * 1e-7
    samples = np.linspace(t[0], t[-1], rows)
    right = np.searchsorted(anchors, samples)
    distance = np.minimum(abs(samples - anchors[np.clip(right, 0, len(anchors)-1)]),
                          abs(samples - anchors[np.clip(right-1, 0, len(anchors)-1)]))
    levels = np.sort(np.concatenate((anchors, samples[distance > tolerance])))
    keep = np.r_[True, np.diff(levels) > tolerance]
    levels = levels[keep]
    levels[0], levels[-1] = t[0], t[-1]
    return levels


def _linear_profile(t, radius):
    """Robust side slope, excluding projected cap rows and small edge details."""
    t, radius = np.asarray(t, float), np.asarray(radius, float)
    inside = (t >= t[0] + np.ptp(t) * .1) & (t <= t[-1] - np.ptp(t) * .1)
    if inside.sum() < 3:
        inside = np.ones(len(t), bool)
    x, y = t[inside], radius[inside]
    design = np.column_stack((x, np.ones(len(x))))
    coefficient = np.linalg.lstsq(design, y, rcond=None)[0]
    for _ in range(4):
        residual = y - design @ coefficient
        mad = float(np.median(abs(residual - np.median(residual))))
        keep = abs(residual) <= max(3. * mad, np.ptp(t) * .003)
        if keep.sum() < 3:
            break
        coefficient = np.linalg.lstsq(design[keep], y[keep], rcond=None)[0]
    error = float(np.quantile(abs(y - design @ coefficient), .9))
    return coefficient, error, float(np.median(y))


def round_profile_kind(analysis):
    """Subdivide an already confirmed round surface, never a flat silhouette."""
    t, r = np.asarray(analysis['profile_t']), np.asarray(analysis['profile_radius'])
    coeff, error, radius = _linear_profile(t, r)
    if error > max(radius * .055, np.ptp(t) * .005):
        return 'ROUND'
    change = abs(coeff[0]) * np.ptp(t) / max(radius, 1e-9)
    return 'CYLINDER' if change < .1 else 'CONE'


def _shape_profile(t, radius, kind):
    if kind not in {'CYLINDER', 'CONE', 'PRISM'}:
        return np.asarray(radius, float)
    coeff, _, median = _linear_profile(t, radius)
    if kind in {'CYLINDER', 'PRISM'}:
        return np.full_like(t, median, dtype=float)
    # Clamp the two endpoints, then interpolate: clipping every sample could
    # create a run of zero-radius stations and disconnected poles.
    ends = np.maximum(0., np.polyval(coeff, t[[0, -1]]))
    result = np.interp(t, t[[0, -1]], ends)
    # A deliberate cone choice on a straight-sided source must still produce
    # a cone; measured frusta retain their observed direction and taper.
    if np.ptp(result) < max(median * .1, 1e-9):
        result = median * (t[-1] - t) / np.ptp(t)
    return result


def _open_profile(ys, radii, wall):
    """Construct an explicit opening without following a projected lip to a pole.

    The uppermost image rows can be the far arc of an elliptical mouth, while
    the lower body may end in a point. Only an explicit opening request uses
    this bounded rim crop and raises the cavity floor to a viable radius.
    """
    ys, radii = np.asarray(ys, float), np.asarray(radii, float)
    height = float(np.ptp(ys))
    upper = np.flatnonzero(ys >= ys[-1] - height * .2)
    peak = int(upper[np.argmax(radii[upper])])
    if radii[-1] < radii[peak] * .65 and radii[peak] > wall * 1.5:
        ys, radii = ys[:peak + 1], radii[:peak + 1]
    if len(ys) < 2 or radii[-1] <= wall or wall >= np.ptp(ys):
        raise ValueError('壁厚过大或开口半径不足')
    floor = float(ys[0] + wall)
    minimum = wall + max(height * 1e-5, wall * .05)
    bad = np.flatnonzero((ys >= floor) & (radii <= minimum))
    if np.interp(floor, ys, radii) <= minimum:
        bad = np.union1d(bad, np.searchsorted(ys, floor, side='right') - 1)
    if len(bad):
        at = int(bad[-1])
        if at >= len(ys) - 1 or radii[at + 1] <= minimum:
            raise ValueError('壁厚超过局部半径')
        crossing = ys[at] + (minimum - radii[at]) * (ys[at + 1] - ys[at]) / (radii[at + 1] - radii[at])
        floor = max(floor, float(crossing))
    if floor >= ys[-1] or floor > ys[0] + height * .45:
        raise ValueError('壁厚过大，内腔高度不足')
    # Exclude a coincident sampled floor just as for the outer sampling grid.
    iy = np.concatenate(([floor], ys[ys > floor + height * 1e-7]))
    ir = np.interp(iy, ys, radii) - wall
    if np.any(ir <= 0):
        raise ValueError('壁厚超过局部半径')
    return ys, radii, iy, ir


def build_body(analysis, *, width, height, edge_length=.025, segments=48,
               rotation=0., depth_ratio=1., open_top=False, wall_thickness=.03,
               roof='AUTO', roof_height=.25, eaves=0., max_vertices=32768,
               sides=6, preserve_profile=False):
    """Build manifold meshes. FREE is routed to the host's existing balloon tool."""
    started = time.perf_counter()
    if analysis.get('requires_local_geometry'):
        raise ValueError(analysis.get('reason') or '此轮廓需要保留孔洞与分离部分，不能生成单轴体块')
    width = _finite('宽度', width, 1e-8, 1e8)
    height = _finite('高度', height, 1e-8, 1e8)
    edge_length = _finite('边长', edge_length, .0001, 1.)
    rotation = _finite('旋转角', rotation, -math.tau * 100, math.tau * 100)
    depth_ratio = _finite('拉伸', depth_ratio, .01, 100.)
    wall_thickness = _finite('壁厚', wall_thickness, .0001, .49)
    if type(segments) is not int or not 3 <= segments <= 256:
        raise ValueError('截面边数必须为 3–256')
    if type(sides) is not int or not 3 <= sides <= 64:
        raise ValueError('多棱柱边数必须为 3–64')
    if type(preserve_profile) is not bool:
        raise ValueError('轮廓保留参数无效')
    if type(max_vertices) is not int or not 8 <= max_vertices <= 32768:
        raise ValueError('顶点预算必须为 8–32768')
    kind = analysis['resolved_kind']
    if kind not in {'ROUND', 'CYLINDER', 'CONE', 'SPHERE', 'SQUARE', 'HOUSE', 'PRISM'}:
        raise ValueError('请选择平面、加厚或鼓起模式')
    if kind == 'SQUARE' and segments not in {4, 6, 8}:
        segments = 4
    if kind == 'PRISM':
        segments = sides
    warnings = list(analysis.get('warnings', []))
    t, radius = np.asarray(analysis['profile_t']), np.asarray(analysis['profile_radius'])
    if len(t) < 3 or t.shape != radius.shape or not np.isfinite(t).all() or not np.isfinite(radius).all() or np.any(np.diff(t) <= 0) or np.any(radius < 0):
        raise ValueError('体块轮廓无效')
    offsets = np.zeros_like(t)
    if preserve_profile:
        offsets = np.asarray(analysis.get('profile_center', offsets), dtype=float)
        if offsets.shape != t.shape or not np.isfinite(offsets).all():
            raise ValueError('体块中心轮廓无效')
    else:
        radius = _shape_profile(t, radius, kind)
    characteristic = max(float(np.ptp(t)), float(radius.max()) * 2)
    vertices, faces, surface = [], [], []
    if kind == 'HOUSE':
        if roof=='AUTO' and analysis.get('roof_hint'):
            roof=analysis['roof_hint']
            roof_height=float(np.clip(analysis.get('roof_height',.25)+roof_height-.25,0.,.95))
        _house(vertices, faces, surface, t, radius, depth_ratio, roof, roof_height, eaves)
        # A true box/roof yaw, normalized to the observed projected width.
        original_radius=max(abs(p[0]) for p in vertices)
        cr,sr=math.cos(rotation),math.sin(rotation)
        rotated=[(cr*x-sr*z,y,sr*x+cr*z) for x,y,z in vertices]
        factor=original_radius/max(abs(p[0]) for p in rotated)
        vertices=[(x*factor,y,z*factor) for x,y,z in rotated]
    else:
        if open_top and kind == 'SPHERE':
            raise ValueError('球体不支持开口')
        capacity = (max_vertices - 4) // (segments * (2 if open_top else 1))
        if capacity < 3:
            raise ValueError('顶点预算不足，请减少截面边数')
        requested_rows = max(3, int(math.ceil(np.ptp(t) / (characteristic * edge_length))) + 1)
        rows = min(capacity, requested_rows)
        if rows < requested_rows:
            warnings.append('已降低密度以保持顶点预算')
        if kind == 'SPHERE' and not preserve_profile:
            ys = -analysis['half_height'] * np.cos(np.linspace(0, math.pi, rows))
            radii = analysis['ellipse_radius'] * np.sin(np.linspace(0, math.pi, rows))
            radii[[0, -1]] = 0.
        else:
            keys = _profile_keys(t, radius, characteristic * .0015)
            if preserve_profile:
                keys = np.union1d(keys, _profile_keys(t, offsets, characteristic * .0015))
            ys = _profile_levels(t, keys, rows)
            if len(ys) > capacity:
                ys = np.linspace(t[0], t[-1], capacity)
                if '已降低密度以保持顶点预算' not in warnings:
                    warnings.append('已降低密度以保持顶点预算')
            radii = np.interp(ys, t, radius)
        if open_top:
            ys, radii, inner_y, inner_r = _open_profile(ys, radii, wall_thickness * characteristic)
        theta = np.arange(segments) * math.tau / segments + (math.pi / 4 if kind == 'SQUARE' else rotation)
        cx, cz = np.cos(theta), np.sin(theta)
        # SQUARE width matches the traced silhouette even at 45 degree rotation.
        if kind == 'SQUARE':
            cr,sr=math.cos(rotation),math.sin(rotation)
            cx,cz=cr*cx-sr*cz*depth_ratio,sr*cx+cr*cz*depth_ratio
            norm = max(abs(cx.min()), abs(cx.max()))
            cx, cz = cx / norm, cz / norm
        elif kind == 'PRISM' or preserve_profile:
            # Odd-sided prisms and arbitrary angular sampling need both
            # projected extrema aligned to the measured left/right edges.
            midpoint = (cx.min() + cx.max()) * .5
            extent = (cx.max() - cx.min()) * .5
            cx, cz = (cx - midpoint) / extent, cz / extent
        ring_ratio=1. if kind=='SQUARE' else depth_ratio
        centers = np.interp(ys, t, offsets)
        rings = _rings(vertices, ys, radii, cx, cz, ring_ratio, centers)
        _walls(faces, surface, vertices, rings)
        _cap(vertices, faces, surface, rings[0], ys[0], top=False, center_x=centers[0])
        if not open_top:
            _cap(vertices, faces, surface, rings[-1], ys[-1], top=True, center_x=centers[-1])
        else:
            inner_centers = np.interp(inner_y, t, offsets)
            inner = _rings(vertices, inner_y, inner_r, cx, cz, ring_ratio, inner_centers)
            _walls(faces, surface, vertices, inner, reverse=True)
            _cap(vertices, faces, surface, inner[0], inner_y[0], top=True, center_x=inner_centers[0])
            for j in range(segments):
                k = (j + 1) % segments
                faces.append((rings[-1][j], inner[-1][j], inner[-1][k], rings[-1][k]))
                surface.append(2)
    points = np.asarray(vertices, dtype=np.float64)
    if not 4 <= len(points) <= max_vertices:
        raise ValueError('体块超过顶点预算')
    angle = float(analysis['axis_angle'])
    co, si = math.cos(angle), math.sin(angle)
    image_w, image_h = analysis['image_size']
    scale_x, scale_y = max(image_w, image_h) / image_w * width, max(image_w, image_h) / image_h * height
    center_uv = analysis['center_uv']
    x = points[:, 0] * co - points[:, 1] * si
    y = points[:, 0] * si + points[:, 1] * co
    points[:, 0] = x * scale_x + (center_uv[0] - .5) * width
    points[:, 1] = y * scale_y + (center_uv[1] - .5) * height
    points[:, 2] *= math.sqrt(scale_x * scale_y)
    uv = np.column_stack((points[:, 0] / width + .5, points[:, 1] / height + .5))
    uv = np.clip(uv, 0, 1)
    return {'vertices': points, 'faces': faces, 'uv': uv, 'surface': np.asarray(surface, np.int32),
            'stats': {'vertices': len(points), 'faces': len(faces), 'segments': segments,
                      'kind': kind, 'sides':sides if kind=='PRISM' else None,
                      'preserve_profile':preserve_profile, 'roof':roof if kind=='HOUSE' else None,
                      'open_top':bool(open_top),'wall_thickness':wall_thickness,
                      'seconds': time.perf_counter() - started}, 'warnings': warnings}


def _rings(vertices, ys, radii, cx, cz, depth_ratio, centers=None):
    rings = []
    if centers is None:
        centers = np.zeros(len(ys))
    for y, r, center in zip(ys, radii, centers):
        if r <= 1e-12:
            rings.append([len(vertices)])
            vertices.append((float(center), float(y), 0.))
        else:
            ring = list(range(len(vertices), len(vertices) + len(cx)))
            vertices.extend(zip(center + r * cx, np.full(len(cx), y), r * cz * depth_ratio))
            rings.append(ring)
    return rings


def _walls(faces, surface, vertices, rings, reverse=False):
    for bottom, top in zip(rings, rings[1:]):
        n = max(len(bottom), len(top))
        for j in range(n):
            k = (j + 1) % n
            if len(bottom) == 1:
                face = (bottom[0], top[j], top[k])
            elif len(top) == 1:
                face = (bottom[j], top[0], bottom[k])
            else:
                face = (bottom[j], top[j], top[k], bottom[k])
            if reverse:
                face = tuple(reversed(face))
            faces.append(face)
            front = sum(vertices[index][2] for index in face)
            surface.append(2 if reverse else (0 if front >= 0 else 1))


def _cap(vertices, faces, surface, ring, y, top, center_x=0.):
    if len(ring) == 1:
        return
    center = len(vertices)
    vertices.append((float(center_x), float(y), 0.))
    for j in range(len(ring)):
        a, b = ring[j], ring[(j + 1) % len(ring)]
        faces.append((center, b, a) if top else (center, a, b))
        surface.append(2)


def _house(vertices, faces, surface, t, radius, depth_ratio, roof, roof_height, eaves):
    if roof not in {'AUTO', 'GABLE', 'HIP', 'SHED', 'FLAT'}:
        raise ValueError('屋顶类型无效')
    roof_height = _finite('屋顶高度', roof_height, 0., .95)
    eaves = _finite('出檐', eaves, 0., .5)
    r, bottom, top = float(radius.max()), float(t[0]), float(t[-1])
    if roof == 'AUTO':
        ratio = radius[-1] / r
        roof = 'GABLE' if ratio < .15 else ('HIP' if ratio < .92 else 'FLAT')
        keys = np.flatnonzero(radius >= r * .98)
        level = float(t[keys[-1]]) if roof != 'FLAT' and len(keys) else top
    else:
        level = top if roof == 'FLAT' else top - (top - bottom) * roof_height
    if top - level < (top - bottom) * .015:
        roof, level = 'FLAT', top
    d = r * depth_ratio
    vertices.extend([(-r,bottom,-d),(r,bottom,-d),(r,bottom,d),(-r,bottom,d),
                     (-r,level,-d),(r,level,-d),(r,level,d),(-r,level,d)])
    faces.extend([(0,1,2,3),(0,4,5,1),(1,5,6,2),(2,6,7,3),(3,7,4,0)])
    surface.extend([2,1,2,0,2])
    if roof == 'FLAT':
        faces.append((4,7,6,5)); surface.append(2)
        return
    if eaves:
        # Extra roof footprint connected by a horizontal soffit ring.
        start = len(vertices)
        rr, dd = r * (1 + eaves), d + r * eaves
        vertices.extend([(-rr,level,-dd),(rr,level,-dd),(rr,level,dd),(-rr,level,dd)])
        for j in range(4):
            k=(j+1)%4
            faces.append((4+j, start+j, start+k, 4+k));surface.append(2)
        roof_ring = list(range(start,start+4))
    else:
        roof_ring = [4,5,6,7]
    a,b,c,dv = roof_ring
    if roof == 'GABLE':
        e,f=len(vertices),len(vertices)+1
        vertices.extend([(0.,top,vertices[a][2]),(0.,top,vertices[dv][2])])
        faces.extend([(a,e,b),(dv,c,f),(a,dv,f,e),(e,f,c,b)])
        surface.extend([1,0,2,2])
    elif roof == 'HIP':
        rr = min(r * .85, max(r * .1, float(radius[-1])))
        e,f=len(vertices),len(vertices)+1
        vertices.extend([(-rr,top,0.),(rr,top,0.)])
        faces.extend([(a,e,f,b),(dv,c,f,e),(a,dv,e),(b,f,c)])
        surface.extend([1,0,2,2])
    else:
        # Single slope: lift the right eave, keeping a closed four-sided roof.
        e,f=len(vertices),len(vertices)+1
        vertices.extend([(vertices[b][0],top,vertices[b][2]),(vertices[c][0],top,vertices[c][2])])
        faces.extend([(a,e,b),(dv,c,f),(b,e,f,c),(a,dv,f,e)])
        surface.extend([1,0,2,2])
