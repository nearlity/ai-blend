"""Opt-in structural bodies with an explicit similarity object-to-camera fit.

This module never changes the legacy builder. A rejected correction returns None
so the host can retain its original-image path and explain the reason. Image UVs
remain projection coordinates; the independent color atlas owns its loop UVs.
"""
import math
import time

import numpy as np

from . import body, body_depth
from .camera import project_points, validate_intrinsics
from .cutout import area_downsample

KINDS = {'SQUARE', 'ROUND', 'CYLINDER', 'CONE', 'SPHERE', 'HOUSE', 'PRISM'}
MIN_IOU = .95
MAX_VERTICES = 32768


def _rotation(vector):
    angle = float(np.linalg.norm(vector))
    if angle < 1e-14:
        return np.eye(3)
    x, y, z = np.asarray(vector) / angle
    cross = np.array(((0., -z, y), (z, 0., -x), (-y, x, 0.)))
    return np.eye(3) + math.sin(angle) * cross + (1 - math.cos(angle)) * (cross @ cross)


def _robust_line(t, radius):
    design = np.column_stack((t, np.ones(len(t))))
    keep = np.ones(len(t), bool)
    coefficient = np.linalg.lstsq(design, radius, rcond=None)[0]
    for _ in range(4):
        error = radius - design @ coefficient
        mad = float(np.median(abs(error - np.median(error))))
        keep = abs(error) <= max(mad * 3., np.ptp(t) * .003)
        if keep.sum() < 3:
            break
        coefficient = np.linalg.lstsq(design[keep], radius[keep], rcond=None)[0]
    return coefficient, float(np.quantile(abs(radius - design @ coefficient), .9))


def _profile(analysis, kind):
    t = np.asarray(analysis['profile_t'], float)
    r = np.asarray(analysis['profile_radius'], float)
    if len(t) < 3 or t.shape != r.shape or not np.isfinite(t).all() or not np.isfinite(r).all():
        raise ValueError('修正轮廓无效')
    if kind in {'CYLINDER', 'CONE', 'PRISM'}:
        return t[[0, -1]], body._shape_profile(t, r, kind)[[0, -1]], 'linear'
    # Endpoint anti-aliasing/cap rows cannot set the slope of the main body.
    inside = (t > t[0] + np.ptp(t) * .035) & (t < t[-1] - np.ptp(t) * .035)
    coeff, residual = _robust_line(t[inside], r[inside])
    if kind == 'SQUARE' or residual <= np.ptp(t) * .012:
        if kind == 'SQUARE' and residual > np.ptp(t) * .045:
            raise ValueError('轮廓不是可靠的直边或收分柱')
        ys = t[[0, -1]]
        radii = np.maximum(0., np.polyval(coeff, ys))
        if np.ptp(radii) < np.ptp(t) * .008:
            radii[:] = np.median(r[inside])
        return ys, radii, 'linear'
    # Bottle shoulders, neck and lip remain distinct structural stations.
    filtered = r.copy()
    for _ in range(2):
        filtered[1:-1] = np.median(np.stack((filtered[:-2], filtered[1:-1], filtered[2:])), axis=0)
    keys = body._profile_keys(t, filtered, np.ptp(t) * .004)
    if len(keys) > 32:
        raise ValueError('轮廓转折过多，无法可靠修正瓶罐')
    return t[keys], filtered[keys], 'profile'


def _mesh(ys, radii, kind, parameters):
    segments = int(parameters.get('segments', 48))
    if kind == 'PRISM':
        segments = parameters.get('sides', 6)
        if type(segments) is not int or not 3 <= segments <= 64:
            raise ValueError('多棱柱边数必须为 3–64')
    if kind == 'SQUARE' and segments not in {4, 6, 8}:
        segments = 4
    if not 3 <= segments <= 128:
        raise ValueError('截面边数必须为 3–128')
    vertices, faces, surface, regions = [], [], [], []
    ratio = float(parameters.get('depth_ratio', 1.))
    if kind == 'HOUSE':
        roof = parameters.get('roof', 'GABLE')
        body._house(vertices, faces, surface, ys, radii, ratio, roof,
                    float(parameters.get('roof_height', .25)), float(parameters.get('eaves', 0.)))
        v = np.asarray(vertices, float)
        for face in faces:
            p = v[list(face)]
            n = np.cross(p[1] - p[0], p[2] - p[0])
            regions.append('bottom' if n[1] < -abs(n).max() * .99 else
                           ('roof' if abs(n[1]) > np.linalg.norm(n) * .01 else 'wall'))
    else:
        if kind == 'SPHERE' and parameters.get('open_top', False):
            raise ValueError('球体不支持开口')
        if parameters.get('open_top', False):
            wall = float(parameters.get('wall_thickness', .03)) * max(np.ptp(ys), 2 * max(radii))
            ys, radii, iy, ir = body._open_profile(ys, radii, wall)
        angle = np.arange(segments) * math.tau / segments + (math.pi / 4 if kind == 'SQUARE' else 0.)
        cx, cz = np.cos(angle), np.sin(angle)
        if kind == 'SQUARE':
            factor = np.max(abs(cx)); cx, cz = cx / factor, cz / factor
        elif kind == 'PRISM':
            center, extent = (cx.min() + cx.max()) * .5, (cx.max() - cx.min()) * .5
            cx, cz = (cx - center) / extent, cz / extent
        rings = body._rings(vertices, ys, radii, cx, cz, ratio)
        body._walls(faces, surface, vertices, rings)
        regions.extend(['outer' if kind == 'SPHERE' else 'wall'] * len(faces))
        body._cap(vertices, faces, surface, rings[0], ys[0], top=False)
        regions.extend(['bottom'] * (len(faces) - len(regions)))
        if not parameters.get('open_top', False):
            body._cap(vertices, faces, surface, rings[-1], ys[-1], top=True)
            regions.extend(['top'] * (len(faces) - len(regions)))
        else:
            inner = body._rings(vertices, iy, ir, cx, cz, ratio)
            body._walls(faces, surface, vertices, inner, reverse=True)
            regions.extend(['inner'] * (len(faces) - len(regions)))
            body._cap(vertices, faces, surface, inner[0], iy[0], top=True)
            regions.extend(['inner_bottom'] * (len(faces) - len(regions)))
            for j in range(segments):
                k = (j + 1) % segments
                faces.append((rings[-1][j], inner[-1][j], inner[-1][k], rings[-1][k]))
                surface.append(2); regions.append('rim')
    if not 4 <= len(vertices) <= int(parameters.get('max_vertices', MAX_VERTICES)):
        raise ValueError('修正网格超过顶点预算')
    smooth = [kind in body.ROUND_KINDS | {'SPHERE'} and region in {'wall', 'inner', 'outer'} for region in regions]
    return dict(vertices=np.asarray(vertices, float), faces=faces, surface=np.asarray(surface, np.int32),
                face_regions=regions, face_smooth=np.asarray(smooth, bool),
                stats=dict(vertices=len(vertices), faces=len(faces), segments=segments, kind=kind,
                           roof=parameters.get('roof') if kind == 'HOUSE' else None,
                           open_top=bool(parameters.get('open_top', False)),
                           wall_thickness=float(parameters.get('wall_thickness', .03)),
                           structural_rings=len(ys)), warnings=[])


def _normal_frame(fit):
    clusters = fit.get('normal_clusters', [])
    pairs = [(a, b) for a in clusters for b in clusters if a is not b and
             abs(np.dot(a['normal'], b['normal'])) < .25 and
             abs(a['normal'][1]) < .65 and abs(b['normal'][1]) < .65]
    if not pairs:
        raise ValueError('缺少两面可靠的墙体方向，不能估计透视修正')
    a, b = max(pairs, key=lambda pair: pair[0]['fraction'] + pair[1]['fraction'])
    nx, nz = sorted((np.asarray(a['normal']), np.asarray(b['normal'])), key=lambda n: -abs(n[0]))
    nx = nx if nx[0] >= 0 else -nx
    nz = nz - nx * np.dot(nx, nz); nz /= np.linalg.norm(nz)
    ny = np.cross(nz, nx)
    if ny[1] < 0:
        ny = -ny
    return np.column_stack((nx, ny, np.cross(nx, ny)))


def _axis_frame(axis):
    ny = np.asarray(axis, float); ny /= np.linalg.norm(ny)
    if ny[1] < 0:
        ny = -ny
    nx = np.cross(ny, (0., 0., 1.)); nx /= np.linalg.norm(nx)
    return np.column_stack((nx, ny, np.cross(nx, ny)))


def _round_axis(normals, seed):
    """Side normals of a cone lie in an offset plane, not through the origin.

    Centering the dominant normal belt preserves a frustum's true axis. The
    uncentered normal fit confuses its taper with a camera tilt. For bottles,
    the largest coherent belt selects the belly/neck rather than shoulders.
    """
    axis = np.asarray(seed, float); axis /= np.linalg.norm(axis)
    for _ in range(3):
        dot = normals @ axis
        lateral = abs(dot) < .75
        if lateral.sum() < 32:
            break
        center = np.median(dot[lateral]); error = abs(dot - center)
        keep = lateral & (error <= max(.035, 2.5 * np.median(error[lateral])))
        if keep.sum() < 32:
            break
        q = normals[keep] - np.mean(normals[keep], axis=0)
        _, vectors = np.linalg.eigh(q.T @ q)
        candidate = vectors[:, 0]
        if abs(candidate @ axis) < .7:
            break
        axis = candidate if candidate[1] >= 0 else -candidate
    return axis


def _circle(q):
    keep = np.ones(len(q), bool)
    for _ in range(3):
        p = q[keep]
        fit = np.linalg.lstsq(np.column_stack((2 * p, np.ones(len(p)))), np.sum(p * p, axis=1), rcond=None)[0]
        center = fit[:2]
        radial = np.linalg.norm(q - center, axis=1)
        radius = np.median(radial)
        error = abs(radial - radius)
        new = error < max(np.median(error) * 4., radius * .015)
        if new.sum() < 12:
            break
        keep = new
    return center, radius


def _depth_seed(analysis, payload, fit, kind, parameters):
    points, normals, _ = body_depth._sample(analysis, payload)
    if kind in {'SQUARE', 'HOUSE'}:
        rotation = _normal_frame(fit)
    elif kind in body.ROUND_KINDS:
        rotation = _axis_frame(_round_axis(normals, fit.get('axis', (0., 1., 0.))))
    else:
        rotation = np.eye(3)
    q = points @ rotation
    bounds = np.quantile(q, (.001, .999), axis=0)
    center_local = bounds.mean(axis=0)
    half = np.diff(bounds, axis=0)[0] * .5
    if np.any(half <= 1e-6):
        raise ValueError('深度主体尺寸不可靠')
    shape = dict(parameters, rotation=0., depth_ratio=1.)
    if kind in {'SQUARE', 'HOUSE'}:
        ys = np.array((-half[1], half[1])); radii = np.full(2, half[0])
        shape['depth_ratio'] = half[2] / half[0]
        if kind == 'HOUSE':
            shape['roof'] = parameters.get('roof', 'AUTO')
            if shape['roof'] == 'AUTO':
                shape['roof'] = fit.get('roof') or analysis.get('roof_hint', 'GABLE')
            shape['roof_height'] = analysis.get('roof_height', .25) + float(parameters.get('roof_height', .25)) - .25
    elif kind == 'SPHERE':
        sphere = fit.get('sphere')
        if sphere is not None and sphere['inlier_ratio'] >= .8:
            center_local = np.asarray(sphere['center'], float)
            half[:] = sphere['radius']
        else:
            # Hidden depth is an estimate; do not take the visible hemisphere's
            # depth range as the full ellipsoid diameter.
            half[2] = half[0]
            center_local[2] = np.quantile(q[:, 2], .995) - half[2]
        rows = max(9, min(65, int(math.ceil(1 / float(parameters.get('edge_length', .025)))) + 1))
        angle = np.linspace(0., math.pi, rows)
        ys = -half[1] * np.cos(angle); radii = half[0] * np.sin(angle); radii[[0, -1]] = 0.
        shape['depth_ratio'] = half[2] / half[0]
    else:
        lateral = abs(normals @ rotation[:, 1]) < .8
        bins = np.linspace(bounds[0, 1], bounds[1, 1], 33)
        circles = []
        for lo, hi in zip(bins[:-1], bins[1:]):
            selected = lateral & (q[:, 1] >= lo) & (q[:, 1] < hi)
            if selected.sum() >= 16:
                c, radius = _circle(q[selected][:, (0, 2)])
                if 0 < radius < half[1] * 2:
                    circles.append((lo, hi, c, radius))
        if len(circles) < 4:
            raise ValueError('圆截面深度不足，保留原形')
        radial_center = np.median([item[2] for item in circles], axis=0)
        center_local[[0, 2]] = radial_center
        radial = np.linalg.norm(q[:, (0, 2)] - radial_center, axis=1)
        ts, rs = [], []
        for lo, hi, _, _ in circles:
            selected = lateral & (q[:, 1] >= lo) & (q[:, 1] < hi)
            ts.append((lo + hi) * .5 - center_local[1]); rs.append(np.median(radial[selected]))
        ts, rs = np.asarray(ts), np.asarray(rs)
        coeff, residual = _robust_line(ts, rs)
        if kind in {'CYLINDER', 'CONE'} or residual < half[1] * .025:
            ys = np.array((-half[1], half[1])); radii = np.maximum(0., np.polyval(coeff, ys))
            if kind == 'CYLINDER' or np.ptp(radii) < half[1] * .025:
                radii[:] = np.median(rs)
            if kind == 'CONE' and np.ptp(radii) < half[1] * .025:
                radii[-1] = 0.
        else:
            ts = np.concatenate(([-half[1]], ts, [half[1]])); rs = np.concatenate(([rs[0]], rs, [rs[-1]]))
            keys = body._profile_keys(ts, rs, half[1] * .008)
            ys, radii = ts[keys], rs[keys]
    return _mesh(ys, radii, kind, shape), rotation, center_local @ rotation.T


class _SilhouetteObjective:
    """Bounded vectorized row intervals; the final independent gate stays 512px."""
    def __init__(self, analysis, faces):
        mask = area_downsample(np.asarray(analysis['mask'], float), 384) > .5
        h, w = mask.shape
        self.rows = (np.arange(h) + .5) / h
        active = mask.any(axis=1)
        self.left = np.argmax(mask, axis=1) / w
        self.right = (w - np.argmax(mask[:, ::-1], axis=1)) / w
        self.target = np.where(active, self.right - self.left, 0.)
        self.active = active
        self.edges = np.asarray(sorted({tuple(sorted((f[i], f[(i + 1) % len(f)])))
                                        for f in faces for i in range(len(f))}))

    def __call__(self, uv):
        if not np.isfinite(uv).all() or np.any(abs(uv) > 4):
            return -1.
        a, b = uv[self.edges[:, 0]], uv[self.edges[:, 1]]
        dy = b[:, 1] - a[:, 1]
        use = ((abs(dy) > 1e-10)[None, :] & (self.rows[:, None] >= np.minimum(a[:, 1], b[:, 1])) &
               (self.rows[:, None] < np.maximum(a[:, 1], b[:, 1])))
        x = a[:, 0] + (self.rows[:, None] - a[:, 1]) * ((b[:, 0] - a[:, 0]) / np.where(abs(dy) > 1e-10, dy, 1.))[None, :]
        left = np.min(np.where(use, x, np.inf), axis=1)
        right = np.max(np.where(use, x, -np.inf), axis=1)
        active = use.any(axis=1)
        predicted = np.where(active, np.maximum(right - left, 0.), 0.)
        intersection = np.where(active & self.active, np.maximum(0., np.minimum(right, self.right) - np.maximum(left, self.left)), 0.)
        return float(intersection.sum() / max((predicted + self.target - intersection).sum(), 1e-12))


def _square_corner_support(analysis, payload, fit, rgb):
    """Cross-check a two-plane depth seam against an independent RGB edge.

    This bounded search is only for the visible vertical edge of a four-sided
    box. Depth selects a narrow band, never the final image edge. Weak, textured
    or ambiguous evidence simply leaves the original silhouette fit intact.
    RGB uses the same bottom-up, full-image coordinates as the alpha mask.
    """
    evidence = dict(applied=False, reason='missing_rgb')
    if rgb is None:
        return None, evidence
    cached = rgb if isinstance(rgb, dict) else None
    rgb = np.asarray(cached['preview'] if cached is not None else rgb, dtype=float)
    if rgb.ndim != 3 or rgb.shape[2] < 3 or min(rgb.shape[:2]) < 32:
        evidence['reason'] = 'invalid_rgb'
        return None, evidence
    # The host supplies its cached <=512px preview; bound standalone callers too.
    source_width, source_height = cached['size'] if cached is not None else (rgb.shape[1], rgb.shape[0])
    source_step = cached['step'] if cached is not None else 1
    step = max(1, int(math.ceil(max(rgb.shape[:2]) / 512)))
    stride = source_step * step
    rgb = rgb[::step, ::step, :3]
    if not np.isfinite(rgb).all():
        evidence['reason'] = 'invalid_rgb'
        return None, evidence
    if rgb.max() > 1.5:
        rgb = rgb / 255.
    h, w = rgb.shape[:2]
    pixel_width = source_width / stride
    def columns(u):
        return np.clip(np.rint((u * source_width - .5) / stride).astype(int), 0, w - 1)
    evidence.update(reason='insufficient_planes', image_size=[w, h])
    clusters = fit.get('normal_clusters', [])
    pairs = [(a, b) for i, a in enumerate(clusters) for b in clusters[i + 1:]
             if min(a['fraction'], b['fraction']) >= .16
             and a['fraction'] + b['fraction'] >= .72
             and abs(np.dot(a['normal'], b['normal'])) < .2
             and max(abs(a['normal'][1]), abs(b['normal'][1])) < .65]
    if not pairs:
        return None, evidence
    pair = max(pairs, key=lambda p: p[0]['fraction'] + p[1]['fraction'])
    points, normals, uv = body_depth._sample(analysis, payload)
    n = np.asarray([item['normal'] for item in pair])
    similarity = normals @ n.T
    labels = similarity.argmax(axis=1)
    groups = [(labels == i) & (similarity[:, i] > math.cos(math.radians(12))) for i in range(2)]
    if min(np.count_nonzero(g) for g in groups) < 80:
        return None, evidence
    offsets = np.array([np.median(points[g] @ normal) for g, normal in zip(groups, n)])
    residual = [np.quantile(abs(points[g] @ normal - d), .9) for g, normal, d in zip(groups, n, offsets)]
    extent = np.linalg.norm(np.quantile(points, .95, axis=0) - np.quantile(points, .05, axis=0))
    if max(residual) > extent * .025:
        evidence['reason'] = 'nonplanar_depth'
        return None, evidence
    # Sort plane labels left-to-right; only rows showing both faces contribute.
    left, right = sorted(range(2), key=lambda i: float(np.median(uv[groups[i], 0])))
    samples = []
    for y in np.unique(uv[:, 1]):
        row = uv[:, 1] == y
        a = uv[row & groups[left], 0]; b = uv[row & groups[right], 0]
        if min(len(a), len(b)) >= 3:
            lo, hi = np.quantile(a, .95), np.quantile(b, .05)
            if 0 < hi - lo < .12:
                samples.append((y, (lo + hi) * .5, hi - lo))
    if len(samples) < 16:
        evidence['reason'] = 'insufficient_face_rows'
        return None, evidence
    samples = np.asarray(samples)
    bounds = np.asarray(analysis['bounds_uv'])
    span = bounds[1] - bounds[0]
    if np.ptp(samples[:, 0]) < span[1] * .6:
        evidence['reason'] = 'insufficient_face_coverage'
        return None, evidence
    coefficient, row_error = _robust_line(samples[:, 0], samples[:, 1])
    if row_error > span[0] * .035:
        evidence['reason'] = 'inconsistent_face_labels'
        return None, evidence
    rows = np.linspace(max(samples[:, 0].min(), bounds[0, 1] + span[1] * .1),
                       min(samples[:, 0].max(), bounds[1, 1] - span[1] * .1), 128)
    middle = float(rows.mean())
    target = np.polyval(coefficient, rows)
    radius = max(3. / pixel_width, min(span[0] * .08, np.median(samples[:, 2]) * .65))
    # Project the independent intersection of the two fitted depth planes.
    origin = n.T @ np.linalg.solve(n @ n.T, offsets)
    direction = np.cross(n[0], n[1]); direction /= np.linalg.norm(direction)
    distance = np.quantile((points - origin) @ direction, (.02, .98))
    line = origin + distance[:, None] * direction
    if np.any(line[:, 2] >= -1e-5):
        evidence['reason'] = 'invalid_plane_intersection'
        return None, evidence
    crop = np.asarray(payload.get('crop_uv', (0., 0., 1., 1.)))
    line = project_points(line, payload['intrinsics']) * crop[2:] + crop[:2]
    if abs(line[1, 1] - line[0, 1]) < span[1] * .4:
        evidence['reason'] = 'invalid_plane_intersection'
        return None, evidence
    plane_u = line[0, 0] + (rows - line[0, 1]) * np.diff(line[:, 0])[0] / np.diff(line[:, 1])[0]
    if np.max(abs(plane_u - target)) > span[0] * .1:
        evidence['reason'] = 'depth_seam_disagreement'
        return None, evidence
    mask = np.asarray(analysis['mask'], bool)
    my = np.minimum((rows * mask.shape[0]).astype(int), mask.shape[0] - 1)
    ml = np.argmax(mask[my], axis=1) / mask.shape[1]
    mr = (mask.shape[1] - np.argmax(mask[my, ::-1], axis=1)) / mask.shape[1]
    if np.any(target - radius <= ml + (mr - ml) * .08) or np.any(target + radius >= mr - (mr - ml) * .08):
        evidence['reason'] = 'seam_outside_visible_interior'
        return None, evidence
    # Central RGB differences at fixed image scale. Normalize each row by its
    # surrounding texture; a strong decoration on a few rows cannot win alone.
    padded = np.pad(rgb, ((0, 0), (1, 1), (0, 0)), mode='edge')
    gradient = np.linalg.norm(padded[:, 2:] - padded[:, :-2], axis=2)
    iy = np.clip(np.rint((rows * source_height - .5) / stride).astype(int), 0, h - 1)
    band = target[:, None] + np.linspace(-radius, radius, 33)
    band_x = columns(band)
    background = np.maximum(np.quantile(gradient[iy[:, None], band_x], .75, axis=1), .025)
    shifts = np.linspace(-radius, radius, 41)
    slopes = np.linspace(-radius, radius, 25) / max(np.ptp(rows), 1e-8)
    lines = target[None, :] + shifts[:, None, None] + slopes[None, :, None] * (rows - middle)
    lines = lines.reshape(-1, len(rows))
    ix = columns(lines)
    magnitude = gradient[iy[None, :], ix]
    normalized = magnitude / background
    scores = np.minimum(normalized, 2.).mean(axis=1)
    eligible = ((np.max(abs(lines - target), axis=1) <= radius)
                & (np.max(abs(lines - plane_u), axis=1) <= span[0] * .05))
    if not eligible.any():
        evidence['reason'] = 'rgb_depth_disagreement'
        return None, evidence
    scores[~eligible] = -1.
    best = int(scores.argmax()); supported = normalized[best] >= .9
    evidence.update(rgb_score=float(scores[best]), rgb_support=float(supported.mean()),
                    depth_plane_support=float(sum(item['fraction'] for item in pair)))
    if scores[best] < .85 or supported.mean() < .45 or min(x.mean() for x in np.array_split(supported, 4)) < .25:
        evidence['reason'] = 'weak_rgb_edge'
        return None, evidence
    distinct = np.mean(abs(lines - lines[best]), axis=1) > max(2.5 / pixel_width, radius * .3)
    if distinct.any() and np.max(scores[distinct]) >= scores[best] * .98:
        evidence['reason'] = 'ambiguous_rgb_edges'
        return None, evidence
    # Center the local gradient peak instead of snapping the fitted line to one
    # side of its two-pixel plateau. In particular an exact box must not move a
    # correct camera corner merely because a raster edge occupies two pixels.
    neighbors = np.clip(ix[best, :, None] + np.arange(-2, 3), 0, w - 1)
    values = gradient[iy[:, None], neighbors]
    weights = np.maximum(values - values.max(axis=1)[:, None] * .25, 0.)
    position = ((neighbors * stride + .5) / source_width * weights).sum(axis=1) / np.maximum(weights.sum(axis=1), 1e-12)
    sample_rows = (iy * stride + .5) / source_height
    coefficients, localization_error = _robust_line(sample_rows[supported], position[supported])
    if localization_error > 1.5 / pixel_width:
        evidence['reason'] = 'inconsistent_rgb_edge'
        return None, evidence
    chosen = np.polyval(coefficients, rows)
    recorded = np.linspace(0, len(rows) - 1, 9).astype(int)
    evidence.update(rows=rows[recorded].tolist(), rgb_line=chosen[recorded].tolist(),
                    plane_line=plane_u[recorded].tolist(), face_line=target[recorded].tolist())
    if np.max(abs(chosen - plane_u)) > span[0] * .05:
        evidence['reason'] = 'rgb_depth_disagreement'
        return None, evidence
    evidence['reason'] = 'supported'
    return dict(rows=rows, target=chosen, pixel_width=pixel_width), evidence


def _corner_error(uv, edge, corner):
    a, b = uv[list(edge)]
    if abs(b[1] - a[1]) < 1e-8 or min(a[1], b[1]) > corner['rows'][0] or max(a[1], b[1]) < corner['rows'][-1]:
        return float('inf')
    x = a[0] + (corner['rows'] - a[1]) * (b[0] - a[0]) / (b[1] - a[1])
    return float(np.mean(abs(x - corner['target'])))


def _fit_camera(result, rotation, center, analysis, payload, extra_result=None, corner=None, evidence=None):
    vertices = result['vertices']
    kind = result['stats']['kind']
    # Long rotational meshes need only a bounded silhouette proxy while fitting.
    objective = _SilhouetteObjective(analysis, result['faces'])
    k = validate_intrinsics(payload['intrinsics'])
    crop = np.asarray(payload.get('crop_uv', (0., 0., 1., 1.)), float)
    height = float(np.ptp(vertices[:, 1])) * .5
    penalty_edge = None
    def evaluate(p, source=None):
        source = vertices if source is None else source
        factors = np.exp((p[0], 0., p[0] if kind in body.ROUND_KINDS else p[1]))
        r = _rotation(p[2:5]) @ rotation
        c = center + p[5:8] * height
        points = source * factors
        if kind == 'SQUARE' and len(p) > 8:
            fraction = (source[:, 1] - vertices[:, 1].min()) / max(2 * height, 1e-12)
            points[:, (0, 2)] *= (1 + (math.exp(p[8]) - 1) * fraction)[:, None]
        if kind == 'HOUSE' and len(p) > 8:
            low, high = vertices[:, 1].min(), vertices[:, 1].max()
            eave = (vertices[:, 1] > low + height * .001) & (vertices[:, 1] < high - height * .001)
            points[eave, 1] += p[8] * height
            if np.any(points[eave, 1] >= high - height * .03) or np.any(points[eave, 1] <= low + height * .1):
                return -1., None
            if len(p) > 9:
                ridge = vertices[:, 1] >= high - height * .001
                points[ridge, 0] *= math.exp(p[9])
        transformed = points @ r.T + c
        if np.any(transformed[:, 2] >= -1e-5):
            return -1., None
        uv = project_points(transformed, k) * crop[2:] + crop[:2]
        score = objective(uv)
        if penalty_edge is not None:
            score -= 2. * _corner_error(uv, penalty_edge, corner)
        return score, (points, r, c, uv)
    extras = 2 if kind == 'HOUSE' and result['stats'].get('roof') == 'HIP' else (1 if kind == 'SQUARE' or kind == 'HOUSE' and result['stats'].get('roof') != 'FLAT' else 0)
    p = np.zeros(8 + extras)
    steps = np.array((.05, .05, .03, .03, .03, .02, .02, .03))
    if extras:
        steps = np.concatenate((steps, np.full(extras, .05)))
    if kind in body.ROUND_KINDS:
        steps[1] = 0.
    # Rotationally symmetric spheres do not have an observable fitted rotation.
    if kind == 'SPHERE':
        steps[2:5] = 0.
    best, state = evaluate(p)
    evaluations = 1
    for _ in range(65):
        improved = False
        for index in np.flatnonzero(steps):
            for sign in (-1., 1.):
                candidate = p.copy(); candidate[index] += steps[index] * sign
                if np.any(abs(candidate[:2]) > .6) or np.linalg.norm(candidate[2:5]) > .4 or np.any(abs(candidate[5:8]) > .5) or np.any(abs(candidate[8:]) > .6):
                    continue
                score, attempt = evaluate(candidate); evaluations += 1
                if score > best + 1e-6:
                    p, best, state = candidate, score, attempt; improved = True
        if not improved:
            steps *= .5
        if steps.max() < .0002:
            break
    if state is None:
        raise ValueError('无法建立可靠的相机投影')
    if corner is not None and kind == 'SQUARE' and len(vertices) == 10:
        original_p, original_state = p.copy(), state
        camera = state[0] @ state[1].T + state[2]
        # The frontmost of four vertical edges joins the two visible wall faces.
        front = int(np.argmax((camera[:4, 2] + camera[4:8, 2]) * .5))
        penalty_edge = (front, front + 4)
        before = _corner_error(state[3], penalty_edge, corner)
        baseline_iou = _projection_guard(state[3], result['faces'], analysis['mask'])
        if math.isfinite(before) and baseline_iou >= MIN_IOU:
            best, state = evaluate(p)
            steps = np.full(len(p), .015)
            for _ in range(45):
                improved = False
                for index in range(len(p)):
                    for sign in (-1., 1.):
                        candidate = p.copy(); candidate[index] += steps[index] * sign
                        if np.any(abs(candidate[:2]) > .6) or np.linalg.norm(candidate[2:5]) > .4 or np.any(abs(candidate[5:8]) > .5) or np.any(abs(candidate[8:]) > .6):
                            continue
                        score, attempt = evaluate(candidate); evaluations += 1
                        if score > best + 1e-6:
                            p, best, state = candidate, score, attempt; improved = True
                if not improved:
                    steps *= .5
                if steps.max() < .0002:
                    break
            after = _corner_error(state[3], penalty_edge, corner)
            candidate_iou = _projection_guard(state[3], result['faces'], analysis['mask'])
            accepted = (candidate_iou >= MIN_IOU and after < before * .7
                        and before - after >= .35 / corner['pixel_width'])
            if evidence is not None:
                evidence.update(applied=bool(accepted), reason='applied' if accepted else 'no_clear_improvement',
                                edge=list(penalty_edge), before_error_px=before * analysis['image_size'][0],
                                candidate_error_px=after * analysis['image_size'][0],
                                baseline_iou=baseline_iou, candidate_iou=candidate_iou)
            if not accepted:
                p, state = original_p, original_state
        elif evidence is not None:
            evidence['reason'] = 'baseline_projection_rejected'
    if extra_result is not None:
        _, edited = evaluate(p, extra_result['vertices'])
        if edited is None:
            raise ValueError('开口网格超出可靠相机投影')
        extra_result['vertices'] = edited[0]
    return state, evaluations


def _orthographic(analysis, kind, width, height, parameters):
    if kind == 'SPHERE':
        rows = max(9, min(65, int(math.ceil(1 / float(parameters.get('edge_length', .025)))) + 1))
        angle = np.linspace(0., math.pi, rows)
        ys = -float(analysis['half_height']) * np.cos(angle)
        radii = float(analysis['ellipse_radius']) * np.sin(angle); radii[[0, -1]] = 0.
    else:
        ys, radii, _ = _profile(analysis, kind)
    params = dict(parameters, rotation=0.)
    if kind == 'HOUSE':
        params['roof'] = analysis.get('roof_hint', 'GABLE') if params.get('roof', 'AUTO') == 'AUTO' else params['roof']
        params['roof_height'] = float(analysis.get('roof_height', .25)) + float(params.get('roof_height', .25)) - .25
    result = _mesh(ys, radii, kind, params)
    points = result['vertices']
    image_w, image_h = analysis['image_size']
    sx, sy = max(image_w, image_h) / image_w * width, max(image_w, image_h) / image_h * height
    rz = _rotation((0., 0., float(analysis['axis_angle'])))
    points = (points @ rz.T) * (sx, sy, math.sqrt(sx * sy))
    offset = np.array(((analysis['center_uv'][0] - .5) * width, (analysis['center_uv'][1] - .5) * height, 0.))
    result['vertices'] = points + offset
    return result, offset


def _project(result, fit, payload, width, height):
    v = result['vertices']
    if fit.get('camera_transform') is not None:
        matrix = np.asarray(fit['camera_transform'])
        crop = np.asarray(payload.get('crop_uv', (0., 0., 1., 1.)))
        return project_points(v @ matrix[:3, :3].T + matrix[:3, 3], payload['intrinsics']) * crop[2:] + crop[:2]
    return np.column_stack((v[:, 0] / width + .5, v[:, 1] / height + .5))


def _projection_guard(uv, faces, source_mask):
    """The same 512-pixel union guard, bounded independently of dense edge count."""
    if not np.isfinite(uv).all():
        return 0.
    mask = area_downsample(np.asarray(source_mask, float), 512) > .5
    h, w = mask.shape
    edges = np.asarray(sorted({tuple(sorted((f[i], f[(i + 1) % len(f)]))) for f in faces for i in range(len(f))}))
    rows = (np.arange(h) + .5) / h
    left, right = np.full(h, np.inf), np.full(h, -np.inf)
    for start in range(0, len(edges), 512):
        batch = edges[start:start + 512]
        a, b = uv[batch[:, 0]], uv[batch[:, 1]]
        active = (a[None, :, 1] > rows[:, None]) != (b[None, :, 1] > rows[:, None])
        dy = b[:, 1] - a[:, 1]
        x = a[:, 0] + (rows[:, None] - a[:, 1]) * ((b[:, 0] - a[:, 0]) / np.where(abs(dy) > 1e-15, dy, 1.))[None, :]
        left = np.minimum(left, np.min(np.where(active, x, np.inf), axis=1))
        right = np.maximum(right, np.max(np.where(active, x, -np.inf), axis=1))
    present = np.isfinite(left) & np.isfinite(right)
    lo = np.ceil(np.where(present, left, 0.) * w - .5).astype(int)
    hi = np.ceil(np.where(present, right, 0.) * w - .5).astype(int)
    columns = np.arange(w)[None, :]
    raster = present[:, None] & (columns >= np.maximum(lo, 0)[:, None]) & (columns < np.minimum(hi, w)[:, None])
    union = np.count_nonzero(mask | raster)
    return float(np.count_nonzero(mask & raster) / union) if union else 0.


def _detail_mesh(result, parameters):
    """Conforming midpoint subdivision; protected edges never become movable."""
    vertices = [p.copy() for p in result['vertices']]
    regions, surfaces, smooth, triangles = [], [], [], []
    protected_edges = set()
    protected = np.zeros(len(vertices), bool)
    kind = result['stats']['kind']
    height = float(np.ptp(result['vertices'][:, 1]))
    for face, region, tag, shade in zip(result['faces'], result['face_regions'], result['surface'], result['face_smooth']):
        for index in range(len(face)):
            a, b = face[index], face[(index + 1) % len(face)]
            structural = (kind in {'SQUARE', 'HOUSE', 'PRISM'} or region not in {'wall', 'inner', 'outer'} or
                          (kind in body.ROUND_KINDS and abs(vertices[a][1] - vertices[b][1]) < height * 1e-8))
            if structural:
                protected_edges.add(tuple(sorted((a, b)))); protected[a] = protected[b] = True
        for index in range(1, len(face) - 1):
            triangles.append((face[0], face[index], face[index + 1]))
            regions.append(region); surfaces.append(tag); smooth.append(shade)
    protected = list(protected)
    budget = int(parameters.get('max_vertices', MAX_VERTICES))
    for _ in range(3):
        edges = {tuple(sorted((a, b))) for f in triangles for a, b in zip(f, (f[1], f[2], f[0]))}
        longest = max(np.linalg.norm(vertices[a] - vertices[b]) for a, b in edges)
        if longest <= height * float(parameters.get('edge_length', .025)) * 1.5 or len(vertices) + len(edges) > budget:
            break
        midpoints = {}
        next_protected = set()
        for a, b in sorted(edges):
            index = len(vertices); midpoints[a, b] = index
            vertices.append((vertices[a] + vertices[b]) * .5)
            boundary = (a, b) in protected_edges
            protected.append(boundary)
            if boundary:
                next_protected.add(tuple(sorted((a, index)))); next_protected.add(tuple(sorted((index, b))))
        next_faces = []
        for a, b, c in triangles:
            ab, bc, ca = (midpoints[tuple(sorted(edge))] for edge in ((a, b), (b, c), (c, a)))
            next_faces.extend(((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)))
        triangles, protected_edges = next_faces, next_protected
        regions = [region for region in regions for _ in range(4)]
        surfaces = [tag for tag in surfaces for _ in range(4)]
        smooth = [shade for shade in smooth for _ in range(4)]
    updated = dict(result)
    updated.update(vertices=np.asarray(vertices), faces=triangles, surface=np.asarray(surfaces, np.int32),
                   face_regions=regions, face_smooth=np.asarray(smooth, bool), structure_boundary=np.asarray(protected, bool))
    updated['stats'] = dict(result['stats'], vertices=len(vertices), faces=len(triangles))
    return updated


def _apply_detail(result, analysis, payload, fit, width, height, parameters):
    strength = float(parameters.get('depth_detail', .5))
    if not math.isfinite(strength) or not 0 <= strength <= 1:
        raise ValueError('深度细节必须在 0–1 范围内')
    if strength == 0 or payload is None or parameters.get('depth_assist', 'AUTO') == 'OFF' or fit.get('confidence', 0.) < .7:
        return result
    dense = _detail_mesh(result, parameters)
    original = dense['vertices']
    uv = _project(dense, fit, payload, width, height)
    crop = np.asarray(payload.get('crop_uv', (0., 0., 1., 1.)))
    measured, inside = body_depth._sample_image(np.asarray(payload['raw_z'], float), uv, crop)
    valid, _ = body_depth._sample_image(np.asarray(payload['valid'], bool), uv, crop)
    normals = body_depth._vertex_normals(original, dense['faces'])
    matrix = np.asarray(fit.get('camera_transform', np.eye(4)), float)
    if fit.get('camera_transform') is not None:
        camera = original @ matrix[:3, :3].T + matrix[:3, 3]
        camera_normals = normals @ np.linalg.inv(matrix[:3, :3])
        camera_normals /= np.maximum(np.linalg.norm(camera_normals, axis=1)[:, None], 1e-12)
        view = -camera; view /= np.maximum(np.linalg.norm(view, axis=1)[:, None], 1e-12)
        frontal = np.einsum('ij,ij->i', camera_normals, view)
        z_slope = normals @ matrix[2, :3]
        residual = (-measured - camera[:, 2]) / np.where(abs(z_slope) > 1e-8, z_slope, 1.)
    else:
        frontal = normals[:, 2]
        candidates = inside & valid & (frontal > .6) & ~dense['structure_boundary']
        if candidates.sum() < 16:
            return result
        scale, offset = np.linalg.lstsq(np.column_stack((original[candidates, 2], np.ones(candidates.sum()))),
                                        -measured[candidates], rcond=None)[0]
        if scale <= 1e-8:
            return result
        z_slope = normals[:, 2] * scale
        residual = (-measured - (original[:, 2] * scale + offset)) / np.where(abs(z_slope) > 1e-8, z_slope, 1.)
    allowed = np.zeros(len(original), bool)
    for face, region in zip(dense['faces'], dense['face_regions']):
        if region in {'wall', 'outer', 'roof'}:
            allowed[list(face)] = True
    allowed &= (inside & valid & np.isfinite(measured) & np.isfinite(residual) & (measured > 0) &
                (frontal > .25) & (abs(z_slope) > 1e-8) & ~dense['structure_boundary'])
    bound = max(np.ptp(original[:, 0]), np.ptp(original[:, 1])) * .03
    if parameters.get('open_top', False):
        bound = min(bound, max(np.ptp(original[:, 0]), np.ptp(original[:, 1])) *
                    float(parameters.get('wall_thickness', .03)) * .4)
    delta = np.where(allowed, np.clip(residual, -bound, bound) * strength * np.clip((frontal - .2) / .6, 0., 1.) ** 2, 0.)
    triangles = np.asarray(dense['faces'])
    p = original[triangles]
    before = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    for _ in range(6):
        candidate = original + normals * delta[:, None]
        p = candidate[triangles]
        after = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
        if np.all(np.einsum('ij,ij->i', before, after) > 1e-18):
            dense['vertices'] = candidate
            projected = _project(dense, fit, payload, width, height)
            # Explicit user shape edits compare against the requested base, not
            # the original silhouette which they intentionally changed.
            if fit.get('user_shape_adjusted') or _projection_guard(projected, dense['faces'], analysis['mask']) >= MIN_IOU:
                dense['uv'] = np.clip(projected, 0., 1.)
                fit['detail_applied'] = bool(np.any(abs(delta) > 1e-12))
                fit['max_displacement'] = float(np.max(abs(delta)))
                return dense
        delta *= .5
    fit['warnings'].append('细节可能改变结构或投影，已保留规则主体')
    return result


def build_corrected_body(analysis, payload, *, width, height, parameters, rgb=None):
    """Return (mesh, fit, analysis); mesh=None asks the host for legacy fallback."""
    started = time.perf_counter()
    fit = dict(correction_requested=bool(parameters.get('model_correction', False)), correction_applied=False,
               applied=False, pose_applied=False, detail_applied=False, confidence=0., warnings=[])
    if not fit['correction_requested']:
        fit['correction_reason'] = 'disabled'
        return None, fit, analysis
    if analysis.get('requires_local_geometry'):
        reason = analysis.get('reason') or '模型修正不能填平轮廓中的孔洞、空隙或分离部分'
        fit.update(correction_reason=reason, requires_local_geometry=True)
        fit['warnings'].append(reason)
        return None, fit, analysis
    for value in (width, height):
        if not math.isfinite(value) or value <= 0:
            raise ValueError('参考图尺寸无效')
    taper = float(parameters.get('taper_ratio', 1.))
    if not math.isfinite(taper) or not .05 <= taper <= 20.:
        raise ValueError('顶底比例倍率超出范围')
    applied = dict(analysis)
    kind = analysis['resolved_kind']
    try:
        use_depth = payload is not None and parameters.get('depth_assist', 'AUTO') == 'AUTO'
        if use_depth:
            measured = body_depth.fit_body_depth(analysis, payload)
            fit.update(measured)
            fit['warnings'] = list(measured.get('warnings', []))
            if analysis.get('requested_kind', kind) == 'AUTO' and measured['confidence'] >= .7:
                kind = measured['kind']; applied['resolved_kind'] = kind
        if kind not in KINDS:
            raise ValueError('体块线索不足，保留原图匹配')
        if kind == 'HOUSE' and analysis['scores'].get('profile_fill', 1.) < .9:
            raise ValueError('屋顶存在复杂遮挡或多层轮廓，基础屋顶不能可靠表达')
        k = payload.get('intrinsics') if use_depth else None
        if kind == 'PRISM' and k is not None:
            k = None
            fit['warnings'].append('多棱柱按选定边数修正，不推测不可见截面或透视')
        if k is not None and fit['confidence'] < .7 and kind in body.ROUND_KINDS | {'SPHERE'}:
            # An explicitly selected rotational body can still be supported by
            # its alpha silhouette. Never promote a rejected depth fit or use
            # its camera to texture this orthographic structural result.
            if analysis.get('requested_kind', kind) != 'AUTO':
                k = None
                fit['depth_rejected'] = True
                fit['warnings'].append('深度拟合不稳定：仅按轮廓修正规则主体，不使用透视与深度细节')
        if k is not None:
            if fit['confidence'] < .7:
                raise ValueError('深度拟合不稳定，保留原图匹配')
            # User edits are applied only after automatic fitting passes its gate.
            neutral = dict(parameters, depth_ratio=1., taper_ratio=1., rotation=0., depth_detail=0., open_top=False)
            result, rotation, center = _depth_seed(applied, payload, fit, kind, neutral)
            opened = (_depth_seed(applied, payload, fit, kind, dict(neutral, open_top=True))[0]
                      if parameters.get('open_top', False) else None)
            corner = None
            if kind == 'SQUARE' and len(result['vertices']) == 10:
                try:
                    corner, evidence = _square_corner_support(applied, payload, fit, rgb)
                except (ValueError, TypeError, KeyError, IndexError, np.linalg.LinAlgError):
                    # Optional image evidence must never invalidate an otherwise
                    # accepted camera fit or force a legacy geometry fallback.
                    evidence = dict(applied=False, reason='invalid_corner_evidence')
                fit['corner_refinement'] = evidence
            (points, rotation, center, projected), count = _fit_camera(result, rotation, center, applied, payload, opened,
                corner=corner, evidence=fit.get('corner_refinement'))
            display_height = (analysis['bounds_uv'][1][1] - analysis['bounds_uv'][0][1]) * height
            display_scale = display_height / max(np.ptp(points[:, 1]), 1e-8)
            offset = np.array(((analysis['center_uv'][0] - .5) * width, (analysis['center_uv'][1] - .5) * height, 0.))
            result['vertices'] = points * display_scale + offset
            if opened is not None:
                opened['vertices'] = opened['vertices'] * display_scale + offset
            transform = np.eye(4); transform[:3, :3] = rotation / display_scale
            transform[:3, 3] = center - transform[:3, :3] @ offset
            fit.update(camera_transform=transform.tolist(), projection_space='camera_intrinsics',
                       camera_transform_kind='similarity', fit_evaluations=count)
        else:
            result, offset = _orthographic(applied, kind, width, height,
                                          dict(parameters, depth_ratio=1., rotation=0., open_top=False))
            opened = (_orthographic(applied, kind, width, height,
                                   dict(parameters, depth_ratio=1., rotation=0.))[0]
                      if parameters.get('open_top', False) else None)
            projected = _project(result, fit, payload, width, height)
            fit.update(projection_space='reference_orthographic', camera_transform_kind='orthographic',
                       confidence=fit.get('confidence', 0.))
            fit['warnings'].append('无可靠内参：仅修正规则结构，不估计真实透视比例')
        score = _projection_guard(projected, result['faces'], analysis['mask'])
        fit['pose_projection_iou'] = score
        if score < MIN_IOU:
            raise ValueError('修正主体与轮廓不匹配，保留原图匹配')
        # Opening is a deliberate geometry edit. Fit the closed source first,
        # then map its cavity with exactly the accepted camera/orthographic fit.
        if opened is not None:
            result = opened
        v = result['vertices'] - offset
        lo, hi = v[:, 1].min(), v[:, 1].max()
        if kind in body.ROUND_KINDS | {'SQUARE', 'PRISM'}:
            fraction = (v[:, 1] - lo) / max(hi - lo, 1e-12)
            v[:, (0, 2)] *= (1 + (taper - 1) * fraction)[:, None]
        depth_ratio = float(parameters.get('depth_ratio', 1.))
        v[:, 2] *= depth_ratio
        v = v @ _rotation((0., float(parameters.get('rotation', 0.)), 0.)).T
        result['vertices'] = v + offset
        result['uv'] = np.clip(_project(result, fit, payload, width, height), 0., 1.)
        result['structure_boundary'] = np.ones(len(v), bool)
        fit.update(correction_applied=True, correction_reason='applied', applied=True,
                   pose_applied=k is not None, projection_iou=score,
                   user_shape_adjusted=bool(opened is not None or taper != 1. or depth_ratio != 1. or parameters.get('rotation', 0.) != 0.))
        result = _apply_detail(result, applied, payload, fit, width, height, parameters)
        result['warnings'] = list(fit['warnings'])
        result['stats']['seconds'] = time.perf_counter() - started
        return result, fit, applied
    except (ValueError, TimeoutError, np.linalg.LinAlgError) as exc:
        fit['warnings'].append(str(exc))
        fit.update(correction_applied=False, correction_reason=str(exc), applied=False, pose_applied=False, detail_applied=False)
        fit.pop('camera_transform', None)
        fit['elapsed_seconds'] = time.perf_counter() - started
        return None, fit, analysis
