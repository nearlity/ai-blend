"""Build coarse rock geometry only where multiple dark exposures support surface relief."""
from contextlib import contextmanager
from contextvars import ContextVar

import cv2
import numpy as np
from scipy.spatial import Delaunay, QhullError

try:
    from .blockout_spec import primitive
except ImportError:
    from blockout_spec import primitive


_detail_enabled = ContextVar('octap_rock_detail_enabled', default=True)


@contextmanager
def coarse_only():
    token = _detail_enabled.set(False)
    try:
        yield
    finally:
        _detail_enabled.reset(token)


def used(reports):
    for report in reports:
        structure = report.get('structures', {})
        if any(section.get('surface_method') == 'registered_depth_surfaces'
               for section in [structure, *structure.get('segments', [])]):
            return True
    return False


def _grey(image):
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def _transform(source, target, source_mask, target_mask):
    """Use reciprocal, spatially distributed background matches to register exposures."""
    lift = np.rint(255 * (np.arange(256) / 255) ** 0.47).astype('uint8')
    (a, b) = (cv2.LUT(source, lift), cv2.LUT(target, lift))
    natural = (source_mask & (source > 3) & (source < 87)).astype('uint8')
    points = cv2.goodFeaturesToTrack(a, 500, 0.005, 2, mask=natural)
    if points is None or len(points) < 12:
        return None
    (dest, ok, _) = cv2.calcOpticalFlowPyrLK(a, b, points, None, winSize=(19, 19), maxLevel=3)
    if dest is None:
        return None
    (back, rev, _) = cv2.calcOpticalFlowPyrLK(b, a, dest, None, winSize=(19, 19), maxLevel=3)
    if back is None:
        return None
    ix = np.rint(dest[:, 0, 0]).astype(int).clip(0, b.shape[1] - 1)
    iy = np.rint(dest[:, 0, 1]).astype(int).clip(0, b.shape[0] - 1)
    keep = (ok.ravel() > 0) & (rev.ravel() > 0) & (np.linalg.norm(back - points, axis=2).ravel() < 1.6) & target_mask[iy, ix]
    if np.count_nonzero(keep) < 10:
        return None
    (matrix, inliers) = cv2.estimateAffinePartial2D(points[keep], dest[keep], method=cv2.RANSAC, ransacReprojThreshold=2.2)
    if matrix is None:
        return None
    hits = dest[keep, 0][inliers.ravel() > 0]
    if len(hits) < 10 or len(hits) < 0.37 * keep.sum() or (not 0.72 < np.linalg.norm(matrix[0, :2]) < 1.38):
        return None
    (height, width) = source.shape
    if np.ptp(hits[:, 0]) < 0.15 * width or np.ptp(hits[:, 1]) < 0.14 * height:
        return None
    return matrix


def _straight_colored_walls(image, visible):
    """Long parallel jambs under a common colored light do not establish rock relief."""
    gray = _grey(image)
    (height, width) = gray.shape
    inside = cv2.erode(visible.astype('uint8'), np.ones((5, 5), 'uint8')) != 0
    midtones = inside & (gray > 7) & (gray < 70)
    if np.count_nonzero(midtones) < 0.025 * gray.size:
        return False
    (hue, saturation, _) = cv2.split(cv2.cvtColor(image, cv2.COLOR_BGR2HSV))
    hue = hue[midtones].astype(float) * np.pi / 90.0
    saturation = saturation[midtones] / 255.0
    if abs(np.mean(saturation * np.exp(1j * hue))) < 0.5:
        return False
    lift = np.rint(255 * (np.arange(256) / 255) ** 0.47).astype('uint8')
    segments = cv2.createLineSegmentDetector().detect(cv2.LUT(gray, lift))[0]
    if segments is None:
        return False
    parallel = set()
    for (x0, y0, x1, y1) in segments[:, 0]:
        length = np.hypot(x1 - x0, y1 - y0)
        if length < 0.19 * height or abs(x1 - x0) > 0.23 * length:
            continue
        xx = np.linspace(x0, x1, 16).astype(int).clip(0, width - 1)
        yy = np.linspace(y0, y1, 16).astype(int).clip(0, height - 1)
        if inside[yy, xx].mean() >= 0.72:
            parallel.add(round((x0 + x1) / (0.1 * width)))
    return len(parallel) >= 3


def _surface_votes(samples, anchor, masks):
    (t, image, depth, known) = samples[anchor]
    gray = _grey(image)
    visible = masks.get(t, known)
    (h, w) = gray.shape
    direct = visible & (gray < 88)
    luma = [np.where(direct, gray, np.nan)]
    depth_layers = [np.where(known & direct, depth, np.nan)]
    times = [int(t)]
    depth_frames = [int(t)]
    for (j, (f, im, z, measured)) in enumerate(samples):
        if j == anchor:
            continue
        other = _grey(im)
        usable = masks.get(f, measured) & (other < 88)
        matrix = _transform(other, gray, usable, direct)
        if matrix is None:
            continue
        def warp(tile,mode):
            return cv2.warpAffine(tile, matrix, (w, h), flags=mode)
        transformed = warp(other, cv2.INTER_LINEAR)
        valid = direct & (warp(usable.astype('uint8'), cv2.INTER_NEAREST) != 0)
        interior = cv2.erode(valid.astype('uint8'), np.ones((5, 5), 'uint8')) > 0
        measurable = interior & (gray > 5) & (gray < 75)
        if measurable.sum() < 0.03 * h * w:
            continue
        ref_values = gray[measurable].astype('f4')
        other_values = transformed[measurable].astype('f4')
        if min(ref_values.std(), other_values.std()) < 2 or np.corrcoef(ref_values, other_values)[0, 1] < 0.4:
            continue
        fixed = valid & (np.abs(transformed.astype('f') - gray) <= np.maximum(4.0, 0.32 * gray))
        detail = fixed & (gray > 5)
        if detail.mean() < 0.032 or np.count_nonzero(detail) < 0.28 * np.count_nonzero(valid & (gray > 5)):
            continue
        luma.append(np.where(fixed, transformed, np.nan))
        if z is not None:
            good = fixed & (warp(measured.astype('uint8'), cv2.INTER_NEAREST) != 0)
            depth_frames.append(int(f))
            depth_layers.append(np.where(good, warp(z, cv2.INTER_LINEAR), np.nan))
        times.append(int(f))
    if len(depth_frames) < 2:
        return None
    def middle(layers):
        values = np.asarray(layers, dtype='f4')
        hits = np.isfinite(values).sum(0)
        values.sort(axis=0)
        center = np.take_along_axis(values, ((hits - 1).clip(0) // 2)[None], axis=0)[0]
        return (np.nan_to_num(center), hits)
    (value, lp) = middle(luma)
    (z, zp) = middle(depth_layers)
    stable = (lp >= 2) & direct
    # A point seen in only one depth view needs two independent RGB neighbours.
    # One supporting RGB alone cannot establish it. Missing mask area remains a hole.
    mask = ((zp >= 2) | (zp == 1) & (lp >= 3)) & stable
    if mask.mean() < 0.095 or np.count_nonzero(mask & (value > 5)) < 0.038 * h * w:
        return None
    # A tilted wall or synthetic shading on a flat wall supplies no evidence
    # for an uneven solid. Compare the observed field with its robust plane.
    (ys, xs) = np.where(mask)
    take = np.linspace(0, len(xs) - 1, min(len(xs), 700)).astype(int)
    features = np.column_stack((xs[take] / w, ys[take] / h, np.ones(len(take))))
    measured = z[ys[take], xs[take]]
    coeff = np.linalg.lstsq(features, measured, rcond=None)[0]
    spread = float(np.percentile(measured, 94) - np.percentile(measured, 6))
    residual = float(np.percentile(np.abs(measured - features @ coeff), 75))
    if spread < 0.014 * np.median(measured) or residual < max(0.0018 * np.median(measured), 0.06 * spread):
        return None
    return (value, stable, z, mask, times, depth_frames, residual / spread)


def _island(field,known,depth,depth_ok):
    # Nested diffuse bands define independent large shoulders. CCOMP keeps
    # interior openings; points without repeated evidence stay transparent.
    (h, w) = field.shape
    blur = cv2.GaussianBlur(field.astype('f4'), (5, 5), 1.1)
    reliable = known & (blur > 3) & (blur < 80)
    if reliable.mean() < 0.045:
        return []
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    lum = blur[reliable]
    thresholds = np.unique(np.maximum([3.0, 7.0, 14.0, 23.0], np.percentile(lum, [8, 39, 69, 89])).round())
    parts = []
    for (level, threshold) in enumerate(thresholds):
        mask = (known & (blur >= threshold)).astype('uint8')
        mask = cv2.morphologyEx(cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel), cv2.MORPH_OPEN, kernel)
        (count, labels, stats, _) = cv2.connectedComponentsWithStats(mask)
        for label in sorted(range(1, count), key=lambda k: -stats[k, -1]):
            area = stats[label, -1]
            (x, y, ww, hh) = stats[label, :4]
            if area < max(40, 0.0038 * w * h):
                break
            if area > 0.73 * w * h or hh < 0.06 * h or ww < 0.032 * w:
                continue
            inside = labels == label
            observed = inside & depth_ok
            if observed.sum() < 0.25 * area or observed.sum() < 26:
                continue
            shade = float(np.median(blur[inside]))
            if any((np.count_nonzero(inside & prev) / min(area, prev.sum()) > 0.93 and (max(area, prev.sum()) / min(area, prev.sum()) < 1.45 or abs(shade - past) < 6) for (prev, past, _, _) in parts)):
                continue
            parts.append((inside, shade, level, area))
    return sorted(parts, key=lambda z: z[3] * (1 + 0.12 * z[2]), reverse=True)[:12]


def _triangles(region, confidence, depth, levels, project):
    (h, w) = region.shape
    (polygons, _) = cv2.findContours(region.astype('uint8'), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    border = []
    for path in sorted(polygons, key=cv2.contourArea, reverse=True):
        if cv2.contourArea(path) < 0.0017 * w * h:
            continue
        eps = max(1.2, 0.004 * w)
        while len(cv2.approxPolyDP(path, eps, True)) > 24:
            eps *= 1.35
        border.extend(cv2.approxPolyDP(path, eps, True)[:, 0].tolist())
    if not 3 <= len(border) <= 48:
        return None
    eroded = cv2.erode(region.astype('uint8'), np.ones((5, 5), 'uint8')) > 0
    (gx, gy) = np.meshgrid(np.arange(0, w, max(6, w // 29)), np.arange(0, h, max(6, w // 29)))
    (xx, yy) = (gx[eroded[gy, gx]], gy[eroded[gy, gx]])
    if not len(xx):
        return None
    step = max(1, int(np.ceil(len(xx) / max(8, 62 - len(border)))))
    pixel = np.unique(np.asarray(border + list(zip(xx[::step], yy[::step])), dtype=float), axis=0)
    if not 4 <= len(pixel) <= 64:
        return None
    try:tri=Delaunay(pixel).simplices
    except QhullError:return None
    pts = pixel[tri]
    inside = np.ones(len(tri), bool)
    for weights in [[0.33, 0.34, 0.33], [0.49, 0.49, 0.02], [0.02, 0.49, 0.49], [0.49, 0.02, 0.49], [0.25, 0.5, 0.25], [0.25, 0.25, 0.5]]:
        uv = np.rint(np.asarray(weights) @ pts).astype(int)
        inside &= region[uv[:, 1], uv[:, 0]]
    tri = tri[inside]
    if len(tri) < 2:
        return None
    valid = (region & confidence).astype('f4')
    support = cv2.GaussianBlur(valid, (0, 0), 2.6)
    mean = cv2.GaussianBlur(depth * valid, (0, 0), 2.6) / np.maximum(support, 1e-06)
    (ix, iy) = pixel.T.astype(int)
    raw = mean[iy, ix]
    raw = np.where(support[iy, ix] > 0.08, raw, np.median(depth[region & confidence]))
    z = levels(raw)
    return (pixel, tri, project(pixel, z), project(pixel, z * 1.027))


def fit(samples,cameras,matrices,far,masks=None,neighbors=None):
    if len(samples) < 2 or not _detail_enabled.get():
        return ([], {})
    masks = masks or {}
    dark = []
    for (i, (t, image, z, known)) in enumerate(samples):
        if z is None:
            continue
        gray = _grey(image)
        (h, w) = gray.shape
        center = gray[int(0.12 * h):int(0.87 * h), int(0.1 * w):int(0.9 * w)]
        (lo, shoulder, hi) = np.percentile(center, [50, 76, 96])
        if lo <= 11 and shoulder <= 31 and (8 < hi < 86):
            dark.append(i)
    if len(dark) < max(2, 0.55 * len(samples)):
        return ([], {})
    # RGB-only neighbours support outlines hidden from a second sparse depth map.
    # They can validate one measured depth sample, never generate a depth value.
    if sum((_straight_colored_walls(samples[a][1], masks.get(samples[a][0], samples[a][3])) for a in dark)) >= max(2, len(dark) / 2):
        return ([], {})
    direct_frames = sorted((int(row[0]) for row in samples))
    direct_count = len(direct_frames)
    if neighbors:
        samples = list(samples) + list(neighbors())
    options = []
    for a in dark:
        result = _surface_votes(samples, a, masks)
        if result is None:
            continue
        (field, seen, z, good, times, depth_frames, flat) = result
        parts = _island(field, seen, z, good)
        if len(parts) < 3:
            continue
        rank = min(4, len(times)) ** 0.45 * np.mean(seen & (field > 4)) * min(1.0, flat * 7)
        options.append((rank, a, result, parts))
    if not options:
        return ([], {})
    # Do not promote a briefly visible patch above a second reconstruction
    # supported by more than twice as many independent depth exposures.
    widest = max((len(row[2][5]) for row in options))
    eligible = [row for row in options if 2 * len(row[2][5]) >= widest]
    (rank, anchor, result, parts) = max(eligible, key=lambda row: row[0])
    (field, seen, z, good, times, depth_frames, flat) = result
    t = samples[anchor][0]
    intr = matrices[t] if matrices.ndim == 3 else matrices
    inv = np.linalg.inv(intr)
    camera = cameras[t]
    def project(xy,depth):
        ray = np.column_stack([xy, np.ones(len(xy))]) @ inv.T
        return ray * [1, -1, -1] * np.asarray(depth).reshape(-1, 1) @ camera[:3, :3].T + camera[:3, 3]
    (lo, mid, hi) = np.percentile(z[good], [7, 50, 94])
    base = max(float(far) + 0.85, float(mid), 0.95)
    def mesh(name,vertex,faces,color):
        center = vertex.mean(0)
        return primitive('HULL', name, location=center.tolist(), vertices=(vertex - center).tolist(), faces=faces, color=color)
    # Black with no stable surface remains open to this neutral rear wall.
    bounds = np.array([[-0.35 * w, -0.38 * h], [1.35 * w, -0.38 * h], [1.35 * w, 1.38 * h], [-0.35 * w, 1.38 * h]])
    bg = project(bounds, np.full(4, base * 2.18))
    objects = [mesh('深处岩壁', bg, [[0, 3, 2, 1]], [0.00065, 0.00066, 0.00066])]
    for (mask, intensity, tier, _) in parts:
        def levels(raw):
            normalized = np.clip((raw - lo) / max(1e-05, hi - lo), 0, 1)
            return base * (1.2 + 0.26 * normalized - 0.018 * tier)
        geometry = _triangles(mask, good, z, levels, project)
        if geometry is None:
            continue
        (pixel, tri, front, back) = geometry
        n = len(pixel)
        # Keep a disjoint hole even if Delaunay connects its outer contour.
        edges = {}
        for (a, b, c) in tri.tolist():
            for (l, r) in ((a, b), (b, c), (c, a)):
                key = tuple(sorted((l, r)))
                if key in edges:
                    edges[key] = None
                else:edges[key]=(l,r)
        faces = tri[:, ::-1].tolist() + (tri + n).tolist()
        faces.extend(([a, b, b + n, a + n] for edge in edges.values() if edge is not None for (a, b) in [edge]))
        if len(faces) > 256:
            continue
        srgb = np.clip((intensity / 255.0) ** 0.59, 0.048, 0.54)
        shade = float(((srgb + 0.055) / 1.055) ** 2.4)
        objects.append(mesh('岩壁分层表面', np.vstack((front, back)), faces, [shade, shade * 1.015, shade * 1.02]))
    if len(objects) < 3:
        return ([], {})
    return (objects, dict(kind='DARK_ROCK_VOLUMES', surface_method='registered_depth_surfaces', relief_frame=int(t), confirmed_frames=times, confirmed_depth_frames=depth_frames, depth_sample_frames=direct_frames, sparse_depth_span=len(depth_frames) * 2 < direct_count, depth_consensus_pixels=int(good.sum()), measured_solids=len(objects) - 1, plane_residual_fraction=float(flat), recessed_contours=0, silhouette_coverage=float(np.mean(seen & (field > 4)))))



def outline_agreement(rows, samples, cameras, matrices, visible_masks):
    """Measure only the known, non-actor source area against the projected solids."""
    scores = []
    for (frame, image, _, known) in samples:
        gray = _grey(image)
        (h, w) = gray.shape
        visible = visible_masks.get(frame, known) if visible_masks else known
        valid = cv2.erode(visible.astype('uint8'), np.ones((3, 3), 'uint8')) != 0
        if valid.mean() < 0.08:
            continue
        threshold = max(4.0, min(12.0, float(np.percentile(gray[valid], 79))))
        source = cv2.GaussianBlur(gray, (5, 5), 1) > threshold
        target = np.zeros((h, w), 'uint8')
        camera = cameras[frame]
        intr = matrices[frame] if matrices.ndim == 3 else matrices
        for row in rows:
            if row['name'] == '深处岩壁':
                continue
            local = (np.asarray(row['vertices']) + row['location'] - camera[:3, 3]) @ camera[:3, :3]
            image_points = local * [1, -1, -1] @ intr.T
            depth = image_points[:, 2]
            uv = np.rint(image_points[:, :2] / np.maximum(0.01, depth[:, None])).clip(-10000, 10000).astype('int32')
            for face in row['faces']:
                if (depth[face] > 0.01).all():
                    cv2.fillPoly(target, [uv[face]], 1)
        projected = target != 0
        union = np.count_nonzero(valid & (source | projected))
        if union:
            scores.append(np.count_nonzero(valid & source & projected) / union)
    return float(np.median(scores)) if scores else 0.0

def protect_unseen(rows, structure, original, previous, count, shot_id):
    """Restrict detailed scenery to a consecutive, independently measured depth run."""
    from copy import deepcopy

    direct = structure['depth_sample_frames']
    confirmed = set(structure['confirmed_depth_frames'])
    anchor = direct.index(structure['relief_frame'])
    left = right = anchor
    while left and direct[left - 1] in confirmed:
        left -= 1
    while right + 1 < len(direct) and direct[right + 1] in confirmed:
        right += 1
    if left == right:
        return (original, previous)
    lo = direct[left - 1] + 1 if left else 0
    hi = direct[right + 1] if right + 1 < len(direct) else count
    combined = []
    references = []
    ambient = []
    detail_reference = structure['screen_fit']
    old_reference = previous.get('screen_fit')
    windows = []
    for (start, stop, details) in [(0, lo, False), (lo, hi, True), (hi, count, False)]:
        if start >= stop:
            continue
        entries = rows if details else original
        reference = detail_reference if details else old_reference
        names = {}
        for source in entries:
            item = deepcopy(source)
            names[source['id']] = str(start) + '-' + item['id']
            item['id'] = names[source['id']]
            item['sample_range'] = [start, stop]
            combined.append(item)
            if not details and 'relief_frame' in previous and (not previous.get('measured_solids')):
                ambient.append('shot-' + str(shot_id) + '-' + item['id'])
        if reference:
            references.append(dict(reference,frame=reference['frame']-start,
                                   objects=[names[key] for key in reference['objects'] if key in names]))
        windows.append(dict(first=start, end=stop, detail=details))
    # Keep source support/contact behavior of the original shot for mixed
    # environments. The previous shot-wide contact solver cannot infer a
    # persistent ledge from an isolated set of early exposures.
    result=dict(structure,kind=previous.get('kind','DARK_RELIEF_INTERVALS'),detail_windows=windows,
                ambient_only_ids=ambient,screen_fits=references)
    result.pop('screen_fit', None)
    return (combined, result)
