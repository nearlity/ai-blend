"""Sparse, static tree volumes at an observed open edge of paved ground."""
import numpy as np

try:
    from .previs_exterior import is_open_ground
except ImportError:
    from previs_exterior import is_open_ground


def _eligible(layout, shot):
    if (not is_open_ground(layout) or layout.get('far_boundary') != 'continues'
            or layout.get('framing') != 'wide' or shot.get('vehicle_observations')):
        return False
    labels = {w for s in (layout.get('landmarks') or ()) for w in str(s).lower().split()}
    if not labels.intersection({'tree', 'trees', 'foliage', 'canopy', 'woodland'}):
        return False
    if labels.intersection({'wall', 'walls', 'door', 'doors', 'fence', 'gate', 'railings',
                            'bleachers', 'garage', 'house', 'houses', 'shop', 'shops', 'facade',
                            'car', 'cars', 'vehicle', 'vehicles', 'grass', 'forest'}):
        return False
    street = shot.get('street_context') or {}
    if street or labels.intersection({'building', 'buildings'}):
        return bool(street.get('open_verge_frames')) and not any(
            street.get(k) for k in ('barrier', 'parked', 'markings', 'fence'))
    return True


def _leaves(image, depth, known, far):
    import cv2
    h = known.shape[0]
    hue, sat, val = cv2.split(cv2.cvtColor(image, cv2.COLOR_BGR2HSV))
    mask = (hue >= 22) & (hue <= 88) & (sat >= 27) & (val >= 34) & known & (depth > far + 1.)
    mask[round(.5*h):] = False
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 32, 68) > 0
    span = 2*round(.035*h) + 1
    area = cv2.blur(mask.astype('float32'), (span, span))
    texture = cv2.blur((mask & edges).astype('float32'), (span, span))
    return mask & (area > .15) & (texture > .16*area)


def _registered(samples, frame, cameras, lenses, far, cancel):
    """Keep points supported in the moving camera, including a depth consensus."""
    import cv2
    _, image, z, known = next(s for s in samples if s[0] == frame)
    h, w = known.shape
    y, x = np.where(_leaves(image, z, known, far))
    if len(x) < .025*h*w:
        return
    cam = cameras[frame]
    rays = np.column_stack((x, y, np.ones(len(x)))) @ np.linalg.inv(lenses[frame]).T
    world = (rays * [1, -1, -1] * z[y, x, None]) @ cam[:3, :3].T + cam[:3, 3]
    color = np.zeros(len(x), int)
    metric = np.zeros(len(x), int)
    views = []
    for t, img, depth, visible in samples:
        cancel()
        leaves = _leaves(img, depth, visible, far)
        camera = cameras[t]
        p = (world-camera[:3, 3]) @ camera[:3, :3] * [1, -1, -1] @ lenses[t].T
        u, v = np.rint(p[:, :2]/np.maximum(p[:, 2:], .01)).astype(int).T
        valid = (p[:, 2] > far) & (u >= 0) & (v >= 0) & (u < w) & (v < h)
        u, v = u.clip(0, w-1), v.clip(0, h-1)
        near = cv2.dilate(leaves.astype('uint8'), np.ones((7, 7), 'uint8'))
        match = valid & visible[v, u] & (near[v, u] > 0)
        color += match
        metric += match & (np.abs(depth[v, u]-p[:, 2]) < .20*p[:, 2])
        views.append((t, img, depth, u, v, valid & leaves[v, u]))
    stable = (color >= .70*len(samples)) & (metric >= .50*len(samples))
    return x, y, stable, views


def _crowns(x, y, stable, h, w):
    """Use local peaks of the projected leaf area. Preserve gaps, including sky."""
    import cv2
    columns = np.bincount(x[stable], minlength=w).astype('float32')[None]
    profile = cv2.GaussianBlur(columns, (0, 0), .035*w)
    peaks = cv2.dilate(profile, np.ones((1, 2*round(.075*w)+1), 'uint8'))
    axes = np.flatnonzero((profile == peaks) & (profile > .05*h))
    if not 2 <= len(axes) <= 5 or np.ptp(axes) < .30*w:
        return
    nearest = np.argmin(abs(axes[:, None]-x), axis=0)
    for index, axis in enumerate(axes):
        take = stable & (nearest == index) & (abs(x-axis) < .125*w)
        rows = np.bincount(y[take], minlength=h).astype('float32')[:, None]
        support = cv2.GaussianBlur(rows, (0, 0), .018*h)[:, 0]
        # A thin branch at the upper crop can be denser than the main body.
        # Fit the most supported continuous interval, without bridging a gap.
        splits = np.flatnonzero(np.diff(np.r_[False, support > .22*support.max(), False]))
        if not len(splits):
            continue
        lo, hi = max(splits.reshape(-1, 2), key=lambda span: rows[slice(*span)].sum())
        take &= (y >= lo) & (y < hi)
        if take.sum() < .008*w*h or hi-lo < .09*h or np.ptp(x[take]) < .08*w:
            continue
        yield take


def _appearance(take, views):
    """Reject a textured sign whose inverse depth follows a single plane."""
    colors, support = [], []
    for t, img, depth, u, v, valid in views:
        active = take & valid
        if active.sum() < .34*take.sum():
            continue
        x, y = u[active], v[active]
        z = depth[y, x]
        basis = np.column_stack((x, y, np.ones(len(x))))
        residual = abs(z*(basis @ np.linalg.lstsq(basis, 1./z, rcond=None)[0])-1.)
        if np.percentile(residual, 80) >= .012:
            support.append(int(t))
        colors.append(np.median(img[y, x, ::-1], axis=0)/255.)
    if len(colors) < .70*len(views) or len(support) < .50*len(views):
        return
    rgb = np.median(colors, axis=0)
    linear = np.where(rgb <= .04045, rgb/12.92, ((rgb+.055)/1.055)**2.4)
    return linear.tolist(), support


def _volume(x, y, depth, camera, lens, floor):
    """Connect a narrow grounded base to successive measured crown sections."""
    inv = np.linalg.inv(lens)
    def unproject(u, v):
        return camera[:3, 3] + camera[:3, :3] @ ((inv @ [u, v, 1.])*[1, -1, -1]*depth)
    middle = float(np.median(x))
    center = unproject(middle, np.median(y))
    center[2] = floor
    right = camera[:3, 0].copy()
    right[2] = 0.
    right /= max(np.linalg.norm(right), 1.e-8)
    back = np.cross([0., 0., 1.], right)
    if np.linalg.norm(right) < .99:
        return
    bottom, top = np.percentile(y, (99, 1))
    radius = .5*np.ptp(np.percentile(x, (3, 97)))*depth/lens[0, 0]
    base = unproject(middle, bottom)[2]-floor
    if not (.25 < radius < 8. and .8 < base < 17.):
        return
    stem = min(.24, .075*radius)
    rings = [(0., stem, stem, 0.), (base*.98, stem, stem, 0.)]
    for fraction, taper in ((0., .58), (.27, 1.), (.62, 1.), (.85, .88), (1., .42)):
        row = bottom + (top-bottom)*fraction
        stripe = x[abs(y-row) <= .21*(bottom-top)]
        if len(stripe) < 8:
            return
        left, end = np.percentile(stripe, (3, 97))
        mid = (left+end)*.5
        width = max(stem, .5*(end-left)*depth/lens[0, 0]*taper)
        height = unproject(mid, row)[2]-floor
        if not rings[-1][0] < height < 22.:
            return
        rings.append((height, width, min(width, .67*radius), (mid-middle)*depth/lens[0, 0]))
    vertices = []
    for height, width, thickness, shift in rings:
        for a in np.arange(8)*np.pi/4:
            v = right*(shift+width*np.cos(a)) + back*(thickness*np.sin(a))
            vertices.append([float(v[0]), float(v[1]), float(height)])
    faces = [list(range(7, -1, -1)), list(range(len(vertices)-8, len(vertices)))]
    for i in range(0, len(vertices)-8, 8):
        for j in range(8):
            a, b = i+j, i+(j+1)%8
            faces.append([a, b, b+8, a+8])
    return center, vertices, faces


def _fallback(objs, masks, image, z, known, camera, lens, shot):
    """Protect measured architecture, including an actual wall behind the trees."""
    import cv2
    h, w = known.shape
    leaves = _leaves(image, z, known, 0.)
    for obj in objs:
        if obj['name'] == '背景占位':
            mask = masks.get(obj['id'])
            if mask is None or not (shot.get('street_context') or {}).get('open_verge_frames'):
                return False
            y, x = np.where(mask)
            if len(x) < 60 or np.ptp(x) < .72*w:
                return False
            step = max(1, len(x)//600)
            x, y = x[::step], y[::step]
            rays = np.column_stack((x, y, np.ones(len(x)))) @ np.linalg.inv(lens).T
            surface = (rays * [1, -1, -1] * z[y, x, None]) @ camera[:3, :3].T
            centered = surface-np.median(surface, axis=0)
            normal = np.linalg.svd(centered, full_matrices=False)[2][-1]
            if np.percentile(abs(centered @ normal), 85) <= .025*np.median(z[y, x]):
                return False
        elif obj['name'] == '背景结构面':
            world = np.array(obj['vertices'])+obj['location']
            p = (world-camera[:3, 3]) @ camera[:3, :3] * [1, -1, -1] @ lens.T
            if np.min(p[:, 2]) <= .05:
                return False
            uv = np.rint(p[:, :2]/p[:, 2:]).astype('int32')
            if np.ptp(uv[:, 0]) > .22*w or uv[:, 1].max() > .45*h:
                return False
            cover = cv2.fillConvexPoly(np.zeros_like(z, dtype='uint8'), cv2.convexHull(uv), 1)
            support = (cover > 0) & known
            if not support.any() or (leaves[support].mean() < .55 and
                    np.min(np.median(image[support], axis=0)) < 240):
                return False
        else:
            return False
    return True


def fit(samples, layout, shot, frame, cameras, intrinsics, floor, far, cancel, objects, masks):
    if not _eligible(layout, shot) or len({s[0] for s in samples}) < 5:
        return
    lenses = np.broadcast_to(intrinsics, (len(cameras), 3, 3))
    _, image, z, known = next(s for s in samples if s[0] == frame)
    if not _fallback(objects, masks, image, z, known, cameras[frame], lenses[frame], shot):
        return
    registered = _registered(samples, frame, cameras, lenses, far, cancel)
    if registered is None:
        return
    x, y, stable, views = registered
    volumes, regions = [], []
    for take in _crowns(x, y, stable, *z.shape):
        appearances = _appearance(take, views)
        if not appearances:
            continue
        color, support = appearances
        u, v = x[take], y[take]
        distance = float(np.median(z[v, u]))
        volume = _volume(u, v, distance, cameras[frame], lenses[frame], floor)
        if volume:
            volumes.append((*volume, color))
            regions.append(dict(bounds=[int(u.min()), int(v.min()), int(u.max()), int(v.max())],
                                depth=distance, pixels=len(u), source_exposures=support))
    if len(volumes) >= 2:
        return volumes, dict(groups=len(volumes), paved_verge=regions, reference_frame=int(frame))
