"""Estimate editable support shapes in a temporally reconstructed insert.

All coordinates refer to the supplied image. A description alone is not
evidence for a surface: require nested outlines or a repeated edge lattice.
"""
import numpy as np


def _shape(kind, center, size, angle, tone):
    return dict(kind=kind, center=list(map(float, center)), size=list(map(float, size)),
                angle=float(angle), tone=float(np.clip(tone, 0., 1.)))


def _rings(image, gray):
    import cv2
    # Chromatic edges matter where similarly bright rings are adjacent.
    short = min(gray.shape)
    candidates = []
    panels = []
    for channel in [gray, *cv2.split(image)]:
        edges = cv2.Canny(channel, 35, 85)
        for path in cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0]:
            if len(path) < max(12, .06 * short):
                continue
            box = cv2.minAreaRect(path)
            w, h = box[1]
            if min(w, h) < max(6, .024 * short) or min(w, h) < .43 * max(w, h):
                continue
            area = cv2.contourArea(path)
            if area > .92 * w*h:
                panels.append(box)
                continue
            if not .65 * w*h < area < .87 * w*h:
                continue
            center, size, angle = cv2.fitEllipse(path)
            if min(size) < 5 or max(size) > short:
                continue
            # Reject squares, arcs and doubled contours of straight strokes.
            rot = cv2.getRotationMatrix2D((0, 0), angle, 1)[:, :2]
            local = (path[:, 0] - center) @ rot.T
            radius = np.linalg.norm(2 * local / size, axis=1)
            if np.abs(radius-1).mean() < .055:
                candidates.append((np.array(center), np.array(size), angle))
    candidates.sort(key=lambda t: -t[1][0])
    best = []
    for c, size, angle in candidates:
        if size[0] < short * .075:
            break
        group = [size]
        for p, wh, a in candidates:
            if (np.linalg.norm(p-c) > max(1.5, .055 * size[0]) or
                    wh[0] > group[-1][0] - max(2.5, .105 * size[0]) or
                    abs(wh[0]/wh[1] - size[0]/size[1]) > .15 or
                    (wh[0] < .87 * wh[1] and abs((a-angle+90) % 180 - 90) > 15)):
                continue
            group.append(wh)
        if len(group) < max(3, len(best)+1):
            continue
        best, origin, orientation = group, c, angle
    if not best:
        return []
    # The surrounding panel can have too little contrast for Canny.
    window = max(5, int(.25*best[0].mean())*2+1)
    mask = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                 cv2.THRESH_BINARY, window, -5)
    for path in cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]:
        rect = cv2.minAreaRect(path)
        if cv2.contourArea(path) > .93*np.prod(rect[1]):
            panels.append(rect)
    panel = []
    for center, wh, a in sorted(panels, key=lambda t: np.prod(t[1])):
        ratios = np.sort(wh) / best[0]
        if np.linalg.norm(origin-center) < .12*best[0][0] and ratios.min() > 1.05 and ratios.max() < 2.:
            panel = [_shape('base', center, wh, a, .78)]
            break
    y, x = np.indices(gray.shape)
    rot = cv2.getRotationMatrix2D((0, 0), orientation, 1)[:, :2]
    local = (np.stack([x, y], axis=2) - origin) @ rot.T
    disks = []
    for i, size in enumerate(best):
        outer = np.linalg.norm(2*local/size, axis=-1) <= 1.
        if i+1 < len(best):
            outer &= np.linalg.norm(2*local/best[i+1], axis=-1) > 1.
        if outer.any():
            tone = np.median(gray[outer])/255.
            # Project chromatic differences into readable neutral contrast.
            if disks and abs(disks[-1]['tone'] - tone) < .12:
                tone = disks[-1]['tone'] + (.20 if tone >= disks[-1]['tone'] else -.20)
            disks.append(_shape('disk', origin, size, orientation, tone))
    return panel + disks


def _array(gray):
    import cv2
    lines = cv2.createLineSegmentDetector().detect(gray)[0]
    if lines is None:
        return []
    edges = lines.reshape(-1, 2, 2)
    vector = edges[:, 1]-edges[:, 0]
    length = np.linalg.norm(vector, axis=-1)
    keep = (length >= max(8., min(gray.shape)*.05)) & (length < .34*max(gray.shape))
    if keep.sum() < 12:
        return []
    # Estimate the principal orientation modulo a half turn. Edge polarity
    # distinguishes repeated features from both sides of one thin stroke.
    angles = np.degrees(np.arctan2(vector[:, 1], vector[:, 0])) % 180
    hist = np.bincount(angles[keep].astype(int), weights=length[keep], minlength=180)
    axis = sum(np.roll(hist, d) for d in range(-3, 4)).argmax()
    offset = (angles-axis+90.) % 180.-90.
    keep &= abs(offset) < 6.
    if keep.sum() < 12:
        return []
    angle = (axis+np.median(offset[keep])+90.) % 180.-90.
    rot = cv2.getRotationMatrix2D((0, 0), angle, 1)[:, :2]
    ids = np.flatnonzero(keep)
    ids = ids[np.argsort(-length[ids])[:300]]
    center = edges[ids].mean(axis=1) @ rot.T
    w = length[ids]
    sign = np.sign(vector[ids] @ rot[0])
    delta = center[None, :] - center[:, None]
    dx, dy = delta.transpose(2, 0, 1)
    similar = (np.minimum(w[:, None], w) >= .60 * np.maximum(w[:, None], w))
    aligned = similar & (abs(dx) < .65*w[:, None])
    matches = (aligned & (sign[:, None] == sign) &
               (dy > .16*w[:, None]) & (dy < 1.65*w[:, None]))
    # Nearest same-polarity neighbour along the second projected axis.
    i = np.flatnonzero(matches.any(axis=1))
    j = np.where(matches, dy, np.inf)[i].argmin(axis=1)
    if len(i) < 6:
        return []
    pitches = delta[i, j]
    dist = np.abs(pitches[:, None] - pitches)
    votes = ((dist[:, :, 0] <= .25*w[i, None]) &
             (dist[:, :, 1] <= .22*pitches[:, 1, None]))
    mode = votes.sum(axis=1).argmax()
    if votes[mode].sum() < 6:
        return []
    step = np.median(pitches[votes[mode]], axis=0)
    # A key or tile is bounded by two opposite-polarity edges within a
    # repeat period. Prefer the wider band, not the gap between tiles.
    pairs = (aligned & (sign[:, None] != sign) & (dy > .45*step[1]) &
             (dy < 1.16*step[1]) & (abs(dx - dy*step[0]/step[1]) < .36*w[:, None]))
    indices = np.flatnonzero(pairs.any(axis=1))
    ends = np.where(pairs, abs(dy-.8*step[1]), np.inf)[indices].argmin(axis=1)
    if len(indices) < 6:
        return []
    lengths = (w[indices]+w[ends])*.5
    points = (center[indices]+center[ends])*.5
    # Require at least two independent runs. Text baselines or a single
    # stripe pattern do not provide a bounded two-dimensional array.
    gap = points[None, :] - points[:, None]
    follow = ((abs(gap[:, :, 0]-step[0]) < .29*lengths[:, None]) &
              (abs(gap[:, :, 1]-step[1]) < .28*step[1]))
    supported = follow.any(axis=0) | follow.any(axis=1)
    if supported.sum() < 6:
        return []
    transverse = points[:, 0] - points[:, 1]*step[0]/step[1]
    if np.ptp(transverse[supported]) < .8*np.median(lengths[supported]):
        return []
    # A reflection or bevel often traces the same tile twice. Keep the
    # better supported span and forbid overlapping coplanar faces.
    heights = np.minimum(.90*step[1], dy[indices, ends])
    score = abs(dy[indices, ends]/step[1]-.8)
    accepted = []
    boxes = []
    for n in np.argsort(score):
        if not supported[n]:
            continue
        if any(abs(gap[n, m, 0]) < (lengths[n]+lengths[m])*.51 and
               abs(gap[n, m, 1]) < (heights[n]+heights[m])*.51 for m in accepted):
            continue
        accepted.append(n)
        c = points[n] @ rot
        x, y = np.rint(c).astype(int)
        tone = np.median(gray[max(0, y-1):y+2, max(0, x-1):x+2])/255.
        boxes.append(_shape('box', c, [lengths[n], heights[n]], angle, tone))
    if len(boxes) < 6 or np.ptp(transverse[accepted]) < .8*np.median(lengths[accepted]):
        return []
    lower = np.min(points[accepted], axis=0)
    upper = np.max(points[accepted], axis=0)
    size = (upper-lower) + [1.5*max(lengths[accepted]), 1.8*step[1]]
    base = _shape('base', ((upper+lower)/2) @ rot, size, angle, .27)
    return [base, *boxes]


def detect(background):
    """Return full-width / full-height shapes; positive angles turn clockwise."""
    if (not isinstance(background, np.ndarray) or background.ndim != 3 or
            background.shape[2] != 3 or background.dtype != np.uint8 or min(background.shape[:2]) < 32):
        return []
    import cv2
    # Bound detector memory for large video sources.
    scale = min(1., 640/max(background.shape[:2]))
    if scale < 1.:
        if scale * min(background.shape[:2]) < 32:
            return []
        background = cv2.resize(background, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(background, cv2.COLOR_BGR2GRAY)
    result = _rings(background, gray) or _array(gray)
    if scale < 1.:
        for shape in result:
            for prop in ('size', 'center'):
                shape[prop] = [v/scale for v in shape[prop]]
    return result
