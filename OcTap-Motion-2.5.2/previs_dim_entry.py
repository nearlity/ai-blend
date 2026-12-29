"""Recover a travelling performer from a short, extremely dark shot."""
import cv2
import numpy as np

try:
    from .previs_dim_silhouette import _LIFT
    from .previs_dark_performer import _body
except ImportError:
    from previs_dim_silhouette import _LIFT
    from previs_dark_performer import _body


def _registration(old, new):
    # Ignore black bars and compressed white captions in the camera estimate.
    pts = cv2.goodFeaturesToTrack(old, 450, .012, 5, mask=cv2.inRange(old, 14, 202))
    if pts is None or len(pts) < 9:
        return None
    p, ok, _ = cv2.calcOpticalFlowPyrLK(old, new, pts, None)
    if p is None:
        return None
    back, back_ok, _ = cv2.calcOpticalFlowPyrLK(new, old, p, None)
    if back is None:
        return None
    good = (ok[:, 0] > 0) & (back_ok[:, 0] > 0) & (np.linalg.norm((back-pts)[:, 0], axis=1) < 1.5)
    if np.count_nonzero(good) < 9:
        return None
    mat, support = cv2.estimateAffinePartial2D(pts[good], p[good], ransacReprojThreshold=1.6)
    if mat is None or support is None or support.mean() < .51 or abs(np.linalg.det(mat[:, :2])-1.) > .24:
        return None
    return np.vstack((mat, [0., 0., 1.]))


def _motion_map(i, gray, transforms, sampled):
    g = gray[i]
    off = [j for j in sampled if abs(j-i) > max(2, len(gray)//8)]
    if len(off) < 3:
        return None
    # Neighbourhood extrema tolerate slight parallax on rigid scenery.
    others = [cv2.warpAffine(gray[j], (transforms[i] @ np.linalg.inv(transforms[j]))[:2],
                             g.shape[::-1], borderMode=cv2.BORDER_REPLICATE) for j in off]
    bg = np.median(others, axis=0).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mag = np.maximum(cv2.subtract(g, cv2.dilate(bg, kernel)), cv2.subtract(cv2.erode(bg, kernel), g))
    mag[(g > 198) | (g < 8)] = 0
    return cv2.GaussianBlur(mag.astype(np.float32), (0, 0), max(2., .016*g.shape[0]))


def _path(peaks, h):
    # Fit a moving trajectory against multiple peaks per frame. A stationary
    # wall edge, a whole-frame pan or a single bright speck cannot qualify.
    n = len(peaks)
    t = np.linspace(-1., 1., n)
    basis = np.stack((np.ones(n), t, t*t), axis=1)
    knots = [0, (n-1)//2, n-1]
    interp = basis @ np.linalg.inv(basis[knots])
    xy = peaks[:, :, :2]
    a, b, c = np.indices((8, 8, 8)).reshape(3, -1)
    curves = interp @ np.stack((xy[0, a], xy[knots[1], b], xy[-1, c]), axis=1)
    travel = np.linalg.norm(curves[:, -1]-curves[:, 0], axis=1)
    step = np.linalg.norm(np.diff(curves, axis=1), axis=2)
    good = (travel > .35*h) & (step.sum(1) < 1.5*travel) & (step.max(1) < 2.85*h/n)
    curves = curves[good]
    if len(curves) == 0:
        return None
    d = np.linalg.norm(curves[:, :, None]-xy, axis=3)
    s = np.exp(-.5*(d/(.05*h))**2) * np.clip(peaks[:, :, 2]/55., 0., 1.)
    support = s.max(axis=2)
    idx = np.argmax(support.mean(1))
    if support[idx].mean() < .46 or np.mean(support[idx] > .33) < .65:
        return None
    return curves[idx]


def _silhouette(heat, center):
    h, w = heat.shape
    yy, xx = np.ogrid[:h, :w]
    radius = ((xx-center[0])/(h*.14))**2 + ((yy-center[1])/(h*.19))**2
    weight = heat*np.exp(-.5*radius)
    y, x = np.nonzero((radius < 1.8) & (heat > max(13., .33*weight.max())))
    if len(y) < .001*h*h:
        return None
    s = weight[y, x]
    order = np.argsort(y)
    top = np.interp(.17*s.sum(), np.cumsum(s[order]), y[order])
    crown = y <= top+.032*h
    mid = (y > top+.075*h) & (y < top+.23*h)
    if not mid.any():
        return None
    head = np.average(np.column_stack((x[crown], y[crown])), axis=0, weights=s[crown])
    hip = np.average(np.column_stack((x[mid], y[mid])), axis=0, weights=s[mid])
    span = np.quantile(y, .94)-np.quantile(y, .06)
    axis = hip-head
    return head, span, np.arctan2(axis[0], axis[1])


def _person_vote(image, center, head, detector):
    h, w = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    y, x = np.where((cv2.GaussianBlur(gray, (7, 7), 0) > 40) & (gray < 198))
    if len(x) < 30:
        return 0.
    x0, x1 = np.percentile(x, [1, 99])
    y0, y1 = np.percentile(y, [1, 99])
    scene = np.array([(x0+x1)*.5, (y0+y1)*.5])
    model, device = detector()
    best = 0.
    clahe = cv2.createCLAHE(clipLimit=2., tileGridSize=(6, 6))
    # Allow an inclined body to be recognized while retaining the original pixels.
    for pos, width, height, angle in ((scene, x1-x0, y1-y0, 0.), (center, .8*h, .8*h, 0.),
                                      (center, .8*h, .8*h, 40.), (center, .8*h, .8*h, -40.),
                                      (scene, x1-x0, y1-y0, 50.), (scene, x1-x0, y1-y0, -50.)):
        mat = cv2.getRotationMatrix2D(tuple(pos), angle, 1.)
        rw = max(1, round(abs(mat[0, 0])*width+abs(mat[0, 1])*height))
        rh = max(1, round(abs(mat[0, 1])*width+abs(mat[0, 0])*height))
        mat[:, 2] += [rw/2-pos[0], rh/2-pos[1]]
        crop = cv2.warpAffine(gray, mat, (rw, rh))
        crop = cv2.cvtColor(clahe.apply(crop), cv2.COLOR_GRAY2BGR)
        result = model.predict(crop, classes=[0], conf=.20, imgsz=512,
                               device=device, half=device == 0, verbose=False)[0]
        projected = cv2.transform(head.reshape(1,1,2), mat)[0, 0]
        for box, conf in zip(result.boxes.xyxy.cpu().numpy(), result.boxes.conf.cpu().tolist()):
            a, b, A, B = box
            span = max(A-a, B-b)
            if (.10*h < span < .77*h and a-.12*span <= projected[0] <= A+.12*span
                    and b-.15*span <= projected[1] <= B+.12*span):
                best = max(best, conf)
        if best >= .43:
            break
    return best


def observe(cap, start, end, first, fps, detector, pose, cancel):
    """Only an independently moving path with repeated human observations can recover a rig."""
    from scipy.ndimage import gaussian_filter1d, median_filter
    if not max(10,.46*fps) <= end-start <= 2.5*fps:
        return None
    frames = np.unique(np.rint(np.linspace(start, end-1, min(32, end-start))).astype(int))
    scale = min(1., 720./max(1., cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    gray, matrices = [], [np.eye(3)]
    def read(f):
        cap.set(cv2.CAP_PROP_POS_FRAMES, first+int(f))
        ok, im = cap.read()
        if not ok:
            raise ValueError('暗光人物视频解码不完整')
        if scale < 1.:
            im = cv2.resize(im, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        return im
    for f in frames:
        cancel()
        g = cv2.cvtColor(read(f), cv2.COLOR_BGR2GRAY)
        if np.quantile(g[::4, ::4], .82) > 48:
            return None
        g = cv2.LUT(g, _LIFT)
        if gray:
            affine = _registration(gray[-1], g)
            if affine is None:
                return None
            matrices.append(affine @ matrices[-1])
        gray.append(g)
    h, w = gray[0].shape
    sample = range(0, len(gray), max(2, len(gray)//10))
    peaks, maps = [], []
    for i in range(len(gray)):
        cancel()
        heat = _motion_map(i, gray, matrices, sample)
        if heat is None:
            return None
        # Store only byte-scale maps after subpixel camera registration.
        maps.append(np.uint8(np.rint(heat)))
        options = []
        for _ in range(12):
            _, power, _, xy = cv2.minMaxLoc(heat)
            options.append((*xy, power))
            cv2.circle(heat, xy, max(6, round(.06*h)), 0., -1)
        peaks.append(options)
    centers = _path(np.asarray(peaks), h)
    if centers is None:
        return None
    rows = [(i, row) for i, center in enumerate(centers)
            if (row := _silhouette(maps[i], center)) is not None]
    if len(rows) < .76*len(frames):
        return None
    width = max(5., .145*np.median([row[1] for _, row in rows]))
    votes, joints = [], []
    stride = max(1, len(rows)//15)
    for sample_idx, (i, (head, _, angle)) in enumerate(rows[::stride]):
        cancel()
        im = cv2.LUT(read(frames[i]), _LIFT)
        if sample_idx % 2 == 0 or sample_idx == (len(rows)-1)//stride:
            votes.append((i, _person_vote(im, centers[i], head, detector)))
        candidates = [_body(im, np.r_[head, width*factor], pose) for factor in (.75, 1., 1.35)]
        for score, limbs, torso, error, kp in sorted(candidates, key=lambda r: -r[0]):
            if limbs < 3 or torso < .25 or error > 36 or score < .32:
                continue
            shoulder = np.average(kp[5:7, :2], weights=kp[5:7,2]+1e-5, axis=0)
            hip = np.average(kp[11:13, :2], weights=kp[11:13,2]+1e-5, axis=0)
            body = hip-shoulder
            if np.dot(body, [np.sin(angle), np.cos(angle)]) < .20*np.linalg.norm(body):
                continue
            kp = kp.copy()
            kp[:, :2] /= scale
            joints.append((int(frames[i]), kp))
            break
    anchors = [i for i, conf in votes if conf >= .27]
    if len(anchors) < 2 or anchors[-1]-anchors[0] < 2 or max(conf for _, conf in votes) < .38 or len(joints) < 2:
        return None
    times = np.array([frames[i] for i, _ in rows])
    heads = np.stack([row[0] for _, row in rows])
    smooth = median_filter(heads, size=(3,1), mode='nearest')
    ix = np.arange(times[0], times[-1]+1)
    xy = np.column_stack([np.interp(ix, times, smooth[:, axis]) for axis in (0,1)])
    xy = gaussian_filter1d(xy, max(.8,.05*fps), axis=0, mode='nearest')
    track = [(int(f), np.r_[p, width]/scale) for f, p in zip(ix, xy)]
    angles = [(int(frames[i]), float(row[2])) for i,row in rows]
    return track, joints, angles
