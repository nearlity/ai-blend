"""Reconstruct a low-light doorway when a moving leaf reveals another person."""
import numpy as np

try:
    from .blockout_door import _swing_keys
    from .blockout_spec import primitive
except ImportError:
    from blockout_door import _swing_keys
    from blockout_spec import primitive


def _arrivals(manifest, fps, count):
    runs = [r for track in manifest.get('tracks', []) for r in track['runs']]
    for run in runs:
        boxes = np.asarray(run['boxes'])
        seen = np.flatnonzero(run.get('observed', np.ones(len(boxes), bool)))
        if len(seen) < manifest['fps'] or len(runs) < 2:
            continue
        entry = round((run['first'] + seen[0]) * fps / manifest['fps'])
        if entry < .9 * fps or count - entry < 1.5 * fps:
            continue
        recent = boxes[seen[:round(manifest['fps'])]]
        if np.median(recent[:, 3] - recent[:, 1]) < .30 * manifest['height']:
            continue
        x = np.median(recent[:, 0] + recent[:, 2]) / (2 * manifest['width'])
        if .13 < x < .87:
            yield entry, x


def _jambs(gray, person_x):
    """A continuous signed edge must survive along most of the visible wall."""
    h, w = gray.shape
    band = gray[round(h * .04):round(h * .74)].astype(np.float32)
    margin = max(2, round(w * .009))
    delta = np.roll(band, -margin, axis=1) - np.roll(band, margin, axis=1)
    result = []
    for sign, a, b in [(-1, .04, person_x - .06), (1, person_x + .06, .96)]:
        a, b = round(a * w), round(b * w)
        score = np.quantile(delta[:, a:b] * sign, .26, axis=0)
        index = int(np.argmax(score))
        result.append((a + index, float(score[index])))
    return result


def _advancing_edge(stack):
    """Follow a near-vertical edge crossing the opening, allowing pauses."""
    from scipy.ndimage import maximum_filter1d
    gradient = np.abs(np.gradient(stack, axis=-1))
    crisp = np.percentile(maximum_filter1d(gradient, 3, axis=-1), 40, axis=1)
    crisp += .30 * np.percentile(gradient, 72, axis=1)
    motion = np.percentile(np.abs(np.gradient(stack, axis=0)), 55, axis=1)
    evidence = np.clip((crisp - np.median(crisp[:3], axis=0) - .5) / 8, 0, 1)
    evidence *= np.clip(motion / 4, 0, 1)
    # Path scores accumulate by distance travelled. Dwelling on a strong
    # stationary post must never count as evidence of a swinging leaf.
    width = stack.shape[-1]
    best = np.full(width, -1000.)
    best[:4] = 0
    history = []
    for row in evidence:
        result = best.copy()
        parents = np.arange(width)
        for step in range(1, 23):
            trial = best[:-step] + (row[step:] - .30 - .007 * step) * step
            take = trial > result[step:]
            result[step:][take] = trial[take]
            parents[step:][take] = np.arange(width - step)[take]
        best = result
        history.append(parents)
    end = 75 + int(np.argmax(best[75:97]))
    score = float(best[end] / end)
    path = []
    for parents in history[::-1]:
        path.append(end)
        end = parents[end]
    return score, np.array(path[::-1]) / (width - 1)


def _interior(samples, stable):
    """Measure a possible lower panel and upper interior edge in the open state."""
    import cv2
    bounds = {f: (l,r) for f,l,r,_ in stable}
    sills, overhangs, trims = [], [], []
    for frame, image, _, _ in samples:
        if frame not in bounds:
            continue
        left, right = bounds[frame]
        h,w = image.shape[:2]
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
        band = gray[:,left+3:right-3]
        difference = np.roll(band,3,axis=0)-np.roll(band,-3,axis=0)
        coverage = (difference > 7).mean(1)
        score = np.percentile(difference,62,axis=1)*np.minimum(1.,coverage/.45)
        score[:round(h*.62)] = 0
        score[-4:] = 0
        y = int(np.argmax(score))
        if score[y] > 13 and coverage[y] > .47 and np.median(band[y+3]) < 25:
            sills.append(y)
        activity = abs(cv2.Sobel(band,cv2.CV_32F,1,1))
        stripes = np.array_split(activity[:round(h*.49)], 8)
        energy = np.array([(stripe>9).mean() for stripe in stripes])
        if energy[0] > max(.25,1.7*energy[4:7].mean()):
            quiet = np.flatnonzero(energy < energy[0]*.55)
            if len(quiet):
                overhangs.append(float(quiet[0]*h*.49/len(stripes)))
        start,end = round(.07*h),round(.58*h)
        thickness = max(3,round(.018*w))
        trims.append([np.median(gray[start:end,left-thickness:left]),
                      np.median(gray[start:end,right-thickness:right])])
    return dict(sill_y=float(np.median(sills)) if len(sills)>=3 else None,
                overhang_y=float(np.median(overhangs)) if len(overhangs)>=3 else None,
                trim_luma=np.median(trims,axis=0).tolist())


def _observe(samples, video, entry, x, fps, count, cancel):
    import cv2
    h, w = samples[0][2].shape
    late = []
    for frame, image, depth, _ in samples:
        if frame < entry + .55 * fps:
            continue
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        (left, ls), (right, rs) = _jambs(gray, x)
        if min(ls, rs) >= 13 and .2 * w < right - left < .70 * w:
            late.append((frame, left, right, depth))
    if len(late) < 3:
        return None
    initial = np.median([(l, r) for _, l, r, _ in late], axis=0)
    stable = [row for row in late if max(abs(row[1:3] - initial)) < .055 * w]
    if len(stable) < 3 or stable[-1][0] - stable[0][0] < fps:
        return None
    frame, left, right, depth = min(stable, key=lambda row: np.linalg.norm(row[1:3] - initial))
    depths = np.concatenate([depth[round(.1*h):round(.65*h), col + offset]
                             for col, offset in [(left, -3), (right, 3)]])
    depths = depths[np.isfinite(depths) & (depths > .1)]
    if not len(depths):
        return None
    step = max(1, round(fps / 7))
    first = max(0, entry - round(1.7 * fps))
    times = np.arange(first, min(count, entry + round(3.65 * fps)), step, dtype=int)
    if len(times) < 9:
        return None
    capture = cv2.VideoCapture(str(video))
    patches = []
    try:
        capture.set(cv2.CAP_PROP_POS_FRAMES, first)
        for n, t in enumerate(times):
            cancel()
            if n and not all(capture.grab() for _ in range(step - 1)):
                return None
            ok, image = capture.read()
            if not ok:
                return None
            gray = cv2.cvtColor(cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
            (l, ls), (r, rs) = _jambs(gray, x)
            # In the closed state only the hinge-side reveal may be visible.
            width = right - left
            if rs >= 12 and abs(r - right) < .065*w:
                if ls < 12 or abs(l - (r-width)) > .035*w:
                    l = r-width
            elif ls >= 12 and abs(l - left) < .065*w:
                r = l + width
            else:
                l, r = left, right
            region = gray[:round(h*.62), max(0,l):min(w,r)]
            if region.shape[1] < w*.15:
                return None
            patches.append(cv2.resize(region, (100, 40), interpolation=cv2.INTER_AREA))
    finally:
        capture.release()
    stack = np.float32(patches)
    forward = _advancing_edge(stack)
    reverse = _advancing_edge(stack[:, :, ::-1])
    side, (score, path) = ('RIGHT', forward) if forward[0] > reverse[0] else ('LEFT', reverse)
    moving = np.flatnonzero(np.diff(path) > .01)
    if (score < .39 or abs(forward[0]-reverse[0]) < .09 or len(moving) < 4 or
            not entry - .65*fps <= times[moving[0]+1] <= entry + .35*fps):
        return None
    return dict(frame=frame, left=left, right=right, depth=float(np.median(depths)),
                side=side, score=round(score, 3), confirmations=[r[0] for r in stable],
                times=times, fractions=path, **_interior(samples,stable))


def fit(samples, video, manifest, cameras, matrices, floor, fps, cancel):
    """Fit an editable, world-space doorway, with a physical animated hinge."""
    import cv2
    if len(samples) < 4 or len(cameras) < fps * 3 or min(samples[0][2].shape) < 32:
        return [], {}
    # Use a localised reconstruction only when the observed view is stable.
    if np.ptp(cameras[:, :3, 3], axis=0).max() > .25 or np.min(cameras[:, :3, 2] @ cameras[0, :3, 2]) < .98:
        return [], {}
    levels = [np.percentile(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), [50, 80]) for _, im, _, _ in samples]
    if np.any(np.median(levels, axis=0) > [55, 108]):
        return [], {}
    for arrival, x in _arrivals(manifest, fps, len(cameras)):
        obs = _observe(samples, video, arrival, x, fps, len(cameras), cancel)
        if obs is not None:
            return _build(obs, samples[0][2].shape, cameras, matrices, floor)
    return [], {}


def _build(obs, shape, cameras, matrices, floor):
    frame = obs['frame']
    h, w = shape
    camera = cameras[frame]
    k = matrices[frame] if matrices.ndim == 3 else matrices
    left, right, depth = obs['left'], obs['right'], obs['depth']
    def world(x, y):
        ray = np.linalg.solve(k, [x,y,1.]) * [1,-1,-1]
        return camera[:3,3] + camera[:3,:3] @ ray * depth
    a, b = world(left,h/2), world(right,h/2)
    axis = b-a
    axis[2] = 0
    width = float(np.linalg.norm(axis))
    if not .5 <= width <= 2.8:
        return [], {}
    axis /= width
    normal = np.array([-axis[1],axis[0],0.])
    yaw = float(np.arctan2(axis[1], axis[0]))
    # Both jambs continue out through the top crop. Keep the lintel above
    # that measured lower bound, leaving the room open between the solids.
    height = max(2.12, world((left+right)/2,-h*.06)[2] - floor)
    trim = .055*width
    center = (a+b)/2
    center[2] = floor + height/2
    event = dict(side=obs['side'], sample_width=w, first=int(obs['times'][0]),
                 width_samples=[(int(t), float(v*(right-left))) for t,v in zip(obs['times'],obs['fractions'])])
    keys = _swing_keys(event,cameras,matrices,w,center,axis,width,0)
    if not keys:
        return [], {}
    rows = [primitive('DOOR','室内木门',location=center.tolist(),rotation=[0.,0.,yaw],
                      size=[width+2*trim,.13*width,height],opening=[width/(width+2*trim),.96],
                      color=[.20,.18,.15], sample_swing=dict(side=obs['side'],keys=keys))]
    span = max(3., 2*depth*w/k[0,0])
    def box(name, center_xy, size, color, bottom=floor):
        pt = center_xy.copy()
        pt[2] = bottom + size[2]/2
        rows.append(primitive('BOX',name,location=pt.tolist(),rotation=[0.,0.,yaw],size=size,color=color))
    for sign,light in zip([-1,1],obs['trim_luma']):
        jamb = center+sign*axis*(width/2+trim)
        box('门侧墙',jamb+sign*axis*span/2,[span,.16*width,height+.40],[.37,.34,.29])
        box('门洞进深',jamb-sign*axis*trim/2+normal*.15*width,
            [trim,.3*width,height],[.36,.32,.26])
        value = float(np.clip(.12+.004*light,.15,.55))
        box('门套压边',jamb-normal*.09*width,[1.5*trim,.04*width,height],
            [value,value*.91,value*.78])
    if obs['sill_y'] is not None:
        # A partially occluded waist-high partition has an uncertain depth.
        # Bound its reconstructed height to plausible standing-room scale.
        sill = min(world((left+right)/2,obs['sill_y'])[2]-floor,height*.43)
        if .45 < sill < 1.22:
            box('门下挡板',center-normal*.07*width,[width,.09*width,sill],[.15,.15,.14])
            box('挡板顶沿',center-normal*.07*width,[width+.03,.12*width,.033],[.27,.25,.21],floor+sill)
    recess = max(3.5*width,depth*1.5)
    back = center+normal*recess
    box('门内后墙',back,[4*span,.18,height+2.0],[.23,.23,.22])
    if obs['overhang_y'] is not None:
        top_ray = world((left+right)/2,obs['overhang_y'])
        bottom = camera[2,3]+(top_ray[2]-camera[2,3])*(depth+recess)/depth
        box('室内上沿',back-normal*.15*width,[2*span,.3*width,.42],[.14,.13,.12],bottom)
    return rows, dict(frame=frame, jambs_px=[left,right], sample_size=[w,h], depth_m=round(depth,3),
                      swing_side=obs['side'], moving_edge_score=obs['score'], confirmations=obs['confirmations'],
                      sill_y=obs['sill_y'], overhang_y=obs['overhang_y'])
