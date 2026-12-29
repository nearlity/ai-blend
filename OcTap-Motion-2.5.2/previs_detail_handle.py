"""Track the visible return of an edge-on hook beside a cropped sleeve."""
import numpy as np


def _tint_mask(frame, hue):
    import cv2
    tint, sat, value = cv2.split(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV))
    error = np.abs((tint.astype(float) - hue + 90) % 180 - 90)
    mask = ((error < 16) & (sat > 96) & (value > 23)).astype('uint8')
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 5), 'uint8'))


def _stroke(frame, hue, expected):
    import cv2
    h, w = frame.shape[:2]
    mask = _tint_mask(frame,hue)
    _, labels, boxes, _ = cv2.connectedComponentsWithStats(mask)
    candidates = []
    for idx, (x, y, dx, dy, pixels) in enumerate(boxes[1:], 1):
        # A broad arch with two exposed sides must retain the frontal pose.
        if not (.12*h < y < .78*h and .13*h < dy < .78*h
                and .018*w < dx < .16*w and abs((x+dx*.5)/w-expected) < .16
                and pixels > .31*dx*dy):
            continue
        region = labels[y:y+min(dy, round(.24*h)), x:x+dx] == idx
        if np.mean((np.diff(region.astype(int), axis=1, prepend=0) > 0).sum(axis=1) > 1) > .2:
            continue
        rows, cols = np.nonzero(region)
        thick = np.median(region.sum(axis=1))
        if not (.018*w < thick < .111*w and thick < .7*dy):
            continue
        upper, lower = np.percentile(rows, [20, 80])
        a = np.median(cols[rows <= upper])
        b = np.median(cols[rows >= lower])
        lean = (b-a)/max(1, lower-upper)
        if abs(lean) > .68:
            continue
        center = (x+np.median(cols))/w
        cost = abs(center-expected) + .01*abs(lean) - .03*pixels/(dx*dy) + .25*y/h
        candidates.append((cost, center, y/h, thick/w, lean))
    return min(candidates)[1:] if candidates else None


def _occlusion(frame, hue, sample):
    """Contrast within the hook and interruption of its shaft, in tube diameters."""
    import cv2
    h,w = frame.shape[:2]
    _,cx,top,thickness,_ = sample
    x,y,t = round(cx*w),round(top*h),round(thickness*w)
    if t<5 or min(x,w-x,y,h-y)<t:
        return 0.,0.
    patch = cv2.cvtColor(frame[y-t:y+t,x-t:x+t],cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(cv2.resize(patch,(64,64)),(3,3),0)
    peaks = cv2.morphologyEx(gray,cv2.MORPH_TOPHAT,np.ones((23,23),'uint8'))
    window = ((peaks>35)&(peaks>.52*gray))[6:47,13:51]
    region = frame[y:,max(0,x-round(1.6*t)):x+round(1.6*t)]
    widths = _tint_mask(region,hue).sum(axis=1)/t
    gap = 0.
    breaks = np.flatnonzero((np.arange(len(widths))>1.25*t)&(widths<.12))
    if len(breaks):
        start = breaks[0]
        resume = np.flatnonzero(widths[start:]> .35)
        if len(resume) and start+resume[0]<=4.5*t:
            gap = resume[0]/t
    return window.mean(),gap


def _closing_interval(rows, fps):
    """Require a sustained opening followed by occlusion AND a turn."""
    q = np.asarray(rows)
    def spans(mask, duration):
        steps = np.flatnonzero(np.diff(np.r_[False,mask,False].astype(int))).reshape(-1,2)
        for a,b in steps:
            if (b-a>=2 and q[b-1,0]-q[a,0]+1>=duration*fps
                    and np.max(np.diff(q[a:b,0]))<=max(2,.13*fps)):
                yield q[a,0],q[b-1,0]
    for _,opened in spans(q[:,1]>.067,.16):
        for start,end in spans(q[:,2]>.3,.12):
            if .1*fps < start-opened < .9*fps:
                part = q[(q[:,0]>=opened)&(q[:,0]<=end)]
                if np.ptp(part[:,3])>.15 and np.max(np.diff(part[:,0]))<=max(2,.25*fps):
                    return [int(opened),int(end)]
    return None


def _openings(gray, expected):
    """Isolated bright holes next to the expected shaft, measured without hue."""
    import cv2
    h, w = gray.shape
    size = round(.08*w)
    peaks = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, np.ones((size, size), 'uint8'))
    mask = ((peaks > 35) & (peaks > .52*gray)).astype('uint8')
    _, _, boxes, centers = cv2.connectedComponentsWithStats(mask)
    for (u, v, dx, dy, area), (x, _) in zip(boxes[1:], centers[1:]):
        if (.018*w < dx < .09*w and .025*h < dy < .12*h and .18*h < v < .75*h
                and area > max(.0009*w*h, .44*dx*dy) and .8 < dx/dy < 2.3
                and abs(x/w-expected) < .07):
            # The visible opening ends on the curved top of the return.
            yield np.array([x, v + .67*dy, 1.2*dx])


def _opening_run(frames, expected, fps, cancel):
    """Keep a sustained aperture, not a moving highlight on one exposure."""
    runs = []
    for k, (i, gray) in enumerate(frames.items()):
        if k % 8 == 0:
            cancel()
        for obs in _openings(gray, expected[i]):
            matches = []
            for j, run in enumerate(runs):
                last, prev = run[-1]
                dt = (i-last)/fps
                if 0 < dt <= .13 and .70 < obs[2]/prev[2] < 1.43:
                    distance = np.linalg.norm(obs[:2]-prev[:2])/prev[2]
                    if distance < .85:
                        matches.append((distance, j))
            if matches:
                runs[min(matches)[1]].append((i, obs))
            else:
                runs.append([(i, obs)])
    valid = [run for run in runs if len(run) >= 3 and run[-1][0]-run[0][0]+1 >= .16*fps]
    return max(valid, key=len, default=[])


def _displacement(a, b, center, diameter, window=19):
    """Median local motion. Require a round trip back to the same surface."""
    import cv2
    offsets = np.mgrid[-1:1:11j, -.6:2.15:12j].reshape(2,-1).T
    p = np.float32(center + offsets*diameter)
    opts = dict(winSize=(window,window), maxLevel=3)
    q, status, error = cv2.calcOpticalFlowPyrLK(a, b, p, None, **opts)
    rev, back, _ = cv2.calcOpticalFlowPyrLK(b, a, q, None, **opts)
    ok = (status.ravel() & back.ravel()).astype(bool)
    ok &= (np.linalg.norm(rev-p, axis=1) < 1.5) & (error.ravel() < 24)
    if ok.sum() < len(p)*.3:
        return None
    motion = np.median((q-p)[ok], axis=0)
    if np.median(np.linalg.norm((q-p)[ok]-motion, axis=1)) > .35*diameter:
        return None
    return motion


def _structure(gray, center, diameter):
    """Slope from a local structure tensor and transverse interruption in tube widths."""
    import cv2
    x, y = center
    h, w = gray.shape
    if min(x, w-x, y, (h-y)/1.7) < diameter:
        return None
    # Normalize to 24 pixels per diameter. Exclude replicated rows at the crop.
    patch = cv2.getRectSubPix(gray, (round(4*diameter), round(6*diameter)),
                              (float(x), float(y+2*diameter)))
    crop = cv2.GaussianBlur(cv2.resize(patch, (96,144), interpolation=cv2.INTER_AREA),
                            (5,5), .9)
    dx = cv2.Sobel(crop, cv2.CV_32F, 1, 0)[26:65,25:71]
    dy = cv2.Sobel(crop, cv2.CV_32F, 0, 1)[26:65,25:71]
    weight = dx**2 / (dx**2 + dy**2 + 30**2)
    # Reject single edges and textureless regions before estimating orientation.
    if min(part.max(axis=1).mean() for part in np.hsplit(weight, 2)) < .35:
        return None
    lean = -np.sum(weight*dx*dy) / np.sum(weight*dx**2)
    if abs(lean) > .68:
        return None
    band = crop[24:24+int((h-y)*24/diameter),37:59].astype('float32')
    band = cv2.blur(band, (3,4))
    # Require brighter material spanning the shaft, bounded above AND below.
    delta = np.minimum(band[16:-16]-band[:-32], band[16:-16]-band[32:])
    gap = 0.
    if len(delta) > 14:
        for tilt in (0., -.4, .4):
            # Test oblique crossings as well as a horizontal interruption.
            shift = np.float32([[1,0,0],[tilt,1,-tilt*delta.shape[1]/2]])
            aligned = cv2.warpAffine(delta, shift, (delta.shape[1],len(delta)))
            mask = aligned[14:].mean(axis=1) > 35
            spans = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(int)))
            gap = max(gap, max((b-a for a,b in spans.reshape(-1,2)), default=0)/24)
    return float(lean), gap


def _tracked_opening(frames, expected, fps, stride, cancel):
    """Follow the aperture through its disappearance, checking edges at every step."""
    end = max(frames)
    scheduled = {i: frame for i, frame in frames.items() if i % stride == 0 or i == end}
    run = _opening_run(scheduled, expected, fps, cancel)
    if not run:
        return [], None
    anchor, obs = run[len(run)//2]
    diameter = float(np.median([q[2] for _, q in run]))
    opening = dict(run)
    times = list(frames)
    start = times.index(anchor)
    observed = {}
    for indices in (times[start::-1], times[start:]):
        center = obs[:2].copy()
        for k, i in enumerate(indices):
            if k % 8 == 0:
                cancel()
            gray = frames[i]
            h,w = gray.shape
            if k:
                shift = _displacement(frames[indices[k-1]], gray, center, diameter)
                if shift is None:
                    # Retry a wider neighbourhood on motion blur with the same
                    # inlier and round-trip requirements. Never fill by time alone.
                    shift = _displacement(frames[indices[k-1]], gray, center, diameter, 31)
                    if shift is None:
                        break
                center += shift
            if abs(center[0]/w-expected[i]) > .16:
                break
            if i not in scheduled:
                continue
            measured = _structure(gray, center, diameter)
            if measured:
                lean, gap = measured
                visible = i in opening and np.linalg.norm(center-opening[i][:2]) < .6*diameter
                observed[i] = (center[0]/w, center[1]/h, diameter/w, lean, visible, gap)
    if len(observed) < max(4, .62*len(scheduled)):
        return [], None
    hits = [(i, *observed[i][:4]) for i in sorted(observed)]
    samples = _smooth(hits, times[-1]+1, fps)
    if not samples:
        return [], None
    cues = [(i, float(observed[i][4]), observed[i][5], lean)
            for i, _, _, _, lean in samples]
    interval = _closing_interval(cues, fps)
    if not interval or interval[0] != run[-1][0]:
        return [], None
    # A turn and sustained occlusion must already be established. A single
    # weaker band between two observed crossings can shift the end, never
    # create an event. Keep the last directly measured crossing.
    last = interval[1]
    if (last+stride in observed and last+2*stride in observed
            and observed[last+stride][5] > 0 and observed[last+2*stride][5] > .3):
        interval[1] = last+2*stride
    return samples, interval


def _smooth(hits, length, fps):
    p = np.asarray(hits)
    if np.diff(np.r_[0, p[:, 0], length-1]).max() > .45*fps:
        return []
    samples = []
    for t in p[:,0]:
        dt = np.abs(p[:, 0] - t) / fps
        local = p[dt <= .101, 1:]
        center = np.median(local, axis=0)
        if np.ptp(local[:, 0]) > .14:
            return []
        samples.append([int(t), *(round(float(v), 5) for v in center)])
    return samples


def _color_track(hits, images, length, stride, hue, fps, cancel):
    if len(hits) < max(4, .62 * length / stride):
        return [], None
    p = np.array(hits)
    # A glimpse of the lower shaft can survive when the return is occluded.
    # Reject isolated jumps onto that lower component, including at the cut.
    p = np.array([r for r in p if r[2] < np.median(p[np.abs(p[:,0]-r[0]) <= .20*fps,2])+.20])
    if len(p) < max(4,.6 * length / stride):
        return [], None
    samples = _smooth(p, length, fps)
    cues = []
    for sample in samples:
        if len(cues)%8 == 0:
            cancel()
        i = sample[0]
        cues.append([i,*_occlusion(images[i], hue, sample),sample[-1]])
    return samples, _closing_interval(cues, fps) if cues else None


def estimate(directory, length, plan, fps, cancel):
    """Require semantic support and a measured track. Hue is optional."""
    if plan.get('prop') not in ('cane', 'folded_umbrella') or not plan.get('trace'):
        return []
    import cv2
    trace = np.asarray(plan['trace'])
    hue = plan.get('hue')
    expected = np.interp(np.arange(length), trace[:, 0], trace[:, 1])
    movie = cv2.VideoCapture(str(directory / 'input.mp4'))
    stride = max(1, round(fps / 15))
    bridge = max(1, stride // 2)
    hits = []
    images = {}
    frames = {}
    try:
        for i in range(length):
            if i % 8 == 0:
                cancel()
            if not movie.grab():
                return []
            if i % stride not in (0, bridge) and i != length - 1:
                continue
            ok, frame = movie.retrieve()
            if not ok:
                return []
            small = cv2.resize(frame, (480, 270), interpolation=cv2.INTER_AREA)
            # Value preserves contrast when saturation changes, including monochrome.
            b, g, r = cv2.split(small)
            frames[i] = cv2.max(cv2.max(b, g), r)
            if i % stride and i != length - 1:
                continue
            if hue is not None:
                sample = _stroke(small, hue, expected[i])
                if sample:
                    hits.append((i, *sample))
                    images[i] = small
    finally:
        movie.release()
    samples, interval = _color_track(hits, images, length, stride, hue, fps, cancel)
    method = 'color'
    if not interval and frames:
        tracked, interval = _tracked_opening(frames, expected, fps, stride, cancel)
        if interval:
            # Keep the direct silhouette if it agrees with the flow. Only use
            # tracked measurements to bridge short, bracketed gaps in that case.
            if samples:
                direct = dict((s[0], s) for s in samples)
                overlap = [abs(s[1]-direct[s[0]][1]) for s in tracked if s[0] in direct]
                if not overlap or np.median(overlap) > .06:
                    interval = None
                else:
                    method = 'color+aperture_flow'
                    for a,b in zip(samples,samples[1:]):
                        if stride < b[0]-a[0] <= .40*fps:
                            for s in tracked:
                                if a[0] < s[0] < b[0]:
                                    direct[s[0]] = s
                    samples = [direct[i] for i in sorted(direct)]
            else:
                samples = tracked
                method = 'aperture_flow'
    if interval:
        plan['grip_closing'] = interval
    if samples:
        plan.setdefault('evidence', {})['handle_observation'] = dict(
            method=method, measured=len(samples), sampled=sum(i%stride == 0 or i == length-1 for i in frames),
            decoded=len(frames), color_hits=len(hits))
    return samples
