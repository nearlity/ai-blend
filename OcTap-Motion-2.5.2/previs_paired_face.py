"""Confirm brief face turns and missing face positions in an accepted two-head shot."""
from pathlib import Path

import numpy as np


def _face(model, image, center, width, minimum, maximum):
    h, w = image.shape
    x, y = center
    left, top = max(0, int(x-width)), max(0, int(y-width))
    right, bottom = min(w, int(x+width+1)), min(h, int(y+width+1))
    low, high = max(16, round(minimum)), round(maximum)
    if min(right-left, bottom-top, high) < low:
        return None
    boxes = model.detectMultiScale(image[top:bottom, left:right], scaleFactor=1.07,
                                   minNeighbors=3, minSize=(low, low), maxSize=(high, high))
    if len(boxes) != 1:
        return None
    bx, by, size, _ = boxes[0]
    return np.array([left+bx+size*.5, top+by+size*.5, size])


def _segments(samples, stride, widths):
    groups = []
    for t, value in samples:
        if groups:
            end, prev = groups[-1][-1]
            if t-end <= stride*2 and np.linalg.norm(value[:2]-prev[:2]) < .43*max(widths[end], widths[t]):
                groups[-1].append((t, value))
                continue
        groups.append([(t, value)])
    return [group for group in groups if len(group) >= 2]


def _unconfirmed_neighbors(turns, stride, widths, anchors, ticks, seen):
    confirmed = {t for group in _segments(turns, stride, widths) for t, _ in group}
    times = {t+offset for t, _ in turns if t not in confirmed for offset in (-(stride//2), stride//2)}
    result = []
    used = set(seen)
    for t in sorted(times):
        if 0 <= t < len(anchors) and anchors[t] and ticks[t] not in used:
            used.add(ticks[t])
            result.append(t)
    return result


def refine(source, near, partner, anchors, facing, scale, fps, cancel):
    """Return partner centers, combined facing, and an independent frontal-image weight."""
    frontal = np.zeros_like(facing)
    partner_front = np.zeros_like(facing)
    try:
        import cv2
        data = Path(cv2.data.haarcascades)
        names = ['haarcascade_frontalface_default.xml', 'haarcascade_frontalface_alt2.xml']
        if not all((data/name).is_file() for name in names):
            return partner, facing, frontal, partner_front
        front, partial = [cv2.CascadeClassifier(str(data/name)) for name in names]
        if front.empty() or partial.empty():
            return partner, facing, frontal, partner_front
        cap = cv2.VideoCapture(str(source))
    except (ImportError, AttributeError, OSError):
        return partner, facing, frontal, partner_front
    except cv2.error:
        return partner, facing, frontal, partner_front

    near_small, partner_small = near*scale, partner*scale
    stride = max(2, round(fps/15))
    turns, positions = [], []
    seen = set()

    def sample(image, t, turning):
        h, w = image.shape[:2]
        small = cv2.resize(image, (round(w*scale[0]), round(h*scale[1])), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        n, p = near_small[t], partner_small[t]
        if turning:
            face = _face(front, gray, n[:2], 1.10*n[2], max(1.23*p[2], .58*n[2]), 1.45*n[2])
            if (face is not None and np.linalg.norm(face[:2]-n[:2]) < .47*n[2]
                    and abs(face[0]-p[0]) > .81*p[2]):
                turns.append((t, face))
        else:
            face = _face(partial, gray, p[:2], 1.55*p[2], .55*p[2], min(1.30*p[2], .76*n[2]))
            if (face is not None and np.linalg.norm(face[:2]-p[:2]) < .98*p[2]
                    and (n[0]-face[0])*np.sign(n[0]-p[0]) > .32*p[2]):
                face[1] -= .065*face[2]
                positions.append((t, face))

    try:
        rate = cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or not np.isfinite(rate) or rate <= 0 or fps <= 0:
            return partner, facing, frontal, partner_front
        ticks = np.rint(np.arange(len(near))*rate/fps).astype(int)
        cursor = -1
        for t in range(0, len(near), stride):
            cancel()
            wanted = int(ticks[t])
            if anchors[t]:
                if wanted in seen:
                    continue
                seen.add(wanted)
            while cursor < wanted:
                if not cap.grab():
                    return partner, facing, frontal, partner_front
                cursor += 1
            ok, frame = cap.retrieve()
            if not ok:
                return partner, facing, frontal, partner_front
            sample(frame, t, anchors[t])
        # A short visible turn can fall between the regular sampling times.
        # Recheck the neighboring exposure only around an unconfirmed detection.
        for t in _unconfirmed_neighbors(turns, stride, near_small[:, 2], anchors, ticks, seen):
            cancel()
            if cap.set(cv2.CAP_PROP_POS_FRAMES, int(ticks[t])):
                ok, frame = cap.read()
                if ok:
                    sample(frame, t, True)
        turns.sort(key=lambda item: item[0])
    except cv2.error:
        return partner, facing, frontal, partner_front
    finally:
        cap.release()

    result = partner.copy()
    ramp = max(2, round(.12*fps))
    for samples, widths, is_turn in [(turns, near_small[:, 2], True),
                                      (positions, partner_small[:, 2], False)]:
        for group in _segments(samples, stride, widths):
            frames = np.array([t for t, _ in group])
            lo, hi = frames[[0, -1]]
            at = np.arange(max(0, lo-ramp+1), min(len(near), hi+ramp))
            blend = np.clip(1-np.maximum(lo-at, at-hi)/ramp, 0, 1)
            if is_turn:
                frontal[at] = np.maximum(frontal[at], blend)
                continue
            centers = np.array([v[:2] for _, v in group])
            offsets = centers-partner_small[frames, :2]
            delta = np.column_stack([np.interp(at, frames, col) for col in offsets.T])
            # Ease the correction into the landmark track. A hard residual
            # cutoff can turn a small detector change into a one-frame jump.
            magnitude = np.linalg.norm(delta, axis=1)/widths[at]
            gain = np.clip((magnitude-.06)/.26, 0., 1.)
            gain = gain*gain*(3.-2.*gain)
            locked = np.flatnonzero(anchors)
            if len(locked):
                neighbors = np.searchsorted(locked, at)
                left = locked[np.maximum(neighbors-1, 0)]
                right = locked[np.minimum(neighbors, len(locked)-1)]
                distance = np.minimum(abs(at-left), abs(at-right))
                gain *= np.minimum(1., distance/ramp)
            result[at, :2] += delta*(gain*blend)[:, None]/scale[:2]
            partner_front[at] = np.maximum(partner_front[at], blend)
    return result, np.maximum(facing, frontal), frontal, partner_front


def _excess_radius(gray, head, face, side):
    """Measure the skin-to-hair edge at eye height, with the occluder on the right."""
    cx, cy, width = head
    x, y, size = face
    if side < 0:
        gray = gray[:, ::-1]
        x, cx = gray.shape[1]-1-x, gray.shape[1]-1-cx
    if not .20*size < cx-x < 1.10*width:
        return None
    short = max(2, round(.08*size))
    long = max(short+2, round(.21*size))
    columns = np.arange(max(short, round(x-.25*size)), min(gray.shape[1]-long, round(x+.68*size)))
    first, last = max(0, round(y-.15*size)), min(gray.shape[0], round(y+.25*size))
    if not len(columns) or last <= first:
        return None
    sums = np.pad(gray[first:last].cumsum(axis=1, dtype=float), ((0, 0), (1, 0)))
    light = (sums[:, columns]-sums[:, columns-short])/short
    dark = (sums[:, columns+short]-sums[:, columns])/short
    hair = (sums[:, columns+long]-sums[:, columns+short])/(long-short)
    drops = np.where((hair < 64) & (light-hair > 35) & (light-dark > 19), light-dark, -np.inf)
    rows = np.flatnonzero(np.isfinite(drops.max(axis=1)))
    if len(rows) < max(4, .20*size) or np.ptp(np.percentile(rows, [15, 85])) < .18*size:
        return None
    xs = columns[drops[rows].argmax(axis=1)]
    offset = first+rows-y
    slope, edge = np.polyfit(offset, xs, 1)
    residual = abs(xs-(edge+slope*offset))
    if abs(slope) > 1 or np.median(residual) > max(2., .045*size):
        return None
    edge = np.median((xs-slope*offset)[residual <= np.percentile(residual, 75)])
    radius = .5*width
    old_edge = cx-np.sqrt(max(0., radius**2-(y-cy)**2))
    if not .11*size < edge-old_edge < .90*size:
        return None
    # Hold the measured outer and lower tangents fixed. The smaller circle
    # through the eye-height edge has r = a+b-sqrt(2ab), in pixel coordinates.
    a, b = cx+radius-edge, cy+radius-y
    if min(a, b) <= 0:
        return None
    corrected = a+b-np.sqrt(2*a*b)
    if not max(.60*radius, .56*size) < corrected < .98*radius or corrected > a:
        return None
    return radius-corrected


def refit_occlusion(source, near, original_partner, partner, side, scale, fps, cancel):
    """Refit only where an independently relocated face exposes a continuous overlap edge."""
    displacement = np.linalg.norm((partner-original_partner)[:, :2], axis=1)/partner[:, 2]
    needed = np.flatnonzero(displacement > .10)
    if len(needed) < max(4, np.ceil(.24*fps)):
        return near
    import cv2
    cap = cv2.VideoCapture(str(source))
    samples = np.full(len(near), np.nan)
    try:
        rate = cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or not np.isfinite(rate) or rate <= 0:
            return near
        start = round(needed[0]*rate/fps)
        # Sequential fallback also works with backends that do not support seeks.
        cursor = start-1 if start and cap.set(cv2.CAP_PROP_POS_FRAMES, start) else -1
        for t in needed:
            cancel()
            while cursor < round(t*rate/fps):
                if not cap.grab():
                    return near
                cursor += 1
            ok, frame = cap.retrieve()
            if not ok:
                return near
            h, w = frame.shape[:2]
            small = cv2.resize(frame, (round(w*scale[0]), round(h*scale[1])), interpolation=cv2.INTER_AREA)
            excess = _excess_radius(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), near[t]*scale, partner[t]*scale, side)
            if excess is not None:
                samples[t] = excess
    except cv2.error:
        return near
    finally:
        cap.release()
    from scipy.ndimage import gaussian_filter1d
    offsets = np.zeros(len(near))
    valid = np.flatnonzero(np.isfinite(samples))
    for run in np.split(valid, np.flatnonzero(np.diff(valid) > 2)+1):
        if len(run) < max(4, np.ceil(.24*fps)):
            continue
        lo, hi = run[[0, -1]]
        ramp = max(3, round(.16*fps))
        at = np.arange(max(0, lo-ramp+1), min(len(near), hi+ramp))
        blend = np.clip(1-np.maximum(lo-at, at-hi)/ramp, 0, 1)*np.clip(displacement[at]/.36, 0, 1)
        offsets[at] = np.maximum(offsets[at], blend*np.interp(at, run, samples[run]))
    reduction = gaussian_filter1d(offsets, max(1., .06*fps), mode='nearest', truncate=2.5)
    return near + reduction[:, None]*np.array([side, 1., -2.])/scale
