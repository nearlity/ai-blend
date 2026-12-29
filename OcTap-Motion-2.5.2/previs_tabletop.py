"""Static overhead inserts with cropped arms, a held pack and an open carton.

The image pass is opt-in. Layout and missing body evidence only select shots
for measurement. Neither can provide prop positions or imply an exit/flip.
Coordinates are in the analysis raster; frames are source exposures.
"""
from collections import deque
import math
import re

import numpy as np


def _eligible(data, shot, info):
    stage = shot.get('stage_roles') or {}
    roles = stage.get('actors') or ()
    if (not roles or len(roles) != len(shot.get('actors', ())) or stage.get('kind') != 'unknown'
            or any(data.get('cast_signature') or ()) or data.get('block_model') != 'REFERENCE'
            or data.get('motion_profile') != 'SIMPLIFIED' or data.get('held_prop_mode') != 'AUTO'
            or not data.get('include_blockout', True) or not data.get('source')
            or any(shot.get(key) for key in ('held_props', 'hand_detail', 'detail_proxy', 'object_tracks',
                                             'vehicle_view', 'footwear_detail', 'stack_contact'))
            or shot['end']-shot['first'] < max(12, data['fps']*.7)):
        return False
    for row in roles:
        e = row.get('evidence') or {}
        if e.get('witness') or max(e.get('face_ratio', 1.), e.get('feet_ratio', 1.)) > .07:
            return False
    layouts = [info.get('layout') or {}, (info.get('video_check') or {}).get('layout') or {}]
    layouts = [v for v in layouts if v]
    if not any(v.get('angle') == 'overhead' and v.get('camera') == 'static' for v in layouts):
        return False
    words = [str(x) for v in layouts for x in v.get('landmarks', ())]
    words += [str(o.get('description', '')) for o in info.get('entities', ())]
    words += [str(o.get('actions', '')) for o in info.get('held_items', ())]
    facts = ' '.join(words).lower()
    return bool(re.search(r'\b(table(?:top)?|desk|counter(?:top)?)\b|桌|台面', facts)
                and re.search(r'\b(box(?:es)?|carton|pack(?:age|aging)?)\b|盒|包装|箱', facts)
                and (info.get('held_items') or re.search(r'\b(hold\w*|hands?|open\w*)\b|手|持', facts)))


def _regions(mask, least):
    import cv2
    contours = cv2.findContours(mask.astype('uint8'), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    result = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < least:
            continue
        (x, y), (a, b), angle = cv2.minAreaRect(c)
        if min(a, b) <= 0:
            continue
        angle = (angle + (90 if a >= b else 0)) % 180 - 90
        result.append((x, y, max(a, b), min(a, b), angle, area))
    return sorted(result, key=lambda v: -v[-1])


def _dominant(h, mask):
    return int(np.argmax(np.bincount(h[mask].ravel(), minlength=180)))


def _bands(h, s, v, background, rim_hue):
    # Split the colour circle relative to the table finish. Sample the rim
    # independently; it need not share any colour with the pack or display.
    relative = (h.astype('int16')-background) % 180
    return ((relative >= 18) & (relative < 66) & (s > 87) & (v > 76),
            (relative >= 66) & (relative < 116) & (s > 58) & (v > 50),
            (relative >= 116) & (relative < 167) & (s > 95) & (v > 85),
            (abs((h.astype('int16')-rim_hue+90) % 180-90) < 21) & (s > 54) & (v > 47))


def _layout(median):
    """A narrow coloured edge and an optional dark device with inset display."""
    import cv2
    height, width = median.shape[:2]
    h, s, v = cv2.split(cv2.cvtColor(median, cv2.COLOR_BGR2HSV))
    area = width*height
    base = _dominant(h, (s > 90) & (v > 80))
    vivid = (abs((h.astype('int16')-base+90) % 180-90) > 19) & (s > 44) & (v > 42)
    shapes = _regions(vivid, .0015*area)
    hulls = _regions(v < 53, .032*area)
    for rim in shapes:
        if not (.24*height < rim[2] < .66*height and rim[2] > rim[3]*4 and abs(rim[4]) > 59):
            continue
        u, _ = _axes(rim[4])
        yy, xx = np.indices(h.shape)
        close = abs((xx-rim[0])*u[1]-(yy-rim[1])*u[0]) < .5*rim[3]
        close &= abs((xx-rim[0])*u[0]+(yy-rim[1])*u[1]) < .5*rim[2]
        tone = _dominant(h, vivid & close)
        rim = (*rim, base, tone)
        for hull in hulls:
            x, y, length, depth, theta, _ = hull
            if not (2. < length/depth < 6.5 and .24*width < length < .66*width
                    and math.dist(rim[:2], (x, y)) > length):
                continue
            for display in shapes:
                if (math.dist(display[:2], (x, y)) < .42*depth and .35*length < display[2] < .92*length
                        and abs((theta-display[4]+90) % 180-90) < 16):
                    return hull, display, rim
        return None, None, rim
    return None


def _axes(angle):
    a = math.radians(angle)
    return np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])


def _edges(im, detector):
    import cv2
    lines = detector.detect(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY))[0]
    if lines is None:
        return np.empty((0, 4))
    a, b = np.split(lines[:, 0], 2, axis=1)
    xy = (a+b)*.5
    d = b-a
    length = np.linalg.norm(d, axis=1)
    angle = (np.degrees(np.arctan2(d[:, 1], d[:, 0])) + 90) % 180 - 90
    keep = (length > im.shape[0]*.075) & (xy[:, 1] > im.shape[0]*.035) & (xy[:, 1] < im.shape[0]*.97)
    return np.c_[xy, length, angle][keep]


def _rim_angle(rim):
    return (rim[4] % 180) - 90


def _carton(rim, lines, sign):
    """Opposite parallel edges ending near the painted rim measure the opening."""
    x, y, depth = rim[:3]
    angle = _rim_angle(rim)
    u, v = _axes(angle)
    delta = lines[:, :2] - (x, y)
    along, across = sign*(delta @ u), delta @ v
    level = (abs(lines[:, 3]-angle) < 10) & (along > .12*depth) & (along < 1.65*depth)
    level &= abs(abs(across)-depth*.5) < .27*depth
    if not (np.any(level & (across < 0)) and np.any(level & (across > 0))):
        return None
    width = np.percentile((along+lines[:, 2]*.5)[level], 90)
    return float(np.clip(width, depth*.75, depth*1.7))


def _chord(lines, point, size):
    # Vote for the parallel edges bounding the front face. A line through
    # the emblem itself or in the distant background cannot be its edge.
    if not len(lines):
        return None
    delta = lines[:, :2]-point
    angle = np.radians(lines[:, 3])
    a, b = np.cos(angle), np.sin(angle)
    dx, dy = delta.T
    across = (dy*a-dx*b)/size
    along = (dx*a+dy*b)/size
    good = ((abs(lines[:, 3]) < 61) & (abs(along) < .36) & (lines[:, 2] > .32*size)
            & (lines[:, 2] < 1.28*size) & (abs(across) > .21) & (abs(across) < .65))
    if not good.any():
        return None
    scores = lines[good, 2] * np.exp(-((abs(across[good])-.39)/.22)**2-(along[good]/.32)**2)
    values = lines[good, 3]
    weights = (np.abs(values[:, None]-values) < 9) @ scores
    return float(values[np.argmax(weights)])


def _skin(im, median, hsv):
    import cv2
    h, s, v = hsv
    motion = cv2.absdiff(im, median).max(axis=2) > 26
    warm = (h > 3) & (h < 26) & (s > 30) & (s < 150) & (v > 150)
    k = np.ones((5, 5), 'uint8')
    mask = cv2.morphologyEx((warm & motion).astype('uint8'), cv2.MORPH_OPEN, k)
    strong = _regions(mask, im.shape[0]*im.shape[1]*.006)
    shadow = ((h < 18) | (h > 168)) & (s < 112) & (s > 21) & (v > 92)
    weak = [p for p in _regions(shadow, .003*im.shape[0]*im.shape[1]) if p[2] < .35*im.shape[0]]
    return strong+weak


def _arrivals(hsv, earlier):
    """Leading edges of hands moving over an otherwise stationary pale flap."""
    import cv2
    hue, sat, value = hsv
    old_sat, old_value = earlier
    # Under the box shadow the hand darkens and its saturation increases.
    # Preserve only the changing warm surface, not the stationary cardboard.
    warm = ((hue < 27) | (hue > 171)) & (sat > 80) & (sat < 222) & (value > 70)
    changed = (sat.astype('int16')-old_sat > 25) & (value.astype('int16')-old_value < 10)
    mask = cv2.morphologyEx((warm & changed).astype('uint8'), cv2.MORPH_OPEN, np.ones((5, 5), 'uint8'))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), 'uint8'))
    points = []
    for c in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
        if cv2.contourArea(c) < .0019*value.size:
            continue
        _, y, width, height = cv2.boundingRect(c)
        tip = c[c[:, 0, 1] < y+.25*height, 0, 0]
        points.append((float(np.median(tip)), y, width, height))
    return points


def _frame(im, median, detector, palette, history):
    import cv2
    hsv = cv2.split(cv2.cvtColor(im, cv2.COLOR_BGR2HSV))
    area = im.shape[0]*im.shape[1]
    layers = [_regions(m, area*.00075) for m in _bands(*hsv, *palette)]
    layers.append(_arrivals(hsv, history[0]) if len(history) == history.maxlen else [])
    history.append(hsv[1:])
    return layers, _skin(im, median, hsv), _edges(im, detector)


def _read(data, shot, cancel):
    """Keep the working set independent of source resolution and shot length."""
    import cv2
    cap = cv2.VideoCapture(str(data['source']))
    try:
        if not cap.isOpened():
            return
        n = shot['end']-shot['first']
        indices = set(np.linspace(0, n-1, min(25, n)).astype(int))
        samples = []
        history = deque(maxlen=max(1, round(.23*data['fps'])))
        detector = cv2.createLineSegmentDetector()
        for pass_no in range(2):
            if pass_no or shot['first']:
                if not cap.set(cv2.CAP_PROP_POS_FRAMES, int(shot['first'])):
                    return
            rows = []
            for i in range(n):
                if i % 8 == 0:
                    cancel()
                if not cap.grab():
                    return
                if not pass_no and i not in indices:
                    continue
                ok, im = cap.retrieve()
                if not ok:
                    return
                h, w = im.shape[:2]
                if h < 128 or w < h or w > 3*h:
                    return
                if h != 256:
                    im = cv2.resize(im, (round(256*w/h), 256), interpolation=cv2.INTER_AREA)
                if pass_no:
                    rows.append(_frame(im, median, detector, rim[-2:], history))
                else:
                    samples.append(im)
            if not pass_no:
                median = np.median(samples, axis=0).astype('uint8')
                layout = _layout(median)
                if not layout:
                    return
                hull, display, rim = layout
                sign = 1 if rim[0] > (hull[0] if hull else median.shape[1]*.5) else -1
                width = _carton(rim, _edges(median, detector), sign)
                if not width:
                    return
        return median.shape[:2], layout, width, sign, rows
    finally:
        cap.release()

def _smooth(values, fps, radius=.08):
    x = np.asarray(values, float)
    n = max(1, round(fps*radius))
    result = []
    for col in x.T:
        good = np.where(np.isfinite(col))[0]
        if not len(good):
            result.append(col)
            continue
        y = np.interp(np.arange(len(x)), good, col[good])
        padded = np.pad(y, n, mode='edge')
        median = np.median(np.lib.stride_tricks.sliding_window_view(padded, 2*n+1), axis=1)
        result.append(np.convolve(np.pad(median, 1, mode='edge'), [.25, .5, .25], 'valid'))
    return np.column_stack(result)


def _runs(mask, gap, count):
    good = np.flatnonzero(mask)
    return [(int(a[0]), int(a[-1])) for a in np.split(good, np.where(np.diff(good)>gap+1)[0]+1)
            if len(a) >= count]


def _front(rows, layout, shape, fps):
    # Select the compact, sustained chromatic witness between the two
    # stationary landmarks. Reject highlights and the rim itself.
    hull, display, rim = layout
    h, w = shape
    opposite = hull[0] if hull else (0 if rim[0] > w*.5 else w)
    lo, hi = sorted([opposite, rim[0]])
    candidates = []
    for k in range(3):
        hits = []
        for layers, hands, lines in rows:
            hit = next((o for o in layers[k] if lo+.17*(hi-lo) < o[0] < hi-.17*(hi-lo)
                        and .13*h < o[1] < .98*h and o[3] > .055*h and o[2] < .32*h
                        and o[3] > .47*o[2] and o[5] > .0016*h*w), None)
            hits.append(hit)
        candidates.append((sum(o is not None for o in hits), k, hits))
    count, k, hits = max(candidates)
    if count < max(.19*len(rows), .4*fps):
        return
    spans = _runs([o is not None for o in hits], round(fps*.50), max(5, round(.18*fps)))
    tracks = np.full((len(rows), 5), np.nan)
    grip = np.zeros(len(rows), bool)
    for start, stop in spans:
        for j in range(start, stop+1):
            o = hits[j]
            if not o:
                continue
            layers, hands, lines = rows[j]
            size = np.clip(2.84*math.sqrt(o[-1]), .29*h, .57*h)
            angle = _chord(lines, o[:2], size)
            # Secondary print above the emblem gives pitch evidence: a narrow
            # edge-on card temporarily hides the header behind its blister.
            header = next((v for band, regions in enumerate(layers[:3]) if band != k for v in regions
                           if abs(v[0]-o[0]) < .54*size and .27*size < o[1]-v[1] < 1.25*size
                           and v[-1] > .014*size**2), None)
            pitch = 0. if header else 55.
            tracks[j] = [o[0], o[1], size, angle, pitch]
            sides = {np.sign(v[0]-o[0]) for v in hands if .32*size < abs(v[0]-o[0]) < size
                     and -.17*size < v[1]-o[1] < .87*size}
            grip[j] = len(sides) == 2
        part = tracks[start:stop+1]
        part[:] = _smooth(part, fps)
        # Partial occlusions reduce the visible area but do not shrink a rigid pack.
        part[:, 2] = _smooth(part[:, 2:3], fps, .24)[:, 0]
        if len(part) > 10:
            part[:5, 3] = np.where(abs(part[:5, 3]-part[5, 3]) > 40, part[5, 3], part[:5, 3])
            part[:, 3] = _smooth(part[:, 3:4], fps, .12)[:, 0]
            # Interpolate over unreliable slanted chords in a partial crop.
            part[part[:, 1] > .72*h, 3] = np.nan
            part[:, 3] = _smooth(part[:, 3:4], fps, .10)[:, 0]
    if grip.sum() < max(4, .22*fps) or not np.isfinite(tracks[:, 3]).any():
        return
    if np.ptp(tracks[np.isfinite(tracks[:, 3]), 3]) < 12:
        return
    return k, tracks, spans, int(grip.sum())


def _reverse(rows, start, stop, last, band, fps):
    # Two different coloured patches on a common diagonal and with similar
    # foreshortening are an independent witness of the opposite printed face.
    size = last[2]
    result = []
    for i in range(start, stop):
        layers, _, _ = rows[i]
        groups = [[o for o in layer if .19*size < o[2] < .76*size and o[3] > .065*size
                   and o[-1] > .015*size**2 and math.dist(o[:2], last[:2]) < 1.55*size]
                  for k, layer in enumerate(layers[:3]) if k != band]
        found = None
        for a in groups[0]:
            for b in groups[1]:
                delta = np.subtract(a[:2], b[:2])
                if (not .65*size < np.linalg.norm(delta) < 1.4*size or abs(delta[1]) < .38*size
                        or abs((a[4]-b[4]+90) % 180-90) > 27):
                    continue
                mid = (np.asarray(a[:2])+b[:2])*.5
                angle = ((a[4]+b[4])*.5) % 90
                if angle > 74:
                    angle -= 90
                found = [i, mid[0], mid[1], size, angle, 180.]
                break
            if found:
                break
        if found:
            result.append(found)
        elif result and i-result[-1][0] > .1*fps:
            break
        elif not result and i-start > .24*fps:
            break
    if len(result) < max(3, round(.1*fps)):
        return []
    return result


def _pack(rows, front, fps, shape):
    band, tracks, spans, _ = front
    modes = np.zeros(len(rows), int)
    for n, (start, end) in enumerate(spans):
        modes[start:end+1] = 1
        stop = spans[n+1][0] if n+1 < len(spans) else len(rows)
        contact = np.where(np.linalg.norm(np.diff(tracks[start:end+1, :2], axis=0), axis=1) > 1.)[0]
        if not len(contact) or end-start-contact[-1] > .5*fps:
            continue
        reverse = _reverse(rows, end+1, stop, tracks[end], band, fps)
        if not reverse:
            continue
        # Interpolate *through* edge-on, preserving the centre at the turn.
        size = float(np.median(tracks[max(start, end-round(.39*fps)):end, 2]))
        for i, *xy in reverse:
            xy[2] = size
            tracks[i] = xy
        modes[end+1:reverse[-1][0]+1] = 2
        end = reverse[-1][0]
        tracks[start:end+1] = _smooth(tracks[start:end+1], fps, .044)
        # Only continue toward a boundary if the last observed movement
        # supports this. Long absences never interpolate through the table.
        velocity = (tracks[end, :2]-tracks[reverse[0][0], :2])/max(1, end-reverse[0][0])
        if np.linalg.norm(velocity) > .006*shape[0]:
            for i in range(end+1, min(stop, end+1+round(.22*fps))):
                tracks[i] = tracks[end]
                tracks[i, :2] += velocity*(i-end)*(1+(i-end)*.53)
                modes[i] = 3
                if np.any(abs(tracks[i, :2]-np.asarray(shape[::-1])*.5)
                          > np.asarray(shape[::-1])*.5+tracks[i, 2]):
                    break
    tracks[modes == 0] = np.nan
    return tracks, modes


def _panel(lines, rim, size, sign):
    x, y, _, _, theta = rim
    # Long parallel lines across the carton, above its moving front edge.
    near = (abs(lines[:, 3]) < 38) & (lines[:, 2] > size*.54)
    near &= (sign*(lines[:, 0]-x) > .07*size) & (sign*(lines[:, 0]-x) < 1.32*size)
    near &= (lines[:, 1] < y) & (lines[:, 1] > y-2.15*size)
    edges = lines[near]
    if len(edges) < 2:
        return
    top = edges[edges[:, 1].argmin()]
    low = edges[(abs(edges[:, 3]-top[3]) < 15) & (edges[:, 1] > top[1]+.55*size)]
    if len(low):
        bottom = low[low[:, 1].argmax()]
        return (top+bottom)*.5


def _box(rows, layout, width, sign, shape, fps):
    rim = layout[2]
    height, w = shape
    observations = np.full((len(rows), 5), np.nan)
    prior = np.array(rim[:2])
    static = 0
    for i, (layers, hands, lines) in enumerate(rows):
        found = next((o for o in layers[3] if abs(o[4]) > 53 and o[3] < width*.21
                      and .34*rim[2] < o[2] < 1.39*rim[2] and o[2] > o[3]*2.2
                      and math.dist(o[:2], prior) < .79*rim[2]), None)
        if not found:
            continue
        if math.dist(found[:2], rim[:2]) < .13*rim[2]:
            static += 1
        prior = np.array(found[:2])
        observations[i] = [*prior, found[2], found[3], _rim_angle(found)]
    if static < max(4, len(rows)*.11):
        return
    stable = np.where(observations[:, 2] > .86*rim[2])[0]
    if not len(stable):
        return
    base = np.median(observations[stable], axis=0)
    x, y, length, thickness, angle = base
    moved = np.flatnonzero((observations[:, 1] > y+.28*length) & (np.arange(len(rows)) > stable[0]))
    stripe = _smooth(observations, fps)
    u, _ = _axes(angle)
    centre = base[:2]+u*(sign*width*.5)
    output = np.repeat([[*centre, width, angle, 0.]], len(rows), axis=0)
    printed = np.zeros(len(rows), bool)
    if len(moved):
        first = max(stable[0], moved[0]-round(.38*fps))
        for i in range(first, len(rows)):
            reading = stripe[i]
            u, v = _axes(reading[4])
            centre = reading[:2]+u*(sign*width*.5)
            output[i] = [*centre, width, reading[4], 0.]
            if i < moved[0]:
                continue
            panel = _panel(rows[i][2], reading, width, sign)
            if panel is not None and reading[1]-panel[1] > .45*length:
                output[i] = [panel[0], panel[1], width*1.34, panel[3], 90.]
                printed[i] = True
        runs = _runs(printed, round(.27*fps), max(4, round(.18*fps)))
        if runs:
            start, end = max(runs, key=lambda r: r[1]-r[0])
            output[start:][~printed[start:]] = np.nan
            output[max(moved[0], start-round(.20*fps)):start] = np.nan
            output = _smooth(output, fps)
            output[start:, 1] += width*.10
    return output, float(length), int(static), int(printed.sum())


def _transfer(arms, rows, pack, box, placed, reaching, sign, height, fps):
    """Separate one arm's release/return from the later two-arm grasp.

    Only bridge a short interval delimited by a withdrawing hand at the
    smaller pack and a rising contour over the carton. Preserve weak shots.
    """
    release = {}
    lead = slice(3, 6) if sign > 0 else slice(0, 3)
    for start, stop in _runs(placed & ~reaching, 0, 1):
        end = stop+1
        if not start or end >= len(rows) or not reaching[end] or end-start > fps*.8:
            continue
        outgoing, incoming = [], []
        for j in range(max(0, start-round(fps*.25)), end):
            layers, hands, _ = rows[j]
            x, y, size = pack[j, :3]
            cx, cy, width = box[j, :3]
            if j <= start:
                for hx, hy, a, b, angle, _ in hands:
                    if not (-.25*size < sign*(hx-x) < size and a > .65*size and hy > y+.5*size):
                        continue
                    u, v = _axes(angle)
                    top = hy-.43*(a*abs(u[1])+b*abs(v[1]))
                    if top > y+.43*size:
                        outgoing.append((j, hx, top))
                        break
            if j >= start and len(layers) > 4:
                tips = [p for p in layers[4] if abs(p[0]-cx) < .57*width
                        and .33*width < p[1]-cy < 1.4*width and .19*width < p[2] < width]
                if tips:
                    tx, ty, _, _ = max(tips, key=lambda p: p[2]*p[3])
                    incoming.append((j, tx, ty))
        if (len(outgoing) < 2 or len(incoming) < max(3, round(.1*fps))
                or incoming[0][2]-incoming[-1][2] < .14*height
                or incoming[0][0] <= outgoing[-1][0]):
            continue
        out, back = outgoing[-1], incoming[0]
        span = back[0]-out[0]
        if span > .32*fps:
            continue
        # The pack can finish settling after the supporting arm has left.
        # Use a rolling release and lead the rising contour over the flap.
        ramp = max(2, round(.14*fps))
        first = max(0, outgoing[0][0]-ramp)
        last = min(len(arms)-1, end+ramp)
        knots = [[first, *arms[first, lead][:2]], *outgoing]
        if span > 1 and min(out[2], back[2]) > .66*height:
            # The measured tip is above the centre of the rectangular end
            # face. Allow the centre to clear the crop before returning.
            low = height+.53*pack[start, 2]
            knots.append([(out[0]+back[0])*.5, (out[1]+back[1])*.5, low])
        knots.extend(incoming)
        knots.append([last, *arms[last, lead][:2]])
        frames = np.arange(first, last+1)
        ts, xs, ys = np.asarray(knots).T
        elev = np.interp(frames, [first, out[0], back[0], last], [.10, .15, .34, arms[last, lead][2]])
        targets = np.c_[np.interp(frames, ts, xs), np.interp(frames, ts, ys), elev]
        for _ in range(max(1, round(.13*fps))):
            targets[1:-1] = targets[:-2]*.25+targets[1:-1]*.5+targets[2:]*.25
        arms[first:last+1, lead] = targets
        for j in range(first, start+1):
            t = max(0., 1.-(j-first)/min(ramp+1, start-first))
            release[j] = round(t*t*(3.-2.*t), 4)
    return release


def _hands(rows, pack, modes, box, shape, sign, fps):
    """Two wrist targets on the observed grip edges, or a free arm from a warm contour.

    Track in display order. A displaced wrist below the crop withdraws the
    whole original forearm; it is not an invented offscreen body action.
    """
    h, w = shape
    speed = np.linalg.norm(np.diff(pack[:, :2], axis=0, prepend=pack[:1, :2]), axis=1)
    rest = ((speed < .84) & (pack[:, 4] < 10) & (pack[:, 2] < .36*h))
    stops = _runs(rest, 1, max(6, round(.54*fps)))
    placed = np.zeros(len(rows), bool)
    for start, end in stops:
        if not start or not np.any(modes[:start]):
            continue
        placed[start:end+1] = True
        if np.any(box[end:, 4] > 30) and np.all(modes[end:] == 1):
            # Once stationary, the smaller pack is occluded by a newly lifted
            # carton. The latter's moving print cannot move the former.
            pack[start:] = np.median(pack[start:end+1], axis=0)
            placed[start:] = True
            break
    touches = []
    for i, (_, hands, _) in enumerate(rows):
        x, y, b, angle, pitch = box[i]
        touch = any(.76*b < sign*(x-p[0]) < 1.54*b and .32*b < p[1]-y < b and p[2] > .54*b for p in hands)
        touches.append(touch and (placed[i] or not modes[i]))
    reaching = np.zeros(len(rows), bool)
    for start, end in _runs(touches, round(.16*fps), max(3, round(.2*fps))):
        if np.any(box[end:, 4] > 20) and np.all(placed[start:]):
            reaching[start:] = True
        elif np.any(placed[start:end+1]):
            reaching[start:end+1] = True
    output = []
    for i, (_, hands, _) in enumerate(rows):
        cx, cy, b, a, turn = box[i]
        x, y, size, angle, pitch = pack[i]
        pts = []
        for side in (-1, 1):
            inside = side == sign
            off = (w*.5+side*.27*w, h*1.28, .15)
            if reaching[i]:
                u, v = _axes(a)
                ratio = turn/90
                # Near side flap and the front lip; after turning, grips
                # recede behind the lower corners of the displayed panel.
                dx = (-.16+.53*ratio) if inside else (-.93+.43*ratio)
                dy = (.50+.06*ratio) if inside else (.30+.23*ratio)
                p = box[i, :2]+b*(sign*dx*u+dy*v)
                pts.extend([*p, .30+.16*ratio])
            elif modes[i] and not placed[i] and (inside or (size > .38*h and modes[i] != 3)):
                u, v = _axes(angle)
                p = pack[i, :2]+size*(side*.54*u+(.14 if pitch < 120 else .24)*v)
                pts.extend([*p, float(np.clip(1.05-70./size, .16, .51))])
            elif inside:
                pts.extend(off)
            else:
                p = next((p for p in hands if (p[0]-w*.5)*side > -.02*w and p[1] > .56*h
                          and p[2] < h*.62 and (not modes[i] or (p[0]-x)*side > size*.48)), None)
                if p:
                    if not modes[i] and abs(p[0]-cx) < 1.63*b and p[1] < cy+b:
                        # A reaching palm on the near flap terminates at the
                        # projected edge, beyond the skin component's centre.
                        pts.extend([cx-sign*.92*b, cy+.38*b, .29])
                    else:
                        pts.extend([p[0]-side*.04*h, p[1]-.065*h, .115])
                else:
                    pts.extend([np.nan]*3)
        output.append(pts)
    values = np.asarray(output)
    free = 0 if sign > 0 else 3
    for start, end in _runs(~np.isfinite(values[:, free]), 0, round(fps*.43)+1):
        values[start:end+1, free:free+3] = [w*.5-sign*.24*w, h*1.28, .15]
    arms = _smooth(values, fps, .115)
    for _ in range(3):
        arms[1:-1] = arms[:-2]*.25+arms[1:-1]*.5+arms[2:]*.25
    release = _transfer(arms, rows, pack, box, placed, reaching, sign, h, fps)
    return arms, placed, reaching, release


def _solve(data, shot, observations):
    shape, layout, width, sign, rows = observations
    fps = data['fps']
    front = _front(rows, layout, shape, fps)
    carton = _box(rows, layout, width, sign, shape, fps)
    if not front or not carton:
        return
    box, depth, stationary, printed = carton
    pack, modes = _pack(rows, front, fps, shape)
    arms, placed, reaching, release = _hands(rows, pack, modes, box, shape, sign, fps)
    if not (np.isfinite(arms).all() and np.isfinite(pack[modes > 0]).all() and np.isfinite(box).all()):
        return
    first = shot['first']+1
    windows = {}
    review = set()
    for name, mask in [('front', modes == 1), ('reverse', modes == 2), ('out', modes == 0),
                       ('placed', placed), ('carton_grip', reaching), ('carton_face', box[:, 4] > 55)]:
        windows[name] = [[a+first, b+first] for a, b in _runs(mask, 0, 1)]
        for a, b in windows[name]:
            review.update([a, b])
    review.update([first+int(np.nanargmax(pack[:, 3])), first+int(np.nanargmin(pack[:, 3]))])
    anchors = []
    for i in range(len(rows)):
        anchors.append(dict(frame=first+i, pack=pack[i].round(3).tolist() if modes[i] else None,
                            carton=box[i].round(3).tolist(), arms=arms[i].round(4).tolist()))
        if i in release:
            anchors[-1]['pack_grip'] = release[i]
    lead = max(shot['stage_roles']['actors'], key=lambda r: r['last']-r['first'])
    return dict(schema=1, actor=lead['actor'], segment=lead['segment'], anchors=anchors,
                windows=windows, review_frames=sorted(review), raster=list(shape[::-1]),
                device=list(layout[0][:5]) if layout[0] else None,
                display=list(layout[1][:5]) if layout[1] else None, carton_depth=depth, side=sign,
                evidence=dict(stationary_rim=stationary, panel_pairs=printed, dual_grip=front[3],
                              accent_band=front[0], rim_hue=layout[2][-1],
                              accent_hue=(layout[2][-2]+(35, 90, 145)[front[0]]) % 180, overhead=True))


def prepare(data, shot, info, cancel):
    if not _eligible(data, shot, info or {}):
        return False
    cancel()
    observations = _read(data, shot, cancel)
    result = _solve(data, shot, observations) if observations else None
    if result:
        shot['tabletop'] = result
        return True
    return False


def install(scene, shot, actors, cam, w, h, fps):
    from . import previs_tabletop_scene
    return previs_tabletop_scene.install(scene, shot, actors, cam, w, h, fps)
