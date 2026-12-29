"""Measure dialogue cutaways in the worker, then fit the generated FK cast and set.

All image measurements use local, zero-based source exposures. Blender is only
imported by the installation pass. Missing or ambiguous tracks stay untouched.
"""

import math
import re
from pathlib import Path

import numpy as np

if __package__:
    from .previs_prop_fit import smooth, sparse
else:
    from previs_prop_fit import smooth, sparse


def _hints(view):
    layout = view.get('layout') or {}
    check = (view.get('video_check') or {}).get('layout') or {}
    landmarks = {str(v).lower() for row in (layout, check) for v in row.get('landmarks') or ()}
    text = ' '.join([str(x.get('description') or '') for x in view.get('entities') or ()]
                    + [str(item) for key in ('subjects', 'held_items')
                       for x in view.get(key) or () for item in x.get('actions') or ()])
    return landmarks, text.lower()


def _split_cast(rows, actors):
    """Require recurring independent role and set evidence, not a clothing match."""
    used = {str(a['id']) for a in actors}
    used.update(str(a.get('color_id')) for a in actors)
    for identity in sorted({str(a['id']) for a, _, _ in rows}):
        entries = [(a, desc, place) for a, desc, place in rows if str(a['id']) == identity]
        young = [(a, place) for a, desc, place in entries
                 if re.search(r'\b(child|boy|girl|kid)\b', desc)]
        adults = [a for a, desc, _ in entries if re.search(r'\b(woman|man|adult)\b', desc)]
        if (len(young) < 2 or not adults or any(a is b for a, _ in young for b in adults)
                or not set.intersection(*(p for _, p in young))):
            continue
        new = str(max([int(x) for x in used if x.isdecimal()] + [0]) + 1)
        used.add(new)
        for actor, _ in young:
            actor['dialogue_prior_identity'] = identity
            actor['id'] = actor['color_id'] = new
            actor.pop('display_color_id', None)


def _fill(values, good, fps):
    at = np.flatnonzero(good)
    if (len(at) < max(5, len(values)*.58) or at[0] > fps*.22
            or len(values)-1-at[-1] > fps*.22 or np.max(np.diff(at)) > fps*.36):
        return None
    t = np.arange(len(values))
    return smooth(np.stack([np.interp(t, at, v[at]) for v in values.T], 1), .055*fps)


def _edge(box, pose, partner, wh, fps):
    """Separate a clipped listener from a measured speaker, including a turn to profile."""
    w, h = wh
    if len(pose) < .62*fps or np.any(pose[:, 7:11, 2] > .47) or np.any(pose[:, 13:, 2] > .5):
        return None
    side = 1 if np.median(box[:, 0]) < w/2 else -1
    gap = box[:, 0] if side == 1 else w-box[:, 2]
    span = box[:, 2]-box[:, 0]
    cut = ((gap < .026*w) & (box[:, 1] < .1*h) & (box[:, 3] > .91*h)
           & (span > .125*w) & (span < .48*w))
    ears = pose[:, 3:5, 1].mean(1)
    eyes = pose[:, 1:3, :2].mean(1)
    shoulder = pose[:, 5:7]
    rise = shoulder[:, :, 1].mean(1)-eyes[:, 1]
    speaker = ((partner[:, 1:3, 2].min(1) > .64) & (partner[:, 7:11, 2].max(1) > .54)
               & (np.ptp(partner[:, 1:3, 0], axis=1) > .048*h)
               & (side*(partner[:, 0, 0]-pose[:, 0, 0]) > .26*w))
    if cut.mean() < .84 or speaker.mean() < .73:
        return None
    good = (cut & (pose[:, :3, 2].max(1) > .54) & (shoulder[:, :, 2].max(1) > .27)
            & (np.ptp(shoulder[:, :, 0], axis=1) < .22*h)
            & (rise > .27*h) & (rise < .88*h) & (eyes[:, 1] < .49*h))
    # Near the edge the far ear often belongs to the crop border. Use both
    # measured collar height and the shoulder outline to bound the hidden head.
    size = np.clip(.72*1.12*rise+.28*span, .44*h, .84*h)
    size = .42*size+.58*np.median(size)
    x = pose[:, 0, 0]-side*.445*size
    y = .65*eyes[:, 1]+.35*ears-.035*size
    turn = np.clip(np.ptp(pose[:, 1:3, 0], axis=1)/size*6., 0., 1.)
    measured = _fill(np.column_stack((x, y, size, turn)), good, fps)
    if measured is not None:
        return dict(side=side, samples=measured.round(3).tolist())


def _quiet_sides(pose, height, fps):
    """Only a tight portrait with missing forearms, never a visible raised wrist."""
    if len(pose) < .6*fps or np.any(pose[:, 13:, 2] > .48):
        return []
    eyes = pose[:, 1:3]
    close = ((eyes[:, :, 2].min(1) > .66) & (np.ptp(eyes[:, :, 0], axis=1) > .07*height)
             & (pose[:, 5:7, 1].mean(1) > .52*height))
    if close.mean() < .82:
        return []
    quiet = []
    for i, side in enumerate(('left', 'right')):
        elbow, wrist = pose[:, 7+i], pose[:, 9+i]
        if (np.any((wrist[:, 2] > .4) & (wrist[:, 1] < .94*height))
                or np.any((elbow[:, 2] > .42) & (elbow[:, 1] < .8*height))):
            continue
        if ((wrist[:, 2] < .34) | (wrist[:, 1] > .96*height)).mean() > .88:
            quiet.append(side)
    return quiet


def _shaft(image, wrist, across):
    """Look for two opposite gradient edges of a thin shaft ending at the hand."""
    import cv2
    h, w = image.shape[:2]
    x, y = wrist
    radius = min(.46*h, .78*across)
    lo = np.maximum([0, 0], np.floor([x-radius, y-radius])).astype(int)
    hi = np.minimum([w, h], np.ceil([x+radius, y+.1*radius])).astype(int)
    crop = image[lo[1]:hi[1], lo[0]:hi[0]]
    if min(crop.shape[:2]) < 15:
        return None
    lines = cv2.createLineSegmentDetector().detect(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY))[0]
    if lines is None:
        return None
    pair = lines.reshape(-1, 2, 2)+lo
    delta = pair[:, 1]-pair[:, 0]
    length = np.linalg.norm(delta, axis=1)
    keep = (length > .11*radius) & (np.abs(delta[:, 1]) > .39*length)
    pair, delta, length = pair[keep], delta[keep], length[keep]
    if not len(pair):
        return None
    unit = delta/length[:, None]
    best, result = -1., None
    for j in np.flatnonzero(length > .22*radius):
        sign = 1 if delta[j, 1] > 0 else -1
        a, b = pair[j, ::sign]
        v = sign*unit[j]
        others = np.flatnonzero(unit@unit[j] < -.995)
        for k in others:
            c, d = pair[k, ::sign]
            side = np.array([-v[1], v[0]])
            shift = (d-a)@side
            if not .009*radius < abs(shift) < .057*radius:
                continue
            start, stop = (d-a)@v, (c-a)@v
            overlap = min(length[j], stop)-max(0., start)
            if overlap < .12*radius or abs(start) > .18*radius:
                continue
            top = a+min(0., start)*v+side*shift*.5
            bottom = a+max(length[j], stop)*v+side*shift*.5
            distance = np.linalg.norm(wrist-bottom)
            if (distance > .53*radius or abs(wrist[1]-bottom[1]) > .26*radius
                    or wrist[1]-top[1] < .21*radius):
                continue
            score = overlap+.6*np.linalg.norm(top-bottom)-.4*distance
            if score > best:
                best, result = score, np.r_[top, bottom]
    return result


def _writing(images, pose, hand, wh, fps):
    """A language hint is insufficient without sustained shaft and wrist evidence."""
    side = int(hand == 'right')
    across = np.median(np.ptp(pose[:, 5:7, 0], axis=1))
    wrist = pose[:, 9+side]
    if across < .18*wh[0] or (wrist[:, 2] > .64).mean() < .7:
        return None
    lines = np.zeros((len(pose), 4))
    for i, frame in images:
        if wrist[i, 2] > .5:
            row = _shaft(frame, wrist[i, :2], across)
            if row is not None:
                lines[i] = row
    delta = lines[:, 2:]-lines[:, :2]
    length = np.linalg.norm(delta, axis=1)
    good = length > .13*across
    if good.sum() < 5:
        return None
    direction = delta/np.maximum(length[:, None], 1.)
    good &= (direction@np.median(direction[good], axis=0)) > .84
    if not good.any():
        return None
    span = np.quantile(length[good], .8)
    good &= np.abs(length-span) < .16*across
    # The last visible edge is often just the sleeve. Keep the physical shaft
    # length through a partial occlusion, without flattening its angular stroke.
    lines[:, 2:] = lines[:, :2]+direction*span
    samples = _fill(lines, good, fps)
    if samples is None:
        return None
    scale = np.ptp(pose[:, 3:5, 0], axis=1)
    upper = pose[:, 1:3, :2].mean(1)
    face = np.column_stack((upper[:, 0], upper[:, 1]-.13*scale, scale))
    head = _fill(face, (pose[:, 1:5, 2].min(1) > .55) & (scale > wh[1]*.13), fps)
    if head is None:
        return None
    return dict(hand=hand, shafts=samples.round(3).tolist(), measured=int(good.sum()),
                face=head.round(3).tolist(), limbs=smooth(pose[:, 7:11, :2], .07*fps).round(3).tolist())


def _wave(pose, height, fps):
    """A cropped greeting: one hand stays on a strap while the other rises and drops."""
    if len(pose) < fps or np.any(pose[:, 13:, 2] > .5):
        return None
    for index, hand in enumerate(('left', 'right')):
        wrist, hold = pose[:, 9+index], pose[:, 10-index]
        if ((hold[:, 2] > .6).mean() < .82 or np.ptp(hold[:, 1]) > .22*height
                or (pose[:, 0, 2] > .75).mean() < .9):
            continue
        raised = np.flatnonzero((wrist[:, 1] < pose[:, 5+index, 1]) & (wrist[:, 2] > .68))
        if (len(raised) < .10*fps or not raised[0] > .25*fps
                or raised[-1] > len(pose)-.25*fps
                or min(np.median(wrist[:raised[0], 1]), np.median(wrist[raised[-1]:, 1])) < .81*height):
            continue
        return hand


def _machine(image, actor_x):
    """Find a tall appliance with separate fascia and lower vertical rails."""
    import cv2
    h, w = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    lines = cv2.createLineSegmentDetector().detect(gray)[0]
    if lines is None:
        return None
    edges = []
    turn = actor_x < .5
    for pair in lines.reshape(-1, 2, 2):
        a, b = sorted(pair, key=lambda p: p[1])
        dy = b[1]-a[1]
        if not .113*h < dy < .54*h or abs(b[0]-a[0]) > dy*.055:
            continue
        x = (a[0]+b[0])/(2*w)
        if (x-actor_x)*(1 if turn else -1) > .065:
            edges.append((1.-x if turn else x, a[1]/h, b[1]/h))
    columns = []
    for x, top, middle in edges:
        if not .08 < top < .37 or not .135 < middle-top < .35:
            continue
        if any(abs(x-u) < .04 and .0 < v-middle < .115 and z > .65 for u, v, z in edges):
            columns.append((x, top, middle))
    if not columns:
        return None
    x, top, middle = min(columns)
    width = 1.64*(middle-top)*h/w
    if max(columns)[0]-x > width*.7:
        width = min(width*1.12, max(columns)[0]-x)
    x += .5*width
    return np.array([1.-x if turn else x, top, width, middle-top])


def _grinder_side(stills, panel, actor_x):
    import cv2
    x, top, width, height = panel
    side = -1 if actor_x > x else 1
    matched = 0
    for _, image in stills:
        h, w = image.shape[:2]
        radius = .164*width*w
        def tone(dx, dy, fraction):
            u, v = (x+side*dx*width)*w, (top+dy*height)*h
            r = radius*fraction
            l, t, a, b = math.floor(u-r), math.floor(v-r), math.ceil(u+r), math.ceil(v+r)
            if l < 0 or t < 0 or a > w or b > h or r < 2:
                return float('nan')
            yy, xx = np.ogrid[t:b, l:a]
            disk = (xx-u)**2+(yy-v)**2 < r**2
            gray = cv2.cvtColor(image[t:b, l:a], cv2.COLOR_BGR2GRAY)
            return float(np.median(gray[disk]))
        knob, post, outer = tone(.77, .75, .72), tone(.68, .28, .34), tone(1.1, .75, .72)
        matched += knob < 85 and outer-knob > 60 and outer-post > 45
    return side if matched >= 2 and 2*matched > len(stills) else 0


def _screen(image):
    """Verify a large framed display by four independent border segments."""
    import cv2
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    raw = cv2.HoughLinesP(cv2.Canny(gray, 60, 140), 1, np.pi/360, max(35, round(.19*h)),
                          minLineLength=.35*h, maxLineGap=.078*h)
    if raw is None:
        return None
    horiz, vert = [], []
    for x, y, u, v in raw[:, 0].astype(float):
        if abs(x-u) > .44*w and abs(y-v) < .28*abs(x-u):
            horiz.append(((x+u)/2, (y+v)/2, (y-v)/(x-u)))
        if abs(y-v) > .54*h and abs(x-u) < .13*abs(y-v):
            vert.append(((x+u)/2, (y+v)/2, (x-u)/(y-v)))
    if min(len(horiz), len(vert)) < 2:
        return None
    left, right = min(vert), max(vert)
    top, base = min(horiz, key=lambda x: x[1]), max(horiz, key=lambda x: x[1])
    if right[0]-left[0] < .44*w or base[1]-top[1] < .33*h:
        return None
    corners = []
    for x, y, m in (top, base):
        for u, v, n in (left, right):
            px = (u+n*(y-v-m*x))/(1.-m*n)
            corners.append((px/w, (y+m*(px-x))/h))
    return np.asarray(corners)


def _table_edge(image, wrists):
    """Find a table corner where a horizontal hand support meets a receding edge."""
    import cv2
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    raw = cv2.HoughLinesP(cv2.Canny(gray, 55, 135), 1, np.pi/360, max(19, round(.052*h)),
                          minLineLength=.07*h, maxLineGap=.02*h)
    if raw is None:
        return None
    hand = wrists.mean(0)
    flats, sides = [], []
    for ends in raw[:, 0].reshape(-1, 2, 2).astype(float):
        p, q = sorted(ends, key=lambda p: p[1])
        dx, dy = q-p
        if (p[1] < hand[1]-.025*h or p[1] > hand[1]+.09*h
                or abs(p[0]-hand[0]) > .29*w):
            continue
        if abs(dx) > .07*h and dy < .14*abs(dx):
            flats.append((p, q))
        if .07*h < dy < .33*h and .45*dy < abs(dx) < 2.1*dy and dx*(p[0]-hand[0]) < 0:
            sides.append((p, q))
    for p, q in sorted(sides, key=lambda line: line[0][1]):
        if any(min(np.linalg.norm(a-p), np.linalg.norm(b-p)) < .13*w
               and abs(a[1]-p[1]) < .028*h for a, b in flats):
            return np.array((p[0], p[1], q[0], q[1]))/[w, h, w, h]
    return None


def _pane(image, x, side):
    import cv2
    # Align the writer on the left for scoring only. A bright pane, a
    # vertical jamb and an adjoining dark horizontal sill must agree.
    if side == 1:
        image = image[:,::-1]
        x = 1.-x
    if not .14<x<.48:
        return None
    gray = cv2.cvtColor(cv2.resize(image,(640,360)),cv2.COLOR_BGR2GRAY).astype(float)
    cut = int(max(.32,x+.10)*640)
    wall = np.median(gray[3:70],axis=0)
    strength = np.convolve(wall,np.ones(8)/8.,mode='same')
    edge = (np.roll(strength,-5)-np.roll(strength,5))
    left, right = cut+37, min(524,cut+194)
    jamb = left+int(np.argmax(edge[left:right]))
    if edge[jamb] < 37.:
        return None
    panel = gray[111:216,max(0,jamb-46):min(601,jamb+62)]
    delta = np.mean((panel[3:]-panel[:-3]),axis=1)
    pos = 112+int(np.argmax(abs(delta)))
    if np.max(abs(delta))<9.:
        return None
    street = np.median(gray[48:205,:max(24,int(640*x)-88)],axis=1)
    # The transverse frame is nearly black against the outside light.
    contrast = (street[:-26]+street[26:])*.5-street[13:-13]
    bar = int(np.argmax(contrast))+61
    if contrast.max()<14.:
        return None
    return np.array([jamb/640.,pos/360.,bar/360.])


def _cup(image, x, side):
    """Look for a short, elliptical rim above a cropped vessel on the far side of the desk."""
    import cv2
    if side == 1:
        image = image[:,::-1]
        x = 1.-x
    gray = cv2.cvtColor(cv2.resize(image,(640,360)),cv2.COLOR_BGR2GRAY)
    offset = int(min(.79,x+.22)*640)
    area = gray[283:,offset:535].astype(float)
    rim = area[8:-12]-area[:-20]
    contrast = (rim>42.).astype('uint8')
    contours = cv2.findContours(contrast,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
    candidates = []
    for contour in contours:
        left,y,w,h = cv2.boundingRect(contour)
        if 35<=w<=94 and 4<=h<.42*w and y>=8:
            candidates.append((w,left+.5*w+offset,291+y+h*.45))
    if candidates:
        width,u,v = max(candidates)
        return np.array([u/640.,v/360.,width/640.])


def _outside(people, writer, listener, wh, fps):
    """An intermittently visible background head must stay beyond the window."""
    result = []
    for person in people:
        if person['segment'] in (writer['segment'], listener['segment']):
            continue
        k = person['pose']
        if len(k)!=len(writer['face']):
            continue
        ears = k[:, 3:5, :2]
        span = np.linalg.norm(ears[:, 0]-ears[:, 1],axis=1)
        shoulders = abs(k[:, 5, 0]-k[:, 6, 0])
        side = listener['side']
        x = k[:, 0, 0]
        good = ((k[:, 0, 2]>.52) & (k[:, 5:7, 2].min(1)>.48)
                & (span>.027*wh[0]) & (shoulders>span) & (shoulders<.18*wh[0])
                & (span<.56*np.median(np.asarray(writer['face'])[:, 2]))
                & ((x/wh[0]-.5)*side>.19) & (k[:, 13:, 2].max(1)<.45))
        ticks = np.flatnonzero(good)
        if len(ticks)<max(5,.45*fps):
            continue
        head = .38*k[:, 0, :2]+.62*ears.mean(1)
        samples = np.column_stack([np.interp(np.arange(len(k)), ticks, c[ticks]) for c in head.T])
        samples = smooth(samples,.093*fps)
        width = np.full(len(k),np.median(span[good])*1.08)
        result.append(dict(segment=person['segment'], samples=np.column_stack((samples,width)).round(3).tolist()))
    return result


def _obscured_head(stills, samples):
    """Measure the near sash only if it actually runs through the tracked face."""
    import cv2
    bars = []
    for i, frame in stills:
        x, y, size = samples[i]
        h, w = frame.shape[:2]
        radius = int(.5*size)
        x, y = round(x), round(y)
        if radius < 6 or min(x, w-x) < radius or min(y, h-y) < 2*radius:
            continue
        strip = frame[y-2*radius:y+radius, x-radius:x+radius]
        rows = np.median(cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY), axis=1)
        # A dark run between two brighter areas, narrower than the head.
        mask = rows < min(55., .53*np.percentile(rows, 80))
        edges = np.diff(np.r_[0, mask, 0])
        for a,b in zip(np.flatnonzero(edges==1), np.flatnonzero(edges==-1)):
            if (a >= radius*.42 and b < 2.35*radius and .1*radius < b-a < radius
                    and min(np.median(rows[a//2:a]), np.median(rows[b:b+radius//2])) > rows[a:b].mean()+25):
                bars.append((y-2*radius+(a+b)*.5)/h)
                break
    if len(bars) >= 2 and len(bars)*2 > len(stills) and np.ptp(bars) < .04:
        return float(np.median(bars))


def _matching_patch(before, after):
    # Require actual textured image evidence in both halves. A stationary
    # horizontal rail by itself should not be able to extend an actor track.
    if before.shape != after.shape or not before.size:
        return False
    for a,b in zip(np.array_split(before,2), np.array_split(after,2)):
        if min(a.std(), b.std()) < 10 or np.mean(abs(a.astype(float)-b)) > 32:
            return False
        if np.corrcoef(a.ravel(), b.ravel())[0,1] < .68:
            return False
    return True


def _continue_outside(actor, witness, count, fps, frames, folder):
    """Bridge only short leading or trailing misses behind a verified window.
    Keep tracking caches untouched. The observed segment is never overwritten.
    """
    import cv2
    with np.load(actor['data'], allow_pickle=False) as src:
        arrays = dict(src)
    indices = arrays.pop('indices')
    if (len(indices) < max(5, .45*fps) or np.any(np.diff(indices)!=1)
            or any(len(v) != len(indices) for v in arrays.values())):
        return
    first, last = int(indices[0]), int(indices[-1])
    if not (0 <= first <= last < count):
        return
    gaps = first, count-1-last
    if not any(0 < n <= .5*fps for n in gaps):
        return
    samples = np.array(witness['samples'])
    width = np.median(samples[:,2])
    if np.linalg.norm(np.ptp(samples[:,:2], axis=0)) > .35*width:
        return
    # Test the missing exposures against their closest measured neighbour.
    needed = set()
    if 0 < gaps[0] <= .5*fps:
        needed.update(range(first+1))
    if 0 < gaps[1] <= .5*fps:
        needed.update(range(last,count))
    patches = {}
    for i, frame in frames(needed):
        x,y,size = np.round(samples[i]).astype(int)
        r = size//2
        if r < 6 or min(x,y,frame.shape[0]-y,frame.shape[1]-x) < r:
            return
        patches[i] = cv2.cvtColor(frame[y-r:y+r,x-r:x+r],cv2.COLOR_BGR2GRAY)
    if set(patches) != needed:
        return
    lead = first if first in patches and all(_matching_patch(patches[i], patches[first]) for i in range(first)) else 0
    tail = gaps[1] if last in patches and all(_matching_patch(patches[i], patches[last]) for i in range(last+1,count)) else 0
    if not lead and not tail:
        return
    extended = {key:np.pad(value, [(lead,tail)]+[(0,0)]*(value.ndim-1),mode='edge')
                for key,value in arrays.items()}
    out = Path(folder)/('dialogue-exterior-'+str(int(witness['segment']))+'.npz')
    np.savez_compressed(out, indices=np.arange(first-lead,last+tail+1,dtype=indices.dtype), **extended)
    actor['data'] = str(out)
    witness['edge_extension'] = [lead,tail]


def _consistent(images, measure):
    samples = [v for i, image in images if (v := measure(i, image)) is not None]
    if len(samples) < 2:
        return None
    target = np.median(samples, 0)
    if sum(np.max(np.abs(s-target)) < .065 for s in samples) < 2:
        return None
    return target.round(5).tolist()


def _track_box(tracks, entry, wh, fps):
    if len(entry['tracks']) != 1:
        return None
    track = next((r for r in tracks.get('tracks', ()) if str(r['id']) in entry['tracks']), {})
    runs = track.get('runs', ())
    if len(runs) != 1 or not runs[0].get('boxes'):
        return None
    run = runs[0]
    t = np.rint(np.arange(len(entry['pose']))*tracks['fps']/fps).astype(int)-run['first']
    box = np.asarray(run['boxes'], float)
    if t[0] < -1 or t[-1] > len(box):
        return None
    size = [tracks.get(k) or v for k, v in zip(('width', 'height'), wh)]
    return box[np.clip(t, 0, len(box)-1), :4]*np.tile(np.asarray(wh)/size, 2)


def _face(pose, fps):
    eyes, ears = pose[:, 1:3], pose[:, 3:5]
    center = .59*eyes[:, :, :2].mean(1)+.41*ears[:, :, :2].mean(1)
    span = np.maximum(np.ptp(ears[:, :, 0], axis=1), np.abs(pose[:, 0, 0]-center[:, 0])*2.)
    center[:, 1] -= .12*span
    result = _fill(center, (eyes[:, :, 2].max(1) > .65) & (ears[:, :, 2].max(1) > .58), fps)
    if result is not None:
        return result.round(3).tolist()


def _wide_evidence(people, tracks, person, edge, wh, fps):
    """A border guest need not expose a head. Reject a face borrowed from the
    opposite diner by checking the guest's own crop throughout the shot."""
    table = dict(segment=person['segment'], edge=edge)
    guests, reaches = [], []
    for other in people:
        if other is person:
            continue
        k = other['pose']
        box = _track_box(tracks, other, wh, fps)
        if box is None:
            continue
        w, h = wh
        inner = box[:, 2] if edge[0] < .5 else w-box[:, 0]
        gap = box[:, 0] if edge[0] < .5 else w-box[:, 2]
        lower = ((gap < .02*w) & (inner < .32*w) & (inner > .07*w) &
                 (box[:, 1] > .36*h) & (box[:, 3] > .91*h) &
                 (k[:, 0, 1] < box[:, 1]) & (k[:, 7:9, 2].max(1) > .42))
        if lower.mean() > .75 and np.ptp(inner[lower]) < .11*w:
            arm = int(np.median(k[:, 8, 2]) > np.median(k[:, 7, 2]))
            outline = np.column_stack((inner, box[:, 1], k[:, 7+arm, :2], k[:, 9+arm, :2]))
            guests.append(dict(segment=other['segment'], side=1 if edge[0] < .5 else -1,
                               outline=smooth(outline, .1*fps).round(2).tolist()))
        else:
            # A standing participant who reaches across the measured edge.
            inside = k[:, 9:11, 0] < edge[0]*w if edge[0] < .5 else k[:, 9:11, 0] > edge[0]*w
            above = (k[:, 9:11, 1] > h*edge[1]*.72) & (k[:, 9:11, 1] < h*edge[1]*1.12)
            moving = np.any(inside & above & (k[:, 9:11, 2] > .63), axis=1)
            if (moving.mean() > .12 and np.median(box[:, 3]-box[:, 1]) > .65*h
                    and (k[:, 15:, 2].max(1) > .54).mean() < .08):
                face = _face(k, fps)
                if face is not None:
                    reaches.append(dict(segment=other['segment'], face=face))
    if len(guests) == 1:
        table['guest'] = guests[0]
    if len(reaches) == 1:
        table['reaching'] = reaches[0]
    return table


def _pair_returns(shots):
    """Only join an otherwise isolated, face-occluded table guest to a repeated
    reverse with the same diner and no competing partner."""
    def actor(shot, sample):
        return shot['actors'][sample['segment']]
    for index, shot in enumerate(shots):
        table = shot.get('table_dialogue', {}).get('table') or {}
        if not table.get('guest'):
            continue
        guest = actor(shot, table['guest'])
        opposite = actor(shot, table)
        pairs = []
        for target in shots[index+1:]:
            evidence = target.get('table_dialogue') or {}
            if not evidence.get('listener') or not evidence.get('writing'):
                continue
            if actor(target, evidence['listener'])['id'] != opposite['id']:
                continue
            pairs.append(actor(target, evidence['writing']))
        if (len(pairs) < 2 or len({p['id'] for p in pairs}) != 1
                or any(a['id'] == pairs[0]['id'] for a in shot['actors'])
                or any(a is not guest and a['id'] == guest['id'] for s in shots for a in s['actors'])):
            continue
        guest['dialogue_prior_identity'] = guest['id']
        guest['id'] = pairs[0]['id']
        guest['color_id'] = pairs[0].get('color_id', pairs[0]['id'])


def collect(data, folder, cancel, retake=None):
    if data.get('motion_profile') != 'SIMPLIFIED' or data.get('block_model') != 'REFERENCE':
        return []
    views = (data.get('scene_continuity') or {}).get('performance_candidates') or {}
    semantics = {str(v['shot']): v for v in views.get('shots') or ()}
    if not semantics or data.get('held_prop_mode', 'AUTO') != 'AUTO':
        return []
    if __package__:
        from . import previs_prop_observation as obs
    else:
        import previs_prop_observation as obs
    wh = data['width'], data['height']
    fps = data['fps']
    rows, records = [], []
    for shot in data['shots']:
        sid = str(shot['id'])
        if retake is not None and str(retake) != sid:
            continue
        view = semantics.get(sid, {})
        layout = view.get('layout') or {}
        if (not view or layout.get('camera') not in ('static', 'unknown')
                or view.get('vehicle_view') or shot.get('contact_groups') or shot.get('near_seats')
                or shot.get('grasp_segments') or shot.get('driving_interior')):
            continue
        cancel()
        marks, text = _hints(view)
        part = Path(folder)/f'shot-{int(sid):02d}'
        actors = shot.get('actors') or []
        people = list(obs._people(shot, part, wh))
        tracks = obs._read_json(part/'people.json')
        count = shot['end']-shot['first']
        records_here = {}

        def images(all_frames=False):
            at = set(range(count)) if all_frames else {int(i) for i in np.linspace(0, count-1, 6)}
            return obs._images(data, shot['first'], at, cancel)

        if not actors and marks & {'television', 'tv', 'tv screen', 'monitor'}:
            bounds = _consistent(images(), lambda i, image: _screen(image))
            if bounds:
                records_here['display'] = bounds
        principal = [str(e.get('description', '')).lower() for e in view.get('entities') or ()
                     if e.get('role') == 'principal']
        if people and len(principal) == 1:
            coverage = []
            for person in people:
                box = _track_box(tracks, person, wh, fps)
                if box is not None:
                    coverage.append((np.median((box[:, 2]-box[:, 0])*(box[:, 3]-box[:, 1])), person['segment']))
            coverage.sort(reverse=True)
            if coverage and (len(actors) == 1 or
                             len(coverage) > 1 and coverage[0][0] > coverage[1][0]*1.55):
                rows.append((actors[coverage[0][1]], principal[0], marks))

        writing = bool(re.search(r'\b(pencil|pen|stylus)\b', text))
        tabletop = 'table' in marks or 'desk' in marks or 'at table' in text
        hands = {i['hand'] for i in view.get('held_items') or () if i.get('hand') in ('left', 'right')
                 and re.search(r'\b(pencil|pen|stylus)\b', str(i.get('actions', '')).lower())}
        if writing and tabletop and len(hands) == 1 and people:
            person = max(people, key=lambda p: p['salience'])
            sample = _writing(images(True), person['pose'], next(iter(hands)), wh, fps)
            if sample:
                sample['segment'] = person['segment']
                records_here['writing'] = sample
        if tabletop and layout.get('framing') == 'wide' and len(people) >= 2:
            candidates = []
            for p in people:
                k = p['pose']
                hands_on_surface = ((k[:, 9:11, 2].min(1) > .54) &
                                    (np.ptp(k[:, 9:11, 1], axis=1) < .064*wh[1]) &
                                    (np.ptp(k[:, 9:11, 0], axis=1) > .045*wh[0]))
                if hands_on_surface.mean() > .6:
                    candidates.append(p)
            if len(candidates) == 1:
                person = candidates[0]
                edge = _consistent(images(), lambda i, image: _table_edge(image, person['pose'][i, 9:11, :2]))
                if edge:
                    records_here['table'] = _wide_evidence(people, tracks, person, edge, wh, fps)
                    if __package__:
                        from . import previs_table_background as background
                    else:
                        import previs_table_background as background
                    extra = background.collect(shot, people, records_here['table'], images, wh, fps)
                    if extra:
                        records_here['table']['background'] = extra
        for person in people:
            segment, pose = person['segment'], person['pose']
            actor = actors[segment]
            if any(actor.get(k) for k in ('support', 'schematic', 'hand_supports', 'edge_framing',
                                          'interaction_heads', 'travel_garment', 'occluded_passer')):
                continue
            if len(people) >= 2 and (tabletop or re.search(r'\b(talking|talks|listening)\b', text)):
                box = _track_box(tracks, person, wh, fps)
                others = [p for p in people if p['segment'] != segment]
                partner = max(others, key=lambda p: p['salience'])
                edge = _edge(box, pose, partner['pose'], wh, fps) if box is not None else None
                if edge:
                    records_here['listener'] = dict(segment=segment, **edge)
            if len(actors) != 1 or layout.get('angle') != 'level':
                continue
            gesture = _wave(pose, wh[1], fps) if 'backpack' in text else None
            quiet = _quiet_sides(pose, wh[1], fps) if (not view.get('held_items') and
                    re.search(r'\b(looking|talking|smiling|listening|eyes)\b', text)) else []
            if gesture or quiet:
                head = _face(pose, fps)
                if head:
                    records_here['portrait'] = dict(segment=segment, face=head, quiet=quiet, wave=gesture)
                    if gesture:
                        records_here['portrait']['limbs'] = smooth(pose[:, 7:11, :2], .029*fps).round(3).tolist()
        if 'writing' in records_here and 'listener' in records_here and 'window' in marks:
            sample = records_here['writing']
            x = float(np.median(np.asarray(sample['face'])[:, 0]))/wh[0]
            side = records_here['listener']['side']
            stills = list(images())
            pane = _consistent(stills, lambda i, image: _pane(image, x, side))
            if pane:
                sample['window'] = pane
                sample['outside'] = _outside(people, sample, records_here['listener'], wh, fps)
                for witness in sample['outside']:
                    bar = _obscured_head(stills, witness['samples'])
                    if bar is None or abs(bar-pane[2]) > .11:
                        continue
                    sample['measured_bar'] = bar
                    _continue_outside(actors[witness['segment']], witness, count, fps,
                                      lambda at: obs._images(data, shot['first'], at, cancel), part)
                    # A partially hidden face biases the nose down. Fit the
                    # crown without shifting subjects clear of the transom.
                    for row in witness['samples']:
                        row[1] += float(np.clip(bar*wh[1]-row[1], -.30*row[2], .30*row[2]))

                cup = _consistent(stills, lambda i, image: _cup(image, x, side))
                if cup:
                    sample['cup'] = cup
        if marks & {'coffee machine', 'espresso machine', 'coffee maker'} and len(people) == 1:
            stills = list(images())
            panel = _consistent(stills, lambda i, image: _machine(image, people[0]['x']))
            if panel:
                side = _grinder_side(stills, panel, people[0]['x'])
                records_here['counter'] = dict(segment=people[0]['segment'], panel=panel, grinder_side=side)
        if records_here:
            shot['table_dialogue'] = records_here
            records.append(dict(shot=sid, observed=list(records_here)))
    if retake is None and not any(data.get('cast_signature') or ()):
        _split_cast(rows, [a for s in data['shots'] for a in s.get('actors', ())])
        _pair_returns(data['shots'])
    return records


def _stock(scene, shot, sample):
    from .previs_prop_scene import _carrier
    actor = shot['actors'][sample['segment']]
    rig = _carrier(scene, shot, dict(actor=actor['id'], first=shot['first']+1, last=shot['end']))
    if (rig.parent or rig.constraints or rig.get('octap_custom_character')
            or rig.get('octap_block_preset') != 'REFERENCE' or not rig.animation_data
            or not rig.animation_data.action or not rig.get('octap_previs_head_width')):
        raise ValueError('Expected a generated reference rig')
    return rig


def _position(scene, rig, camera, frames, samples, wh):
    """Apply the measured centre in camera coordinates after floor fitting.

    The generated object offset accounts for both the existing actor motion
    and the moving camera. Leave the rig's scale and FK rest lengths unchanged.
    """
    from .previs_stage_scene import _head, _pixel_focal, _ray
    offsets = []
    for f, row in zip(frames, samples):
        scene.frame_set(f)
        head = _head(rig)
        depth = -(camera.matrix_world.inverted() @ head).z
        if len(row) > 2:
            depth = _pixel_focal(scene, camera, wh[0])*rig['octap_previs_head_width']/row[2]
        if not .2 < depth < 30.:
            return False
        point = camera.matrix_world.translation+_ray(scene, camera, row[0]/wh[0], row[1]/wh[1])*depth
        offsets.append(tuple(rig.delta_location+(point-head)))
    return _set_offsets(rig, frames, offsets)


def _set_offsets(rig, frames, offsets):
    from .previs_stage_scene import _curves
    if not offsets:
        return False
    keys = sparse(offsets, .00075)
    curves = [c for c in _curves(rig) if c.data_path == 'delta_location']
    for curve in curves:
        curve.keyframe_points.clear()
    for i in keys:
        rig.delta_location = offsets[i]
        rig.keyframe_insert('delta_location', frame=frames[i])
    for curve in _curves(rig):
        if curve.data_path == 'delta_location':
            for key in curve.keyframe_points:
                key.interpolation = 'LINEAR'
    return True


def _relaxed_arm(side):
    """Rest the reference sleeves clear of the chest, bending towards the palm."""
    from mathutils import Quaternion
    # In the reference rest pose Y goes down the limb. Rotating about Y
    # twists the sleeve and does not move the elbow away from the trunk.
    spread = math.radians(7.5 if side == 'left' else -7.5)
    return Quaternion((0., 0., 1.), spread), Quaternion((1., 0., 0.), math.radians(19.))


def _listen(scene, rig, camera, frames, sample, wh):
    from mathutils import Quaternion
    from .previs_prop_posture import _record, _local
    from .previs_carry_pose import _ready
    names = ['hips', 'spine', 'chest', 'upper_chest', 'neck', 'head']
    names.extend(s+'_'+part for s in ('left', 'right')
                 for part in ('shoulder', 'upper_arm', 'forearm', 'hand'))
    if not _ready(rig, names):
        return False
    controls = {n: [] for n in names}
    side = sample['side']
    rest_arms = {s+'_'+p: q for s in ('left', 'right')
                 for p, q in zip(('upper_arm', 'forearm'), _relaxed_arm(s))}
    for frame, (_, _, _, profile) in zip(frames, sample['samples']):
        scene.frame_set(frame)
        basis = camera.matrix_world.to_quaternion() @ Quaternion((1., 0., 0.), -math.pi/2)
        facing = basis @ Quaternion((0., 0., 1.), side*(2.54-.48*profile))
        for name in names:
            q = Quaternion()
            if name == 'hips':
                q = _local(rig.pose.bones[name], facing, rig)
            elif name == 'head':
                rest = rig.pose.bones[name].bone.matrix_local.to_quaternion()
                q = rest.inverted()@Quaternion((0., 0., 1.), side*(.10-.72*profile))@rest
            elif name in rest_arms:
                q = rest_arms[name].copy()
            controls[name].append(q)
    for name in names:
        _record(rig, rig.pose.bones[name], frames, controls[name])
    return _position(scene, rig, camera, frames, sample['samples'], wh)


def _aim(bones, directions, rig):
    """Swing a connected FK chain in order, using the new parent at each joint."""
    parent = bones[0].parent.matrix
    result = []
    inv = rig.matrix_world.to_quaternion().inverted()
    for bone, direction in zip(bones, directions):
        swing = (bone.tail-bone.head).rotation_difference(inv@direction)
        target = (swing@bone.matrix.to_quaternion()).to_matrix().to_4x4()
        target.translation = bone.head
        basis = bone.bone.convert_local_to_pose(target, bone.bone.matrix_local, invert=True,
                parent_matrix=parent, parent_matrix_local=bone.parent.bone.matrix_local)
        result.append(basis.to_quaternion())
        parent = target
    return result


def _portrait(scene, rig, camera, frames, sample, wh):
    from mathutils import Vector
    from .previs_prop_posture import _record
    from .previs_carry_pose import _ready
    from .previs_stage_scene import _ray
    if not _position(scene, rig, camera, frames, sample['face'], wh):
        return False
    for side in ('left', 'right'):
        waving = sample['wave'] == side
        if not sample['wave'] and side not in sample['quiet']:
            continue
        names = [side+'_upper_arm', side+'_forearm']
        if not _ready(rig, names):
            continue
        arms = [rig.pose.bones[k] for k in names]
        if not sample['wave']:
            for bone, rest in zip(arms, _relaxed_arm(side)):
                _record(rig, bone, frames, [rest.copy() for _ in frames])
            continue
        keys = [[], []]
        for i, f in enumerate(frames):
            scene.frame_set(f)
            view = camera.matrix_world.to_quaternion()
            if waving:
                joints = sample['limbs'][i]
                j = int(side == 'right')
                a = rig.matrix_world@arms[0].head
                depth = -(camera.matrix_world.inverted()@a).z
                targets = [camera.matrix_world.translation+_ray(scene, camera, x/wh[0], y/wh[1])*d
                           for (x, y), d in zip((joints[j], joints[2+j]), (depth-.052, depth-.125))]
                if joints[j+2][1] > wh[1]*.92:
                    # The last few rows are a crop, not a measured horizontal hand.
                    targets[1] = targets[0]+view@Vector((.04 if not j else -.04, -.26, .03))
                directions = [targets[0]-a, targets[1]-targets[0]]
            else:
                # Keep the strap-side hand near the observed upper torso as
                # the free arm waves. Do not copy the free wrist's motion.
                j = int(side == 'right')
                x, y = sample['limbs'][i][j+2]
                a = rig.matrix_world@arms[0].head
                chest = rig.matrix_world@rig.pose.bones['upper_chest'].head
                depth = -(camera.matrix_world.inverted()@chest).z
                point = camera.matrix_world.translation+_ray(scene, camera, x/wh[0], y/wh[1])*(depth-.224)
                cue = a+view@Vector((.124 if side == 'left' else -.124, -.28, .067))
                elbow = _elbow(a, point, cue, arms[0].length, arms[1].length, a.z-.6)
                if elbow is None:
                    for values, bone in zip(keys, arms):
                        values.append(bone.rotation_quaternion.copy())
                    continue
                directions = [elbow-a, point-elbow]
            local = _aim(arms, directions, rig)
            for values, q in zip(keys, local):
                values.append(q)
        for bone, values in zip(arms, keys):
            _record(rig, bone, frames, values)
    return True


def _part(scene, shot, name, tag, center, size, color, **options):
    from .compat import solid_material
    from .previs_stage_scene import _new_piece
    obj = _new_piece(scene, shot, name, tag, center, size, solid_material(name, (*color, 1.)), **options)
    obj['octap_dialogue_part'] = tag
    return obj


def _table(scene, shot, center, width, length, yaw, tag='table', *, reference=None):
    from mathutils import Vector
    from .compat import solid_material
    from .observed_mesh_regions import assemble
    top = _part(scene, shot, '桌面', tag, center-Vector((0., 0., .02)), (width, length, .04),
                (.47, .34, .19), yaw=yaw)
    wood = solid_material('桌脚', (.21, .17, .14, 1.))
    legs = []
    for sign in (-1, 1):
        for end in (-1, 1):
            # The mesh origin is 2 cm below the measured supporting plane.
            offset = (sign*(width/2-.07), end*(length/2-.065), -.36)
            legs.append((f'桌脚 {len(legs)+1}', offset, (.045, .045, .68), wood, False))
    return assemble(top, '桌面', legs, 'table_dialogue', reference=reference)


def _raised_reach(scene, camera, rig, frames, face, center, width, length, yaw, wh):
    """A reaching figure with feet outside the crop. Carry the measured head
    height while keeping the complete forearm above the observed top."""
    from mathutils import Quaternion, Vector
    from .previs_stage_scene import _head, _ray
    inv = Quaternion((0., 0., 1.), -yaw)
    lower, desired, offsets, outside = [], [], [], []
    for frame, (x, y) in zip(frames, face):
        scene.frame_set(frame)
        head = _head(rig)
        depth = -(camera.matrix_world.inverted()@head).z
        point = camera.matrix_world.translation+_ray(scene, camera, x/wh[0], y/wh[1])*depth
        desired.append(point.z-head.z)
        hip = inv@(rig.matrix_world@rig.pose.bones['hips'].head-center)
        outside.append(math.copysign(max(0., width/2+.253-abs(hip.x)), hip.x))
        needed = 0.
        for side in ('left', 'right'):
            fore = rig.pose.bones[side+'_forearm']
            start = inv@(rig.matrix_world@fore.head-center)
            end = inv@(rig.matrix_world@(fore.head+1.45*(fore.tail-fore.head))-center)
            for u in np.linspace(0., 1., 9):
                p = start.lerp(end, float(u))
                if abs(p.x) < .5*width+.088 and abs(p.y) < .5*length+.088:
                    needed = max(needed, .091-p.z)
        lower.append(needed)
        offsets.append(rig.delta_location.copy())
    lower = np.array(lower)
    # Ease into contact before the first possible crossing.
    if lower.max() > .34:
        return
    move = np.maximum(np.clip(desired, -.035, .3), lower)
    shift = np.maximum(smooth(move, 2.2), lower)
    across = inv.inverted()@Vector((1., 0., 0.))
    nudge = smooth(np.clip(outside, -.138, .138), 2.4)
    _set_offsets(rig, frames, [tuple(p+across*x+Vector((0., 0., z)))
                               for p, x, z in zip(offsets, nudge, shift)])


def _settle_reach(scene, rig, frames, center, width, length, yaw):
    """Recover the small air gap left by a conservative wrist-radius bound."""
    import bpy
    from mathutils import Quaternion, Vector
    from .previs_prop_scene import _skins
    inv = Quaternion((0., 0., 1.), -yaw)
    meshes = []
    for mesh in _skins(rig):
        groups = {g.index for g in mesh.vertex_groups if g.name.endswith(('_forearm', '_hand'))}
        indices = [v.index for v in mesh.data.vertices if any(g.group in groups and g.weight>.4 for g in v.groups)]
        if indices:
            meshes.append((mesh, indices))
    if not meshes:
        return
    near, offsets = [], []
    for f in frames:
        scene.frame_set(f)
        below = []
        for mesh, indices in meshes:
            skin = mesh.evaluated_get(bpy.context.evaluated_depsgraph_get())
            if len(skin.data.vertices) != len(mesh.data.vertices):
                return
            for i in indices:
                p = inv@(skin.matrix_world@skin.data.vertices[i].co-center)
                if abs(p.x) < .5*width+.044 and abs(p.y) < .5*length+.044:
                    below.append(p.z)
        near.append(min(below) if below else .25)
        offsets.append(rig.delta_location.copy())
    gap = np.array(near)
    # Only a sustained low reach is contact. An arm passing across the
    # image above the desk keeps its original height.
    blend = smooth(np.clip((.09-gap)/.032, 0., 1.), 2.2)
    lower = np.clip(gap-.004, 0., .054)
    adjust = np.minimum(lower, smooth(lower*blend, 1.35))
    _set_offsets(rig, frames, [tuple(p-Vector((0., 0., z))) for p,z in zip(offsets,adjust)])


def _rim_profile(outline, edge, sign, wh):
    """Use a foreground elbow only when it repeatedly lines up with the near rim.

    A cuff above the near edge and closer to the cropped side than the elbow
    folds back toward the table. Use its projected slope as a bounded profile
    prior for the unseen torso. Keep a single depth branch for the whole shot.
    """
    marks = np.asarray(outline, dtype=float)
    w, h = wh
    if (marks.ndim != 2 or marks.shape[1] != 6 or len(marks) < 5 or
            not np.isfinite(marks).all() or min(w, h) <= 0 or sign not in (-1, 1)):
        return 0.
    inner, top, x, y, wrist, high = marks.T
    along = x if sign == 1 else w-x
    rim = (edge[2] if sign == 1 else 1.-edge[2])*w
    rise, inset = y-high, sign*(x-wrist)
    good = ((along > .36*inner) & (along < inner) & (along < rim) &
            (np.abs(y-edge[3]*h) < .06*h) & (high > top) &
            (rise > .065*h) & (rise < .26*h) & (inset > .04*inner) & (inset < .65*inner))
    if good.mean() < .8:
        return 0.
    return float(np.clip(np.median(inset[good]/rise[good]), .36, .52))


def _edge_elbow(scene, rig, camera, frames, sign, outline, wh, near=False):
    """The only articulated feature inside a lower-corner crop is a bent elbow."""
    from mathutils import Vector
    from .previs_prop_posture import _record
    from .previs_carry_pose import _ready
    side = 'right' if sign == 1 else 'left'
    names = [side+'_upper_arm', side+'_forearm']
    if not _ready(rig, names):
        return
    arms = [rig.pose.bones[n] for n in names]
    keys = [[], []]
    from .previs_stage_scene import _pixel_focal
    from .previs_closeup_arms import _direction
    for f, row in zip(frames, outline):
        scene.frame_set(f)
        cam = np.array(camera.matrix_world)
        focal = _pixel_focal(scene, camera, wh[0])
        lens = np.array([[focal, 0., wh[0]*.5], [0., focal, wh[1]*.5], [0., 0., 1.]])
        a = np.array(rig.matrix_world@arms[0].head)
        targets = []
        for length, point in zip((arms[0].length, arms[1].length+.06), (row[2:4], row[4:6])):
            # Both depths project to the same pixel. Only the cropped elbow
            # comes toward the viewer, then the forearm goes back to the rim.
            branch = 1. if near and not targets else -1.
            direction = _direction(a, a+branch*cam[:3, 2]*length, point, cam, lens)
            targets.append(Vector(direction))
            a += direction*length/max(.001, np.linalg.norm(direction))
        for values, q in zip(keys, _aim(arms, targets, rig)):
            values.append(q)
    for b, seq in zip(arms, keys):
        _record(rig, b, frames, seq)


def _wide(scene, shot, camera, rig, sample, frames, wh):
    from mathutils import Vector
    from .previs_stage_scene import _ray, _head, _pixel_focal
    edge = sample['edge']
    back = _ray(scene, camera, *edge[:2])
    near = _ray(scene, camera, *edge[2:])
    if back.z >= -.045 or near.z >= back.z:
        return False
    depth = -(camera.matrix_world.inverted()@_head(rig)).z-.42
    origin = camera.matrix_world.translation
    a = origin+back*depth
    b = origin+near*(depth*back.z/near.z)
    side = b-a
    if not .27 < side.length < 1.65:
        return False
    unit = side.normalized()
    inward = Vector((unit.y, -unit.x, 0.))
    if inward.dot(_head(rig)-a) < 0:
        inward.negate()
    width = max(.81, abs((_head(rig)-a).dot(inward))*2.)
    center = (a+b)*.5+inward*(width*.5)
    yaw = math.atan2(-unit.x, unit.y)
    _table(scene, shot, center, width, side.length, yaw, reference=dict(edge_uv=list(edge)))
    if 'guest' in sample:
        witness = sample['guest']
        guest = _stock(scene, shot, witness)
        d = depth*back.z/near.z-.32
        if d > .64:
            span = _pixel_focal(scene, camera, wh[0])*guest['octap_previs_head_width']/d
            sign = witness['side']
            profile = _rim_profile(witness['outline'], edge, sign, wh)
            samples = [[(0. if sign == 1 else wh[0])+sign*min(-.55*span, x-1.12*span),
                        y-.41*span, span, profile] for x, y, *_ in witness['outline']]
            if _listen(scene, guest, camera, frames, dict(side=sign, samples=samples), wh):
                _edge_elbow(scene, guest, camera, frames, sign, witness['outline'], wh, near=profile>0.)
    if 'reaching' in sample:
        cue = sample['reaching']
        reach = _stock(scene, shot, cue)
        _raised_reach(scene, camera, reach, frames, cue['face'], center, width, side.length, yaw, wh)
        _settle_reach(scene, reach, frames, center, width, side.length, yaw)
    from . import previs_table_diner
    previs_table_diner.refine(scene, shot, camera, rig, sample, frames, wh, center, width, side.length, yaw)
    if 'reaching' in sample:
        from . import previs_table_reach
        previs_table_reach.refine(scene, shot, camera, reach, cue, frames, wh)
    if sample.get('background'):
        from . import previs_table_background
        previs_table_background.install(scene, shot, camera, sample, frames, wh)
    return True


def _display(scene, shot, camera, corners):
    from mathutils import Vector
    from .previs_stage_scene import _ray
    rays = [_ray(scene, camera, x, y) for x, y in corners]
    ratio = (rays[2]-rays[0]).length/(rays[3]-rays[1]).length
    points = [camera.matrix_world.translation+v*(.84*(ratio if j%2 else 1.))
              for j, v in enumerate(rays)]
    u = (points[1]-points[0]+points[3]-points[2])*.5
    v = (points[2]-points[0]+points[3]-points[1])*.5
    normal = v.cross(u).normalized()
    center = sum(points, Vector())*.25
    from mathutils import Matrix
    basis = Matrix((u.normalized(), -normal, normal.cross(u).normalized())).transposed()
    for name, tag, offset, size, color in (
            ('电视机', 'screen_frame', 0., (u.length, .04, v.length), (.045, .049, .06)),
            ('屏幕', 'display', .022, (u.length*.966, .005, v.length*.942), (.22, .31, .41))):
        obj = _part(scene, shot, name, tag, center+normal*offset, size, color)
        obj.rotation_euler = basis.to_euler()


def _elbow(shoulder, grip, cue, upper, lower, floor):
    """Find the closest elbow on the two-link reach circle above the desk."""
    from mathutils import Vector
    axis = grip-shoulder
    dist = axis.length
    if not abs(upper-lower)+.001 < dist < upper+lower-.001:
        return None
    axis.normalize()
    along = (upper*upper-lower*lower+dist*dist)/(2.*dist)
    center = shoulder+axis*along
    radius = math.sqrt(max(0., upper*upper-along*along))
    pole = cue-center
    pole -= axis*pole.dot(axis)
    if pole.length < .001:
        return None
    elbow = center+radius*pole.normalized()
    if elbow.z < floor:
        vertical = Vector((0., 0., 1.))-axis*axis.z
        if vertical.length < .001:
            return None
        dy = (floor-center.z)/vertical.length
        if dy > radius:
            return None
        across = vertical.cross(axis).normalized()
        dx = math.copysign(math.sqrt(max(0., radius*radius-dy*dy)), across.dot(pole))
        elbow = center+vertical.normalized()*dy+across*dx
    return elbow


def _pencil(scene, shot, base, directions, length):
    from .previs_scene import _visibility
    from .previs_prop_mesh import _Geometry
    from .compat import solid_material
    import bpy
    root = bpy.data.objects.new('握笔 · 笔尖', None)
    root.empty_display_size = .012
    root.rotation_mode = 'QUATERNION'
    scene.collection.objects.link(root)
    body = _Geometry()
    body.post([0., .015, length-.02, length], [.0009, .005, .005, .005], sides=8)
    body.post([length-.02, length+.001], .0053, material=1)
    obj = body.attach(scene.collection, root, '铅笔',
                      solid_material('笔杆', (.92, .47, .06, 1.)),
                      solid_material('笔尾', (.78, .73, .64, 1.)))
    for item in (root, obj):
        item['octap_previs_shot_id'] = str(shot['id'])
        item['octap_dialogue_part'] = 'pencil'
    _visibility([root, obj], shot['first']+1, shot['end']+1)
    for i in sparse(np.column_stack((base, np.array(directions)*length)), .00055):
        root.location = base[i]
        root.rotation_quaternion = directions[i].to_track_quat('Z', 'Y')
        for key in ('location', 'rotation_quaternion'):
            root.keyframe_insert(key, frame=shot['first']+i+1)
    from .previs_stage_scene import _curves
    for curve in _curves(root):
        if curve.data_path in ('location', 'rotation_quaternion'):
            for k in curve.keyframe_points:
                k.interpolation = 'LINEAR'
    return root


def _window(scene, shot, camera, sample, side, focal, depth, wh):
    """Build the measured window in front of exterior passers-by and behind the seated pair."""
    from mathutils import Quaternion, Vector
    from .previs_stage_scene import _ray
    jamb, sill, bar = sample['window']
    bar = sample.get('measured_bar', bar+.039)
    z = depth+.68
    scale = z/focal
    trim, wall = (.117, .108, .096), (.255, .234, .229)
    light = (.53, .58, .61)
    basis = camera.matrix_world.to_quaternion() @ Quaternion((1., 0., 0.), -math.pi/2)

    def panel(name, tag, x, y, w, h, distance, color):
        if side == 1:
            x = 1.-x
        anchor = camera.matrix_world.translation+_ray(scene, camera, x, y)*z
        anchor += basis@Vector((0., distance, 0.))
        piece = _part(scene, shot, name, tag, anchor, (scale*w*wh[0], .024, scale*h*wh[1]), color)
        piece.rotation_euler = basis.to_euler()

    # Rear glass sits beyond the silhouettes. Keep the nearer half wall
    # opaque so a figure seen through the window is not standing in the room.
    ledge = min(.74, max(bar+.12, sill+.13))
    split = jamb*.414
    rear = 4.36 if sample.get('outside') else .12
    panel('窗外', 'exterior', .5, .36, 1.72+rear*.85, 1.45+rear*.55, rear, light)
    panel('侧窗玻璃', 'glass', (1.+jamb)*.5, .21, 1.-jamb+.05, .85, .082, light)
    panel('窗下墙面', 'lower_wall', .5, ledge+.41, 1.16, .82, .01, wall)
    panel('窗格横框', 'transom', split*.5, bar, split+.06, .036, -.021, trim)
    panel('侧窗框', 'jamb', split, .25, .043, 1., -.052, trim)
    panel('转角墙', 'pier', (split+jamb)*.5, .37, jamb-split, 1.55, -.022, wall)
    panel('竖窗框', 'jamb', jamb, .25, .033, 1., -.06, trim)
    panel('竖窗框', 'jamb', jamb+.175, .24, .022, .82, -.054, trim)
    panel('窗台', 'sill', (1.+jamb)*.5, sill, 1.-jamb+.24, .065, -.096, trim)
    panel('墙板', 'panel', (1.+jamb)*.5, sill+.44, 1.-jamb+.04, .88, -.065, wall)


def _vessel(scene, shot, camera, sample, side, focal, plane, grip_depth, wh):
    from .previs_stage_scene import _ray
    from mathutils import Vector
    x,y,width = sample
    if side == 1:
        x = 1.-x
    axis = _ray(scene, camera, x, y)
    z = grip_depth-.116
    point = camera.matrix_world.translation+axis*z
    height = point.z-plane.z
    diameter = np.clip(width*wh[0]*z/focal, .078, .12)
    if not .035 < height < .165:
        return
    up = Vector((0., 0., 1.))
    _part(scene, shot, '杯身', 'vessel', point-up*(.5*height), (diameter, diameter, height),
          (.56, .31, .13), round_edge=True)
    _part(scene, shot, '杯口', 'rim', point+up*.002, (diameter+.003, diameter+.003, .004),
          (.87, .77, .62), round_edge=True)
    _part(scene, shot, '饮品', 'drink', point+up*.005, (diameter-.009, diameter-.009, .002),
          (.18, .09, .045), round_edge=True)


def _write(scene, shot, camera, frames, rig, sample, wh, include_prop):
    from mathutils import Vector
    from .previs_prop_posture import _record
    from .previs_carry_pose import _ready
    from .previs_stage_scene import _pixel_focal, _ray
    hand = sample['hand']
    other = 'left' if hand == 'right' else 'right'
    sides = (hand, other)
    names = [s+'_'+k for s in sides for k in ('upper_arm', 'forearm')]
    if not _ready(rig, names):
        return False
    face = np.array(sample['face'])
    # Ear separation changes with head yaw even in a locked shot. Use one
    # robust depth for the whole seated figure, retaining the measured gaze.
    face[:, 2] = np.quantile(face[:, 2], .80)*1.16
    scene.frame_set(frames[len(frames)//2])
    focal = _pixel_focal(scene, camera, wh[0])
    depth = focal*rig['octap_previs_head_width']/face[0, 2]
    if not .72 < depth < 3.:
        return False
    shafts = np.asarray(sample['shafts']).reshape(-1, 2, 2)
    grip_depth = depth-.31

    def at(pixel, z):
        return camera.matrix_world.translation+_ray(scene, camera, pixel[0]/wh[0], pixel[1]/wh[1])*z

    # The detector sees the exposed end and the first point covered by
    # the palm. Do not add an entire rigid wrist block below that point:
    # doing so moves both the paper and the fingers below the crop.
    stroke = shafts[:, 1] + .12*(shafts[:, 1]-shafts[:, 0])
    stroke[:, 1] = np.minimum(stroke[:, 1], .969*wh[1])
    paper = at(np.median(stroke, axis=0), grip_depth)
    up = Vector((0., 0., 1.))
    forward = camera.matrix_world.to_quaternion()@Vector((0., 0., -1.))
    forward.z = 0.
    forward.normalize()
    yaw = math.atan2(-forward.x, forward.y)
    from .previs_stage_scene import _head
    keys = {name: [] for name in names}
    tips, axis, lengths = [], [], []
    for i, frame in enumerate(frames):
        scene.frame_set(frame)
        delta = at(face[i, :2], depth)-_head(rig)
        tip = at(stroke[i], grip_depth)
        tip.z = paper.z+max(0., tip.z-paper.z-.011)
        # The writing end passes between the table and the front corner
        # of the palm. Tilt the free end towards the viewer so the hand
        # cannot mask most of the shaft in a frontal close-up.
        shaft = at(shafts[i, 0], grip_depth-.152)-tip
        direction = shaft.normalized()
        if direction.z < .35:
            return False
        lengths.append(shaft.length)
        grip = tip+direction*(.041/direction.z)+forward*.011
        grip.z = tip.z+.083
        tips.append(tip)
        axis.append(direction)
        for side in sides:
            j = int(side == 'right')
            limbs = sample['limbs'][i]
            target = grip.copy() if side == hand else at(limbs[2+j], grip_depth)
            if side != hand:
                target.z = paper.z+.075
            upper, fore = (rig.pose.bones[side+'_'+p] for p in ('upper_arm', 'forearm'))
            shoulder = rig.matrix_world@upper.head+delta
            cue = at(limbs[j], depth-.04)
            # The one-piece reference forearm extends through the palm. The
            # centre of its grip lies beyond the wrist pivot, inside the mesh.
            elbow = _elbow(shoulder, target, cue, upper.length, fore.length+.097, paper.z+.094)
            if elbow is None:
                return False
            local = _aim((upper, fore), (elbow-shoulder, target-elbow), rig)
            for b, q in zip((upper, fore), local):
                keys[b.name].append(q)
    if not _position(scene, rig, camera, frames, face, wh):
        return False
    for name, values in keys.items():
        _record(rig, rig.pose.bones[name], frames, values)
    # Leave room for both seated torsos. The listener is immediately beside
    # the near corner, and the writer's knees are behind the opposite edge.
    listener = shot['table_dialogue'].get('listener')
    side = listener['side'] if listener else 0
    center = paper-forward*.043-up*.004-forward.cross(up)*(.068*side)
    # The writing surface is inferred from the tracked pencil, not its own measured edge.
    count = sample.get('measured')
    reference = dict(shaft_samples=count) if type(count) is int and count > 0 else None
    _table(scene, shot, center, 1.19, .282, yaw, reference=reference)
    if sample.get('window'):
        _window(scene, shot, camera, sample, side, focal, depth, wh)
        for witness in sample.get('outside', ()):
            try:
                background = _stock(scene, shot, witness)
            except ValueError:
                continue
            _position(scene, background, camera, frames, witness['samples'], wh)
    if sample.get('cup'):
        _vessel(scene, shot, camera, sample['cup'], side, focal, paper, grip_depth, wh)
    page = Vector(np.median(tips, axis=0))-forward*.034
    page.z = paper.z-.002
    _part(scene, shot, '稿纸', 'paper', page, (.32, .225, .004), (.93, .91, .83), yaw=yaw)
    if include_prop:
        from .previs_writing_sleeves import clear_sleeves
        length = float(np.clip(np.median(lengths), .15, .239))
        pencil = _pencil(scene, shot, tips, axis, length)
        clear_sleeves(scene, rig, frames, hand, pencil, paper.z, length)
    return True


def _grinder(scene, shot, center, rotation, unit, side, metal, dark):
    from mathutils import Quaternion, Vector
    if side not in (-1, 1):
        return
    dial = rotation@Quaternion((1.,0.,0.), math.pi/2)
    parts = [
        ('磨豆机', 'grinder', (side*.218, -.063, -.86*unit+.0125), (.086, .082, 2.76*unit-.025), dark, False, rotation),
        ('豆仓', 'grinder_hopper', (side*.212, -.05, 1.03*unit), (.17, .17, 1.02*unit), (.49,.37,.26), True, rotation),
        ('研磨度调节盘', 'grinder_dial', (side*.232, -.115, -.25*unit), (.1, .1, .062), (.043,.036,.031), True, dial),
        ('拨钮', 'grinder_knob', (side*.232, -.152, -.25*unit), (.038, .038, .014), metal, True, dial)]
    for name, tag, offset, size, color, cylinder, orientation in parts:
        obj = _part(scene, shot, name, tag, center+rotation@Vector(offset), size, color, round_edge=cylinder)
        obj.rotation_euler = orientation.to_euler()


def _counter(scene, shot, camera, panel, wh, grinder_side=0):
    """Use the observed front panel for the counter and appliance proportions."""
    from mathutils import Vector, Quaternion
    from .previs_stage_scene import _ray, _pixel_focal
    x, top, width, height = panel
    focal = _pixel_focal(scene, camera, wh[0])
    depth = .322*focal/(width*wh[0])
    center = camera.matrix_world.translation+_ray(scene, camera, x, top+.5*height)*depth
    rotation = camera.matrix_world.to_quaternion()@Quaternion((1., 0., 0.), -math.pi/2)
    unit = height*wh[1]*depth/focal
    metal = (.41, .39, .36)
    dark = (.105, .09, .08)
    parts = [('操作台', 'counter', (0., .09, -2.24*unit), (2.8, .56, .05), metal),
             ('咖啡机', 'coffee_machine', (0., .15, -.755*unit), (.34, .294, 2.77*unit), metal),
             ('操作面板', 'fascia', (0., -.01, 0.), (.315, .026, unit), dark),
             ('仪表', 'controls', (0., -.025, .045), (.115, .012, .052), metal),
             ('出杯区', 'recess', (0., -.004, -1.19*unit), (.265, .02, 1.16*unit), dark),
             ('滴水盘', 'drip_tray', (0., -.061, -1.86*unit), (.32, .14, .027), metal),
             ('萃取头', 'brew_head', (0., -.037, -.62*unit), (.14, .084, .04), metal)]
    for title, tag, offset, size, mat in parts:
        obj = _part(scene, shot, title, tag, center+rotation@Vector(offset), size, mat)
        obj.rotation_euler = rotation.to_euler()
    _grinder(scene, shot, center, rotation, unit, grinder_side, metal, dark)


def install(scene, data, retake=None):
    from .previs_prop_scene import _camera
    if data.get('motion_profile') != 'SIMPLIFIED' or data.get('block_model') != 'REFERENCE':
        return []
    wh = data['width'], data['height']
    sets = data.get('include_blockout', True) and data.get('enhanced_blockout', True)
    before = scene.frame_current, scene.frame_subframe
    report = []
    try:
        for shot in data['shots']:
            evidence = shot.get('table_dialogue')
            if (not evidence or retake is not None and str(shot['id']) != str(retake)
                    or shot.get('fixed_support') or shot.get('grasp_segments') or shot.get('driving_interior')
                    or shot.get('near_seats') or shot.get('held_props')):
                continue
            try:
                camera = _camera(scene, shot)
            except ValueError:
                continue
            if camera.get('octap_dialogue_installed'):
                continue
            frames = range(shot['first']+1, shot['end']+1)
            accepted = []
            for kind, sample in evidence.items():
                if kind not in ('listener', 'portrait') and not sets:
                    continue
                scene.frame_set(frames[len(frames)//2])
                if kind == 'display':
                    _display(scene, shot, camera, sample)
                    accepted.append(kind)
                    continue
                try:
                    rig = _stock(scene, shot, sample)
                except ValueError:
                    continue
                if kind == 'listener':
                    done = _listen(scene, rig, camera, frames, sample, wh)
                elif kind == 'portrait':
                    done = _portrait(scene, rig, camera, frames, sample, wh)
                elif kind == 'writing':
                    done = _write(scene, shot, camera, frames, rig, sample, wh,
                                  data.get('held_prop_mode', 'AUTO') == 'AUTO')
                elif kind == 'counter':
                    _counter(scene, shot, camera, sample['panel'], wh, sample.get('grinder_side', 0))
                    done = True
                elif kind == 'table':
                    done = _wide(scene, shot, camera, rig, sample, frames, wh)
                else:
                    continue
                if done:
                    accepted.append(kind)
            if accepted:
                camera['octap_dialogue_installed'] = ','.join(accepted)
                report.append(dict(shot=str(shot['id']), installed=accepted))
    finally:
        scene.frame_set(before[0], subframe=before[1])
    return report
