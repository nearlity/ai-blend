"""Image measurements for manipulated close-up surfaces, without category prompts."""
import numpy as np


def _key_row(gray, activity):
    """Pair periodic gaps at the bright edge with shorter dark infill behind it."""
    import cv2
    lines = cv2.createLineSegmentDetector().detect(gray)[0]
    if lines is None:
        return []
    h, w = gray.shape
    best, score = [], 0.
    for line in lines[:, 0]:
        p, q = line.reshape(2, 2)
        length = int(np.linalg.norm(q-p))
        if length < max(72, .36*max(w,h)):
            continue
        u = (q-p)/np.linalg.norm(q-p)
        for sign in (-1, 1):
            v = np.array([-u[1], u[0]])*sign
            xy = (p+np.arange(length)[:,None]*u +
                  np.arange(min(length//3, h//2))[:,None,None]*v).astype(np.float32)
            strip = cv2.remap(gray, xy, None, cv2.INTER_LINEAR).astype(float)
            front = np.median(strip, axis=1)
            if np.max(front[:max(4,length//30)]) < 125:
                continue
            start = front[:max(4,length//30)].argmax()
            # The lower edge is uniformly light except for the narrow gaps.
            candidates = []
            for i in range(start, min(len(front), start+max(4,length//14))):
                if front[i] < .70*front[start]:
                    break
                a = strip[i]
                gaps = np.flatnonzero((a[2:-2] < a[1:-3]) & (a[2:-2] <= a[3:-1]) &
                                      (a[2:-2]+5 < np.minimum(a[:-4],a[4:])))+2
                if len(gaps) < 9 or np.ptp(gaps) < length*.6:
                    continue
                pitch = np.median(np.diff(gaps))
                valid = abs(np.diff(gaps)-pitch) < .37*pitch
                if pitch >= 4 and valid.mean() > .68:
                    candidates.append((valid.sum(), gaps, pitch, valid))
            if not candidates:
                continue
            count, gaps, pitch, valid = max(candidates, key=lambda c:c[0])
            # Shorter dark keys have sub-pitch width with irregular spacing.
            rows = []
            for i in range(start+2, min(len(strip), round(7*pitch))):
                a = strip[i]
                lo, hi = np.percentile(a, [12,88])
                if hi-lo < 38 or lo > .48*front[start]:
                    continue
                # Recover low-contrast spaces on the foreshortened side.
                line = a[None, :]
                kernel = np.ones((1, 2*int(pitch)+1), 'uint8')
                floor = cv2.erode(line,kernel)[0]
                roof = cv2.dilate(line,kernel)[0]
                ink = (a < floor+.28*(roof-floor)) & (roof-floor > 12.)
                spans = np.flatnonzero(np.diff(np.r_[False,ink,False])).reshape(-1,2)
                size = spans[:,1]-spans[:,0]
                short = spans[(size>.23*pitch) & (size<.98*pitch) &
                              (spans[:,0]>0) & (spans[:,1]<length)]
                if len(short) >= max(5, .32*count) and np.ptp(short) > .5*length:
                    rows.append((i,short))
            if len(rows) < .9*pitch:
                continue
            top, last = rows[0][0], rows[-1][0]
            if top < start+.35*pitch or last-top < pitch:
                continue
            motion = cv2.remap(activity, xy[:last+1], None, cv2.INTER_LINEAR)
            # Keep a physical interaction, not a static diagram or a caption.
            apron = cv2.remap(activity, 2*xy[:1]-xy[1:last+1], None, cv2.INTER_LINEAR)
            engaged = np.mean((motion > 28).any(axis=0) & (apron > 28).any(axis=0))
            if engaged < .10 or np.mean(motion>28) < .045 or engaged*count <= score:
                continue
            order = max(rows, key=lambda row: len(row[1])-.04*abs(row[0]-(top+last)/2))[1]
            angle = float(np.degrees(np.arctan2(u[1],u[0])))
            def box(kind, x, y, width, depth, tone):
                return dict(kind=kind,center=list(map(float,p+x*u+y*v)),
                            size=[float(width), float(depth)],angle=angle,tone=tone)
            back = last+.25*pitch
            base = box('base', length/2, back/2, length+pitch, back+pitch, .18)
            # Join split minima or bridge one missing seam only when both
            # neighbouring pitches support it.
            edges = [gaps[0]]
            for x in gaps[1:]:
                if x-edges[-1] > .55*pitch:
                    edges.append(x)
            pale = []
            for a,b in zip(edges,edges[1:]):
                width = b-a
                if width < 1.45*pitch:
                    pale.append(box('box',(a+b)/2,back/2,.9*width,back,.88))
            dark = [box('box',(a+b)/2,(top+last)/2,.93*(b-a),last-top,.075)
                    for a,b in order]
            score, best = engaged*count, [base,*pale,*dark]
    return best


def _patch(frames, background):
    import cv2
    try:
        from .previs_insert_motion import _sections
    except ImportError:
        from previs_insert_motion import _sections
    h,w = background.shape[:2]
    def chroma(image):
        return cv2.cvtColor(image,cv2.COLOR_BGR2Lab)[:,:,1:].astype(np.float32)-128.
    ab = chroma(background)
    border = np.concatenate([ab[:,0],ab[:,-1],ab[0],ab[-1]])
    outer = np.median(border,axis=0)
    far = np.linalg.norm(ab-outer,axis=2)>65.
    strong = np.linalg.norm(ab,axis=2)>48.
    if np.mean(far & strong)<.06:
        return
    # Vote in chroma only. The support is independent of its hue and can
    # change brightness as it bends or passes through a shadow.
    bins = np.rint(ab[far & strong]/14.).astype(int)
    cells, counts = np.unique(bins,axis=0,return_counts=True)
    core = 14.*cells[counts.argmax()]
    inner = np.linalg.norm(ab-core,axis=2)<24.
    if not .05 < inner.mean() < .50 or np.linalg.norm(core-outer)<68:
        return
    center = np.median(ab[inner],axis=0)
    def mask(image):
        value = chroma(image)
        inside = (np.linalg.norm(value-center,axis=2)<39.) & (np.linalg.norm(value-outer,axis=2)>54.)
        return cv2.morphologyEx(inside.astype('uint8'),cv2.MORPH_CLOSE,np.ones((5,5),'uint8'))
    masks = []
    areas = []
    for image in frames:
        visible = mask(image)
        areas.append(visible.mean())
        masks.append(visible)
    if (np.mean(np.array(areas)>.035)<.82 or np.median(areas)>.5 or
            np.percentile(areas,90)-np.percentile(areas,10)<.04):
        return
    combined = np.mean(masks,axis=0)>.25
    if np.mean(combined[[0,-1]])>.14 or np.mean(combined[:,[0,-1]])>.14:
        return
    n, _, stats, _ = cv2.connectedComponentsWithStats(combined.astype('uint8'))
    if n<2 or stats[1:,4].max() < .85*combined.sum():
        return
    return np.stack([_sections(a) for a in masks])


def detect(frames):
    """Return static physical keys or the observed sections of a moving sheet."""
    if len(frames)<4:
        return [],None
    subset = np.asarray(frames[::max(1,len(frames)//35)])
    background = np.median(subset,axis=0).astype('uint8')
    import cv2
    gray = cv2.cvtColor(background,cv2.COLOR_BGR2GRAY)
    change = np.ptp(np.stack([cv2.cvtColor(a,cv2.COLOR_BGR2GRAY) for a in subset]),axis=0)
    shapes = _key_row(gray,change)
    if shapes:
        return shapes,None
    return [],_patch(frames,background)
