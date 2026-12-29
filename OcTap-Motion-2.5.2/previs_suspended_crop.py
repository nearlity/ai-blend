"""Bottom-up seated motion from repeated, partially visible silhouettes.

No full-body landmark is assumed. A quiet background, two rising limbs,
a broad transverse seat, and repeated exchanges at one edge must agree.
"""
import numpy as np


def _runs(bits):
    edges = np.flatnonzero(np.diff(np.r_[False, bits, False]))
    return list(zip(edges[::2].tolist(), edges[1::2].tolist()))


def _profile(frame, canvas, valid):
    import cv2
    h, w = frame.shape
    mask = valid & (frame < .73*canvas) & (frame < canvas-43.)
    n, labels, stat, _ = cv2.connectedComponentsWithStats(mask.astype('uint8'))
    active = stat[:,4] > h*w*.0011
    active[0] = False
    mask = active[labels]
    width = mask.sum(axis=1)
    rows = np.flatnonzero(width >= .031*h)
    if len(rows) < .036*h or rows[-1] < .74*h:
        return
    x = np.nonzero(mask)[1]
    if not .017*w < np.ptp(x) < .69*w:
        return
    top, bottom = rows[0], rows[-1]
    # The dark intervals should separate into two comparable shafts well
    # before their common base. Ignore narrow suspension cables.
    pairs = []
    for row in rows:
        strips = [s for s in _runs(mask[row]) if s[1]-s[0] > .025*h]
        if len(strips)!=2:
            continue
        (u,v),(l,r) = strips
        if (.34 < (v-u)/(r-l) < 2.9 and .006*h < l-v < .18*h
                and .09*h < r-u < .44*h):
            pairs.append((l+v-u-r, l-v))
    centre = (mask @ np.arange(w))/np.maximum(width,1)
    low = rows[-max(1,len(rows)//4):]
    high = rows[:max(1,len(rows)//3)]
    return dict(top=int(top), bottom=int(bottom), width=width, centre=centre,
                broad=np.percentile(width[rows],89), shaft=np.median(width[high]),
                pairs=len(pairs), x=np.median(centre[low]), tip=np.median(centre[high]))


def _filter(x):
    if len(x)<3:
        return np.asarray(x)
    return np.convolve(np.pad(x,1,mode='edge'),[.21,.58,.21],'valid')


def _observe(rows, fps, size):
    """Infer suspension and independent lower-leg flexion from changing spans."""
    h,w = size
    spans = [(a,b) for a,b in _runs([r is not None for r in rows]) if b-a>=.12*fps]
    complete = []
    for a,b in spans:
        if a==0 or b==len(rows) or not .27*fps <= b-a <= 2.8*fps:
            continue
        sample = rows[a:b]
        y = [r['top']/h for r in sample]
        if (min(y)>.17 or max(y[:2])<.46 or max(y[-2:])<.47
                or max(r['pairs'] for r in sample)<.09*h):
            continue
        plate = [r['broad'] for r in sample if r['top']<.30*h and
                 r['broad']>1.59*r['shaft'] and .37*h<r['broad']<1.3*h]
        if len(plate) >= max(2,.075*fps):
            complete.append((a,b,np.median(plate)))
    if len(complete)<2 or any((a,b) not in [(u,v) for u,v,_ in complete]
                              for a,b in spans if a and b!=len(rows)):
        return
    periods = np.diff([.5*(a+b) for a,b,_ in complete])/fps
    if (min(periods)<1. or max(periods)>6.8 or max(periods)>min(periods)*1.35
            or sum(b-a for a,b in spans)>.60*len(rows)):
        return
    widths = np.array([x for _,_,x in complete])
    if widths.max() > 1.48*widths.min():
        return
    seat = float(np.median(widths))
    cues, review = [], []
    for a,b in spans:
        # A broad horizontal band provides the seat centre when visible.
        # With just shins in frame, continue from the leg tips at rig scale.
        observed = rows[a:b]
        high = np.array([r['top'] for r in observed],float)
        edges = []
        for r in observed:
            wide = np.flatnonzero(r['width']>.76*seat)
            if len(wide) >= .045*h:
                keep = wide[:max(1,round(.28*seat))]
                edges.append([np.median(r['centre'][keep]),wide[0]+.18*seat])
            else:
                edges.append([np.nan,np.nan])
        edges = np.asarray(edges)
        where = np.flatnonzero(np.isfinite(edges[:,1]))
        valid = where[where <= .7*len(observed)]
        if len(valid):
            where = valid
        turn = int(where[np.argmin(edges[where,1])]) if len(where) else int(high.argmin())
        if not a and high[0]<.12*h:
            turn = 0
        pose = []
        for j,r in enumerate(observed):
            # During withdrawal the leading edge can shift from toes to
            # knees. Determine it from widening or overlap, not a cycle clock.
            shaft = r['shaft']/seat
            folded = np.clip((shaft-.37)*4.1,0.,1.) if j>turn else 0.
            flex = folded*np.clip((high[j]/h+.045)*3.1,0.,1.)
            edge = edges[j]
            if np.isfinite(edge[0]):
                x,y = edge
            else:
                x = r['x']
                y = high[j]+seat*(1.35-.59*flex)
            if j>turn and high[j]>.68*h and shaft<.48:
                # A remaining head or the last sliver of a seat has very
                # little texture. Move the far knee beyond the frame as well.
                y = max(y,h+seat)
            lean = np.clip((r['tip']-x)/max(.66*seat,y-high[j]),-.46,.46)
            # Limit a knee misclassified as the wider common transverse.
            if j>turn and pose:
                flex = max(flex, pose[-1][3]*.986)
                if y/h < pose[-1][1]-.05:
                    flex = max(flex, min(.52,pose[-1][3]+.15))
            pose.append([x/w,y/h,lean,flex])
        profile = np.array(pose)
        # Prevent a disappearing seat edge from causing a jump or a second
        # reversal. Preserve the measured apex and each return separately.
        for ids in (range(turn+1,len(profile)),range(turn-1,-1,-1)):
            for j in ids:
                prev = j + (1 if j<turn else -1)
                profile[j,1] = max(profile[j,1],profile[prev,1]-.016)
        profile = np.stack([_filter(p)for p in profile.T],axis=1)
        cues.append(dict(start=a, values=profile.round(5).tolist()))
        review.extend([a,turn+a,b-1])
    return dict(schema=1, spans=cues, scale=seat/w,
                evidence=dict(period=float(np.median(periods)), cycles=len(complete)),
                review_frames=sorted(set(int(i)+1 for i in review)))


def analyze(path, fps, count, cancel=lambda:None):
    """Conservative whole-view test, also available before automatic cuts."""
    if not path or not 6<=fps<=121 or not 2.0*fps<=count<=min(fps*36,1500):
        return
    import cv2
    capture = cv2.VideoCapture(str(path))
    small = []
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    try:
        if not height or not .60<=width/height<=2.25:
            return
        size = (round(width/height*160),160)
        for i in range(count):
            if i%8==0:
                cancel()
            ok,frame = capture.read()
            if not ok:
                return
            scaled = cv2.resize(frame,size,interpolation=cv2.INTER_AREA)
            small.append(cv2.cvtColor(scaled,cv2.COLOR_BGR2GRAY))
            if len(small)>1:
                # A hard cut spanning the backdrop must not be mistaken
                # for a transient silhouette or suppressed by this detector.
                delta = cv2.absdiff(small[-1],small[-2])
                if np.mean(delta>34.)>.41:
                    return
    finally:
        capture.release()
    canvas = np.median(small[::max(1,count//35)],axis=0)
    valid = canvas>92
    if valid.mean()<.61 or np.median(canvas)<124.:
        return
    rows = []
    last = None
    for i,frame in enumerate(small):
        if i%10==0:
            cancel()
        delta = frame-canvas
        quiet = (abs(delta)<32.)&valid
        if np.mean(quiet[valid]) < .40:
            return
        # Check the shared, unobscured field as well as overall brightness.
        if last is not None:
            shared = valid & (frame>canvas*.72) & (last>canvas*.72)
            if shared.mean()<.29 or np.mean(cv2.absdiff(frame,last)[shared]>20.)>.25:
                return
        last = frame
        rows.append(_profile(frame,canvas,valid))
    return _observe(rows,fps,canvas.shape)


def prepare(data, shot, info, cancel):
    if (len(data.get('shots',()))!=1 or shot['first']!=0 or
            len(shot.get('actors',()))>4 or shot.get('held_props') or shot.get('detail_view')):
        return False
    plan = analyze(data.get('source'),data['fps'],shot['end'],cancel)
    if not plan:
        return False
    if shot.get('actors'):
        roles = (shot.get('stage_roles') or {}).get('actors') or ()
        if len(shot['actors'])>1:
            if len(roles)!=len(shot['actors']):
                return False
            intervals = sorted((r['first'],r['last']) for r in roles)
            if (any(b>c+.1*data['fps'] for (_,b),(c,_) in zip(intervals,intervals[1:]))
                    or sum(b-a+1 for a,b in intervals)>.63*shot['end']):
                return False
        plan['actor'] = str(max(roles,key=lambda r:r['last']-r['first'])['actor']
                            if roles else shot['actors'][0]['id'])
    shot['suspended_crop'] = plan
    return True


def install(scene, shot, actors, cam, w, h, fps):
    from . import previs_suspended_crop_scene
    return previs_suspended_crop_scene.install(scene,shot,actors,cam,w,h,fps)
