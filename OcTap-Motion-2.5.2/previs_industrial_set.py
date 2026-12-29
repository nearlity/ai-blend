"""Evidence-driven industrial passage set, registered independently of actor/camera tracks."""
import json
import math
import re
from pathlib import Path

import numpy as np


def _industrial_views(data):
    continuity = data.get('scene_continuity') or {}
    places = {str(v['shot']): v.get('place') or str(v['shot'])
              for v in continuity.get('views', ())}
    context = {}
    for row in (continuity.get('performance_candidates') or {}).get('shots', ()):
        sid = str(row.get('shot'))
        words = context.setdefault(places.get(sid, sid), set())
        for source in (row, row.get('video_check') or {}):
            layout = source.get('layout') or {}
            text = ' '.join(str(layout.get(k, '')) for k in ('setting', 'space', 'landmarks'))
            words.update(re.findall(r'[a-z]+', text.lower()))
    valid = set()
    for place, words in context.items():
        pipes = words.intersection(('pipes', 'pipe', 'piping', 'pipeline', 'valves'))
        machines = words.intersection(('industrial', 'factory', 'boiler', 'machinery',
                                       'machines', 'pumps', 'generator', 'turbines'))
        if machines and (pipes or len(machines) > 1):
            valid.add(place)
    return {str(s['id']) for s in data.get('shots', ())
            if places.get(str(s['id']), str(s['id'])) in valid}


def _columns(depth, gray):
    """Near, narrow, dark silhouettes persisting vertically across depth bands."""
    import cv2
    h, w = depth.shape
    if w < 40 or h < 40 or not np.isfinite(depth).all():
        return []
    rows = depth[h//20:h//20 + 5 * (h*3//20)]
    bands = np.median(rows.reshape(5, -1, w), axis=1).astype(float)
    bands /= np.maximum(np.median(bands, axis=1)[:, None], 1e-6)
    profile = np.median(bands, axis=0)
    near, middle = np.percentile(profile, (2, 50))
    if near > .72 * middle:
        return []
    mask = ((profile < near + .29 * (middle - near)) & ((bands < 1).sum(0) >= 4))
    mask = cv2.morphologyEx(mask[None, :].astype('uint8'), cv2.MORPH_CLOSE,
                            np.ones((1, w//50+1), np.uint8))[0]
    result = []
    gh, gw = gray.shape
    for a, b in np.flatnonzero(np.diff(np.r_[0, mask, 0])).reshape(-1, 2):
        x, span = (a+b)*.5/w, (b-a)/w
        if not (.055 < span < .26 and .04 < x < .96
                and np.mean(bands[:, a:b] < .80) > .87):
            continue
        core = gray[:int(.73*gh), int((x-.35*span)*gw):int((x+.35*span)*gw)]
        if np.percentile(core, 85) < 72:
            result.append((float(x), float(span)))
    return result


def _edges(gray, detector):
    """Accept rails with separate supporting posts, and apertures with tread edges."""
    import cv2
    h, w = gray.shape
    segments = detector.detect(gray)[0]
    if segments is None:
        return None, None
    posts, ledges, rails = [], [], []
    for x, y, u, v in segments[:, 0]:
        if abs(u-x) < .25*abs(y-v) and abs(v-y) > .14*h and max(y,v) > .68*h:
            posts.append((x, y) if y < v else (u, v))
        if abs(u-x) > .05*w and abs(y-v) < .17*abs(u-x) and min(y,v) > .56*h:
            ledges.append(((x+u)/2, (y+v)/2))
    for x, y, u, v in segments[:, 0]:
        if abs(u-x) < .10*w or not .28*h < (y+v)*.5 < .84*h:
            continue
        slope = (v-y)/(u-x)
        if not .09 < abs(slope) < .58:
            continue
        supports = [a for a,b in posts if min(x,u)-.07*w <= a <= max(x,u)+.07*w
                    and b-.04*h <= y+(a-x)*slope <= b+.11*h]
        if len(supports) < 2 or max(supports)-min(supports) < .044*w:
            continue
        xs = np.linspace(min(x,u), max(x,u), 20)
        ys = np.clip((y+(xs-x)*slope).astype(int), int(.05*h), int(.94*h))
        band = gray[ys[None, :] + np.arange(-int(.045*h), int(.045*h), 2)[:, None],
                    xs.astype(int)].mean(axis=1)
        if min(band[0], band[-1])-min(band) > 32:
            rails.append((float(abs(u-x)/w), float((x+u)/2/w), float(slope)))
    bright = cv2.morphologyEx((gray > 190).astype('uint8'), cv2.MORPH_CLOSE,
                              np.ones((6,10), np.uint8))
    doors = []
    for x,y,a,b,area in cv2.connectedComponentsWithStats(bright)[2][1:]:
        mid = x + a*.5
        if (.06*w < a < .36*w and .18*h < b < .92*h and b > .61*a
                and y > .04*h and y+b > .46*h and area > .42*a*b):
            treads = [v for u,v in ledges if abs(u-mid) < .85*a and v > y+.78*b]
            stairs = len(treads) >= 2 and max(treads)-min(treads) > .025*h
            doors.append((bool(stairs), float(a/w), float(mid/w)))
    return max(rails, default=None), max(doors, default=None)


def _runs(observations, gap):
    run = []
    for obs in observations:
        if run and obs[0]-run[-1][0] > gap:
            yield run
            run = []
        run.append(obs)
    if run:
        yield run


def _resolve(samples, start, end, fps):
    # All frame numbers here are global, one-based inclusive Blender frames.
    records = []
    def add(kind, keys, side, padding):
        records.append(dict(kind=kind, side=side, frames=[
            max(start, keys[0][0]-round(fps*padding)),
            min(end, keys[-1][0]+round(fps*padding))],
            observations=[[int(f), round(float(x), 4), round(float(w), 4)]
                          for f,x,w in keys]))
    rails = [(f,r[1],r[0],r[2]) for f,r,_,_,_ in samples if r]
    for run in _runs(rails, fps*1.65):
        sign = 1 if np.median([r[3] for r in run]) > 0 else -1
        keys = [(f,x,w) for f,x,w,k in run if k*sign > 0 and (x-.5)*sign > 0]
        if len(keys) >= 2 and keys[-1][0]-keys[0][0] >= .14*fps:
            add('railing', keys, sign, .8)
            if records[-1]['frames'][0]-start<1.35*fps:
                records[-1]['frames'][0]=start
    doors = [(f,d[2],d[1],d[0]) for f,_,d,_,_ in samples if d]
    for run in _runs(doors, .45*fps):
        if (len(run) >= 3 and sum(int(r[3]) for r in run) >= 2
                and np.max(np.abs(np.diff([k[1] for k in run]))) < .17):
            add('exit', [k[:3] for k in run], 0, .5)
    for run in _runs([(f,cols) for f,_,_,dark,cols in samples if dark], .53*fps):
        candidates = [(f,x,w) for f,cols in run for x,w in cols if abs(x-.5) > .10]
        if not candidates:
            continue
        side = 1 if np.median([x for _,x,_ in candidates]) > .5 else -1
        keys = []
        for f,cols in run:
            row = [(w,x) for x,w in cols if (x-.5)*side > .01]
            if row:
                w,x = max(row)
                keys.append((f,x,w))
        if len(keys) >= 3 and keys[-1][0]-keys[0][0] > .55*fps:
            add('pumps', keys, side, 2.5)
            record = records[-1]
            record['frames'] = [max(record['frames'][0],run[0][0]-round(.35*fps)),
                                min(record['frames'][1],run[-1][0]+round(.45*fps))]
    return records


def _apertures(gray):
    """Collect possible partial door lights. These cannot create a door by themselves."""
    import cv2
    h,w = gray.shape
    lit = cv2.morphologyEx(np.uint8(gray > 190),cv2.MORPH_CLOSE,np.ones((6,10),np.uint8))
    return [((x+a*.5)/w,a/w,(y+b*.5)/h)
            for x,y,a,b,area in cv2.connectedComponentsWithStats(lit)[2][1:]
            if .055*w < a < .28*w and .09*h < b < .53*h and .18*h < y < .48*h
            and y+b > .36*h and .6*a < b < 2.35*a and area > .46*a*b]


def _exit_routes(records, fragments, routes, start, end, fps):
    """Extend a confirmed exit towards a receding actor, including brief dark occlusions.

    Stairs are rarely resolved when distant. Require both a sustained opening
    and a person converging on that opening before using partial observations.
    """
    doors = [v for v in records if v['kind'] == 'exit']
    for prev,curr in zip(doors,doors[1:]):
        old, new = prev['observations'][-1],curr['observations'][0]
        if (0 < new[0]-old[0] < .85*fps and abs(new[1]-old[1]) < .14
                and .58 < new[2]/old[2] < 1.7):
            curr['observations'] = prev['observations']+curr['observations']
            curr['frames'][0] = prev['frames'][0]
            records.remove(prev)
    for rec in (v for v in records if v['kind'] == 'exit'):
        keys = rec['observations']
        first,x,width = keys[0]
        if .18 < x < .82:
            wide = {}
            for row in routes:
                for run in row.get('runs',()):
                    if len(run) < .8*fps:
                        continue
                    z = np.array(run)[:,3]
                    count = max(1,round(.3*fps))
                    if np.median(z[:count]) < 1.38*np.median(z[-count:]):
                        continue
                    for f,b,y,q in run:
                        if first-4.5*fps < f < first and q < .83:
                            wide.setdefault(f,[]).append(b)
            route = []
            prev = first,x,width,.44
            for f in sorted((f for f in fragments if first-4.5*fps < f < first),reverse=True):
                d = (prev[0]-f)/fps
                if d > 1.5:
                    break
                candidates = []
                for b,u,v in fragments[f]:
                    if not route and not any(abs(q-b) < 1.8*u for q in wide.get(f,())):
                        continue
                    if not .39*width < u < 1.35*width or abs(b-prev[1]) > min(.27,.045+.76*d):
                        continue
                    if abs(v-prev[3]) > .06+.11*d or abs(u-prev[2]) > .052+.09*d:
                        continue
                    score = abs(b-prev[1])+.52*abs(v-prev[3])+abs(u-prev[2])
                    candidates.append((score,b,u,v))
                if candidates:
                    _,b,u,v = min(candidates)
                    prev = f,b,u,v
                    route.append([int(f),round(float(b),5),round(float(u),5)])
            matches = [f for f,b,u in route if any(abs(p-b) < 1.8*u for p in wide.get(f,()))]
            if len(matches) >= 4 and max(matches)-min(matches) > .52*fps:
                retained = [p for p in reversed(route) if p[0] >= min(matches)-.9*fps]
                keys[:0] = retained
                rec['frames'][0] = max(start,keys[0][0]-round(.68*fps))
        # A jamb must pass the edge before the object switches off. A pan
        # near either border can leave the stairs in shot after the bright
        # upper aperture has gone, so allow a little extra travel.
        a,b = rec['frames']
        last,x,_ = keys[-1]
        if min(x,1.-x) < .19:
            b = min(end,last+round(1.30*fps))
        rec['frames'] = [a,b]
        rec['boundary'] = [start,end]


def _exit_pan(x, record, frame, depth, focal):
    a,b = record['frames']
    start,end = record['boundary']
    first,left,_ = record['observations'][0]
    last,right,_ = record['observations'][-1]
    if frame < first and a > start:
        t = (first-frame)/max(1,first-a)
        edge = 1. if left > .5 else 0.
    elif frame > last and b < end:
        t = (frame-last)/max(1,b-last)
        edge = 1. if right > .5 else 0.
    else:
        return x
    far = edge+(1 if edge else -1)*(1.7*focal/depth+.04)
    return float(x+(far-x)*min(1.,t)**2)


def _front_columns(depth, gray):
    import cv2
    h,w=depth.shape
    if min(h,w)<40 or not np.isfinite(depth).all():
        return []
    small=cv2.resize(depth,(100,12),interpolation=cv2.INTER_AREA)
    near=np.median(small[:9],axis=0)
    low,high=np.percentile(near,(3,84))
    if low<=0 or low>.65*high:
        return []
    mask=((near<low+.29*(high-low)) & (np.mean(small[:9]<low+.45*(high-low),axis=0)>.72))
    q=[]
    for left,right in np.flatnonzero(np.diff(np.r_[0,mask,0])).reshape(-1,2):
        if not (12<=right-left<=29 and left>=3 and right<=97):
            continue
        midslice=gray[:int(.58*gray.shape[0]),int((left+3)*gray.shape[1]/100):int((right-3)*gray.shape[1]/100)]
        if np.percentile(midslice,85)<48 and np.std(midslice)<14:
            q.append(((left+right)/200,(right-left)/100))
    return q


def _bars(gray):
    import cv2
    h,w=gray.shape
    top=cv2.resize(gray,(160,24),interpolation=cv2.INTER_AREA)[:11].astype(float)
    # A near cylindrical silhouette extends down from the overhead run.
    marker=(np.percentile(top,80,axis=0)<40)&(np.std(top,axis=0)<12)
    marker=cv2.morphologyEx(marker[None,:].astype('uint8'),cv2.MORPH_CLOSE,np.ones((1,4),np.uint8))[0]
    bars=[]
    for a,b in np.flatnonzero(np.diff(np.r_[0,marker,0])).reshape(-1,2):
        if b-a>=9 and b-a<54:
            bars.append(((a+b)/320,(b-a)/160))
    return bars


def _close_passages(samples, anchors, first, last, fps):
    """Follow a measured near-depth pipe using dark vertical edges on both sides."""
    found = []
    for f,x,w in anchors:
        origin = samples.get(f,[])
        if not origin or w<.12:
            continue
        p,q = min(origin,key=lambda row:abs(row[0]-x)+abs(row[1]-w))
        if abs(p-x)>.09 or abs(q-w)>.105:
            continue
        if any(any(s==f and abs(c-p)<q*.8 for s,c,b in k['observations']) for k in found):
            continue
        points = [(f,p,q)]
        for direction in (-1,1):
            state=f,p,q
            speed=0.
            for t in sorted((t for t in samples if 0<(t-f)*direction<fps),reverse=direction<0):
                prev,px,pw=state
                dt=abs(t-prev)
                if dt>.24*fps:
                    break
                expected=px+speed*dt
                choices=[(abs(a-expected)+.48*abs(b-pw),a,b) for a,b in samples[t]
                         if abs(a-expected)<.047*dt+.037 and .43*pw<b<1.95*pw]
                if not choices:
                    continue
                _,cx,width=min(choices)
                speed=.28*speed+.72*(cx-px)/dt
                points.append((t,cx,width))
                state=t,cx,width
        points.sort()
        # A partially lit pipe often has only one dark side. Anchor the
        # silhouette to the full measured width and centre at that depth key.
        if w<.15 and q<.78*w:
            points = [(t, cx+(x-p)*max(0., 1.-abs(t-f)/fps),
                       span+(w-q)*max(0., 1.-abs(t-f)/fps)) for t,cx,span in points]
        length = points[-1][0]-points[0][0]
        if length<.46*fps or np.ptp([p[1] for p in points])<.16 or len(points)<5:
            continue
        # Enter and leave through the frame border, never by toggling a
        # visible cylinder over the cast. Use a short lead rather than
        # continuing it over a period with no supporting foreground edges.
        for at in (0,-1):
            tick,cx,span=points[at]
            edge = 1.18 if cx>.5 else -.18
            tail = round(fps*min(.50,max(.105,.82*abs(edge-cx))))
            t = min(last,tick+tail) if at else max(first,tick-tail)
            if t!=tick:
                points.insert(len(points) if at else 0,(t,edge,span))
        points.sort()
        found.append(dict(kind='riser',side=1,frames=[points[0][0],points[-1][0]],
                          observations=[[int(t),round(float(a),5),round(float(b),5)] for t,a,b in points]))
    return found


def _equipment_banks(records, rows, contrast, start, end, fps):
    """Connect the visible feed to the post when equipment hides the lower body.

    A single dark corner cannot add equipment. Require a contiguous, textured
    lower bank under a receding subject with an independently recovered path.
    """
    posts = [r for r in records if r['kind'] == 'riser']
    for row in rows:
        route = {f:x for run in row['runs'] for f,x,_,_ in run}
        for source in ('crossings','reveals','occlusions'):
            for a,b in row.get(source,()):
                if source == 'reveals' and not any(run[0][0] < a-.19*fps and b < run[-1][0] for run in row['runs']):
                    continue
                hits = []
                for f in range(a,b+1):
                    if f not in contrast or f not in route or not .015 < route[f] < .985:
                        continue
                    occupied = contrast[f]
                    column = int(route[f]*len(occupied))
                    if sum(occupied[max(0,column-1):column+2]) >= 2:
                        hits.append(f)
                if len(hits) < max(3,.08*fps):
                    continue
                if source == 'occlusions':
                    x = float(np.median([route[f] for f in hits]))
                    side = -1 if x < .5 else 1
                    if min(x,1.-x) > .35:
                        continue
                    low = max(start,a-round(.75*fps))
                    high = min(end,b+round(.93*fps))
                    edge = .5+side*.5
                    bearing = edge+side*.12
                    records.append(dict(kind='intake',side=-side,frames=[low,high],
                                        observations=[[low,edge+side*.72,.106],
                                        [a,bearing,.106],[b,bearing,.106],[high,edge+side*.72,.106]]))
                else:
                    for rec in posts:
                        times,x,_ = np.asarray(rec['observations']).T
                        offsets = [route[f]-np.interp(f,times,x) for f in hits if times[0] <= f <= times[-1]]
                        near = [d for d in offsets if .06 < abs(d) < .37]
                        # Only the approach side of a crossing establishes the feed.
                        if source == 'crossings' and near:
                            near = [d for d in near if d*near[0] > 0]
                        if len(near) >= max(3,.08*fps) and abs(np.mean(np.sign(near))) > .55:
                            rec['feed'] = 1 if np.median(near) > 0 else -1


def _lower_band(gray):
    """Columns with image texture below a brighter head-height background."""
    h = gray.shape[0]
    fields = np.array_split(gray,12,axis=1)
    result = []
    for tile in fields:
        lower = tile[round(.57*h):round(.84*h)]
        upper = tile[round(.18*h):round(.42*h)]
        result.append(lower.mean() < 39 and upper.mean() > 1.6*lower.mean() and lower.std() > 2.1)
    return result


def collect(data, folder, cancel, retake=None):
    if not data.get('include_blockout', True):
        return
    valid = _industrial_views(data)
    shots = [s for s in data.get('shots', ()) if str(s['id']) in valid
             and (not retake or str(s['id']) == str(retake))]
    if not shots or not data.get('source'):
        return
    import cv2
    fps = max(1., float(data['fps']))
    step = max(1, round(fps/6))
    detector = cv2.createLineSegmentDetector()
    cap = cv2.VideoCapture(str(data['source']))
    try:
        for shot in shots:
            cancel()
            start, end = int(shot['first'])+1, int(shot['end'])
            depths = {}
            if shot.get('camera'):
                path = Path(shot['camera']).parent.parent / 'da3-raw.npz'
                if path.is_file():
                    with np.load(path, allow_pickle=False) as raw:
                        depths = dict(zip(raw['indices'], raw['depth']))
            cap.set(cv2.CAP_PROP_POS_FRAMES, start-1)
            samples = []
            bars, anchors = {}, []
            lights, contrast = {},{}
            verticals = []
            if __package__:
                from .previs_tracking_travel import _verticals, _occluded_routes
            else:
                from previs_tracking_travel import _verticals, _occluded_routes
            for i in range(end-start+1):
                if not cap.grab():
                    break
                if i % step and i not in depths and i != end-start and i % max(1,step//2):
                    continue
                cancel()
                ok, image = cap.retrieve()
                if not ok:
                    continue
                gray = cv2.cvtColor(cv2.resize(image,(480,272)),cv2.COLOR_BGR2GRAY)
                bars[start+i]=_bars(gray)
                lights[start+i]=_apertures(gray)
                contrast[start+i]=_lower_band(gray)
                if i in depths:
                    anchors.extend((start+i,x,w) for x,w in _front_columns(depths[i],gray))
                if i % step and i not in depths and i != end-start:
                    continue
                rail, door = _edges(gray, detector)
                if i%step==0:
                    slope = _verticals(gray)
                    if slope is not None:
                        verticals.append([start+i,round(slope,5)])
                dark = np.mean(gray[136:] < 64) > .59
                cols = _columns(depths[i],gray) if i in depths and dark else []
                samples.append((start+i, rail, door, dark, cols))
            if samples:
                shot['industrial_set'] = _resolve(samples, start, end, fps)
                if any(r['kind']=='pumps' for r in shot['industrial_set']):
                    shot['industrial_set'].extend(_close_passages(bars,anchors,start,end,fps))
                    _exit_routes(shot["industrial_set"],lights,shot.get("travel_observations",()),start,end,fps)
                    _occluded_routes(shot,cap,fps,cancel)
                    _equipment_banks(shot["industrial_set"],shot.get("travel_observations",()),contrast,start,end,fps)
                    heads = [[f,x] for row in shot.get('travel_observations',())
                             for a,b in row.get('reveals',())
                             for run in row['runs'] for f,x,_,_ in run if a<=f<=b]
                    for record in shot['industrial_set']:
                        if record['kind']=='riser':
                            lo,hi = record['frames']
                            record['revealed_heads'] = [p for p in heads if lo<=p[0]<=hi]
                if verticals and shot.get('travel_observations'):
                    shot['travel_verticals'] = verticals
    finally:
        cap.release()

_STEEL = (.104, .147, .155)
_IRON = (.055, .085, .09)
_CAST = (.138, .239, .24)
_STONE = (.32, .35, .35)


def _pieces(kind, side, feed=0, height=1.):
    from .previs_scene_landmarks import _box, _tubes
    def tube(label, color, radius, *points):
        return label, color, _tubes(zip(points, points[1:]), radius, 14)
    if kind == 'railing':
        # A recessed turn preserves an opening between the two guard runs.
        for offset,run in ((0., 2.45), (-1.69*side, 1.28)):
            y0 = 0. if not offset else .64
            outward = -side if offset else side
            bend = offset + outward*.62
            yield tube('平台扶手', _IRON, .035,
                       (offset, y0+run, 1.01), (offset,y0,1.01),
                       (bend,y0,1.25), (bend+outward*.74,y0,1.25))
            for y in np.linspace(y0,y0+run,6):
                yield tube('栏杆立柱', _STEEL, .022, (offset,y,0.), (offset,y,1.01))
            yield tube('栏杆立柱', _STEEL, .022, (bend,y0,0.), (bend,y0,1.25))
            yield tube('护脚横杆', _STEEL, .024, (offset,y0,.1), (offset,y0+run,.1))
    elif kind == 'exit':
        for sign in (-1,1):
            yield '门柱', _STEEL, _box(sign*.77,0,1.32,.12,.19,2.64)
            yield '出口侧壁', _STONE, _box(sign*1.115,.06,1.32,.57,.12,2.64)
        yield '门楣', _STEEL, _box(0,0,2.735,1.66,.19,.19)
        yield '门口平台', _STONE, _box(0,.23,.24,1.42,.58,.48)
        for i in range(3):
            height = .16*(i+1)
            yield '踏步', _STONE, _box(0,-.81+.30*i,height/2,1.65,.3,height)
            yield '踏步前缘', _STEEL, _box(0,-.965+.30*i,height-.017,1.65,.018,.034)
        yield '出口透光面', (.84,.86,.81), _box(0,.68,1.63,1.82,.06,2.46)
    elif kind == 'riser':
        yield tube('近景立管', _CAST, .19, (0.,0.,0.), (0.,0.,3.65))
        for z in (1.88,1.96):
            yield tube('立管法兰', _IRON, .25, (0.,0.,z-.03), (0.,0.,z+.03))
        for z in (.015,3.48):
            yield tube('支承', _STEEL, .26, (0.,0.,z), (0.,0.,z+.12))
    elif kind == 'pumps':
        for i in range(4):
            y = 1.42*i
            yield '设备基座', _STONE, _box(.66*side,y,.1,1.75,1.18,.2)
            yield tube('泵体', _CAST, .36, (.29*side,y,.63), (1.24*side,y,.63))
            yield tube('泵盖', _IRON, .395, (.64*side,y,.63), (.75*side,y,.63))
            yield tube('电机', _STEEL, .27, (.92*side,y,.68), (1.49*side,y,.68))
            yield '电机脚座', _STEEL, _box(1.1*side,y,.32,.65,.44,.24)
            # Rounded elbows built from short overlapping pipe sections.
            points = [(side*.39,y,.63)]
            for j in range(7):
                t = math.pi*j/12
                points.append((side*(.26-.26*math.sin(t)),y,.89-.26*math.cos(t)))
            for j in range(7):
                t = math.pi*j/12
                points.append((side*(.26-.26*math.cos(t)),y,1.84+.26*math.sin(t)))
            points.append((side*1.34,y,2.10))
            yield tube('弯管及立管', _CAST, .133, *points)
            for z in (1.50,1.58):
                yield tube('管法兰', _IRON, .18, (0.,y,z-.028), (0.,y,z+.028))
            yield tube('阀体', _IRON, .185, (side*.49,y,2.1), (side*.75,y,2.1))
            yield tube('阀杆', _STEEL, .04, (side*.61,y,2.1), (side*.61,y-.29,2.1))
            ring = [(side*.61+.172*math.cos(t), y-.29, 2.1+.172*math.sin(t))
                    for t in np.linspace(0, math.tau, 21)]
            yield tube('轮阀', _IRON, .018, *ring)
            for j in (0,5):
                yield tube('轮辐', _IRON, .013, ring[j],ring[j+10])
        yield tube('集水总管', _STEEL, .142, (side*1.34,-.5,2.1), (side*1.34,4.84,2.1))

    if feed:
        span=1.86*feed
        lip=-.39*feed if kind=='riser' else 0.
        z=height-.22
        yield '机组底座', _STEEL, _box((span+lip)*.5,0,z*.5,abs(span-lip),.38,z)
        yield tube('近景进水管', _CAST, .22, (lip,0,z), (span,0,z))
        for k in (.35,.77,.94):
            yield tube('进水管法兰', _IRON, .25, (k*span,0,z), (k*span+.065*feed,0,z))


def _target(record, frame, focal, fps):
    # Recover bearing and range from rolling median image measurements. When
    # the near column disappears do not interpolate an occluder across the gap.
    keys = np.asarray(record['observations'])
    f, x, w = keys.T
    kind, side = record['kind'], record['side']
    if kind=='intake':
        return float(np.interp(frame,f,x)),float(focal*.38/np.interp(frame,f,w))
    if kind=='riser':
        if record.get('feed'):
            x=x.copy()
            for i in (0,-1):
                if (x[i]-.5)*record['feed']<-.5:
                    x[i]=.5-1.18*record['feed']
        span = np.median(w[abs(f-frame)<.18*fps]) if np.any(abs(f-frame)<.18*fps) else np.interp(frame,f,w)
        center = np.interp(frame,f,x)
        heads = record.get('revealed_heads')
        if heads:
            tick,head = min(heads,key=lambda v:abs(frame-v[0]))
            fade = max(0.,1.-abs(frame-tick)/(.14*fps))
            # When the flange merges with a shoulder, the visible shaft
            # may be narrower than its upper contour.
            local = w[abs(f-frame)<.42*fps]
            if len(local):
                span -= fade*max(0.,span-1.06*np.percentile(local,25))
            gap = head-center
            if fade and .14*span<abs(gap)<.5*span+.033:
                center -= np.sign(gap)*min(.085,(.5*span+.033-abs(gap))*fade)
        return float(center), float(np.clip(focal*.38/span,.85,2.75))
    radius = .32*fps
    x = np.array([np.median(x[abs(f-i) <= radius]) for i in f])
    w = np.array([np.median(w[abs(f-i) <= radius]) for i in f])
    x, w = np.interp(frame, f, x), np.interp(frame, f, w)
    if kind == 'pumps':
        witness = np.clip(1.5-np.min(abs(f-frame))/(.91*fps), 0., 1.)
        x = .5 + side*max((x-.5)*side, .28-.145*witness)
        depth = np.clip(focal*.26/w, 1.59, 3.95)
        depth = depth + (max(depth,3.55)-depth)*(1.-witness)
    elif kind == 'railing':
        x += side*.45*w
        depth = 3.36
    else:
        depth = np.clip(focal*1.48/w, 4.15, 12.5 if record.get("boundary") else 7.55)
        if record.get("boundary"):
            x = _exit_pan(x,record,frame,depth,focal)
    return float(x), float(depth)


def _clear_lane(depth, bearing, side, distance, lateral):
    """Keep the entire row behind a visible subject on a shared sightline.

    The successive risers recede along the view axis. A distant actor can
    line up with a rear riser even if the front one projects off to the side.
    In the absence of a visible rig we retain the measured foreground depth.
    """
    if distance <= 0 or distance + 1.03 <= depth:
        return depth
    actor_edge = side * lateral + .38
    pipe_edge = side * depth * bearing - .22
    if actor_edge * max(1., depth / distance) < pipe_edge:
        return depth
    return distance + 1.03


def _placement(camera, ground, rigs, record, frame, fps, aspect, scene_bounds=(1,1e12)):
    from mathutils import Vector
    cam = camera.matrix_world
    forward = cam.to_3x3() @ Vector((0.,0.,-1.))
    forward.z = 0.
    forward.normalize()
    right = Vector((forward.y,-forward.x,0.))
    focal = camera.data.lens / camera.data.sensor_width
    if camera.data.sensor_fit == 'VERTICAL' or (camera.data.sensor_fit == 'AUTO' and aspect < 1.):
        focal = camera.data.lens / (camera.data.sensor_height*aspect)
    x, depth = _target(record, frame, focal, fps)
    if record['kind'] in ('railing','pumps'):
        # Introduce a distant bank through a screen edge. A brief
        # lead-in keeps the assembly editable without a visibility pop.
        left,right_edge=record['frames']
        fade = min(frame-left if left>scene_bounds[0] else fps,
                   right_edge-frame if right_edge<scene_bounds[1] else fps)
        x += record['side'] * 1.43 * max(0.,1.-fade/(fps*.55))**2
    ray = cam.to_3x3() @ Vector(((x-.5)/focal, 0., -1.))
    bearing = ray.dot(right) / max(.2,ray.dot(forward))
    eye = cam.translation
    for rig in rigs:
        if rig.hide_render or not rig.pose.bones:
            continue
        offset = rig.matrix_world @ rig.pose.bones[0].head - eye
        distance = offset.dot(forward)
        lateral = offset.dot(right)
        if record['kind'] in ('riser','intake'):
            # Unlike the distant equipment bank, a depth-certified post
            # may legitimately cross the actor's sightline.
            if distance>1.0 and abs(lateral-distance*bearing)<.54:
                depth=min(depth,distance-.38)
        elif record['kind'] == 'pumps':
            # A tracked subject, including their lean, takes precedence
            # over a bank reconstructed from sparse column observations.
            for name in ('hips', 'head'):
                joint = rig.pose.bones.get(name)
                if joint is not None:
                    point = rig.matrix_world @ joint.head - eye
                    depth = _clear_lane(depth, bearing, record['side'],
                                        point.dot(forward), point.dot(right))
        elif record['kind'] == 'exit':
            depth = max(depth, distance+1.19)
        elif abs(lateral-depth*bearing) < .29:
            depth = max(depth, distance+.39)
    position = eye + depth*(forward+bearing*right)
    position.z = max((ground.matrix_world @ Vector(p)).z for p in ground.bound_box)
    return position, math.atan2(right.y,right.x), eye.copy(), depth


def _smooth_ranges(keys, fps):
    # Suppress a one-key move through the walking lane when a subject first
    # enters the frame. Filter only range, preserve each observed bearing.
    times = np.array([row[0] for row in keys])
    ranges = np.array([row[4] for row in keys])
    for frame,loc,angle,eye,depth in keys:
        dt = np.abs(times-frame)/fps
        weights = np.exp(-.5*(dt/.28)**2)
        distance = max(np.average(ranges,weights=weights),
                       np.max(ranges - 1.8*dt) - .13)
        loc.xy = eye.xy + (loc.xy - eye.xy)*(float(distance)/depth)
        yield frame,loc,angle


def _front_limit(eye, forward, skins, graph, span, focal):
    """Fit the outermost flange entirely in front of the animated silhouettes.

    A hip joint and a constant margin miss leaning subjects, elbows and
    extended feet. Use the walking slab measured from the actual mesh.
    """
    limit = float('inf')
    for body in skins:
        if body.hide_render:
            continue
        ev = body.evaluated_get(graph)
        mat = ev.matrix_world
        base = (mat.translation-eye).dot(forward)
        axis = mat.to_3x3().transposed() @ forward
        near = base+min((v.co.dot(axis) for v in ev.data.vertices),default=float('inf'))
        if near > .15:
            # Apparent pipe diameter is held fixed. The footing radius is
            # .26 for a .38 diameter column and scales with axial range.
            limit = min(limit, (near-.035)/(1.+.26*span/(.38*focal)))
    return limit


def _front_keys(keys, diameters, fps):
    """Anticipate nearby limbs without ever averaging past a clearance bound."""
    t = np.asarray([v[0] for v in keys])
    z = np.asarray([v[-1] for v in keys])
    for frame,loc,angle,eye,depth in keys:
        distance = float(np.min(z+np.abs(t-frame)*1.95/fps))
        factor = distance/depth
        loc.xy = eye.xy+(loc.xy-eye.xy)*factor
        diameters[frame] *= factor
        yield frame,loc,angle


def install(scene, data, retake=None):
    """Add shot-owned, editable geometry only. Existing edits and rigs stay intact."""
    from .compat import action_curves, solid_material
    from .previs_scene import _visibility
    import bpy
    from mathutils import Vector
    saved = scene.frame_current
    materials = {}
    result = dict(changed=0, groups=[])
    fps = max(1., float(data.get('fps', 24)))
    aspect = float(data.get('width',1))/max(1,data.get('height',1))
    try:
        for shot in data.get('shots', ()):
            sid = str(shot['id'])
            if (retake and str(retake)!=sid) or not shot.get('industrial_set'):
                continue
            members = [o for o in scene.objects if str(o.get('octap_previs_shot_id')) == sid]
            camera = next((o for o in members if o.type=='CAMERA' and o.data.type=='PERSP'),None)
            rigs = [o for o in members if o.type=='ARMATURE']
            ground = next((o for o in scene.objects if o.type=='MESH'
                           and str(o.get('octap_set_asset','')).endswith('/ground')
                           and sid in json.loads(o.get('octap_set_views','[]'))),None)
            if ground is None:
                # Single-view blockouts do not acquire their shared view
                # metadata until capture. Match the actual shot-owned floor.
                from .previs_stage_scene import _ground
                ground,_ = _ground(scene, sid)
            if camera is None:
                from .previs_prop_scene import _camera
                try:
                    camera = _camera(scene, shot)
                except ValueError:
                    continue
            if not camera or not ground:
                continue
            from .previs_prop_scene import _skins
            skins = [obj for rig in rigs for obj in _skins(rig)]
            for index,record in enumerate(shot['industrial_set']):
                first, last = record['frames']
                kind = record['kind']
                asset = f'industrial/{sid}/{kind}/{index}'
                if any(o.get('octap_industrial_set')==asset for o in members):
                    continue
                label = {'railing':'通道护栏', 'exit':'出口台阶', 'pumps':'泵房机组', 'riser':'近景立管','intake':'进水管'}[kind]
                keys,diameters = [],{}
                close=kind in ('riser','intake')
                feed=record['side'] if kind=='intake' else record.get('feed',0)
                levels=[]
                stride=1 if close else max(1,round(fps/6))
                for frame in sorted({first,last,*range(first,last+1,stride)}):
                    scene.frame_set(frame)
                    loc, angle, eye, depth = _placement(camera, ground, rigs, record, frame, fps, aspect,(scene.frame_start,scene.frame_end))
                    if keys:
                        previous = keys[-1][2]
                        angle = previous + math.remainder(angle - previous, math.tau)
                    if close:
                        # A depth clamp keeps geometry in front of a crossing
                        # performer, but must not double its apparent width.
                        from .previs_stage_scene import _pixel_focal
                        focal = _pixel_focal(scene,camera,1.)
                        _,nominal = _target(record,frame,focal,fps)
                        times,_,spans = np.asarray(record['observations']).T
                        span = min(np.interp(frame,times,spans),.38*focal/nominal)
                        forward = camera.matrix_world.to_3x3() @ Vector((0.,0.,-1.))
                        forward.z = 0.
                        forward.normalize()
                        near = _front_limit(eye,forward,skins,bpy.context.evaluated_depsgraph_get(),span,focal)
                        if near < depth:
                            loc.xy = eye.xy+(loc.xy-eye.xy)*(near/depth)
                            depth = near
                        diameters[frame] = float(min(1.,span*depth/(.38*focal)))
                        if feed:
                            levels.append(eye.z-loc.z-.26)
                    keys.append((frame,loc,angle,eye,depth))
                root = bpy.data.objects.new(label, None)
                root.empty_display_size = .17
                root['octap_previs_shot_id'] = sid
                root['octap_industrial_set'] = asset
                scene.collection.objects.link(root)
                positions = _front_keys(keys,diameters,fps) if close else _smooth_ranges(keys,fps)
                for frame,loc,angle in positions:
                    root.location = loc
                    root.rotation_euler.z = angle
                    if frame in diameters:
                        root.scale = (diameters[frame],diameters[frame],1.)
                        root.keyframe_insert('scale',frame=frame)
                    root.keyframe_insert('location', frame=frame)
                    root.keyframe_insert('rotation_euler', frame=frame)
                for curve in action_curves(root.animation_data.action):
                    for key in curve.keyframe_points:
                        key.interpolation = 'LINEAR'
                parts = []
                height=float(np.clip(np.median(levels),.7,1.13)) if levels else 1.
                for name,color,(vertices,faces) in _pieces(kind,record['side'],feed,height):
                    mesh = bpy.data.meshes.new(name)
                    mesh.from_pydata(vertices,[],faces)
                    if color not in materials:
                        materials[color] = solid_material(name, (*color,1.), roughness=.65)
                    mesh.materials.append(materials[color])
                    mesh.update()
                    obj = bpy.data.objects.new(name,mesh)
                    scene.collection.objects.link(obj)
                    obj.parent = root
                    obj['octap_previs_shot_id'] = sid
                    obj['octap_industrial_set'] = asset
                    obj['octap_set_asset'] = asset + '/' + str(len(parts))
                    obj['octap_set_views'] = json.dumps([sid])
                    parts.append(obj)
                _visibility([root,*parts],first,last+1)
                result['changed'] += len(parts)
                result['groups'].append(dict(shot=sid, kind=kind, frames=[first,last],
                                             observations=len(record['observations'])))
    finally:
        if scene.frame_current != saved:
            scene.frame_set(saved)
    return result

