"""Conservative insert-shot evidence. No new detector or network downloads.

Work in shot-local pixel coordinates. Only the foreground track is allowed to
supply the crop test. A small complete bystander must not veto a close insert.
"""
import json
from pathlib import Path

import numpy as np


def _evidence():
    if __package__:
        from . import previs_detail_evidence
    else:
        import previs_detail_evidence
    return previs_detail_evidence

_SHOES = {'shoe', 'running shoe', 'dress shoe', 'leather shoe', 'boot',
          'hiking boot', 'sandal', 'slipper', 'foot'}
_HANDS = {'hand', 'glove'}
_OBJECTS = {'cane', 'umbrella', 'bottle', 'cup'}
_LABELS = _SHOES | _HANDS | _OBJECTS | {'leg', 'sleeve', 'sock'}


def _sustained_flexion(joints, height):
    """Read a supported resting pose for a partially occluded bystander."""
    result = {}
    for index, side in enumerate(('left', 'right')):
        shoulder, elbow, wrist = (joints[:, base+index] for base in (5, 7, 9))
        arm = (elbow-shoulder)[:, :2]
        fore = (wrist-elbow)[:, :2]
        a, b = (np.linalg.norm(segment, axis=1) for segment in (arm, fore))
        valid = (np.minimum.reduce([p[:, 2] for p in (shoulder, elbow, wrist)]) > .46)
        valid &= (arm[:, 1] > .03*height) & (b > .33*a) & (b < 1.6*a)
        if valid.sum() < 8:
            continue
        cosine = (arm[valid]*fore[valid]).sum(1)/(a[valid]*b[valid])
        angles = np.arccos(np.clip(cosine, -1., 1.))
        if np.mean(angles > 1.05) >= .72:
            result[side] = round(float(np.clip(np.median(angles), 1.1, 2.32)), 3)
    return result


def _tracks(shot, directory, width, height):
    people = directory / 'people.json'
    if not people.is_file():
        return []
    index = {str(row['id']): row for row in json.loads(people.read_text('utf8'))['tracks']}
    length = shot['end'] - shot['first']
    rows = []
    for actor in shot['actors']:
        ids = actor.get('source_person_ids', [])
        if len(ids) != 1 or str(ids[0]) not in index:
            continue
        track = index[str(ids[0])]
        boxes = {int(run['first'])+i: box for run in track['runs']
                 for i, box in enumerate(run['boxes']) if int(run['first'])+i < length}
        if not boxes:
            continue
        times = sorted(boxes)
        b = np.asarray([boxes[i] for i in times], float) / [width, height, width, height]
        if not np.isfinite(b).all():
            continue
        size = b[:, 2:] - b[:, :2]
        area = np.median(size[:, 0]*size[:, 1])
        pose = directory / ('person-%d-source-pose.npz' % int(track['id']))
        if not pose.is_file():
            continue
        with np.load(pose, allow_pickle=False) as z:
            joints = z['keypoints'][:length]
            conf = joints[:, :, 2].mean(0)
        coverage = np.zeros(length)
        coverage[:len(joints)] = joints[:,13:15,2].mean(1)
        # A low stationary silhouette near an entrance can be a person
        # leaning over. Do not turn it into a second walking passer.
        bend=0.
        valid=(joints[:,0,2]>.45)&(joints[:,[5,6,11,12,15,16],2].min(1)>.38)
        if valid.sum()>=8:
            head,hips,feet=(np.median(joints[valid][:,indices,:2].mean(1),axis=0)
                            for indices in ([0],[11,12],[15,16]))
            leg=feet[1]-hips[1]
            if leg>.075*height and abs(head[1]-hips[1])<.46*leg and abs(head[0]-hips[0])>.3*leg:
                bend=float(np.clip(np.arctan2(head[0]-hips[0],max(0.,hips[1]-head[1])),-1.18,1.18))
        rows.append(dict(actor=str(actor['id']), times=times, boxes=b, size=size,
                         area=area, coverage=len(b)/length, head=float(conf[:5].mean()),
                         upper=float(conf[[5, 6, 11, 12]].mean()), nose=float(conf[0]),
                         ankle=float(conf[[15, 16]].mean()), center=b[:, [0, 2]].mean(1),
                         knees=coverage[times],bend=bend,
                         flexion=_sustained_flexion(joints[[i for i in times if i < len(joints)]], height)))
    return sorted(rows, key=lambda r: r['area']*r['coverage'], reverse=True)


def _cropped(row):
    return (row['coverage'] >= .56 and row['area'] > .057
            and np.mean(row['boxes'][:, 1] < .045) > .62
            and np.median(row['size'][:, 1]) > .37 and row['head'] < .40
            and row['nose'] < .44 and row['upper'] < .41)


def _sample(model, image):
    result = model.predict(image, conf=.026, iou=.45, imgsz=640, max_det=15, verbose=False)[0]
    h, w = image.shape[:2]
    rows = []
    for x1, y1, x2, y2, p, cls in result.boxes.data.cpu().numpy().tolist():
        x, y = (x1+x2)/(2*w), (y1+y2)/(2*h)
        dx, dy = (x2-x1)/w, (y2-y1)/h
        if dx*dy >= .0015:
            rows.append((result.names[int(cls)], p, x, y, dx, dy))
    return rows


def _ribbons(image):
    """Track slender, saturated vertical silhouettes, including split handles."""
    import cv2
    h, w = image.shape[:2]
    hue, sat, val = cv2.split(cv2.cvtColor(image, cv2.COLOR_BGR2HSV))
    mask = np.uint8((sat > 105) & (val > 22))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 2), np.uint8))
    n, ids, stats, centers = cv2.connectedComponentsWithStats(mask)
    out = []
    for i in range(1, n):
        x, y, dx, dy, area = stats[i]
        if dy < .12*h or dx > .19*w or dx < .008*w or dy < 1.48*dx or area < .18*dx*dy:
            continue
        colors = hue[ids == i].astype(float) * np.pi / 90
        circle = np.exp(1j*colors).mean()
        if abs(circle) < .91:
            continue
        out.append((float(centers[i][0]/w), y/h, (y+dy)/h,
                    float(np.angle(circle)*90/np.pi % 180), dx/w))
    return out


def _distance(a, b):
    return abs((a-b+90) % 180 - 90)


def _cadence(signal, fps):
    """Look for repeating sole motion in the lower foreground, in seconds."""
    a = np.asarray(signal, float)
    lo, hi = max(3, round(.36*fps)), min(round(.96*fps), len(a)//2)
    if hi <= lo or np.std(a) < .002:
        return None
    def score(k):
        x, y = a[k:]-a[k:].mean(), a[:-k]-a[:-k].mean()
        return float(np.dot(x, y)/max(1e-9, np.linalg.norm(x)*np.linalg.norm(y)))
    best = max(range(lo, hi+1), key=score)
    return best if score(best) > .22 else None


def _read(directory, length, model, row, cancel, *, exit_only=False):
    import cv2
    movie = cv2.VideoCapture(str(directory / 'input.mp4'))
    picks = set(np.linspace(max(0, length-8) if exit_only else 0, length-1,
                            min(length, 4 if exit_only else 17)).astype(int))
    samples, motion = [], []
    prev = None
    try:
        for i in range(length):
            if i % 8 == 0:
                cancel()
            if not movie.grab():
                break
            if exit_only and i not in picks:
                continue
            ok, frame = movie.retrieve()
            if not ok:
                break
            small = cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA)
            cx = float(np.interp(i, row['times'], row['center']))
            x = max(0, min(210, round(cx*320)-55))
            patch = cv2.cvtColor(small[86:150, x:x+110], cv2.COLOR_BGR2GRAY)
            if prev is not None:
                motion.append(float(cv2.absdiff(prev, patch).mean()/255))
            prev = patch
            if i in picks:
                samples.append((i, cx, _sample(model, frame), _ribbons(small)))
    finally:
        movie.release()
    return samples, motion


def _summary(row, samples, motion, fps):
    feet, arms, hands, legs, props, ribbons = [], [], [], [], [], []
    shoes = {}
    for i, cx, detections, colors in samples:
        for name, score, x, y, w, h in detections:
            if name in _SHOES and score > .046 and abs(x-cx) < .21 and y+h/2 > .54 and w > .028:
                feet.append((i, x, y+h/2, score))
                shoes.setdefault(i, []).append((y+h/2,x,w))
            if name in _HANDS and score >= .042 and w > .045 and y > .21:
                hands.append((i, x, y, score))
            if name == 'sleeve' and score >= .038 and y-h/2 < .095:
                arms.append((i, x, y+h/2, score))
            if name == 'leg' and y-h/2 < .08 and h > .43:
                legs.append((i, x))
            if name in _OBJECTS and score >= .033 and w < .23 and h > .10:
                props.append((i, name, x, y, w, h, score))
        for x, top, bottom, hue, width in colors:
            ribbons.append((i, x, top, bottom, hue, width))
    count = max(1, len(samples))
    def support(obs):
        return len({q[0] for q in obs})/count
    return dict(shoe=support(feet), sleeve=support(arms), glove=support(hands),
                leg=support(legs), cadence=_cadence(motion, fps),
                movement=round(float(np.mean(motion)), 4) if motion else 0.,
                feet=feet, shoes=shoes, arms=arms, hands=hands, props=props, ribbons=ribbons,
                count=count, center=float(np.median(row['center'])))


def _foot_candidate(row,s):
    return (s['shoe'] >= .47 and s['sleeve'] < .17 and s['glove'] < .18
            and (s['leg'] >= .17 or row['ankle'] > .29)
            and s['movement'] > .009)


def _classify(row, s):
    # Shoes alone often fire on a glove, particularly with a curved grip.
    arm_wins = s['sleeve'] > s['leg']+.16 and s['glove'] >= .2 and row['ankle'] < .29
    if s['sleeve'] >= .22 and s['glove'] >= .11 and (s['leg'] < .32 or arm_wins):
        return 'grip'
    if _foot_candidate(row,s) and s['cadence']:
        return 'foot'
    return None


def _item(s, kind, linked=None):
    """Demand repeated support at the actual grip/shaft. Never match on colour alone."""
    hits = []
    for i, name, x, y, w, h, score in s['props']:
        if kind == 'foot':
            if name not in ('cane', 'umbrella') or abs(x-s['center']) < .115 or y-h/2 > .12:
                continue
            if h < .23 or w > .135:
                continue
        else:
            if not any(abs(i-j) <= 1 and abs(x-hx) < .17 and abs(y-hy) < .32
                       for j, hx, hy, _ in s['arms']+s['hands']):
                continue
        color = next((c for j, u, a, b, c, _ in s['ribbons']
                      if j == i and abs(x-u) < max(.035, w*.6) and a < y+h/2 and b > y-h/2), None)
        hits.append((i, name, x, color, score))
    if linked and linked.get('hue') is not None:
        # An insert can classify the same hook as a bottle. Require both a
        # matching shaft and observed sleeve/hand adjacency across the cut.
        pins = [(i, x) for i, x, a, b, c, w in s['ribbons']
                if _distance(c, linked['hue']) < 14 and b > .5
                and any(i == j and abs(x-u) < .16 and abs(a-v) < .36
                        for j, u, v, _ in s['arms']+s['hands'])]
        if len({i for i, x in pins}) >= max(2, s['count']*.17):
            return dict(prop=linked['prop'], side=linked['side'], hue=linked['hue'],
                        points=pins, linked=True)
    if kind == 'grip' and linked and linked.get('prop') in ('cane','folded_umbrella'):
        # This is a search seed only. Require a repeated matching class at
        # the actual hand, then validate the independent contour in collect.
        label = 'umbrella' if linked['prop']=='folded_umbrella' else 'cane'
        pins = [(i,x) for i,name,x,c,_ in hits if name==label
                and (c is None or linked.get('hue') is None)
                and any(i==j and abs(x-u)<.13 for j,u,_,_ in s['hands'])]
        if (len({i for i,_ in pins}) >= max(3, .22*s['count'])
                and np.ptp([x for _,x in pins]) < .35):
            return dict(prop=linked['prop'], side=linked['side'], hue=None, points=pins,
                        linked=True, verify_contour=True)
    if not hits:
        return {}
    name = max(sorted({q[1] for q in hits}), key=lambda n: sum(q[-1] for q in hits if q[1] == n))
    hits = [q for q in hits if q[1] == name]
    if len({q[0] for q in hits}) < max(3, s['count']*.24):
        return {}
    if name in ('cup', 'bottle') and (s['glove'] < .22 or np.median([q[-1] for q in hits]) < .23):
        return {}
    hues = [q[3] for q in hits if q[3] is not None]
    hue = None
    if len(hues) >= 2:
        mean = np.exp(np.array(hues)*1j*np.pi/90).mean()
        if abs(mean) > .88:
            hue = round(float(np.angle(mean)*90/np.pi % 180), 2)
    x = float(np.median([q[2] for q in hits]))
    return dict(prop='folded_umbrella' if name == 'umbrella' else name,
                hue=hue, side='right' if x > (s['center'] if kind=='foot' else .5) else 'left',
                points=[(q[0], q[2]) for q in hits])


def _trace(samples, left=.07, right=.93):
    frames={}
    for t,x in samples:
        frames.setdefault(t,[]).append(x)
    if not frames:
        return []
    samples = [(t,np.median(frames[t])) for t in sorted(frames)]
    p = np.array(samples, float)
    return [[int(t), round(float(np.clip(np.median(p[max(0,k-1):k+2,1]),left,right)),4)]
            for k,t in enumerate(p[:,0])]


def _sleeves(arms,grip):
    trace=np.asarray(grip)
    groups={}
    for t,u,v,_ in arms:
        if (abs(u-np.interp(t,trace[:,0],trace[:,1])) < .16
                and abs(v-np.interp(t,trace[:,0],trace[:,2])) < .28):
            groups.setdefault(int(t),[]).append(u)
    return [[t,round(float(np.median(values)),5)] for t,values in sorted(groups.items())
            if np.ptp(values) <= .12]


def _plan(row, s, kind, fps, linked):
    item = _item(s, kind, linked if kind == 'grip' else None)
    if kind == 'grip' and not item:
        return None
    evidence = {key:round(s[key], 3) for key in ('shoe','glove','sleeve','leg','movement')}
    evidence['samples'] = s['count']
    plan = dict(actor=row['actor'], kind=kind, evidence=evidence, **item)
    if kind == 'foot':
        step = s['cadence']
        first = min(q[0] for q in s['feet'])
        near = max((q for q in s['feet'] if q[0] == first), key=lambda q:q[2])
        bottoms = np.array([q[2] for q in s['feet']])
        lift = min(.125, max(.052, float(np.ptp(np.percentile(bottoms,[15,85])))*.56))
        plan.update(step_frames=step, speed=round(.44*fps/step, 4),
                    lift=round(lift, 4), phase=-first/step,
                    lead='right' if near[1] > s['center'] else 'left',
                    baseline=round(float(np.clip(np.percentile(bottoms, 82), .63, .88)), 4))
        evidence['stride'] = dict(length=.44, source='prior')
    if item.get('linked'):
        for k in ('step_frames','speed','lift','phase','lead'):
            if k in linked:
                plan[k] = linked[k]
    if kind == 'grip':
        plan['trace'] = _trace(plan.pop('points'), .29, .71)
    else:
        plan.pop('points',None)
        plan['trace'] = _trace(zip(row['times'][::4], row['center'][::4]),.25,.75)
    return plan


def _passing_pair(rows, crossing, fps):
    """Measure separation on shared exposures, not whole-track medians."""
    anchor = next((r for r in rows if r['actor'] in crossing), None)
    if anchor is None:
        return None
    sign = np.sign(crossing[anchor['actor']][2])
    candidates = []
    for other in rows:
        if other is anchor or other.get('bend') or other['times'][0] <= anchor['times'][0]:
            continue
        ticks, i, j = np.intersect1d(anchor['times'], other['times'], return_indices=True)
        if (len(ticks) < max(6, round(.30*fps)) or ticks[-1] != anchor['times'][-1]
                or len(ticks) != len(other['times']) or np.max(np.diff(ticks)) > 1):
            continue
        x,y = anchor['center'][i],other['center'][j]
        a,b = anchor['boxes'][i],other['boxes'][j]
        dx,dy = (float(np.median(t[-2:])-np.median(t[:2])) for t in (x,y))
        offset = float(np.median(y-x))
        height = np.median(a[:,3]-a[:,1])
        if (min(sign*dx,sign*dy) < .022 or abs(dx-dy) > .018
                or not .018 < -sign*offset < .085 or np.any(sign*(x-y) < .012)
                or abs(dy) < .6*np.abs(np.diff(y)).sum()
                or np.median(abs(b[:,3]-b[:,1]-height)) > .20*height
                or np.median(abs(b[:,3]-a[:,3])) > .20*height):
            continue
        candidates.append(dict(leader=anchor['actor'], follower=other['actor'],
                               offset=round(offset,5), delta=round(dy,5),
                               nearer=bool(np.median(b[:,3]-a[:,3]) > 0)))
        if (height>0 and min(a[:,1].min(),b[:,1].min())>.01
                and max(a[:,3].max(),b[:,3].max())<.985
                and abs(np.median(b[:,3]-a[:,3]))>.04*height):
            candidates[-1]['relative_height']=round(float(np.median(b[:,3]-b[:,1])/height),4)
    return candidates[0] if len(candidates)==1 else None


def _framing(rows, fps):
    """Sample the upper silhouette separately from feet or burned-in mattes."""
    row=rows[0]
    frames=np.asarray(row['times'])
    boxes=row['boxes']
    good=(boxes[:,0]>.012)&(boxes[:,2]<.988)
    if not good.any():
        return {}
    # Restore a truncated shoulder from the nearest uncut span. Never use
    # the centre of the visible fragment as the actor's actual centre.
    spans=np.interp(frames,frames[good],row['size'][good,0])
    centers=np.where(boxes[:,0]<=.012,boxes[:,2]-spans*.5,
             np.where(boxes[:,2]>=.988,boxes[:,0]+spans*.5,row['center']))
    samples=[]
    crop=[]
    knees=row.get('knees')
    for t in sorted(set(frames[::max(1,round(.16*fps))])|{frames[-1]}):
        mask=np.abs(frames-t)<=.185*fps
        samples.append([int(t),*[round(float(np.median(v[mask])),5)
                                 for v in (centers,boxes[:,1],spans)]])
        if knees is not None:
            # A missing knee alone can mean occlusion. Require a broad
            # foreground touching the lower edge as well.
            clipped = np.clip((np.median(boxes[mask,3])-.78)/.08,0.,1.)
            large = np.clip((np.median(spans[mask])-.19)/.1,0.,1.)
            upper = np.clip((.52-np.median(knees[mask]))/.32,0.,1.)
            crop.append(round(float(clipped*large*upper),4))
    crossing={}
    # Distinguish a passing person from common pan by requiring both real
    # displacement and separation from the dominant foreground track.
    for other in rows[1:]:
        span=other['times'][-1]-other['times'][0]
        if span<fps*.38 or len(other['times'])<max(6,span*.7):
            continue
        x=other['center']
        track=np.interp(other['times'],frames,centers)
        delta=float(np.median(x[-3:])-np.median(x[:3]))
        shift=float(np.median(track[-3:])-np.median(track[:3]))
        side=np.sign(np.median(x)-centers[-1])
        if (not crossing and abs(delta)>.055 and abs(delta-shift)>.06 and abs(delta)>.52*np.abs(np.diff(x)).sum()
                and np.median(other['boxes'][:,3])>.72 and np.min(x)>.07 and np.max(x)<.93
                and abs(np.median(x)-centers[-1])>.16 and side*delta<0
                and other['times'][-1]>=frames[-1]-1):
            crossing[other['actor']]=[other['times'][0],other['times'][-1],round(delta,5)]
    plan=dict(framing=samples,crossing=crossing)
    if crossing:
        pair = _passing_pair(rows[1:],crossing,fps)
        if pair:
            follower = next(r for r in rows if r.get('actor') == pair['follower'])
            crossing[pair['follower']] = [follower['times'][0],follower['times'][-1],pair.pop('delta')]
            plan['passing_pair'] = pair
    if crop and max(crop)>.45:
        plan['upper_crop']=crop
        plan['late_edges']={a['actor']:int(a['times'][-1]) for a in rows[1:]
             if a['actor'] not in crossing and a['times'][0]>.67*frames[-1]
             and len(a['times'])>.6*fps and a['times'][-1]>.9*frames[-1]
             and (np.median(a['center'])<min(.25,centers[-1]-.15)
                  or np.median(a['center'])>max(.75,centers[-1]+.15))
             and np.median(a['boxes'][:,3])>.70}
        plan['leaning']={a['actor']:round(a['bend'],4) for a in rows[1:]
                         if a['actor'] in plan['late_edges'] and a.get('bend')}
        plan['resting_arms']={a['actor']:a['flexion'] for a in rows[1:]
                              if a.get('flexion') and a['actor'] not in crossing
                              and not a.get('bend') and np.ptp(a['center'])<.08}
    return plan


def _carry(previous, row, length, reverse=False):
    plan = {k:previous[k] for k in ('side','prop','hue','step_frames','lead','speed','lift','shaft_length') if k in previous}
    plan.update(actor=row['actor'], kind='approach', reverse=reverse,
                phase=previous.get('phase',0)-length/previous['step_frames'],
                trace=_trace(zip(row['times'][::max(1,length//14)],row['center'][::max(1,length//14)])))
    return plan


def _recedes(shot, row):
    n = shot['end']-shot['first']
    w = row['size'][:,0]
    return (row['coverage'] >= .8 and row['upper'] >= .43 and row['ankle'] <= .37
            and np.median(w[-max(1,n//6):]) < .76*np.percentile(w, 85)
            and np.median(row['boxes'][:,3]) >= .76)


def _entrance(shot, row, folder, plan, model, cancel, *, stage=None):
    # The door was measured separately, before looking for a carried object.
    if not stage or not _evidence().verified(stage,entrance=True) or not _recedes(shot,row):
        return None
    n = shot['end']-shot['first']
    w = row['size'][:,0]
    samples, _ = _read(folder, n, model, row, cancel, exit_only=True)
    side = 1 if plan['side']=='right' else -1
    anchors = {i for i, cx, labels, colors in samples for name, prob, x, y, dx, dy in labels
               if name in ('umbrella','cane') and prob > .05 and dy > dx*4 and y > .52
               and .018 < side*(x-cx) < min(.2,w[-1]*.85)}
    if len(anchors)<2:
        return None
    result = _carry(plan,row,n)
    result['evidence'] = dict(edge_grip_samples=len(anchors), receding=True, stage=stage)
    result['end_width'] = round(float(np.median(w[-max(1,n//10):])),4)
    return result


def _overlap_tails(rows, length, fps):
    """A short loss behind a larger passing track is not a cut or an exit."""
    tails=[]
    for row in rows:
        t=row['times'][-1]
        if not 0 < length-1-t <= .48*fps:
            continue
        a=row['boxes'][-1]
        if a[0]<.04 or a[2]>.96:
            continue
        for other in rows:
            if other is row or other['times'][-1]<length-2 or t not in other['times']:
                continue
            b=other['boxes'][other['times'].index(t)]
            overlap=np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2])
            if (b[3]-b[1] > a[3]-a[1] and min(overlap)>0
                    and np.prod(overlap)>.16*np.prod(a[2:]-a[:2])):
                tails.append(row['actor'])
                break
    return tails


def _witnesses(shot, rows, plan):
    plan['background'] = {row['actor']:round(float(np.median(row['center'])),4) for row in rows[1:]}
    # A moving field of view reveals stationary background people before
    # detector confidence peaks. Do not pop them into the middle of the set.
    if plan['kind'] in ('approach','foot'):
        plan['fixed_witnesses']=[row['actor'] for row in rows[1:]
            if row['coverage']>=.12 and len(row['times'])>=8 and np.ptp(row['center'])<.05
            and np.min(row['boxes'][:,0])>.06 and np.max(row['boxes'][:,2])<.94
            and (row['times'][-1]>=shot['end']-shot['first']-2
                 or row['actor'] in plan.get('occluded_tails',())
                 or (row['coverage']>.6 and row['area']<.032))]


def _attach(shot, rows, plan):
    if 'background' not in plan:
        _witnesses(shot,rows,plan)
    role = shot.get('stage_roles',{})
    for actor in role.get('actors',[]):
        if str(actor['actor']) == plan['actor']:
            actor['role']='principal'
        elif actor.get('role') == 'principal':
            actor['role']='background'
    shot['detail_view']=plan


def _protected(shot, rows):
    """Allow additional observations without transferring ownership of the shot."""
    if reason := _evidence().reserved(shot):
        return reason
    if len(rows) != len(shot['actors']) or len({r['actor'] for r in rows}) != len(rows):
        return 'incomplete_tracks'
    if any(r['area'] > .40*rows[0]['area'] or _cropped(r) for r in rows[1:]):
        return 'competing_subject'
    return ''


def _nominate(shot, rows, plan, reason):
    if not reason:
        _witnesses(shot,rows,plan)
        if not _evidence().background_supported(plan):
            reason = 'unmeasured_background_actor'
    if reason:
        # The normal actor, prop, contact and camera paths still own this cut.
        # In particular, don't populate detail_view, which inhibits pair gait.
        plan.update(applied=False, scope='observation', reason=reason)
        shot.setdefault('detail_candidates', []).append(plan)
        return False
    plan['scope']='insert'
    _attach(shot, rows, plan)
    return True


def collect(data, folder, cancel):
    """Fail closed on weak observations, missing checkpoints and complex staging."""
    try:
        from .previs_footwear import _model
    except ImportError:
        from previs_footwear import _model
    shots = data['shots']
    fps = float(data['fps'])
    tracks, paths, openings = [], [], {}
    for shot in shots:
        cancel()
        directory = Path(folder)/('shot-%02d'%int(shot['id']))
        paths.append(directory)
        if not shot.get('actors') or shot.get('detail_view'):
            tracks.append([])
            continue
        rows = _tracks(shot,directory,data['width'],data['height'])
        # A complete passer can have a longer track than a clipped foreground.
        rows.sort(key=_cropped, reverse=True)
        tracks.append(rows)
        if rows and _recedes(shot,rows[0]) and not _protected(shot,rows):
            # Local structure is observable even without any later insert.
            # It does not supply a gait, identify a prop or transfer ownership.
            setting = _evidence().stage(data,shot,directory,rows,cancel,entrance=True)
            if setting:
                openings[len(tracks)-1]=setting
                shot['detail_structure']=setting
    model = None
    for i, (shot,rows) in enumerate(zip(shots,tracks)):
        n=shot['end']-shot['first']
        if not rows or not _cropped(rows[0]) or not .42*fps <= n <= 15*fps:
            continue
        cancel()
        try:
            if model is None:
                model = _model(_LABELS)
                if model is None:
                    return
            samples, motion = _read(paths[i],n,model,rows[0],cancel)
        except InterruptedError:
            raise
        except (ImportError, OSError, ValueError, RuntimeError) as exc:
            if 'out of memory' in str(exc).lower() or 'cuda error' in str(exc).lower():
                raise
            print('Insert detector unavailable:', type(exc).__name__,flush=True)
            return
        scores = _summary(rows[0], samples, motion, fps)
        steps={}
        if _foot_candidate(rows[0],scores):
            if __package__:
                from .previs_detail_steps import estimate
            else:
                from previs_detail_steps import estimate
            steps = estimate(paths[i],rows[0],scores,fps,cancel)
            if steps:
                scores['cadence']=steps['step_frames']
        kind = _classify(rows[0],scores)
        if not kind:
            continue
        prev = shots[i-1].get('detail_view',{}) if i else {}
        plan = _plan(rows[0], scores, kind, fps, prev)
        if not plan:
            continue
        evidence = _evidence()
        camera = evidence.camera(data, shot)
        plan['evidence']['camera'] = camera
        reason = _protected(shot, rows)
        if camera.get('preserve'):
            reason = reason or 'protected_camera'
        if data.get('held_prop_mode')!='AUTO':
            if kind=='grip':
                continue
            for key in ('prop','side','hue'):
                plan.pop(key,None)
        if plan.get('linked') and 'step_frames' in plan:
            plan['phase'] += (shots[i-1]['end']-shots[i-1]['first'])/plan['step_frames']
        if kind=='foot':
            if plan.get('hue') is not None:
                sign=1 if plan['side']=='right' else -1
                anchors=[(t,u) for t,u,a,b,c,w in scores['ribbons']
                         if _distance(c,plan['hue'])<8 and a<.08 and b>.24
                         and .125<sign*(u-scores['center'])<.42 and w<.13]
                if len({t for t,_ in anchors}) >= max(4,.42*scores['count']):
                    plan['shaft_trace']=_trace(anchors)
                    if steps and plan.get('prop')=='folded_umbrella':
                        ends=[b for t,u,a,b,c,w in scores['ribbons'] if (t,u) in anchors and b<.90]
                        if len(ends)>=4:
                            # Recover the hanging tip from the canopy to sole
                            # separation in the low camera's vertical field.
                            clearance=(plan['baseline']-float(np.median(ends)))*1.51*36/46*data['height']/data['width']
                            plan['shaft_length']=round(float(np.clip(.70-clearance,.47,.562)),4)
            if steps:
                plan.update(steps)
                plan['evidence']['alternating_steps']=True
                if camera.get('translation'):
                    stride = evidence.step_length(scores.get('shoes',{}), plan, data['height']/data['width'])
                    if stride:
                        plan['evidence']['stride'] = stride
                plan['speed'] = round(plan['evidence']['stride']['length']*fps/steps['step_frames'],4)
            else:
                reason = reason or 'no_alternating_support'
        if kind=='grip':
            if plan.get('linked') and 'shaft_length' in prev:
                plan['shaft_length']=prev['shaft_length']
            if __package__:
                from .previs_detail_handle import estimate as trace_handle
            else:
                from previs_detail_handle import estimate as trace_handle
            grip = trace_handle(paths[i],n,plan,fps,cancel)
            if plan.pop('verify_contour',False):
                if not grip:
                    continue
                plan['evidence']['link']='matching_class_hand_and_contour'
            if grip:
                plan['grip_trace']=grip
                plan['evidence']['hook_samples']=len(grip)
                sleeves=_sleeves(scores['arms'],grip)
                if len(sleeves)>=3:
                    plan['sleeve_trace']=sleeves
            if not grip and plan.get('prop') in ('folded_umbrella','cane'):
                reason = reason or 'unconfirmed_grip'
        if not reason:
            stage = evidence.stage(data,shot,paths[i],rows,cancel)
            if stage:
                plan['evidence']['stage']=stage
            elif len(rows)>1:
                reason = 'unconfirmed_background'
            elif kind=='foot' and not camera.get('translation'):
                reason = 'unconfirmed_travel'
        if not _nominate(shot, rows, plan, reason):
            continue
        if (i and kind=='foot' and i-1 in openings and not prev
                and plan.get('prop') in ('folded_umbrella','cane')):
            prior = shots[i-1]
            opening=_entrance(prior,tracks[i-1][0],paths[i-1],plan,model,cancel,stage=openings[i-1])
            if opening:
                opening['evidence']['camera']=evidence.camera(data,prior)
                if opening['evidence']['camera'].get('preserve'):
                    continue
                opening.update(_framing(tracks[i-1],fps))
                if __package__:
                    from .previs_detail_carry import observe as observe_carry
                else:
                    from previs_detail_carry import observe as observe_carry
                observe_carry(data,shots[i-1],paths[i-1],opening,cancel)
                opening['occluded_tails']=_overlap_tails(tracks[i-1][1:],
                    shots[i-1]['end']-shots[i-1]['first'],fps)
                if _nominate(prior,tracks[i-1],opening,''):
                    plan['linked']=True
        if kind=='grip' and plan.get('linked') and 'step_frames' in plan and i+1<len(shots):
            # At a cut a sub-exposure portrait has no usable gait measurement.
            after=shots[i+1]
            m=after['end']-after['first']
            if (len(tracks[i+1])==1 and 0<m<=fps*.14
                    and not _protected(after, tracks[i+1])):
                row=tracks[i+1][0]
                if row['nose']>.82 and row['upper']>.63 and row['ankle']<.22 and row['area']>.18:
                    setting=evidence.stage(data,after,paths[i+1],tracks[i+1],cancel,portrait=True)
                    if not setting:
                        continue
                    tail=_carry(plan,row,-n,True)
                    tail.update(_framing([row],fps))
                    tail['evidence']=dict(brief_portrait=True, inferred_continuity=True,
                                          stage=setting, camera=evidence.camera(data,after))
                    _nominate(after,[row],tail,'')
    if any(shot.get('detail_view') for shot in shots):
        if __package__:
            from .previs_stage_roles import merge_review
        else:
            from previs_stage_roles import merge_review
        previous=None
        for shot in shots:
            detail=shot.get('detail_view',{})
            lead=next((a for a in shot['actors'] if str(a['id'])==detail.get('actor')),None)
            if lead and previous and (detail.get('linked') or detail.get('reverse')):
                identity=previous.get('color_id',previous['id'])
                if not any(a is not lead and str(a.get('color_id',a['id']))==str(identity)
                           for a in shot['actors']):
                    lead['color_id']=identity
                    for a in shot.get('stage_roles',{}).get('actors',[]):
                        if str(a['actor'])==detail['actor']:
                            a['color']=identity
            previous=lead
        merge_review(data,data,None)

