"""Two-hand shaft observations, measured on distinct source exposures."""
import re

import cv2
import numpy as np


_KIND = re.compile(r'\b(flutes?|recorders?|clarinets?|piccolos?|oboes?|tin whistles?|'
                   r'wind instruments?|woodwinds?|pipes?|tubes?|rods?|sticks?|batons?|poles?|reeds?)\b')
_ACTIVE = re.compile(r'\b(play(?:s|ing)?|blow(?:s|ing)?|hold(?:s|ing)?|grip(?:s|ping)?|'
                     r'grasp(?:s|ing)?|lift(?:s|ing)?|us(?:es?|ing))\b')
_NEGATIVE = re.compile(r'\b(no|not|empty|without|background|audio|video|music stand|fishing|'
                       r'hockey|baseball|ski|walking|selfie|billiard|cue|curtain|microphone)\b')


def hint(semantic):
    for group in ('entities','subjects','held_items'):
        for subject in semantic.get(group,()):
            if subject.get('role') in ('landmark','prop','background','crowd'):
                continue
            for phrase in [subject.get('description'),*(subject.get('actions') or ())]:
                text = str(phrase or '').lower().replace('_',' ')
                act = _ACTIVE.search(text)
                if not act or _NEGATIVE.search(text):
                    continue
                match = _KIND.search(text,act.end())
                if match and match.start()-act.end()<42:
                    return dict(kind='shaft',description=text[:150],
                                side=subject.get('side') or subject.get('position') or 'unknown')


def _basis(pose):
    """A wrist can be one palm-width from the centreline. Do not infer a second wrist."""
    if min(pose[0,2],pose[9,2],pose[10,2])<.37 or pose[1:3,2].max()<.33:
        return
    hands = pose[9:11,:2]
    nose = pose[0,:2]
    eye = np.average(pose[1:3,:2],axis=0,weights=np.maximum(.01,pose[1:3,2]))
    span = np.linalg.norm(hands.mean(0)-nose)
    d = np.linalg.norm(hands-nose,axis=1)
    if (span<25 or d.min()<.36*span or d.max()>1.72*span
            or not .08*span<np.linalg.norm(hands[0]-hands[1])<1.28*span
            or not .035*span<np.linalg.norm(nose-eye)<.5*span):
        return
    # The nose-to-eye vector contains profile foreshortening. Preserve only
    # part of its lateral component as the mouth usually sits behind the nose.
    mouth = nose+(nose-eye)*[.23,.83]
    aim = hands.mean(0)-mouth
    if np.linalg.norm(aim)<.46*span:
        return
    return mouth,aim/np.linalg.norm(aim),span,hands


def _sample(image, coords):
    grid = np.ascontiguousarray(coords,np.float32)
    return cv2.remap(image,grid,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).astype(np.float32)


def _line(image, basis):
    """Require two contrasting edges and coherent interior from face through both hands."""
    mouth,aim,span,hands = basis
    angles = np.linspace(-.62,.62,35)
    direction = np.stack((np.cos(angles),np.sin(angles)),1)@np.array([aim,[-aim[1],aim[0]]])
    direction = np.repeat(direction,9,axis=0)
    side = direction[:,::-1]*[-1,1]
    shift = np.tile(np.linspace(-.15,.15,9),len(angles))
    anchor = mouth+side*shift[:,None]*span
    t = np.linspace(.065,1.12,23)
    points = anchor[:,None]+direction[:,None]*span*t[None,:,None]
    h,w = image.shape[:2]
    inside = ((points>1)&(points<[w-2,h-2])).all(2)
    center = _sample(image,points)
    normal = side[:,None]*span
    left,right = [_sample(image,points+sign*.105*normal) for sign in (-1.,1.)]
    # The centre strip must stand out on *both* sides. A lone wall edge,
    # or the boundary between two sleeves, is insufficient.
    dist = lambda x: np.linalg.norm(x,axis=2)
    separation = np.minimum(dist(center-left),dist(center-right))
    reference = np.median(center[:,:10],axis=1)
    consistent = dist(center-reference[:,None])<66
    contrast = np.clip((separation-23)/88,0.,1.)*consistent*inside
    observed = (separation>42)&consistent&inside
    cross = np.abs(np.sum((hands-anchor[:,None])*side[:,None],axis=2))/span
    along = np.sum((hands-anchor[:,None])*direction[:,None],axis=2)/span
    score = contrast.mean(1)-.19*abs(shift)-.11*cross.mean(1)
    valid = ((observed[:,:10].sum(1)>=6)&(observed[:,10:].sum(1)>=4)
             &(observed.sum(1)>=13)&(cross.max(1)<.56)&(along.min(1)>.22)
             &(along.max(1)<1.54)&(cross.min(1)<.37))
    if not valid.any():
        return
    i = int(np.argmax(np.where(valid,score,-np.inf)))
    if score[i]<.29:
        return
    # Reject a line continuing above the face. The item must terminate
    # near the face rather than simply pass behind it.
    axis,origin,color = direction[i],anchor[i],reference[i]
    samples = np.linspace(-.42,1.83,91)
    trace = origin+axis*span*samples[:,None]
    strip = _sample(image,trace[None])[0]
    mask = ((trace>0)&(trace<[w-1,h-1])).all(1)&(np.linalg.norm(strip-color,axis=1)<65)
    precursor = np.linalg.norm(strip-color,axis=1)<32
    if (mask & precursor & (samples<-.14)).sum()>5:
        return
    # Follow through narrow occlusions. A missing endpoint at a hard image
    # boundary is marked as cropped, never counted as a size measurement.
    match = np.flatnonzero(mask & (samples>-.14))
    if not len(match) or samples[match[0]]>.22:
        return
    tail = np.flatnonzero(mask & (samples>.60))
    if not len(tail):
        return
    for k in np.flatnonzero(np.diff(tail)>8):
        if samples[tail[k]]>.84:
            tail = tail[:k+1]
            break
    end = trace[tail[-1]]
    cropped = np.min([*end,w-end[0],h-end[1]])<.10*span
    if samples[tail[-1]]<.78 and not cropped:
        return
    near = np.flatnonzero(precursor & mask & (samples>-.10))
    close = trace[near[0]] if len(near) and samples[near[0]]<.16 else trace[match[0]]
    return dict(near=close,far=end,axis=axis,color=color,span=span,score=float(score[i]),
                cropped=bool(cropped),along=along[i],cross=cross[i])


def _run(rows, fps):
    """One sustained, unambiguous hand order. Never bridge a release or a changed owner."""
    groups = []
    previous = None
    for i,row in sorted(rows.items()):
        if (previous is None or i-previous>.36*fps
                or np.dot(row['axis'],rows[previous]['axis'])<.78
                or np.linalg.norm(row['color']-rows[previous]['color'])>135):
            groups.append([])
        groups[-1].append(i)
        previous = i
    best = max(groups,key=len,default=[])
    if (len(best)<7 or best[-1]-best[0]<.48*fps
            or np.median([rows[i]['score'] for i in best])<.41):
        return
    order = np.array([rows[i]['along'][1]-rows[i]['along'][0] for i in best])
    if abs(np.median(order))<.105 or abs(np.mean(np.sign(order)))<.63:
        return
    return {i:rows[i] for i in best}, (['left','right'] if np.median(order)>0 else ['right','left'])


def _follow(image, seed, previous):
    """Track the measured appearance through a close crop without counting it as wrist evidence."""
    ratio = min(1.,512./max(image.shape[:2]))
    if ratio<1.:
        image = cv2.resize(image,None,fx=ratio,fy=ratio,interpolation=cv2.INTER_AREA)
    error = image.astype(np.float32)-seed['color']
    mask = (np.sum(error*error,axis=2)<70**2).astype(np.uint8)
    n,labels,stats,_ = cv2.connectedComponentsWithStats(mask)
    for j in 1+np.argsort(-stats[1:,-1])[:4]:
        x,y,w,h,area = stats[j]
        if area<.013*(ratio*seed['span'])**2 or max(w,h)<.4*ratio*seed['span']:
            continue
        points = np.argwhere(labels==j)[:,::-1].astype(float)/ratio
        center = points.mean(0)
        vals,axes = np.linalg.eigh(np.cov(points.T))
        if vals[1]<8*vals[0]:
            continue
        axis = axes[:,-1]
        if axis@previous['axis']<0:
            axis = -axis
        if axis@previous['axis']<.90:
            continue
        low,high = np.percentile((points-center)@axis,[.8,99.2])
        near,far = center+low*axis,center+high*axis
        if (np.linalg.norm(near-previous['near'])>.5*seed['span']
                or high-low<.56*seed['span']):
            continue
        return dict(near=near,far=far,axis=axis,cropped=True)


def _extend(data,shot,person,records,images,cancel):
    # Missing hands at the crop are not evidence of release. A measured
    # continuation at the border can still carry the two established grips.
    fps = data['fps']
    count = shot['end']-shot['first']
    lo,hi = min(records),max(records)
    repeated = set(shot.get('repeated_exposures') or ())
    before = set(range(max(0,lo-round(.32*fps)),lo))-repeated
    after = set(range(hi+1,min(count,hi+1+round(1.4*fps))))-repeated
    previous = records[hi]
    first = records[lo]
    prefix = {}
    for i,image in images(data,shot['first'],before | after,cancel):
        if i<lo:
            line = _follow(image,first,first)
            if line is not None:
                prefix[i] = line
            continue
        if i-max(records)>.15*fps:
            break
        line = _follow(image,records[hi],previous)
        if not line:
            continue
        pose = person['pose'][i]
        if pose[9:11,2].min()>.46:
            hands = pose[9:11,:2]-line['near']
            side = line['axis'][::-1]*[-1,1]
            if np.max(abs(hands@side))>.65*records[hi]['span'] or min(hands@line['axis'])<0:
                break
        # Suffix recovery requires a crop, not a prop held up alone.
        h,w = image.shape[:2]
        witness = line['far']
        if records[hi]['cropped']:
            # A wrist moving through the lower crop can temporarily split
            # the component. Check the projected previous visible length.
            length = np.linalg.norm(records[hi]['far']-records[hi]['near'])
            witness = line['near']+max(length,np.linalg.norm(witness-line['near']))*line['axis']
        if np.min([*witness,w-witness[0],h-witness[1]])>.20*records[hi]['span']:
            break
        records[i] = previous = line
    for i in sorted(prefix,reverse=True):
        if min(records)-i>.15*fps:
            break
        records[i] = prefix[i]


def measure(data,shot,people,candidate,images,package,smooth,cancel):
    if not candidate or not people or data.get('block_model','REFERENCE')!='REFERENCE':
        return []
    fps = float(data['fps'])
    stride = max(1,round(fps/14))
    repeated = set(shot.get('repeated_exposures') or ())
    matches = []
    for person in people:
        if (shot['actors'][person['segment']].get('schematic')
                or any(x.get('actor')==person['actor'] for x in shot['held_props'])):
            continue
        bases = {}
        for i,p in enumerate(person['pose']):
            if i in repeated or (bases and i-next(reversed(bases))<stride):
                continue
            b = _basis(p)
            if b is not None:
                bases[i] = b
        if len(bases)<7:
            continue
        lines = {}
        for i,image in images(data,shot['first'],bases,cancel):
            line = _line(image,bases[i])
            if line is not None:
                lines[i] = line
        run = _run(lines,fps)
        if run:
            matches.append((person,*run))
    if len(matches)!=1:
        return []
    person,rows,hands = matches[0]
    offset = shot['first']+1
    evidence_frames = [offset+i for i in rows]
    confidence = np.median([row['score'] for row in rows.values()])
    color = np.median([row['color'] for row in rows.values()],axis=0)[::-1]
    _extend(data,shot,person,rows,images,cancel)
    indices = sorted(rows)
    near = smooth(np.array([rows[i]['near'] for i in indices]))
    axes = smooth(np.array([rows[i]['axis'] for i in indices]))
    axes /= np.maximum(.001,np.linalg.norm(axes,axis=1,keepdims=True))
    distances = np.array([np.linalg.norm(rows[i]['far']-rows[i]['near']) for i in indices])
    far = near+axes*smooth(distances)[:,None]
    frames = [offset+i for i in indices]
    keys = [[f,*np.round(a,2).tolist(),*np.round(b,2).tolist(),round(float(d),2),0.]
            for f,a,b,d in zip(frames,near,far,distances)]
    face = [[f,*np.round(person['face'][i],2).tolist()] for f,i in zip(frames,indices) if person['visible'][i]]
    evidence = dict(method='near_face_two_hand_contour',semantic=candidate['description'],
                    contact='hold',observed=evidence_frames,
                    tracked=[f for f in frames if f not in evidence_frames],
                    cropped=[offset+i for i in indices if rows[i]['cropped']],
                    contour_score=round(float(confidence),3))
    result = package(shot,person,candidate,keys,face,hands,evidence,min(.93,.46+.64*confidence))
    # Keep face observations even when the full-body solver crops an arm or
    # truncates its input interval. Store only the four bilateral landmarks.
    result['face_landmarks'] = [[offset+i,*np.round(p[1:5].astype(float),3).ravel().tolist()]
                                for i,p in enumerate(person['pose']) if p[1:5,2].min()>.2
                                and np.isfinite(p[1:5]).all()]
    result['color'] = np.round(color.astype(float)/255,4).tolist()
    return [result]

