"""Evidence for movable hand props, independent of a closed-palm witness.

The person association uses the shot tracker id. The property id is tied to
the global actor, then re-used across cuts. All public frames are inclusive
and start at one. Geometry is expressed in original image pixels.
"""
from __future__ import annotations

import json
from pathlib import Path
import re

import cv2
import numpy as np

if __package__:
    from . import previs_prop_observation_canopy as canopy
    from . import previs_prop_observation_contact as contact
    from . import previs_prop_shaft as shaft
else:
    import previs_prop_observation_canopy as canopy
    import previs_prop_observation_contact as contact
    import previs_prop_shaft as shaft


_PALETTE = dict(pink='E5CED4', black='40474B', white='EBE9DA', red='C64649',
                yellow='F0CD64', blue='4F77AE', green='76A072', orange='DA844D', purple='9772B2')
_DEFAULT = dict(round='AC9985',bottle='97A795', cup='F0EBD8', towel='EAE5DB', phone='484C54',
                bag='71594A', fan='D8BF89', generic='AC9985', umbrella='91919E',shaft='AC9985')
_KINDS = dict(umbrella=r'umbrellas?|parasols?', bottle=r'bottles?|flasks?',
              cup=r'cups?|mugs?|tumblers?|teacups?|glass(?! bottles?)(?: of water)?', towel=r'towels?|handkerchiefs?|cloth|rags?',
              phone=r'(?:cell |mobile |smart)?phones?|cellphones?', fan=r'(?:folding |hand )?fans?',
              bag=r'handbags?|shopping bags?|purses?|bags?',
              generic=r'books?|boxes?|packages?|remotes?|microphones?|objects?|suitcases?')
_HOLD = re.compile(r'\b(hold(?:ing|s)?|us(?:es?|ing)|grasp(?:s|ing)?|carrying|carries|carry|'
                   r'pass(?:es|ing)?|tak(?:es?|ing)|grip(?:s|ping)?|drinks? from|drinking from|'
                   r'rais(?:es?|ing)|waving|receiv(?:es?|ing)|with)\b')
_DENY = re.compile(r'\b(no|not|empty|without|punch(?:ing)? bag|in the background|on (?:a |the )?table)\b')
# A skin patch on clasped hands can track the wrist perfectly. Only invite
# the compact colour tracker for a compatible item noun, not e.g. a ball
# mentioned as part of "baseball bat". Basketball has its own court solver.
_COMPACT_ITEM = re.compile(
    r'\b(?:(?:base|soft|foot|hand|volley|dodge|kick|pickle|racquet)?balls?|spheres?|orbs?|'
    r'marbles?|beads?|candy|candies|lollipops?|toys?|fruit|apples?|oranges?)'
    r'(?:\s*\([^()]*\))?[.!]?$')
_HANDS = ('left','right')


def _read_json(path):
    try:
        return json.loads(path.read_text(encoding='utf-8-sig'))
    except (OSError, ValueError):
        return {}


def _semantic_hints(semantic):
    """Do not turn a hand on another person or a fixed rail into a prop."""
    relations = {str(r.get('subject')):str(r.get('object')) for r in semantic.get('relations') or ()
                 if r.get('relation') in ('holds','carries','passes','receives')}
    props = {str(e.get('id')): str(e.get('description') or '') for e in semantic.get('entities') or ()
             if e.get('role') == 'prop'}
    seen = set()
    for subject in list(semantic.get('entities') or ()) + list(semantic.get('subjects') or ()) + list(semantic.get('held_items') or ()):
        if subject.get('role') in ('prop','crowd','background','landmark'):
            continue
        entity = str(subject.get('id') or '')
        side = str(subject.get('side') or subject.get('position') or 'unknown')
        side = 'center' if side == 'middle' else side
        phrases = [subject.get('description') or ''] + list(subject.get('actions') or ())
        if entity in relations and relations[entity] in props:
            phrases.append("holds "+props[relations[entity]])
        for phrase in phrases:
            text = str(phrase).lower().replace('_',' ')
            if _DENY.search(text):
                continue
            verb = _HOLD.search(text)
            if verb is None:
                continue
            for kind,pattern in _KINDS.items():
                item = re.search(r'\b(?:'+pattern+r')\b',text[verb.end():])
                if not item:
                    continue
                match = text[verb.end():verb.end()+item.start()]
                if len(match)>40 or re.search(r'\b(man|woman|person|boy|girl|child)\b',match):
                    continue
                key = (kind,side,entity)
                if key in seen or (not entity and any(k==kind and s==side for k,s,_ in seen)):
                    continue
                seen.add(key)
                label = next((k for k in _PALETTE if re.search(r'\b'+k+r'\b',match)), '')
                yield dict(kind=kind,side=side,entity=entity,color=label,description=text[:150],hand=subject.get('hand','unknown'))


def _track(folder,number,count,scale):
    if not str(number).isdecimal():
        return None
    try:
        with np.load(folder/f'person-{number}-source-pose.npz',allow_pickle=False) as src:
            pose = np.asarray(src['keypoints'], float)
            frames = np.asarray(src.get('decoded_source_frames', np.arange(len(pose))),int)
    except (OSError, ValueError, KeyError, EOFError):
        return None
    if pose.ndim != 3 or pose.shape[1:]!=(17,3) or frames.shape != (len(pose),):
        return None
    pose[~np.isfinite(pose)] = 0.
    pose[:,:,:2] *= scale
    result = np.zeros((count,17,3),float)
    # Several detector frames can correspond to a single source exposure.
    order = np.argsort(pose[:,:,2].sum(1))
    keep = order[(frames[order]>=0)&(frames[order]<count)]
    result[frames[keep]] = pose[keep]
    return result


def _people(shot,folder,wh):
    tracks = _read_json(folder/'people-focus.json').get('semantic_tracks') or {}
    source = _read_json(folder/'people.json')
    scale = np.array(wh)/np.maximum(1.,[source.get(k) or val for k,val in zip(('width','height'),wh)])
    count = shot['end']-shot['first']
    for segment,actor in enumerate(shot.get('actors') or ()):
        poses = []
        ids = [str(i) for i in actor.get('source_person_ids',())]
        for number in ids:
            p = _track(folder,number,count,scale)
            if p is not None:
                poses.append(p)
        if not poses:
            continue
        p = np.stack(poses)
        p = p[p[:,:,:,2].sum(2).argmax(0), np.arange(count)]
        mid = p[:,[0,5,6]]
        use = mid[:,:,2]>.25
        if not use.any():
            continue
        width = np.abs(mid[:,1,0]-mid[:,2,0])
        yield dict(actor=str(actor['id']),segment=segment,tracks=ids,pose=p,
                   entities=[str(tracks[i]) for i in ids if i in tracks],
                   x=float(np.median(mid[:,:,0][use])/wh[0]),
                   salience=float(np.quantile(width, .7)/wh[0]))


def _pick(people,hint,reserved):
    best = None
    score = -np.inf
    for person in people:
        if person['segment'] in reserved:
            continue
        target = {'left':.22,'right':.78,'center':.5}.get(hint['side'])
        confirmed = hint['entity'] and hint['entity'] in person['entities']
        side = 0. if target is None else abs(person['x']-target)
        rating = 2.*bool(confirmed) - side + .45*person['salience']
        if rating>score:
            best,score = person,rating
    return best


def _interpolate(rows,valid):
    rows = np.array(rows,float)
    axis = np.arange(len(rows))
    if valid.any():
        for column in rows.reshape((len(rows),-1)).T:
            column[:] = np.interp(axis,axis[valid],column[valid])
    return rows


def _smooth(points,window=3):
    if len(points)<3:
        return points
    pad = [(window//2,window//2)]+[(0,0)]*(np.ndim(points)-1)
    block = np.lib.stride_tricks.sliding_window_view(np.pad(points,pad,mode='edge'),window,axis=0)
    # Keep abrupt valid turns, reject a displaced single observation.
    median = np.median(block,axis=-1)
    return np.average(np.lib.stride_tricks.sliding_window_view(
        np.pad(median,[(1,1)]+pad[1:],mode='edge'),3,axis=0),axis=-1,weights=[1.,2.,1.])


def _body(person,wh):
    pose = person['pose']
    eyes = pose[:,1:3]
    sh = pose[:,5:7]
    arm = np.linalg.norm(sh[:,:,:2]-pose[:,7:9,:2],axis=2)
    valid = (sh[:,:,2]>.20)&(pose[:,7:9,2]>.20)
    length = (arm*valid).sum(1)/np.maximum(1,valid.sum(1))
    length = _interpolate(length,valid.any(1))
    shoulder = _interpolate(sh[:,:,:2].mean(1),sh[:,:,2].mean(1)>.25)
    eye = eyes[:,:,:2].mean(1)
    drop = shoulder[:,1]-eye[:,1]
    visible = (eyes[:,:,2].mean(1)>.26) & (drop>.18*length)
    # Missing face is an important depth observation if a canopy covers it.
    estimate = np.where(visible,3.*drop+1.48*length,4.1*length)
    estimate = np.clip(_smooth(estimate,7), max(24.,.035*wh[1]), 2.*wh[0])
    face = np.where(visible[:,None],eye,shoulder - np.column_stack([np.zeros(len(pose)),.2*estimate]))
    spread = np.abs(eyes[:,0,0]-eyes[:,1,0])
    profile = np.clip((.051-spread/estimate)*41,0.,1.)*np.clip((face[:,0]-shoulder[:,0])/(.095*estimate),-1.,1.)
    person.update(face=_smooth(face),visible=visible,diameter=estimate,profile=_smooth(profile,5))
    wrist = pose[:,9:11]
    person['hands'] = [_smooth(_interpolate(wrist[:,j,:2],wrist[:,j,2]>.26)) for j in range(2)]


def _canopy_grasp(person,prior):
    p = person['pose']
    ok = p[:,9:11,2]>.26
    if not ok.any():
        return None
    left,right = person['hands']
    reference = person['diameter']
    together = np.linalg.norm(left-right,axis=1)/reference < .205
    both = (together & ok.all(1)).sum()>.53*ok.any(1).sum()
    if both:
        # For two hands the upper hand usually steers the shaft.
        delta = (left-right)[ok.all(1),1]
        main = int(np.median(delta)>0)
        if prior and len(prior['hands'])==2:
            main = _HANDS.index(prior['hands'][0])
        grip = (left+right)*.5
        hands = [_HANDS[main],_HANDS[1-main]]
    else:
        scores = []
        for j,hand in enumerate(person['hands']):
            offset = (person['face']-hand)/reference[:,None]
            # Penalize low swinging arms rather than choosing the closest hand
            # on a frame where the other arm happens to pass by.
            match = np.abs(offset[:,1]+.405)+.42*np.abs(offset[:,0])
            scores.append(np.median(np.where(ok[:,j],match,.73)))
        main = int(np.argmin(scores))
        grip = person['hands'][main].copy()
        adjustment = np.clip((person['face'][:,0]-grip[:,0])*.27,-reference*.048,reference*.048)
        profile = person['profile']
        grip[:,0] += adjustment*(1.-np.abs(profile))+.027*reference*profile
        hands = [_HANDS[main]]
    grip[:,1] -= reference*.042
    return dict(grip=grip,hands=hands,valid=ok.any(1) if both else ok[:,main])


def _package(shot,person,hint,keys,face,hands,evidence,confidence,identity=None):
    kind = hint['kind']
    actor = person['actor']
    sid = str(shot['id'])
    identity = identity or f"{kind}-{actor}"
    first,last = int(keys[0][0]),int(keys[-1][0])
    label = hint.get('color','')
    rgb = _PALETTE.get(label,_DEFAULT[kind])
    hips = []
    for f,*_ in keys:
        pelvis = person['pose'][f-shot['first']-1,11:13]
        if pelvis[:,2].min()>=.46:
            hips.append([int(f), *np.round(pelvis[:,:2].mean(0),2).tolist()])
    return dict(hips=hips,id=identity,instance=f"{identity}-{sid}-{person['segment']}-{first}",
                kind=kind,actor=actor,segment=person['segment'],tracks=person['tracks'],
                hands=hands,first=first,last=last,keys=keys,face=face,color_name=label,
                color=[round(c/255.,4) for c in bytes.fromhex(rgb)],status='accepted',
                confidence=round(float(confidence),3),evidence=evidence)


def _resolve_color(data, shot, pending, cancel):
    """Vote on the image when a retake or semantic pass omitted the colour."""
    missing = [item for item in pending if not item['hint']['color']]
    if not missing:
        return
    for item in missing:
        frames = sorted(item['times'])
        item['probes'] = {frames[j] for j in np.linspace(0,len(frames)-1,4,dtype=int)}
        item['scores'] = {k:[] for k in _PALETTE}
    probes = set().union(*(item['probes'] for item in missing))
    for i,image in _images(data,shot['first'],probes,cancel):
        for item in missing:
            if i not in item['probes']:
                continue
            p = item['person']
            for color,scores in item['scores'].items():
                fit = canopy.fit(image,item['grasp']['grip'][i],p['diameter'][i],p['face'][i],
                                 not p['visible'][i],color,p['profile'][i])
                if fit is not None:
                    scores.append(fit[-1])
            cancel()
    for item in missing:
        merit = {k:np.median(v) for k,v in item['scores'].items() if len(v)>=2}
        if merit and max(merit.values())>.32:
            item['hint']['color'] = max(merit,key=merit.get)


def _canopy_result(shot,entry):
    person,grasp,hint = entry['person'],entry['grasp'],entry['hint']
    rows = np.asarray(entry['rows'])
    if len(rows)<3:
        return None
    t = rows[:,0].astype(int)
    strength = rows[:,-1]
    proved = strength >= .246
    threshold = .293 if hint['color'] else .38
    if proved.sum()<max(3,.32*len(rows)) or np.median(strength)<threshold:
        return None
    angles = _interpolate(rows[:,1:5],proved)
    # Long dropouts are not allowed to pin a prop to an empty hand.
    good = np.flatnonzero(proved)
    chunks = np.split(good,np.flatnonzero(np.diff(good)>5)+1)
    run = max(chunks,key=len)
    start = run[0] if run[0]>2 else 0
    stop = run[-1]+1 if run[-1]+3<len(t) else len(t)
    alpha,beta,diameter,axis = _smooth(angles).T
    diameter = _smooth(diameter,5)
    grip = grasp['grip'][t]
    shaft = np.column_stack([np.sin(np.radians(alpha)),-np.cos(np.radians(alpha))])
    hub = grip+shaft*(axis*diameter*np.cos(np.radians(beta)))[:,None]
    frames = t+shot['first']+1
    keys = [[int(f),*np.round([*g,*h,w,b],2).tolist()]
            for f,g,h,w,b in zip(frames,grip,hub,diameter,beta)]
    face = [[int(f),*np.round(p,2).tolist()] for f,p in zip(frames,person['face'][t])]
    evidence = dict(semantic=hint['description'],method='projected_canopy_and_wrists',
                    observed=[int(f) for f in frames[proved]],inferred=[int(f) for f in frames[~proved]],
                    face_inferred=[int(f) for f in frames[~person['visible'][t]]],
                    contour_score=round(float(np.median(strength)),3),
                    contact='two_hands' if len(grasp['hands'])>1 else 'hold')
    return _package(shot,person,hint,keys[start:stop],face[start:stop],grasp['hands'],evidence,
                    min(.97,.50+.54*np.median(strength)+.14*np.mean(proved)))


def _shaft_segment(detector, image, grip, ref, wrist_score):
    """Look for a thin, bright ridge near a measured wrist, not a sleeve edge."""
    if wrist_score < .43 or ref < 70:
        return None
    grip = np.asarray(grip,dtype=float)
    h,w = image.shape[:2]
    x,y = grip
    if not (.01*w < x < .99*w and .02*h < y < .975*h):
        return None
    x0, y0 = max(0,int(x-.38*ref)), max(0,int(y-.44*ref))
    x1, y1 = min(w,int(x+.38*ref)), min(h,int(y+.10*ref))
    img = cv2.cvtColor(image[y0:y1,x0:x1], cv2.COLOR_BGR2GRAY)
    if min(img.shape) < 32:
        return None
    lo,hi = np.percentile(img,(7,99.8))
    if hi-lo < 12:
        return None
    gray = cv2.convertScaleAbs(img,alpha=min(4.5,210./(hi-lo)),beta=-float(lo)*.65)
    seg = detector.detect(gray)[0]
    if seg is None:
        return None
    seg = seg.reshape(-1,2,2)
    seg = np.where((seg[:,0,1] > seg[:,1,1])[:,None,None],seg[:,::-1,:],seg)
    a,b=seg[:,0,:],seg[:,1,:]
    d=b-a
    n=np.linalg.norm(d,axis=1)
    normal=d/np.maximum(n[:,None],1e-9)
    across=np.stack((normal[:,1],-normal[:,0]),axis=-1)
    dist=grip-[x0,y0]-b
    perp=(dist*across).sum(1)
    along=(dist*normal).sum(1)
    # Prefer a wrist ending, not an edge extending into the lower arm.
    valid=(n>max(11,.058*ref))&(normal[:,1]>.31)&(np.abs(perp)<.092*ref)&(along<.17*ref)&(along>-.093*ref)
    if not valid.any():
        return None
    a,b,n,normal,across,perp,along = (v[valid] for v in (a,b,n,normal,across,perp,along))
    # Recover the centre line, not either highlight edge.
    t = np.linspace(.07,.93,22)[None,:,None,None]
    offsets = np.arange(-12,13)
    step = max(.55,min(1.5,ref/650))
    xy = a[:,None,None,:]*(1-t)+b[:,None,None,:]*t+across[:,None,None,:]*offsets[None,None,:,None]*step
    scan = cv2.remap(img,xy.reshape((-1,25,2)).astype(np.float32),None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).reshape((len(a),-1,25)).astype(float)
    flank = np.maximum(scan[:,:,:4].mean(2),scan[:,:,-4:].mean(2))
    ridges = scan[:,:,6:19]-flank[:,:,None]
    k = np.argmax(np.median(ridges,axis=1),axis=1)
    crest = ridges[np.arange(len(a)),:,k]
    delta=np.median(crest,axis=1)
    aligned = np.mean(crest >= np.maximum(5,delta[:,None]*.35),axis=1)
    strength = n/ref*np.exp(-.5*(perp/(.05*ref))**2)*np.exp(-.5*(along/(.115*ref))**2)*aligned*np.minimum(1,delta/22.)
    idx=np.argmax(strength)
    if strength[idx] < .042 or delta[idx]<7 or aligned[idx]<.66:
        return None
    offset=(k[idx]-6)*step*across[idx]+[x0,y0]
    A,B = a[idx]+offset,b[idx]+offset
    p=normal[idx]
    return dict(a=np.round(A,2).tolist(),b=np.round(B,2).tolist(),
                angle=round(float(np.degrees(np.arctan2(-p[0],p[1]))),2),
                contrast=round(delta[idx],3),strength=round(float(strength[idx]),4),
                length=round(float(n[idx]),1),consistency=round(float(aligned[idx]),3))

def _pattern_arc(frame,grip,face,diam,shaft):
    # Project template bank into the source using a measured shaft direction.
    # Colour-agnostic, intended solely for a semantic umbrella candidate.
    ang,tilt,size,lenr,penalty,patches=canopy._templates()
    keep=np.abs(ang-shaft['angle'])<7.5
    h,w=frame.shape[:2]
    a,b=np.array(shaft['a']),np.array(shaft['b'])
    u=(b-a)/np.linalg.norm(b-a)
    origin = b + u*np.clip((grip-b)@u,0.,.09*diam)
    crop0=np.maximum([0,0],np.int32(origin-[1.12*diam,1.15*diam]))
    crop1=np.minimum([w,h],np.int32(origin+[1.12*diam,.56*diam]))
    mat=frame[crop0[1]:crop1[1],crop0[0]:crop1[0]]
    # Thin stroke patterns are lost if the mask is resized first.
    if min(mat.shape[:2])<12 or min(mat.shape[:2])*180./diam<3:
        return None
    g=cv2.cvtColor(mat,cv2.COLOR_BGR2GRAY).astype(np.float32)
    patch=max(7,int(round(.034*diam))|1)
    scale=180./diam
    smooth=cv2.blur(g,(patch,patch))
    dev=np.sqrt(np.maximum(0.,cv2.blur(g*g,(patch,patch))-smooth*smooth))
    conf=np.clip((dev-3.5)/6,0.,1.)
    mask=cv2.resize(conf,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
    v=np.array((face-crop0)*scale)
    y,x=np.ogrid[:mask.shape[0],:mask.shape[1]]
    occluded=(((x-v[0])/.116)**2+((y-v[1])/.168)**2<180.**2)
    occluded|=(y>v[1]+.122*180.)&(np.abs(x-v[0])<.17*180.)
    mask=cv2.blur(mask,(5,5))
    mask[occluded]=-1.
    xy=patches[keep]*180.+np.float32((origin-crop0)*scale)
    scores=cv2.remap(mask,xy,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=-1.)
    inside,outside=np.split(scores,2,axis=1)
    valid=(inside>=0)&(outside>=0)
    diff=inside-outside
    edges=np.sum((diff>.25)&valid,axis=1)
    support=valid.sum(1)
    contrast=np.sum(diff*valid,axis=1)/np.maximum(16,support)
    rate=np.sum(inside*valid,axis=1)/np.maximum(17,support)
    # Joint evidence demands texture on several arc sectors plus a narrow shaft.
    sectors=(((diff>.25)&valid).reshape(-1,8,4).sum(2)>0).sum(1)
    strength=.60*contrast+.40*rate-penalty[keep]-.024*(ang[keep]-shaft['angle'])**2/25.
    strength[(edges<6)|(sectors<3)|(support<12)|(contrast<.14)]=-1.
    i=int(np.argmax(strength))
    if strength[i]<.38:
        return None
    # Only report visible textured pixels inside the winning outline.
    poly=np.zeros(mask.shape,np.uint8)
    cv2.fillConvexPoly(poly,cv2.convexHull(np.rint(xy[i,32:]).astype(np.int32)),1)
    yy,xx=np.nonzero((mask>.44)&(poly!=0))
    if not len(xx):
        return None
    bounds=np.array([xx.min(),yy.min(),xx.max(),yy.max()])/scale+np.tile(crop0,2)
    return dict(bounds=np.round(bounds,1).tolist(),angle=shaft['angle'],tilt=float(tilt[keep][i]),diameter=float(diam*size[keep][i]),
                edge_votes=int(edges[i]),sectors=int(sectors[i]),score=float(strength[i]),
                under_grip=origin.tolist())

def _fabric_edge(image,face,diam,side,floor):
    h,w=image.shape[:2]
    band=sorted(np.clip(np.int32(face[0]+side*np.array([.106,.317])*diam),0,w))
    x0,x1=band
    floor=max(int(floor)-int(.038*h),0)
    tile=image[floor:,x0:x1]
    if min(tile.shape[:2])<9:return None
    g=cv2.cvtColor(tile,cv2.COLOR_BGR2GRAY).astype(np.float32)
    k=max(7,min(19,int(h/48)|1))
    dev=np.sqrt(np.maximum(0.,cv2.blur(g*g,(k,k))-cv2.blur(g,(k,k))**2))
    count=cv2.blur((dev>6.4).astype(np.float32),(k,k))
    density=count>.43
    required=max(9,.014*diam)*np.clip((h-floor-np.arange(len(g)))/(.065*h),.35,1.)
    ok=np.flatnonzero(density.sum(axis=1)>required)
    if not len(ok):return None
    y=int(ok[0]);xx=np.flatnonzero(density[y:y+int(.08*h)].any(axis=0))
    return int(x0+xx.min()),int(floor+y),int(x0+xx.max()),int(floor+ok[-1])


def _pattern_run(lines, arcs, fps):
    """Keep one independently supported holding interval. Exposures are unique."""
    stable={}
    for i,seg in lines.items():
        near=[s for f,s in lines.items() if 0<abs(f-i)<=.28*fps]
        if len(near)>=2 and sum(abs(seg['angle']-s['angle'])<12 for s in near)>=max(2,.55*len(near)):
            stable[i]=seg
    anchors=sorted(stable.keys() & arcs.keys())
    if len(anchors)<7:
        return None
    # A patterned canopy can turn edge-on. Keep its two arcs connected
    # only when repeated shaft measurements bridge the loss of texture.
    gap=[j+1 for j,(a,b) in enumerate(zip(anchors,anchors[1:]))
         if b-a>2*fps or (b-a>.45*fps and
            max(np.diff(sorted(k for k in stable if a<=k<=b)))>.40*fps)]
    match=max(np.split(anchors,gap),key=len)
    first,last=map(int,(match[0],match[-1]))
    duration=(last-first)/fps
    if duration<.60 or len(match)<max(7,3.*duration):
        return None
    keys=sorted(stable)
    while keys[0]<first and keys[keys.index(first)-1]>=match[0]-fps:
        t=keys[keys.index(first)-1]
        if first-t>.35*fps:
            break
        first=t
    return {i:x for i,x in stable.items() if first<=i<=last+.30*fps}


def _bottom_exit(data,shot,p,grip,hand,last,cancel):
    """Follow fabric past a hand crossing the bottom of the frame.

    Require an independently measured downward wrist movement first. A missing
    wrist alone (e.g. a hand behind another person) never triggers an exit.
    """
    h,fps=data['height'],float(data['fps'])
    wrist=p['pose'][:,hand+9]
    earlier=max(0,last-round(.60*fps))
    if grip[last,1]<.53*h or grip[last,1]-grip[earlier,1]<.046*h:
        return None
    stop=min(len(wrist),last+round(3.*fps))
    drop=next((i for i in range(last,stop-1)
               if wrist[i,2]>.55 and wrist[i,1]>.94*h
               and (wrist[i,1]>=h or np.max(wrist[i+1:min(i+4,stop),2])<.55)),None)
    if drop is None:
        return None
    # Look along the carrier's gripping side outside the face silhouette.
    side=np.sign(np.median(grip[earlier:last+1,0]-p['face'][earlier:last+1,0]))
    if not side:
        return None
    trace={}
    floor=0
    gap=0
    for n,image in _images(data,shot['first']+last,set(range(min(len(wrist)-last,drop-last+round(fps*2.5)))),cancel):
        i=n+last
        edge=_fabric_edge(image,p['face'][i],p['diameter'][i],side,floor)
        if edge is None or edge[1]>floor+.17*h:
            gap+=1
            if gap>=max(3,round(.15*fps)):
                break
            continue
        gap=0
        trace[i]=edge[1]
        floor=max(floor,edge[1])
    # A real disappearance runs to the border, then leaves no fabric there.
    if len(trace)<.5*fps or max(trace)<drop or floor<.944*h or not gap:
        return None
    return drop,trace


def _pattern_keys(data,shot,person,grasp,hint,stable,arcs,start,exit_info):
    fps=float(data['fps'])
    ref=person['diameter']
    last=max(stable)
    end=last
    grip_end=last
    trace={}
    if exit_info:
        grip_end,trace=exit_info
        end=max(trace)
    times=np.unique(np.r_[np.arange(start,end+1,max(1,round(fps/10))),grip_end,end]).astype(int)
    # An observation's offset from the wrist follows changing focal length.
    shaft_t=sorted(stable)
    arc_t=sorted(stable.keys() & arcs.keys())
    def interp(frames,values,at=times):
        return np.interp(at,frames,_smooth(np.array(values,float)))
    angle=interp(shaft_t,[stable[i]['angle'] for i in shaft_t])
    diam=_smooth(interp(arc_t,[arcs[i]['diameter'] for i in arc_t]),5)
    tilt=interp(arc_t,[arcs[i]['tilt'] for i in arc_t])
    if trace:
        # Keep camera scale after the last identifiable spoke.
        diam[times>last]*=np.clip(ref[times[times>last]]/ref[last],.8,1.45)
    offsets=[]
    for i in shaft_t:
        a,b=np.array(stable[i]['a']),np.array(stable[i]['b'])
        axis=(b-a)/np.linalg.norm(b-a)
        pad=np.clip((grasp['grip'][i]-b)@axis+.037*ref[i],.023*ref[i],.109*ref[i])
        offsets.append(np.clip((b+axis*pad-grasp['grip'][i])/ref[i],-.083,.083))
    delta=np.column_stack([interp(shaft_t,col) for col in np.array(offsets).T])
    # Detector wrists sometimes collapse to one point on entry.
    # Use the first unambiguous same-hand sample rather than the other arm.
    left,right=person['hands']
    ambiguous=(np.arange(len(ref))<min(stable))&(np.linalg.norm(left-right,axis=1)<.13*ref)
    confident=grasp['valid']&~ambiguous
    grips=_interpolate(grasp['grip'],confident)
    grip=grips[np.minimum(times,grip_end)]+delta*ref[times,None]
    grip=_smooth(grip)
    if trace:
        # Only the fabric is measured below this point. Continue the handle
        # beyond the image without converting it into a spurious raised wrist.
        edge_y=np.interp(times,list(trace),list(trace.values()))
        after=times>grip_end
        at=int(np.searchsorted(times,grip_end))
        grip[after,0]=grip[at,0]
        grip[after,1]=grip[at,1]+np.maximum(0,edge_y[after]-edge_y[at])
    shaft=np.column_stack([np.sin(np.radians(angle)),-np.cos(np.radians(angle))])
    hub=grip+shaft*(.65*diam*np.cos(np.radians(tilt)))[:,None]
    base=shot['first']+1
    frames=times+base
    keys=[[int(f),*np.round([*g,*h,w,t],2).tolist()]
          for f,g,h,w,t in zip(frames,grip,hub,diam,tilt)]
    face=[[int(f),*np.round(pt,2).tolist()] for f,pt in zip(frames,person['face'][times])]
    strength=float(np.median([arcs[i]['score']for i in arc_t]))
    pattern=dict(shaft=[[base+i,r['angle'],*r['a'],*r['b']] for i,r in sorted(stable.items())],
                 fabric=[[base+i,*arcs[i]['bounds']]for i in arc_t],
                 exit_edge=[[base+i,y]for i,y in trace.items()],
                 grip_last=base+grip_end,visible_last=base+end,exit='bottom' if trace else 'unknown')
    observed=[base+i for i in arc_t]
    evidence=dict(semantic=hint['description'],method='reflective_shaft_and_pattern',
                  observed=observed,inferred=[int(f) for f in frames if f not in observed],
                  face_inferred=[int(f) for f in frames[~person['visible'][times]]],
                  contour_score=round(strength,3),contact='hold',pattern_fit=pattern)
    return _package(shot,person,hint,keys,face,grasp['hands'],evidence,min(.91,.48+.55*strength))


def _recover_pattern(data,folder,shot,semantic,review,cancel):
    """A final recovery only for an unambiguous unassigned umbrella."""
    rejected=[r for r in review.get('candidates',()) if r['kind']=='umbrella' and r['reason']=='no_sustained_canopy']
    if len(rejected)!=1 or len(shot.get('actors',()))!=1 or not hasattr(cv2,'createLineSegmentDetector'):
        return
    record=rejected[0]
    hint=next((v for v in _semantic_hints(semantic) if v['kind']=='umbrella'
               and v['description']==record['source'] and v['side']==record['side']),None)
    if not hint:
        return
    wh=data['width'],data['height']
    people=list(_people(shot,folder,wh))
    if len(people)!=1:
        return
    p=people[0]
    _body(p,wh)
    grasp=_canopy_grasp(p,None)
    if not grasp or len(grasp['hands'])!=1 or any(set(grasp['hands']) & set(item['hands']) for item in shot['held_props']):
        return
    hand=_HANDS.index(grasp['hands'][0])
    conf=p['pose'][:,9+hand,2]
    fps=max(1.,float(data['fps']))
    stride=max(1,round(fps/10))
    repeated=set(shot.get('repeated_exposures') or ())
    support=set()
    for i in range(0,len(conf),stride):
        while i>0 and i in repeated:
            i-=1
        if i not in repeated and conf[i]>=.43:
            support.add(i)
    if len(support)<7:
        return
    detector=cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    lines,arcs={},{}
    for i,frame in _images(data,shot['first'],support,cancel):
        grip=grasp['grip'][i]
        seg=_shaft_segment(detector,frame,grip,p['diameter'][i],conf[i])
        if seg is None:
            continue
        lines[i]=seg
        arc=_pattern_arc(frame,grip,p['face'][i],p['diameter'][i],seg)
        if arc:
            arcs[i]=arc
    stable=_pattern_run(lines,arcs,fps)
    if not stable:
        return
    first=min(stable)
    start=first
    # Before a glint becomes resolvable, permit only a connected run of
    # matching fabric around the same wrist, never a blind shot-long hold.
    earlier={i for i in support if first-2.7*fps<=i<first}
    prior=stable[first]
    prefix=[]
    for i,frame in _images(data,shot['first'],earlier,cancel):
        grip=grasp['grip'][i]
        guess=dict(prior,a=grip+np.subtract(prior['a'],prior['b']),b=grip)
        if _pattern_arc(frame,grip,p['face'][i],p['diameter'][i],guess):
            prefix.append(i)
    for i in reversed(prefix):
        if start-i>.54*fps:
            break
        start=i
    if first-start>.25*fps and start<=.24*fps and np.mean(grasp['valid'][:first])>.8:
        start=0
    exit_info=_bottom_exit(data,shot,p,grasp['grip'],hand,max(stable),cancel)
    prop=_pattern_keys(data,shot,p,grasp,hint,stable,arcs,start,exit_info)
    shot['held_props'].append(prop)
    record.update(_record(hint,'shaft_and_pattern',[prop]))
    review.update(accepted=len(shot['held_props']),rejected=sum(r['status']=='rejected' for r in review['candidates']))



def _images(data,first,indices,cancel):
    if not indices or not data.get('source'):
        return
    capture = cv2.VideoCapture(str(data['source']))
    try:
        if first:
            capture.set(cv2.CAP_PROP_POS_FRAMES,first)
        for i in range(max(indices)+1):
            if i%6==0:
                cancel()
            if not capture.grab():
                return
            if i in indices:
                ok,frame = capture.retrieve()
                if ok:
                    yield i,frame
    finally:
        capture.release()


def _record(hint,reason,props=()):
    return dict(kind=hint['kind'],source=hint['description'],side=hint['side'],
                reason=reason,status='accepted' if props else 'rejected',
                instances=[p['instance'] for p in props])


def _observe_shot(data,folder,shot,semantic,known,cancel):
    review = dict(shot=str(shot['id']),accepted=0,rejected=0,candidates=[],
                  source_frames=list(semantic.get('frames') or ()))
    shot['held_props'] = []
    hints = list(_semantic_hints(semantic))
    if not hints:
        for row in semantic.get('held_items') or ():
            for phrase in row.get('actions') or ():
                text = str(phrase).strip().lower().replace('_',' ')
                verb = _HOLD.search(text)
                if not verb or _DENY.search(text) or not _COMPACT_ITEM.search(text,verb.end()):
                    continue
                if re.search(r'\b(gloves?|jacket|robe|shirt|pants|hat|shoes?|sleeve|collar|basket[ -]?balls?)\b',text):
                    continue
                hints.append(dict(kind='round',description=text[:150],hand=row.get('hand'),
                                  side=row.get('position','unknown'),color=''))
                break
    slender = shaft.hint(semantic)
    if not hints and not slender and len(shot.get('actors') or ())<3:
        review['status'] = 'no_portable_candidate' if semantic else 'semantic_unavailable'
        return review
    wh = data['width'],data['height']
    people = list(_people(shot,folder,wh))
    for person in people:
        _body(person,wh)
    records = review['candidates']
    pending = []
    reserved = set()
    for hint in hints:
        if hint['kind']!='umbrella':
            continue
        person = _pick(people,hint,reserved)
        if person is None:
            records.append(_record(hint,'no_matched_actor'))
            continue
        prior = known.get((person['actor'],hint['kind']))
        if prior and not hint['color']:
            hint['color'] = prior.get('color_name','')
        grasp = _canopy_grasp(person,prior)
        if grasp is None:
            records.append(_record(hint,'wrists_missing'))
            continue
        support = np.flatnonzero(grasp['valid'])
        stride = max(1,round(float(data['fps'])/9.))
        times = set(range(support[0],support[-1]+1,stride)) | {support[-1]}
        pending.append(dict(person=person,grasp=grasp,hint=hint,times=times,rows=[]))
        reserved.add(person['segment'])
    _resolve_color(data,shot,pending,cancel)
    indices = set().union(*(p['times'] for p in pending))
    for i,image in _images(data,shot['first'],indices,cancel):
        for item in pending:
            if i not in item['times']:
                continue
            person = item['person']
            result = canopy.fit(image,item['grasp']['grip'][i],person['diameter'][i],person['face'][i],
                                 not person['visible'][i],item['hint']['color'],person['profile'][i])
            if result is not None:
                item['rows'].append((i,*result))
    for item in pending:
        prop = _canopy_result(shot,item)
        if prop is None:
            records.append(_record(item['hint'],'no_sustained_canopy'))
        else:
            records.append(_record(item['hint'],'contour_and_hand',[prop]))
            shot['held_props'].append(prop)
    small = [h for h in hints if h['kind']!='umbrella']
    groups = contact.measure(data,shot,small,people,_images,_package,_smooth,cancel)
    for hint,found in sorted(groups,key=lambda pair:-max((p['confidence'] for p in pair[1]),default=0.)):
        # A transparent bottle can be named as a glass as well. Never give two
        # overlapping constraints to a single wrist, even when labels differ.
        busy = any(a['actor']==b['actor'] and set(a['hands']).intersection(b['hands'])
                   and max(a['first'],b['first'])<=min(a['last'],b['last'])
                   for a in found for b in shot['held_props'])
        if busy:
            records.append(_record(hint,'wrist_already_assigned'))
            continue
        records.append(_record(hint,'coherent_motion' if found else 'insufficient_motion_or_contour',found))
        shot['held_props'].extend(found)
    if slender:
        measured = shaft.measure(data,shot,people,slender,_images,_package,_smooth,cancel)
        records.append(_record(slender,'two_hand_contour' if measured else 'unconfirmed_shaft',measured))
        shot['held_props'].extend(measured)
    shot.pop('edge_device',None)
    if __package__:
        from . import previs_edge_device
    else:
        import previs_edge_device
    device = previs_edge_device.observe(data,shot,people,_images,cancel)
    if device and not any(str(p['actor'])==device['actor'] for p in shot['held_props']):
        shot['edge_device'] = device
    for prop in shot['held_props']:
        known[(prop['actor'],prop['kind'])] = prop
    review.update(accepted=len(shot['held_props']),rejected=sum(r['status']=='rejected' for r in records),
                  status='observed' if people else 'poses_unavailable')
    return review


def _summary(data,reviews):
    data['prop_review'] = dict(schema='octap-prop-review-1',mode=data.get('held_prop_mode','AUTO'),
                               accepted=sum(r.get('accepted',0) for r in reviews),
                               rejected=sum(r.get('rejected',0) for r in reviews),shots=reviews)
    return data['prop_review']


def merge_review(baseline,data,retake):
    prior = (baseline.get('prop_review') or {}).get('shots') or ()
    new = (data.get('prop_review') or {}).get('shots') or ()
    reviews = [row for row in prior if str(row['shot'])!=str(retake)]
    reviews.extend(row for row in new if str(row['shot'])==str(retake))
    return _summary(data,sorted(reviews,key=lambda row:int(row['shot'])))


def collect(data,folder,cancel,retake=None):
    """Run locally on finished source observations. Does not touch Blender."""
    if data.get('held_prop_mode')=='OFF':
        return _summary(data,[])
    desc = (data.get('scene_continuity') or {}).get('performance_candidates') or {}
    semantics = {str(row['shot']):row for row in desc.get('shots') or ()}
    reviews = []
    known = {}
    for shot in data.get('shots') or ():
        sid = str(shot['id'])
        if retake is not None and sid!=str(retake):
            continue
        cancel()
        folder_shot = Path(folder)/f"shot-{int(sid):02d}"
        reviews.append(_observe_shot(data,folder_shot,shot,semantics.get(sid,{}),known,cancel))
    # Preserve every legacy fit, including other shots or a retake already
    # associated with a known carrier. Never reassign another accepted prop.
    if not any(row.get('kind')=='umbrella' for shot in data.get('shots',())
               for row in shot.get('held_props',())):
        targets={str(shot['id']):shot for shot in data.get('shots',())}
        for review in reviews:
            sid=review['shot']
            _recover_pattern(data,Path(folder)/f"shot-{int(sid):02d}",targets[sid],
                             semantics.get(sid,{}),review,cancel)
    if __package__:
        from . import previs_contact_tasks
    else:
        import previs_contact_tasks
    previs_contact_tasks.prepare(data,semantics,cancel,retake)
    return _summary(data,reviews)
