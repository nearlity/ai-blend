"""Source evidence for cast priority, finite supports and shot-local occlusion.

The tracking policy decides which people are solved. This pass never changes
that selection or reuses a shot-local track number across edits. All published
ticks refer to the source exposure (one-based, inclusive).
"""

from collections import defaultdict
from pathlib import Path
import re

import numpy as np

try:
    from .previs_frame_continuity import _observations
    from . import previs_interaction_pair
    from . import previs_stage_persistence as persistence
    from .previs_assembly_motion import lowpass
except ImportError:
    from previs_frame_continuity import _observations
    import previs_interaction_pair
    import previs_stage_persistence as persistence
    from previs_assembly_motion import lowpass


def _lineage(data):
    """A place number alone cannot turn an unrelated close-up into a platform."""
    continuity = data.get('scene_continuity') or {}
    semantics = {str(s['shot']):s for s in (continuity.get('performance_candidates') or {}).get('shots', ())}
    places = {str(i):str(place) for place, ids in (continuity.get('places') or {}).items()
              if isinstance(ids, list) for i in ids}
    results = {}
    seeds = []
    for sid, info in semantics.items():
        layout = info.get('layout') or {}
        texts = [str(v).lower() for v in layout.get('landmarks', ())]
        texts.extend(str(e.get('description', '')).lower() for e in info.get('entities', ()))
        words = ' '.join(texts)
        rope = bool(re.search(r'\b(?:ropes?|ringside|ring post)\b|围绳', words))
        ring = bool(re.search(r'\b(?:(?:boxing|wrestling|sparring) ring|ringside)\b|擂台|拳台', words)
                    or (rope and 'ring' in texts))
        platform = bool(re.search(r'\b(?:raised platform|stage edge|podium|raised stage|stage floor|stage steps)\b|高台|站台边|舞台边', words))
        if ring or platform:
            seeds.append(sid)
        results[sid] = dict(kind='ring' if ring else 'platform' if platform else 'unknown', rope=rope,
                            place=places.get(sid), angle=layout.get('angle'), framing=layout.get('framing'),
                            reason='direct_landmark' if ring or platform else 'unconfirmed',
                            anchors=[sid] if ring or platform else [], facts=info)
    for sid, row in results.items():
        if row['kind'] != 'unknown':
            continue
        possible = [s for s in seeds if results[s]['kind']=='ring' and sid.isdigit() and s.isdigit()
                    and 0 < abs(int(s)-int(sid)) <= 4]
        if row['rope'] and possible:
            row.update(kind='ring', reason='rope_near_establishing_view', anchors=possible)
    # Propagate only between corroborated views, or into a compatible return cut.
    known = {s for s, row in results.items() if row['kind']=='ring'}
    for sid, row in results.items():
        if row['kind'] != 'unknown' or not sid.isdigit():
            continue
        left, right = str(int(sid)-1), str(int(sid)+1)
        near = [s for s in known if s.isdigit() and abs(int(s)-int(sid)) <= 5]
        matching = sorted(s for s in near if row['place'] and row['place']==results[s]['place'])
        if left in known and right in known:
            row.update(kind='ring', reason='reverse_between_views', anchors=[left,right])
        elif matching:
            row.update(kind='ring', reason='return_to_rope_view', anchors=matching)
    # An insert bracketed by cuts of the same venue can inherit a review
    # context, never a new ground plane. Link its return only by place.
    for sid, row in results.items():
        if row['kind'] != 'unknown' or not sid.isdigit() or row['framing'] not in ('detail','close'):
            continue
        pair = [str(int(sid)+i) for i in (-1,1)]
        if all(results.get(s,{}).get('kind')=='ring' for s in pair):
            row.update(kind='ring',reason='reaction_insert',anchors=pair)
    return results


def _lines(image):
    """Long low-curvature edges, in camera coordinates, for boundary placement."""
    import cv2
    h,w = image.shape[:2]
    small = cv2.resize(image, (720, max(1,round(h*720/w))))
    gray = cv2.cvtColor(small,cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray,32,88)
    found = cv2.HoughLinesP(edges,1,np.pi/360.,35,minLineLength=89,maxLineGap=12)
    if found is None:
        return []
    out = []
    for x,y,u,v in found[:,0].astype(float):
        if abs(x-u) < 86 or abs(v-y) > .77*abs(x-u):
            continue
        if x>u:
            x,y,u,v = u,v,x,y
        if min(y,v)<.025*len(gray) or max(y,v)>.978*len(gray):
            continue
        out.append((round(x/720,4),round(y/len(gray),4),round(u/720,4),round(v/len(gray),4)))
    return sorted(out,key=lambda p:p[0]-p[2])[:12]


def _scan(folder, shot, fps, cancel, members):
    """Reuse the bundled CPU face witness when a close-up hides both feet."""
    try:
        import cv2
        try:
            from . import previs_dim_faces as detection
        except ImportError:
            import previs_dim_faces as detection
    except ImportError:
        return {}, [], 'opencv_missing'
    try:
        model = detection._face_detector()
    except (OSError,cv2.error,AttributeError):
        model = None
    video = cv2.VideoCapture(str(folder/'input.mp4'))
    n = shot['end']-shot['first']
    step = max(1, round(fps/5))
    faces, lines = {}, []
    try:
        for i in range(n):
            if not video.grab():
                break
            if i%step and i!=n-1:
                continue
            cancel()
            ok, image = video.retrieve()
            if not ok:
                continue
            for member in members:
                if not member['valid'][i]:
                    continue
                x,y,u,v = member['boxes'][i]
                if u-x<26 or v-y<26:
                    continue
                cx,cy = member['joints'][i,5:7,:2].mean(0)
                cx = int(np.clip(cx,x+.24*(u-x),u-.24*(u-x)))
                cy = int(np.clip(cy,y+.30*(v-y),y+.85*(v-y)))
                dx = int(.095*(u-x))
                patch = image[max(0,cy):cy+int(.20*(v-y)),max(0,cx-dx):cx+dx:3]
                if patch.size:
                    member.setdefault('wardrobe',[]).append(np.median(patch,axis=(0,1)))
            if model is not None:
                faces[i] = detection._detect(model, cv2.LUT(image,detection.LIFT))
            lines.append(dict(frame=int(shot['first']+i+1), edges=_lines(image)))
    finally:
        video.release()
    return faces, lines, 'ok' if faces else 'face_witness_missing'


def _pose(row, n, w, h, fps):
    actor, ticks, joints = row['actor'],row['ids'],row['body']
    boxes = row['boxes']
    width = boxes[:,2]-boxes[:,0]
    height = boxes[:,3]-boxes[:,1]
    valid = (width>0) & (height>0)
    span = ticks[-1]-ticks[0]+1
    visible = row['reliable'] & valid
    center = row['center'].copy()
    shoulder = joints[:,5:7,:2].mean(1)
    arm = np.linalg.norm(np.diff(joints[:,5:7,:2],axis=1)[:,0],axis=1)
    ears = np.linalg.norm(np.diff(joints[:,3:5,:2],axis=1)[:,0],axis=1)
    extent = np.maximum(ears, .84*np.abs(shoulder[:,1]-center[:,1]))
    face_ok = visible & (joints[:,5:7,2].max(1)>.45)
    estimate = np.where(face_ok,np.clip(extent,.08*width,.56*width),.28*width)
    screen = np.c_[center,estimate,np.zeros(n)]
    screen[~visible,:2] = np.c_[boxes[:,0]+width*.50,boxes[:,1]+np.minimum(height*.26,width*.30)][~visible]
    # Error on a grown or merged detection can be much larger than a real face.
    source = actor.get('continuity_subject') or {}
    witness = source.get('kind')
    face_curve = np.zeros(n,dtype=bool)
    if source.get('path') and witness in ('crowd','edge_torso','portrait_pair'):
        with np.load(source['path'],allow_pickle=False) as z:
            values, weight = z['targets'],z['weights']
        if len(values)==n and values.shape[1]>=3:
            face_curve = weight>.65
            screen[face_curve,:3] = values[face_curve,:3]
            if witness=='edge_torso':
                screen[:,:3] = values[:,:3]
    trusted = face_curve|visible
    sparse = valid & ~trusted
    if np.any(sparse):
        trusted |= sparse & (joints[:,5:7,2].min(1)>.46)
    if not trusted.any():
        trusted = valid
    known = np.where(trusted)[0]
    if not len(known):
        return None
    for j in range(3):
        screen[:,j] = np.interp(np.arange(n),known,screen[known,j])
    coverage = min(1.,float(span/n))
    observed = np.where(valid)[0]
    box = np.median(boxes[observed],axis=0)
    border = min(box[0],w-box[2])<.035*w
    face = float(np.mean(visible[ticks]|face_curve[ticks]))
    leg = float(np.mean((joints[ticks,15:17,2]>.58).all(1)))
    clarity = float(np.mean(joints[ticks,:5,2].max(1)))
    q = float(np.quantile(screen[known,2],.6))
    area = float(np.sqrt(np.median(width[observed]*height[observed])/(w*h)))
    x = float(np.median(screen[known,0])/w)
    # Camera-close, turned profiles often have a small measured face width.
    crop = (box[3]>.87*h and box[1]<.3*h and leg<.28 and (box[2]-box[0])>.125*w)
    extreme = float(np.median(width[observed])/w)
    profile = crop and not border and extreme>.14 and face>.5
    if profile:
        q = max(q,.19*h)
    interactive = float(np.mean((joints[ticks,9:11,2]>.64).any(1)))
    score = (.24*min(q/h/.33,1)+.16*min(area/.40,1)+.16*coverage
             + .13*face+.10*clarity+.14*(1.-abs(x-.5)*2)+.07*interactive)
    if border and (face<.66 or extreme>.45):
        score -= .21
    if not clarity and not face:
        score *= .45
    return dict(actor=str(actor['id']), segment=int(row['index']), tracks=list(actor.get('source_person_ids',())),
                color=str(actor.get('color_id') or actor['id']), screen=screen, box=box, valid=valid,
                first=int(ticks[0]), last=int(ticks[-1]), witness=witness, size=q, profile=bool(profile),
                border=bool(border), clarity=clarity, face=face, leg=leg, share=coverage, score=score,
                width=width, height=height, boxes=boxes, joints=joints, arm=arm, instant=face_curve,
                role='unknown', support='unknown', actor_data=actor)


def _decide(members, info, w, h, n, pair=None):
    known = info['kind'] != 'unknown'
    useful = [r for r in members if r['share']>=.31 and r['face']>=.29 and r['score']>.36]
    best = max((r['score'] for r in useful), default=0.)
    top = [r for r in useful if r['score']>=max(.43,best-.115) and not (r['border'] and r['face']<.5)]
    top.sort(key=lambda r:-r['score'])
    if pair:
        lead, partner, proof = pair
        for r in members:
            if r['actor'] in (lead['who'], partner['who']):
                r['role'] = 'principal' if r['actor']==lead['who'] else 'partner'
                r['interaction'] = dict(proof, peer=partner['who'] if r['role']=='principal' else lead['who'])
        primary = max((r for r in members if r['role']=='principal'), key=lambda r:r['score'])
    elif top:
        primary = top[0]
    else:
        return 'unknown'
    if info['angle']=='overhead' and known and len(members)>=3:
        view = 'overhead'
    elif len(members)<=2 and (primary['size']>.34*h or info['framing'] in ('close','detail')):
        view = 'portrait'
    elif len(members)>=5 and any((r['witness']=='edge_torso' or
                                  (r['border'] and np.ptp(r['box'][::2])>.55*w)) for r in members):
        view = 'boundary'
    elif known and len(members)>=5 and primary['leg']<.28 and primary['size']>.13*h:
        view = 'audience'
    elif known and info['reason'] in ('direct_landmark','rope_near_establishing_view'):
        view = 'deck'
    else:
        view = 'unknown'
    primary['role'] = 'principal'
    if not pair and view in ('audience','unknown','deck') and len(top)>1:
        second = top[1]
        if (second['size']>=.64*primary['size'] and second['share']>.41
                and ((primary['profile'] and second['profile']) or best-second['score']<.065)):
            second['role'] = 'partner'
    for r in members:
        if r['role']=='unknown':
            if r['witness']=='edge_torso' or (r['border'] and (r['box'][2]-r['box'][0])>.38*w
                                               and r['box'][1]<.21*h):
                r['role'] = 'occluder'
            elif r['score']>.54 and r['size']>max(.054*h,.45*primary['size']) and r['share']>.40:
                r['role']='supporting'
            elif view=='deck' and len(members)<=5:
                r['role']='supporting'
            else:
                r['role']='background'
        if view in ('deck','overhead'):
            r['support']='ground' if r['role']=='background' and r['size']<.58*primary['size'] else 'deck'
        elif view=='boundary':
            near=(r['role']=='background' and r['box'][0]<.04*w and r['box'][2]<.33*w
                  and r['leg']<.05 and r['box'][3]>.86*h)
            r['support']='deck' if r['role']=='occluder' or near else 'ground'
        elif view=='audience':
            r['support']='ground'
    return view


def _curve(r, faces, h, fps, view):
    """Prefer a direct face detection to a distorted shoulder profile."""
    pose = r['screen'].copy()
    n = len(pose)
    hits = []
    for f, detections in faces.items():
        if not r['valid'][f] or not detections:
            continue
        x,y,d = pose[f,:3]
        expected = max(.05*h,d)
        match = min(detections,key=lambda a: np.linalg.norm(a[:2]-[x,y])+.45*abs(a[2]-expected))
        if (np.linalg.norm(match[:2]-[x,y])<.65*expected and .45*expected<match[2]<1.85*expected
                and match[5]>.70):
            hits.append([f,match[0],match[1]+.05*match[2],match[2],match[4]])
    r['confirmed'] = [int(v[0]) for v in hits]
    if view=='boundary' and r.get('witness')=='crowd':
        r['face_matches'] = {f:tuple(box[:3]) for f,*box in hits}
    if len(hits)>=2 and r['role']!='occluder':
        anchors = np.array(hits)
        vals = np.stack([np.interp(np.arange(n),anchors[:,0],a) for a in anchors[:,1:].T],axis=1)
        close = np.min(abs(np.arange(n)[:,None]-anchors[:,0]),axis=1)<.16*fps
        level = .94 if view=='portrait' else .62
        pose[close,:3] += level*(vals[close,:3]-pose[close,:3])
        pose[:,3] = vals[:,3]
    if view=='boundary' and r['role']=='occluder':
        port = -1 if r['box'][0]<.08*(r['box'][2]-r['box'][0]) else 1
        # A cropped near torso can include the face of a different person.
        # Keep the foreground shoulder at the edge, well outside their face.
        if r['witness']!='edge_torso':
            bw = float(np.median(r['width'][r['valid']]))
            x = r['box'][2]-.13*bw if port>0 else r['box'][0]+.13*bw
            pose[:,:3] = [x,-.21*h,.43*h]
    if view in ('audience','boundary') and r['role'] in ('principal','partner'):
        # On a profile, the face detector returns part of the head.  A
        # separately measured chest-to-eye interval supplies a lower bound.
        j = r['joints']
        span = j[:,5:7,1].mean(1)-pose[:,1]
        valid = (j[:,5:7,2].max(1)>.48) & (span>.075*h) & (span<.55*h)
        bound = np.where(valid, .87*span, 0.)
        pose[:,2] = np.maximum(pose[:,2],np.minimum(bound,.38*h))
        if r['profile']:
            pose[:,2] = np.maximum(pose[:,2],.175*h)
        pose[:,2] *= 1.36
        if view=='audience':
            pose[:,2] = np.minimum(.41*h,pose[:,2])
    elif view=='portrait' and r['role']=='principal':
        pose[:,2] = np.clip(pose[:,2]*1.14,.35*h,.86*h)
    elif view=='overhead':
        pose[:,2] = np.clip(pose[:,2]*1.31,.05*h,.16*h)
    elif view=='deck' and r['leg']<.25:
        pose[:,2] *= 1.19
    elif view in ('audience','boundary') and r['role']!='occluder':
        pose[:,2] = np.clip(pose[:,2],.045*h,.14*h)
    return lowpass(pose,max(1,round(.11*fps)))


def _transitions(members, view, fps, w, h):
    for r in members:
        if r['role'] not in ('principal','partner'):
            continue
        path = r['curve']
        start, stop = r['first'],r['last']
        if start>0 and view=='boundary':
            # A tracked cloth can be attached to the *start* of a later face.
            # Require a separate face fragment in the same position beforehand.
            earlier = []
            for b in members:
                if (b is r or b['witness']!='crowd' or r['witness']!='crowd'
                        or abs(b['last']-start)>.24*fps or b['first']>=start-.2*fps):
                    continue
                a,b0 = path[start],b['curve'][b['last']]
                if np.linalg.norm(a[:2]-b0[:2])<.45*max(a[2],b0[2]) and .5<a[2]/max(b0[2],1)<2.25:
                    earlier.append(b)
            if len(earlier)==1:
                prev = earlier[0]
                first = prev['first']
                r['bridge'] = dict(source=prev['segment'], first=first, reason='adjacent_face_fragment')
                prev['covered_by'] = r['segment']
                prior = prev['curve'][first:start].copy()
                prior[:,2] = np.maximum(prior[:,2]*1.3,.177*h)
                path[first:start] = prior
                path[:, :3] = lowpass(path[:, :3], max(1,round(.12*fps)))
                r['first']=first
        if stop+1>=len(path) or stop-start<fps*.32:
            continue
        delta = path[stop,0]-path[max(start,stop-round(.31*fps)),0]
        side = 1 if delta>0 else -1
        edge = w-path[stop,0] if side>0 else path[stop,0]
        if view!='audience' or abs(delta)<.085*w or edge>.245*w:
            continue
        remaining = min(len(path)-1-stop,round(.44*fps))
        distance = edge+max(2.25*path[stop,2],.235*w)
        added = min(remaining,max(1,round(distance/(abs(delta)/(.31*fps)))))
        if added<2:
            continue
        r['exit'] = dict(last=stop,reason='outward_velocity_at_edge')
        r['last']+=added
        for i in range(1,added+1):
            path[stop+i] = path[stop]
            path[stop+i,0] += side*distance*i/added
            path[stop+i,1] += .12*h*i/added


def _seat(r, info, view, fps, h):
    if r['role']!='principal' or info['kind']=='unknown' or view not in ('deck','overhead','portrait'):
        return
    labels = info['facts'].get('subjects') or ()
    seated = any(x.get('posture') in ('seated','sitting') for x in labels)
    start = r['first']
    if view=='overhead':
        p = r['joints']
        valid = p[:,11:15,2].min(1)>.5
        thigh = (p[:,13:15,1]-p[:,11:13,1]).mean(1)
        trunk = (p[:,11:13,1]-p[:,5:7,1]).mean(1)
        bent = valid & (trunk>.12*h) & (thigh<.57*trunk)
        if np.sum(bent)>.18*len(p):
            seated=True
            start=int(np.flatnonzero(bent)[0])
    elif view=='deck' and r['leg']<.16 and r['witness']=='crowd':
        # A corner rest after backing into the rail. Require an observed
        # descent after the body came up, plus a sustained supported stance.
        p = r['curve'][:,1]
        left,right = round(.14*len(p)),round(.76*len(p))
        activity = ' '.join(str(x.get('actions')) for x in labels).lower()
        if left<right and len(p)>1.18*fps and ('held' in activity or 'rest' in activity or 'support' in activity):
            before = left+int(np.argmin(p[left:right]))
            if np.median(p[right:])-p[before]>.25*h:
                seated=True
                start=max(left,before-round(.33*fps))
                # A pan down to a corner can delay the apparent face trough.
                # Only advance onset where both hips and a bent knee agree.
                p=r.get('joints')
                if p is not None:
                    hips=p[:,11:13]
                    knees=p[:,13:15]
                    valid=(hips[:,:,2]>.55).all(1) & (p[:,5:7,2]>.43).all(1)
                    depth=hips[:,:,1]-p[:,5:7,1]
                    bend=((knees[:,:,2]>.39)&(depth>.23*h)&
                          (knees[:,:,1]-hips[:,:,1]<.42*depth)).any(1)
                    support=np.flatnonzero(valid&bend)
                    nearby=support[(support>=before-.52*fps)&(support<=before)]
                    if len(nearby)>=max(3,.16*fps):
                        start=max(left,min(start,int(nearby[0])-round(.21*fps)))
    if seated:
        r['support']='seat'
        r['seat_start']=start


def _summarize(shot, info, members, view, lines, status, fps):
    start = shot['first']+1
    cast = []
    for r in members:
        lo,hi = r['first'],r['last']
        row = dict(actor=r['actor'],segment=r['segment'],tracks=r['tracks'],color=r['color'],
                   role=r['role'],support=r['support'],first=int(start+lo),last=int(start+hi),
                   confidence=round(float(r['score']),3), box=np.round(r['box'],1).tolist(),
                   evidence=dict(face_frames=[start+f for f in r.get('confirmed',())],
                                 duration_ratio=round(r['share'],3),face_ratio=round(r['face'],3),
                                 feet_ratio=round(r['leg'],3), witness=r['witness']))
        if r.get('wardrobe'):
            row['evidence']['torso_bgr'] = np.median(r['wardrobe'],axis=0).round(2).tolist()
        if r.get('interaction'):
            row['evidence']['interaction'] = r['interaction']
        if r.get('rail_grip'):
            row['rail_grip'] = r['rail_grip']
        if 'curve' in r:
            step = max(1,round(fps/8))
            indices = sorted(set(range(lo,hi+1,step)) | {lo,hi} | {r['exit']['last'] if 'exit' in r else hi})
            row['keys'] = [[int(start+i), *np.round(r['curve'][i],3).tolist()] for i in indices]
        if 'seat_start' in r:
            row['seat_start'] = int(start+r['seat_start'])
        if 'bridge' in r:
            row['bridge'] = dict(r['bridge'],first=int(start+r['bridge']['first']))
        if 'covered_by' in r:
            row['covered_by'] = r['covered_by']
        if 'exit' in r:
            row['exit'] = dict(r['exit'],last=int(start+r['exit']['last']))
        cast.append(row)
    included = {r['segment'] for r in cast}
    for i,a in enumerate(shot.get('actors',())):
        if i not in included:
            cast.append(dict(actor=str(a['id']),segment=i,tracks=list(a.get('source_person_ids',())),
                             role='unknown',support='unknown', first=start,last=shot['end'],
                             evidence=dict(reason='missing_reliable_source_track')))
    cast.sort(key=lambda x:x['segment'])
    return dict(schema=1,kind=info['kind'],view=view,reason=info['reason'],anchors=info['anchors'],
                actors=cast,lines=lines,status=status,
                height_range_m=[.45,1.1] if info['kind']=='ring' else None)


def _separate_returning_leads(shots):
    """Disambiguate a reused colour only with two leads in a wide view.

    Both a recurring dark portrait and a warm-toned performer must recur
    under a *single* display identity. Keep original tracking IDs for edits.
    """
    anchor = None
    histories = defaultdict(list)
    for shot in shots:
        stage = shot.get('stage_roles') or {}
        if stage.get('kind')!='ring':
            continue
        cast = stage.get('actors',())
        for r in cast:
            rgb = r['evidence'].get('torso_bgr')
            if not rgb or r['role']!='principal' or stage['view'] not in ('portrait','deck','overhead'):
                continue
            if stage['view']=='deck' and r['evidence']['feet_ratio']>.55:
                anchor = (shot,r)
            else:
                histories[r['color']].append((shot,r,np.array(rgb)))
    if anchor is None:
        return
    start,master = anchor
    tone = np.array(master['evidence']['torso_bgr'])
    for color,uses in histories.items():
        if color==master['color'] or len(uses)<3:
            continue
        rival = next((a for a in start['stage_roles']['actors'] if a.get('color')==color
                      and a['evidence'].get('feet_ratio',0.)>.38 and a['evidence'].get('torso_bgr')),None)
        if not rival:
            continue
        alt = np.array(rival['evidence']['torso_bgr'])
        if alt[2]-alt[0] < tone[2]-tone[0]+7:
            continue
        warm = [r for s,r,bgr in uses if bgr[2]-bgr[0]>max(40.,1.8*(tone[2]-tone[0])) and bgr[1]>tone[1]*1.6]
        quiet = [(s,r) for s,r,bgr in uses if np.linalg.norm(bgr-tone)<36 and bgr[2]-bgr[0]<32]
        if not warm or len(quiet)<2:
            continue
        for s,r,bgr in uses:
            if (s['stage_roles']['view']=='portrait' and bgr[1]<=tone[1]*1.24 and r not in warm
                    and not any(row is r for _,row in quiet)):
                quiet.append((s,r))
        used = {r['color'] for s,r in quiet}
        used.update(a.get('color') for a in start['stage_roles']['actors'])
        free = next((str(i) for i in range(1,11) if str(i) not in used),None)
        if not free:
            continue
        # A helper sharing the leading colour cannot be the other lead in
        # a shot where the measured torso belongs to the opposite team.
        for shot,lead,_ in uses:
            if not any(lead is r for r in warm):
                continue
            for other in shot['stage_roles']['actors']:
                if other.get('color')==master['color'] and other['role'] in ('supporting','occluder'):
                    other['display'] = free
                    other['color_reason'] = 'attendant_in_distinct_return'
        for shot,row in quiet:
            for other in shot['stage_roles']['actors']:
                if other.get('color')==master['color'] and other['role'] not in ('principal','partner'):
                    other['display'] = free
                    other['color_reason'] = 'co_visible_with_returning_lead'
            row['display'] = master['color']
            row['color_reason'] = 'distinct_wide_view_torso_and_repeated_return'


def _linked_seats(shots):
    """Carry confirmed seated support over a short reverse cut of the same performer."""
    recent={}
    for index,shot in enumerate(shots):
        stage=shot.get('stage_roles') or {}
        if stage.get('kind')!='ring':
            recent.clear()
            continue
        for row in stage.get('actors',()):
            if row['role']!='principal':
                continue
            key=(row['actor'],row.get('display') or row['color'])
            if row.get('seat_start') is not None:
                recent[key]=(index,shot['id'])
            elif row['support']=='unknown' and key in recent and stage['view']=='portrait':
                at,sid=recent[key]
                if (index-at<=2 and row['evidence']['feet_ratio']<.05 and row.get('keys') and
                        row['evidence']['face_ratio']>.65):
                    row['seat_start']=row['first']
                    row['support']='seat'
                    row['evidence']['seated_return']=str(sid)
            else:
                recent.pop(key,None)


def _review(shots):
    rows=[]
    for shot in shots:
        evidence = shot.get('stage_roles') or {}
        cast = evidence.get('actors',())
        rows.append(dict(shot=str(shot['id']),kind=evidence.get('kind','unknown'),
                         view=evidence.get('view','unknown'),status=evidence.get('status','legacy'),
                         reason=evidence.get('reason'),anchors=evidence.get('anchors',[]),
                         roles=[{k:a.get(k) for k in ('actor','segment','role','support','first','last','color','display')} for a in cast],
                         group=list(dict.fromkeys(r['actor'] for role in ('principal','partner')
                                                for r in cast if r['role']==role))))
    return dict(schema=1,shots=rows)


def merge_review(baseline, data, retake):
    """After the worker replaces one shot, rebuild the compact index only."""
    if retake and not any(baseline.get('cast_signature',())):
        from copy import deepcopy
        # Use old shots as witnesses only; a local retake owns one record.
        linked = [dict(stage_roles=deepcopy(s.get('stage_roles') or {})) for s in baseline.get('shots',())]
        _separate_returning_leads(linked)
        _linked_seats([dict(rec,id=s.get('id')) for rec,s in zip(linked,baseline.get('shots',()))])
        for s,record in zip(baseline.get('shots',()),linked):
            if str(s.get('id'))==str(retake) and s.get('stage_roles'):
                s['stage_roles'] = record['stage_roles']
    baseline['stage_review'] = _review(baseline.get('shots', ()))


def prepare(data, folder, cancel, retake=None):
    """Read source observations; do not modify retained tracks or their motions."""
    context = _lineage(data)
    w,h,fps = data['width'],data['height'],data['fps']
    for shot in data.get('shots',()):
        sid = str(shot['id'])
        if retake and str(retake)!=sid:
            continue
        cancel()
        n = shot['end']-shot['first']
        if not sid.isdigit() or n<=0:
            continue
        info = context.get(sid,dict(kind='unknown',angle=None,framing=None,reason='no_semantics',anchors=[],facts={}))
        source = Path(folder)/f'shot-{int(sid):02d}'
        lines, members, candidates, status, view = [], [], [], 'pose_only', 'unknown'
        try:
            actors = [{k:v for k,v in a.items() if k!='presence'} for a in shot.get('actors',())]
            subjects = _observations(source,actors,n,fps)
            for subject in subjects:
                row = _pose(subject,n,w,h,fps)
                if row is not None:
                    members.append(row)
                    candidates.append(subject)
        except (KeyError,OSError,ValueError,IndexError,TypeError):
            status = 'pose_unavailable'
        pair = previs_interaction_pair.choose(candidates,h,fps) if len(candidates)>1 else None
        view = _decide(members,info,w,h,n,pair)
        if info['kind']!='unknown' and view!='unknown':
            faces,lines,status = _scan(source,shot,fps,cancel,members)
            for row in members:
                row['curve'] = _curve(row,faces,h,fps,view)
                _seat(row,info,view,fps,h)
            _transitions(members,view,fps,w,h)
            if view=='boundary' and info['kind']=='ring':
                if __package__:
                    from . import previs_stage_grip as rail
                else:
                    import previs_stage_grip as rail
                for r in members:
                    ev = rail.evidence(r,lines,shot['first']+1,shot['end'],w,h,fps)
                    r['rail_grip'] = rail.available(ev,r['segment'],shot.get('held_props',()),fps)
        shot['stage_roles'] = _summarize(shot,info,members,view,lines,status,fps)
        if not any(data.get('cast_signature') or ()):
            if view=='boundary' and any('bridge' in r for r in members):
                if __package__:
                    from . import previs_stage_bridge as bridge
                else:
                    import previs_stage_bridge as bridge
                bridge.prepare(shot,members,source,fps)
            if __package__:
                from . import previs_stage_entry as entry, previs_seat_transition as sit
                from . import previs_bearing_recovery as framing, previs_low_stance as low
            else:
                import previs_stage_entry as entry, previs_seat_transition as sit
                import previs_bearing_recovery as framing, previs_low_stance as low
            sit.observe(shot,members,w,h,fps)
            framing.prepare(shot,members,w,h,fps)
            low.prepare(shot,members,w,h,fps)
            if (data.get('people_focus')=='ALL'
                    and not shot.get('held_props') and not retake):
                if __package__:
                    from . import previs_court_stage as court, previs_court_ball as ball
                else:
                    import previs_court_stage as court, previs_court_ball as ball
                court.prepare(shot,members,w,h,fps,info,cancel=cancel)
                if shot['stage_roles'].get('court'):
                    ball.prepare(data,shot,info,members,cancel)
            if status=='ok' and not retake:
                persistence.recover_seat(shot,faces,w,h,fps)
            persistence.extend(shot,source,w,h,fps,cancel)
            entry.recover(shot,members,source,w,h,fps,cancel)
    if not retake and not any(data.get('cast_signature') or ()):
        _separate_returning_leads(data.get('shots',()))
        _linked_seats(data.get('shots',()))
    if __package__:
        from . import previs_catwalk
    else:
        import previs_catwalk
    previs_catwalk.prepare(data,folder,cancel,retake)
    data['stage_review'] = _review(data.get('shots',()))
    return data['stage_review']
