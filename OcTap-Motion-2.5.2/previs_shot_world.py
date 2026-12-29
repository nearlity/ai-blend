"""Read whole-frame observations without assigning track identities or metric depths."""

LAYOUT_PROMPT = (
    'Analyze these ordered original frames as one camera shot. Consider the whole image and '
    'static background independently of moving people. Ignore logos and captions. Return a JSON '
    'object with these exact fields and values: setting (indoor/outdoor/mixed/unknown), '
    'space (room/hallway/vehicle/natural/open_ground/other/unknown), '
    'camera (static/pan/tilt/roll/tracking/push_in/pull_back/zoom/handheld/unknown), '
    'angle (level/low/high/overhead/unknown), framing (wide/medium/close/detail/unknown), '
    'ceiling (visible/implied/open/unknown), far_boundary (wall/opening/continues/unknown), '
    'landmarks (up to four short names of fixed visible background elements). '
    'Vehicle seen from outside and outdoor glimpses through windows may be mixed. If the far '
    'end disappears into darkness, use unknown. A roof above an indoor camera can be implied '
    'even when out of frame. Never infer camera travel from limb motion alone.'
)
CAST_PROMPT = (
    'Read these ordered frames together. Inventory the principal characters, secondary people, '
    'background crowd and important props, including props touched. Do not count a recurring '
    'person twice. Return a JSON object with entities and relations arrays. Each entity is '
    '[id, role, description, screen_side, depth_layer]. Use unique short IDs e1,e2,... . '
    'role=principal/supporting/crowd/prop; description is a short distinguishing phrase; '
    'screen_side=left/center/right/unknown; depth_layer=near/middle/far/unknown. Use one '
    'group for indistinct spectators. Relations are [id, relation, id], with relation '
    'in_front_of/behind/occludes/beside/holds/touches. Only give visually supported '
    'relationships. Keep fixed architecture in the background inventory unless a person interacts '
    'with it. Ignore captions. Use empty lists when appropriate. At most eight entities. '
    'Use this JSON structure: {"entities":[["e1","principal","...","center","middle"]],"relations":[]}.'
)

INVENTORY_PROMPT = (
    'Locate the main visible person, any background crowd, and the most important visible movable '
    'object involved in the action. Look separately behind the leads and at their hands. Return '
    'three entries: {"lead":[description,side],"crowd":[description,side],"prop":[description,side]}. '
    'Use [] for absent or unclear categories. Use left/center/right/spread for side and short noun '
    'phrases. Body parts, clothing, captions and fixed architecture are not props.'
)


def inventory_parts(answer):
    rows = answer if isinstance(answer, list) else [answer]
    found = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        for key in ('lead', 'crowd', 'prop'):
            pair = row.get(key)
            if (isinstance(pair, list) and len(pair) == 2 and isinstance(pair[0], str)
                    and 0 < len(pair[0].strip()) <= 100 and pair[1] in ('left','center','right','spread')):
                found[key] = dict(description=pair[0].strip(), side=pair[1])
    return found


def supplement_inventory(shot, parts):
    """Keep supporting observations separate from a physical prop or an individual track."""
    import re
    entities = shot.setdefault('entities', [])
    shot.setdefault('relations', [])
    roles = {e['role'] for e in entities}
    ids = {e['id'] for e in entities}
    checked = (shot.get('source_group') or {}).get('smaller_faces', 0)
    lead = parts.get('lead', {})
    side = {'center':'middle'}.get(lead.get('side'), lead.get('side'))
    subjects = [p for p in shot.get('subjects', []) if p['position']==side]
    words = set(re.findall(r'[a-z]+', lead.get('description','').lower()))
    posture = 'seated' if words & {'sitting','seated'} else 'standing' if 'standing' in words else None
    if (len(subjects)==1 and posture and subjects[0]['posture'] in ('standing','seated')
            and posture != subjects[0]['posture']):
        subjects[0]['posture_readings'] = [subjects[0]['posture'],posture]
        subjects[0]['posture'] = 'unknown'
    actions = ' '.join(a for subject in shot.get('subjects', []) for a in subject.get('actions', []))
    omit = {'a','an','the','is','are','in','on','at','to','with','man','woman','person','his','her',
            'people','group','background','right','left','holding','looking','visible','hand','hands',
            'arm','arms','foot','feet','body','head','ground','line','shirt','wearing','forward'}
    action_words = set(re.findall(r'[a-z]+', actions.lower())) - omit
    for field, role in [('lead','principal'),('crowd','crowd'),('prop','prop')]:
        if role in roles or field not in parts or len(ids) >= 8:
            continue
        if role == 'crowd' and not checked:
            continue
        item = parts[field]
        if role == 'prop' and not action_words.intersection(re.findall(r'[a-z]+',item['description'].lower())):
            continue
        key = next('e'+str(i) for i in range(1,9) if 'e'+str(i) not in ids)
        entity = dict(id=key, role=role, description=item['description'], side=item['side'],
                      layer='far' if role=='crowd' else 'unknown', evidence='inventory_recheck')
        if role == 'crowd':
            entity['side'] = 'unknown'  # Image-wide face evidence can include both wings of a group.
        entities.append(entity)
        ids.add(key)


def check_face_order(capture, frames, people):
    """Report a sustained face-scale ordering across two unambiguous image regions."""
    import cv2
    import numpy as np
    if __package__:
        from . import previs_dim_faces as faces
    else:
        import previs_dim_faces as faces
    regions = {e['side']:e['id'] for e in people if e['side'] in ('left','center','right')}
    if len(people) != 2 or len(regions) != 2 or not faces.MODEL.is_file():
        return None
    detector = faces._face_detector()
    ids = list(regions.values())
    measurements = []
    def observe(frame):
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(frame)-1)
        ok,image = capture.read()
        if not ok: return
        groups = {key:[] for key in ids}
        for x,y,diameter,roll,yaw,score in faces._detect(detector,image):
            side = ('left','center','right')[max(0,min(2,int(3*x/image.shape[1])))]
            if side in regions and score >= .70 and diameter >= .055*image.shape[0]:
                groups[regions[side]].append(diameter)
        if all(len(values)==1 for values in groups.values()):
            measurements.append((int(frame), groups[ids[0]][0]/groups[ids[1]][0]))
    samples = set(np.linspace(frames[0], frames[-1], min(15, frames[-1]-frames[0]+1)).round().astype(int))
    for frame in sorted(samples):
        observe(frame)
    if 0 < len(measurements) < 3:
        stride = max(1,round(float(capture.get(cv2.CAP_PROP_FPS))*.14))
        nearby = {f+i*stride for f,_ in measurements for i in (-2,-1,1,2)}
        for frame in sorted(nearby-samples):
            if frames[0] <= frame <= frames[-1]:
                observe(frame)
    if len(measurements)<3:
        return None
    ratios = np.array([r for _,r in measurements])
    if np.quantile(ratios,.20)>1.30:
        near,far = ids
    elif np.quantile(ratios,.80)<1/1.30:
        far,near = ids
    else:
        return None
    return dict(larger=near, smaller=far, frames=sorted(f for f,_ in measurements),
                ratio=round(max(float(np.median(ratios)),1/float(np.median(ratios))),2))

_LAYOUT = {
    'setting': ('indoor', 'outdoor', 'mixed', 'unknown'),
    'space': ('room', 'hallway', 'vehicle', 'natural', 'open_ground', 'other', 'unknown'),
    'camera': ('static', 'pan', 'tilt', 'roll', 'tracking', 'push_in', 'pull_back', 'zoom', 'handheld', 'unknown'),
    'angle': ('level', 'low', 'high', 'overhead', 'unknown'),
    'framing': ('wide', 'medium', 'close', 'detail', 'unknown'),
    'ceiling': ('visible', 'implied', 'open', 'unknown'),
    'far_boundary': ('wall', 'opening', 'continues', 'unknown'),
}


def layout(answer):
    if not isinstance(answer, dict):
        return None
    fields = {k: answer[k] for k, allowed in _LAYOUT.items() if answer.get(k) in allowed}
    if not fields:
        return None
    result = dict.fromkeys(_LAYOUT, 'unknown')
    result.update(fields)
    names = answer.get('landmarks')
    result['landmarks'] = [s.strip() for s in names if isinstance(s, str) and 0 < len(s.strip()) <= 72][:4] if isinstance(names, list) else []
    return result


def cast(answer):
    rows = answer.get('entities') if isinstance(answer, dict) else answer
    if not isinstance(rows, list):
        return None
    entities, relations, ids = [], [], set()
    for row in rows[:8]:
        if isinstance(row, dict):
            row = [row.get(field) for field in ('id', 'role', 'description', 'screen_side', 'depth_layer')]
        if not isinstance(row, list) or len(row) != 5 or not all(isinstance(s, str) for s in row):
            continue
        key, role, label, side, layer = row
        if (key not in ('e1','e2','e3','e4','e5','e6','e7','e8') or key in ids
                or role not in ('principal','supporting','crowd','prop') or not 0 < len(label.strip()) <= 96):
            continue
        ids.add(key)
        entities.append(dict(id=key, role=role, description=label.strip(),
                             side=side if side in ('left','center','right') else 'unknown',
                             layer=layer if layer in ('near','middle','far') else 'unknown'))
    edges = answer.get('relations', []) if isinstance(answer, dict) else []
    for row in (edges if isinstance(edges, list) else [])[:20]:
        if isinstance(row, dict):
            row = [row.get('subject'), row.get('relation'), row.get('object')]
        if not isinstance(row, list) or len(row) != 3 or not all(isinstance(s, str) for s in row):
            continue
        a, kind, b = row
        if a in ids and b in ids and a != b and kind in ('in_front_of','behind','occludes','beside','holds','touches'):
            edge = dict(subject=a, relation=kind, object=b)
            if edge not in relations:
                relations.append(edge)
    return dict(entities=entities, relations=relations)


def place_observations(shots, views):
    """Index returning views by the existing place match. Preserve conflicting shot evidence."""
    places = {str(v['shot']): v.get('place') for v in views if 'shot' in v}
    grouped = {}
    for shot in shots:
        place = places.get(str(shot['shot']))
        scene = shot.get('layout')
        if not place or not scene:
            continue
        group = grouped.setdefault(place, dict(shots=[], settings={}, landmarks={}))
        group['shots'].append(shot['shot'])
        group['settings'].setdefault(scene['setting'], []).append(shot['shot'])
        for landmark in dict.fromkeys(name.casefold() for name in scene['landmarks']):
            group['landmarks'].setdefault(landmark, []).append(shot['shot'])
    return grouped


def link_props(shots, views):
    """Attach a real set asset only for an unambiguous visible detector class in this shot."""
    import re
    views_by_id={str(v['shot']):v for v in views if 'shot' in v}
    for shot in shots:
        visible=views_by_id.get(str(shot['shot']),{}).get('visible',[])
        props=[e for e in shot.get('entities',[]) if e['role']=='prop']
        labels=[set(re.findall(r'[a-z0-9]+',p['description'].lower())) for p in props]
        for prop,description in zip(props,labels):
            matches=[]
            for obj in visible:
                if not obj.get('samples') or not obj.get('asset'):continue
                kind=set(re.findall(r'[a-z0-9]+',obj['samples'][0]['kind'].lower()))
                if kind and kind<=description and sum(kind<=other for other in labels)==1:
                    matches.append(obj['asset'])
            if len(matches)==1:prop['set_asset']=matches[0]


def verified_principals(manifest, observation):
    """A single consistent measured person must occupy the nominated image region."""
    import numpy as np
    if __package__:
        from .people_focus import _samples
    else:
        from people_focus import _samples
    frames=sorted({round(t*manifest['fps']) for t in observation.get('times',[])})
    if len(frames)<2 or not manifest.get('tracks'):
        return {}
    entities=observation.get('entities',[])
    samples=_samples(manifest,np.asarray(frames))
    centers=(samples[:,:,0]+samples[:,:,2])*.5
    matched={}
    for side,low,high in [('left',0.,.34),('center',.34,.66),('right',.66,1.)]:
        people=[e for e in entities if e['side']==side and e['role']!='prop']
        if len(people)!=1 or people[0]['role']!='principal':continue
        region=(centers>=low)&(centers<high)
        occupied=np.flatnonzero(region.any(axis=0))
        if len(occupied)<2 or np.any(region[:,occupied].sum(axis=0)!=1):continue
        ids=np.flatnonzero(region[:,occupied].all(axis=1))
        if len(ids)==1:
            matched[manifest['tracks'][int(ids[0])]['id']]=people[0]['id']
    return matched


def background_motion(images):
    """Measure motion of distributed border landmarks, excluding text margins."""
    import cv2
    import numpy as np
    views=[]
    for image in images:
        gray=cv2.cvtColor(np.asarray(image),cv2.COLOR_RGB2GRAY)
        h,w=gray.shape
        mask=np.zeros_like(gray)
        mask[int(.12*h):int(.86*h),int(.03*w):int(.97*w)]=255
        mask[:,int(.32*w):int(.68*w)]=0
        views.append((gray,mask))
    pairs=[]
    for i,((before,mask),(after,_)) in enumerate(zip(views,views[1:])):
        h,w=before.shape
        p=cv2.goodFeaturesToTrack(before,160,.012,5,mask=mask)
        if p is None or len(p)<12 or before.shape!=after.shape:continue
        q,seen,_=cv2.calcOpticalFlowPyrLK(before,after,p,None)
        if q is None:continue
        back,valid,_=cv2.calcOpticalFlowPyrLK(after,before,q,None)
        if back is None:continue
        keep=(seen[:,0]>0)&(valid[:,0]>0)&(np.linalg.norm(p[:,0]-back[:,0],axis=1)<1.)
        a,b=p[keep,0],q[keep,0]
        if len(a)<12:continue
        mat,inliers=cv2.estimateAffinePartial2D(a,b,method=cv2.RANSAC,ransacReprojThreshold=1.6)
        if mat is None:continue
        keep=inliers[:,0].astype(bool);pts=a[keep]
        if len(pts)<12 or keep.mean()<.55 or np.ptp(pts[:,0])<.55*w or np.ptp(pts[:,1])<.18*h:continue
        center=np.array([w/2,h/2]);shift=(mat[:,:2]@center+mat[:,2]-center)/[w,h]
        pairs.append(dict(pair=[i,i+1], inliers=len(pts), shift_xy=shift.round(4).tolist(),
                          scale=round(float(np.hypot(*mat[:,0])),4),
                          roll_degrees=round(float(np.degrees(np.arctan2(mat[1,0],mat[0,0]))),2)))
    return pairs
