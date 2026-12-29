"""Shot-wide identity evidence with co-visible actors as hard negative pairs."""
import numpy as np
from collections import Counter
from itertools import combinations


def _matching_pose(a, b, heights, width, height):
    """Independently cropped poses must agree on both a face and the body."""
    def inside(p):
        return ((p[..., 0] > 1) & (p[..., 0] < width - 1) &
                (p[..., 1] > 1) & (p[..., 1] < height - 1))
    valid = (a[..., 2] > .45) & (b[..., 2] > .45) & inside(a) & inside(b)
    distances = np.linalg.norm(a[..., :2] - b[..., :2], axis=-1)
    tolerance = np.maximum(2., heights * .035)
    eye_span = np.minimum(np.linalg.norm(a[:, 1, :2] - a[:, 2, :2], axis=1),
                          np.linalg.norm(b[:, 1, :2] - b[:, 2, :2], axis=1))
    face_tolerance = np.where(valid[:, 1] & valid[:, 2],
                              np.minimum(tolerance, np.maximum(2., .55 * eye_span)), tolerance)
    face = (valid[:, :5] & (distances[:, :5] < face_tolerance[:, None])).sum(axis=1) >= 3
    different_faces = (valid[:, :5] & (distances[:, :5] > 3 * face_tolerance[:, None])).sum(axis=1) >= 3
    if np.any(different_faces[:-1] & different_faces[1:]):
        return False
    close = valid & (distances < tolerance[:, None])
    torso = close[:, [5, 6, 11, 12]].any(axis=1)
    return np.count_nonzero(face & torso) >= max(4, len(a) * .70)


def shot_handoffs(rows, tracks, identities, cast, keypoints, width, height):
    """Resolve a detector restarting on the same person, within this shot only."""
    rows_by_person = {r['person_id']: r for r in rows}
    counts = Counter(r['person_id'] for r in rows)
    poses = {}
    matches = []
    for first, second in combinations(sorted(rows_by_person.values(), key=lambda r: r['first']), 2):
        left, right = first['person_id'], second['person_id']
        begin, end = second['first'], first['end']
        overlap = end - begin
        # Both ends need an independently observed stretch. Two people who
        # share most of a shot, or tracks with other runs, are not a handoff.
        if (not 4 <= overlap <= 24 or counts[left] != 1 or counts[right] != 1 or
                begin - first['first'] < overlap or second['end'] - end < overlap):
            continue
        if any(tracks[pid].get('role_type') == 'anthropomorphic' for pid in (left, right)):
            continue
        runs = [tracks[pid]['runs'] for pid in (left, right)]
        if any(len(r) != 1 or r[0]['first'] > begin or r[0]['end'] < end for r in runs):
            continue
        heights = []
        for (run,) in runs:
            boxes = np.asarray(run['boxes'][begin-run['first']:end-run['first']])
            heights.append(boxes[:, 3] - boxes[:, 1])
        for row in (first, second):
            pid = row['person_id']
            if pid not in poses:
                poses[pid] = keypoints(row)
        p = poses[left][begin-first['first']:end-first['first']]
        q = poses[right][begin-second['first']:end-second['first']]
        if len(p) == overlap and len(q) == overlap and _matching_pose(p, q, np.minimum(heights[0], heights[1]), width, height):
            matches.append((left, right))

    seen = Counter(pid for pair in matches for pid in pair)
    shots = {}
    for (shot, _), identity in cast.items():
        shots.setdefault(identity, set()).add(shot)
    handoffs = {}
    for left, right in matches:
        if seen[left] != 1 or seen[right] != 1:
            continue
        def evidence(pid):
            row = rows_by_person[pid]
            return len(shots.get(identities[pid], ())), row['end'] - row['first']
        identity = identities[max((left, right), key=evidence)]
        # A third track already representing the chosen actor at this time
        # makes the assignment ambiguous. Keep the independent observations.
        if any(identities[pid] == identity and pid not in (left, right)
               and any(r['end'] > rows_by_person[left]['first'] and r['first'] < rows_by_person[right]['end']
                       for r in track['runs']) for pid, track in tracks.items()):
            continue
        identities[left] = identities[right] = identity
        handoffs[left] = right
    return handoffs


def similarity(a,b):
    if not len(a) or not len(b):return 0.
    scores=np.asarray(a)@np.asarray(b).T;count=min(scores.shape)
    return float((np.median(np.sort(scores.max(0))[-count:])+np.median(np.sort(scores.max(1))[-count:]))/2)


def phone_performers(nodes, cast, semantic_shots, places):
    """Associate an observed call with its measured track and recurring scene partner."""
    import re
    from collections import defaultdict
    from itertools import groupby

    callers = {}
    by_place = defaultdict(list)
    place_for = {str(shot): name for name, shots in places.items() for shot in shots}
    for shot, group in groupby(nodes, key=lambda n: n['shot']):
        group = list(group)
        row = semantic_shots.get(str(shot), {})
        subjects = row.get('subjects', ())
        matches = []
        for subject in subjects:
            actions = [bool(re.search(r'\b(phone|telephone|handset|receiver)\b', action, re.I))
                       and bool(re.search(r'\b(talk\w*|speak\w*|listen\w*|ear|answer\w*)\b', action, re.I))
                       for action in subject.get('actions', ()) if isinstance(action, str)]
            if any(actions):
                matches.append((subject.get('position'), actions))
        if len(matches) != 1 or len(group) not in (1, 2):
            continue
        side, actions = matches[0]
        if len(group) == 1 and len(subjects) == 1:
            target, = group
        elif len(group) == 2 and side in ('left', 'right'):
            # The semantic position must pick one separated, measured body.
            xs = []
            for node in group:
                centers = [(b[0]+b[2])/(2*node['width']) for run in node['track']['runs']
                           for j,b in enumerate(run['boxes']) if 'observed' not in run or run['observed'][j]]
                xs.append(float(np.median(centers)) if len(centers) >= 5 else np.nan)
            if not all(np.isfinite(xs)) or min(xs) > .42 or max(xs) < .58 or max(xs)-min(xs) < .26:
                continue
            target = group[int(np.argmin(xs) if side == 'left' else np.argmax(xs))]
        else:
            continue
        key = (shot, target['track']['id'])
        partners = {cast[shot,n['track']['id']] for n in group if n is not target}
        callers[key] = dict(cues=actions, frames=row.get('frames', []))
        if str(shot) in place_for:
            by_place[place_for[str(shot)]].append((target, key, cast[key], partners))

    revisions=[]
    for place, rows in by_place.items():
        ids = {r[2] for r in rows}
        if len(ids) != 2 or any(sum(r[2]==i for r in rows)<2 for i in ids):
            continue
        # One local sequence, same independently tracked co-star in reverse
        # angles, repeated appearance within each view, no co-visible callers.
        orders=[r[0]['order'] for r in rows]
        if max(orders)-min(orders) > 8:
            continue
        partners = [set.union(*(r[3] for r in rows if r[2]==i)) for i in ids]
        if len(set.intersection(*partners)) != 1 or any(p & ids for p in partners):
            continue
        occupied = defaultdict(set)
        for node in nodes:
            occupied[node['shot']].add(cast[node['shot'], node['track']['id']])
        if any(ids <= cast_ids for cast_ids in occupied.values()):
            continue
        banks=[[r[0]['vectors'] for r in rows if r[2]==i] for i in sorted(ids)]
        if any(max((similarity(x,y) for x,y in combinations(group,2)),default=0)<.65 for group in banks):
            continue
        if max(similarity(x,y) for x in banks[0] for y in banks[1]) < .40:
            continue
        canonical=min(ids, key=lambda ident: next(n['order'] for n in nodes if cast[n['shot'],n['track']['id']]==ident))
        for _,key,old,_ in rows:
            if old != canonical:
                cast[key]=canonical
                revisions.append(dict(shot=key[0],track=key[1],previous=old,identity=canonical,place=place))
    return callers,revisions


def conflict(a,b):
    if a['shot']!=b['shot']:return False
    for x in a['track']['runs']:
        for y in b['track']['runs']:
            first=max(x['first'],y['first']);end=min(x['end'],y['end'])
            if end<=first:continue
            # Duplicate short overlapping tracker fragments can belong to one
            # actor; two separately positioned co-visible people cannot.
            ious=[]
            for f in range(first,end):
                p=np.array(x['boxes'][f-x['first']])[:4];q=np.array(y['boxes'][f-y['first']])[:4]
                area=np.maximum(0,np.minimum(p[2:],q[2:])-np.maximum(p[:2],q[:2])).prod()
                ious.append(area/max(1,np.prod(p[2:]-p[:2])+np.prod(q[2:]-q[:2])-area))
            short_duplicate=end-first<=3 and max(ious,default=0)>.15
            if np.median(ious)<.65 and not short_duplicate:return True
    return False


def _observed_boxes(track):
    """Prepared detections use a 30 Hz clock even for a different source fps."""
    boxes = {}
    if track.get('role_type'):
        return boxes
    for run in track.get('runs', ()):
        for index, (raw, measured) in enumerate(zip(run.get('boxes', ()), run.get('observed', ()))):
            if not measured:
                continue
            box = np.asarray(raw[:4], dtype=float)
            if box.size == 4 and np.isfinite(box).all() and (box[2:] > box[:2]).all():
                boxes[run['first'] + index] = box
    return boxes


def _crossing(before, after, cover):
    """The same foreground silhouette must hide both ends of a moving track."""
    last, first = max(before), min(after)
    if not all(t in cover for t in range(last, first + 1)):
        return False
    # Compare in the foreground person's frame, so a pan alone cannot count
    # as walking. The centre of a clipped box is biased away from the cover.
    def relative(t, box):
        c = cover[t]
        return (box[0] + box[2] - c[0] - c[2]) / (2 * (c[2] - c[0]))

    a, b = before[last], after[first]
    left, right = relative(last, a), relative(first, b)
    if left * right >= 0 or not all(.12 <= abs(x) <= .76 for x in (left, right)):
        return False
    h = max(cover[last][3] - cover[last][1], cover[first][3] - cover[first][1])
    if abs((a[1] - cover[last][1]) - (b[1] - cover[first][1])) > .14 * h:
        return False
    for t, box in ((last, a), (first, b)):
        c = cover[t]
        overlap = np.minimum(c[2:], box[2:]) - np.maximum(c[:2], box[:2])
        if (overlap < (box[2:] - box[:2]) * [.18, .6]).any():
            return False
        if not .32 * h <= box[3] - box[1] <= 1.35 * h:
            return False
    # Reject two stationary bystanders on opposite sides and reversals.
    for data, t, step, edge in ((before, last, -1, left), (after, first, 1, right)):
        samples = [relative(u, data[u]) for u in range(t + 4*step, t + 13*step, step)
                   if u in data and u in cover]
        if len(samples) < 3 or np.sign(edge) * (np.median(samples) - edge) < .075:
            return False
    return True


def _occlusion_links(nodes, scores):
    """Find unambiguous disjoint continuations before assigning cross-cut IDs."""
    by_shot = {}
    for i, node in enumerate(nodes):
        by_shot.setdefault(node['shot'], []).append(i)
    for ids in by_shot.values():
        if len(ids) < 3:
            continue
        boxes = {i: _observed_boxes(nodes[i]['track']) for i in ids}
        usable = [i for i in ids if len(boxes[i]) >= 6 and len(nodes[i]['vectors']) >= 2]
        candidates = []
        for i in usable:
            earlier = nodes[i]['track']
            end = max(r['end'] for r in earlier['runs'])
            if max(boxes[i]) != end - 1:
                continue
            for j in usable:
                if i == j or not scores[i,j] >= .52:
                    continue
                start = min(r['first'] for r in nodes[j]['track']['runs'])
                if not 0 <= start - end <= 12 or start != min(boxes[j]):
                    continue
                for k in ids:
                    if k in (i,j) or scores[i,j] < max(scores[i,k], scores[j,k]) + .045:
                        continue
                    if _crossing(boxes[i], boxes[j], boxes[k]):
                        candidates.append((i,j,k))
        outgoing = Counter(i for i,_,_ in candidates)
        incoming = Counter(j for _,j,_ in candidates)
        for i,j,k in sorted(candidates, key=lambda item: min(boxes[item[0]])):
            if outgoing[i] == incoming[j] == 1:
                yield i,j,k,min(boxes[j]) - max(boxes[i]) - 1


def cluster(nodes):
    n=len(nodes);S=np.array([[similarity(a['vectors'],b['vectors']) for b in nodes] for a in nodes])
    bad=np.array([[conflict(a,b) for b in nodes] for a in nodes]);groups=[{i} for i in range(n)]
    links = []
    for i,j,k,gap in _occlusion_links(nodes,S):
        a = next(g for g in groups if i in g)
        b = next(g for g in groups if j in g)
        if a is b or bad[np.ix_(list(a),list(b))].any():
            continue
        a.update(b)
        groups.remove(b)
        links.append(dict(shot=nodes[i]['shot'], previous=nodes[i]['track']['id'],
                          following=nodes[j]['track']['id'], cover=nodes[k]['track']['id'],
                          gap_frames_30hz=gap, appearance=round(float(S[i,j]),4)))
    # Global, strongest-first association incorporates alternate views rather
    # than freezing the first (possibly distant) crop forever.
    while True:
        choices=[]
        for i,a in enumerate(groups):
            for j,b in enumerate(groups[:i]):
                aa,bb=sorted(a),sorted(b)
                if bad[np.ix_(aa,bb)].any():continue
                scores=S[np.ix_(aa,bb)]
                score=float(scores.max())
                if score>=.60:choices.append((score,i,j))
        if not choices:break
        score,i,j=max(choices);groups[j]|=groups[i];groups.pop(i)
    # Complementary distant/close views may have weak similarity, but a
    # corroborating co-visible third group is a useful negative anchor.
    changed=True
    while changed:
        changed=False;choices=[]
        for i,a in enumerate(groups):
            for j,b in enumerate(groups[:i]):
                if bad[np.ix_(list(a),list(b))].any():continue
                score=float(S[np.ix_(list(a),list(b))].max())
                common_negative=any(len(c)>=3 and bad[np.ix_(list(a),list(c))].any() and bad[np.ix_(list(b),list(c))].any() for c in groups if c is not a and c is not b)
                if common_negative and score>.52 and min(len(a),len(b))>=2:choices.append((score,i,j))
        if choices:
            _,i,j=max(choices);groups[j]|=groups[i];groups.pop(i);changed=True
    # Resolve weak short crops against the established multi-shot banks only
    # with a margin; do not force every clip into the largest cast count.
    for group in list(groups):
        if len(group)>2:continue
        candidates=[]
        for other in groups:
            if other is group or len(other)<3 or bad[np.ix_(list(group),list(other))].any():continue
            scores=S[np.ix_(list(group),list(other))]
            candidates.append((float(scores.max()),other))
        candidates.sort(key=lambda x:x[0],reverse=True)
        if candidates and candidates[0][0]>.52 and (len(candidates)==1 or candidates[0][0]-candidates[1][0]>.035):
            candidates[0][1].update(group);groups.remove(group)
    groups.sort(key=lambda g:min(g));result={}
    for identity,group in enumerate(groups,1):
        for i in group:result[(nodes[i]['shot'],nodes[i]['track']['id'])]=identity
    aliases={}
    for ident,group in enumerate(groups,1):
        if len(group)>2:continue
        candidates=[(float(S[np.ix_(list(group),list(other))].max()),j+1) for j,other in enumerate(groups) if len(other)>=3 and not bad[np.ix_(list(group),list(other))].any()]
        if candidates and max(candidates)[0]>.52:aliases[str(ident)]=max(candidates)[1]
    # Keep other shots' unresolved display aliases independent of a corrected insert.
    references=resolve_single_shots(nodes,result,groups)
    report=dict(groups=[sorted(g) for g in groups],color_aliases=aliases,nodes=[dict(shot=n['shot'],track=n['track']['id']) for n in nodes],policy='global appearance graph; co-visible negative constraints; weak crops require margin')
    if links:report['occlusion_links']=links
    if references:report['single_shot_references']=references
    return result,report


def _separate_banks(pair):
    maps=[{run['first']+i:box for run in node['track']['runs']
           for i,(box,measured) in enumerate(zip(run['boxes'],run.get('observed',()))) if measured}
          for node in pair]
    overlap=sorted(maps[0].keys() & maps[1].keys())
    if len(overlap)<max(15,.85*min(map(len,maps))):return None
    a,b=(np.asarray([boxes[f] for f in overlap]) for boxes in maps)
    width=pair[0]['width']
    if any(np.median(boxes[:,2]-boxes[:,0])>.61*width for boxes in (a,b)):return None
    intersect=np.maximum(0,np.minimum(a[:,2:],b[:,2:])-np.maximum(a[:,:2],b[:,:2])).prod(axis=1)
    area=np.minimum(np.prod(a[:,2:]-a[:,:2],axis=1),np.prod(b[:,2:]-b[:,:2],axis=1))
    separation=abs(a[:,0]+a[:,2]-b[:,0]-b[:,2])*.5
    clear=np.asarray(overlap)[(separation>.16*width)&(intersect<.28*area)]
    if len(clear)<max(9,.30*len(overlap)):return None
    banks=[n['vectors'][np.isin(n['frames'],clear)] for n in pair]
    return banks if all(len(b)>=3 for b in banks) else None


def resolve_single_shots(nodes,cast,groups):
    """Use separate views of both people on each side to check single-subject inserts."""
    keys=[(n['shot'],n['track']['id']) for n in nodes]
    shots={}
    for index,n in enumerate(nodes):
        if 'order' in n:shots.setdefault(n['order'],[]).append(index)
    references={}
    for shot,ids in shots.items():
        if len(ids)!=2 or cast[keys[ids[0]]]==cast[keys[ids[1]]]:continue
        banks=_separate_banks([nodes[i] for i in ids])
        if banks:references[shot]={cast[keys[i]]:bank for i,bank in zip(ids,banks)}
    revised=[]
    for shot,ids in shots.items():
        if len(ids)!=1:continue
        i=ids[0];target=nodes[i]['vectors'];old=cast[keys[i]]
        if len(target)<5:continue
        decisions=[]
        for at,bank in references.items():
            if old not in bank or not 0<abs(shot-at)<=3:continue
            other=next(k for k in bank if k!=old)
            scores=[similarity(target,bank[k]) for k in (old,other)]
            margin=scores[1]-scores[0]
            votes=(target@bank[other].T).max(axis=1)-(target@bank[old].T).max(axis=1)
            winner=other if scores[1]>=.40 and margin>.08 and np.mean(votes>.015)>=.85 else None
            decisions.append((at,winner,margin))
        # A neutral or contradicting nearby pair does not justify repainting a cast member.
        winners={r[1] for r in decisions}
        if len(winners)!=1 or None in winners:continue
        if not any(r[0]<shot for r in decisions) or not any(r[0]>shot for r in decisions):continue
        new=winners.pop()
        cast[keys[i]]=new
        groups[old-1].remove(i);groups[new-1].add(i)
        revised.append(dict(shot=keys[i][0],track=keys[i][1],previous=old,identity=new,
                            references=[dict(order=at,margin=round(m,4)) for at,_,m in decisions]))
    return revised


def _principal_pair(nodes):
    """Two independently observed subjects retaining their screen sides."""
    if len(nodes) != 2 or any(len(n['vectors']) < 3 for n in nodes):
        return None
    boxes = [{r['first']+i:b for r in n['track']['runs'] for i,b in enumerate(r['boxes'])
              if r.get('observed') is None or r['observed'][i]} for n in nodes]
    shared = sorted(boxes[0].keys() & boxes[1].keys())
    if len(shared) < max(3,.60*min(map(len,boxes))):
        return None
    width = nodes[0]['width']
    first,second = (np.array([b[f] for f in shared]) for b in boxes)
    distance = ((first[:,0]+first[:,2])-(second[:,0]+second[:,2]))/(2*width)
    side = np.sign(np.median(distance))
    if np.median(abs(distance)) < .15 or np.mean(distance*side > .035) < .85:
        return None
    widths = [np.median(b[:,2]-b[:,0])/width for b in (first,second)]
    mode = 'wide' if max(widths) < .32 else 'near' if min(widths) > .33 else None
    if not mode:
        return None
    return (nodes if side < 0 else nodes[::-1]),mode


def principal_palette(nodes, cast, *, report=None, cancel=lambda: None):
    """Resolve colors of repeated intercut pairs without merging co-visible cast IDs."""
    shots = {}
    for node in nodes:
        if node.get('primary'):
            shots.setdefault(node['order'],[]).append(node)
    views = {}
    for order, active in shots.items():
        measured = _principal_pair(active)
        if measured is None:
            continue
        pair,mode = measured
        identities = tuple(cast[(n['shot'],n['track']['id'])] for n in pair)
        if identities[0] != identities[1]:
            views[order] = identities, mode, pair
    updates = {}
    for ids in sorted({pair for pair,mode,_ in views.values() if mode == 'wide'}):
        wide = [i for i,(pair,mode,_) in views.items() if pair == ids and mode == 'wide']
        if len(wide)<2:
            continue
        references = [i for i in views if min(abs(i-j) for j in wide)<=3 and views[i][1]=='near']
        targets = {views[i][0] for i in references}
        if (len(targets)!=1 or len(references)<3 or min(references)>=min(wide)
                or max(references)<=max(wide) or not any(min(wide)<i<max(wide) for i in references)):
            continue
        target, = targets
        if set(ids) & set(target):
            continue
        # A third cut, cast or unknown intervening shot is not corroboration.
        if any(i not in views or views[i][0] not in (target,ids)
               for i in range(min(references+wide),max(references+wide)+1)):
            continue
        confirmed = [set(),set()]
        for pos, idx in enumerate(wide):
            pair = views[idx][2]
            if pos:
                previous=views[wide[pos-1]][2]
                same=np.array([[similarity(a['vectors'],b['vectors']) for b in previous] for a in pair])
                if np.min(np.diag(same))<.80 or np.min(np.diag(same)-np.diag(np.fliplr(same)))<.07:
                    break
            for j in references:
                against=views[j][2]
                scores=np.array([[similarity(a['vectors'],b['vectors']) for b in against] for a in pair])
                for k in (0,1):
                    score=scores[k,k]
                    if score>=.60 and score-scores[k,1-k]>.035 and score-scores[1-k,k]>.015:
                        confirmed[k].add(j)
        else:
            if min(map(len,confirmed))>=2:
                for idx in wide:
                    for n,color in zip(views[idx][2],target):
                        updates.setdefault(n['shot'],{})[n['track']['id']]=str(color)
    try:
        from .previs_wardrobe import wardrobe_pair
    except ImportError:
        from previs_wardrobe import wardrobe_pair
    contrast, evidence = wardrobe_pair(nodes, cast, (report or {}).get('color_aliases', {}), cancel)
    if evidence and report is not None:
        report['wardrobe_pair'] = evidence
    for shot, changes in contrast.items():
        updates.setdefault(shot, changes)
    try:from .previs_wardrobe import recurring_inserts
    except ImportError:from previs_wardrobe import recurring_inserts
    for shot, changes in recurring_inserts(nodes,cast,(report or {}).get('color_aliases',{}),cancel).items():
        updates.setdefault(shot,changes)
    return updates


_STRONG_FACE_MATCH = .32


def _face_similarity(a, b, *, comparable_only=False):
    if min(len(a), len(b)) < 5:
        return None
    left = np.asarray([v for v, _ in a])
    right = np.asarray([v for v, _ in b])
    yaw = np.abs(np.subtract.outer([p for _, p in a], [p for _, p in b]))
    sims = left @ right.T
    sims[yaw > .16] = -1.
    if min(np.count_nonzero(sims.max(0) > -1.), np.count_nonzero(sims.max(1) > -1.)) < 3:
        return None
    if comparable_only:
        sims = sims[np.ix_(sims.max(1) > -1., sims.max(0) > -1.)]
    return float(np.mean([np.median(sims.max(0)), np.median(sims.max(1))]))


def _measured_face_bank(video, ticks, head, at, cancel):
    try:
        from .person_identity import reaction_face_bank
    except ImportError:
        from person_identity import reaction_face_bank
    # The existing sampler searches the upper 55 percent of each supplied
    # box. Center that window on the measured head with a small search margin.
    size = .6*head[at, 2:]
    lower = head[at, :2]-size
    boxes = np.c_[lower, head[at, :2]+size*[1., 2/.55-1.]]
    runs = [dict(first=int(ticks[i]), boxes=[box], observed=[True]) for i, box in zip(at, boxes)]
    return reaction_face_bank(video, dict(runs=runs), cancel)


def _observed_samples(run, ticks, complete=False):
    seen = np.asarray(run.get('observed', []), bool)
    if seen.shape != (run['end']-run['first'],):
        return np.empty(0, int)
    source = run['first'] + np.flatnonzero(seen)
    matches = np.flatnonzero(np.isin(ticks, source))
    covered, first = np.unique(ticks[matches], return_index=True)
    if complete and len(covered) != len(source):
        return np.empty(0, int)
    return matches[first]


def reconcile_face_fragment(shot, actors, observations, manifest, track_ticks, video_ticks,
                            near, far, far_front, cancel):
    """Join a face-only detection to a paired actor only within its measured body-track gap."""
    pair = shot['paired_head_framing']
    owner_index = next(i for i, actor in enumerate(actors) if actor['id'] == pair['partner'])
    owner = actors[owner_index]
    source_tracks = {t['id']: t for t in manifest['tracks']}
    track = source_tracks[owner['source_person_ids'][0]]
    if len(track['runs']) < 2:
        return
    owner_points = observations[owner_index][1]
    separated = np.linalg.norm(near[:, :2]-far[:, :2], axis=1) > .5*(near[:, 2]+far[:, 2])
    visible = (separated & (owner_points[:, 1:3, 2].min(1) > .45)
               & (np.linalg.norm(owner_points[:, 1:3, :2].mean(1)-far[:, :2], axis=1) < .35*far[:, 2]))
    matches = []
    for actor, observation in zip(actors, observations):
        if actor['id'] in (pair['near'], pair['partner']) or observation is None:
            continue
        item = source_tracks[actor['source_person_ids'][0]]
        if len(item['runs']) != 1 or sum(a['id'] == actor['id'] for a in shot['actors']) != 1:
            continue
        run = item['runs'][0]
        sides = next(((left, right) for left, right in zip(track['runs'], track['runs'][1:])
                      if left['end'] <= run['first'] and run['end'] <= right['first']), None)
        if sides is None:
            continue
        points = observation[1]
        at = _observed_samples(run, track_ticks, complete=True)
        if not len(at) or np.any(points[at, 5:, 2] > .45):
            continue
        eyes = points[at, 1:3]
        centers = eyes[:, :, :2].mean(1)
        boxes = observation[0][at]
        margin = .035*(boxes[:, 3:4]-boxes[:, 1:2])
        in_box = ((centers >= boxes[:, :2]-margin) & (centers <= boxes[:, 2:]+margin)).all(1)
        offset = np.linalg.norm(centers-far[at, :2], axis=1)
        span = np.linalg.norm(eyes[:, 0, :2]-eyes[:, 1, :2], axis=1)
        fit = (in_box & (eyes[:, :, 2].min(1) > .69) & (offset < .25*far[at, 2])
               & (span > .20*far[at, 2]) & (span < .50*far[at, 2]) & (far_front[at] > .5))
        if not np.all(fit) or np.any(np.linalg.norm(centers-near[at, :2], axis=1) <
                                         .25*near[at, 2]):
            continue
        # An additional, co-visible track claiming the same face leaves its
        # owner ambiguous, even if that other track also carries a torso.
        competing = False
        for other, record in zip(actors, observations):
            if other is actor or other['id'] in (pair['near'], pair['partner']) or record is None:
                continue
            other_eyes = record[1][at, 1:3]
            same = ((other_eyes[:, :, 2].min(1) > .45) &
                    (np.linalg.norm(other_eyes[:, :, :2].mean(1)-far[at, :2], axis=1) < .25*far[at, 2]))
            if np.any(same[:-1] & same[1:]):
                competing = True
                break
        if competing:
            continue
        banks = []
        for side in sides:
            at_source = _observed_samples(side, track_ticks)
            reference = at_source[visible[at_source]]
            banks.append(_measured_face_bank(manifest['prepared'], video_ticks, far, reference, cancel))
        query = _measured_face_bank(manifest['prepared'], video_ticks, far, at, cancel)
        scores = [_face_similarity(query, bank) for bank in banks]
        if all(score is not None and score >= _STRONG_FACE_MATCH for score in scores):
            matches.append((actor, item, run, scores))
    if len(matches) == 1:
        fragment, item, run, scores = matches[0]
        owner.setdefault('presence', {})['face_fragment'] = dict(
            actor=fragment['id'], source_person_ids=fragment['source_person_ids'],
            source_tracker_ids=item.get('source_ids', []), source_motion=fragment.get('raw'),
            source_motion_sha256=fragment.get('raw_sha256'), source_range=[run['first'], run['end']],
            source_fps=manifest['fps'], source_video=manifest.get('prepared'),
            source_video_sha256=manifest.get('prepared_sha256'), reference_scores=[round(s, 4) for s in scores])
        shot['actors'].remove(fragment)


def reaction_colors(nodes, cast, face_bank, palette_count=10):
    """Split a merged appearance label only when two intercut face banks repeat independently."""
    def key(n):
        return n['shot'],n['track']['id']

    by_shot = {}
    for node in nodes:
        if node.get('primary') and len(node['vectors']) >= 3:
            by_shot.setdefault(node['order'],[]).append(node)

    def area(node):
        sizes = [np.prod(np.subtract(box[2:],box[:2])) for run in node['track']['runs']
                 for box,seen in zip(run['boxes'],run.get('observed',())) if seen]
        return float(np.median(sizes)) if sizes else 0.

    by_id = {}
    for active in by_shot.values():
        ranked = sorted(active,key=area,reverse=True)
        if area(ranked[0]) <= 0 or (len(ranked)>1 and area(ranked[1]) > .65*area(ranked[0])):
            continue
        node = ranked[0]
        by_id.setdefault(cast[key(node)],[]).append(node)
    updates, report = {}, []
    next_identity = max(cast.values(),default=0)
    for identity, group in by_id.items():
        if len(group) < 4:
            continue
        # Only compute faces for candidates whose existing appearance bank
        # currently merges several consecutive dominant views.
        group = sorted(group,key=lambda n:n['order'])
        rows = [(n,face_bank(n)) for n in group]
        rows = [(n,p) for n,p in rows if len(p)>=5]
        active = [n for n,_ in rows]
        if len(active)<4:
            continue
        face = np.zeros((len(rows),len(rows)))
        body = face.copy()
        for i,j in combinations(range(len(rows)),2):
            a,b = rows[i][1],rows[j][1]
            score = _face_similarity(a,b)
            if score is None:
                continue
            face[i,j]=face[j,i]=score
            body[i,j]=body[j,i]=similarity(active[i]['vectors'],active[j]['vectors'])
        candidates = []
        for i,j in combinations(range(len(active)),2):
            start,end = active[i]['order'],active[j]['order']
            if not 2<=end-start<=4 or face[i,j]<_STRONG_FACE_MATCH or body[i,j]<.67:
                continue
            if (face[i,j]-max(face[i,k] for k in range(len(active)) if k!=j)<.12
                    or face[i,j]-max(face[j,k] for k in range(len(active)) if k!=i)<.12):
                continue
            others=[k for k,n in enumerate(active) if k not in (i,j) and start-2<=n['order']<=end+2]
            for k,l in combinations(others,2):
                kshot,lshot = active[k]['order'],active[l]['order']
                if not (start<kshot<end or start<lshot<end):
                    continue
                crosses=face[np.ix_((i,j),(k,l))]
                body_cross=body[np.ix_((i,j),(k,l))]
                if (np.any(body_cross==0) or crosses.max()>.21 or face[k,l]<.17
                        or face[k,l]-crosses.max()<.035 or body[k,l] < np.median(body_cross)+.025):
                    continue
                candidates.append((face[i,j],i,j,k,l))
        pairs={(i,j) for _,i,j,_,_ in candidates}
        if len(pairs)!=1:
            continue
        confidence,i,j,k,l=max(candidates)
        taken={1+(identity-1)%palette_count}
        for idx in (i,j):
            taken.update(1+(cast[key(n)]-1)%palette_count for n in by_shot[active[idx]['order']])
        display=next((v for v in range(1,palette_count+1) if v not in taken),None)
        if display is None:
            continue
        next_identity+=1
        for idx in (i,j):
            updates[key(active[idx])]=(str(next_identity),str(display))
        report.append(dict(previous=identity,assigned=next_identity,display=display,
                           shots=[active[idx]['shot'] for idx in (i,j)],
                           negative_shots=[active[idx]['shot'] for idx in (k,l)],
                           repeated_face=round(float(confidence),3),opposing_repeat=round(float(face[k,l]),3),
                           maximum_cross_face=round(float(face[np.ix_((i,j),(k,l))].max()),3)))
    if not any(n.get('primary') for n in nodes):
        return _ensemble_reactions(nodes, cast, face_bank, palette_count)
    return updates,report


def _repeat_groups(active):
    """Isolate two recurring views, each similar in every pairing, including the weakest."""
    body = np.array([[similarity(a['vectors'], b['vectors']) for b in active] for a in active])
    groups = [[i] for i in range(len(active))]
    while len(groups) > 1:
        score, i, j = max((body[np.ix_(a, b)].min(), i, j)
                          for i, a in enumerate(groups) for j, b in enumerate(groups[:i]))
        if score < .72:
            break
        groups[j].extend(groups.pop(i))
    repeated = [sorted(g) for g in groups if len(g) >= 3]
    if len(repeated) != 2:
        return None
    first, second = repeated
    order = [i in first for i in sorted(first+second)]
    if sum(a != b for a,b in zip(order,order[1:])) < 3:
        return None
    within = [min(body[i,j] for i,j in combinations(group,2)) for group in repeated]
    if max(within) < .78 or min(within) < body[np.ix_(first, second)].max()+.025:
        return None
    return first, second


def _ensemble_reactions(nodes, cast, face_bank, palette_count):
    """Split recurring foreground reaction shots in ALL mode without reducing the crowd."""
    def key(n):
        return n['shot'], n['track']['id']

    def areas(n):
        return {r['first']+i: max(0.,b[2]-b[0])*max(0.,b[3]-b[1])
                for r in n['track']['runs']
                for i,(b,v) in enumerate(zip(r['boxes'],r.get('observed',()))) if v}

    groups, shots = {}, {}
    for n in nodes:
        if not n.get('width') or 'order' not in n:
            continue
        sizes = areas(n)
        shots.setdefault(n['shot'], []).append((n, sizes))
        if (not sizes or len(n['vectors']) < 4 or n['track'].get('role_type')
                or np.median(list(sizes.values())) < .045*n['width']**2):
            continue
        same = groups.setdefault(cast[key(n)], {})
        # Multiple sizeable runs bearing the same label in one shot are ambiguous.
        same[n['order']] = n if n['order'] not in same else None

    updates, evidence = {}, []
    next_identity = max(cast.values(), default=0)
    for identity, row in groups.items():
        active = [n for _,n in sorted(row.items()) if n]
        # Bound the local intercut and skip long or unrelated sequences.
        if len(active) < 6 or active[-1]['order']-active[0]['order'] > 12:
            continue
        pair = _repeat_groups(active)
        if pair is None:
            continue
        a,b = pair
        faces = {i:face_bank(active[i]) for i in a+b}
        # Require several yaw-compatible observations in both groups.
        # Unsupported angles are unavailable evidence, not negative matches.
        scores = {(i,j):_face_similarity(faces[i],faces[j],comparable_only=True)
                  for i,j in combinations(a+b,2)}
        crosses = [(i,j,scores[i,j]) for i in a for j in b if scores[i,j] is not None]
        if (len({i for i,j,s in crosses}) < 2 or len({j for i,j,s in crosses}) < 2
                or max(s for i,j,s in crosses) > .19):
            continue
        supported = []
        for group in pair:
            repeated = [scores[i,j] for i,j in combinations(group,2) if scores[i,j] is not None]
            triples = [t for t in combinations(group,3)
                       if all(scores[i,j] is not None for i,j in combinations(t,2))]
            if triples and min(repeated) >= _STRONG_FACE_MATCH:
                supported.append((group,min(repeated)))
        if not supported:
            continue
        # If both groups have visual confirmation, retain the earlier label.
        target, confidence = supported[-1]
        opposite = b if target == a else a
        # Keep every co-visible color reserved across the entire intercut.
        # Color zero is the existing neutral material, independent of cast ID.
        taken = {1+(identity-1)%palette_count}
        for i in target:
            subject = active[i]
            visible = areas(subject)
            for other, size in shots[subject['shot']]:
                if visible.keys() & size.keys():
                    assigned = updates.get(key(other))
                    taken.add(int(assigned[1]) if assigned else 1+(cast[key(other)]-1)%palette_count)
        display = next((c for c in range(1,palette_count+1) if c not in taken), 0)
        if display in taken:
            continue
        next_identity += 1
        for i in target:
            updates[key(active[i])] = (str(next_identity),str(display))
        evidence.append(dict(previous=identity, assigned=next_identity, display=display,
                             shots=[active[i]['shot'] for i in target],
                             negative_shots=[active[i]['shot'] for i in opposite],
                             repeated_face=round(confidence,3),
                             maximum_cross_face=round(max(s for i,j,s in crosses),3),
                             neutral_fallback=display == 0))
    return updates, evidence
