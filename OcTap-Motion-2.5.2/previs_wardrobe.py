"""Read clothing contrast only for a recurring, independently observed pair."""
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import BadZipFile

import numpy as np


def _shoulders(node):
    track = node['track']
    source = track.get('pose_observations')
    if not isinstance(source, (str, Path)) or not Path(source).is_file():
        return {}
    try:
        with np.load(source, allow_pickle=False) as archive:
            pose = archive['keypoints']
    except (OSError, KeyError, ValueError, BadZipFile):
        return {}
    if pose.ndim != 3 or pose.shape[1] < 7 or pose.shape[2] != 3:
        return {}
    result = {}
    for run in track['runs']:
        for i, seen in enumerate(run.get('observed', ())):
            frame = run['first'] + i
            if not seen or not 0 <= frame < len(pose):
                continue
            p = pose[frame, 5:7]
            if (not np.isfinite(p).all() or p[:, 2].min() < .32 or p[:, 2].max() < .42
                    or np.linalg.norm(p[0, :2]-p[1, :2]) < max(12., .04*node['width'])):
                continue
            result[frame] = p[:, :2]
    return result


def _shirt(image, shoulders):
    # Small patches along the observed clavicle line rotate with the torso.
    # Use the median to discount a hand, a collar or a piece of the background.
    a, b = shoulders
    radius = max(2, round(.065*np.linalg.norm(b-a)))
    h, w = image.shape[:2]
    colors = []
    for t in (.1, .3, .5, .7, .9):
        x, y = np.rint(a*(1-t)+b*t).astype(int)
        if radius <= x < w-radius and radius <= y < h-radius:
            patch = image[y-radius:y+radius+1:2, x-radius:x+radius+1:2]
            colors.append(np.median(patch, axis=(0, 1)))
    return np.median(colors, axis=0) if len(colors) >= 4 else None


def _sample(members, cancel):
    try:
        import cv2
    except ImportError:
        return {}
    targets = defaultdict(dict)
    for index, node in enumerate(members):
        poses = _shoulders(node)
        if len(poses) < 5:
            continue
        frames = sorted(poses)
        for i in np.linspace(0, len(frames)-1, min(13, len(frames))).round().astype(int):
            frame = frames[i]
            targets[frame][index] = poses[frame]
    video = members[0].get('prepared')
    if not targets or not video:
        return {}
    samples = defaultdict(list)
    cap = cv2.VideoCapture(str(video))
    try:
        for frame in range(max(targets)+1):
            if frame % 20 == 0:
                cancel()
            if not cap.grab():
                break
            if frame not in targets:
                continue
            ok, image = cap.retrieve()
            if not ok:
                continue
            for index, points in targets[frame].items():
                # Prepared videos can be uniformly scaled from the pose canvas.
                scale = image.shape[1]/members[index]['width']
                color = _shirt(image, points*scale)
                if color is not None:
                    samples[index].append(color)
    except cv2.error:
        return {}
    finally:
        cap.release()
    return {members[i]['track']['id']: np.asarray(rows) for i, rows in samples.items() if len(rows) >= 5}


def _size(node):
    return sum(max(0, b[2]-b[0])*max(0, b[3]-b[1])
               for run in node['track']['runs']
               for b, seen in zip(run['boxes'], run.get('observed', ())) if seen)


def recurring_inserts(nodes, cast, aliases, cancel, sample=_sample):
    """Recover display colours when a recurring pair fragments at fast cuts.

    Never merge actor IDs. Require independently measured costume contrast,
    a partner already known and agreement across separate appearance banks.
    """
    shots = defaultdict(list)
    for n in nodes:
        if n['track'].get('role_type'):
            return {}
        shots[n['shot']].append(n)
    if len(shots)<6 or any(len(g)>2 for g in shots.values()):
        return {}
    def color(n):
        identity = cast[n['shot'],n['track']['id']]
        return str(aliases.get(str(identity),identity))
    pairs = {s:sorted(g,key=color) for s,g in shots.items() if len(g)==2}
    votes = Counter(tuple(map(color,g)) for g in pairs.values())
    if len(votes)<2:
        return {}
    pair,count = votes.most_common(1)[0]
    if pair[0]==pair[1] or count<4 or count*2<=len(pairs):
        return {}
    known = {s:g for s,g in pairs.items() if tuple(map(color,g))==pair}
    if len(known)<.45*len(shots):
        return {}
    def luminance(g):
        values = sample(g,cancel)
        medians = []
        for n in g:
            raw = values.get(n['track']['id'])
            if raw is None or len(raw)<5:
                return
            lum = raw @ np.array([.114,.587,.299])
            medians.append(np.median(lum))
        if min(medians)>50 or np.ptp(medians)<31:
            return
        return np.array(medians)
    anchors = [v for g in known.values() if (v:=luminance(g)) is not None]
    if len(anchors)<3:
        return {}
    light = int(np.argmax(np.median(anchors,axis=0)))
    if np.mean(np.argmax(anchors,axis=1)==light)<.85:
        return {}
    try:from .previs_identity import similarity
    except ImportError:from previs_identity import similarity
    changes = {}
    for s,g in pairs.items():
        labels = list(map(color,g))
        if len(set(labels)&set(pair))!=1 or labels[0]==labels[1]:
            continue
        if min(len(x.get('vectors',())) for x in g)<3:
            continue
        pos = next(i for i,label in enumerate(labels) if label not in pair)
        target = 1-pair.index(labels[1-pos])
        node = g[pos]
        scores = np.array([[similarity(node['vectors'],v['vectors']) for v in d]
                           for d in known.values()])
        diff = scores[:,target]-scores[:,1-target]
        consistent = (scores[:,target]>.5)&(diff>.015)
        measured = luminance(g)
        if measured is None:
            # A sparse insert can borrow an immediately adjacent resolved
            # identity only if appearance supports the same assignment.
            match = any(other['track']['id'] in changes.get(k,{})
                        and changes[k][other['track']['id']]==pair[target]
                        and abs(node['order']-other['order'])==1
                        and cast[k,other['track']['id']]==cast[s,node['track']['id']]
                        for k,group in pairs.items() for other in group)
            if not match or consistent.sum()<3 or np.median(diff)<.025:
                continue
        elif ((int(np.argmax(measured))==pos)!=(target==light)
                or consistent.sum()<2 or np.median(diff)<0.):
            continue
        changes[s] = {node['track']['id']:pair[target]}
    return changes


def wardrobe_pair(nodes, cast, aliases, cancel, sample=_sample):
    """Require a measured recurring light/dark pair, never infer its members by screen side."""
    by_shot = defaultdict(list)
    for n in nodes:
        by_shot[n['shot']].append(n)
    if len(by_shot) < 3:
        return {}, {}

    def color(n):
        identity = cast[n['shot'], n['track']['id']]
        return str(aliases.get(str(identity), identity))

    def times(n):
        return {r['first']+i for r in n['track']['runs'] for i,v in enumerate(r.get('observed', ())) if v}

    views = {}
    for shot, members in by_shot.items():
        ordered = sorted(members, key=_size, reverse=True)
        if not 2 <= len(ordered) <= 4 or not _size(ordered[1]):
            continue
        if len(ordered) > 2 and _size(ordered[2]) > .55*_size(ordered[1]):
            continue
        a, b = sorted(ordered[:2], key=color)
        if color(a) == color(b) or any(n['track'].get('role_type') for n in (a,b)):
            continue
        if any(color(n) in (color(a), color(b)) for n in ordered[2:]):
            continue
        x, y = times(a), times(b)
        if len(x & y) >= max(10, .55*max(len(x), len(y))):
            views[shot] = (color(a), color(b)), (a,b)
    votes = Counter(pair for pair,_ in views.values())
    if not votes or votes.most_common(1)[0][1] < 3:
        return {}, {}
    pair, count = votes.most_common(1)[0]
    if count * 2 <= len(views):
        return {}, {}
    measured = {}
    for shot, (ids, active) in views.items():
        if ids != pair:
            continue
        samples = sample(active, cancel)
        rows = [samples.get(n['track']['id']) for n in active]
        if any(x is None or len(x) < 5 for x in rows):
            continue
        # Suppress changes driven by flash, specular highlights or ambiguous overlap.
        levels = [x @ np.array([.114, .587, .299]) for x in rows]
        medians = np.array([np.median(x) for x in levels])
        light = int(np.argmax(medians))
        if (np.ptp(medians) < 35 or min(medians) > 48 or
                np.percentile(levels[light], 25)-np.percentile(levels[1-light], 75) < 22):
            continue
        measured[shot] = (light, medians, active)
    ranking = Counter(i for i,_,_ in measured.values())
    if not ranking:
        return {}, {}
    light, n = ranking.most_common(1)[0]
    if n < 3 or n < 2*ranking[1-light]:
        return {}, {}
    references = [s for s,(i,_,_) in measured.items() if i == light]
    anchors = np.median([measured[s][1] for s in references], axis=0)
    updates = {}
    for shot, (idx, levels, active) in measured.items():
        if idx == light:
            continue
        # The inverted pair must fit both observed reference banks.
        if max(abs(anchors-levels[::-1])) > max(40., .6*np.ptp(anchors)):
            continue
        updates[shot] = {node['track']['id']: c for node, c in zip(active, pair[::-1])}
    # A short track may have inherited an unrelated bystander's color.
    # It must fill a gap, match the same actor in independent views and
    # remain separate from a measured partner throughout the fragment.
    try:
        from .previs_identity import similarity
    except ImportError:
        from previs_identity import similarity
    for shot, members in by_shot.items():
        if shot in updates or not 3 <= len(members) <= 4:
            continue
        unknown = [m for m in members if color(m) not in pair]
        if len(unknown) != 1 or not set(pair) <= {color(m) for m in members}:
            continue
        query, = unknown
        if len(query['vectors']) < 3 or query['track'].get('role_type'):
            continue
        frames = times(query)
        if not frames or len(frames) > .4*max(len(times(m)) for m in members):
            continue
        for target, candidate in enumerate(pair):
            owners = [m for m in members if color(m) == candidate]
            partners = [m for m in members if color(m) == pair[1-target]]
            if (any(frames & times(m) for m in owners) or
                    not any(frames <= times(m) for m in partners)):
                continue
            matches = []
            for ref in references:
                active = measured[ref][2]
                if not 0 < abs(active[0]['order']-query['order']) <= 3:
                    continue
                scores = [similarity(query['vectors'], n['vectors']) for n in active]
                if scores[target] >= .54 and scores[target]-scores[1-target] > .06:
                    matches.append(ref)
            if len(matches) < 2:
                continue
            track = query['track']['id']
            shirt = sample([query], cancel).get(track)
            if shirt is None:
                continue
            value = np.median(shirt @ np.array([.114, .587, .299]))
            if abs(value-anchors[target]) + .4*np.ptp(anchors) < abs(value-anchors[1-target]):
                updates[shot] = {track: candidate}
    report = dict(light=pair[light], dark=pair[1-light], references=references,
                  observed_luma={s:{c:round(float(v),1) for c,v in zip(pair,levels)}
                                 for s,(_,levels,_) in measured.items()})
    return updates, report

