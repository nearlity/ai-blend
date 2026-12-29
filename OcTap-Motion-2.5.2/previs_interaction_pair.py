"""Select a moving pair from independent torso and contact evidence, by shot identity."""

from collections import defaultdict
from itertools import combinations

import numpy as np


def retain_opening(people, history, width, height, fps):
    """Restore a short native run discarded by the duration filter. Keep the gap unobserved."""
    if len(people) < 2 or fps <= 0:
        return []
    if __package__:
        from .person_tracking import visible_runs
    else:
        from person_tracking import visible_runs
    owners = defaultdict(list)
    for person in people:
        for key in person.get('source_ids') or [person['id']]:
            owners[str(key)].append(person)
    report = []
    for native, entries in owners.items():
        if len(entries) != 1:
            continue
        person = entries[0]
        if (person.get('role_type') or len(person.get('source_ids') or [native]) != 1
                or not person.get('runs') or not .5*fps < person['first'] < 2*fps):
            continue
        later = person['runs'][0]
        if later['end']-later['first'] < .5*fps:
            continue
        observations = {t: d['box'] for t, rows in enumerate(history[:person['first']]) for d in rows
                        if str(d['id']) == native and d.get('confidence', 0) > .25}
        runs = visible_runs(observations, max_gap=1, min_frames=max(6, round(.25*fps)), fps=fps)
        if len(runs) != 1:
            continue
        early = runs[0]
        if (early['first'] > .2*fps or not .45*fps < later['first']-early['end'] <= 1.25*fps
                or early['end']-early['first'] >= .5*fps):
            continue
        a = np.asarray(early['boxes'])
        b = np.asarray(later['boxes'][:max(5, round(.3*fps))])
        boxes = np.vstack((a, b))
        scale = boxes[:, 3]-boxes[:, 1]
        if (not np.isfinite(boxes).all() or min(scale) < .32*height
                or min(boxes[:, 0]) < width*.04 or max(boxes[:, 2]) > width*.96
                or min(boxes[:, 1]) < 0 or max(boxes[:, 3]) > height
                or np.any(boxes[:, 2] <= boxes[:, 0])):
            continue
        peers = []
        for other in people:
            if other is person or other.get('role_type'):
                continue
            for run in other['runs']:
                if run['first'] > early['first'] or run['end'] < later['first'] + len(b):
                    continue
                index = np.r_[early['first']:early['end'], later['first']:later['first']+len(b)]-run['first']
                peer = np.asarray(run['boxes'])[index]
                dx = (boxes[:, ::2]-peer[:, ::2]).mean(1) / scale
                close = ((abs(dx) < .34) & (abs(dx) > .07)
                         & (abs(boxes[:, 1::2]-peer[:, 1::2]).max(1) < .20*scale))
                # Two separated, same-side detections moving together before and after the merge.
                if (min(close[:len(a)].mean(), close[len(a):].mean()) >= .7
                        and abs(np.median(dx[:len(a)])-np.median(dx[len(a):])) < .10
                        and np.ptp(boxes[:, ::2].mean(1)) > .18*np.median(scale)):
                    peers.append(other['id'])
        if len(peers) == 1:
            person['runs'].insert(0, early)
            person['first'] = early['first']
            person['observed_frames'] = sum(sum(r['observed']) for r in person['runs'])
            report.append(dict(native_id=native, peer=str(peers[0]),
                               first=early['first'], end=early['end']))
    return report


def _lanes(subjects, h, fps):
    groups = defaultdict(list)
    for s in subjects:
        groups[str(s['actor']['id'])].append(s)
    for who, parts in groups.items():
        parts.sort(key=lambda s: s['ids'][0])
        if (any(a['ids'][-1] >= b['ids'][0] for a, b in zip(parts, parts[1:]))
                or len({s['actor'].get('color_id') for s in parts}) != 1
                or len({s['actor'].get('kind') for s in parts}) != 1):
            continue
        body, boxes = np.zeros_like(parts[0]['body']), np.zeros_like(parts[0]['boxes'])
        sources = set()
        for s in parts:
            ix = s['ids']
            body[ix], boxes[ix] = s['body'][ix], s['boxes'][ix]
            sources.update(map(str, s['actor'].get('source_person_ids', ())))
        height = boxes[:, 3]-boxes[:, 1]
        torso = body[:, [5,6,11,12]]
        ok = (torso[:, :, 2].min(1) > .40) & (height > .28*h)
        if sources and ok.sum() >= max(6, .4*fps):
            yield dict(who=who, parts=parts, sources=sources, ok=ok, body=body,
                       center=torso[:, :, :2].mean(1), height=height, boxes=boxes)


def _contact(person, peer, scale):
    hand, target = person[:, 9:11], peer[:, 5:13]
    d = np.linalg.norm(hand[:, :, None, :2]-target[:, None, :, :2], axis=-1)
    return ((d < .135*scale[:, None, None]) & (hand[:, :, None, 2] > .55)
            & (target[:, None, :, 2] > .55)).any((1,2))


def _touching(person, peer, edge):
    scale = (person['height'][edge]+peer['height'][edge])*.5
    delta = abs(person['center'][edge]-peer['center'][edge])
    valid = (person['ok'][edge] & peer['ok'][edge] & (delta[:, 1] < .13*scale)
             & (delta[:, 0] > .05*scale) & (delta[:, 0] < .35*scale))
    touch = (_contact(person['body'][edge],peer['body'][edge],scale)
             | _contact(peer['body'][edge],person['body'][edge],scale))
    return valid & touch


def choose(subjects, h, fps):
    """Require a unique active pair. A long, clean face track alone casts no vote."""
    scores = []
    for a, b in combinations(_lanes(subjects, h, fps), 2):
        if a['sources'] & b['sources']:
            continue
        large = np.maximum(a['height'], b['height'])
        scale = (a['height'] + b['height'])*.5
        delta = abs(a['center'] - b['center'])
        distinct = (a['ok'] & b['ok'] & (np.minimum(a['height'], b['height']) >= .70*large)
                    & (delta[:, 1] < .13*scale) & (delta[:, 0] < .44*scale)
                    & (delta[:, 0] > .05*scale))
        ids = np.flatnonzero(distinct)
        if len(ids) < max(8, .45*fps, .18*len(scale)):
            continue
        x, y = (person['center'][ids, 0] for person in (a, b))
        # Normalized relative displacement rejects static neighbours, including camera pans.
        relative = (x-y)/scale[ids]
        if (np.ptp(np.percentile(relative, [5,95])) < .12 or
                min(np.ptp(np.percentile(z, [5,95])) for z in (x,y)) < .11*np.median(scale[ids])):
            continue
        hands = [_contact(p['body'][ids], q['body'][ids], scale[ids]) for p,q in ((a,b),(b,a))]
        both = hands[0] & hands[1]
        if both.sum() < max(5, .26*fps, .24*len(ids)) or np.ptp(ids[both]) < .38*fps:
            continue
        count = int(both.sum())
        score = (count + .35*len(ids))*np.median(scale[ids])
        proof = dict(distinct_frames=len(ids), reciprocal_frames=count)
        first, second = sorted((a,b), key=lambda p: (-int(p['ok'].sum()), p['who']))
        scores.append((score, first, second, proof))
    scores.sort(key=lambda row: -row[0])
    if scores and (len(scores) == 1 or scores[1][0] < .75*scores[0][0]):
        return scores[0][1:]


def _bracket(person, peer, lo, hi, fps, w):
    """Both sides must show a distinct, touching pair converging into one active track."""
    if not 0 < hi-lo <= 1.4*fps or peer['ok'][lo:hi].mean() < .9:
        return False
    radius = max(5, round(.4*fps))
    for edge in (slice(max(0, lo-radius),lo), slice(hi,hi+radius)):
        if _touching(person,peer,edge).sum() < max(3, .14*fps):
            return False
    box = peer['boxes'][lo:hi]
    return np.all((box[:, 0] > .03*w) & (box[:, 2] < .97*w))


def _load(subject):
    with np.load(subject['actor']['data'], allow_pickle=False) as archive:
        return dict(archive)


def _bridge(left, right, peer, lo, hi, cams, fps):
    """Follow the measured moving partner between this actor's own pose endpoints."""
    if __package__:
        from .previs_contact_gap import _pose
    else:
        from previs_contact_gap import _pose
    first, last, guide = map(_load, (left, right, peer))
    allowed = {'indices', 'root_positions', 'world_rotations', 'block_rotations'}
    if (set(first)-allowed or set(first) != set(last) or 'world_rotations' not in first
            or first['world_rotations'].shape[1:] != (24,3,3)):
        return
    ids = np.arange(lo-1, hi+1)
    driver = guide['root_positions'][ids-guide['indices'][0]]
    ends = np.array([first['root_positions'][-1],last['root_positions'][0]])
    delta = ends-driver[[0,-1]]
    if (np.max(abs(delta[:,2])) > .35 or np.linalg.norm(delta[:,:2],axis=1).max() > 1.15
            or not np.isfinite(delta).all()):
        return
    # Keep lateral motion and the better witnessed depth order through the overlap.
    # Converging image bearings do not imply coincident bodies in world space.
    u = np.linspace(0.,1.,len(ids))
    relative = delta[0]+u[:,None]*(delta[1]-delta[0])
    forward = -cams[ids,:2,2].copy()
    forward /= np.maximum(1.e-6,np.linalg.norm(forward,axis=1,keepdims=True))
    depth = (relative[:,:2]*forward).sum(1)
    if abs(depth[0]) < .14 and abs(depth[-1]) < .14:
        return
    if depth[0]*depth[-1] < 0 and min(abs(depth[0]),abs(depth[-1])) > .14:
        return
    order = np.sign(depth[[0,-1]][np.argmax(abs(depth[[0,-1]]))])
    lateral = relative[:,:2]-depth[:,None]*forward
    clearance = np.sqrt(np.maximum(0.,.40**2-(lateral**2).sum(1)))
    weight = np.minimum(1.,np.minimum(u,1-u)*4.)
    relative[:,:2] += forward*(weight*order*np.maximum(0.,clearance-depth*order))[:,None]
    root = driver+relative
    if (not np.isfinite(root).all() or np.linalg.norm(np.diff(root,axis=0),axis=1).max()*fps > 6.
            or np.linalg.norm(relative[1:-1,:2],axis=1).min() < .12):
        return
    extra = dict(indices=ids[1:-1].astype(first['indices'].dtype),
                 root_positions=root[1:-1].astype(first['root_positions'].dtype))
    for key in ('world_rotations','block_rotations'):
        if key in first:
            extra[key] = _pose(first[key][-1],last[key][0],u[1:-1],driver-root)
    if all(np.isfinite(v).all() for v in extra.values()):
        return {key:np.concatenate((v,extra[key])) for key,v in first.items()}


def _edge_motion(subject, motion, peer, step, folder, lens, cams, fps, w, h, cancel):
    """Accept only a few terminal ticks with reversible image flow, away from frame exits."""
    if __package__:
        from .previs_pair_continuity import _read_patches
        from .previs_subject_continuity import _tracked_box
    else:
        from previs_pair_continuity import _read_patches
        from previs_subject_continuity import _tracked_box
    end = len(cams)-1 if step > 0 else 0
    slot = -1 if step > 0 else 0
    anchor = int(motion['indices'][slot])
    limit = max(1, round(.10*fps))
    if not 0 < abs(end-anchor) <= limit or len(subject['ids']) < .3*fps:
        return
    near = np.arange(anchor,anchor-step*min(len(subject['ids']),round(.3*fps)),-step)
    seen = near[(subject['boxes'][near,3]-subject['boxes'][near,1] > .28*h) & peer['ok'][near]]
    if len(seen) < max(3,.14*fps) or abs(seen[0]-anchor) > 1:
        return
    first = int(seen[0])
    box = subject['boxes'][first].copy()
    shift = np.abs(subject['boxes'][seen,::2].mean(1)-peer['center'][seen,0])
    if not .04*h < np.median(shift) < .23*h:
        return
    frames = _read_patches(folder/'input.mp4',min(first,end),max(first,end)+1,w,h,cancel)
    if not frames:
        return
    centers = {first:box[:2].copy()}
    for t in range(first+step,end+step,step):
        flow = _tracked_box(frames[t-step],frames[t],box)
        if flow is None or flow[1] < 6:
            return
        box = flow[0]
        centers[t] = box[:2].copy()
    tick = np.arange(min(anchor+step,end),max(anchor+step,end)+1,dtype=motion['indices'].dtype)
    basis = cams[tick,:3,:3]
    change = basis @ cams[anchor,:3,:3].T
    root = motion['root_positions'][slot]
    depth = (cams[anchor,:3,3]-root) @ cams[anchor,:3,2]
    if not .5 < depth < 80:
        return
    delta = (np.array([centers[t] for t in tick])-centers[anchor])*[1,-1]
    offset = delta*depth/lens[tick][:,[0,1],[0,1]]
    roots = cams[tick,:3,3] + change @ (root-cams[anchor,:3,3]) + (basis[:,:,:2] @ offset[:,:,None])[:,:,0]
    if not np.isfinite(roots).all() or np.linalg.norm(roots-root,axis=1).max() > .28:
        return
    extra = dict(indices=tick, root_positions=roots.astype(motion['root_positions'].dtype))
    for key in ('world_rotations','block_rotations'):
        if key in motion:
            extra[key] = (change[:,None] @ motion[key][slot]).astype(motion[key].dtype)
    return {k:np.concatenate((v,extra[k]) if step>0 else (extra[k],v)) for k,v in motion.items()}, tick


def _settle_return(person, peer, guide, motion, tail, lo, hi, cams, fps):
    """Bound independent depth drift only while the two bodies keep touching after a split."""
    from scipy.ndimage import gaussian_filter1d

    stop = int(tail['indices'][-1])+1
    # Do not alter an unbounded walk away, an exit, or a later, unrelated exchange.
    if (stop-hi > 1.5*fps or stop-hi < .3*fps or guide['ids'][-1] < stop-1
            or tail['indices'][0] != hi or motion['indices'][-1] != hi-1):
        return
    touch = np.flatnonzero(_touching(person,peer,slice(hi,stop)))
    if (len(touch) < .37*(stop-hi) or touch[-1] < stop-hi-.32*fps
            or np.diff(touch).max(initial=0) > .35*fps):
        return
    start = max(int(motion['indices'][0]), int(guide['ids'][0]), lo-round(.60*fps))
    if lo-start < .32*fps:
        return
    ids = np.arange(start,stop)
    base = _load(guide)
    driver = base['root_positions'][ids-base['indices'][0]]
    roots = np.vstack((motion['root_positions'][start-motion['indices'][0]:],tail['root_positions']))
    camera = cams[ids]
    ray = roots - camera[:,:3,3]
    depth = -(ray*camera[:,:3,2]).sum(1)
    drift = -((roots-driver)*camera[:,:3,2]).sum(1)
    after = drift[hi-start:]
    if (not np.isfinite(np.c_[depth,drift]).all() or depth.min() < 2.
            or np.min(after) < .65 or np.max(after) > 3.
            or np.median(after) < 1. or np.max(abs(roots[:,2]-driver[:,2])) > .25):
        return
    # A ray adjustment preserves the exact pelvis bearing. Keep the rear
    # actor behind the visible partner, easing in ahead of the occlusion.
    blend = np.clip((ids-start)/(lo-start),0.,1.)
    amount = np.maximum(0.,drift-.54)*blend**2*(3.-2.*blend)
    amount = gaussian_filter1d(amount,max(.5,.05*fps),mode='nearest')
    adjusted = roots-ray*(amount/depth)[:,None]
    if (np.max(np.linalg.norm(np.diff(adjusted,axis=0),axis=1))*fps > 6.
            or np.max(amount/depth) > .18):
        return
    result = dict(changed_depth_m=round(float(amount.max()),4))
    # A merged crop can abruptly shorten *both* projected legs, just
    # before detection drops. Bridge from the last credible leg pose,
    # preserving the measured pelvis, upper body and uncorrupted steps.
    points = person['body']
    legs = points[:,15:17,1]-points[:,11:13,1]
    spans = legs.mean(1)
    trusted = points[:,[11,12,15,16],2].min(1) > .5
    before = np.flatnonzero(trusted[start:lo])+start
    later = np.flatnonzero(trusted[hi:stop])+hi
    if min(len(before),len(later)) >= max(4,.13*fps):
        reference = min(np.median(spans[before]),np.median(spans[later]))
        valid = before[spans[before] > .88*reference]
        if (len(valid) and reference > .31*np.median(person['height'][before])
                and 1 < lo-valid[-1] <= .25*fps and spans[lo-1] < .72*reference
                and (spans[valid[-1]+1:lo] < .78*reference).all() and trusted[hi]):
            if __package__:
                from .previs_contact_gap import _pose
            else:
                from previs_contact_gap import _pose
            anchor = int(valid[-1])
            first = anchor-int(motion['indices'][0])
            section = slice(anchor-start, hi-start+1)
            u = np.arange(1,hi-anchor)/(hi-anchor)
            joints = [1,2,4,5,7,8,10,11]
            # When both wrists jump to a different vertical level at the
            # *same* crop collapse and the shoulders disappear, the arm
            # endpoint belongs to the overlap, not a witnessed release.
            hands = points[:,9:11]
            if (np.all(hands[lo-1,:,1]-hands[anchor,:,1] > .45*reference)
                    and np.all(abs(hands[hi,:,1]-hands[anchor,:,1]) < .30*reference)
                    and min(hands[anchor,:,2].max(),hands[hi,:,2].max()) > .70
                    and points[anchor+1:lo,5:7,2].max() < .60):
                joints.extend([13,14,16,17,18,19,20,21,22,23])
                result['unsupported_arms'] = [anchor+1,lo]
            for key in ('world_rotations','block_rotations'):
                if key not in motion:
                    continue
                rotations = motion[key]
                estimate = _pose(rotations[first],tail[key][0],u,driver[section]-adjusted[section])
                body = rotations[first+1:]
                orient = body[:,0] @ estimate[:,0].transpose(0,2,1)
                body[:,joints] = orient[:,None] @ estimate[:,joints]
            result['compressed_legs'] = [anchor+1,lo]
    motion['root_positions'][start-motion['indices'][0]:] = adjusted[:hi-start]
    tail['root_positions'][:] = adjusted[hi-start:]
    return result


def recover(shot, subjects, folder, out, fps, w, h, cams, cancel):
    """Complete only the gap on its own actor. Never consume the partner's track or pose."""
    if (shot.get('contact_groups') or shot.get('cutaway_gaps')
            or shot.get('omitted_body_runs') or len(subjects) != len(shot['actors'])
            or len(subjects) == len({str(s['actor']['id']) for s in subjects})):
        return
    pair = choose(subjects, h, fps)
    if not pair:
        return
    a, b, proof = pair
    if any(str(prop.get('actor')) in (a['who'],b['who']) for prop in shot.get('held_props', ())):
        return
    protected = ('support','role_type','presence','hand_supports','schematic','continuity_source',
                 'assignment_source','continuity_subject','inferred_partner_range','manual',
                 'seat_event','track_handoffs','continuity_inferred')
    if any(s['actor'].get(k) for p in (a,b) for s in p['parts'] for k in protected):
        return
    if __package__:
        from .previs_frame_continuity import _read
    else:
        from previs_frame_continuity import _read
    if _read(folder/'people.json', {}).get('cut_frames'):
        return
    changes = {}
    joins = []
    for person, peer in ((a,b),(b,a)):
        for left, right in zip(person['parts'],person['parts'][1:]):
            cancel()
            lo, hi = int(left['ids'][-1]+1), int(right['ids'][0])
            guide = next((s for s in peer['parts'] if s['ids'][0]<lo and s['ids'][-1]>=hi), None)
            if guide is None or not _bracket(person,peer,lo,hi,fps,w):
                continue
            motion = _bridge(left,right,guide,lo,hi,cams,fps)
            if motion is not None:
                changes[left['index']] = (left,motion,peer['who'],list(range(lo,hi)),[])
                joins.append((person,peer,left,right,guide,lo,hi))
    if changes and shot.get('camera') and (folder/'input.mp4').is_file():
        with np.load(shot['camera'], allow_pickle=False) as archive:
            lens = archive.get('intrinsics_frames')
        if lens is not None and lens.shape == (len(cams),3,3) and np.all(lens[:,[0,1],[0,1]]>0):
            for person, peer in ((a,b),(b,a)):
                for step,subject in ((-1,person['parts'][0]),(1,person['parts'][-1])):
                    index = subject['index']
                    if index in changes:
                        _, motion, _, gap, edges = changes[index]
                    else:
                        motion, gap, edges = _load(subject), [], []
                    if set(motion)-{'indices','root_positions','world_rotations','block_rotations'}:
                        continue
                    result = _edge_motion(subject,motion,peer,step,folder,lens,cams,fps,w,h,cancel)
                    if result is not None:
                        motion, tick = result
                        changes[index] = (subject,motion,peer['who'],gap,edges+tick.tolist())
    for person, peer, left, right, guide, lo, hi in joins:
        cancel()
        motion = changes[left['index']][1]
        entry = changes.get(right['index'])
        tail = entry[1] if entry else _load(right)
        correction = _settle_return(person,peer,guide,motion,tail,lo,hi,cams,fps)
        if correction:
            changes.setdefault(right['index'],(right,tail,peer['who'],[],[]))
            for side in (left,right):
                side['actor']['interaction_alignment'] = correction
    for subject, motion, partner, gap, edges in changes.values():
        actor = subject['actor']
        dest = out/f"interaction-{subject['index']}.npz"
        np.savez_compressed(dest,**motion)
        actor.update(continuity_source=actor['data'],data=str(dest),
                     continuity_inferred=sorted(gap+edges),
                     interaction_recovery=dict(proof,partner=partner,edge_flow=edges,
                                               gap=[gap[0],gap[-1]+1] if gap else []))
        subject['ids'] = motion['indices']
    if changes:
        # Keep independent, segment-local source ticks. Only raw torso/hand
        # observations qualify, never the poses created to bridge the gap.
        for person, peer in ((a,b),(b,a)):
            for part in person['parts']:
                ids = part['ids']
                confirmed = ids[_touching(person,peer,ids)]
                if len(confirmed):
                    part['actor']['interaction_witness'] = dict(
                        peer=peer['who'], contact_ticks=confirmed.tolist())
    return bool(changes)

