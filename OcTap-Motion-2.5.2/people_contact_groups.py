"""Contact groups computed from observed tracks and independent head evidence."""

from itertools import combinations
from pathlib import Path

import numpy as np


def _intervals(mask, minimum):
    cuts = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return [(int(a), int(b)) for a, b in cuts.reshape(-1, 2) if b-a >= minimum]


def _track_arrays(track, frames):
    boxes = np.full((frames, 4), np.nan)
    observed = np.zeros(frames, bool)
    for run in track['runs']:
        a, b = int(run['first']), int(run['end'])
        if not (0 <= a < b <= frames):
            continue
        values = np.asarray(run['boxes'], float)
        mask = np.asarray(run.get('observed', [True]*(b-a)), bool)
        if values.shape != (b-a,4) or mask.shape != (b-a,):
            continue
        valid = np.isfinite(values).all(1) & ((values[:,2:] - values[:,:2]) > 0).all(1)
        boxes[a:b] = np.where(valid[:,None], values, np.nan)
        observed[a:b] = mask & valid
    return boxes, observed


def _heads(track, count):
    output = np.full((count, 3), np.nan)
    pair = track.get('contact_pair_view')
    if not pair:
        return output
    try:
        with np.load(Path(pair[0]), allow_pickle=False) as pose:
            frames = np.asarray(pose['pair_frames'], int)
            points = pose['pair_heads'][:, pair[1], :]
        valid = (frames >= 0) & (frames < count) & np.isfinite(points).all(1) & (points[:,2] > 0.)
        output[frames[valid]] = points[valid]
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        pass
    return output


def _overlap(left, right):
    blocked = (np.minimum(left[:, 2:], right[:, 2:])-np.maximum(left[:, :2], right[:, :2])).clip(0).prod(1)
    area = np.minimum((left[:,2:]-left[:,:2]).prod(1), (right[:,2:]-right[:,:2]).prod(1))
    return np.nan_to_num(blocked/np.maximum(1., area))


def _moving_joints(track, boxes, found, rate):
    """Motion relative to the shoulder, independent of tracking/camera translation."""
    moving = np.zeros(len(found), bool)
    source = track.get('pose_observations')
    if not source:
        return moving
    try:
        with np.load(source, allow_pickle=False) as archive:
            points = archive['keypoints']
        if points.shape != (len(found),17,3):
            return moving
        lag = max(1, round(.12*rate))
        for arm in ((5,7,9),(6,8,10)):
            shoulder, elbow, wrist = points[:,arm].transpose(1,0,2)
            for joint in (elbow,wrist):
                live = found & (np.minimum(shoulder[:,2],joint[:,2]) >= .65)
                local = (joint[:,:2]-shoulder[:,:2])/np.maximum(1.,boxes[:,3]-boxes[:,1])[:,None]
                speed = np.linalg.norm(local[lag:]-local[:-lag],axis=1)
                moving[lag:] |= live[lag:] & live[:-lag] & (speed > .04)
    except (KeyError, OSError, ValueError, TypeError):
        pass
    return moving


def _overlap_events(pair, overlap, both, distant, moving, hidden, spans, rate):
    """Disjoint partition on the tracking clock, including weak box intersections."""
    hold = np.zeros(len(overlap),bool)
    for first,end in spans:
        hold[first:end] = True
    for mask in (hold, ((overlap>0.) | hidden) & ~hold):
        for start,end in _intervals(mask,1):
            section = slice(start,end)
            motion = int(np.count_nonzero((moving & both)[section]))
            far = bool(np.count_nonzero(distant[section]) > .5*(end-start))
            if hold[start]:
                kind = 'sustained_contact'
            elif far or end-start < rate:
                kind = 'crossing'
            elif motion or np.any(hidden[section]):
                kind = 'brief_contact'
            else:
                kind = 'crossing'
            yield dict(members=list(pair),range=[start,end],kind=kind,
                       route='W2' if hold[start] else 'W4', clock='tracking_exposure_zero_based',
                       both_observed=int(both[section].sum()),moving_frames=motion,
                       depth_separated=far,occluded_with_heads=int(hidden[section].sum()),
                       maximum_overlap=round(float(overlap[section].max()),4))


def analyze(manifest):
    """Group connected contacts. Keep validated seeds and every disjoint exposure span."""
    n, rate = int(manifest['frames']), float(manifest['fps'])
    n_seed = max(1, round(.20 * rate))
    n_hold = max(1, round(1.50 * rate))
    tracks = [row for row in manifest['tracks'] if row.get('role_type') not in {'anthropomorphic'}]
    ids = [str(row['id']) for row in tracks]
    observed = dict(zip(ids, [_track_arrays(row, n) for row in tracks]))
    heads = dict(zip(ids, [_heads(row, n) for row in tracks]))
    moving = {key: _moving_joints(row,*observed[key],rate) for key,row in zip(ids,tracks)} if len(ids)>1 else {}
    events = manifest['overlap_events'] = []
    links, touch = {}, {}
    for a,b in combinations(ids, 2):
        x, found = observed[a]
        y, other = observed[b]
        iou = _overlap(x,y)
        clear = found & other & (iou < .2)
        witnessed = found & other & (iou > .38)
        other_head = np.isfinite(heads[a]).all(1) & np.isfinite(heads[b]).all(1)
        xy_gap = np.linalg.norm(heads[a][:,:2]-heads[b][:,:2], axis=1)
        body_scale = np.nan_to_num(np.fmin(x[:,3]-x[:,1], y[:,3]-y[:,1]))
        tracking_occluded = (found != other) & other_head & (xy_gap <= .48*body_scale)
        # A head in isolation is insufficient. The two bodies need an observed
        # approach to the interval where one detector track becomes occluded.
        if not (np.any(iou>0.) or tracking_occluded.any()):
            continue
        # A measured pair of heads takes precedence over the box size ratio.
        taller = np.fmax(x[:,3]-x[:,1], y[:,3]-y[:,1])
        distant = found & other & ~other_head & (taller > 1.65*body_scale)
        possible = witnessed | tracking_occluded
        spans = []
        if _intervals(clear, n_seed):
            for start,end in _intervals(possible, 1):
                seen = witnessed[max(0,start-n_hold):min(n,start+n_hold)].sum()
                lost = tracking_occluded[start:end].sum() >= n_seed
                # A short disappearance needs an observed approach, not
                # a different approach which happens later in the shot.
                entered = witnessed[max(0,start-n_seed):end].sum() >= n_seed
                if ((end-start >= n_hold or (lost and entered)) and seen >= max(2,n_seed)
                        and (lost or distant[start:end].mean() <= .5)):
                    spans.append((start,end))
        events.extend(_overlap_events((a,b),iou,found & other,distant,moving[a]|moving[b],
                                      tracking_occluded,spans,rate))
        if not spans:
            continue
        links[a,b] = spans
        touch.setdefault(a, set()).add(b)
        touch.setdefault(b, set()).add(a)
    done, result = set(), []
    for ident in ids:
        if ident in done or ident not in touch:
            continue
        members, candidates = set(), [ident]
        while candidates:
            item = candidates.pop()
            if item in members:
                continue
            members.add(item)
            candidates.extend(touch[item]-members)
        done.update(members)
        distinct = {}
        for member in sorted(members, key=ids.index):
            own, found = observed[member]
            separate = found.copy()
            for other in members-{member}:
                compare, seen = observed[other]
                separate &= seen & (_overlap(own, compare) < .2)
            intervals = _intervals(separate, n_seed)
            if intervals:
                distinct[member] = intervals
        def area(member):
            boxes, valid = observed[member]
            return float(np.median((boxes[valid,2:]-boxes[valid,:2]).prod(1)))
        chosen = sorted(sorted(distinct, key=area, reverse=True)[:6], key=ids.index)
        edges = [(a,b,spans) for (a,b),spans in links.items() if a in chosen and b in chosen]
        if not edges:
            continue
        active = np.zeros(n, bool)
        for _,_,spans in edges:
            for a,b in spans:
                active[a:b] = True
        spans = _intervals(active, 1)
        first, last = spans[0][0], spans[-1][1]
        seeds = {}
        for member in chosen:
            before = [(a,b) for a,b in distinct[member] if a<first]
            after = [(a,b) for a,b in distinct[member] if b>last]
            seeds[member] = dict(before=min(first-1,before[-1][1]-1) if before else None,
                                 after=max(last,after[0][0]) if after and last<n else None)
        if not all(a in {m for edge in edges for m in edge[:2]} for a in chosen):
            chosen = [a for a in chosen if any(a in edge[:2] for edge in edges)]
            seeds = {m:seeds[m] for m in chosen}
        earliest = min((r['before'] for r in seeds.values() if r['before'] is not None), default=first)
        result.append(dict(id=str(len(result)+1), members=chosen, approach_range=[earliest,first],
                           hold_range=[first,last], contact_ranges=spans, seeds=seeds,
                           edges=[dict(members=[a,b], ranges=spans) for a,b,spans in edges],
                           clock='tracking_exposure_zero_based'))
    # A crowd may not have a common separated seed or may exceed the
    # group limit. Keep those events visible and eligible for W4.
    resolved = {tuple(edge['members']) for group in result for edge in group['edges']}
    for event in events:
        if event['route']=='W2' and tuple(event['members']) not in resolved:
            event.update(route='W4', reason='no_common_group_seed')
    events.sort(key=lambda event: (event['range'][0],event['members']))
    return result


def source_clock(manifest, count, fps):
    """Select the closest actual tracking exposure for each source exposure."""
    rows = int(manifest.get('frames', 0))
    rate = float(manifest.get('fps') or fps)
    tracking = np.arange(rows)
    mapped = np.asarray(manifest.get('decoded_source_frames', ()), dtype=int)
    if mapped.shape != (rows,) or (np.diff(mapped)<0).any():
        mapped = np.floor(tracking*fps/rate+.5).astype(int)
    inside = (mapped>=0)&(mapped<count)
    order = np.argsort(-np.abs(tracking/rate-mapped/fps), kind='stable')
    order = order[inside[order]]
    clock = np.full(count, -1)
    clock[mapped[order]] = tracking[order]
    return clock


def output_clock(groups, manifest, count, fps, actors):
    """Transfer local tracking exposures to native source shots."""
    track_count, rate = int(manifest['frames']), float(manifest['fps'])
    mapped = np.asarray(manifest.get('decoded_source_frames', ()), dtype=int)
    if mapped.shape != (track_count,) or (np.diff(mapped) < 0).any():
        mapped = np.floor(np.arange(track_count)*fps/rate+.5).astype(int)
    def span(a, b):
        a, b = max(0, min(track_count-1, a)), max(1, min(track_count, b))
        return [max(0, min(count, int(mapped[a]))), max(0, min(count, int(mapped[b-1])+1))]
    resolved = {}
    for actor in actors:
        for track in actor.get('source_person_ids', ()):
            resolved.setdefault(str(track), set()).add(str(actor['id']))
    result = []
    for group in groups:
        members = group['members']
        if any(len(resolved.get(m, ())) != 1 for m in members):
            continue
        public = {m: next(iter(resolved[m])) for m in members}
        if len(set(public.values())) != len(public):
            continue
        intervals = [row for a,b in group['contact_ranges'] if (row := span(a,b))[0] < row[1]]
        if not intervals:
            continue
        seeds = {public[track]: {key: min(count-1, max(0, int(mapped[value])))
                                if value is not None else None for key, value in row.items()}
                 for track, row in group['seeds'].items()}
        start, end = group['approach_range']
        approach = [int(mapped[start]), int(mapped[end])] if 0 <= start <= end < track_count else [0, intervals[0][0]]
        result.append(dict(group, members=[public[m] for m in members], tracks=members,
                           approach_range=approach, hold_range=[intervals[0][0], intervals[-1][1]],
                           contact_range=[intervals[0][0], intervals[-1][1]], contact_ranges=intervals,
                           edges=[dict(members=[public[m] for m in item['members']],
                                       ranges=[span(a,b) for a,b in item['ranges']]) for item in group['edges']],
                           seeds=seeds, clock='source_exposure_zero_based'))
    return result


def visibility(points, boxes, group_member, rival_frames=(), other_boxes=()):
    """0 unobserved, 1 observed on the performer, 2 occluded or contested."""
    observed = np.isfinite(points).all(-1) & (points[..., 2] >= .65)
    state = observed.astype(np.uint8)
    if group_member:
        frame = np.asarray(rival_frames, int)
        frame = frame[(frame >= 0) & (frame < len(state))]
        if len(frame):
            live = ((points[frame, :, :2] >= boxes[frame, None, :2]).all(-1)
                    & (points[frame, :, :2] <= boxes[frame, None, 2:]).all(-1))
            for other in other_boxes:
                contested = ((points[frame, :, :2] >= other[frame, None, :2]).all(-1)
                             & (points[frame, :, :2] <= other[frame, None, 2:]).all(-1))
                live &= ~contested
            state[frame] = np.where(observed[frame] & live, 1, 2)
    return state


def attach_visibility(out, manifest, shot, actors, fps, identities):
    """Save the same source-frame channel for comp and native assembly."""
    if __package__:
        from .previs_source_joints import inferred_partner_slice
    else:
        from previs_source_joints import inferred_partner_slice
    count = int(shot['end']-shot['first'])
    tracking = int(manifest.get('frames', 0))
    if not count or not tracking:
        return
    group_members = {str(member) for group in shot.get('contact_groups', ()) for member in group['members']}
    rivals = (identities.get('source_pose') or {}).get('rival_joint_frames') or {}
    decoded = np.asarray(manifest.get('decoded_source_frames', ()), dtype=int)
    if decoded.shape != (tracking,) or (np.diff(decoded) < 0).any():
        decoded = np.floor(np.arange(tracking)*fps/float(manifest['fps'])+.5).astype(int)
    valid = (decoded >= 0) & (decoded < count)
    tracks = {str(track['id']):track for track in manifest['tracks']}
    boxes_by_track = {key:_track_arrays(track, tracking)[0] for key,track in tracks.items()}
    shared = {track:set(group['tracks'])-{track}
              for group in shot.get('contact_groups', ()) for track in group['tracks']}
    for segment, actor in enumerate(actors):
        seen = np.zeros((count,17), bool)
        contested = np.zeros_like(seen)
        used = False
        for key in map(str, actor.get('source_person_ids', ())):
            track = tracks.get(key, {})
            if not track.get('pose_observations'):
                continue
            try:
                with np.load(track['pose_observations'], allow_pickle=False) as archive:
                    points = archive['keypoints']
                    rebuilt = archive['masked_frames'] if 'masked_frames' in archive else np.array([], int)
                if points.shape != (tracking,17,3):
                    continue
                other_boxes = [boxes_by_track[person] for person in sorted(shared.get(key, ()))]
                channel = visibility(points, boxes_by_track[key], str(actor['id']) in group_members,
                                     np.setdiff1d(rivals.get(key, ()), rebuilt), other_boxes)
                rebuilt = rebuilt[(rebuilt >= 0) & (rebuilt < tracking)]
                channel[rebuilt] = np.where(points[rebuilt,:,2] >= .65, 1, 2)
            except (OSError, ValueError, KeyError, TypeError, IndexError):
                continue
            np.logical_or.at(seen, decoded[valid], channel[valid] == 1)
            np.logical_or.at(contested, decoded[valid], channel[valid] == 2)
            used = True
        if used:
            values = np.where(seen, 1, np.where(contested, 2, 0)).astype(np.uint8)
            # Apply after combining detector ticks on the decoded shot clock.
            values[inferred_partner_slice(actor, count)] = 0
            path = out/f'visibility-{segment+1:03d}.npz'
            temporary = path.with_name(path.stem+'.partial.npz')
            np.savez_compressed(temporary, indices=np.arange(count), joint_visibility=values)
            temporary.replace(path)
            actor['joint_visibility'] = str(path)


def construction_intervals(shot, actor):
    who = str(actor['id'])
    return tuple(tuple(span) for group in shot.get('contact_groups', ())
                 if who in map(str,group['members'])
                 for span in group.get('rigid_transition_ranges',
                                       group.get('transition_ranges') or group.get('construction_ranges', ())))


def construction_mask(shot, actor, indices):
    indices = np.asarray(indices)
    mask = np.zeros(indices.shape,bool)
    for first,end in construction_intervals(shot,actor):
        mask |= (indices>=first)&(indices<end)
    return mask


def legacy_support_envelope(shot, actor, indices, fps):
    indices = np.asarray(indices)
    result = np.ones(indices.shape,float)
    for first,end in construction_intervals(shot,actor):
        # Keep two frames at the joint untouched, and taper physical fixes
        # in adjacent legacy frames so a support lift does not end in a snap.
        distance = np.maximum(first-indices,indices-end+1)
        t = np.clip((distance-2.)/max(3.,.26*fps),0.,1.)
        result = np.minimum(result,t*t*(3.-2.*t))
    return result


def assign_actors(groups, actors):
    """Resolve an already normalised contact group against the assembled cast."""
    by_track = {}
    for actor in actors:
        for track in actor.get('source_person_ids', ()):
            by_track.setdefault(str(track), set()).add(str(actor['id']))
    result = []
    for group in groups:
        tracks = group.get('tracks', group['members'])
        if any(len(by_track.get(track, ())) != 1 for track in tracks):
            continue
        assigned = [next(iter(by_track[track])) for track in tracks]
        if len(set(assigned)) != len(assigned):
            continue
        alias = dict(zip(group['members'], assigned))
        result.append(dict(group, members=assigned,
                           construction=[dict(span, arms={alias[key]: value for key, value in span['arms'].items()},
                                              arm_sources={alias[key]: value for key,value in span.get('arm_sources',{}).items()})
                                         for span in group.get('construction', ())],
                           seeds={alias[key]: value for key,value in group['seeds'].items()},
                           edges=[dict(edge, members=[alias[member] for member in edge['members']])
                                  for edge in group['edges']]))
    return result
