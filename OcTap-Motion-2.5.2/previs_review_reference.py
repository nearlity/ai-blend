"""Read-only source evidence for local project capture and the assistant review queue."""
from collections import defaultdict


def _merge(spans):
    merged = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1] + 1:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged


def _gaps(merged, first, last):
    gaps = []
    cursor = first
    for start, end in merged:
        if start > cursor:
            gaps.append([cursor, start - 1])
        cursor = end + 1
    if cursor <= last:
        gaps.append([cursor, last])
    return gaps


def _size(box):
    if not isinstance(box, list) or len(box) != 4 or not all(isinstance(v, (float, int)) for v in box):
        return None
    x, y, right, bottom = box
    if right > x and bottom > y:
        return [round(bottom - y, 2), round((right - x) * (bottom - y), 2)]


def _larger_background(rows):
    # Compare only concurrent segments. The boxes are medians, not measured depth.
    leads = [r for r in rows if r['role'] in ('principal', 'partner') and r['size']]
    for row in rows:
        if row['role'] != 'background' or not row['size']:
            continue
        for lead in leads:
            lo = max(row['first'], lead['first'])
            hi = min(row['last'], lead['last'])
            if (lo <= hi and row['actor'] != lead['actor']
                    and all(a > b for a, b in zip(row['size'], lead['size']))):
                yield dict(actor=row['actor'], compare_to=lead['actor'], overlap=[lo, hi],
                           height_px=[row['size'][0], lead['size'][0]],
                           area_px2=[row['size'][1], lead['size'][1]])


def _shot(shot, prop):
    first, last = shot['first'] + 1, shot['end']
    if first < 1 or last < first:
        raise ValueError('invalid shot range')
    points = {first, last, (first + last) // 2}
    missing = []
    schematic = {str(a['id']) for a in (shot.get('actors') or []) if isinstance(a, dict) and a.get('schematic')}
    roles = (shot.get('stage_roles') or {}).get('actors') or []
    if not roles:
        missing.append('stage_roles.actors')
    grouped = defaultdict(list)
    uncertain = []
    for r in roles:
        actor = str(r.get('actor', ''))
        role = r.get('role') or 'unknown'
        reason = (r.get('evidence') or {}).get('reason')
        lo, hi = r.get('first'), r.get('last')
        if not (isinstance(lo, int) and isinstance(hi, int) and first <= lo <= hi <= last):
            missing.append(f'invalid_stage_range:{actor}')
            continue
        if (actor in schematic or actor in ('', 'None', 'unknown') or role == 'unknown'
                or reason == 'missing_reliable_source_track' or ('tracks' in r and not r['tracks'])):
            uncertain.append(dict(actor=actor, span=[lo, hi], reason=reason or 'unconfirmed_track'))
            points.update((lo, hi))
            continue
        grouped[actor].append(dict(actor=actor, role=role, first=lo, last=hi, size=_size(r.get('box'))))

    actors, segments = [], []
    for actor, rows in grouped.items():
        rows.sort(key=lambda r: r['first'])
        segments.extend(rows)
        spans = _merge((r['first'], r['last']) for r in rows)
        # An actor entering late or leaving early is not an internal interruption.
        gaps = _gaps(spans, spans[0][0], spans[-1][1])
        labels = list(dict.fromkeys(r['role'] for r in rows))
        role_spans = {label: _merge((r['first'], r['last']) for r in rows if r['role'] == label)
                      for label in labels}
        actors.append(dict(actor=actor, roles=role_spans, spans=spans, gaps=gaps))
        for lo, hi in gaps:
            points.update((lo, (lo + hi) // 2, hi))
        if len(labels) > 1 or {'principal', 'partner'}.intersection(labels):
            for r in rows:
                points.update((r['first'], r['last']))

    coverage = _merge((r['first'], r['last']) for r in segments)
    empty = _gaps(coverage, first, last)
    if empty:
        missing.append('track_coverage')
    for lo, hi in empty:
        points.update((lo, (lo + hi) // 2, hi))
    larger = list(_larger_background(segments))
    interrupted = {a['actor'] for a in actors if a['gaps']}
    larger.sort(key=lambda item: item['actor'] not in interrupted)
    for item in larger:
        points.update(item['overlap'])
    if any(r['size'] is None for r in segments):
        missing.append('actor_box')
    if not any(r['role'] == 'principal' for r in segments):
        missing.append('principal')

    if not prop:
        missing.append('prop_review')
    rejected = [{k: c.get(k) for k in ('source', 'side', 'reason')}
                for c in prop.get('candidates', []) if c.get('status') == 'rejected']
    if rejected or prop.get('rejected'):
        points.update(prop.get('source_frames', []))
    held = [{k: h.get(k) for k in ('actor', 'hands', 'first', 'last')}
            for h in (shot.get('held_props') or [])]
    for h in held:
        points.update(f for f in (h['first'], h['last']) if isinstance(f, int))

    anchors = sorted(f for f in points if first <= f <= last)
    neighbors = {n for f in anchors for n in (f - 1, f + 1) if first <= n <= last}
    return dict(shot=shot['id'], span=[first, last], actors=actors,
                no_reliable_track=empty, schematic=sorted(schematic), uncertain=uncertain,
                larger_background=larger, missing_evidence=missing,
                props=dict(status=prop.get('status'), rejected=prop.get('rejected', len(rejected)),
                           candidates_to_recheck=rejected, source_frames=prop.get('source_frames', []),
                           held=held),
                compare_frames=anchors, neighbor_frames=sorted(neighbors.difference(anchors)))


def audit(previs):
    props = prop_index(previs)
    return dict(
        frame_basis='global_1_based_inclusive',
        scope='previs_metadata_only',
        visual_review='pending',
        notes=[
            '按原机位对照原片同帧和镜内邻帧。段范围无法证明逐帧可见，真实出画和遮挡不算丢人。',
            '核实主角、互动对象、身份与支撑。框高和面积仅供筛查近景，不能确认深度或角色。',
            '核实被拒候选与实际握点、交接。物体描述来自模型，动作、场景、光影及时码仍需画面复核。',
        ],
        shots=[_shot(s, props.get(str(s['id']), {})) for s in previs['shots']],
    )


def prop_index(data):
    review = data.get('prop_review')
    if not isinstance(review, dict) or not isinstance(review.get('shots'), (list, tuple)):
        return {}
    return {str(s['shot']): s for s in review['shots'] if isinstance(s, dict) and 'shot' in s}


def _review_windows(shot, report):
    """Direct the eye to changes of evidence, never to an automatic edit."""
    first, last = report['span']
    out = {}

    def bounded(items, limit):
        if len(items) <= limit:
            return items
        out['partial'] = True
        return items[:limit-1] + items[-1:]

    def frames(values, a, b):
        if not isinstance(values, (list, tuple)):
            return []
        return sorted({v for v in values if type(v) is int and a <= v <= b})

    edges = [dict(kind=e['kind'], first=e['first'], last=e['last'], cut=e['cut'])
             for e in shot.get('transition_edges') or () if isinstance(e,dict)
             and e.get('kind') in ('wipe','dissolve')
             and all(type(e.get(k)) is int for k in ('cut','first','last'))
             and first <= e['first'] <= e['last'] <= last and e['cut'] in (first,last+1)]
    if edges:
        out['transition_edges'] = edges[:2]
    spikes = frames(shot.get('continuous_spikes'), first+1, last)
    if spikes:
        out['continuous_spikes'] = bounded(spikes, 6)

    from . import previs_contact_tasks
    cue = previs_contact_tasks.review(shot, first, last)
    if cue:
        out['contact_task'] = cue
    plane = shot.get('stance_support')
    if isinstance(plane, dict) and plane.get('mode') in ('stationary_row_dolly', 'stationary_group_camera_gauge'):
        out['group_support'] = dict(mode=plane['mode'], check_relative_feet=True,
                                    check_background_motion=True, status='inferred')
    stage = shot.get('stage_roles') or {}
    court = stage.get('court')
    if isinstance(court, dict) and isinstance(court.get('plans'), list):
        trace = stage.get('ball_trace') or {}
        def ranges(name):
            points = trace.get(name) if isinstance(trace, dict) else None
            if not isinstance(points, (list, tuple)):
                return []
            ticks = frames([p[0] for p in points if isinstance(p, (list, tuple)) and len(p)==3], first, last)
            return _merge((f,f) for f in ticks)
        observed, continued = ranges('detections'), ranges('wrist_continuation')
        plans = [p for p in court['plans'] if isinstance(p, dict)]
        out['court_review'] = dict(
            player_tracks=sum(p.get('team') in ('light','dark') for p in plans),
            official_tracks=sum(p.get('team')=='official' for p in plans),
            edge_tracks=sum(bool(p.get('edge_support')) for p in plans),
            ball_observed=bounded(observed, 6), wrist_extension=bounded(continued, 3),
            no_direct_ball=bounded(_gaps(observed, first, last), 6),
            ownership='unresolved')
        support = trace.get('support') if isinstance(trace, dict) else None
        if isinstance(support, dict) and support.get('evidence') == 'rim_rebound_player_descent_raised_wrists':
            segment = support.get('segment')
            a, b, fall = (support.get(k) for k in ('grip','last','landing'))
            if (all(type(x) is int for x in (segment,a,b,fall)) and first<=a<b<fall and b<=last
                    and any(p.get('segment')==segment and p.get('team') in ('light','dark') for p in plans)):
                contact = dict(segment=segment, span=[a,b], status='inferred',
                               bilateral=support.get('both') is True)
                if fall<=last:
                    contact['landing'] = fall
                out['court_review']['rim_support'] = contact

    # Roles may already cover the reconstructed intervals. Distinguish a
    # predicted pose between observations from a match at the edge of a take.
    cast = {row['actor'] for row in report['actors']}
    pairs = []
    for row in (shot.get('stage_roles') or {}).get('actors') or ():
        contact = (row.get('evidence') or {}).get('interaction')
        if row.get('role') == 'principal' and isinstance(contact, dict):
            pair = [str(row['actor']), str(contact.get('peer'))]
            if len(set(pair)) == 2 and set(pair) <= cast and pair not in pairs:
                pairs.append(pair)
    if pairs:
        out['interaction_pairs'] = bounded(pairs, 4)
    recovered = []
    for actor in shot.get('actors') or ():
        rec = actor.get('interaction_recovery') if isinstance(actor, dict) else None
        if not isinstance(rec, dict):
            continue
        who, peer = str(actor.get('id')), str(rec.get('partner'))
        if who == peer or who not in cast or peer not in cast:
            continue
        gap = rec.get('gap')
        # Local zero-based half-open gaps, but global one-based review frames.
        if (isinstance(gap, (list, tuple)) and len(gap)==2 and all(type(t) is int for t in gap)
                and 0 <= gap[0] < gap[1] <= last-first+1):
            recovered.append(dict(actor=who, partner=peer, method='gap', span=[first+gap[0], first+gap[1]-1]))
        ticks = frames(rec.get('edge_flow'), 0, last-first)
        for lo, hi in _merge((t, t) for t in ticks):
            recovered.append(dict(actor=who, partner=peer, method='edge_flow', span=[first+lo, first+hi]))
    if recovered:
        out['inferred_presence'] = bounded(sorted(recovered, key=lambda r:r['span']), 6)

    # In a moving crowd, show short tracks that alone cover part of a shot.
    # Ignore a passing extra if longer tracks already cover the entire interval.
    start, end = shot.get('start_seconds'), shot.get('end_seconds')
    if len(cast)>=3 and all(type(t) in (float, int) for t in (start,end)) and end-start>1.:
        half_second = .5*(last-first+1)/(end-start)
        spans = [(r['actor'], a, b) for r in report['actors'] for a,b in r['spans']]
        sustained = _merge((a,b) for _,a,b in spans if b-a+1 > half_second)
        windows = _gaps(sustained, first, last)
        short = [dict(actor=who, span=[a,b]) for who,a,b in spans
                 if b-a+1 <= half_second and any(lo<=b and hi>=a for lo,hi in windows)]
        if short:
            out['short_tracks'] = bounded(sorted(short, key=lambda r:r['span']), 6)

    grips = []
    for row in shot.get('held_props') or ():
        evidence = row.get('evidence')
        lo, hi = row.get('first'), row.get('last')
        hands = row.get('hands')
        if (row.get('kind') != 'shaft' or row.get('status') != 'accepted'
                or row.get('ownership') == 'unresolved' or not isinstance(evidence, dict)
                or evidence.get('method') != 'near_face_two_hand_contour'
                or type(lo) is not int or type(hi) is not int or not first<=lo<=hi<=last
                or hands not in (['left','right'], ['right','left'])):
            continue
        grip = dict(actor=str(row['actor']), span=[lo,hi], near_to_far=list(hands))
        for key in ('observed','tracked','cropped'):
            ticks = frames(evidence.get(key), lo, hi)
            grip[key] = bounded(_merge((t,t) for t in ticks), 4)
        grips.append(grip)
    if grips:
        out['shaft_grips'] = bounded(grips, 4)
    return out


def source_review(shot, prop=None):
    """Metadata leads only, never a claim that an actor is missing or an edit is correct.

    Persist no source paths, generated captions or scores. Repeated exposures and
    comparison/holdout selection remain the responsibility of the existing planner.
    """
    span = [shot['first'] + 1, shot['end']]
    hint = dict(scope='source_metadata', span=span, visual_review='pending')
    try:
        if not (shot.get('stage_roles') or prop or shot.get('actors') or shot.get('continuous_spikes')
                or shot.get('vertical_view') or shot.get('suspended_crop')):
            return dict(hint, missing_evidence=['stage_roles.actors', 'prop_review'])
        r = _shot(shot, prop or {})
        hint.update(_review_windows(shot, r))
        gaps = [dict(actor=a['actor'], gaps=a['gaps'][:4], roles=list(a['roles'])[:4])
                for a in r['actors'] if a['gaps'] or len(a['roles']) > 1]
        leads = [dict(actor=x['actor'], compare_to=x['compare_to'], span=x['overlap'])
                 for x in r['larger_background']]
        gaps.sort(key=lambda x: not any(role in ('principal','partner') for role in x['roles']))
        # A schematic with a nominal role is still not evidence of a recovered performance.
        unknowns = list(dict.fromkeys(r['schematic'] + [x['actor'] for x in r['uncertain']]))
        rejected = bool(r['props']['rejected'] or r['props']['candidates_to_recheck'])
        return dict(hint, missing_evidence=list(dict.fromkeys(r['missing_evidence']))[:6],
                    no_reliable_track=r['no_reliable_track'][:6],
                    provisional_actors=unknowns[:6], actor_interruptions_or_role_changes=gaps[:6],
                    larger_background=leads[:4], recheck_rejected_prop=rejected,
                    partial=(hint.get('partial', False) or len(gaps)>6 or len(unknowns)>6 or len(leads)>4
                             or len(r['no_reliable_track'])>6 or any(len(a['gaps'])>4 for a in r['actors'])))
    except (ValueError, TypeError, AttributeError, IndexError, KeyError, OverflowError):
        # Older projects can lack individual observations. Keep playback and generation usable.
        return dict(hint, missing_evidence=['unreadable_metadata'])
