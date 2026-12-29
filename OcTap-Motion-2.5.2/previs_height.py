
"""Estimate shot-relative scale for built-in white models from source evidence."""
from itertools import combinations
from pathlib import Path

import numpy as np

try:
    from .people_contact_groups import _heads, _overlap, _track_arrays
    from .storage import read_json
except ImportError:
    from people_contact_groups import _heads, _overlap, _track_arrays
    from storage import read_json


HEIGHT_SCALE = 'octap_previs_height_scale'
MIN_SCALE = .88
MAX_SCALE = 1.12
MIN_EXPOSURES = 8


def clamp(value):
    """Read values from old jobs and scene properties without changing legacy size."""
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        return 1.
    return max(MIN_SCALE, min(MAX_SCALE, value)) if np.isfinite(value) and value > 0. else 1.


def rig_scale(rig):
    return clamp(rig.get(HEIGHT_SCALE, 1.)) if not rig.get('octap_custom_character') else 1.


def _visible(points, width, height, confidence=.64):
    return (np.isfinite(points).all(axis=-1) & (points[..., 2] >= confidence)
            & (points[..., 0] >= 2.) & (points[..., 0] <= width-2.)
            & (points[..., 1] >= 2.) & (points[..., 1] <= height-2.))


def _measured_body(track, folder, count, width, height, rivals):
    path = track.get('pose_observations')
    if not path or track.get('role_type'):
        return None
    path = Path(path)
    try:
        with np.load(path if path.is_absolute() else folder/path, allow_pickle=False) as cache:
            points = np.asarray(cache['keypoints'], dtype=float)
            rebuilt = np.asarray(cache['masked_frames'], dtype=int) if 'masked_frames' in cache else np.empty(0, int)
    except (OSError, KeyError, TypeError, ValueError):
        return None
    if points.shape != (count, 17, 3):
        return None
    boxes, observed = _track_arrays(track, count)
    if len(observed) != count:
        return None
    observed = np.asarray(observed, dtype=bool).copy()
    declined = np.union1d(rebuilt, np.asarray(rivals, dtype=int))
    observed[declined[(declined >= 0) & (declined < count)]] = False
    observed &= np.isfinite(boxes).all(axis=1)
    return boxes, points, observed


def _measure_sizes(boxes, points, observed, width, height):
    seen = _visible(points, width, height)
    xy = points[..., :2]
    shoulders = xy[:, 5:7].mean(1)
    hips = xy[:, 11:13].mean(1)
    body_height = boxes[:, 3] - boxes[:, 1]
    crown_to_shoulders = shoulders[:, 1] - boxes[:, 1]
    torso = hips - shoulders
    torso_upright = (torso[:, 1] > np.maximum(7., .12*body_height)) & (abs(torso[:, 0]) <= .28*torso[:, 1])
    crown_seen = ((boxes[:, 1] >= 3.) & (crown_to_shoulders >= 8.)
                  & (crown_to_shoulders <= .45*body_height) & _visible(points[:, :5], width, height, .50).any(1))
    anchor_seen = observed & crown_seen & seen[:, 5:7].all(1)
    thigh = xy[:, 13:15]-xy[:, 11:13]
    shin = xy[:, 15:17]-xy[:, 13:15]
    lengths = np.linalg.norm(thigh, axis=2)*np.linalg.norm(shin, axis=2)
    extended = (seen[:, 11:13] & seen[:, 13:15] & seen[:, 15:17]
                & (thigh[..., 1] >= .13*body_height[:, None])
                & (shin[..., 1] >= .13*body_height[:, None])
                & ((thigh*shin).sum(2) >= np.cos(np.deg2rad(22.))*lengths))
    late_ankle = xy[:, 15:17, 1].max(1)
    visible_sole = ((boxes[:, 3] <= height-3.) & seen[:, 15:17].all(1)
                    & ((boxes[:, 3]-late_ankle) >= -.02*body_height)
                    & ((boxes[:, 3]-late_ankle) <= .11*body_height))
    full = anchor_seen & visible_sole & seen[:, 11:13].all(1) & torso_upright & extended.any(1)
    # Use the vertical face scale so yaw does not collapse a width denominator.
    eyes = xy[:, 1:3, 1].mean(1)
    nose = xy[:, 0, 1]
    face_height = nose-boxes[:, 1]
    partial = (anchor_seen & ~visible_sole & seen[:, :3].all(1)
               & (~seen[:, 11:13].all(1) | torso_upright)
               & (abs(xy[:, 1, 1]-xy[:, 2, 1]) <= .20*crown_to_shoulders)
               & (nose-eyes >= 2.) & (face_height >= .25*crown_to_shoulders)
               & (face_height <= .92*crown_to_shoulders))
    shoe_seen = seen[:, 13:15] & seen[:, 15:17] & (shin[..., 1] >= .09*body_height[:, None])
    supported = np.where(shoe_seen & observed[:, None], xy[:, 15:17, 1], -np.inf)
    support_ankle = supported.max(1)
    support_x = xy[np.arange(len(xy)), 15+supported.argmax(1), 0]
    return {'full': np.where(full, body_height, np.nan),
            'partial': np.divide(crown_to_shoulders, face_height,
                                 out=np.full(len(boxes), np.nan), where=partial),
            'anchor': shoulders, 'feet': late_ankle, 'full_visible': full,
            'box': boxes, 'observed': observed, 'support_ankle': support_ankle, 'support_x': support_x,
            'depth_anchor': (shoulders+hips)*.5, 'depth_valid': anchor_seen & seen[:, 11:13].all(1)}


def _depth_for_tracks(folder, decoded, tracks, width, height, fps):
    """Sample both people on the same decoded depth image, avoiding extrapolation."""
    try:
        with np.load(folder/'da3-raw.npz', allow_pickle=False) as cache:
            frames = np.asarray(cache['indices'], dtype=int)
            depth = np.asarray(cache['depth'], dtype=np.float32)
            confidence = np.asarray(cache['depth_conf'], dtype=np.float32) if 'depth_conf' in cache else None
    except (OSError, KeyError, TypeError, ValueError):
        return {}
    if (depth.ndim != 3 or frames.shape != (len(depth),) or
            len(frames) < 2 or np.any(np.diff(frames) <= 0)):
        return {}
    if confidence is not None and confidence.shape != depth.shape:
        confidence = None
    h, w = depth.shape[1:]
    maximum_gap = max(1, round(.8*fps))
    indexes = np.searchsorted(decoded, frames)
    indexes = np.minimum(indexes, len(decoded)-1)
    previous = np.maximum(0, indexes-1)
    indexes = np.where(abs(decoded[previous]-frames) < abs(decoded[indexes]-frames), previous, indexes)
    output = {}
    for identity, t in tracks.items():
        values = np.full(len(frames), np.nan)
        for d, i in enumerate(indexes):
            if abs(decoded[i]-frames[d]) > 1 or not t['depth_valid'][i]:
                continue
            xy = t['depth_anchor'][i]*[w/width, h/height]
            x, y = np.rint(xy).astype(int)
            if not (2 <= x < w-2 and 2 <= y < h-2):
                continue
            tile = depth[d, y-2:y+3, x-2:x+3]
            ok = np.isfinite(tile) & (tile > 0.)
            if confidence is not None:
                certainty = confidence[d, y-2:y+3, x-2:x+3]
                ok &= np.isfinite(certainty) & (certainty >= .45)
            if np.count_nonzero(ok) >= 13:
                sample = tile[ok]
                if sample.max() / sample.min() < 1.15:
                    values[d] = np.median(sample)
        # Measure and interpolate only between existing adjacent depth samples.
        depth_at_frames = np.full(len(decoded), np.nan)
        for i in range(len(frames)-1):
            if frames[i+1]-frames[i] <= maximum_gap and np.isfinite(values[i:i+2]).all():
                mask = (decoded >= frames[i]) & (decoded <= frames[i+1])
                depth_at_frames[mask] = np.interp(decoded[mask], frames[i:i+2], values[i:i+2])
        output[identity] = depth_at_frames
    return output


def _same_plane(a, b, da, db, width):
    close = (abs(a['anchor'][:, 0]-b['anchor'][:, 0]) <=
             np.maximum(.04*width, .75*np.minimum(a['box'][:, 3]-a['box'][:, 1],
                                                 b['box'][:, 3]-b['box'][:, 1])))
    left_edge = np.maximum(a['box'][:, 0], b['box'][:, 0])
    right_edge = np.minimum(a['box'][:, 2], b['box'][:, 2])
    minimum_width = np.minimum(a['box'][:, 2]-a['box'][:, 0], b['box'][:, 2]-b['box'][:, 0])
    separated = (right_edge-left_edge) <= .45*minimum_width
    depth_known = np.isfinite(da) & np.isfinite(db)
    depth_close = (np.maximum(da, db) <= 1.12*np.minimum(da, db))
    same_feet = (a['full_visible'] & b['full_visible']
                 & (abs(a['feet']-b['feet']) <= .08*np.minimum(a['full'], b['full'])))
    return close & separated & np.where(depth_known, depth_close, same_feet)


def _pair_measure(a, b, da, db, decoded, width, needed, precontact):
    comparable = _same_plane(a, b, da, db, width) & precontact
    counts = {}
    for name in ('full', 'partial'):
        samples = comparable & np.isfinite(a[name]) & np.isfinite(b[name])
        ids = np.flatnonzero(samples)
        _, unique = np.unique(decoded[ids], return_index=True)
        ids = ids[unique]
        counts[name] = len(ids)
        if len(ids) < needed:
            continue
        ratio = a[name][ids]/b[name][ids]
        depth_corrected = 0
        if name == 'full':
            paired_depth = np.isfinite(da[ids]) & np.isfinite(db[ids]) & (db[ids] > 0.)
            ratio[paired_depth] *= da[ids[paired_depth]] / db[ids[paired_depth]]
            depth_corrected = int(paired_depth.sum())
        spread = float(ratio.max()/ratio.min()-1.)
        return dict(mode=name, source_exposures=decoded[ids].tolist(), sample_count=len(ids),
                    ratio=float(np.median(ratio)), span=spread, accepted=spread <= .06,
                    depth_corrected_samples=depth_corrected)
    return dict(mode='unmeasured', sample_count=max(counts.values(), default=0),
                eligible_exposures_by_method=counts, minimum_exposures=needed, accepted=False)


def _contact_ranges(manifest, left, right):
    pair = {left, right}
    for group in manifest.get('contact_groups', ()):
        if not pair.issubset(set(map(str, group.get('members', ())))):
            continue
        edges = group.get('edges', ())
        if edges:
            yield from (r for edge in edges if set(map(str, edge.get('members', ()))) == pair
                        for r in edge.get('ranges', ()))
        else:
            yield from group.get('contact_ranges', ()) or ([group['hold_range']] if group.get('hold_range') else [])


def _cutoff(manifest, left, right, count):
    first = min((int(r[0]) for r in _contact_ranges(manifest, left, right)), default=count)
    return np.arange(count) < max(0, first)


def _contact_union(a, b, heads_a, heads_b, da, db, decoded, actual, window, width, height, fps):
    """Measure two distinct crowns against the observed bottom of a settled pair."""
    boxes_a, boxes_b = a['box'], b['box']
    # A relinked hidden body may have an extrapolated box. Only a detected
    # outline can contribute the bottom of the shared silhouette.
    observed_bottoms = np.column_stack((np.where(a['observed'], boxes_a[:, 3], np.nan),
                                         np.where(b['observed'], boxes_b[:, 3], np.nan)))
    bottom = np.fmax(observed_bottoms[:, 0], observed_bottoms[:, 1])
    crown_a, crown_b = heads_a[:, 1]-heads_a[:, 2], heads_b[:, 1]-heads_b[:, 2]
    size_a, size_b = bottom-crown_a, bottom-crown_b
    minimum = np.minimum(size_a, size_b)
    distinct = np.linalg.norm(heads_a[:, :2]-heads_b[:, :2], axis=1) >= .65*(heads_a[:, 2]+heads_b[:, 2])
    crowns = distinct.copy()
    shoes = []
    for actor, head, crown, size in ((a, heads_a, crown_a, size_a), (b, heads_b, crown_b, size_b)):
        box = actor['box']
        ankle_to_bottom = bottom-actor['support_ankle']
        crowns &= (np.isfinite(head).all(1) & (crown >= 3.) & (size >= 45.)
                   & (head[:, 2] >= np.maximum(3., .032*size)) & (head[:, 2] <= .15*size)
                   & (head[:, 0]-head[:, 2] >= 2.) & (head[:, 0]+head[:, 2] <= width-2.)
                   & (head[:, 0] >= box[:, 0]-head[:, 2]) & (head[:, 0] <= box[:, 2]+head[:, 2])
                   & (crown >= box[:, 1]-head[:, 2]) & (crown <= box[:, 1]+.14*size))
        shoes.append((ankle_to_bottom >= -.012*size) & (ankle_to_bottom <= .12*size))

    # Pairs on different depth/ground levels cannot share one projected sole.
    known_depth = np.isfinite(da) & np.isfinite(db) & (da > 0.) & (db > 0.)
    depth_compatible = np.maximum(da, db) <= 1.08*np.minimum(da, db)
    both = shoes[0] & shoes[1]
    ankle_a = np.where(both, a['support_ankle'], 0.)
    ankle_b = np.where(both, b['support_ankle'], 0.)
    shoe_gap = abs(ankle_a-ankle_b)
    gap_limit = np.maximum(2., np.where(known_depth, .05, .027)*minimum)
    sole_level = abs(observed_bottoms[:, 0]-observed_bottoms[:, 1])
    level_limit = np.maximum(3., np.where(known_depth, .055, .034)*minimum)
    held = window & actual & (_overlap(boxes_a, boxes_b) >= .32)
    above_crop = bottom <= height-np.maximum(4., .012*minimum)
    visible = held & crowns & above_crop
    independent_shoes = np.hypot(a['support_x']-b['support_x'], shoe_gap) >= np.maximum(3., .017*minimum)
    confirmed = (visible & both & independent_shoes & (shoe_gap <= gap_limit)
                 & (sole_level <= level_limit) & (~known_depth | depth_compatible))

    # One hidden shoe can use the group's visible sole only next to an
    # independently corroborated common support. Apparent box alignment
    # alone cannot establish a support plane or admit a distant partner.
    support_exposures = np.unique(decoded[confirmed])
    nearby = np.zeros(len(decoded), dtype=bool)
    radius = max(1, round(.30*fps))
    if len(support_exposures) >= 3:
        for sample in support_exposures:
            if np.count_nonzero(abs(support_exposures-sample) <= radius) >= 3:
                nearby |= abs(decoded-sample) <= radius
    assisted = visible & (shoes[0] ^ shoes[1]) & nearby & known_depth & depth_compatible
    eligible = confirmed | assisted
    counters = dict(overlapping=int(np.unique(decoded[held]).size),
                    distinct_crowns=int(np.unique(decoded[held & crowns]).size),
                    shared_outline=int(np.unique(decoded[visible]).size),
                    paired_sole_exposures=support_exposures.tolist(),
                    single_sole_exposures=np.unique(decoded[assisted]).tolist())
    indices = np.flatnonzero(eligible)
    _, unique = np.unique(decoded[indices], return_index=True)
    indices = indices[unique]
    comparable = known_depth[indices]
    ratios = size_a[indices]/size_b[indices]
    ratios[comparable] *= da[indices[comparable]]/db[indices[comparable]]
    samples = [dict(exposure=int(decoded[i]), heads_px=[float(crown_a[i]), float(crown_b[i])],
                    shared_bottom_px=float(bottom[i]), support='shared' if both[i] else 'one_visible',
                    ankle_gap_px=float(shoe_gap[i]) if both[i] else None,
                    depth_ratio=float(da[i]/db[i]) if known_depth[i] else None, ratio=float(r))
               for i, r in zip(indices, ratios)]
    report = dict(mode='contact_union', accepted=False, sample_count=len(indices),
                  source_exposures=decoded[indices].tolist(), minimum_exposures=MIN_EXPOSURES, samples=samples,
                  witnesses=counters, depth_corrected_samples=int(comparable.sum()))
    if len(indices) >= MIN_EXPOSURES:
        ratio = float(np.median(ratios))
        spread = float(ratios.max()/ratios.min()-1.)
        report.update(ratio=ratio, span=spread, accepted=spread <= .06)
    return report


def _normalized_ratios(identities, pairs, rejected):
    scales = {name: 1. for name in identities}
    supported = set()
    remaining = [p for p in pairs if not (set(p['tracks']) & rejected)]
    while remaining:
        connected = set(remaining[0]['tracks'])
        before = -1
        while before != len(connected):
            before = len(connected)
            connected.update(n for p in remaining if connected.intersection(p['tracks']) for n in p['tracks'])
        group = [p for p in remaining if connected.intersection(p['tracks'])]
        remaining = [p for p in remaining if not connected.intersection(p['tracks'])]
        names = sorted(connected)
        A = np.zeros((len(group), len(names)))
        for i, row in enumerate(group):
            a, b = row['tracks']
            A[i, names.index(a)], A[i, names.index(b)] = 1., -1.
        ratio = np.exp(np.linalg.lstsq(A, np.log([r['ratio'] for r in group]), rcond=None)[0])
        ratio /= np.median(ratio)
        scales.update({n: clamp(v) for n,v in zip(names, ratio)})
        supported.update(names)
    return scales, supported


def estimate_cast(source, folders, cast, *, enabled=True, baseline=None, excluded=()):
    """Return per-shot tracker scales and a serializable measurement trace."""
    identifiers = {(str(shot), str(track)): str(actor) for (shot, track), actor in cast.items()}
    excluded = set(map(str, excluded))
    fps = float(source['fps'])
    scales, records, accepted_by_identity = {}, {}, {}
    retained = {}
    if enabled and baseline:
        for shot in baseline.get('shots', ()):
            if len({str(a['id']) for a in shot.get('actors', ())}) > 1:
                for actor in shot['actors']:
                    if 'height_scale' in actor:
                        retained[str(actor['id'])] = clamp(actor['height_scale'])
        for shot in baseline.get('shots', ()):
            for actor in shot.get('actors', ()):
                retained.setdefault(str(actor['id']), 1.)
    for shot in source['shots']:
        ident = str(shot['id'])
        mapping = {track: actor for (s, track), actor in identifiers.items() if s == ident}
        scales[ident] = dict.fromkeys(mapping, 1.)
        records[ident] = dict(pairs=[], supported_tracks=[])
        if (not enabled or len(set(mapping.values())) < 2 or ident not in folders):
            continue
        directory = Path(folders[ident])
        manifest = read_json(directory/'people.json', {}) or {}
        count = int(manifest.get('frames', 0))
        rate = float(manifest.get('fps', 0))
        if not count or not rate:
            continue
        width, height = float(manifest.get('width', source['width'])), float(manifest.get('height', source['height']))
        start = int(shot['first'])
        size = int(shot['end'])-start
        decoded = np.asarray(manifest.get('decoded_source_frames', ()), dtype=int)
        exact_clock = decoded.shape == (count,) and not np.any(np.diff(decoded) < 0)
        if not exact_clock:
            decoded = np.floor(np.arange(count)*fps/rate+.5).astype(int)
        # A repeated source exposure can support a visible outline, but it
        # cannot add measurement duration or vote again for a ratio.
        actual = (decoded >= 0) & (decoded < size)
        repeated = set(map(int, shot.get('repeated_exposures', ())))
        if repeated:
            actual &= ~np.isin(decoded, list(repeated))
        source_pose = (read_json(directory/'people-identities.json', {}) or {}).get('source_pose') or {}
        rivals = source_pose.get('rival_joint_frames') or {}
        withheld = source_pose.get('rival_joint_withheld') or {}
        contact_members = {str(member) for group in manifest.get('contact_groups', ()) for member in group['members']}
        evidence, contact_evidence, tracks = {}, {}, {}
        for track in manifest.get('tracks', ()):
            name = str(track.get('id'))
            if name not in mapping or mapping[name] in excluded:
                continue
            item = _measured_body(track, directory, count, width, height, rivals.get(name, ()))
            if item is not None:
                boxes, points, seen = item
                evidence[name] = _measure_sizes(boxes, points, seen & actual, width, height)
                tracks[name] = track
                if name in contact_members:
                    # In a cohort the legitimate bodies project inside each
                    # other's detection boxes. Use detector-backed poses that
                    # the source worker retained, and corroborate the shoes
                    # against distinct heads and each other in the group fit.
                    _, _, contact_seen = _measured_body(track, directory, count, width, height, withheld.get(name, ()))
                    contact_evidence[name] = _measure_sizes(boxes, points, contact_seen & actual, width, height)
        depth = _depth_for_tracks(directory, decoded, evidence, width, height, fps) if len(evidence) > 1 else {}
        contact_depth = (_depth_for_tracks(directory, decoded, contact_evidence, width, height, fps)
                         if len(contact_evidence) > 1 else {})
        unknown = np.full(count, np.nan)
        selected, rejected = [], set()
        needed = MIN_EXPOSURES
        for left, right in combinations(sorted(evidence), 2):
            if mapping[left] == mapping[right]:
                continue
            a, b = evidence[left], evidence[right]
            da, db = depth.get(left, unknown), depth.get(right, unknown)
            info = _pair_measure(a, b, da, db, decoded, width, needed, _cutoff(manifest, left, right, count))
            if info['mode'] == 'unmeasured':
                first = min(_contact_ranges(manifest, left, right), default=None)
                if first and not exact_clock:
                    info['contact_union'] = dict(accepted=False, reason='missing_verified_source_clock')
                elif first:
                    ticks = np.arange(count)
                    early = (ticks >= first[0]) & (ticks < min(first[1], first[0]+round(2.25*rate)))
                    union = _contact_union(contact_evidence[left], contact_evidence[right],
                                           _heads(tracks[left], count), _heads(tracks[right], count),
                                           contact_depth.get(left, unknown), contact_depth.get(right, unknown),
                                           decoded, actual, early, width, height, fps)
                    if union['sample_count'] >= needed:
                        info = dict(union, separated=info)
                    else:
                        info['contact_union'] = union
            info['tracks'] = [left, right]
            records[ident]['pairs'].append(info)
            if info['accepted']:
                selected.append(info)
            elif 'span' in info:
                rejected.update((left, right))
        local, supported = _normalized_ratios(mapping, selected, rejected)
        records[ident]['local_scale'] = local
        records[ident]['supported_tracks'] = sorted(supported)
        records[ident]['unstable_tracks'] = sorted(rejected)
        for track in supported:
            accepted_by_identity.setdefault(mapping[track], {}).setdefault(ident, []).append(local[track])
    global_scale = {actor: clamp(np.median([np.median(values) for values in registered.values()]))
                    for actor, registered in accepted_by_identity.items()}
    global_scale.update(retained)
    for shot, row in scales.items():
        actors = {t: identifiers[(shot, t)] for t in row}
        if enabled and len(set(actors.values())) > 1:
            unstable = set(records[shot].get('unstable_tracks', ()))
            for track, actor in actors.items():
                if actor not in excluded and track not in unstable:
                    row[track] = global_scale.get(actor, 1.)
        records[shot]['final_scale'] = row
    return scales, {'enabled': bool(enabled), 'by_identity': global_scale,
                    'prefilled_from_baseline': retained, 'shots': records}

