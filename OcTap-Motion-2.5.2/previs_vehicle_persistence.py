"""Keep automatic road vehicles coherent within one shot, after mask association."""

import numpy as np


def _iou(a, b):
    a, b = np.asarray(a), np.asarray(b)
    area = np.maximum(0., np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])).prod()
    return area / max(1., (a[2:] - a[:2]).prod() + (b[2:] - b[:2]).prod() - area)


def _same_path(rows, other):
    # Require repeated shared exposures. Cars passing through each other's
    # silhouettes for an instant do not establish a duplicate.
    scores = [_iou(r['box'], other[r['frame']]) for r in rows if r['frame'] in other]
    return len(scores) >= max(3, .75 * len(rows)) and np.percentile(scores, 20) >= .8


def _ranges(rows):
    ranges = []
    for row in rows:
        frame = row['frame']
        if ranges and frame == ranges[-1][1]:
            ranges[-1][1] += 1
        else:
            ranges.append([frame, frame + 1])
    return ranges


def _remove_mask_spill(track, others):
    """A sparse mask track can borrow the *next* car behind a passing occluder."""
    rows = track['samples']
    runs = _ranges(rows)
    if len(runs) < 2 or not track.get('exterior_views'):
        return []
    # Only trim an added end which duplicates another tracker, never discard
    # an original measured flow or a user's specified region.
    trimmed = []
    for start, stop in (runs[0], runs[-1]):
        segment = [r for r in rows if start <= r['frame'] < stop]
        if (not any(r.get('source') == 'between_vehicle_masks' for r in segment)
                or any(r.get('residual_delta') is not None or r.get('source') == 'flow' for r in segment)):
            continue
        if any(_same_path(segment, boxes) for key, boxes in others.items() if key != track['id']):
            trimmed.append([start, stop])
    if not trimmed or len(trimmed) == len(runs):
        return []
    for key in ('samples', 'exterior_views'):
        track[key] = [r for r in track[key] if not any(a <= r['frame'] < b for a, b in trimmed)]
    return trimmed


def _velocity(rows):
    # Walk from the endpoint inwards, stopping before any unrelated gap.
    end = rows[0]
    start = end
    for row in rows[1:5]:
        if abs(start['frame'] - row['frame']) != 1:
            break
        start = row
    dt = end['frame'] - start['frame']
    if not dt:
        return np.zeros(2)
    delta = np.subtract(end['box'], start['box'])
    return (delta[:2] + delta[2:]) / (2 * dt)


def _compatible(left, right, fps, size, *, split=False):
    a, b = left[-1], right[0]
    dt = b['frame'] - a['frame']
    if not 1 <= dt <= 1 + round((.32 if split else .48) * fps):
        return False
    x, y = np.asarray(a['box']), np.asarray(b['box'])
    wa, wb = x[2:] - x[:2], y[2:] - y[:2]
    span = np.maximum(wa, wb)
    if min(np.minimum(wa, wb) / span) < (.77 if split else .61):
        return False
    # Outside the frame a different vehicle may enter from the very same edge.
    if min(*x[:2], *y[:2], *(size - x[2:]), *(size - y[2:])) <= 1.:
        return False
    delta = (y[:2] + y[2:] - x[:2] - x[2:]) * .5
    overlap = _iou(x, y)
    if overlap >= (.77 if split else .47):
        return True
    # For a fast subject both endpoint velocities must predict the displacement.
    before, after = _velocity(left[-5:][::-1]), _velocity(right[:5])
    return all(np.dot(v, delta) > 0 and np.linalg.norm((v * dt - delta) / span) < (.24 if split else .42)
               for v in (before, after))


def _join_fragments(motors, fps, size):
    # Only a unique continuation in both directions. Keep different label,
    # ambiguous, crossing, and explicitly profiled vehicles independent.
    candidates = []
    for a in motors:
        for b in motors:
            if (a is b or a['label'] != b['label'] or a.get('vehicle_view') or b.get('vehicle_view')
                    or not _compatible(a['samples'], b['samples'], fps, size, split=True)):
                continue
            av, bv = a.get('exterior_views'), b.get('exterior_views')
            pa = av[-1].get('appearance', {}).get('body_paint') if av else None
            pb = bv[0].get('appearance', {}).get('body_paint') if bv else None
            if pa is not None and pb is not None and max(abs(np.subtract(pa, pb))) > .15:
                continue
            candidates.append((a, b))
    removed = {}
    for a, b in sorted(candidates, key=lambda pair: pair[0]['samples'][0]['frame'], reverse=True):
        if sum(x is a or y is b for x, y in candidates) > 1:
            continue
        a['samples'].extend(b['samples'])
        if b.get('exterior_views'):
            a.setdefault('exterior_views', []).extend(b['exterior_views'])
        removed[b['id']] = a['id']
    return removed


def _fill(track, fps, size):
    samples = track['samples']
    result = []
    for i, row in enumerate(samples):
        if i and row['frame'] > samples[i - 1]['frame'] + 1 and _compatible(
                samples[max(0, i - 5):i], samples[i:i + 5], fps, size):
            prev = samples[i - 1]
            delta = np.subtract(row['box'], prev['box']) / (row['frame'] - prev['frame'])
            for frame in range(prev['frame'] + 1, row['frame']):
                box = prev['box'] + delta * (frame - prev['frame'])
                result.append(dict(frame=frame, box=box.round(3).tolist(), source='vehicle_gap',
                                   confidence=0., residual_delta=None, background_delta=None, rotation_delta_deg=None))
        result.append(row)
    track['samples'] = result
    track['visible_ranges'] = _ranges(result)
    return len(result) - len(samples)


def _parked_background(track, size, fps):
    """Reject false motion from brief camera compensation failures on tiny cars."""
    if (track.get('vehicle_view') or track['label'] not in ('car', 'suv', 'van', 'motor vehicle')
            or len(track['visible_ranges']) != 1):
        return False
    samples = track['samples']
    if (len(samples) < max(8, fps) or sum(s.get('source') == 'detector' for s in samples) < 5):
        return False
    boxes = np.asarray([s['box'] for s in samples])
    spans = boxes[:, 2:] - boxes[:, :2]
    low, typical, high = np.percentile(spans, [10, 50, 90], axis=0)
    if (max(high / size) > .12 or high[1] > 1.48 * low[1]
            or np.any(boxes[:, :2] < .015 * size) or np.any(boxes[:, 2:] > .985 * size)):
        return False
    measured = [r for r in samples if r.get('residual_delta') is not None and r.get('background_delta') is not None]
    if len(measured) < max(8, .4 * len(samples)):
        return False
    residual = np.asarray([r['residual_delta'] for r in measured])
    camera = np.asarray([r['background_delta'] for r in measured])
    net = np.linalg.norm(residual.sum(axis=0))
    travel = np.linalg.norm(residual, axis=1).sum()
    # Clip isolated compensation errors before averaging. An alternating
    # sub-pixel wobble should cancel even with an odd number of exposures.
    bounds = np.percentile(residual, [15, 85], axis=0)
    drift = np.linalg.norm(np.clip(residual, *bounds).mean(axis=0))
    # Coherent travel, even in a locked-on camera, vetoes a parked placement.
    # Stationary camera data alone cannot excuse a moving detection either.
    return bool(np.linalg.norm(camera, axis=1).sum() > .35 * typical[0]
                and net <= .70 * typical[0] and net <= .65 * travel
                and drift * fps < .27 * typical[0])


def stabilize_vehicles(shot, fps, size):
    """Reconcile shot-local masks and measurements. Keep detector evidence distinct from visibility."""
    count = shot['end'] - shot['first']
    size = np.asarray(size, dtype=float)
    tracks = []
    for t in shot.get('object_tracks', ()):
        rows = t.get('samples', ())
        if (t.get('category') != 'vehicle' or len(rows) < 3
                or any(r.get('source') == 'region' or not 0 <= r['frame'] < count for r in rows)):
            continue
        boxes = np.asarray([row['box'] for row in rows])
        if (np.isfinite(boxes).all() and (boxes[:, 2:] > boxes[:, :2]).all()
                and all(a['frame'] < b['frame'] for a, b in zip(rows, rows[1:]))):
            tracks.append(t)
    if not tracks:
        return {}
    report = dict(filled_frames=0, joined=[], duplicate_tracks=[], trimmed=[], parked=[])
    footprints = {t['id']: {r['frame']: r['box'] for r in t['samples']} for t in tracks}
    motors = []
    for t in sorted(tracks, key=lambda t: -len(t['samples'])):
        if t['motion'] != 'moving':
            continue
        trimmed = _remove_mask_spill(t, footprints)
        if trimmed:
            report['trimmed'].append(dict(track=t['id'], ranges=trimmed))
            footprints[t['id']] = {r['frame']: r['box'] for r in t['samples']}
        if any(_same_path(t['samples'], footprints[m['id']]) for m in motors):
            report['duplicate_tracks'].append(t['id'])
        else:
            motors.append(t)
    joined = _join_fragments(motors, fps, size)
    report['joined'] = [[key, value] for key, value in joined.items()]
    removed = set(joined) | set(report['duplicate_tracks'])
    if removed:
        shot['object_tracks'] = [t for t in shot['object_tracks'] if t['id'] not in removed]
    # A street of independently observed parked vehicles provides context.
    # Never expand a solo moving vehicle, a marked subject, or a real edge exit.
    street = sum(t['motion'] == 'static' for t in tracks) >= 2
    for t in tracks:
        if t['id'] in removed:
            continue
        report['filled_frames'] += _fill(t, fps, size)
        if street and t['motion'] == 'moving' and _parked_background(t, size, fps):
            t['parked_background'] = True
            report['parked'].append(t['id'])
    shot['vehicle_persistence'] = report
    return report
