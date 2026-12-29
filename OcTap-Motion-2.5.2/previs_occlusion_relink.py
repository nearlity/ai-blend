"""Relink a broken pair only where independent observations identify both people."""
from itertools import permutations
import json
from pathlib import Path
import shutil
import tempfile
from zipfile import BadZipFile

import numpy as np


def _coverage(x, y):
    area = np.maximum(0, np.minimum(x[..., 2:], y[..., 2:]) -
                      np.maximum(x[..., :2], y[..., :2])).prod(-1)
    smaller = np.minimum((x[..., 2:] - x[..., :2]).prod(-1), (y[..., 2:] - y[..., :2]).prod(-1))
    return area / np.maximum(1, smaller)


def _candidate(bounds, names, fps):
    """An uninterrupted track outlives its partner and overlaps a new ID.

    That new ID must then overlap a restart at the other end of the same
    track. This is a proposal only. A real third entrant must fail the
    independent appearance checks at the two handoffs.
    """
    if len(set(names)) != 3 or not 4 <= len(names) <= 10:
        return None
    found = []
    for a, b, c in permutations(range(len(names)), 3):
        if len({names[a], names[b], names[c]}) != 3:
            continue
        begin = max(bounds[a][0], bounds[b][0])
        left, start, stop, right = bounds[b][1], bounds[c][0], bounds[a][1], bounds[c][1]
        if not (left - begin >= fps and .2 * fps <= start - left <= 4 * fps
                and stop - start >= fps and right - stop >= .5 * fps):
            continue
        for d, (first, end) in enumerate(bounds):
            if first != stop or names[d] != names[b] or end <= right:
                continue
            if any(i not in (a, b, c, d) and lo < end and hi > begin
                   for i, (lo, hi) in enumerate(bounds)):
                continue
            if end >= right + .5 * fps:
                found.append((a, b, c, d))
                continue
            # A short detector dropout can split the sole outgoing subject.
            # Only the very next isolated track may testify for that exit.
            following = sorted((lo, hi, i) for i, (lo, hi) in enumerate(bounds) if lo >= end)
            if not following:
                continue
            lo, hi, landing = following[0]
            if (names[landing] == names[d] and 0 < lo-end <= fps and hi-lo >= .5*fps
                    and all(start >= hi for start, _, _ in following[1:])):
                found.append((a, b, c, d, landing))
    return found[0] if len(found) == 1 else None


def _shirt(image, points):
    # Exclude darkness and clipped pixels before normalising the patch.
    if not np.isfinite(points).all() or points[5:7, 2].min() < .24:
        return
    shoulders = points[5:7, :2].mean(0)
    hips = points[11:13, :2].mean(0)
    length = np.linalg.norm(shoulders - hips)
    h, w = image.shape[:2]
    if not .04 * h < length < .97 * h:
        return
    x, y = np.rint(.72 * shoulders + .28 * hips).astype(int)
    if not (0 < x < w and 0 < y < h):
        return
    radius = max(6, int(.20 * length))
    pixels = image[max(0, y-radius):y+radius:2, max(0, x-radius):x+radius:2].reshape(-1, 3)
    peak = pixels.max(1)
    good = (peak >= 15) & (peak < 195)
    if good.sum() < max(12, .14 * len(peak)):
        return
    return np.median(pixels[good] / peak[good, None], axis=0)


def _colours(video, subjects, count, size, repeats, cancel):
    import cv2
    samples = np.full((len(subjects), count, 3), np.nan)
    cap = cv2.VideoCapture(str(video))
    try:
        for frame in range(count):
            if frame % 30 == 0:
                cancel()
            if not cap.grab():
                return
            if frame in repeats:
                continue
            ok, image = cap.retrieve()
            if not ok or image.shape[:2] != size[::-1]:
                return
            for i, subject in enumerate(subjects):
                pose = subject['body'][frame]
                if pose[5, 2] > 0:
                    colour = _shirt(image, pose)
                    if colour is not None:
                        samples[i, frame] = colour
    except cv2.error:
        return
    finally:
        cap.release()
    return samples


def _votes(samples, a, b, begin, left, clear, fps):
    # Learn both local colours only from the initial separated pair.
    references = []
    for slot in (a, b):
        bank = samples[slot, begin:left][clear]
        bank = bank[np.isfinite(bank).all(1)]
        if len(bank) < max(8, .6 * fps):
            return
        references.append(bank)
    base, other = [np.median(bank, axis=0) for bank in references]
    direction = other - base
    distance = np.linalg.norm(direction)
    if distance < .12 or any(np.median(np.linalg.norm(bank-ref, axis=1)) > .30 * distance
                              for bank, ref in zip(references, (base, other))):
        return
    delta = samples - base
    score = delta @ direction / distance**2
    orthogonal = np.linalg.norm(delta - score[..., None] * direction, axis=-1)
    score[(orthogonal > .65 * distance) | (score < -.65) | (score > 1.65)] = np.nan
    return score


def _affinity(query, bank):
    if not len(query) or not len(bank):
        return 0.
    return float(np.median((query @ bank.T).max(axis=1)))


def _match(query, own, rival):
    if min(len(query), len(own), len(rival)) < 3:
        return False
    positive = _affinity(query, own)
    return positive >= .67 and positive - _affinity(query, rival) > .04


def _plan(slots, bounds, boxes, samples, vectors, fps):
    a, b, c, d = slots[:4]
    witness = slots[-1]
    begin = max(bounds[a][0], bounds[b][0])
    left, start, stop, right = bounds[b][1], bounds[c][0], bounds[a][1], bounds[c][1]
    pad = max(3, round(.3 * fps))
    def overlap(i, j, first, end):
        return _coverage(boxes[i, first:end], boxes[j, first:end])

    if (overlap(a, b, left-pad, left).max() < .5 or overlap(a, c, start, start+pad).max() < .3
            or overlap(c, d, right-pad, right).max() < .5
            or _coverage(boxes[a, stop-1], boxes[d, stop]) < .65):
        return
    clean = overlap(a, b, begin, left) < .25
    votes = _votes(samples, a, b, begin, left, clean, fps)
    if votes is None:
        return
    ref_a, ref_b = [vectors(k, begin, left-pad) for k in (a, b)]
    alone = votes[a, left:start]
    valid = alone[np.isfinite(alone)]
    if (len(valid) < .4 * fps or np.mean(valid > .65) < .70
            or not _match(vectors(a, left, start), ref_b, ref_a)):
        return
    # A colour change during the lone interval is insufficient. Verify
    # opposite paired assignments on either side of a measured overlap.
    u, v = votes[[a, c], start:stop]
    swapped = np.flatnonzero((u > .65) & (v < .45)) + start
    back = np.flatnonzero((u < .45) & (v > .65)) + start
    minimum = max(4, round(.13 * fps))
    if (min(len(swapped), len(back)) < minimum or swapped[-1] >= back[0]
            or back[0] - swapped[-1] > .8 * fps or stop-back[-1] > pad):
        return
    lo, hi = int(swapped[-1]), int(back[0])
    if (overlap(a, c, lo, hi+1).max() < .60 or
            np.median(boxes[a, swapped, 0] - boxes[c, swapped, 0]) *
            np.median(boxes[a, back, 0] - boxes[c, back, 0]) >= 0):
        return
    # Use the first recovered observation of the old colour, not the
    # centre of the detection gap. No body is fabricated while hidden.
    restored = np.flatnonzero(votes[a, lo:hi+1] < .45)
    switch = lo + int(restored[0])
    reentry = vectors(d, stop, stop+pad+1)
    prior = vectors(a, switch, stop)
    peer = vectors(c, switch, stop)
    if not len(reentry) or not len(prior) or not len(peer):
        return
    affinity = _affinity(reentry, prior)
    if affinity < .78 or affinity - _affinity(reentry, peer) < .06:
        return
    # Require the same pair after the detector restart. A lone replacement
    # is allowed to resume its own ID only after the final close contact.
    x, y = votes[[d, c], stop:right]
    exit_votes = votes[d, right:bounds[d][1]]
    if witness != d and (not (exit_votes > .65).any() or (exit_votes < .45).any()):
        return
    first_seen = right if witness == d else bounds[witness][0]
    remaining = votes[witness, first_seen:bounds[witness][1]]
    if (((x < .45) & (y > .65)).sum() < minimum
            or (remaining > .65).sum() < .5 * fps
            or np.nanmedian(remaining) < .65):
        return
    # Sometimes the tracker reacquires the opposite bodies just before
    # one exits. Only an overlapping pair with repeated opposing votes
    # can move the boundary earlier than the actual exit.
    boundary = right
    close = overlap(c, d, right-pad, right) > .5
    returning = np.flatnonzero(close & (x[-pad:] > .75) & (y[-pad:] < .60))
    if (len(returning) >= 2 and np.any(y[-pad:][returning[0]:returning[-1]+1] < .45)
            and np.count_nonzero(close & (x[-pad:] < .45) & (y[-pad:] > .65)) == 0):
        boundary = int(right-pad+returning[0])
    edits = [(a, left, switch, b), (c, start, switch, a),
             (c, switch, boundary, b), (d, stop, boundary, a)]
    if boundary < right:
        edits.append((c, boundary, right, a))
    # A later return needs its own wide-margin appearance evidence, a
    # known co-visible rival and a consistent colour at the entry.
    corroborated = False
    for i, (first, end) in enumerate(bounds):
        if first < bounds[witness][1] or i in slots:
            continue
        others = [j for j, (l, r) in enumerate(bounds) if j != i and l < end and r > first]
        if len(others) != 1:
            continue
        j, = others
        entry = bounds[j][0]
        if not first + .5 * fps <= entry < end - fps:
            continue
        landing = vectors(witness, first_seen, bounds[witness][1])
        shade = votes[i, first:entry]
        if (np.isfinite(shade).sum() >= .6 * fps and np.nanpercentile(shade, 25) < .6
                and _match(vectors(i, first, entry), ref_a, ref_b)
                and _match(landing, vectors(j, entry, end), vectors(i, first, end))):
            edits.append((i, first, end, a))
            corroborated = True
    # A discontinuous exit needs both the observed handoff at contact
    # and a later independent match against the two reacquired people.
    if witness != d and (not corroborated or boundary == right):
        return
    return edits


def _flow(first, last, box):
    """Verify the last observed torso area persists into one missed exposure."""
    import cv2
    h, w = first.shape[:2]
    low, high = np.array(box[:2]), np.array(box[2:])
    span = high-low
    center = (low+high)/2
    if (np.any(span < .10 * np.array([w, h])) or np.any(center < .15 * np.array([w, h]))
            or np.any(center > .85 * np.array([w, h]))):
        return
    x, y = np.maximum(0, low + .20 * span).astype(int)
    r, b = np.minimum([w, h], high - .20 * span).astype(int)
    mask = np.zeros((h, w), np.uint8)
    mask[y:b, x:r] = 255
    a, z = [cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) for im in (first, last)]
    pts = cv2.goodFeaturesToTrack(a, 100, .015, max(3, min(span)*.035), mask=mask)
    if pts is None or len(pts) < 12:
        return
    target, good, err = cv2.calcOpticalFlowPyrLK(a, z, pts, None)
    if target is None:
        return
    reverse, back, _ = cv2.calcOpticalFlowPyrLK(z, a, target, None)
    if reverse is None:
        return
    good = ((good[:, 0] > 0) & (back[:, 0] > 0) & (err[:, 0] < 15)
            & (np.linalg.norm(reverse[:, 0] - pts[:, 0], axis=1) < 1.5))
    if good.sum() < max(10, .6 * len(pts)) or np.any(np.ptp(pts[good, 0], axis=0) < .30 * span):
        return
    motion = target[good, 0] - pts[good, 0]
    delta = np.median(motion, axis=0)
    if (np.linalg.norm(delta) > .06 * min(span)
            or np.median(np.linalg.norm(motion-delta, axis=1)) > .04 * min(span)):
        return
    return delta


def _tail(folder, manifest, bounds, actors, count):
    active = [i for i, (lo, hi) in enumerate(bounds) if lo <= count-4 and hi == count-1]
    if (len(active) != 1 or max(hi for lo, hi in bounds) != count-1
            or sum(hi >= count-3 for lo, hi in bounds) != 1):
        return
    i, = active
    tracks = [t for t in manifest['tracks'] if str(t['id']) in actors[i]['source_person_ids']]
    last = [r for t in tracks for r in t['runs'] if r['end'] == count-1
            and len(r['boxes']) >= 3 and all(r.get('observed', [False])[-3:])]
    if len(last) != 1:
        return
    boxes = np.asarray(last[0]['boxes'][-3:], float)
    if not np.isfinite(boxes).all() or _coverage(boxes[:-1], boxes[1:]).min() < .7:
        return
    import cv2
    cap = cv2.VideoCapture(str(folder/'input.mp4'))
    try:
        if not cap.set(cv2.CAP_PROP_POS_FRAMES, count-2):
            return
        ok, previous = cap.read()
        success, final = cap.read()
        if (not ok or not success or round(cap.get(cv2.CAP_PROP_POS_FRAMES)) != count
                or previous.shape != final.shape
                or final.shape[:2] != (manifest['height'], manifest['width'])):
            return
        delta = _flow(previous, final, boxes[-1])
        if delta is not None:
            return i, delta
    except cv2.error:
        return
    finally:
        cap.release()


def _regions(folder, actors, manifest, shot, bounds, fps, out, cancel):
    if __package__:
        from .previs_frame_continuity import _observations
    else:
        from previs_frame_continuity import _observations
    names = [str(a['id']) for a in actors]
    slots = _candidate(bounds, names, fps)
    if not slots or (len(slots) == 5 and not shot.get('camera')) or not (out/'appearance.json').is_file():
        return []
    count = shot['end']-shot['first']
    subjects = _observations(folder, actors, count, fps)
    if len(subjects) != len(actors):
        return []
    banks = json.loads((out/'appearance.json').read_bytes())
    def vectors(i, first, end):
        return np.asarray([r['vector'] for k in actors[i]['source_person_ids'] for r in banks.get(k, ())
                           if first <= r['frame'] < end], float)
    size = manifest['width'], manifest['height']
    samples = _colours(folder/'input.mp4', subjects, count, size,
                       set(shot.get('repeated_exposures', ())), cancel)
    if samples is None:
        return []
    edits = _plan(slots, bounds, np.stack([s['boxes'] for s in subjects]), samples, vectors, fps)
    if edits and any(names[i] != names[slots[2]] for i, _, _, _ in edits[4:]):
        return []
    return edits or []


def _routes(actors, bounds, edits):
    """Preserve every native frame exactly once, with no duplicate owner."""
    rows = []
    for i, (left, right) in enumerate(bounds):
        cuts = sorted((lo, hi, owner) for source, lo, hi, owner in edits if source == i)
        cursor = left
        for lo, hi, owner in cuts:
            if not cursor <= lo < hi <= right:
                return []
            if cursor < lo:
                rows.append((i, cursor, lo, i))
            rows.append((i, lo, hi, owner))
            cursor = hi
        if cursor < right:
            rows.append((i, cursor, right, i))
    for j, (_, lo, hi, owner) in enumerate(rows):
        if any(min(hi, end) > max(lo, first) and actors[owner]['id'] == actors[other]['id']
               for _, first, end, other in rows[:j]):
            return []
    return rows


def _bridge(first, last, fps, *, limit=None):
    """Suppress only an isolated jump between two observations of the same owner."""
    if __package__:
        from .previs_crossing_identity import _turn
    else:
        from previs_crossing_identity import _turn
    radius = min(round(.20 * fps), len(first['indices']), len(last['indices']))
    if limit is not None:
        radius = min(radius, limit)
    if radius < 4:
        return
    x = np.concatenate((first['root_positions'][-radius:], last['root_positions'][:radius]))
    step = np.linalg.norm(np.diff(x, axis=0), axis=1)
    usual = np.median(np.delete(step, radius-1))
    if not max(.12, 3. * usual) < step[radius-1] < 1.4:
        return
    if np.linalg.norm(x[-1]-x[0]) > (len(x)-1)*5./fps:
        return
    t = np.linspace(0., 1., len(x))
    # Keep a nearly linear speed through a fast throw. Ease into slower
    # handoffs only when the measured endpoints are close.
    ease = min(.8, 2. * usual / max(.1, np.linalg.norm(x[-1]-x[0])))
    u = t + ease * (t*t*(3.-2.*t) - t)
    patch = {'root_positions': x[0] + u[:, None]*(x[-1]-x[0])}
    for key in ('world_rotations', 'block_rotations'):
        if key not in first or key not in last:
            continue
        values = np.concatenate((first[key][-radius:], last[key][:radius]))
        relative = values[1:] @ values[:-1].swapaxes(-1, -2)
        angle = np.arccos(np.clip((np.trace(relative, axis1=-1, axis2=-2)-1)*.5, -1., 1.))
        usual = np.median(np.delete(angle, radius-1, axis=0), axis=0)
        abrupt = angle[radius-1] > np.maximum(np.deg2rad(25.), 3. * usual)
        if abrupt.any():
            values[:, abrupt] = _turn(values[0, abrupt], values[-1, abrupt], u)
            patch[key] = values
    return patch


def _separate(first, second):
    """Give an exchanging pair clearance without switching their depth tracks."""
    a, b = first[:, :2], second[:, :2]
    relative = a-b
    dist = np.linalg.norm(relative, axis=1)
    floor = min(.36, dist[0], dist[-1])
    if floor < .18 or dist.min() >= floor:
        return
    # Offset each trajectory along the normal to the relative motion.
    # Keep the observed side of the closest approach whenever resolvable.
    direction = relative[-1] - relative[0]
    normal = np.array([-direction[1], direction[0]]) / max(np.linalg.norm(direction), 1.e-8)
    signed = relative @ normal
    if np.mean(signed) < 0:
        signed, normal = -signed, -normal
    extra = np.sqrt(np.maximum(0., floor**2 - dist**2 + signed**2))-signed
    weight = np.sin(np.linspace(0., np.pi, len(a)))**2
    clearance = np.maximum(extra, np.max(extra)*weight)
    offset = .5 * np.maximum(0., clearance)[:, None] * normal
    a[1:-1] += offset[1:-1]
    b[1:-1] -= offset[1:-1]


def _joins(actors, routes, path, fps):
    by_edge = {}
    for i, (src, lo, hi, owner) in enumerate(routes):
        for j, (other, begin, end, target) in enumerate(routes):
            if (hi == begin and src != other and actors[i]['id'] == actors[j]['id']
                    and (src != owner or other != target)):
                by_edge.setdefault(hi, []).append((i, j))
    cache = {}
    def motion(k):
        if k not in cache:
            with np.load(actors[k]['data'], allow_pickle=False) as data:
                cache[k] = dict(data)
        return cache[k]

    # A fragment used at both ends must keep an untouched middle sample.
    starts = {j for links in by_edge.values() for i, j in links}
    stops = {i for links in by_edge.values() for i, j in links}
    shared = starts & stops
    changes = {}
    for edge, links in sorted(by_edge.items()):
        limit = min(((routes[k][2]-routes[k][1])//2 for link in links
                     for k in link if k in shared), default=None)
        plans = [_bridge(motion(i), motion(j), fps, limit=limit) for i, j in links]
        if any(q is None for q in plans) or len(links) > 2:
            continue
        if len(links) == 2:
            x, y = [q['root_positions'] for q in plans]
            if len(x) != len(y):
                continue
            _separate(x, y)
        for (i, j), plan in zip(links, plans):
            size = len(plan['root_positions'])//2
            for k, side, patch in [(i, slice(1-size, None), slice(1, size)),
                                   (j, slice(0, size-1), slice(size, -1))]:
                part = motion(k)
                for name, values in plan.items():
                    part[name][side] = values[patch]
                changes.setdefault(k, []).extend(part['indices'][side].tolist())
    for k, frames in changes.items():
        actor = actors[k]
        dest = path/f'part-{k}.npz'
        np.savez_compressed(dest, **cache[k])
        actor.setdefault('assignment_source', actor['data'])
        actor.update(data=str(dest), handoff_frames=frames,
                     continuity_inferred=sorted(set(frames).union(actor.get('continuity_inferred', ()))))



def _split(actors, bounds, routes, path, tail):
    result = []
    for number, (i, lo, hi, owner) in enumerate(routes):
        actor = dict(actors[i])
        if owner != i:
            actor.update(id=actors[owner]['id'], color_id=actors[owner]['color_id'])
        result.append(actor)
        extend = tail is not None and i == tail[0] and hi == bounds[i][1]
        if (lo, hi) == bounds[i] and not extend:
            continue
        with np.load(actor['data'], allow_pickle=False) as source:
            indices = source['indices']
            lookup = np.minimum(np.arange(lo, hi+int(extend)), hi-1) - bounds[i][0]
            motion = {}
            for key in source.files:
                values = source[key]
                if not values.ndim or len(values) != len(indices) or not np.isfinite(values).all():
                    raise ValueError('Incomplete motion')
                motion[key] = values[lookup]
        if extend:
            motion['indices'][-1] = hi
            actor['continuity_inferred'] = [hi]
            actor['presence'] = dict(visible_range=[lo, hi+1], tracked_tail=dict(
                source=actor['data'], previous_end=hi, flow_px=tail[1].tolist(), confirmed_frames=[hi]))
        dest = path/f'part-{number}.npz'
        np.savez_compressed(dest, **motion)
        actor.update(data=str(dest), assignment_source=actor['data'])
    return result


def apply(shot, actors, folder, fps, manifest, out, cancel):
    """Commit a complete measured assignment or leave all original files in use."""
    folder, out = Path(folder), Path(out)
    count = shot['end']-shot['first']
    if (not actors or len(actors) > 10 or shot.get('contact_groups') or shot.get('continuity_fragments')
            or shot.get('occlusion_relink') or shot.get('detail_kind') or shot.get('held_props')
            or manifest.get('cut_frames') or shot.get('cutaway_gaps') or not 0 < fps <= 120 or count < 4
            or not np.array_equal(manifest.get('decoded_source_frames', ()), np.arange(count))):
        return
    path = None
    try:
        job = json.loads((folder.parent/'job.json').read_bytes())
        if (job.get('preserve_existing_cast') or any(job.get('cast_signature', ()))
                or job.get('people_focus') != 'ALL' or job.get('motion_profile') != 'SIMPLIFIED'
                or job.get('block_model') != 'REFERENCE'):
            return
        bounds = []
        for actor in actors:
            if (actor.get('kind') not in ('BASE_1', 'BASE_2') or not actor.get('source_person_ids')
                    or actor.get('color_id') != actor['id'] or not str(actor['id']).isdecimal()
                    or any(actor.get(key) for key in ('role_type', 'presence', 'schematic', 'support',
                        'assignment_source', 'display_color_id', 'continuity_subject', 'track_handoffs',
                        'phone_performance', 'contact_pair_view', 'complete_partial', 'seat_event'))):
                return
            with np.load(actor['data'], allow_pickle=False) as pose:
                ix = pose['indices']
                if (ix.ndim != 1 or not len(ix) or not np.issubdtype(ix.dtype, np.integer)
                        or ix[0] < 0 or ix[-1] >= count or np.any(np.diff(ix) != 1)
                        or not {'root_positions', 'world_rotations'} <= set(pose.files)):
                    return
                bounds.append((int(ix[0]), int(ix[-1])+1))
        cancel()
        try:
            tail = _tail(folder, manifest, bounds, actors, count)
            edits = _regions(folder, actors, manifest, shot, bounds, fps, out, cancel)
        except ImportError:
            return
        if not edits and tail is None:
            return
        routes = _routes(actors, bounds, edits)
        if not routes:
            return
        path = Path(tempfile.mkdtemp(dir=out, prefix='relink-'))
        result = _split(actors, bounds, routes, path, tail)
        if edits:
            _joins(result, routes, path, fps)
        def receipt(rows):
            return dict(policy='paired_appearance_and_contact', routes=[dict(
                source=i, first=lo, end=hi, original=actors[i]['id'], assigned=actors[k]['id'])
                for i, lo, hi, k in rows], tail_frame=count-1 if tail is not None else None)
        report = receipt(routes)
        if edits and shot.get('camera'):
            try:
                if __package__:
                    from . import previs_contact_gap
                else:
                    import previs_contact_gap
                correction = previs_contact_gap.recover(shot, result, routes, folder, manifest, path, fps)
                if correction:
                    report['inferred_partner'] = correction
            except (OSError, ValueError, IndexError, TypeError, KeyError, ImportError,
                    EOFError, BadZipFile, np.linalg.LinAlgError):
                # Gap recovery is optional. Never discard a verified identity handoff.
                report['inferred_partner_skipped'] = True
            try:
                if __package__:
                    from . import previs_pan_gap
                else:
                    import previs_pan_gap
                boundary = previs_pan_gap.recover(shot, result, routes, folder, manifest, path, fps, cancel)
                if boundary:
                    report['pan_gap'] = boundary
            except InterruptedError:
                raise
            except (OSError, ValueError, IndexError, TypeError, KeyError, ImportError,
                    EOFError, BadZipFile, np.linalg.LinAlgError):
                report['pan_gap_skipped'] = True
            slots = _candidate(bounds, [str(a['id']) for a in actors], fps)
            if slots and len(slots) == 5:
                landing = None
                try:
                    if __package__:
                        from . import previs_fall_gap
                    else:
                        import previs_fall_gap
                    landing = previs_fall_gap.recover(shot, result, routes, folder, manifest, path, fps, cancel)
                    if landing:
                        report['inferred_fall'] = landing
                except InterruptedError:
                    raise
                except (OSError, ValueError, IndexError, TypeError, KeyError, ImportError,
                        EOFError, BadZipFile, np.linalg.LinAlgError):
                    pass
                if not landing:
                    # A failed bridge would expose a short unsupported fragment.
                    # Preserve the pre-existing, independently measured tail.
                    if tail is None:
                        return
                    routes = _routes(actors, bounds, [])
                    if not routes:
                        return
                    fallback = path/'tail'
                    fallback.mkdir()
                    result = _split(actors, bounds, routes, fallback, tail)
                    report = receipt(routes)
        cancel()
        actors[:] = result
        shot['occlusion_relink'] = report
        path = None
        return report
    except InterruptedError:
        raise
    except (OSError, ValueError, IndexError, KeyError, TypeError, EOFError, BadZipFile):
        return
    finally:
        if path is not None:
            shutil.rmtree(path, ignore_errors=True)
