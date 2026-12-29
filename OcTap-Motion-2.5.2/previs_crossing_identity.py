"""Keep wardrobe colours with the observed performers through a temporary ID exchange."""
from itertools import combinations
import json
from pathlib import Path
import shutil
import tempfile
from zipfile import BadZipFile

import numpy as np


def _wardrobe(image, pose):
    # A shoulder-to-hip crop excludes the face and most of the background.
    # Compare chromaticity rather than brightness as the camera turns.
    shoulders = pose[5:7, :2].mean(0)
    hips = pose[11:13, :2].mean(0)
    length = np.linalg.norm(shoulders-hips)
    if min(pose[5:7, 2]) < .30 or not .07*len(image) <= length <= .75*len(image):
        return None
    center = np.rint(.66*shoulders + .34*hips).astype(int)
    radius = int(.22*length)
    x, y = np.maximum(center-radius, 0)
    r, b = center+radius
    if x >= r or y >= b:
        return None
    patch = image[y:b:2, x:r:2].reshape(-1, 3).astype(float)
    peaks = patch.max(axis=1)
    clear = (peaks >= 10) & (peaks < 235)
    if clear.sum() < max(12, .12*len(peaks)):
        return None
    return np.median(patch[clear] / peaks[clear, None], axis=0)


def _poses(people, origins):
    # One native exposure gets one vote, including clips sampled at 30 Hz.
    result = {}
    for track in people['tracks']:
        source = track.get('pose_observations')
        if str(track['id']) not in origins or not source:
            continue
        with np.load(source, allow_pickle=False) as archive:
            points = archive['keypoints']
            measured = archive['measured_joints'][:, 5:7].all(1)
        # A measured shoulder pair can locate the side of the frame even
        # when it is too uncertain to supply a wardrobe crop.
        usable = measured & (points[:, 5:7, 2].mean(1) >= .20)
        for tick in np.flatnonzero(usable):
            native = int(people['decoded_source_frames'][tick])
            if native not in result and np.isfinite(points[tick]).all():
                result[native] = (int(tick), points[tick])
    return result


def _runs(pairs, width, fps):
    groups = []
    for frame, (_, poses) in sorted(pairs.items()):
        shift = poses[0][5:7, 0].mean() - poses[1][5:7, 0].mean()
        if abs(shift) <= .07*width:
            continue
        side = shift > 0
        if not groups or groups[-1][0] != side or frame-groups[-1][1][-1] > .5*fps:
            groups.append((side, []))
        groups[-1][1].append(frame)
    return [(side, frames) for side, frames in groups if len(frames) >= max(3, .18*fps)]


def _samples(video, pairs, wanted, cancel):
    import cv2

    capture = cv2.VideoCapture(str(video))
    samples = {}
    try:
        cursor = -1
        for frame in sorted(wanted):
            cancel()
            tick, poses = pairs[frame]
            while cursor < tick:
                if (cursor + 1) % 60 == 0:
                    cancel()
                if not capture.grab():
                    return {}
                cursor += 1
            ok, image = capture.retrieve()
            if not ok:
                return {}
            colors = [_wardrobe(image, pose) for pose in poses]
            if all(color is not None for color in colors):
                samples[frame] = np.stack(colors)
    finally:
        capture.release()
    return samples


def _verified(samples, reference, middle, after, fps, *, before=None):
    """Both garments must exchange places, then both must return."""
    seed = [samples[f] for f in reference if f in samples]
    if len(seed) < max(6, .3*fps):
        return None
    model = np.median(seed, axis=0)
    contrast = np.linalg.norm(model[1]-model[0])
    spread = np.linalg.norm(np.asarray(seed)-model, axis=2)
    if contrast < .10 or np.quantile(spread, .75, axis=0).max() > .4*contrast:
        return None
    evidence = []
    windows = [(middle, model[::-1]), (after, model)]
    if before is not None:
        # Keep the same shot-local palette across repeated crossings. Otherwise
        # the correct interval between two swaps can look like a third swap.
        windows.insert(0, (before, model))
    for frames, expected in windows:
        votes, conflicts = [], 0
        for frame in frames:
            if frame not in samples:
                continue
            values = samples[frame]
            distances = np.linalg.norm(values-expected, axis=1)
            alternatives = np.linalg.norm(values-expected[::-1], axis=1)
            if before is not None and (np.minimum(distances, alternatives).max() > .60*contrast
                          or abs(distances-alternatives).min() < .25*contrast
                          or (distances < alternatives).any() != (distances < alternatives).all()):
                # A single strong match cannot speak for the other garment.
                continue
            score, alternate = distances.mean(), alternatives.mean()
            if min(score, alternate) > .60*contrast or abs(alternate-score) < .25*contrast:
                continue
            if score < alternate:
                votes.append(frame)
            else:
                conflicts += 1
        if len(votes) < max(5, .2*fps, 4*conflicts) or votes[-1]-votes[0] < .2*fps:
            return None
        if before is not None and (votes[0]-frames[0] > .35*fps or frames[-1]-votes[-1] > .35*fps
                      or max(np.diff(votes)) > .5*fps):
            return None
        evidence.append(votes)
    return dict(reference_frames=len(seed), contrast=round(float(contrast), 4),
                reversed_frames=evidence[-2], restored_frames=evidence[-1])


def _occluded_exchange(shot, video, people, tracks, ids, samples, seed_frames, intervals, fps, cancel):
    """Recover an earlier swap when the only surviving detector is on the missing garment."""
    seed = [samples[t] for t in seed_frames if t in samples]
    if not intervals or len(seed)<max(6,.3*fps):
        return []
    model = np.median(seed,axis=0)
    contrast = np.linalg.norm(model[0]-model[1])
    if contrast<.10:
        return []
    spans = []
    for actor in shot['actors']:
        bridge = actor.get('continuity_subject') or {}
        if bridge.get('kind')!='bridge' or not bridge.get('gap'):
            continue
        lo,hi = bridge['gap']
        end = min((r['first'] for r in intervals if r['first']>=hi),default=None)
        if end is None or end-hi>1.5*fps or hi-lo<.50*fps:
            continue
        hidden = ids.index(str(actor['id']))
        # Use repeated wardrobe matches across the gap AND the reappearing
        # partner's opposite clothing, never a single face or a fixed frame.
        votes = []
        for slot,track in enumerate(tracks):
            wanted = {t:(v[0],(v[1],)) for t,v in track.items()
                      if lo-.4*fps<=t<min(end,hi+.75*fps)}
            colors = _samples(video,wanted,wanted,cancel)
            support = []
            for t,values in colors.items():
                a,b = np.linalg.norm(model-values[0],axis=1)
                own,other = (a,b) if slot==0 else (b,a)
                if other<.48*contrast and own-other>.34*contrast:
                    support.append(t)
            votes.append(support)
        peer = votes[1-hidden]
        inside = [t for t in peer if lo<=t<hi]
        if len(inside)<.55*(hi-lo) or inside[-1]-inside[0]<.60*(hi-lo):
            continue
        returned = []
        for t in votes[hidden]:
            if t<hi:
                continue
            if t-(returned[-1] if returned else hi)>max(3,.15*fps):
                break
            returned.append(t)
        if len(returned)<max(3,.11*fps):
            continue
        start = inside[0]
        for t in reversed([f for f in peer if f<start]):
            if start-t>2:
                break
            start = t
        # Stop at the next shared silhouette, before the two split again.
        stop = max(returned)+1
        for t in range(stop,end):
            if not all(t in track for track in tracks):
                break
            shoulders = [track[t][1][5:7,0].mean() for track in tracks]
            if abs(shoulders[0]-shoulders[1])<.075*people['width']:
                break
            stop = t+1
        spans.append(dict(first=start,end=stop,observed_partner=inside,
                          returned_garment=returned,contrast=round(float(contrast),4)))
    return spans


def _fit_crossing(shot, actors, part, path, fps, intervals):
    """Follow measured faces through upper-body crossings without changing solved depth."""
    if __package__:
        from .previs_frame_continuity import _curve, _observations, _store
    else:
        from previs_frame_continuity import _curve, _observations, _store
    n = shot['end']-shot['first']
    subjects = _observations(part,actors,n,fps)
    frames = np.arange(n)
    ramp = np.zeros(n)
    for span in intervals:
        margin = np.minimum(frames-span['first'],span['end']-frames)
        ramp = np.maximum(ramp,np.clip(1+margin/(.42*fps),0,1))
    for subject in subjects:
        if subject['actor'].get('continuity_subject'):
            continue
        cropped = np.max(subject['body'][:,13:,2],axis=1)<.46
        valid = (ramp>0) & cropped & subject['reliable']
        if np.sum(valid)<.55*fps:
            continue
        times = np.flatnonzero(valid)
        anchors = {t:[*subject['center'][t],1.,0.] for t in times}
        trace = _curve(anchors,n,fps)
        # Fade out on loss instead of following a face through an exit.
        from scipy.ndimage import distance_transform_edt
        distance = distance_transform_edt(~valid)
        weight = ramp*np.clip(2-distance/(.15*fps),0,1)
        path.mkdir(parents=True,exist_ok=True)
        _store(subject,path,'exchange',trace,weight,len(times))


def _encounters(tracks, n, width):
    """Index proximity at measured, simultaneous exposures, including protected bystanders."""
    bodies = {}
    for who, poses in tracks.items():
        frames = [f for f in poses if 0 <= f < n]
        if not frames:
            continue
        joints = np.stack([poses[f][1][[5,6,11,12]] for f in frames])
        shoulders = joints[:, :2, :2].mean(1)
        hips = joints[:, 2:, :2].mean(1)
        scale = np.linalg.norm(joints[:, 0, :2]-joints[:, 1, :2], axis=1)
        torso = np.linalg.norm(shoulders-hips, axis=1)
        scale = np.maximum(scale, np.where(joints[:, 2:, 2].min(1) >= .20, .8*torso, 0))
        body = np.full((n,4), np.nan)
        body[frames,:2] = shoulders
        body[frames,2] = np.minimum(scale, .14*width)
        body[frames,3] = [poses[f][0] for f in frames]
        bodies[who] = body
    close = {}
    for pair in combinations(sorted(bodies), 2):
        a,b = (bodies[who] for who in pair)
        distance = np.linalg.norm(a[:,:2]-b[:,:2], axis=1)
        near = (a[:,3] == b[:,3]) & (distance <= .5*(a[:,2]+b[:,2]))
        if near.any():
            close[pair] = np.flatnonzero(near)
    return close


def _intervals(shot, video, people, fps, ids, tracks, close, cancel):
    left, right = (tracks[who] for who in ids)
    local = close is not None
    pairs = {f: (left[f][0], (left[f][1], right[f][1])) for f in left.keys() & right.keys()
             if left[f][0] == right[f][0] and 0 <= f < shot['end']-shot['first']}
    runs = _runs(pairs, people['width'], fps)
    if not runs or (not local and len(runs[0][1]) < .5*fps):
        return []
    # A bounded order reversal is only a proposal. Natural crossings preserve
    # each track's clothing and therefore fail the subsequent image check.
    candidates = []
    for (previous, before), (side, middle), (following, after) in zip(runs, runs[1:], runs[2:]):
        if (previous != following or side == previous or len(middle) < .5*fps
                or middle[0]-before[-1] > .5*fps or after[0]-middle[-1] > .5*fps):
            continue
        reference = runs[0][1][:max(8, round(fps))]
        overlaps = []
        if local:
            # Require measured proximity at both changes of order. A jump across
            # distant screen regions or a three-way merge is underdetermined.
            near = close[ids]
            for last, first in ((before[-1], middle[0]), (middle[-1], after[0])):
                frames = near[(near >= last-1) & (near <= first+1)]
                adjacent = np.flatnonzero(np.diff(frames) <= max(1, round(.08*fps)))
                if len(adjacent):
                    overlaps.append(int(frames[adjacent[0]]))
            if len(overlaps) != 2:
                continue
            reference = [f for f in before if before[-1]-f < fps]
            margin = max(2, round(.16*fps))
            if any(pair != ids and set(ids).intersection(pair)
                   and np.any((frames >= before[-1]-margin) & (frames <= after[0]+margin))
                   for pair, frames in close.items()):
                continue
        candidates.append((reference, middle, [f for f in after if f-after[0] < fps], overlaps))
    if not candidates:
        return []
    wanted = {f for reference, middle, after, _ in candidates for f in reference+middle+after}
    samples = _samples(video, pairs, wanted, cancel)
    intervals = []
    reference = candidates[0][0]
    for before, middle, after, overlaps in candidates:
        proof = _verified(samples, reference, middle, after, fps, before=before if local else None)
        if proof:
            # For a broken track the returning box starts a new assignment.
            # Restore the original colours when the next measured order is
            # closer in time. Keep the current assignment on an exact tie.
            end = (middle[-1] + after[0])//2 + 1
            if local:
                proof['overlap_frames'] = overlaps
            intervals.append(dict(first=middle[0], end=end, **proof))
    if local:
        return intervals
    early = _occluded_exchange(shot,video,people,(left,right),ids,samples,reference,intervals,fps,cancel)
    return early+intervals


def _display(actor):
    return str(actor.get('display_color_id') or actor.get('color_id') or actor['id'])


def _proposals(shot, part, fps, cancel):
    manifest = part/'people.json'
    video = part/'people-input.mp4'
    if not manifest.is_file() or not video.is_file():
        return []
    people = json.loads(manifest.read_text(encoding='utf8'))
    if not people.get('decoded_source_frames') or people.get('cut_frames'):
        return []

    # Resolve ownership against the whole cast before choosing any pair.
    # Multiple disjoint fragments of the same identity are allowed.
    protected = {str(who) for group in shot.get('contact_groups', ()) for who in group['members']}
    origins, colors, owners = {}, {}, {}
    for actor in shot['actors']:
        who, color = str(actor['id']), _display(actor)
        keys = set(map(str, actor.get('source_person_ids', ())))
        origins.setdefault(who, set()).update(keys)
        if (not keys or not color.isdecimal() or int(color) < 1
                or colors.setdefault(who, color) != color or actor.get('role_type')
                or actor.get('schematic') or actor.get('assignment_source')
                or (actor.get('continuity_subject') or {}).get('kind') in ('portrait_pair', 'crowd')):
            protected.add(who)
        if color.isdecimal():
            owners.setdefault(('color', int(color)), set()).add(who)
        for key in keys:
            owners.setdefault(('source', key), set()).add(who)
    for group in owners.values():
        if len(group) > 1:
            protected.update(group)
    eligible = sorted(origins.keys()-protected)
    if len(eligible) < 2:
        return []
    tracks = {}
    for who, keys in origins.items():
        cancel()
        tracks[who] = _poses(people, keys)
    close = None if len(origins) == 2 else _encounters(tracks, shot['end']-shot['first'], people['width'])
    spans = []
    for ids in combinations(eligible, 2):
        if close is not None and ids not in close:
            continue
        cancel()
        for span in _intervals(shot, video, people, fps, ids, tracks, close, cancel):
            spans.append(dict(span, identities=list(ids)))
    return sorted(spans, key=lambda span: span['first'])


def _independent(spans, radius):
    """No assignment wins by iteration order when two pairs compete for one performer."""
    blocked = set()
    for i, a in enumerate(spans):
        for j in range(i+1, len(spans)):
            b = spans[j]
            if b['first']-a['end'] > 2*radius:
                break
            if set(a['identities']).intersection(b['identities']):
                blocked.update((i,j))
    return [span for i, span in enumerate(spans) if i not in blocked]


def _turn(first, last, u):
    """Interpolate joint frames on SO(3), not element-wise in matrix space."""
    from scipy.spatial.transform import Rotation
    arc = Rotation.from_matrix(last @ first.transpose(0,2,1)).as_rotvec()
    steps = Rotation.from_rotvec((u[:,None,None]*arc).reshape(-1,3))
    return steps.as_matrix().reshape(len(u),-1,3,3) @ first


def _handoff(shot, spans, fps, path, part):
    """Route continuous motion to fixed cast slots. Never animate material colours."""
    n = shot['end']-shot['first']
    actors = shot['actors']
    audience = sorted({who for span in spans for who in span['identities']})
    slots = np.full((len(audience), n), -1, int)
    poses = {}
    origins = []
    for i,a in enumerate(actors):
        # Segment sources are absolute indices in the original shot, even
        # when a protected or unrelated actor precedes the observed pair.
        origins.append({k:a[k] for k in ('id','data','source_person_ids','raw','raw_sha256',
                                         'raw_segments','joint_visibility') if k in a})
        if str(a['id']) not in audience:
            continue
        with np.load(a['data'], allow_pickle=False) as bundle:
            pose = dict(bundle)
        if not {'world_rotations','root_positions','indices'} <= pose.keys() or 'block_root_positions' in pose:
            return []
        idx = pose['indices']
        own = slots[audience.index(str(a['id']))]
        if (idx.ndim != 1 or not len(idx) or not np.issubdtype(idx.dtype, np.integer)
                or idx[0] < 0 or idx[-1] >= n or np.any(np.diff(idx) != 1) or np.any(own[idx] >= 0)):
            return []
        own[idx] = i
        poses[i] = pose
    radius = max(2,round(fps*.16))
    edges = []
    take = slots.copy()
    edited = np.zeros_like(slots, dtype=bool)
    accepted = []
    for span in _independent(spans, radius):
        start,end = span['first'],span['end']
        pair = [audience.index(who) for who in span['identities']]
        if (start<radius or end+radius>=n or end-start<=2*radius or
                np.any(slots[pair,start-radius:end+radius+1]<0)):
            continue
        take[pair,start:end] = slots[pair[::-1],start:end]
        edited[pair,start-radius+1:end+radius] = True
        edges.extend(((start,pair),(end,pair)))
        accepted.append(span)
    if not accepted or not np.array_equal(np.sort(take,axis=0), np.sort(slots,axis=0)):
        return []
    if any(span.get('observed_partner') for span in accepted):
        _fit_crossing(shot,actors,part,path,fps,accepted)
    shot['continuity_fragments'] = origins
    active = np.unique(slots[edited])
    names = ['root_positions', 'world_rotations']
    if any('block_rotations' in poses[i] for i in active):
        names.append('block_rotations')
    for key in names:
        shape = poses[active[0]][key].shape[1:]
        if any(poses[i][key].shape != (len(poses[i]['indices']), *shape)
               or not np.isfinite(poses[i][key]).all() for i in active):
            return []
    inferred_source = np.zeros((len(actors),n),bool)
    traces = np.zeros((len(actors),n,4))
    weights = np.zeros((len(actors),n))
    for i in poses:
        a = actors[i]
        inferred_source[i,a.get('continuity_inferred',[])] = True
        evidence = a.get('continuity_subject')
        if evidence:
            with np.load(evidence['path']) as record:
                traces[i] = record['targets'][:,:4]
                weights[i] = record['weights']
    outputs = {}
    for side,owner in enumerate(slots):
        side_edges = [edge for edge,pair in edges if side in pair]
        if not side_edges:
            continue
        route = take[side]
        ticks = np.flatnonzero(owner >= 0)
        source = route[ticks]
        values = {key:np.zeros((n,*poses[active[0]][key].shape[1:]),float) for key in names}
        for i in np.unique(source):
            selected = ticks[source==i]
            for key in names:
                if key in poses[i]:
                    values[key][selected] = poses[i][key][selected-poses[i]['indices'][0]]
        target = np.zeros((n,4))
        target[ticks] = traces[source,ticks]
        weight = np.zeros(n)
        weight[ticks] = weights[source,ticks]
        inferred = np.zeros(n,bool)
        for edge in side_edges:
            lo,hi = edge-radius,edge+radius
            win = np.arange(lo+1,hi)
            fraction = np.arange(1,len(win)+1)/(hi-lo)
            u = fraction**2*(3.-2.*fraction)
            # Across the switch even the two original samples jump. Interpolate
            # the actual poses on either side, leaving every other sample intact.
            for key,track in values.items():
                if key=='root_positions':
                    track[win] = track[lo]+u[:,None]*(track[hi]-track[lo])
                else:
                    track[win] = _turn(track[lo],track[hi],u)
            weight[win] = weight[lo]+u*(weight[hi]-weight[lo])
            if min(weight[lo],weight[hi])>.05:
                target[win] = target[lo]+u[:,None]*(target[hi]-target[lo])
            elif max(weight[lo],weight[hi])>.05:
                target[win] = target[lo if weight[lo]>weight[hi] else hi]
            inferred[win] = True
        outputs[side] = values,target,weight,inferred

    # The handoff cannot pull two torsos through the same point in space.
    # Follow opposite arcs around their shared centre on the floor plane.
    for edge,pair in edges:
        lo,hi = edge-radius,edge+radius
        a,b = (outputs[k][0]['root_positions'] for k in pair)
        v,w = a[lo,:2]-b[lo,:2],a[hi,:2]-b[hi,:2]
        angle = np.arctan2(v[0]*w[1]-v[1]*w[0],v@w)
        norm = np.linalg.norm(v)
        if norm<1.e-4:
            continue
        for t in range(lo+1,hi):
            f = (t-lo)/(hi-lo)
            u = f*f*(3.-2.*f)
            d = max(.39,norm*(1.-u)+np.linalg.norm(w)*u)
            c,s = np.cos(angle*u),np.sin(angle*u)
            ray = np.array([c*v[0]-s*v[1],s*v[0]+c*v[1]])/norm
            center = .5*(a[t,:2]+b[t,:2])
            a[t,:2],b[t,:2] = center+d*.5*ray,center-d*.5*ray
    for i in active:
        actor = actors[i]
        side = audience.index(str(actor['id']))
        pose = poses[i]
        indices = pose['indices']
        route = take[side,indices]
        values,target,weight,inferred = outputs[side]
        use = edited[side,indices]
        for key,track in values.items():
            pose[key][use] = track[indices[use]]
        dest = path/f'assigned-{i}.npz'
        np.savez_compressed(dest,**pose)
        actor['assignment_source'] = actor['data']
        actor['data'] = str(dest)
        bounds = np.r_[0,np.flatnonzero(np.diff(route))+1,len(route)]
        actor['continuity_segments'] = [dict(first=int(indices[l]),end=int(indices[r-1]+1),
                                                 source=int(route[l])) for l,r in zip(bounds,bounds[1:])]
        actor['handoff_frames'] = indices[inferred[indices]].tolist()
        actor['continuity_inferred'] = indices[inferred[indices] | inferred_source[route,indices]].tolist()
        if weight[indices].any() or actor.get('continuity_subject'):
            file = path/f'framing-{i}.npz'
            np.savez_compressed(file,targets=target.astype('f'),weights=weight.astype('f'))
            actor['continuity_subject'] = dict(kind='exchange',path=str(file),
                                                confirmed=int((weight[indices]>.99).sum()))
    return accepted


def apply(data, folder, cancel, output, retake=None):
    """Commit only complete, reversible assignments. Original motion files are read-only."""
    if __package__:
        from .storage import atomic_json
    else:
        from storage import atomic_json
    report, pending, staged = [], [], []
    try:
        for shot in data['shots']:
            if retake is not None and int(shot['id']) != retake:
                continue
            actors = shot.get('actors', [])
            if (len({str(a['id']) for a in actors}) < 2 or shot.get('continuity_fragments')
                    or shot['end']-shot['first'] < 1.5*data['fps']):
                continue
            cancel()
            part = Path(folder)/f"shot-{int(shot['id']):02d}"
            try:
                spans = _proposals(shot, part, data['fps'], cancel)
                if not spans:
                    continue
                # A retry must never overwrite files referenced by a previous shot.
                root = Path(output)/'crossing'/str(int(shot['id']))
                root.mkdir(parents=True, exist_ok=True)
                path = Path(tempfile.mkdtemp(dir=root))
                staged.append(path)
                trial = dict(shot, actors=[dict(a) for a in actors])
                accepted = _handoff(trial, spans, data['fps'], path, part)
                if not accepted:
                    continue
            except InterruptedError:
                raise
            except (OSError, ValueError, IndexError, KeyError, TypeError, EOFError, BadZipFile):
                # Incomplete observations or unavailable motion: retain the entire shot.
                continue
            cancel()
            participants = {who for span in accepted for who in span['identities']}
            colors = {str(a['id']): _display(a) for a in actors if str(a['id']) in participants}
            report.append(dict(shot=shot['id'], colors=colors, intervals=accepted))
            pending.append((shot,trial,path))
        if report:
            try:
                atomic_json(Path(output)/'crossing-identity.json', report)
            except InterruptedError:
                raise
            except OSError:
                return []
            for shot,trial,path in pending:
                shot['continuity_fragments'] = trial['continuity_fragments']
                for actor, assigned in zip(shot['actors'], trial['actors']):
                    if assigned.get('data') != actor.get('data'):
                        actor.update(assigned)
                staged.remove(path)
        return report
    finally:
        for path in staged:
            shutil.rmtree(path, ignore_errors=True)
