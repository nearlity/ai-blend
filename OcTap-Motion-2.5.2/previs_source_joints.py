"""Source-frame COCO observations for reviewing a composed person."""

import json
import tempfile
from pathlib import Path
from pickle import UnpicklingError
from zipfile import BadZipFile

import numpy as np


CACHE_NAME = 'vitpose_source_v1.npz'
_ERRORS = (OSError, KeyError, ValueError, IndexError, TypeError, EOFError, BadZipFile)
_EXPORT_ERRORS = _ERRORS + (ImportError, RuntimeError, UnpicklingError)
_DIRECT = 'rtmpose_detector'
_REPLAY = 'rtmpose_roi_replay'


def _stamp(path):
    stat = path.stat()
    return (stat.st_size, stat.st_mtime_ns)


def export_raw(body_dir, *, capture=None, replay=None, capture_source=_DIRECT, prefer_capture=False):
    """Export the measured tensor, or remeasure the same full-frame crop if requested.

    replay is a lazy callback taking (prepared_path, bbx_xys). It runs only if
    neither a valid sidecar, the detector's live output, nor its backup exists.
    """
    directory = Path(body_dir) / 'cache/input/preprocess'
    raw = directory / 'vitpose_raw.pt'
    prepared = Path(body_dir) / 'input.mp4'
    target = directory / CACHE_NAME
    temporary = None
    try:
        video_stamp = _stamp(prepared)
        # With adaptive sampling, the upstream copy is a dense solver input.
        # Only the separate sparse detector tensor is valid evidence here.
        backup = raw.is_file() and not (prefer_capture and capture is not None)
        evidence = raw if backup else directory / 'bbx.pt'
        stamp = _stamp(evidence)
        if target.is_file():
            try:
                with np.load(target, allow_pickle=False) as saved:
                    source = saved['source'].item()
                    if (source in ((raw.name,) if backup else (_DIRECT, _REPLAY, 'vitpose_h_full_frame'))
                            and (capture is None or source == capture_source or backup)
                            and np.array_equal(saved['raw_stat'], stamp)
                            and np.array_equal(saved['prepared_stat'], video_stamp)
                            and (capture is None or source != _REPLAY)):
                        return target
            except _ERRORS:
                pass
        if not backup and capture is None and replay is None:
            return None
        import cv2
        import torch

        if backup:
            tensor = torch.load(raw, weights_only=True, map_location='cpu')
            source = raw.name
        elif capture is not None:
            tensor, source = capture, capture_source
        else:
            boxes = torch.load(evidence, weights_only=True, map_location='cpu')['bbx_xys']
            if boxes.ndim != 2 or boxes.shape[1] != 3 or not torch.isfinite(boxes).all() or (boxes[:, 2] <= 0).any():
                return None
            tensor, source = replay(str(prepared), boxes), _REPLAY
        if not isinstance(tensor, torch.Tensor) or tensor.ndim != 3 or tuple(tensor.shape[1:]) != (17, 3):
            return None
        # video_worker.prepare_video emits full-frame CFR. Read its actual
        # dimensions and clock, independent of the retargeted animation.
        cap = cv2.VideoCapture(str(prepared))
        try:
            rate = cap.get(cv2.CAP_PROP_FPS)
            wh = [int(cap.get(k)) for k in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT)]
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        finally:
            cap.release()
        if not 0 < rate < np.inf or min(wh) < 2 or not 0 < len(tensor) <= frame_count:
            return None
        times = np.arange(len(tensor), dtype=np.float64) / rate
        with tempfile.NamedTemporaryFile(dir=directory, suffix='.npz', delete=False) as handle:
            temporary = Path(handle.name)
            np.savez_compressed(handle, source=source, keypoints=tensor.detach().cpu().float().numpy(),
                                timestamps_s=times, size=wh, raw_stat=stamp, prepared_stat=video_stamp)
        temporary.replace(target)
        return target
    except _EXPORT_ERRORS:
        return None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _run_boxes(run):
    start, end = int(run['first']), int(run['end'])
    count = end - start
    boxes = np.asarray(run['boxes'], dtype=float)
    observed = np.asarray(run.get('observed', []))
    if (boxes.shape != (count, 4) or observed.shape != (count,) or
            observed.dtype != np.bool_):
        return None
    valid = observed & np.isfinite(boxes).all(1) & np.all(boxes[:, 2:] > boxes[:, :2], axis=1)
    return np.where(valid[:, None], boxes, np.nan)


def inferred_partner_slice(actor, count):
    """Shot-local exposures for which the original detector track belongs to the partner."""
    span = actor.get('inferred_partner_range')
    if (isinstance(span, (list, tuple)) and len(span) == 2
            and all(type(i) is int or isinstance(i, np.integer) for i in span)
            and 0 <= span[0] < span[1] <= count):
        return slice(*span)
    return slice(0, 0)


def _actor_frames(actor, count):
    frames = np.ones(count, dtype=bool)
    if actor.get('data'):
        with np.load(actor['data'], allow_pickle=False) as data:
            ix = data['indices']
        if ix.ndim != 1 or not np.issubdtype(ix.dtype, np.integer):
            raise ValueError('Invalid composed actor frame indices')
        frames[:] = False
        frames[ix[(ix >= 0) & (ix < count)]] = True
    return frames


def _evidence_frames(actor, count):
    # Animation can overlap even when only one actor owns the measurements.
    # Ordinary handoff smoothing retains the same detector ownership.
    frames = _actor_frames(actor, count)
    frames[inferred_partner_slice(actor, count)] = False
    return frames


def _row_frames(row, run, own_boxes, fps, track_fps, size, manifest_size, count):
    """Map source exposures to the closest real sample; never interpolate two poses."""
    first, end = int(row['first']), int(row['end'])
    if (first, end) != (run['first'], run['end']):
        return None
    directory = Path(row['skeleton']).parent / 'cache/input/preprocess'
    with np.load(directory / CACHE_NAME, allow_pickle=False) as cache:
        source = cache['source'].item()
        if source not in ('vitpose_raw.pt', _DIRECT, _REPLAY, 'vitpose_h_full_frame'):
            return None
        evidence = directory / ('vitpose_raw.pt' if source == 'vitpose_raw.pt' else 'bbx.pt')
        prepared = Path(row['skeleton']).parent / 'input.mp4'
        if evidence.is_file() and not np.array_equal(cache['raw_stat'], _stamp(evidence)):
            return None
        if prepared.is_file() and not np.array_equal(cache['prepared_stat'], _stamp(prepared)):
            return None
        times = cache['timestamps_s']
        wh = cache['size']
        points = cache['keypoints']
    if (times.ndim != 1 or not len(times) or not np.isfinite(times).all()
            or times[0] != 0 or (np.diff(times) <= 0).any()
            or points.shape != (len(times), 17, 3) or wh.shape != (2,)
            or not np.array_equal(wh, manifest_size)):
        return None
    # The prepared people video is a full-frame resize. An aspect change
    # larger than encoder rounding needs a crop transform that we do not have.
    scale = size / wh
    if abs(scale[0] - scale[1]) * min(wh) > 2 * max(scale):
        return None
    local = np.arange(count) / fps - first / track_fps
    after = np.searchsorted(times, local).clip(0, len(times) - 1)
    before = np.maximum(after - 1, 0)
    nearest = np.where(abs(local - times[before]) + 1e-9 < abs(local - times[after]), before, after)
    ticks = np.floor(times[nearest] * track_fps + .5).astype(int)
    # Do not copy a single sample into several higher-FPS source frames, or
    # stretch a partial run over the rest of the shot.
    tolerance = .5 / max(fps, track_fps) + 1e-8
    valid = ((local >= -1e-8) & (local < (end - first) / track_fps)
             & (np.abs(local - times[nearest]) <= tolerance) & (ticks < len(own_boxes)))
    candidates = np.flatnonzero(valid)
    if fps > track_fps:
        # A sample exactly between two original exposures belongs to one.
        source = np.floor((first / track_fps + times[nearest[candidates]]) * fps + .5)
        candidates = candidates[source == candidates]
    if not len(candidates):
        return None
    ticks = ticks[candidates]
    pose = points[nearest[candidates]].copy()
    xy = pose[:, :, :2]
    bounds = own_boxes[ticks, None]
    valid = (np.isfinite(pose).all(2) & (pose[:, :, 2] >= .5)
             & (xy > 1).all(2) & (xy < wh - 2).all(2)
             & (xy >= bounds[:, :, :2]).all(2) & (xy <= bounds[:, :, 2:]).all(2))
    # VitPose heatmap peaks may exceed one. Keep their measured coordinates.
    pose[:, :, 2] = np.minimum(pose[:, :, 2], 1)
    return candidates, ticks + first, pose, valid


def _nested_separation(frames, small, pose, valid, sample, nested, max_frame_gap):
    """Identify joints inside a foreground rectangle but clear of its measured person."""
    clear = np.zeros(valid.shape, bool)
    if sample is None or not len(frames):
        return clear
    other_frames, _, other_pose, other_valid = sample
    _, here, there = np.intersect1d(frames, other_frames, assume_unique=True, return_indices=True)
    distinct = np.zeros(len(frames), bool)
    for i, j in zip(here, there):
        if not nested[i]:
            continue
        # Two separate measured faces and torso anchors establish the track
        # identities. A duplicate detection of the same person proves nothing.
        face = valid[i, :5] & other_valid[j, :5]
        torso = [5, 6, 11, 12]
        anchors = valid[i, torso] & other_valid[j, torso]
        if face.sum() < 2 or not anchors.any():
            continue
        lo, hi = small[i, :2], small[i, 2:]
        width = min(hi - lo)
        rival_face = np.median(other_pose[j, :5, :2][face], axis=0)
        outside = np.maximum(np.maximum(lo - rival_face, rival_face - hi), 0)
        separation = np.linalg.norm(pose[i, torso, :2] - other_pose[j, torso, :2], axis=1)
        if np.linalg.norm(outside) < .08 * width or np.median(separation[anchors]) < .35 * width:
            continue
        distinct[i] = True
        rival = other_pose[j, other_valid[j], :2]
        distances = np.linalg.norm(pose[i, :, None, :2] - rival, axis=2)
        clear[i] = distances.min(axis=1) > max(8., .15 * width)
    # A single contradictory detection must not unlock a track. Join only
    # consecutive source frames (at high fps a detector may sample every other).
    adjacent = np.diff(frames) <= max_frame_gap
    stable = distinct[:-1] & distinct[1:] & adjacent
    return clear & (np.r_[False, stable] | np.r_[stable, False])[:, None]


def _verified_points(sample, witness, row, wh, run, boxes):
    if sample is None or not witness:
        return sample
    frames,ticks,pose,valid = sample
    try:
        with np.load(witness['path'],allow_pickle=False) as cache:
            raw = Path(row['skeleton']).parent/'cache/input/preprocess'/CACHE_NAME
            if not np.array_equal(cache['raw_stamp'],_stamp(raw)) or not np.array_equal(cache['size'],wh):
                return sample
            times,points = cache['frames'],cache['points']
            if (times.ndim!=1 or points.shape!=(len(times),17,3) or not np.issubdtype(times.dtype,np.integer)
                    or (np.diff(times)<=0).any()):
                return sample
            _,here,there = np.intersect1d(frames,times,return_indices=True,assume_unique=True)
            evidence = points[there]
        xy = evidence[:,:,:2]
        rect = boxes[ticks[here]-run['first'],None]
        accepted = (np.isfinite(evidence).all(2) & (evidence[:,:,2]>=.65) & (xy>1).all(2) & (xy<wh-2).all(2)
                    & (xy>=rect[:,:,:2]).all(2) & (xy<=rect[:,:,2:]).all(2))
        result,mask = pose.copy(),valid.copy()
        result[here] = np.where(accepted[:,:,None],evidence,pose[here])
        mask[here] |= accepted
        return frames,ticks,result,mask
    except _ERRORS:
        return sample


def _palm_points(sample, shot, key, wh, size, run, boxes):
    hands = shot.get('verified_hands', ())
    if sample is None or not hands:
        return sample
    frames,ticks,pose,valid = sample
    by_frame = {int(f):i for i,f in enumerate(frames)}
    result,mask = pose.copy(),valid.copy()
    for hand in hands:
        if (str(hand.get('track_id')) != key[0] or hand.get('run') != key[1]
                or hand.get('method') != 'mediapipe_palm' or hand.get('joint') not in (9,10)):
            continue
        i = by_frame.get(hand.get('frame'))
        xy = np.asarray(hand.get('xy',()),dtype=float)
        if i is None or xy.shape != (2,) or not np.isfinite(xy).all():
            continue
        xy = xy*wh/size
        box = boxes[ticks[i]-run['first']]
        if not (np.isfinite(box).all() and (xy>=box[:2]).all() and (xy<=box[2:]).all()
                and (xy>1).all() and (xy<wh-2).all()):
            continue
        j = hand['joint']
        # Keep an already reliable body observation on the same hand when
        # the independent wrist cannot be reconciled with the existing track.
        if valid[i,j] and pose[i,j,2]>=.75 and np.linalg.norm(pose[i,j,:2]-xy)>.025*wh[1]:
            continue
        result[i,j] = [*xy,float(np.clip(hand.get('confidence',.75),.65,1.))]
        mask[i,j] = True
    return frames,ticks,result,mask


def _pair_samples(shot, actor, other, size, fps):
    """Only distinct detector runs traceable to the two composed actors."""
    try:
        count = int(shot['end'])-int(shot['first'])
        folder = Path(shot['camera']).parent.parent
        manifest = json.loads((folder/'people.json').read_text(encoding='utf8'))
        summary = json.loads((folder/'people-result.json').read_text(encoding='utf8'))
        if summary.get('completion'):
            return None
        track_fps = float(manifest['fps'])
        if (not 0 < fps < np.inf or not 0 < track_fps < np.inf or track_fps!=summary['fps']
                or count<1 or actor.get('source_person_ids')==other.get('source_person_ids')):
            return None
        wh = np.array([manifest['width'],manifest['height']])
        samples = []
        for person in (actor,other):
            ids = person.get('source_person_ids',[])
            if len(ids)!=1 or not person.get('raw') or person.get('raw_segments'):
                return None
            tracks = [t for t in manifest['tracks'] if str(t['id'])==str(ids[0])]
            rows = [r for r in summary['results'] if str(r['person_id'])==str(ids[0]) and r.get('ok')
                    and r.get('skeleton') and not r.get('completion') and
                    (Path(r['skeleton']).parent/'cache/input/hmr4d_results.pt')==Path(person['raw'])]
            if len(tracks)!=1 or len(rows)!=1 or tracks[0].get('role_type')=='anthropomorphic':
                return None
            row = rows[0]
            if row.get('metadata',{}).get('execution',{}).get('pose_source')=='accepted_role_rect_rtmpose':
                return None
            run = tracks[0]['runs'][int(row['run'])]
            boxes = _run_boxes(run)
            if boxes is None:return None
            sample = _row_frames(row,run,boxes,fps,track_fps,np.asarray(size),wh,count)
            if sample is None:return None
            frames,ticks,pose,valid = sample
            valid &= _evidence_frames(person,count)[frames,None]
            samples.append((frames,boxes[ticks-run['first']],pose,valid))
        return samples,count,wh
    except _ERRORS:
        return None


def overlapping_identity(shot,actor,other,size,fps):
    """Distinguish overlapping segments from evidence that two detections saw the same person."""
    count=int(shot['end'])-int(shot['first'])
    try:
        shared=np.flatnonzero(_actor_frames(actor,count)&_actor_frames(other,count))
    except _ERRORS:
        return None
    if not len(shared):return None
    entry=dict(frames=int(len(shared)),first=int(shot['first']+shared[0]+1),
               last=int(shot['first']+shared[-1]+1),matching_face_and_body_frames=[],
               distinct_face_and_body_frames=[], matching_face_frames=[])
    raw=_pair_samples(shot,actor,other,size,fps)
    if raw is None:return entry
    ((f,b1,p1,v1),(g,b2,p2,v2)),_,_=raw
    ix,i1,i2=np.intersect1d(f,g,return_indices=True)
    for frame,a,b in zip(ix,i1,i2):
        scale=min(b1[a,3]-b1[a,1],b2[b,3]-b2[b,1])
        if not np.isfinite(scale) or scale<10:continue
        common=v1[a]&v2[b]
        global_frame=int(shot['first']+frame+1)
        if common[:3].all() and np.max(np.linalg.norm(p1[a,:3,:2]-p2[b,:3,:2],axis=1)) < max(3., .025*scale):
            entry['matching_face_frames'].append(global_frame)
        face=common[:5]
        torso=common[[5,6,11,12]]
        arms=common[5:13]
        if face.sum()<2 or not torso.any() or arms.sum()<2:continue
        diff=np.linalg.norm(p1[a,:,:2]-p2[b,:,:2],axis=1)/scale
        df=np.median(diff[:5][face]);db=np.median(diff[5:13][arms])
        if df<.06 and db<.09:
            entry['matching_face_and_body_frames'].append(global_frame)
        elif df>.16 and db>.16:
            entry['distinct_face_and_body_frames'].append(global_frame)
    return entry


def nested_face_guides(shot, actor, other, size, fps):
    """Two independently measured faces in a large foreground and a contained rear track."""
    raw=_pair_samples(shot,actor,other,size,fps)
    if raw is None:return None
    samples,count,wh=raw
    try:
        (f,small,pa,va),(g,big,pb,vb) = samples
        ix,ia,ib = np.intersect1d(f,g,return_indices=True)
        result = np.full((count,5),np.nan)
        for frame,a,b in zip(ix,ia,ib):
            inner,outer=small[a],big[b]
            span=inner[2:]-inner[:2]
            if not np.all(np.isfinite([inner,outer])) or np.any(span<12):continue
            intersection=np.maximum(0,np.minimum(inner[2:],outer[2:])-np.maximum(inner[:2],outer[:2]))
            if np.prod(span)>.45*np.prod(outer[2:]-outer[:2]) or np.prod(intersection)<.90*np.prod(span):continue
            faces=[]
            for points,valid in [(pa[a,:5],va[a,:5]),(pb[b,:5],vb[b,:5])]:
                strong=valid & (points[:,2]>=.55)
                if strong.sum()<3 or not strong[:3].any() or not strong[3:].any():break
                xy=points[strong,:2]
                faces.append((xy.min(axis=0),xy.max(axis=0)))
            if len(faces)!=2:continue
            (lo,hi),(rlo,rhi)=faces
            mid=(lo+hi)/2;other_mid=(rlo+rhi)/2
            if hi[0]-lo[0]<.08*span[0] or rhi[0]-rlo[0]<.10*span[0]:continue
            # The foreground face may touch the rear person's box edge but
            # cannot occupy its interior. Reject two crops of the same face.
            if inner[0]+.10*span[0]<other_mid[0]<inner[2]-.10*span[0]:continue
            if max(lo[0]-rhi[0],rlo[0]-hi[0])<.035*span[0]:continue
            if abs(mid[0]-other_mid[0])<.40*span[0] or mid[1]>inner[1]+.55*span[1]:continue
            scale=np.asarray(size)/wh
            result[frame]=[*(mid*scale),*(other_mid*scale),span[0]*scale[0]]
        return result
    except _ERRORS:
        return None


def _nested_wrist_matches(frames, ticks, outer, inner, pose, valid, sample, eligible, max_gap):
    """Only adjacent, same-exposure pairs can identify a rejected lower crop of both hands."""
    matches = np.zeros(len(frames), bool)
    if sample is None or len(frames) < 2:
        return matches
    other_frames, other_ticks, other, ok = sample
    if ok[:, :7].any():  # A measured head or shoulder inside the crop may belong to a passenger.
        return matches
    _, a, b = np.intersect1d(frames, other_frames, assume_unique=True, return_indices=True)
    big, small = outer[a], inner[a]
    height = big[:, 3] - big[:, 1]
    span = small[:, 2:] - small[:, :2]
    inside = np.maximum(0, np.minimum(small[:, 2:], big[:, 2:]) - np.maximum(small[:, :2], big[:, :2]))
    wrists = pose[a, 9:11, :2]
    error = np.linalg.norm(wrists - other[b, 9:11, :2], axis=2)
    matches[a] = (eligible[a] & (ticks[a] == other_ticks[b])
                  & (small[:, 1] > big[:, 1] + .50 * height)
                  & (span[:, 0] > 1.5 * span[:, 1])
                  & (np.prod(inside, axis=1) >= .95 * np.prod(span, axis=1))
                  & valid[a, :5].any(1) & valid[a, 5:7].any(1)
                  & valid[a, 9:11].all(1) & (pose[a, 9:11, 2].min(1) >= .60)
                  & ok[b, 9:11].all(1)
                  & (np.linalg.norm(wrists[:, 1]-wrists[:, 0], axis=1) > .25 * span[:, 0])
                  & (error.max(1) <= .06 * span[:, 0]))
    pair = matches[1:] & matches[:-1] & (np.diff(frames) <= max_gap) & (np.diff(ticks) > 0)
    return np.r_[False, pair] | np.r_[pair, False]


def bound_runs(shot, rig):
    """Validate shot-local source indices before accepting a joined rig's aliases."""
    if not rig.get('octap_previs_actor_segments') or str(rig.get('octap_previs_shot_id')) != str(shot.get('id')):
        return []
    from .previs_cast_segments import bindings
    runs = sorted(bindings(rig), key=lambda row: row[1])
    actors = shot.get('actors', ())
    anchor = rig.get('octap_previs_actor_segment')
    identity = str(rig.get('octap_previs_actor'))
    seen = set()
    previous = shot['first']
    for index, first, last in runs:
        if (index in seen or not 0 <= index < len(actors)
                or not previous < first <= last <= shot['end']):
            return []
        if ((index == anchor or not rig.get('octap_manual_actor_join'))
                and str(actors[index].get('id')) != identity):
            return []
        seen.add(index)
        previous = last
    return runs if anchor in seen else []


def bound_observations(shot, rig, actor, size, fps):
    """Keep observations from each original run. Bridged poses are not measurements."""
    if not rig.get('octap_previs_actor_segments'):
        return observations(shot, actor, size, fps)
    result = np.zeros((shot['end'] - shot['first'], 17, 3), dtype=np.float32)
    for index, first, last in bound_runs(shot, rig):
        rows = slice(first - shot['first'] - 1, last - shot['first'])
        points = observations(shot, shot['actors'][index], size, fps)
        result[rows] = points[rows]
    return result


def observations(shot, actor, size, fps, *, wrist_fragment=None):
    """Return measured source pixels and confidence; zero means no trusted evidence."""
    count = int(shot['end']) - int(shot['first'])
    result = np.zeros((count, 17, 3), dtype=np.float32)
    if 'continuity_segments' in actor and shot.get('continuity_fragments'):
        fragments = shot['continuity_fragments']
        original = dict(shot,actors=fragments)
        samples = {}
        for interval in actor['continuity_segments']:
            index = interval['source']
            if index not in samples:
                samples[index] = observations(original,fragments[index],size,fps)
            span = slice(interval['first'],interval['end'])
            result[span] = samples[index][span]
        result[inferred_partner_slice(actor, count)] = 0
        return result
    origins = set(map(str, actor.get('source_person_ids', [])))
    if not origins or actor.get('schematic') or actor.get('role_type') == 'anthropomorphic':
        return result
    try:
        size = np.asarray(size, dtype=float)
        if size.shape != (2,) or not np.isfinite(size).all() or min(size) < 2 or not 0 < fps < np.inf:
            return result
        folder = Path(shot['camera']).parent.parent
        manifest = json.loads((folder / 'people.json').read_text(encoding='utf8'))
        summary = json.loads((folder / 'people-result.json').read_text(encoding='utf8'))
        if summary.get('completion'):
            # The completion pass replaces two observed runs and their gap
            # with one animation row. Restore the original run identities.
            original = json.loads((folder / 'people-original.json').read_text(encoding='utf8'))
            if any(original.get(k) != summary.get(k) for k in ('frames', 'fps', 'source')):
                return result
            summary = original
        track_fps = float(manifest['fps'])
        wh = np.array([manifest['width'], manifest['height']])
        if not 0 < track_fps < np.inf or track_fps != summary['fps']:
            return result
        actors = shot.get('actors', [])
        active = _evidence_frames(actor, count)
        twins = [a for a in actors if not a.get('schematic') and a is not actor and a != actor
                 and origins.intersection(map(str, a.get('source_person_ids', [])))]
        paths = {Path(p) for p in [actor.get('raw'), *(s.get('path') for s in actor.get('raw_segments', []))] if p}
        boxes = {}
        fragments = {}
        primary = {str(t['id']) for t in manifest['tracks']}
        for track in manifest['tracks']:
            extra = track.get('nested_wrist_observations')
            raw = extra.get('track') if isinstance(extra, dict) else None
            if (isinstance(raw, dict) and raw.get('id') and str(raw['id']) not in primary
                    and str(extra.get('owner')) == str(track['id'])):
                fragment = str(raw['id'])
                fragments[fragment] = extra
                for i, run in enumerate(raw['runs']):
                    boxes[fragment, i] = (run, _run_boxes(run), None)
            for i, run in enumerate(track['runs']):
                boxes[str(track['id']), i] = (run, _run_boxes(run), track.get('role_type'))
        # Only raw measured detector rows can resolve a rectangle overlap.
        # Completed animations and role-recovery placeholders remain excluded.
        rows = [r for r in summary['results'] if r.get('ok') and r.get('skeleton') and not r.get('completion')
                and r.get('metadata', {}).get('execution', {}).get('pose_source') != 'accepted_role_rect_rtmpose']
        rival_rows = {}
        for r in rows:
            key = str(r['person_id']), int(r['run'])
            # More than one detector cache for a rival run does not identify
            # which one its composed character actually used.
            rival_rows[key] = r if key not in rival_rows else None
        samples = {}

        def load_sample(key, row):
            if key[0] in fragments:
                record = fragments[key[0]]
                if origins != {str(record['owner'])} or wrist_fragment != key[0]:
                    return None
                if __package__:
                    from .people_wrist_fragments import sample
                else:
                    from people_wrist_fragments import sample
                run, rects, _ = boxes[key]
                if key not in samples:
                    samples[key] = sample(record, manifest, run['first'], rects, count, fps)
                return samples[key]
            if row is None:
                return None
            cache_key = key, row['skeleton']
            if cache_key not in samples:
                run, rects, role = boxes[key]
                samples[cache_key] = None
                if rects is not None and role != 'anthropomorphic':
                    try:
                        samples[cache_key] = _row_frames(row, run, rects, fps, track_fps, size, wh, count)
                        witness = shot.get('verified_pose',{}).get(f'{key[0]}:{key[1]}')
                        samples[cache_key] = _verified_points(samples[cache_key],witness,row,wh,run,rects)
                        samples[cache_key] = _palm_points(samples[cache_key],shot,key,wh,size,run,rects)
                    except _ERRORS:
                        pass
            return samples[cache_key]

        locked = np.zeros(count, bool)
        for row in rows:
            person = str(row['person_id'])
            if person not in origins:
                continue
            raw = Path(row['skeleton']).parent / 'cache/input/hmr4d_results.pt'
            if (paths and raw not in paths) or (not paths and (twins or len(origins) != 1)):
                continue
            key = person, int(row['run'])
            run, own, _ = boxes[key]
            sample = load_sample(key, row)
            if sample is None:
                continue
            frames, ticks, detector_pose, detector_valid = sample
            pose, valid = detector_pose.copy(), detector_valid.copy()
            for twin in twins:
                other_paths = {Path(p) for p in [twin.get('raw'), *(s.get('path') for s in twin.get('raw_segments', []))] if p}
                if not other_paths or raw in other_paths:
                    valid[_evidence_frames(twin, count)[frames]] = False
            for rival_key, (other_run, rival, _) in boxes.items():
                if rival_key[0] == person or rival is None:
                    continue
                offset = ticks - other_run['first']
                overlap = (offset >= 0) & (offset < len(rival))
                xy, b = pose[overlap, :, :2], rival[offset[overlap], None]
                conflict = (xy >= b[:, :, :2]).all(2) & (xy <= b[:, :, 2:]).all(2)
                small = own[ticks[overlap] - run['first']]
                big = b[:, 0]
                area = np.prod(small[:, 2:] - small[:, :2], axis=1)
                intersection = np.maximum(0., np.minimum(small[:, 2:], big[:, 2:]) - np.maximum(small[:, :2], big[:, :2]))
                nested = ((area <= .45 * np.prod(big[:, 2:] - big[:, :2], axis=1))
                          & (np.prod(intersection, axis=1) >= .9 * area))
                if np.any(nested & conflict.any(axis=1)):
                    clear = _nested_separation(frames[overlap], small, pose[overlap], detector_valid[overlap],
                                               load_sample(rival_key, rival_rows.get(rival_key)), nested,
                                               max(1, int(np.ceil(fps / track_fps))))
                    conflict &= ~clear
                if rival_key[0] == wrist_fragment and len(origins) == 1 and not twins:
                    matched = _nested_wrist_matches(
                        frames[overlap], ticks[overlap], small, big, pose[overlap], detector_valid[overlap],
                        load_sample(rival_key, rival_rows.get(rival_key)),
                        conflict[:, 9:11].all(1) & active[frames[overlap]], max(1, int(np.ceil(fps / track_fps))))
                    # Lift this one rectangle's veto only. Preserve all other blocking evidence.
                    conflict[matched, 9:11] = False
                valid[overlap] &= ~conflict
            valid &= (active[frames] & ~locked[frames])[:, None]
            pose[:, :, :2] *= size / wh
            result[frames] = np.where(valid[:, :, None], pose, 0)
            locked[frames] = True
    except _ERRORS:
        return np.zeros_like(result)
    path = actor.get('joint_visibility')
    if path:
        try:
            with np.load(path, allow_pickle=False) as archive:
                visibility = archive['joint_visibility']
            if visibility.shape == result.shape[:2]:
                result[visibility == 2, 2] = 0
        except _ERRORS:
            pass
    return result
