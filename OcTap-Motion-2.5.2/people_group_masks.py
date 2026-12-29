"""Build and validate individual SAM2 masks only around recorded contact."""
from collections import Counter
from itertools import combinations, groupby
from pathlib import Path
import gc
import subprocess
import sys
import tempfile
import time

import numpy as np

if __package__:
    from .compute_devices import optional_cuda_failure
    from .people_contact_groups import _heads, _track_arrays
    from .people_mask_recovery import open_video_predictor
    from .storage import atomic_json, file_hash, read_json
else:
    from compute_devices import optional_cuda_failure
    from people_contact_groups import _heads, _track_arrays
    from people_mask_recovery import open_video_predictor
    from storage import atomic_json, file_hash, read_json


_PAD = 15
_PROMPT_INTERVAL = 15
_FAILURE_RUN = 15
_BIT_COUNT = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(1)


class _BudgetExceeded(Exception):
    pass


def _spans(values):
    edges = np.flatnonzero(np.diff(np.r_[False, values, False])).tolist()
    return [[start, end] for start, end in zip(edges[::2], edges[1::2])]


def _head_evidence(track, boxes, observed):
    measured = _heads(track, len(boxes))
    path = track.get('pose_observations')
    if not path:
        return measured
    try:
        with np.load(path, allow_pickle=False) as archive:
            face = archive['keypoints'][:, :5]
    except (OSError, KeyError, ValueError, TypeError, IndexError):
        return measured
    if face.shape != (len(boxes), 5, 3):
        return measured
    visible = (face[:, :, 2] >= .65) & np.isfinite(face).all(2)
    candidates = np.flatnonzero((~np.isfinite(measured).all(1)) & observed & (visible.sum(1) >= 2))
    for frame in candidates:
        pixels = face[frame, visible[frame], :2]
        head = np.median(pixels, axis=0)
        size = max(1.7 * np.ptp(pixels[:, 0]), .14 * (boxes[frame, 3] - boxes[frame, 1]), 3.)
        if ((head >= boxes[frame, :2]) & (head <= boxes[frame, 2:])).all():
            measured[frame] = (*head, size)
    return measured


def _group_inputs(group, tracks, count):
    wanted = np.zeros(count, bool)
    for first, end in group['contact_ranges']:
        wanted[max(0, first - _PAD):min(count, end + _PAD)] = True
    boxes, evidence, seeds = {}, {}, {}
    for member in map(str, group['members']):
        if member not in tracks:
            continue
        boxes[member], observed = _track_arrays(tracks[member], count)
        evidence[member] = _head_evidence(tracks[member], boxes[member], observed)
        seeds[member] = {side: f for side, f in group['seeds'].get(member, {}).items()
                         if f is not None and 0 <= f < count and observed[f]}
    return wanted, boxes, evidence, seeds


def _prepare_frames(video, folder, frames, size, check):
    import cv2
    cap = cv2.VideoCapture(str(video))
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frames[0]))
        indices = {f: idx for idx, f in enumerate(frames)}
        for frame in range(frames[0], frames[-1]+1):
            check()
            if not cap.grab():
                raise ValueError('接触掩膜源片解码不完整')
            if frame not in indices:
                continue
            ok, image = cap.retrieve()
            if not ok:
                raise ValueError('接触掩膜源片读取失败')
            if image.shape[1::-1] != size:
                image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
            ok, encoded = cv2.imencode('.jpg', image)
            if not ok:
                raise ValueError('接触掩膜图片编码失败')
            encoded.tofile(str(folder/f'{indices[frame]:05}.jpg'))
    finally:
        cap.release()


def _head_points(member, frame, evidence, scale):
    own = evidence[member][frame]
    if not np.isfinite(own).all():
        return None, None
    points, labels = [own[:2]], [1]
    for rival, heads in evidence.items():
        other = heads[frame]
        if rival != member and np.isfinite(other).all() and np.linalg.norm(own[:2]-other[:2]) >= .5 * min(own[2], other[2]):
            points.append(other[:2])
            labels.append(0)
    return (np.asarray(points, dtype=np.float32) * scale).astype(np.float32), np.asarray(labels, dtype=np.int32)


def _mask_record(mask):
    area = int(np.count_nonzero(mask))
    if not area:
        return None
    rows, cols = np.flatnonzero(mask.any(1)), np.flatnonzero(mask.any(0))
    return np.packbits(mask, axis=None), area, np.array([cols[0], rows[0], cols[-1]+1, rows[-1]+1])


def _propagate(predictor, directory, frames, size, scale, wanted, boxes, evidence, seeds, check):
    indices = {frame: idx for idx, frame in enumerate(frames)}
    arrays = {member: [] for member in seeds}
    partial = False
    for side in ('before', 'after'):
        active = {member: values[side] for member, values in seeds.items() if side in values}
        if not active:
            continue
        reverse = side == 'after'
        state = None
        results = {member: {} for member in active}
        try:
            check()
            state = predictor.init_state(str(directory), offload_video_to_cpu=True, offload_state_to_cpu=True)
            # Register every object before one multi-object propagation in this direction.
            for member, seed in active.items():
                check()
                points, labels = _head_points(member, seed, evidence, scale)
                predictor.add_new_points_or_box(state, frame_idx=indices[seed], obj_id=member,
                    box=(boxes[member][seed]*np.tile(scale, 2)).astype(np.float32), points=points, labels=labels)
            for member, seed in active.items():
                last_prompt = seed
                for f in frames[::-1] if reverse else frames:
                    if ((f < seed) if reverse else (f > seed)) and wanted[f] and abs(f-last_prompt) >= _PROMPT_INTERVAL:
                        points, labels = _head_points(member, f, evidence, scale)
                        if points is not None:
                            check()
                            predictor.add_new_points_or_box(state, frame_idx=indices[f], obj_id=member,
                                points=points, labels=labels)
                            last_prompt = f
            start = max(active.values()) if reverse else min(active.values())
            for idx, ids, logits in predictor.propagate_in_video(state, start_frame_idx=indices[start], reverse=reverse):
                check()
                f = frames[idx]
                for j, member in enumerate(ids):
                    seed = active[member]
                    if f != seed and (not wanted[f] or ((f > seed) if reverse else (f < seed))):
                        continue
                    mask = logits[j, 0].detach().float().cpu().numpy() > 0
                    if mask.shape != (size[1], size[0]):
                        raise ValueError('接触掩膜预测尺寸与输入不一致')
                    results[member][f] = _mask_record(mask)
        except _BudgetExceeded:
            partial = True
        finally:
            del state
        for member, rows in results.items():
            if rows:
                arrays[member].append((side, active[member], rows))
        if partial:
            break
    return arrays, partial


def _contains(packed, point, size):
    x, y = np.rint(point).astype(int)
    if not (0 <= x < size[0] and 0 <= y < size[1]):
        return False
    flat = y*size[0]+x
    return bool(packed[flat//8] & (128 >> (flat % 8)))


def _interpolate(left, right, size):
    import cv2
    shape = (size[1], size[0])
    a, b = [np.unpackbits(row[0], count=size[0]*size[1]).reshape(shape) for row in (left, right)]
    if np.array_equal(a, b):
        return left
    # Halfway signed-distance interpolation, limited to the two mask plateaus' bounding rectangle.
    x1, y1 = np.maximum(np.minimum(left[2][:2], right[2][:2])-1, 0)
    x2, y2 = np.minimum(np.maximum(left[2][2:], right[2][2:])+1, size)
    def signed(mask):
        return cv2.distanceTransform(mask, cv2.DIST_L2, 3) - cv2.distanceTransform(1-mask, cv2.DIST_L2, 3)
    mask = np.zeros(shape, bool)
    mask[y1:y2, x1:x2] = signed(a[y1:y2, x1:x2])+signed(b[y1:y2, x1:x2]) > 0
    return _mask_record(mask)


def _seed_measurement(seed, rows, member, evidence, size, scale):
    initial = rows.get(seed)
    if initial is None:
        return 'seed_missing', None
    seed_head = evidence[member][seed]
    if not np.isfinite(seed_head).all() or not _contains(initial[0], seed_head[:2]*scale, size):
        return 'seed_head_unverified', None
    for rival, heads in evidence.items():
        if rival != member and np.isfinite(heads[seed]).all() and _contains(initial[0], heads[seed, :2]*scale, size):
            return 'seed_rival_head_covered', None
    return None, (initial[1], seed_head[2])


def _candidate(frame, side, seed, rows, member, evidence, size, scale, stride, initial, baseline):
    seed_reject, seed_measure = initial
    if seed_reject is not None:
        return seed_reject, None
    record = rows.get(frame)
    if frame not in rows and stride == 2 and rows.get(frame-1) and rows.get(frame+1):
        record = _interpolate(rows[frame-1], rows[frame+1], size)
    if record is None:
        return 'mask_missing', None
    packed, area, box = record
    if area < .2*seed_measure[0]:
        return 'area_below_seed_fifth', None
    head = evidence[member][frame]
    if not np.isfinite(head).all():
        return 'head_unmeasured', None
    if not _contains(packed, head[:2]*scale, size):
        return 'own_head_missing', None
    for rival, heads in evidence.items():
        if rival != member and np.isfinite(heads[frame]).all() and _contains(packed, heads[frame, :2]*scale, size):
            return 'rival_head_covered', None
    base_area, base_head = baseline or seed_measure
    normal_area = area / base_area * (base_head / head[2])**2
    return None, (abs(frame-seed), side, packed, area, box, normal_area)


def _review(arrays, frames, evidence, size, scale, stride, check, *, partial=False):
    accepted, outcomes = {m: {} for m in arrays}, {m: {} for m in arrays}
    seeds = {member: {side: _seed_measurement(seed, rows, member, evidence, size, scale)
                      for side, seed, rows in directions} for member, directions in arrays.items()}
    for frame in frames:
        check()
        for member, directions in arrays.items():
            baseline = seeds[member].get('before', (None, None))[1]
            candidates = [_candidate(frame, side, seed, rows, member, evidence, size, scale, stride,
                                     seeds[member][side], baseline)
                          for side, seed, rows in directions
                          if (frame >= seed if side == 'before' else frame <= seed)
                          and (not partial or frame in rows or (stride == 2 and frame-1 in rows and frame+1 in rows))]
            valid = [item for _, item in candidates if item is not None]
            if valid:
                accepted[member][frame] = min(valid, key=lambda row: row[:2])
            else:
                reasons = [reason for reason, _ in candidates]
                severe = next((r for r in reasons if r in {'rival_head_covered','area_below_seed_fifth','own_head_missing'}), None)
                fallback = 'budget_unmeasured' if partial else 'no_direction_seed'
                outcomes[member][frame] = severe or (reasons[0] if reasons else fallback)
        failures = {}
        for left, right in combinations(accepted, 2):
            a, b = accepted[left].get(frame), accepted[right].get(frame)
            if a is None or b is None:
                continue
            intersection = _BIT_COUNT[np.bitwise_and(a[2], b[2])].sum()
            if intersection / (a[3] + b[3] - intersection) >= .85:
                failures.update({left: 'masks_coincident', right: 'masks_coincident'})
            elif max(a[5], b[5]) > 2*min(a[5], b[5]):
                d1, d2 = abs(np.log(a[5])), abs(np.log(b[5]))
                if abs(d1-d2) < np.log(1.25):
                    failures.update({left: 'area_ratio_drift', right: 'area_ratio_drift'})
                else:
                    failures[left if d1 > d2 else right] = 'area_ratio_drift'
        for member, reason in failures.items():
            del accepted[member][frame]
            outcomes[member][frame] = reason
    return accepted, outcomes


def _summarize(frames, accepted, outcomes, *, partial=False):
    reasons = Counter(outcomes.values())
    spans = []
    for (_, reason), rows in groupby(enumerate(outcomes.items()), key=lambda row: (row[1][0]-row[0], row[1][1])):
        rejected = [frame for _, (frame, _) in rows]
        spans.append(dict(first=rejected[0], end=rejected[-1]+1, reason=reason))
    measured_failures = (frame for frame, reason in outcomes.items() if reason != 'budget_unmeasured')
    for _, rows in groupby(enumerate(measured_failures), key=lambda row: row[1]-row[0]):
        continuous = [frame for _, frame in rows]
        if len(continuous) >= _FAILURE_RUN:
            return dict(state='fallback', reason=outcomes[continuous[0]], trusted=0, candidates=len(accepted),
                        requested=len(frames), rejected=dict(reasons), rejected_spans=spans, sustained_failure=True)
    if partial:
        longest = max((sum(1 for _ in rows) for _, rows in groupby(enumerate(accepted),
                       key=lambda row: row[1]-row[0])), default=0)
        if longest < min(_FAILURE_RUN, len(frames)):
            return dict(state='fallback', reason='insufficient_verified_coverage', trusted=0, candidates=len(accepted),
                        requested=len(frames), rejected=dict(reasons), rejected_spans=spans)
    return dict(state=('partial' if partial else 'accepted') if accepted else 'fallback',
                reason='time_budget' if partial else (None if accepted else next(iter(reasons), 'no_mask')),
                trusted=len(accepted), requested=len(frames), rejected=dict(reasons), rejected_spans=spans)


def _write_track(folder, group, member, frames, accepted, size, source_size, check):
    width, height = size
    scale = np.tile(np.divide(source_size, size), 2)
    masks = np.zeros((len(frames), (width*height+7)//8), np.uint8)
    boxes = np.full((len(frames), 4), np.nan, np.float32)
    trusted = np.zeros(len(frames), bool)
    for index, frame in enumerate(frames):
        if frame in accepted:
            masks[index], boxes[index] = accepted[frame][2], accepted[frame][4]*scale
            trusted[index] = True
    prefix = f'contact-mask-{group}-{member}-'
    with tempfile.NamedTemporaryFile(suffix='.npz', prefix=prefix, dir=folder, delete=False) as temporary:
        staged = Path(temporary.name)
    try:
        check()
        np.savez_compressed(staged, frames=np.asarray(frames, np.int32), masks=masks, trusted=trusted, boxes=boxes,
                            width=width, height=height, source_width=source_size[0], source_height=source_size[1])
        digest = file_hash(staged)
        check()
        path = folder/f'{prefix}{digest[:16]}.npz'
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)
    return dict(path=str(path), sha256=digest, clock='shot_local_30hz', group_id=group, width=width, height=height,
                source_width=source_size[0], source_height=source_size[1], first=frames[0], end=frames[-1]+1,
                frames=len(frames))


def _attempt(predictor, folder, video, source_size, ratio, stride, inputs, check, review_check):
    wanted, boxes, evidence, seeds = inputs
    size = tuple(max(1, round(value*ratio)) for value in source_size)
    scale = np.divide(size, source_size)
    target = np.flatnonzero(wanted).tolist()
    prompts = {frame for values in seeds.values() for frame in values.values()}
    if not target or not prompts:
        return target, size, {}, {member: dict.fromkeys(target, 'no_direction_seed') for member in seeds}, False
    # For strided propagation include each seed and bracket target exposures for interpolation.
    supported = set(target[::stride]) | {target[-1]}
    supported.update(f for f in target if f not in supported and not {f-1,f+1} <= supported)
    frames = sorted(prompts | supported)
    with tempfile.TemporaryDirectory(dir=folder, prefix='contact-mask-frames-') as temporary:
        directory = Path(temporary)
        _prepare_frames(video, directory, frames, size, check)
        arrays, partial = _propagate(predictor, directory, frames, size, scale, wanted, boxes, evidence, seeds, check)
    accepted, outcomes = _review(arrays, target, evidence, size, scale, stride, review_check, partial=partial)
    return target, size, accepted, outcomes, partial


def _schedule(inputs, share):
    # The reference machine measured about 14 exposures per second for one pass.
    # Reserve the bulk of a long shot for the smaller model and strided sequence.
    wanted, _, _, seeds = inputs
    passes = len({side for values in seeds.values() for side in values})
    estimate = 2.+int(wanted.sum())*passes/14.
    portions = (.22, .50, .94) if estimate > .30*share else (.55, .78, .94)
    return zip((1., .5, .5), (1, 1, 2), portions)


def _budget(groups):
    roster = {str(member) for group in groups for member in group['members']}
    return min(240., 120.+30.*max(0, len(roster)-2))


def _measure(manifest, folder, cancel, deadline=None, checkpoint=None):
    import torch

    groups = manifest['contact_groups']
    folder = Path(folder).resolve()
    review_path = folder/'contact-mask-review.json'
    tracks = {str(track['id']): track for track in manifest['tracks']}
    for track in tracks.values():
        track.pop('contact_mask', None)
    budget = _budget(groups)
    started = time.monotonic()
    if deadline is None:
        deadline = started+budget
    source_size = (int(manifest['width']), int(manifest['height']))
    report = dict(schema=1, budget_seconds=budget, clock='shot_local_30hz', groups=[], fallback='keep_existing_tracks')
    predictor = None
    loaded_ratio = 1.

    def check(until=deadline):
        cancel()
        if time.monotonic() >= until:
            raise _BudgetExceeded

    def save_report():
        report['elapsed_seconds'] = round(time.monotonic()-started, 3)
        atomic_json(review_path, report)
        manifest['contact_mask_review'] = str(review_path)
        if checkpoint:
            checkpoint(manifest)

    try:
        check()
        predictor, reason, resources = open_video_predictor(torch, cancel=check)
        report['resources'] = resources
        if predictor is None:
            report['state'] = reason
            return manifest
        for index, group in enumerate(groups):
            check()
            group_started = time.monotonic()
            share = max(0., (deadline-group_started)/(len(groups)-index))
            inputs = _group_inputs(group, tracks, int(manifest['frames']))
            group_id = str(group['id'])
            evidence = dict(id=group_id, attempts=[], tracks={}, requested_ranges=_spans(inputs[0]))
            report['groups'].append(evidence)
            for ratio, stride, portion in _schedule(inputs, share):
                trial_started = time.monotonic()
                until = group_started+portion*share
                review_by = min(group_started+share, until+max(.5, .045*share))
                attempt = dict(scale=ratio, stride=stride, inference_size=int(1024*ratio),
                               remaining_seconds=round(max(0., until-trial_started), 3))
                evidence['attempts'].append(attempt)
                try:
                    if predictor is None or loaded_ratio != ratio:
                        del predictor
                        predictor = None
                        gc.collect()
                        torch.cuda.empty_cache()
                        predictor, reason, _ = open_video_predictor(torch, cancel=lambda: check(until),
                                                                  image_size=int(1024*ratio))
                        if predictor is None:
                            attempt['state'] = reason
                            break
                        loaded_ratio = ratio
                    with (torch.random.fork_rng(devices=[torch.cuda.current_device()]),
                          torch.backends.cudnn.flags(benchmark=False, deterministic=True),
                          torch.inference_mode(), torch.autocast('cuda',dtype=torch.bfloat16)):
                        torch.random.default_generator.manual_seed(0)
                        torch.cuda.manual_seed(0)
                        frames, size, accepted, outcomes, partial = _attempt(predictor, folder, manifest['prepared'],
                            source_size, ratio, stride, inputs, lambda: check(until), lambda: check(review_by))
                except _BudgetExceeded:
                    attempt['state'] = 'time_budget'
                    continue
                except RuntimeError as error:
                    reason = optional_cuda_failure(error)
                    if reason != 'cuda_out_of_memory':
                        raise
                    attempt['state'] = reason
                    gc.collect()
                    torch.cuda.empty_cache()
                    continue
                finally:
                    attempt['elapsed_seconds'] = round(time.monotonic()-trial_started, 3)
                attempt['state'] = 'partial_time_budget' if partial else 'reviewed'
                attempt['tracks'] = {}
                for member, rejects in outcomes.items():
                    chosen = accepted.get(member, {})
                    verdict = _summarize(frames, chosen, rejects, partial=partial)
                    attempt['tracks'][member] = {key: verdict[key] for key in ('state','reason','trusted','rejected')}
                    previous = evidence['tracks'].get(member, {})
                    if verdict.get('sustained_failure'):
                        tracks[member].pop('contact_mask', None)
                        evidence['tracks'][member] = verdict
                    elif verdict['trusted'] > previous.get('trusted', 0):
                        try:
                            tracks[member]['contact_mask'] = _write_track(folder, group_id, member, frames, chosen,
                                size, source_size, lambda: check(review_by))
                        except _BudgetExceeded:
                            verdict.update(state='fallback', reason='time_budget', trusted=0)
                        if verdict['trusted'] or not previous:
                            evidence['tracks'][member] = verdict
                    elif not previous:
                        evidence['tracks'][member] = verdict
                del accepted
                report['state'] = 'partial_budget' if partial else 'measured'
                save_report()
                if not partial:
                    break
            for member in inputs[3]:
                evidence['tracks'].setdefault(member, dict(state='fallback', reason='attempt_budget_or_memory', trusted=0))
            evidence['elapsed_seconds'] = round(time.monotonic()-group_started, 3)
        kept = [row['state'] for group in report['groups'] for row in group['tracks'].values() if row['trusted']]
        report['state'] = 'partial_budget' if 'partial' in kept else 'measured' if kept else 'fallback'
    except InterruptedError:
        raise
    except _BudgetExceeded:
        report['state'] = 'time_budget'
    except (OSError, ValueError, ImportError, RuntimeError) as error:
        report.update(state=optional_cuda_failure(error) or 'predictor_unavailable', detail=str(error))
    finally:
        if predictor is not None:
            del predictor
            gc.collect()
            torch.cuda.empty_cache()
        save_report()
    return manifest


def _wait(process, deadline, cancel):
    try:
        while True:
            cancel()
            remaining = deadline-time.monotonic()
            if remaining <= 0.:
                raise _BudgetExceeded
            try:
                return process.wait(timeout=min(.2, remaining))
            except subprocess.TimeoutExpired:
                continue
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()


def prepare(manifest, folder, runtime, cancel):
    """Attach validated per-track masks. Bound the optional predictor in its own worker."""
    groups = manifest.get('contact_groups', [])
    if not groups:
        return manifest
    cancel()
    started = time.monotonic()
    budget = _budget(groups)
    deadline = started+budget
    folder = Path(folder).resolve()
    report_path = folder/'contact-mask-review.json'
    adopted = {}
    report = dict(schema=1, budget_seconds=budget, clock='shot_local_30hz', groups=[], fallback='keep_existing_tracks')
    with tempfile.TemporaryDirectory(dir=folder, prefix='contact-mask-worker-') as temporary:
        stage = Path(temporary)
        task, result, log = (stage/name for name in ('request.json', 'result.json', 'worker.log'))
        atomic_json(task, manifest)
        watchdog = False
        try:
            with log.open('wb') as stream:
                process = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), str(task), str(result), str(deadline)],
                    stdout=stream, stderr=subprocess.STDOUT, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
                try:
                    code = _wait(process, deadline, cancel)
                except _BudgetExceeded:
                    watchdog = True
                    code = None
            if code:
                with log.open('rb') as stream:
                    stream.seek(max(0, log.stat().st_size-1800))
                    detail = stream.read().decode('utf-8', errors='replace').strip()
                report.update(state='predictor_worker_failed', returncode=code, detail=detail)
            elif result.is_file():
                cancel()
                measured = read_json(result)
                report = read_json(stage/'contact-mask-review.json') or report
                for track in measured['tracks']:
                    if mask := track.get('contact_mask'):
                        staged = Path(mask['path'])
                        if not staged.is_file() or file_hash(staged) != mask.get('sha256'):
                            report.setdefault('invalid_tracks', []).append(str(track['id']))
                            continue
                        path = folder/staged.name
                        staged.replace(path)
                        adopted[str(track['id'])] = dict(mask, path=str(path))
            elif not watchdog:
                report['state'] = 'predictor_worker_failed'
        except InterruptedError:
            raise
        except (OSError, TypeError, KeyError, ValueError) as error:
            report.update(state='predictor_worker_failed', detail=str(error))
        if watchdog:
            report.update(state='time_budget_watchdog', recovered_tracks=sorted(adopted))
    report['worker_elapsed_seconds'] = round(time.monotonic()-started, 3)
    atomic_json(report_path, report)
    for track in manifest['tracks']:
        mask = adopted.get(str(track['id']))
        if mask is None:
            track.pop('contact_mask', None)
        else:
            track['contact_mask'] = mask
    manifest['contact_mask_review'] = str(report_path)
    return manifest


if __name__ == '__main__':
    request, output, expires = sys.argv[1:]
    _measure(read_json(request), Path(output).parent, lambda: None, float(expires),
             checkpoint=lambda result: atomic_json(output, result))
