"""Run the two-person candidate serially and adopt only source-verified poses."""
from dataclasses import dataclass
from itertools import permutations
import math
import time
from pathlib import Path
import sys

import numpy as np

if __package__:
    from . import interaction_runtime, people_contact_groups, people_routing, previs_geometry
    from .people_group_masks import _BIT_COUNT, _head_evidence
    from .storage import atomic_json, file_hash, read_json
else:
    import interaction_runtime, people_contact_groups, people_routing, previs_geometry
    from people_group_masks import _BIT_COUNT, _head_evidence
    from storage import atomic_json, file_hash, read_json


RECEIPT = 'closeint-candidates.json'
CHECKS = ('head_projection', 'mask_identity', 'pelvis_distance', 'estimated_or_rejected', 'root_step')
_EXPECTED = ('双人互动需从两人清晰分开的画面开始', '人物长时间完全离开画面',
             '双人互动需要至少 16 帧', '请先安装双人互动资源', '双人互动资源损坏',
             '双人互动资源清单不匹配', '双人互动需要 NVIDIA 显卡')


def _spans(values):
    edges = np.flatnonzero(np.diff(np.r_[False, values, False]))
    return [[int(a), int(b)] for a, b in edges.reshape(-1, 2)]


def _source_indices(manifest, count):
    rows = int(manifest['frames'])
    values = np.asarray(manifest.get('decoded_source_frames', ()))
    if (values.shape != (rows,) or not np.issubdtype(values.dtype, np.integer)
            or (values < -1).any() or (values >= count).any()
            or (np.diff(values[values >= 0]) < 0).any()):
        raise ValueError('标准人物数据缺少可靠的原曝光对应关系')
    return values.astype(int)


def _median_rows(values, clock, count):
    output = np.full((count, *values.shape[1:]), np.nan)
    for frame in np.unique(clock[clock >= 0]):
        rows = values[clock == frame]
        rows = rows[np.isfinite(rows).all(tuple(range(1, rows.ndim)))]
        if len(rows):
            output[frame] = np.median(rows, axis=0)
    return output


def _witness(manifest, ids, count, clock):
    tracks = {str(r['id']): r for r in manifest['tracks']}
    boxes, heads = [], []
    for ident in ids:
        item = tracks[ident]
        track_boxes, observed = people_contact_groups._track_arrays(item, len(clock))
        width = _head_evidence(item, track_boxes, observed)
        # Crown evidence is stored as (cx, cy, radius). The face fallback
        # already estimates a full width from the independently visible face.
        measured = people_contact_groups._heads(item, len(clock))
        crown = np.isfinite(measured).all(1)
        width[crown, 2] *= 2
        heads.append(_median_rows(width, clock, count))
        boxes.append(_median_rows(np.where(observed[:, None], track_boxes, np.nan), clock, count))
    return np.stack(boxes, axis=1), np.stack(heads, axis=1)


def _iou(a, b, *, smaller=False):
    overlap = np.maximum(0, np.minimum(a[..., 2:], b[..., 2:]) - np.maximum(a[..., :2], b[..., :2])).prod(-1)
    first = (a[..., 2:] - a[..., :2]).prod(-1)
    second = (b[..., 2:] - b[..., :2]).prod(-1)
    denominator = np.minimum(first, second) if smaller else first + second - overlap
    return overlap / np.maximum(denominator, 1.)


def _plan(group, manifest, count, fps, clock):
    ids = tuple(map(str, group['members']))
    if len(ids) != 2 or len(set(ids)) != 2:
        return None, 'contact_group_is_not_pair'
    selected = [track for track in manifest['tracks'] if str(track['id']) in ids]
    if len(selected) != 2:
        return None, 'missing_distinct_tracks'
    route = people_routing.choose(dict(manifest, tracks=selected))
    if route['backend'] != 'INTERACTION':
        return None, route['reason']
    detected = group.get('contact_ranges', ())
    ranges = [[int(clock[a]), int(clock[b-1]) + 1] for a, b in detected
              if 0 <= a < b <= len(clock) and 0 <= clock[a] <= clock[b-1] < count]
    if not ranges:
        return None, 'invalid_contact_ranges'
    before = [group.get('seeds', {}).get(i, {}).get('before') for i in ids]
    if any(i is None or not 0 <= i < len(clock) or clock[i] < 0 for i in before):
        return None, 'missing_separated_entry'
    boxes, heads = _witness(manifest, ids, count, clock)
    separate = (np.isfinite(boxes).all((1, 2)) & (_iou(boxes[:, 0], boxes[:, 1], smaller=True) < .20))
    separate[ranges[0][0]:] = False
    seed = min(int(clock[i]) for i in before)
    needed = max(2, math.ceil(.20 * fps))
    entry = next(([a, b] for a, b in reversed(_spans(separate)) if a <= seed < b and b - a >= needed), None)
    if not entry:
        return None, 'unverified_separated_entry'
    # Include several separate exposures to establish identity and silhouette area.
    first = max(entry[0], entry[1] - max(needed, math.ceil(.50 * fps)))
    head_seeds = np.isfinite(heads[first:entry[1]]).all((1, 2))
    if np.count_nonzero(head_seeds) < min(3, needed):
        return None, 'unverified_seed_heads'
    end = ranges[-1][1]
    if (end - first) * min(fps, 30.) / fps < 16:
        return None, 'pair_segment_too_short'
    return dict(group=str(group['id']), members=list(ids), crop=[first, end],
                seed=[first, entry[1]], contact_ranges=ranges,
                hold_range=[ranges[0][0], end], route=route['reason']), None


def _read_native_clock(manifest, first, end):
    try:
        local = _source_indices(manifest, end-first)
    except (KeyError, ValueError) as exc:
        raise ValueError('双人动作缺少可靠的原曝光对应关系') from exc
    if (local < 0).any() or (np.diff(local) <= 0).any():
        raise ValueError('双人动作曝光对应关系存在重复或缺失')
    return first + local


def _identity_order(witness, native_manifest, samples, seed, count, fps):
    if len(native_manifest['tracks']) != 2:
        raise ValueError('双人跟踪没有返回两名独立人物')
    pair_boxes, _ = _witness(native_manifest, [str(t['id']) for t in native_manifest['tracks']], count, samples)
    first, end = seed
    seed_indices = np.arange(first, min(end, first + math.ceil(.25 * fps)))
    scores = np.empty((2, 2))
    for i in range(2):
        for j in range(2):
            samples_iou = _iou(witness[seed_indices, i], pair_boxes[seed_indices, j])
            good = samples_iou[np.isfinite(samples_iou)]
            scores[i, j] = np.median(good) if len(good) >= 2 else np.nan
    if not np.isfinite(scores).all():
        raise ValueError('双人引擎人物对应缺少可见框')
    options = sorted((float(sum(scores[i, j] for i, j in enumerate(order))), order)
                     for order in permutations(range(2)))
    order = options[-1][1]
    if min(scores[i, j] for i, j in enumerate(order)) < .38 or options[-1][0] - options[0][0] <= .25:
        raise ValueError('双人引擎人物对应不唯一')
    return order, scores


def _crop_command(source, target, first, end, fps):
    import imageio_ffmpeg
    filters = f'trim=start_frame={first}:end_frame={end},settb=AVTB,setpts=N/({fps}*TB)'
    return [imageio_ffmpeg.get_ffmpeg_exe(), '-hide_banner', '-loglevel', 'error', '-y', '-i', str(source),
            '-vf', filters, '-an', '-r', str(fps), '-fps_mode', 'cfr',
            '-frames:v', str(end-first), '-c:v', 'libx264', '-crf', '0', '-bf', '0',
            '-pix_fmt', 'yuv420p', '-threads', '2', str(target)]


def _command(job):
    return [sys.executable, '-X', 'utf8', '-E', '-s', '-B', str(Path(__file__).with_name('video_worker.py')),
            '--job', str(job), '--execute']


def _candidate(folder, root, standard, plan, job, fps, count, clock, child, cancel, notify):
    from tempfile import mkdtemp
    first, end = plan['crop']
    working = folder/'closeint'
    working.mkdir(exist_ok=True)
    attempt = Path(mkdtemp(prefix='pair-', dir=working))
    analysis, recover = attempt/'analysis', attempt/'recover'
    analysis.mkdir()
    recover.mkdir()
    plate = analysis/'pair-input.mp4'
    payload = dict(job, input=str(plate), people_operation='analyze', people_backend='INTERACTION',
                   device='cuda', start_seconds=0., end_seconds=0., people_duration=(end-first)/fps,
                   network_allowed=False, check_runtime=False, detect_hands=False, pair_source_exposures=True)
    manifest = analysis/'people.json'
    try:
        child(_crop_command(folder/'input.mp4', plate, first, end, fps), analysis, root, '双人接触裁剪')
        cancel()
        atomic_json(analysis/'job.json', payload)
        notify('正在做双人互动跟踪')
        child(_command(analysis/'job.json'), analysis, root, '双人互动跟踪')
        cancel()
        detected = read_json(manifest, {})
        if file_hash(plate) != detected['source_sha256']:
            raise ValueError('双人互动分析不属于本次接触截取')
        frames = _read_native_clock(detected, first, end)
        boxes, _ = _witness(standard, plan['members'], count, clock)
        assignment, scores = _identity_order(boxes, detected, frames, plan['seed'], count, fps)
        payload.update(people_operation='recover', people_ids=['1', '2'], people_manifest=str(manifest),
                       people_manifest_sha256=file_hash(manifest))
        atomic_json(recover/'job.json', payload)
        notify('正在做双人互动恢复')
        child(_command(recover/'job.json'), recover, root, '双人互动恢复')
        cancel()
        pair = recover/'interaction/pair-contact.npz'
        rejected = recover/'interaction/pair-repaired.json'
        tracking = Path(detected['interaction_tracking'])
        masks = Path(read_json(tracking, {})['masks'])
        files = dict(pair=pair, rejected=rejected, masks=masks, manifest=manifest)
        hashes = {name: file_hash(path) for name, path in files.items()}
    except InterruptedError:
        raise
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        messages = [str((read_json(directory/'result.json', {}) or {}).get('message', ''))
                    for directory in (recover, analysis)]
        reason = next((m for m in messages if m.startswith(_EXPECTED)), str(exc))
        return dict(plan, state='fallback', reason=reason, attempt=str(attempt))
    return dict(plan, state='ready', clock='encoder_input_index', exposures=frames.tolist(), assignment=list(assignment),
                seed_iou=scores.tolist(), size=[detected['width'], detected['height']],
                paths={name: str(path) for name, path in files.items()}, hashes=hashes)


def _window(plan, standard, fps, count):
    """Experimental contiguous prefix. Keep identity seeds, exploration and later visible arms."""
    visible = np.zeros(count,bool)
    clock = _source_indices(standard,count)
    for track in standard['tracks']:
        if str(track['id']) not in plan['members']:
            continue
        if not track.get('pose_observations'):
            return plan
        with np.load(track['pose_observations'],allow_pickle=False) as archive:
            scores = archive['keypoints'][:,5:11,2]
        if scores.shape != (len(clock),6):
            return plan
        for side in (0,1):
            admitted = (scores[:,side::2]>=.65).all(1) & (clock>=0)
            visible[clock[admitted]] = True
    first,last = plan['crop']
    lo = plan['hold_range'][0]
    active = np.flatnonzero(visible[lo:last])
    horizon = max(lo+math.ceil(2.*fps),first+math.ceil(16*fps/min(30.,fps)),
                  lo+int(active[-1])+1+math.ceil(.5*fps) if len(active) else lo)
    if horizon >= last:
        return plan
    ranges = [[a,min(b,horizon)] for a,b in plan['contact_ranges'] if a<horizon]
    return dict(plan,full_crop=plan['crop'],crop=[first,horizon],contact_ranges=ranges,
                hold_range=[lo,ranges[-1][1]],window_policy='entry_plus_visible_arms')


def run_for_shot(folder, root, job, fps, count, child, *, cancel=lambda: None, notify=lambda message: None):
    """Run under the existing exclusive runtime after standard shot analysis/body."""
    folder, root = Path(folder), Path(root)
    standard = read_json(folder/'people.json', {}) or {}
    candidates = []
    started = time.monotonic()
    receipt = dict(schema=1, state='fallback', fallbacks=[], candidates=candidates,
                   contact_arm_evidence=job.get('contact_arm_evidence',True), windows=[])
    try:
        groups = standard.get('contact_groups', ())
        if job.get('fast_mode') or job.get('closeint_contact_enabled') is False:
            receipt['reason'] = 'disabled'
        elif not any(len(g.get('members', ())) == 2 for g in groups):
            receipt['reason'] = 'no_pair_contact_group'
        elif job.get('device','cuda') != 'cuda' or not interaction_runtime.available():
            receipt['reason'] = 'interaction_unavailable'
        else:
            clock = _source_indices(standard, count)
            for group in groups:
                cancel()
                plan, reason = _plan(group, standard, count, fps, clock)
                if not plan:
                    receipt['fallbacks'].append(dict(group=group['id'], reason=reason))
                    continue
                if (standard.get('pose_sampling') or {}).get('mode')=='WINDOW':
                    plan = _window(plan,standard,fps,count)
                begin = time.monotonic()
                result = _candidate(folder, root, standard, plan, job, fps, count, clock, child, cancel, notify)
                receipt['windows'].append(dict(group=plan['group'],crop=plan['crop'],
                    full_crop=plan.get('full_crop',plan['crop']),state=result['state'],
                    output_person_frames=2*len(result.get('exposures',())),elapsed_s=round(time.monotonic()-begin,3)))
                (candidates if result['state'] == 'ready' else receipt['fallbacks']).append(result)
            if candidates:
                receipt.update(state='ready', standard_sha256=file_hash(folder/'people.json'))
    except InterruptedError:
        raise
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        receipt['reason'] = str(exc)
    cancel()
    receipt['elapsed_s'] = round(time.monotonic()-started,3)
    atomic_json(folder/RECEIPT, receipt)
    return receipt


def _mask_identity(packed, heads, seed, size, cancel):
    width, height = map(int, size)
    n = len(heads)
    if packed.shape != (n, 2, (width * height + 7)//8) or packed.dtype != np.uint8:
        raise ValueError('双人掩膜与候选时间或尺寸不一致')
    head_known = (np.isfinite(heads).all(-1) & (heads[:, :, 2] > 0)
                  & (heads[:, :, :2] >= 0).all(-1) & (heads[:, :, :2] < size).all(-1))
    member_ok = head_known.copy()
    area, coincident = np.zeros((n, 2)), np.zeros(n, bool)
    for i, bits in enumerate(packed):
        cancel()
        area[i] = _BIT_COUNT[bits].sum(axis=1)
        common = _BIT_COUNT[bits[0] & bits[1]].sum()
        coincident[i] = common >= .85 * max(1., area[i].sum()-common)
        for j in np.flatnonzero(head_known[i]):
            x, y = np.minimum(np.rint(heads[i, j, :2]).astype(int), [width-1, height-1])
            position = y * width + x
            flag = int(1 << (7 - position % 8))
            member_ok[i, j] &= bool(bits[j, position//8] & flag)
            member_ok[i, 1-j] &= not bool(bits[1-j, position//8] & flag)
    with np.errstate(divide='ignore', invalid='ignore'):
        area_scaled = area / heads[:, :, 2]**2
        ratios = area_scaled[:, 0] / area_scaled[:, 1]
    clean_seed = seed & member_ok.all(1) & ~coincident & np.isfinite(ratios) & (ratios > 0.)
    if clean_seed.sum() < 3:
        raise ValueError('双人掩膜分开段缺少可信头部种子')
    seed_raw = np.median(area[clean_seed], axis=0)
    baseline = np.median(ratios[clean_seed])
    ratios_ok = np.isfinite(ratios) & (ratios >= .5 * baseline) & (ratios <= 2. * baseline)
    valid = (member_ok & (area >= .20 * seed_raw) & ~coincident[:, None] & ratios_ok[:, None]
             & head_known.all(1)[:, None])
    return valid, clean_seed, ratios, float(baseline)


def _adopt(frames, checks, ranges, fps, ids):
    start, end = ranges[0][0], ranges[-1][1]
    selected = np.zeros(end-start, bool)
    valid = checks.all((1, 2))
    inside = (start <= frames) & (frames < end)
    selected[frames[inside]-start] = valid[inside]
    threshold = math.ceil(.5 * fps)
    long_failure = next(((a+start, b+start) for a, b in _spans(~selected) if b-a >= threshold), None)
    cutoff = long_failure[0] if long_failure is not None else None
    usable = np.zeros(len(frames), bool)
    for a,b in ranges:
        usable |= (frames >= a) & (frames < b)
    usable &= valid
    if cutoff is not None:
        usable &= frames < cutoff
    failures = np.arange(start,end)[~selected]
    def reasons(frame):
        row = np.searchsorted(frames, frame)
        if row == len(frames) or frames[row] != frame:
            return ['missing_exposure']
        return [name + ':' + ','.join(ids[j] for j in np.flatnonzero(~checks[row,:,i]))
                for i,name in enumerate(CHECKS) if not checks[row,:,i].all()]
    first = int(failures[0]) if len(failures) else None
    adopted = np.zeros(end-start, bool)
    adopted[frames[usable]-start] = True
    return usable, dict(adopted=[[a+start,b+start] for a,b in _spans(adopted)],
        first_rejection=None if first is None else dict(frame=first, reasons=reasons(first)),
        hold_first=cutoff, hold_confirmed=None if cutoff is None else cutoff+threshold-1,
        hold_reasons=[] if cutoff is None else reasons(cutoff),
        failure_span=None if long_failure is None else list(long_failure),
        transition_frames=math.ceil(.25 * fps), clock='shot_exposure_zero_based_end_exclusive')


@dataclass(frozen=True)
class CheckedPair:
    exposures: np.ndarray
    local: np.ndarray
    used: np.ndarray
    checks: np.ndarray
    report: dict
    arm_constraints: tuple = ()


def check_candidate(candidate, manifest, count, fps, pelvis, cancel=lambda: None, *, collect_arms=False):
    """Five independent native exposure checks. Pelvis is measured in previs metres."""
    path = {name: Path(value) for name, value in candidate['paths'].items()}
    for name, digest in candidate['hashes'].items():
        cancel()
        if file_hash(path[name]) != digest:
            raise ValueError(f'双人互动候选数据变化：{name}')
    frames = np.asarray(candidate['exposures'], int)
    order = tuple(map(int, candidate['assignment']))
    ids = list(map(str, candidate['members']))
    if (frames.ndim != 1 or len(frames) < 2 or (np.diff(frames) <= 0).any()
            or frames[0] < 0 or frames[-1] >= count or sorted(order) != [0, 1]):
        raise ValueError('双人互动候选的曝光或身份无效')
    clock = _source_indices(manifest, count)
    _, heads = _witness(manifest, ids, count, clock)
    size = np.asarray(candidate['size'], int)
    source_size = np.asarray([manifest['width'],manifest['height']], int)
    if not np.array_equal(size,source_size):
        raise ValueError('双人互动与标准识别的原片画幅不同')
    with np.load(path['pair'], allow_pickle=False) as data:
        local = np.asarray(data['pred_rotmat'][:, order, :22], float)
        root = np.asarray(data['pred_cam_t'][:, order], float)
        joints = np.asarray(data['pred_joints'][:, order], float) + root[:,:,None]
        point = joints[:,:,17]
        focal = data['focal_length'][:, order]
        estimated = np.asarray(data['estimated'], bool).copy()
    n = len(frames)
    if (local.shape != (n,2,22,3,3) or root.shape != (n,2,3) or focal.shape != (n,2)
            or estimated.shape != (n,) or np.shape(pelvis) != (count,2,3)):
        raise ValueError('双人互动候选与曝光数量不一致')
    with np.errstate(divide='ignore', invalid='ignore'):
        uv = point[:,:,:2] * (focal/point[:,:,2])[:,:,None] + size*.5
        head_error = np.linalg.norm(uv-heads[frames,:,:2],axis=-1) / heads[frames,:,2]
    projected = np.isfinite(head_error) & (head_error<=1.) & (point[:,:,2]>.05)
    a,b = candidate['seed']
    with np.load(path['masks'], allow_pickle=False) as data:
        packed = data['packed'][:, order]
        mask, seeds, _, ratio_seed = _mask_identity(packed, heads[frames],
            (frames>=a)&(frames<b), size, cancel)
    start,end = candidate['hold_range']
    distance = np.linalg.norm(pelvis[frames,0]-pelvis[frames,1],axis=1)
    hold = (frames>=start)&(frames<end)
    pelvis_ok = ~hold | (np.isfinite(distance)&(distance<=.8))
    for first,last,*_ in read_json(path['rejected'])['rejected']:
        if not 0 <= first < last <= n:
            raise ValueError('双人互动拒绝区间越界')
        estimated[first:last] = True
    relative = local[1:,:,0] @ local[:-1,:,0].swapaxes(-1,-2)
    rot = np.degrees(np.arccos(np.clip((np.trace(relative,axis1=-2,axis2=-1)-1.)*.5,-1.,1.)))
    step = np.linalg.norm(np.diff(root,axis=0),axis=-1)
    orthogonal = np.abs(local @ local.swapaxes(-1,-2)-np.eye(3)).max((2,3,4)) < .02
    orientation = np.linalg.det(np.where(np.isfinite(local),local,0.)).min(2)>.98
    joints_ok = orthogonal & orientation
    jumps = np.vstack((np.ones((1,2),bool), (np.diff(frames)[:,None]==1) & (step<=.3) & (rot<=45.)))
    jumps &= joints_ok & np.isfinite(root).all(-1)
    repeated = lambda x: np.broadcast_to(np.asarray(x)[:,None], (n,2))
    checks = np.stack((projected,mask,repeated(pelvis_ok),repeated(~estimated),jumps),axis=-1)
    used,report = _adopt(frames,checks,candidate['contact_ranges'],fps,ids)
    report.update(group=candidate['group'], members=ids, source_clock=candidate['clock'],
        mask_seed_exposures=frames[seeds].tolist(), mask_area_ratio_seed=ratio_seed,
        checked_exposures=n, used_exposures=int(used.sum()),
        checks_failed={k:int((~checks[:,:,j].all(1)&hold).sum()) for j,k in enumerate(CHECKS)},
        limits=dict(head_width='crown radius times 2 or independent face width', pelvis_m=.8,
                    root_step_m=.3, root_step_deg=45., mask_ratio=2.))
    arms = ()
    if collect_arms and used.any():
        try:
            if __package__:
                from .previs_contact_arm_evidence import constraints
            else:
                from previs_contact_arm_evidence import constraints
            with np.errstate(divide='ignore',invalid='ignore'):
                uv = joints[...,:2]*focal[:,:,None,None]/joints[...,2:]+size*.5
                uv[joints[...,2] <= .05] = np.nan
            arms,summary = constraints(manifest,ids,frames,used,uv,packed,count,fps)
            report.update(summary)
        except (OSError,ValueError,IndexError,KeyError) as exc:
            report['arm_fallback'] = str(exc)
    return CheckedPair(frames,local,used,checks,report,tuple(arms))


def _transition(base, target, weight):
    from scipy.spatial.transform import Rotation
    flat = base.reshape(-1,3,3)
    reference = Rotation.from_matrix(flat)
    goal = Rotation.from_matrix(target.reshape(-1,3,3))
    delta = (goal * reference.inv()).as_rotvec() * weight
    return (Rotation.from_rotvec(delta) * reference).as_matrix().reshape(base.shape)


def _blend(baseline, pose_ids, candidate, trusted, fps):
    """A brief drop may recover, but only accepted poses enter the blend."""
    value = baseline.copy()
    fade = max(1,math.ceil(.25*fps))
    base_frame = {int(frame):i for i,frame in enumerate(pose_ids)}
    accepted = {int(frame):candidate[j] for j,frame in enumerate(trusted)}
    if not accepted:
        return value, []
    changed = np.zeros(len(pose_ids),bool)
    exit_frame, exit_pose, entrance, start_pose = None, None, None, None
    for frame in range(min(accepted), max(accepted)+fade+1):
        i = base_frame.get(frame)
        if i is None:
            exit_frame, exit_pose, entrance, start_pose = None, None, None, None
            continue
        incoming = accepted.get(frame)
        carry = baseline[i]
        if exit_frame is not None and frame-exit_frame <= fade:
            fraction = max(0.,1.-(frame-exit_frame)/fade)
            carry = _transition(carry,exit_pose,fraction*fraction*(3.-2.*fraction))
        if incoming is not None:
            if entrance is None:
                entrance,start_pose = frame, carry.copy()
            alpha = min(1.,(frame-entrance+1)/fade)
            # Start a new isolated accepted section from the prior hold blend.
            source = start_pose if frame-entrance<fade and exit_frame is not None else baseline[i]
            value[i] = _transition(source,incoming,alpha*alpha*(3.-2.*alpha))
            changed[i] = True
        else:
            if entrance is not None:
                previous = base_frame[frame-1]
                exit_frame,exit_pose = frame-1,value[previous].copy()
                entrance,start_pose = None,None
                fraction = 1.-1./fade
                carry = _transition(baseline[i],exit_pose,fraction*fraction*(3.-2.*fraction))
            value[i] = carry
            changed[i] = exit_frame is not None and frame-exit_frame < fade
    return value, np.flatnonzero(changed).tolist()


def apply(world, cameras, manifest, groups, folder, fps, *, cancel=lambda: None):
    """Adopt locally solved joint orientations under the already fitted shot camera."""
    folder = Path(folder)
    receipt = read_json(folder/RECEIPT,{}) or {}
    report = dict(state='fallback', groups=[], adopted=0, fallbacks=receipt.get('fallbacks',[]),
                  direct_rotation_exposures=0, arm_constraints=0,
                  accounting='adopted means pair gate only; final arm contribution is in octap_contact_arm_links')
    if receipt.get('state') != 'ready' or not receipt.get('candidates'):
        return world, groups, dict(report,reason=receipt.get('reason','no_pair_candidate'))
    if file_hash(folder/'people.json') != receipt['standard_sha256']:
        return world, groups, dict(report,reason='standard_manifest_changed')
    result, resolved = [dict(row) for row in world], [dict(group) for group in groups]
    by_person = {}
    for i,actor in enumerate(result):
        by_person.setdefault(str(actor['person_id']),[]).append(i)
    by_group = {str(group['id']):group for group in resolved}
    count = len(cameras)
    for candidate in receipt['candidates']:
        cancel()
        gid = str(candidate['group'])
        ids = list(map(str,candidate['members']))
        if (gid not in by_group or set(ids) != set(map(str,by_group[gid].get('tracks') or by_group[gid]['members']))
                or any(len(by_person.get(ident,())) != 1 for ident in ids)):
            report['groups'].append(dict(group=gid,state='fallback',reason='missing_distinct_world_tracks'))
            continue
        slots = [by_person[ident][0] for ident in ids]
        pelvis = np.full((count,2,3),np.nan)
        for p,i in enumerate(slots):
            row = result[i]
            pelvis[row['indices'],p] = row['root_positions']
        try:
            group = by_group[gid]
            constructed = group.get('construction_ranges',())
            checked = check_candidate(candidate,manifest,count,fps,pelvis,cancel,
                collect_arms=bool(constructed and receipt.get('contact_arm_evidence',True)))
            chosen = checked.exposures[checked.used]
            if not len(chosen):
                report['groups'].append(dict(checked.report,state='fallback'))
                continue
            from_cv = cameras[chosen,:3,:3] @ np.diag([1.,-1.,-1.])
            updates = []
            actual = set()
            for p,i in enumerate(slots):
                actor = result[i]
                local = checked.local[checked.used,p]
                pose = local.copy()
                for j in range(1,22):
                    pose[:,j] = pose[:,previs_geometry.PARENTS[j]] @ local[:,j]
                pose = from_cv[:,None] @ pose
                baseline = actor['world_rotations']
                values,changed = _blend(baseline[:,:22],actor['indices'],pose,chosen,fps)
                updated = baseline.copy()
                updated[:,:22] = values
                owned = np.zeros(len(actor['indices']),bool)
                for first,end in (*group.get('transition_ranges',()),*constructed):
                    owned |= (actor['indices']>=first)&(actor['indices']<end)
                updated[owned] = baseline[owned]
                changed_pose = np.abs(updated[:,:22]-baseline[:,:22]).max((1,2,3)) > 1.e-6
                actual.update(map(int,actor['indices'][changed_pose]))
                for j in range(22,baseline.shape[1]):
                    parent = previs_geometry.PARENTS[j]
                    indices = np.asarray(changed,dtype=int)
                    active = indices[~owned[indices]]
                    relative = baseline[active,parent].swapaxes(-1,-2) @ baseline[active,j]
                    updated[active,j] = updated[active,parent] @ relative
                updates.append(updated)
            for i,update in zip(slots,updates):
                result[i]['world_rotations'] = update
            by_group[gid]['closeint_ranges'] = checked.report['adopted']
            by_group[gid]['closeint_hold_first'] = checked.report['hold_first']
            by_group[gid]['closeint_last_trusted'] = int(chosen[-1])
            arms = [row for row in checked.arm_constraints if
                    any(lo<=row['frame']<hi for lo,hi in constructed)]
            if arms:
                by_group[gid]['arm_constraints'] = arms
            checked.report['direct_rotation_ticks'] = sorted(actual)
            checked.report['constructed_arm_inputs'] = len(arms)
            report['direct_rotation_exposures'] += len(actual)
            report['arm_constraints'] += len(arms)
            report['adopted'] += len(chosen)
            report['groups'].append(dict(checked.report,state='adopted'))
        except InterruptedError:
            raise
        except (OSError, KeyError, ValueError, IndexError, FloatingPointError, np.linalg.LinAlgError) as exc:
            report['groups'].append(dict(group=gid,state='fallback',reason=str(exc)))
    if report['adopted']:
        report['state'] = 'adopted'
        return result,resolved,report
    return world,groups,report
