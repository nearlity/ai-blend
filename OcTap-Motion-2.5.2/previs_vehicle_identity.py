"""Reconcile marked exterior vehicles using their masked views and visible body components."""

import gc
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

COMPONENT_PROMPT = (
    'Examine only the same main road vehicle in these cropped movie frames. Read actual markings and inspect the '
    'physical body, not the occupational role or surroundings. Reply only JSON with keys "marking" (legible '
    'agency or word, or unknown), "cargo" (open_bed/covered_bed/enclosed_rear/trunk/unknown), "near_end" '
    '(rear/front/side/unknown), "nose_side" (left/right/center/unknown), "body" '
    '(pickup/sedan/suv/van/truck/bus/unknown), "features" (short literal visible evidence). '
    'A low cargo-bed rail behind a separate cab and a tailgate with vertical lamps are different from an SUV '
    'liftgate with rear glass. Use unknown for occluded evidence. Only transcribe markings if readable.'
)


def _views(tracks):
    """Join disjoint tracklets only when they occupy the same exterior silhouette."""
    active = []
    for track in tracks:
        valid = [
            r
            for r in track.get('views', ())
            if 'frame' in r
            and len(r.get('box', ())) == 4
            and np.all(np.isfinite(r['box']))
            and r['box'][2] > r['box'][0]
            and r['box'][3] > r['box'][1]
        ]
        if valid:
            active.append(sorted(valid, key=lambda r: r['frame']))
    if not active:
        return []
    active.sort(key=lambda rows: len(rows), reverse=True)
    rows = list(active[0])
    for other in active[1:]:
        if other[-1]['frame'] < rows[0]['frame']:
            a, b = other[-1], rows[0]
        elif other[0]['frame'] > rows[-1]['frame']:
            a, b = rows[-1], other[0]
        else:
            return []
        x, y, xx, yy = a['box']
        u, v, uu, vv = b['box']
        overlap = max(0, min(xx, uu) - max(x, u)) * max(0, min(yy, vv) - max(y, v))
        if overlap < 0.45 * min((xx - x) * (yy - y), (uu - u) * (vv - v)):
            return []
        rows = sorted(rows + other, key=lambda row: row['frame'])
    return rows if len(rows) >= 3 else []


def _samples(shot, rows):
    if not rows:
        return []
    indices = sorted({min(len(rows) - 1, i * len(rows) // 10) for i in (2, 5, 8)})
    return [
        {'frame': shot['first'] + rows[i]['frame'], 'box': rows[i]['box'], 'outline': rows[i].get('outline', [])}
        for i in indices
    ]


def _pixels(cap, sample):
    import cv2

    cap.set(cv2.CAP_PROP_POS_FRAMES, sample['frame'])
    ok, image = cap.read()
    if not ok:
        return None
    h, w = image.shape[:2]
    x, y, xx, yy = map(int, sample['box'])
    px = round((xx - x) * 0.06)
    py = round((yy - y) * 0.06)
    left, top = max(0, x - px), max(0, y - py)
    crop = image[top : min(h, yy + py), left : min(w, xx + px)]
    if not crop.size:
        return None
    return crop, left, top


def observe_components(request, cap, ask):
    """Runs in the existing optional Qwen worker with the model already loaded."""
    import cv2
    from PIL import Image

    shots = []
    for row in request['shots']:
        pics = []
        for sample in row['samples']:
            got = _pixels(cap, sample)
            if got is not None:
                im = Image.fromarray(cv2.cvtColor(got[0], cv2.COLOR_BGR2RGB))
                im.thumbnail((560, 448), Image.Resampling.LANCZOS)
                pics.append(im)
        answer = ask(pics, COMPONENT_PROMPT, 230) if pics else {}
        shots.append({'shot': row['shot'], 'components': answer if isinstance(answer, dict) else {}})
    return {'state': 'observed', 'shots': shots}


def _rear_axis(cap, sample):
    """Position of the tail panel between two lamps, relative to the visible body."""
    import cv2

    got = _pixels(cap, sample)
    if got is None or len(sample.get('outline', ())) < 3:
        return None
    crop, left, top = got
    mask = np.zeros(crop.shape[:2], np.uint8)
    cv2.fillPoly(mask, [np.int32(np.asarray(sample['outline']) - [left, top])], 1)
    x, y, xx, yy = sample['box']
    bw, bh = xx - x, yy - y
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    h, s, v = hsv.transpose(2, 0, 1)
    red = ((h < 9) | (h > 172)) & (s > 95) & (v > 53) & (mask != 0)
    n, _lab, stats, centers = cv2.connectedComponentsWithStats(red.astype(np.uint8))
    lamps = []
    for j in range(1, n):
        l, t, w, hh, area = stats[j]
        u, z = centers[j]
        u = (u + left - x) / bw
        z = (z + top - y) / bh
        if not (
            0.22 < z < 0.85
            and area >= max(4, 0.00035 * bw * bh)
            and 0.12 < w / max(1, hh) < 2.8
            and area < 0.05 * bw * bh
        ):
            continue
        near = np.s_[max(0, t - hh) : t + 2 * hh, max(0, l - w) : l + 2 * w]
        if ((s[near] < 80) & (v[near] > 45) & (mask[near] > 0)).mean() > 0.14:
            lamps.append((u, z, area))
    pairs = [
        (min(a[2], b[2]), (a[0] + b[0]) / 2)
        for i, a in enumerate(lamps)
        for b in lamps[i + 1 :]
        if abs(a[0] - b[0]) > 0.20 and abs(a[1] - b[1]) < 0.18 and min(a[2], b[2]) > 0.04 * max(a[2], b[2])
    ]
    if pairs:
        return max(pairs)[1]
    # A tailgate can be cut off at the image edge. On a striped body the side
    # paint leads toward the cab; the lone tall lamp marks the back corner.
    blue = (h >= 94) & (h <= 120) & (s > 110) & (v > 53) & (mask != 0)
    if lamps and blue.sum() > 0.025 * max(1, np.count_nonzero(mask)):
        lamp = max(lamps, key=lambda item: item[2])
        bx = (float(np.median(np.where(blue)[1])) + left - x) / bw
        if abs(bx - lamp[0]) > 0.16:
            return 0.70 if bx < lamp[0] else 0.30
    return None


def _door(view, row, rows, width):
    actions = ' '.join(
        a for p in row.get('subjects', ()) for a in p.get('actions', ()) if isinstance(a, str)
    ).lower()
    closing = re.search(
        r'\bclos(?:e[sd]?|ing)\s+(?:(?:the|a|car|truck|vehicle|driver.s|side)\s+){0,3}door\b', actions
    )
    opening = re.search(
        r'\bopen(?:s|ed|ing)?\s+(?:(?:the|a|car|truck|vehicle|driver.s|side)\s+){0,3}door\b', actions
    )
    if not width or len(rows) < 5 or not (closing or opening):
        return
    boxes = np.asarray([r['box'] for r in rows])
    edges = boxes[:, [0, 2]] / width
    spread = np.ptp(edges, axis=0)
    stable = int(np.argmin(spread))
    mobile = 1 - stable
    if spread[stable] > 0.045 or spread[mobile] < 0.085:
        return
    size = edges[:, 1] - edges[:, 0]
    n = max(1, len(size) // 5)
    peak = np.argmax(size)
    if closing and peak < len(size) - n and size[peak] - np.median(size[-n:]) > 0.085:
        view['door'] = 'closing'
    elif opening and np.median(size[-n:]) - np.median(size[:n]) > 0.085:
        view['door'] = 'opening'


def _agency(row, detail):
    if re.search(r'\b(sheriff|police|patrol)\b', str(detail.get('marking', '')), re.IGNORECASE):
        return True
    marked_vehicle = (
        r"\b(?:sheriff(?:'s)?|police|patrol)\s+(?:marked\s+)?(?:car|truck|vehicle|sedan|pickup|van|suv)\b"
    )
    return any(
        re.search(marked_vehicle, entity.get('description', ''), re.IGNORECASE) for entity in row.get('entities', ())
    )


def _paint(rows, k):
    samples = [r['appearance'][k] for r in rows if k in r.get('appearance', {})]
    return np.median(samples, axis=0) if len(samples) >= 2 else None


def _stripe_hue(rows):
    blue = _paint(rows, 'blue_paint')
    if blue is None or np.ptp(blue) < 0.1:
        return None
    # Remove the neutral reflection from glossy paint before comparing its hue.
    return (blue - blue.min()) / np.ptp(blue)


def _component_cache(request, folder, root, cancel, cuda_scope=None):
    if __package__:
        from .previs_semantics import component_path
        from .compute_devices import apply_cuda_scope
    else:
        from previs_semantics import component_path
        from compute_devices import apply_cuda_scope
    component = component_path(root or Path(sys.executable).resolve().parents[2])
    digest = hashlib.sha256(
        json.dumps([COMPONENT_PROMPT, request], sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()
    cache = Path(folder) / 'vehicle-identity'
    cache.mkdir(parents=True, exist_ok=True)
    dest = cache / (digest + '.json')
    if dest.is_file():
        try:
            result = json.loads(dest.read_bytes())
            if result.get('state') == 'observed':
                return result
        except (ValueError, OSError):
            pass
    if not (component / 'model' / 'config.json').is_file():
        return {'state': 'unavailable', 'reason': 'component-missing'}
    # The preceding in-process detector uses PyTorch's caching allocator. Its
    # finished inference can still occupy VRAM needed by the independent VLM.
    torch = sys.modules.get('torch')
    if torch is not None and torch.cuda.is_initialized():
        gc.collect()
        torch.cuda.empty_cache()
    with tempfile.TemporaryDirectory(dir=cache) as path:
        work = Path(path)
        (work / 'input.json').write_text(json.dumps(request, ensure_ascii=False), 'utf8')
        command = [
            sys.executable,
            '-I',
            '-B',
            '-X',
            'utf8',
            str(Path(__file__).with_name('previs_semantics_model.py')),
            str(component),
            str(work),
        ]
        environment = os.environ.copy()
        if cuda_scope is not None:
            apply_cuda_scope(environment, cuda_scope)
        try:
            proc = subprocess.Popen(
                command, cwd=work, env=environment, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0)
            )
        except OSError:
            return {'state': 'unavailable', 'reason': 'component-runtime'}
        start = time.monotonic()
        try:
            while proc.poll() is None:
                cancel()
                if time.monotonic() - start > 120 + 55 * len(request['shots']):
                    return {'state': 'unavailable', 'reason': 'timeout'}
                time.sleep(0.2)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
        try:
            result = json.loads((work / 'observations.json').read_bytes())
        except (OSError, ValueError):
            return {'state': 'unavailable', 'reason': 'incomplete-output', 'returncode': proc.returncode}
        if result.get('state') != 'observed':
            return result
        temp = work / 'verified.json'
        temp.write_text(json.dumps(result, ensure_ascii=False), 'utf8')
        os.replace(temp, dest)
        return result


def refine_vehicle_identity(data, observations, tracks, folder, root, cancel, *, cuda_scope=None):
    """Return enriched shot observations without changing cached detections or interior shots."""
    rows = {str(s['id']): _views(tracks.get(str(s['id']), [])) for s in data.get('shots', ())}
    rows = {k: v for k, v in rows.items() if v}
    if not rows or not data.get('source'):
        return observations
    shots = {str(s['id']): s for s in data['shots']}
    request = {
        'kind': 'vehicle_components',
        'source': data.get('source', ''),
        'source_sha256': data.get('source_sha256', ''),
        'shots': [{'shot': k, 'samples': _samples(shots[k], v)} for k, v in rows.items()],
    }
    sem = ({'state': 'fast_mode'} if data.get('fast_mode')
           else _component_cache(request, folder, root, cancel, cuda_scope))
    data['vehicle_component_review'] = {k: v for k, v in sem.items() if k != 'shots'}
    detail = {r['shot']: r.get('components', {}) for r in sem.get('shots', ())}
    data['vehicle_component_review']['observed_shots'] = [k for k, v in detail.items() if v]
    import cv2

    cap = cv2.VideoCapture(str(request['source']))
    axes = {}
    try:
        for r in request['shots']:
            cancel()
            vals = (
                [v for sample in r['samples'] if (v := _rear_axis(cap, sample)) is not None]
                if cap.isOpened()
                else []
            )
            if len(vals) >= 2:
                axes[r['shot']] = float(np.median(vals))
    finally:
        cap.release()
    result = _reconcile(observations, rows, detail, axes, data.get('width', 0))
    _match_driveway_vehicles(data, result, rows, detail)
    for k, views in rows.items():
        if _moving_against_background(shots[k], views, data.get('fps', 0)):
            result[k]['vehicle_view']['travel'] = 'moving'
    return result


def _moving_against_background(shot, views, fps):
    motors = [track for track in shot.get('object_tracks', ()) if track.get('category') == 'vehicle']
    if len(motors) != 1 or motors[0].get('motion') != 'moving' or len(views) < 5 or fps <= 0:
        return False
    samples = motors[0].get('samples', ())
    measured = [s for s in samples if s.get('residual_delta') is not None and s.get('background_delta') is not None]
    if len(measured) < max(5, .55 * (len(samples) - 1), .45 * fps):
        return False
    residuals = np.asarray([s['residual_delta'] for s in measured])
    background = np.asarray([s['background_delta'] for s in measured])
    widths = np.asarray([v['box'][2] - v['box'][0] for v in views])
    # Two independent measurements must agree: coherent body flow after camera
    # compensation, and a substantial change in the segmented body's footprint.
    displacement = np.linalg.norm(residuals.sum(axis=0))
    directed = np.linalg.norm(residuals, axis=1).sum()
    n = max(2, len(widths) // 5)
    first, last = np.median(widths[:n]), np.median(widths[-n:])
    return (displacement > .18 * np.median(widths) and displacement > .7 * directed
            and displacement > 2 * np.linalg.norm(background.sum(axis=0))
            and max(first, last) > 1.35 * min(first, last))


def _match_driveway_vehicles(data, observations, rows, details):
    plan = data.get('scene_continuity') or {}
    places = {str(v['shot']): v.get('place') for v in plan.get('views', ())}
    comparisons = [set(map(str, r['shots'])) for r in (plan.get('performance_candidates') or {}).get('comparisons', ())
                   if r.get('same_place') == 'yes']

    def landmarks(k):
        return set(observations[k].get('layout', {}).get('landmarks', ()))

    def same_residence(a, b):
        shared = landmarks(a) & landmarks(b)
        if not shared.intersection({'house', 'garage', 'driveway', 'residence'}):
            return False
        return ((places.get(a) and places.get(a) == places.get(b))
                or any({a, b} <= group for group in comparisons)
                or {'house', 'garage'} <= shared and bool(shared & {'fence', 'driveway', 'porch'}))

    paints = {k: _paint(views, 'body_paint') for k, views in rows.items()}
    stripes = {k: _stripe_hue(views) for k, views in rows.items()}
    profiles = {k: observations[k]['vehicle_view'] for k in rows}
    positions = {str(s['id']): i for i,s in enumerate(data.get('shots', ()))}
    known = {k for k, v in profiles.items() if v.get('body') == 'pickup' and v.get('livery') == 'police'}
    # First propagate distinctive side stripes. A verified rear view can then
    # bridge to a distant view of the same parked truck in its registered set.
    for _ in range(3):
        matched = set()
        for k, view in profiles.items():
            detail = details.get(k, {})
            if (k in known or paints[k] is None or view.get('livery') != 'police'
                    or view.get('body') not in (None, 'truck', 'pickup')
                    or detail.get('body') not in (None, 'unknown', 'pickup')
                    or detail.get('cargo') in ('enclosed_rear', 'trunk')):
                continue
            for a in known:
                if (abs(positions.get(a, 0) - positions.get(k, 0)) > 6
                        or paints[a] is None or not same_residence(k, a)
                        or np.max(np.abs(paints[k] - paints[a])) > .18):
                    continue
                has_stripes = stripes[a] is not None and stripes[k] is not None
                if has_stripes and np.max(np.abs(stripes[a] - stripes[k])) >= .14:
                    continue
                same_rear = (places.get(k) and places.get(k) == places.get(a)
                             and view.get('body') == 'truck' and _agency(observations[k], detail)
                             and all(profiles[x].get('near_end') == 'rear' for x in (a, k))
                             and all(sum('rear_light' in v.get('appearance', {}) for v in rows[x]) >= 3 for x in (a, k)))
                if has_stripes or same_rear or detail.get('body') == 'pickup':
                    view['body'] = 'pickup'
                    matched.add(k)
                    break
        if not matched:
            break
        known.update(matched)


def _reconcile(observations, rows, detail, axes, width):
    result = dict(observations)
    anchors = []
    for shot, views in rows.items():
        row = dict(observations.get(shot, {'shot': shot}))
        view = dict(row.get('vehicle_view', {}))
        cue = detail.get(shot, {})
        body = cue.get('body')
        bed = body == 'pickup' and cue.get('cargo') in ('open_bed', 'covered_bed')
        rear_count = sum('rear_light' in frame.get('appearance', {}) for frame in views)
        rear = rear_count >= max(2, len(views) * 0.35)
        if body in ('sedan', 'suv', 'van', 'truck', 'bus') or bed:
            view['body'] = body
        if _agency(row, cue):
            view['livery'] = 'police'

        near = cue.get('near_end')
        if near in ('side', 'rear') or (
            near == 'front' and view.get('near_end') in (None, 'unknown', 'front')
        ):
            view['near_end'] = near
        if cue.get('nose_side') in ('left', 'right', 'center'):
            view['nose_side'] = cue['nose_side']
        if rear and (shot in axes or near == 'rear'):
            view['near_end'] = 'rear'
            if shot in axes:
                axis = axes[shot]
                view['nose_side'] = 'left' if axis > 0.57 else 'right' if axis < 0.43 else 'center'
        _door(view, row, views, width)
        if bed and (rear or shot in axes):
            anchors.append(shot)
        row['vehicle_view'] = view
        result[shot] = row

    for shot, views in rows.items():
        cue = detail.get(shot, {})
        view = result[shot]['vehicle_view']
        # White paint or a police label is common to several vehicles in one fleet.
        if (
            view.get('body') == 'pickup'
            or cue.get('body') != 'pickup'
            or cue.get('cargo') in ('trunk', 'enclosed_rear')
        ):
            continue
        paint = _paint(views, 'body_paint')
        if paint is None:
            continue
        hue = _stripe_hue(views)
        generic = {'the', 'and', 'unknown', 'county', 'police', 'sheriff'}
        tokens = set(re.findall(r'[a-z]{3,}', str(cue.get('marking', '')).lower())) - generic
        for anchor in anchors:
            if shot == anchor or abs(int(shot) - int(anchor)) > 6:
                continue
            reference = result[anchor]['vehicle_view']
            ref_paint = _paint(rows[anchor], 'body_paint')
            if (
                reference.get('livery') != 'police'
                or ref_paint is None
                or np.max(abs(ref_paint - paint)) > 0.16
            ):
                continue
            ref_words = re.findall(r'[a-z]{3,}', str(detail[anchor].get('marking', '')).lower())
            text_match = any(word.startswith(token) for token in tokens for word in ref_words)
            ref_hue = _stripe_hue(rows[anchor])
            stripe_match = hue is not None and ref_hue is not None and np.max(abs(hue - ref_hue)) < 0.14
            if (text_match and (stripe_match or _agency(result[shot], cue))) or (
                stripe_match and view.get('livery') == 'police'
            ):
                view.update(body='pickup', livery='police')
                break
    return result
