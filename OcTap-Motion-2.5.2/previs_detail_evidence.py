"""Independent background and scale observations for partial-body inserts."""
import json
from pathlib import Path
import re

import numpy as np


def _layout(data, shot):
    continuity = data.get('scene_continuity') or {}
    facts = continuity.get('performance_candidates') or {}
    if (facts.get('state') != 'observed' or not data.get('source_sha256')
            or facts.get('source_sha256') != data['source_sha256'] or not continuity.get('cut_key')
            or facts.get('cut_key') != continuity['cut_key']):
        return {}
    return next((r.get('layout') or {} for r in facts.get('shots', ())
                 if str(r.get('shot')) == str(shot['id'])), {})


def _structure(frame, boxes):
    """Measure clear jambs and crossbars, excluding people and the subtitle band."""
    import cv2
    gray = cv2.cvtColor(cv2.resize(frame, (480, 270), interpolation=cv2.INTER_AREA),
                        cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 16, 46)
    edges[round(.87*270):] = 0
    for a, b, c, d in boxes:
        edges[max(0, int(b*270)-3):int(d*270)+3, max(0, int(a*480)-3):int(c*480)+3] = 0
    lines = cv2.HoughLinesP(edges, 1., np.pi/180, 31, minLineLength=57, maxLineGap=5)
    if lines is None:
        return None
    left, right, bars = [], [], []
    for x, y, u, v in lines[:, 0]:
        if abs(y-v) > .29*270 and abs(x-u) < .17*abs(y-v):
            cx = (x+u)/960
            if .015 < cx < .42:
                left.append(cx)
            if .58 < cx < .985:
                right.append(cx)
        if abs(x-u) > .15*480 and abs(y-v) < .125*abs(x-u) and .035 < (y+v)/540 < .66:
            bars.append((min(x,u)/480, max(x,u)/480))
    if not left or not right:
        return None
    a, b = float(np.median(left)), float(np.median(right))
    return a, b, any(a-.06 <= x and y <= b+.06 for x, y in bars)


def _opening(samples):
    """Reject a static frame, isolated poles, and apparent growth due to pan."""
    if len(samples) < 4 or not any(row[3] for row in samples):
        return False
    spans = np.array(samples)
    # Once the camera crosses a jamb a second, smaller frame may appear.
    k = max(2, len(spans)//3)
    a, b = np.median(spans[:k, 1:3], 0)
    left, right = spans[k:, 1:3].T
    expanding = (a-left > .04) & (right-b > .04) & (right-left > b-a+.16)
    return bool(np.count_nonzero(expanding) >= 2)


def verified(setting, *, entrance=False, portrait=False):
    """Keep worker and Blender on the same stage policy, even for cached plans."""
    if (not setting or setting.get('source') != 'masked_lines_and_indoor_layout'
            or setting.get('kind') != ('entrance' if entrance else 'corridor')):
        return False
    samples = setting.get('samples') or []
    if (not samples or any(len(row) != 4 for row in samples)
            or any(a[0] >= b[0] for a,b in zip(samples, samples[1:]))):
        return False
    return _opening(samples) if entrance else len(samples) >= (1 if portrait else 3)


def stage(data, shot, directory, rows, cancel, *, entrance=False, portrait=False):
    """Only an independently supported setting may replace the generated set."""
    layout = _layout(data, shot)
    words = ' '.join(map(str, layout.get('landmarks') or ())).lower()
    hallway = layout.get('space') in ('hallway', 'corridor')
    door = bool(re.search(r'\b(?:door(?:ways?|s)?|entrance|doorframe|portal)\b|门框|门洞|入口', words))
    if (layout.get('setting') != 'indoor' or not door or not (hallway or entrance)
            or (entrance and layout.get('camera') != 'tracking')
            or (portrait and (layout.get('angle') != 'low' or layout.get('ceiling') != 'visible'))):
        return {}
    import cv2
    n = shot['end']-shot['first']
    ticks = set(np.linspace(0, n-1, min(12,n)).astype(int)) - set(shot.get('repeated_exposures', ()))
    if not ticks or n > 15*float(data['fps']):
        return {}
    movie = cv2.VideoCapture(str(directory/'input.mp4'))
    samples = []
    try:
        for i in range(n):
            if i % 8 == 0:
                cancel()
            if not movie.grab():
                break
            if i not in ticks:
                continue
            ok, frame = movie.retrieve()
            if not ok:
                break
            boxes = [r['boxes'][r['times'].index(i)] for r in rows if i in r['times']]
            if not boxes:
                continue
            # A single portrait exposure can show the walls, never travel.
            geometry = _structure(frame, boxes)
            if geometry:
                samples.append([i, *geometry])
    finally:
        movie.release()
    setting = dict(kind='entrance' if entrance else 'corridor', source='masked_lines_and_indoor_layout',
                   samples=[[i, round(a,4), round(b,4), bool(bar)] for i,a,b,bar in samples])
    return setting if verified(setting, entrance=entrance, portrait=portrait) else {}


def reserved(shot):
    """Other solvers retain their original editing scope when cues overlap."""
    if any(shot.get(key) for key in ('held_props','contact_groups','court_boundary','vehicle_view',
            'footwear_detail','hand_detail','detail_proxy','partials','street_context')):
        return 'existing_interaction'
    if (shot.get('stage_roles',{}).get('kind','unknown') not in ('unknown','')
            or any(a.get('support') or a.get('seated_profile') for a in shot.get('actors',()))):
        return 'existing_stage'
    return ''


def background_supported(detail):
    """Only witnesses with their own stationary or crossing evidence can move."""
    witnesses = set(detail.get('fixed_witnesses', ()))
    for key in ('crossing', 'resting_arms', 'leaning'):
        witnesses.update(detail.get(key, {}))
    return set(detail.get('background', ())).issubset(witnesses)


def camera(data, shot):
    """A changing apparent focal length is not by itself proof of a dolly."""
    try:
        fit = json.loads(Path(shot['quality']).read_text('utf8'))
        n = shot['end'] - shot['first']
        supported = min(n, max(0, int(fit['supported_frames'])))
        with np.load(shot['camera'], allow_pickle=False) as z:
            focal = (z['intrinsics_frames'][:,0,0] if 'intrinsics_frames' in z
                     else np.full(n, z['intrinsics'][0,0]))
        focal = np.asarray(focal, float)*36/data['width']
    except (OSError, KeyError, ValueError, IndexError, TypeError):
        return {}
    if len(focal) != n or not np.isfinite(focal).all() or np.min(focal) <= 0:
        return {}
    lo, mid, hi = np.percentile(focal, [10,50,90])
    layout = _layout(data, shot)
    zoom = hi > lo*1.09
    motion = layout.get('camera')
    observed = supported >= max(6, .65*n)
    return dict(background_frames=supported, frames=n, observed=observed,
                focal_mm=round(float(mid),3), varying=bool(zoom),
                translation=bool(observed and not fit.get('rotation_only',True) and not zoom),
                preserve=bool(observed and (motion in ('static','zoom') or (zoom and motion != 'tracking'))))


def step_length(shoes, plan, aspect):
    """Estimate depth separation in the two-foot support phase of a low follow.

    The apparent shoe widths must corroborate the pinhole floor estimate.
    The camera height and range remain priors, not metric calibration.
    """
    beats = {}
    for t, detections in shoes.items():
        phase = plan['phase'] + t/plan['step_frames']
        if phase%1 < .73 or len(detections) != 2:
            continue
        (y1,x1,w1), (y2,x2,w2) = sorted(detections)
        if abs(x1-x2) < .45*min(w1,w2) or abs(y2-plan['baseline']) > .055:
            continue
        # y_near - y_far = f*h*(1/z_near - 1/z_far).
        near = 1.51
        ratio = 1 - (y2-y1)*near*36*aspect/(46*.208)
        if not .67 < ratio < .90 or abs(ratio-w1/w2) > .09:
            continue
        beats.setdefault(int(np.floor(phase)), []).append(near*(1/ratio-1))
    lengths = [float(np.median(values)) for values in beats.values()]
    if len(lengths) < 2 or np.ptp(lengths) > .12:
        return {}
    return dict(length=round(float(np.clip(np.median(lengths), .23, .55)), 4),
                source='double_support_projection', beats=len(lengths))
