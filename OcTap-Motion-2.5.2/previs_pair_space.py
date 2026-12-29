"""A common frame of reference for two cropped profiles in sustained contact.

COCO can put both people's wrists on the same profile. Keep the observation
and defer ownership to a physical reach test on the original stock skeleton.
"""
import re

import numpy as np


def _candidate(info):
    layout = info.get('layout') or {}
    framing = layout.get('framing', '')
    if framing not in ('close', 'close_up', 'close-up', 'extreme_close'):
        return False
    actions = [str(p.get('actions', '')) for p in info.get('subjects') or () if isinstance(p, dict)]
    text = ' '.join(actions + [str(info.get('relations') or '')]).lower()
    if (len(actions) < 2 or re.search(r'\b(?:not|without|never|air)\s+(?:a\s+)?kiss', text)
            or re.search(r'\b(?:blow\w* .{0,8}kiss|kiss\w* .{0,14}(?:hand|feet|ring|foot))\b', text)):
        return False
    return bool(re.search(r'\b(?:kiss(?:es|ing|ed)?|nuzzl(?:ing|es?)|nose.to.nose|foreheads? touch\w*)\b|亲吻|接吻|额头相贴', text))


def _foreground(shot, w, h):
    # Do not trust the principal/occluder label when two faces fill the crop.
    rows = []
    for row in (shot.get('stage_roles') or {}).get('actors', ()):
        box = row.get('box') or ()
        if len(box) != 4 or box[3]-box[1] < .73*h or box[2]-box[0] < .23*w:
            continue
        if (row.get('first') != shot['first']+1 or row.get('last') != shot['end']
                or row.get('evidence', {}).get('feet_ratio', 1.) > .05):
            return
        rows.append(row)
    if len(rows) != 2 or rows[0]['actor'] == rows[1]['actor']:
        return
    rows.sort(key=lambda r: r['box'][0]+r['box'][2])
    a, b = (r['box'] for r in rows)
    if (b[0]+b[2]-a[0]-a[2] < w*.32 or b[0]-a[2] > w*.08 or b[2]-a[0] < .75*w):
        return
    return rows


def _smooth(points, seconds, fps):
    from scipy.ndimage import gaussian_filter1d
    return gaussian_filter1d(points, max(.75, fps*seconds), axis=0, mode='nearest')


def _fill(obs, mask, fps):
    from scipy.ndimage import median_filter
    x = np.arange(len(obs))
    y = np.column_stack([np.interp(x, x[mask], d[mask]) for d in obs[:, :2].T])
    return _smooth(median_filter(y, size=(3, 1), mode='nearest'), .074, fps)


def _measure(poses, w, h, fps, info):
    # The outside ears are normally the most reliable landmarks in profile.
    n = len(poses[0])
    if not n or any(p.shape != (n, 17, 3) for p in poses):
        return
    ears = [poses[0][:, 4], poses[1][:, 3]]
    seen = [np.isfinite(p).all(axis=1) & (p[:, 2] > .39) for p in ears]
    together = seen[0] & seen[1]
    if (together.sum() < max(.24*n, .32*fps) or max(m.mean() for m in seen) < .64
            or any(np.mean(p[:, 11:, 2] > .51) > .14 for p in poses)):
        return
    separation = ears[1][together, :2] - ears[0][together, :2]
    if (np.quantile(separation[:, 0], .08) < w*.12
            or np.quantile(abs(separation[:, 1]), .8) > .68*h):
        return
    i = int(seen[1].sum() > seen[0].sum())
    direction = 1 if i == 0 else -1
    p = poses[i]
    eye, nose = p[:, 2-i], p[:, 0]
    a = _fill(ears[i], seen[i], fps)
    b = _fill(ears[1-i], seen[1-i], fps)
    valid = seen[i] & np.isfinite(eye).all(axis=1) & (eye[:, 2] > .45)
    width = direction*(eye[:, 0]-a[:, 0])
    valid &= (width > .11*h) & (width < .77*h)
    if valid.sum() < max(.17*n, fps*.25):
        return
    scale = np.median(width[valid])
    if not (.16*h < scale < .64*h):
        return
    apart = np.linalg.norm(separation, axis=1)/scale
    if np.median(apart) > 3.25 or np.quantile(apart, .90) > 4.:
        return
    # In a profile crop the eye and ear offsets provide a metric zoom proxy.
    # During overlap, keep the subject depth tied to the pair instead of
    # letting the smaller, partly occluded detection recede into the distance.
    eye = _fill(eye, valid, fps)
    zoom = np.clip((eye[:, 0]-a[:, 0])*direction/scale, .84, 1.16)
    span = np.clip(2.18*scale*_smooth(zoom, .16, fps), .48*h, 1.18*h)
    tilt = (eye[:, 1]-a[:, 1])/scale
    stable = np.isfinite(nose).all(axis=1) & (nose[:, 2] > .51) & seen[i] & (direction*(nose[:, 0]-a[:, 0]) > .45*scale)
    if stable.sum() >= .12*n:
        lift = (_fill(nose, stable, fps)[:, 1]-a[:, 1])/scale
        tilt = .48*tilt + .52*(lift-.15)
    tilt = np.clip(tilt, -.44, .48)
    rise = np.clip((b[:, 1]-a[:, 1])/span, -.3, .46)
    # Track the two heads together. Translate source ear bearings to head
    # centres and preserve the observed in-frame offset at each exposure.
    centre = a + .43*(b-a)
    centre[:, 0] += direction*.055*span
    centre[:, 1] = a[:, 1] + .48*span*rise
    centre[:, 1] = np.clip(centre[:, 1], .12*h, .68*h)
    depth = np.clip(1.-direction*(b[:, 0]-a[:, 0])/span, 0., .52)
    depth = _smooth(depth, .13, fps)
    # Validate a near wrist in the jaw/neck band. Detector ownership is
    # unreliable in a close embrace. A hand-to-face cue is required as well.
    desc = str((info.get('subjects'), info.get('held_items'))).lower()
    hand = re.search(r'(?:hold|touch|cup|rest|caress|cradl|grasp|扶|捧|摸).{0,27}(?:face|ear|neck|cheek|jaw|chin|head|脸|头|脖|颈)', desc)
    tracks = []
    if hand:
        for side, pose in enumerate(poses):
            wrist = pose[:, 10-side]
            delta = (wrist[:, :2]-a)/span[:, None]
            ok = ((wrist[:, 2] > .42) & seen[i] & (abs(delta[:, 0]) < .63)
                  & (delta[:, 1] > -.15) & (delta[:, 1] < 1.20))
            if ok.mean() >= .46:
                tracks.append((ok.sum(), _fill(wrist, ok, fps)))
    grip = max(tracks, key=lambda candidate: candidate[0])[1] if tracks else None
    sweep = np.zeros(n)
    if grip is not None:
        sweep = np.clip((grip[:, 0]-a[:, 0])*direction/span, -.39, .41)
        sweep = _smooth(sweep, .068, fps)
    values = np.column_stack((centre, span, tilt, rise, depth, sweep))
    if not np.isfinite(values).all():
        return
    return i, values, int(together.sum()), grip is not None


def prepare(data, shot, info, cancel):
    if (not info or not _candidate(info) or shot.get('held_props')
            or data.get('block_model') != 'REFERENCE' or data.get('motion_profile') != 'SIMPLIFIED'
            or any(data.get('cast_signature') or ()) or data.get('preserve_existing_cast')):
        return False
    w, h, fps = data['width'], data['height'], data['fps']
    n = shot['end']-shot['first']
    rows = _foreground(shot, w, h)
    if not rows or n < max(8, .45*fps):
        return False
    if __package__:
        from .previs_source_joints import observations
    else:
        from previs_source_joints import observations
    poses = []
    for row in rows:
        cancel()
        actor = shot['actors'][row['segment']]
        p = observations(shot, actor, (w, h), fps)
        if p is None or len(p) != n:
            return False
        poses.append(p)
    result = _measure(poses, w, h, fps, info)
    if not result:
        return False
    i, samples, shared, hold = result
    source, other = rows[i], rows[1-i]
    review = []
    for curve in (samples[:, 6], np.gradient(samples[:, 6]), samples[:, 5],
                  samples[:, 4], samples[:, 3], samples[:, 0]):
        if np.ptp(curve) < 1.e-5:
            continue
        for index in [int(np.argmax(curve)), int(np.argmin(curve))]:
            if all(abs(t-index) > .25*fps for t in review):
                review.append(index)
    shot['pair_space'] = dict(actor=source['actor'], partner=other['actor'], hold=hold,
                              segments=[source['segment'], other['segment']], sign=1 if i == 0 else -1,
                              profiles=shared, samples=samples.round(5).tolist(),
                              review_frames=sorted(shot['first']+1+t for t in review))
    return True


def install(scene, shot, actors, cam, w, h, fps):
    from . import previs_pair_space_scene
    return previs_pair_space_scene.install(scene, shot, actors, cam, w, h, fps)
