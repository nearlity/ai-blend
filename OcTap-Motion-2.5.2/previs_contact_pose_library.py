"""Select verified, editable arm poses in each actor's local body axes."""
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

ARM_BONES = np.array([16, 17, 18, 19, 20, 21, 22, 23])
_STYLE_ORDER = {'neck_waist': 0, 'double_waist': 1, 'side_waist': 2, 'shoulder': 3}
_RESOURCE = Path(__file__).with_name('previs-contact-poses.json')


@lru_cache(maxsize=1)
def records():
    payload = json.loads(_RESOURCE.read_text(encoding='utf-8'))
    if payload['schema'] != 'octap-contact-pose-library-1':
        raise ValueError('拥抱姿态库格式无效')
    rows = []
    for row in payload['poses']:
        rotations = np.array(row['arm_rotations'], dtype=float)
        if (rotations.shape != (2, len(ARM_BONES), 3, 3)
                or not np.isfinite(rotations).all()
                or not np.allclose(np.linalg.det(rotations), 1., atol=2.e-4)):
            raise ValueError('拥抱姿态库旋转无效')
        if row['arm_bones'] != ARM_BONES.tolist() or not .88 <= row['ratio'] <= 1.12:
            raise ValueError('拥抱姿态库比例与骨名无效')
        rows.append(dict(row, arm_rotations=rotations))
    if not rows:
        raise ValueError('拥抱姿态库缺少已验证姿态')
    return tuple(rows)


def nearest_band(ratio, available):
    """Select one certified height band without interpolating arm matrices."""
    return min(available, key=lambda band: (abs(float(ratio) - band), band))


def source_profile(shot, actors, fps):
    """Read head size and trustworthy side-specific hand lifts on the source clock."""
    from .people_contact_groups import _heads
    from .previs_source_joints import observations

    count = int(shot['end']) - int(shot['first'])
    heads = np.full((count, len(actors), 3), np.nan)
    raised = np.zeros((count, len(actors), 2), dtype=bool)
    try:
        path = Path(shot['camera']).parent.parent/'people.json'
        manifest = json.loads(path.read_text(encoding='utf-8'))
        ticks = int(manifest['frames'])
        tracking_fps = float(manifest['fps'])
        size = (int(manifest['width']), int(manifest['height']))
        tracks = {str(row['id']): row for row in manifest['tracks']}
        if min(size) < 2 or tracking_fps <= 0. or fps <= 0.:
            return np.zeros(count, dtype=bool), raised
        clock = np.asarray(manifest.get('decoded_source_frames', ()), dtype=int)
        if clock.shape != (ticks,) or (np.diff(clock) < 0).any():
            clock = np.floor(np.arange(ticks) * fps / tracking_fps + .5).astype(int)
        tick = np.arange(ticks)
        order = np.argsort(-np.abs(tick / tracking_fps - clock / fps), kind='stable')
        order = order[(clock[order] >= 0) & (clock[order] < count)]
        for i, actor in enumerate(actors):
            owned = next((tracks[str(who)] for who in actor.get('source_person_ids', ())
                          if str(who) in tracks and tracks[str(who)].get('contact_pair_view')), None)
            if owned is None:
                continue
            heads[clock[order], i] = _heads(owned, ticks)[order]
        for i, actor in enumerate(actors):
            points = observations(shot, actor, size, fps)
            peer = heads[:, 1-i] if len(actors) == 2 else heads[:, i]
            for side in (0, 1):
                shoulder, elbow, wrist = points[:, 5+side], points[:, 7+side], points[:, 9+side]
                reliable = (np.minimum.reduce((shoulder[:, 2], elbow[:, 2], wrist[:, 2])) >= .65)
                scale = heads[:, i, 2]
                own_lift = elbow[:, 1] <= shoulder[:, 1] + .12 * scale
                hand_high = wrist[:, 1] < shoulder[:, 1] - .18 * scale
                near_neck = np.linalg.norm(wrist[:, :2]-peer[:, :2], axis=1) <= 1.35 * peer[:, 2]
                raised[:, i, side] = reliable & (own_lift | (hand_high & near_neck))
    except (OSError, ValueError, KeyError, TypeError):
        return np.zeros(count, dtype=bool), raised
    # A close view has a substantial visible head in both roles. Require a
    # sustained track instead of switching on a single noisy head box.
    valid = np.isfinite(heads[..., 2]).all(1)
    scale = np.where(valid, np.min(heads[..., 2], axis=1), 0.)
    raw = valid & (scale >= .185 * size[1])
    gap = np.flatnonzero(np.diff(np.r_[True, raw, True])).reshape(-1, 2)
    for start, end in gap:
        if start > 0 and end < count and end - start <= round(.2 * fps):
            raw[start:end] = True
    result = np.zeros(count, bool)
    for start, end in np.flatnonzero(np.diff(np.r_[False, raw, False])).reshape(-1, 2):
        if end - start >= max(3, round(1.15 * fps)):
            result[start:end] = True
    return result, raised


def low_ranges(close, raised, first, end, fps):
    """Short lift evidence cannot drive a one-frame shoulder-to-waist switch."""
    if not len(close):
        return []
    allowance = max(1, round(.2 * fps))
    lift = np.flatnonzero(raised.any(axis=(1, 2)))
    active = close.copy()
    for index in lift:
        active[max(0, index-allowance):index+allowance+1] = False
    ranges = []
    for a, b in np.flatnonzero(np.diff(np.r_[False, active, False])).reshape(-1, 2):
        a, b = max(a, first), min(b, end)
        if b - a >= max(3, round(1.5 * fps)):
            ranges.append((int(a), int(b)))
    return ranges


def ordered(ratio, gap, regions, visible, *, low=False):
    """Score subject order, visible hands, stature and reference root spacing."""
    def score(row):
        sides = row['contact_sides']
        penalty = 0.
        for i in (0, 1):
            target = row['regions'][i]
            desired = regions[i][sides[i]]
            if desired is not None and target != desired and target != 'shoulder':
                penalty += 1.4 if visible[i][sides[i]] else .45
            if visible[i][1 - sides[i]] and not visible[i][sides[i]]:
                penalty += 1.1
        return (row['style'] == 'shoulder', penalty,
                row.get('variant') != ('compact_waist' if low else 'double_neck'),
                abs(np.log(ratio / row['ratio'])) + 1.5 * abs(gap - row['gap_m']),
                _STYLE_ORDER[row['style']])
    entries = records()
    band = nearest_band(ratio, {row['ratio'] for row in entries})
    subset = [row for row in entries if row['ratio'] == band and (not low or row['style'] in ('double_waist', 'side_waist', 'shoulder'))]
    return sorted(subset, key=score)


def realize(original, local, weight):
    """Map a fixed library pose through the existing actor root, with eased motion."""
    target = original[:, :1] @ local[None]
    result = original.copy()
    selected = np.broadcast_to(weight[:, None], (len(weight), 2)) if weight.ndim == 1 else weight
    active = (selected > 0.).any(axis=1)
    if active.any():
        mix = selected[active][:, np.tile((0, 1), len(ARM_BONES) // 2), None, None]
        values = (1. - mix) * original[active][:, ARM_BONES] + mix * target[active]
        u, _, vt = np.linalg.svd(values)
        u[..., :, -1] *= np.linalg.det(u @ vt)[..., None]
        result[np.ix_(active, ARM_BONES)] = np.where(mix > 0., u @ vt, original[active][:, ARM_BONES])
    return result



def transfer_directions(current, axes, lifting, t, *, relax=False):
    """Paired arm poses for moving from a waist clasp towards a head support.

    Directions are in the facing, outside and vertical axes of the receiver.
    The supporting elbow leads around the second arm, never through it.
    """
    if relax:
        goal = ((-.10,.36,-.9),(.72,-.16,.74))
        arc = np.array([[-.29,.13,0.],[0.,.22,0.]])
    elif lifting:
        goal = ((-.365,.82,-.35),(-.66,-1.15,.79))
        arc = np.array([[.85,.33,0.],[0.,.735,0.]])
    else:
        goal = ((.035,.16,-1.),(.51,.035,.86))
        arc = np.array([[0.,0.,0.],[0.,-.11,0.]])
        t = np.clip((t-.07)/.93,0.,1.)
    lengths = np.linalg.norm(current,axis=1)[:,None]
    if lengths.min() < .01:
        return None
    target = goal/np.linalg.norm(goal,axis=1)[:,None]
    turn = (1.-t)*current/lengths + (t*target+np.sin(t*np.pi)*arc)@axes.T
    norm = np.linalg.norm(turn,axis=1)[:,None]
    if norm.min() < .01:
        return None
    turn /= norm
    if not np.isfinite(turn).all() or turn[0]@turn[1] < np.cos(np.deg2rad(148.)):
        return None
    return turn*lengths
