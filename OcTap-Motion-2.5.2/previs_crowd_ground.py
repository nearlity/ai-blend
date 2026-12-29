"""Bound downward stance corrections in overlapping, independently tracked crowds."""
import numpy as np


def context(shot, actor, sample, fps):
    """Only address shots with multiple simultaneous source-backed people.

    Distinct segments of one identity do not count as separate witnesses.
    Exclude paired actions and non-floor support, which have their own solvers.
    """
    if (shot.get('contact_groups') or shot.get('fixed_support') or shot.get('mobile_support')
            or any(actor.get(key) for key in ('support', 'seat_event', 'seated_profile',
                                              'continuity_subject', 'inferred_partner_range'))):
        return
    rows = (shot.get('stage_roles') or {}).get('actors') or ()
    if len(rows) < 3:
        return
    frames = sample['frames']
    seen = {}
    for row in rows:
        box = row.get('box')
        if (not row.get('tracks') or not box or len(box) != 4
                or box[2] <= box[0] or box[3] <= box[1]):
            continue
        key = str(row['actor'])
        visible = (frames >= row['first']) & (frames <= row['last'])
        seen[key] = seen.get(key, False) | visible
    if len(seen) < 3 or str(actor['id']) not in seen:
        return
    crowd = (np.sum(list(seen.values()), axis=0) >= 3) & seen[str(actor['id'])]
    mask = crowd & sample['ground_editable'] & ~sample['constructed']
    if mask.sum() >= max(3, round(.15*fps)):
        return mask


def bound_descent(lift, mask, limit, fps):
    """Do not pull a moving body down to a distant, unreliable ground plane.

    The per-foot feasibility clamp can undo the earlier root limit by metres
    when ankles disappear. Constrain only the added downward displacement,
    preserving the original action, necessary penetration lifts and shot edges.
    """
    if mask is None:
        return
    eligible = mask & np.isfinite(lift)
    speed = 3. / fps
    for start, end in np.flatnonzero(np.diff(np.r_[False, eligible, False])).reshape(-1, 2):
        delta = lift[start:end]
        valley = np.minimum(delta[:-2], delta[2:]) - delta[1:-1]
        if not (np.any(delta < -limit) or np.any(valley > 1.5*speed)):
            continue
        # The nearest valid correction on either side bounds the descent.
        # Never propagate positive lifts (e.g. steps) to unrelated frames.
        lower = np.clip(delta, -limit, 0.)
        slope = speed * np.arange(len(delta))
        for view in (lower, lower[::-1]):
            view[:] = np.maximum.accumulate(view + slope) - slope
        np.maximum(delta, lower, out=delta)
