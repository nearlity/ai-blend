"""Remove briefly reversed body headings corroborated by source head observations."""
from pathlib import Path

import numpy as np

try:
    from . import previs_geometry as geometry
    from .previs_root_stability import source_points
except ImportError:
    import previs_geometry as geometry
    from previs_root_stability import source_points


_TURN = np.deg2rad(60.)
_ANCHOR_SPAN = np.deg2rad(30.)
# SMPL rotations are stored in world space, but their rest axes are model axes.
_FORWARD = geometry.MODEL_TO_BODY.T @ np.array([0., -1., 0.])


def _arc(angle):
    return (angle + np.pi) % (2. * np.pi) - np.pi


def _head_view(keypoints, size):
    """Measure lateral nose offset in an eye-aligned, scale-free source image."""
    points = np.asarray(keypoints, dtype=float)[:, :3]
    xy = points[..., :2]
    eyes = xy[:, 1] - xy[:, 2]
    eye_span = np.linalg.norm(eyes, axis=1)
    direction = eyes / np.maximum(eye_span[:, None], 1.e-8)
    nose = xy[:, 0] - xy[:, 1:3].mean(axis=1)
    side = np.sum(nose * direction, axis=1) / np.maximum(eye_span, 1.e-8)
    down = (nose[:, 1] * direction[:, 0] - nose[:, 0] * direction[:, 1]) / np.maximum(eye_span, 1.e-8)
    visible = (np.isfinite(points).all(axis=(1, 2))
               & (points[:, :, 2] >= .65).all(axis=1)
               & ((xy > 1.) & (xy < np.asarray(size) - 1.)).all(axis=(1, 2))
               & (eye_span >= max(5., .007 * size[1]))
               & (direction[:, 0] > .5) & (np.abs(side) <= 1.2)
               & (down >= -.2) & (down <= 1.6))
    return np.where(visible, side, np.nan)


def _source_review(head_views, left, right):
    before = head_views[left - 2:left + 1]
    after = head_views[right:right + 3]
    middle = head_views[left + 1:right]
    has_head = np.isfinite(middle)
    counts = [int(np.isfinite(before).sum()), int(has_head.sum()), int(np.isfinite(after).sum())]
    details = dict(visible_head_exposures=counts, window_exposures=[3, len(middle), 3])
    if (counts[0] < 2 or counts[2] < 2 or counts[1] < max(1, (len(middle) + 1) // 2)
            or not has_head[:2].any() or not has_head[-2:].any()):
        return 'insufficient_source_head', details
    first, last = np.nanmedian(before), np.nanmedian(after)
    expected = np.linspace(first, last, right - left + 1)[1:-1]
    deviation = np.abs(middle[has_head] - expected[has_head])
    # A profile can turn quickly even if the torso returns to a matching pose.
    # Treat either a strong single source reading or a changing source baseline
    # as evidence to preserve the original rather than infer a torso reversal.
    peak = float(np.max(deviation))
    details['head_view_delta'] = round(peak, 4)
    details['head_anchor_delta'] = round(float(abs(last - first)), 4)
    if (peak > .32 or abs(last - first) > .28
            or np.nanmax(abs(before - first)) > .25 or np.nanmax(abs(after - last)) > .25):
        return 'source_head_supports_change', details
    return 'source_head_continuous', details


def _camera_stable(cameras, ix):
    if cameras is None:
        return True
    orientations = np.asarray(cameras)[ix, :3, :3]
    traces = np.einsum('ij,tij->t', orientations[0], orientations)
    if not np.isfinite(traces).all():
        return False
    return bool(np.all((traces - 1.) / 2. >= np.cos(np.deg2rad(25.))))


def correct(rotations, indices, head_keypoints, size, fps, *, cameras=None, protected=None):
    """Correct a bounded reversal without moving the root or changing local pose.

    Indices are on the original shot clock. Protected W2 rows, missing body
    exposures, and unverified heads never become substitute observations.
    """
    rotations = np.asarray(rotations)
    indices = np.asarray(indices, dtype=int)
    count = len(indices)
    if count < 6:
        return rotations, []
    protected = np.zeros(count, dtype=bool) if protected is None else np.asarray(protected, dtype=bool)
    forward = rotations[:, 0] @ _FORWARD
    yaw = np.arctan2(forward[:, 1], forward[:, 0])
    usable = np.isfinite(forward).all(axis=1) & (np.linalg.norm(forward[:, :2], axis=1) >= .4)
    # Anchor each side with two independent neighbouring body exposures.
    stable = np.zeros(count, dtype=bool)
    step = np.abs(_arc(np.diff(yaw)))
    stable[2:] = ((step[:-1] <= _ANCHOR_SPAN) & (step[1:] <= _ANCHOR_SPAN)
                  & (np.abs(_arc(yaw[2:] - yaw[:-2])) <= _ANCHOR_SPAN))
    head = np.full(count, np.nan) if head_keypoints is None else _head_view(head_keypoints, size)
    result = rotations
    audits = []
    candidate_length = max(3, int(round(fps)))
    left = 2
    while left < count - 3:
        onset = np.abs(_arc(yaw[left + 1:left + 3] - yaw[left]))
        if not stable[left] or not np.any(onset > _TURN):
            left += 1
            continue
        if onset[0] <= _ANCHOR_SPAN and stable[left + 1] and step[left + 1] > _TURN:
            # Use the last normal exposure when the entire jump occurs after it.
            left += 1
            continue
        peak_at = left + 1 + int(np.argmax(onset))
        right = next((end for end in range(peak_at + 1, min(count - 2, left + candidate_length + 1))
                      if stable[end + 2]
                      and abs(_arc(yaw[end] - yaw[left])) <= _ANCHOR_SPAN), None)
        if right is None:
            audits.append(dict(exposure=int(indices[peak_at]), state='no_stable_return',
                               onset_deg=round(float(np.rad2deg(max(onset))), 3)))
            left = peak_at + 1
            continue
        window = slice(left - 2, right + 3)
        inside = slice(left + 1, right)
        exposure_range = [int(indices[left + 1]), int(indices[right - 1]) + 1]
        audit = dict(range=exposure_range, onset_deg=round(float(np.rad2deg(max(onset))), 3))
        state = 'adopted'
        if not (usable[window].all() and np.all(np.diff(indices[window]) == 1)):
            state = 'unverified_body_continuity'
        elif protected[left:right + 1].any():
            state = 'contact_owned'
        elif not _camera_stable(cameras, indices[window]):
            state = 'changing_viewpoint'
        else:
            review, details = _source_review(head, left, right)
            audit.update(details)
            if review != 'source_head_continuous':
                state = review
        if state == 'adopted':
            # Shortest-arc interpolation preserves absolute yaw at both anchors.
            target = yaw[left] + _arc(yaw[right] - yaw[left]) * np.arange(1, right - left) / (right - left)
            delta = _arc(target - yaw[inside])
            z_rotation = np.broadcast_to(np.eye(3), (len(delta), 3, 3)).copy()
            z_rotation[:, 0, 0] = z_rotation[:, 1, 1] = np.cos(delta)
            z_rotation[:, 0, 1] = -np.sin(delta)
            z_rotation[:, 1, 0] = np.sin(delta)
            if result is rotations:
                result = rotations.copy()
            result[inside] = z_rotation[:, None] @ rotations[inside]
            audit['peak_correction_deg'] = round(float(np.rad2deg(np.abs(delta).max())), 3)
        audits.append(dict(audit, state=state))
        left = right
    return result, audits


def _source_rows(summary):
    rows = {}
    for row in summary.get('results', ()):
        if row.get('skeleton') and not row.get('completion'):
            raw = Path(row['skeleton']).parent / 'cache/input/hmr4d_results.pt'
            rows[raw] = row
    return rows


def _source_head(actor, rows, manifest, tracks, size, fps, count, cache):
    paths = [Path(row['path']) for row in actor.get('raw_segments', ())]
    if actor.get('raw_path'):
        paths.insert(0, Path(actor['raw_path']))
    result = np.zeros((count, 17, 3), dtype=np.float32)
    ownership = np.zeros(count, dtype=int)
    filled = False
    for path in dict.fromkeys(paths):
        row = rows.get(path)
        if row is None:
            continue
        person = str(row['person_id'])
        track = tracks.get(person, {})
        runs = track.get('runs', ())
        run_index = row.get('run', -1)
        if not 0 <= run_index < len(runs):
            continue
        run = runs[run_index]
        if path not in cache:
            cache[path] = source_points(manifest, row, run, *size, fps, count)
        points = cache[path]
        if points is None:
            continue
        detected = np.all(points[:, :3, 2] >= .65, axis=1)
        ownership += detected
        result[detected] = points[detected]
        filled |= bool(detected.any())
    if filled:
        result[ownership != 1] = 0.
        return result[actor['indices']]
    return None


def apply(world, cameras, manifest, summary, size, fps, contact_groups=()):
    """Review the composed shot before reference/block character retargeting."""
    rows = _source_rows(summary)
    tracks = {str(row['id']): row for row in manifest.get('tracks', ())}
    cache = {}
    output, reports = [], []
    for actor in world:
        indices = actor['indices']
        person = str(actor['person_id'])
        protected = np.zeros(len(indices), dtype=bool)
        for group in contact_groups:
            if person not in {str(member) for member in group['members']}:
                continue
            for start, end in group.get('construction_ranges', ()):
                protected |= (indices >= start) & (indices < end)
        rotations = actor['world_rotations']
        # Avoid reading detector caches for actors with no candidate jumps.
        if len(indices) >= 6:
            forward = rotations[:, 0] @ _FORWARD
            heading = np.arctan2(forward[:, 1], forward[:, 0])
            jump = (np.any(np.abs(_arc(heading[1:] - heading[:-1])) > _TURN)
                    or np.any(np.abs(_arc(heading[2:] - heading[:-2])) > _TURN))
        else:
            jump = False
        audits = []
        updated = rotations
        if jump:
            keypoints = _source_head(actor, rows, manifest, tracks, size, fps, len(cameras), cache)
            updated, audits = correct(rotations, indices, keypoints, size, fps, cameras=cameras, protected=protected)
        adopted = [row['range'] for row in audits if row['state'] == 'adopted']
        output.append(dict(actor, world_rotations=updated, heading_guard_ranges=adopted) if adopted else actor)
        reports.append(dict(actor_id=person, run=actor.get('run'), adopted_ranges=adopted, candidates=audits))
    return output, dict(state='adopted' if any(row['adopted_ranges'] for row in reports) else 'unchanged',
                        clock='shot_exposure_zero_based_half_open', actors=reports)

