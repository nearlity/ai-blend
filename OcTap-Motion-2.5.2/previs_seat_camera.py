"""Recover lateral camera travel from tracked, stationary foreground furniture."""

from pathlib import Path
import shutil
import tempfile

import numpy as np


def _bearings(record, matrices, intrinsics, width, right, forward):
    keys = np.asarray(record['indices'], int)
    if record['observed'] < 5 or len(keys) < 5:
        return None
    ids = np.arange(keys[0], keys[-1] + 1)
    u = np.interp(ids, keys, record['centers'])
    if np.ptp(u) < .24:
        return None
    x = (u * width - intrinsics[ids, 0, 2]) / intrinsics[ids, 0, 0]
    ray = matrices[ids, :3, 0] * x[:, None] - matrices[ids, :3, 2]
    front = ray @ forward
    if front.min() < .55:
        return None
    inside = np.clip(np.minimum(u + .10, 1.10 - u) * 6, 0, 1)
    return ids, ray @ right / front, inside


def _metric_depths(matrices, intrinsics, width, height, seats):
    try:
        from . import blockout_seat
    except ImportError:
        import blockout_seat
    model = blockout_seat.standard_model()
    right = matrices[0, :3, 0]
    forward = np.cross([0., 0., 1.], right)
    forward /= max(np.linalg.norm(forward), 1.e-7)
    origins = matrices[:, :3, 3] - matrices[0, :3, 3]
    depths = []
    for record in seats:
        profile = record.get('chair_profile') or {}
        span = profile.get('span', 0.)
        ids = np.asarray(record['indices'], int)
        centers = np.asarray(record['centers'])
        live = (centers > .035) & (centers < .965)
        if span <= 0 or np.count_nonzero(live) < 4:
            depths.append(None)
            continue
        ids, u = ids[live], centers[live]
        fx, fy = np.median(intrinsics[ids, 0, 0]), np.median(intrinsics[ids, 1, 1])
        # A partially cropped back still has one metric height across the shot.
        # The profile supplies the full upright span inferred from its occupant.
        gate = [[0., 0.], [width / fx, height / fy]]
        z = blockout_seat.view_depth((0., 0., 1., span), gate, model, front_view=False)
        x = (u * width - intrinsics[ids, 0, 2]) / intrinsics[ids, 0, 0]
        y = (intrinsics[ids, 1, 2] - height * .5) / intrinsics[ids, 1, 1]
        ray = (matrices[ids, :3, 0] * x[:, None] + matrices[ids, :3, 1] * y[:, None]
               - matrices[ids, :3, 2])
        depths.append(float(np.median((origins[ids] + z * ray) @ forward)))
    return depths


def _travel(matrices, intrinsics, width, seats, depth, fps, fitted=None):
    from scipy.ndimage import gaussian_filter1d
    right = matrices[0, :3, 0].copy()
    right[2] = 0
    if np.linalg.norm(right) < .80:
        return None
    right /= np.linalg.norm(right)
    forward = np.cross([0., 0., 1.], right)
    origins = matrices[:, :3, 3] - matrices[0, :3, 3]
    cx, cz = origins @ right, origins @ forward
    planes = [depth] * len(seats) if np.isscalar(depth) else depth
    tracks = []
    for i, (row, plane) in enumerate(zip(seats, planes)):
        if plane is None or plane <= 0.:
            continue
        bearing = _bearings(row, matrices, intrinsics, width, right, forward)
        if bearing is not None:
            tracks.append((i, plane, *bearing))
    tracks.sort(key=lambda row: -sum(row[-1]))
    if not tracks:
        return None
    count = len(matrices)
    drift = np.zeros(count - 1)
    total = np.zeros(count - 1)
    for i, plane, ids, slope, inside in tracks:
        at = ids[:-1]
        # A rigid object has constant world x = camera x + bearing * (object y - camera y).
        # Different rows of seats can lie at different depths. Estimate their relative
        # depth only on frames which constrain both tracks' displacement.
        velocity = -np.diff(slope)
        fixed = np.diff(slope * cz[ids])
        overlap = (total[at] > .25) & (inside[:-1] > .5) & (abs(velocity) > .0015)
        if overlap.sum() >= max(5, round(fps * .25)):
            estimate = (drift[at[overlap]] / total[at[overlap]] - fixed[overlap]) / velocity[overlap]
            plane = np.clip(np.median(estimate), .70 * plane, 1.40 * plane)
        if fitted is not None:
            fitted[i] = float(plane)
        weight = np.minimum(inside[:-1], inside[1:])
        drift[at] += (plane * velocity + fixed) * weight
        total[at] += weight
    seen = np.flatnonzero(total > .05)
    if len(seen) < max(8, count * .70):
        return None
    speed = np.zeros(count - 1)
    span = np.arange(seen[0], seen[-1] + 1)
    speed[span] = np.interp(span, seen, drift[seen] / total[seen])
    desired = np.r_[0., np.cumsum(speed)]
    desired = gaussian_filter1d(desired, max(.55, fps * .045), mode='nearest')
    correction = desired - desired[0] - cx
    reference = np.median([track[1] for track in tracks])
    if not .08 * reference < np.ptp(correction) < 2.50 * reference:
        return None
    return correction[:, None] * right


def refine(shot, width, fps, dest=None, *, height=None):
    if shot.get('seat_camera_travel') or not shot.get('near_seats'):
        return False
    with np.load(shot['camera'], allow_pickle=False) as src:
        camera = dict(src)
    mats = camera['camera_to_world']
    intrinsics = camera.get('intrinsics_frames', np.broadcast_to(camera['intrinsics'], (len(mats), 3, 3)))
    if height is None:
        height = 2 * camera['intrinsics'][1, 2]
    seats = shot['near_seats']
    depths = _metric_depths(mats, intrinsics, width, height, seats)
    fitted = {}
    delta = _travel(mats, intrinsics, width, seats, depths, fps, fitted)
    if delta is None:
        return False
    parent = Path(dest) if dest else Path(shot['camera']).parents[1]
    folder = Path(tempfile.mkdtemp(prefix='seat-camera-', dir=parent))
    poses = []
    try:
        mats[:, :3, 3] += delta
        np.savez_compressed(folder/'camera.npz', **camera)
        for i, actor in enumerate(shot['actors']):
            with np.load(actor['data'], allow_pickle=False) as src:
                pose = dict(src)
            for key in ('root_positions', 'block_root_positions'):
                if key in pose:
                    pose[key] += delta[pose['indices'].astype(int)]
            path = folder/f'actor-{i}.npz'
            np.savez_compressed(path, **pose)
            poses.append(path)
    except Exception:
        shutil.rmtree(folder)
        raise
    shot.setdefault('unrefined_camera', shot['camera'])
    shot['camera'] = str(folder/'camera.npz')
    for actor, path in zip(shot['actors'], poses):
        actor.setdefault('unrefined_data', actor['data'])
        actor['data'] = str(path)
    for i, plane in fitted.items():
        seats[i]['camera_depth_m'] = plane
    shot['seat_camera_travel'] = dict(translation_m=float(np.linalg.norm(np.ptp(delta, axis=0))),
                                     reference_depth_m=float(np.median(list(fitted.values()))),
                                     metric_source='standard_seat_angular_height')
    return True
