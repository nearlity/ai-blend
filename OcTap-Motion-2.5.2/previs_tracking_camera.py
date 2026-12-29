"""Recover long travelling shots from measured background flow and sparse depth cameras."""
from pathlib import Path

import numpy as np

if __package__:
    from . import previs_background as background
else:
    import previs_background as background


KEY = 'background_travel_v1'


def _measure(old, new, points, old_mask, mask, depth, K, raw_delta):
    import cv2
    from scipy.spatial.transform import Rotation
    if points is None or len(points) < 8:
        return None
    nxt, st, _ = cv2.calcOpticalFlowPyrLK(old, new, points, None)
    back, st2, _ = cv2.calcOpticalFlowPyrLK(new, old, nxt, None)
    a, b = points[:, 0], nxt[:, 0]
    xy = np.rint(b).astype(int)
    height, width = mask.shape
    valid = ((st[:, 0] != 0) & (st2[:, 0] != 0) & (np.linalg.norm(back[:, 0] - a, axis=1) < .8)
             & (xy[:, 0] >= 0) & (xy[:, 0] < width) & (xy[:, 1] >= 0) & (xy[:, 1] < height))
    valid[valid] &= mask[xy[valid, 1], xy[valid, 0]] > 0
    a, b = a[valid], b[valid]
    if len(a) < 8 or max(np.ptp(a, axis=0) / [width, height]) < .18:
        return None
    selected = background.distributed_support(a,b,(width,height))
    if selected is not None:
        a,b = a[selected],b[selected]
    hw = np.array(depth.shape[::-1])
    uv = np.clip(np.rint(a * hw / [width, height]).astype(int), 0, hw - 1)
    z = depth[uv[:, 1], uv[:, 0]]
    good = np.isfinite(z) & (z > .01)
    if good.sum() < 8:
        return None
    a, b, z = a[good], b[good], z[good]
    src = np.column_stack(((a - K[:2, 2]) / K.diagonal()[:2], np.ones(len(a)))) * z[:, None]
    target = (b - K[:2, 2]) / K.diagonal()[:2]
    raw = src @ raw_delta[:3, :3].T + raw_delta[:3, 3]
    if np.any(raw[:, 2] <= 0):
        return None
    raw_xy = raw[:, :2] / raw[:, 2:] * K.diagonal()[:2] + K[:2, 2]
    motion = np.median(b - a, axis=0)
    residual = np.median(np.linalg.norm(raw_xy - b, axis=1))
    amplitude = np.median(np.linalg.norm(b - a, axis=1))
    affine, _ = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=2.)
    confirmed = False
    if affine is not None:
        # Check dense background edges, including pixels never used as tracking
        # points. This also catches a coherent moving person leaking past a box.
        shape = (width, height)
        measured = cv2.warpAffine(old, affine, shape)
        common = (mask > 0) & (old_mask > 0) & (cv2.warpAffine(old_mask, affine, shape) > 254)
        edges = cv2.morphologyEx(new, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
        common &= edges > 10
        if np.count_nonzero(common) > .005 * width * height:
            before = np.mean(cv2.absdiff(old, new)[common])
            after = np.mean(cv2.absdiff(measured, new)[common])
            confirmed = before > 2 and after < .6 * before
    # Consume only the portion of the independently measured yaw that agrees
    # with the background bearings. The remaining parallax is a lateral move.
    angle = np.median(np.arctan(target[:, 0]) - np.arctan((a[:, 0] - K[0, 2]) / K[0, 0]))
    yaw = np.clip(Rotation.from_matrix(raw_delta[:3, :3]).as_rotvec()[1], min(0., angle), max(0., angle)) if residual < .8 * amplitude else 0.
    rotated = src @ Rotation.from_rotvec([0., yaw, 0.]).as_matrix().T
    shift = np.median(target * rotated[:, 2:] - rotated[:, :2], axis=0)
    reproj = (rotated[:, :2] + shift) / rotated[:, 2:] * K.diagonal()[:2] + K[:2, 2]
    fitted = np.median(np.linalg.norm(reproj - b, axis=1))
    if fitted > max(3., .38 * amplitude):
        return None
    return [float(yaw), *shift.tolist(), *motion.tolist(), float(residual), float(amplitude), float(fitted), float(confirmed)]


def _observations(video, people, K, first, count, fps, archive, cancel):
    import cv2
    from scipy.spatial.transform import Rotation, Slerp
    stride = max(1, round(fps / 10))
    at = np.unique(np.r_[np.arange(first, count, stride), count - 1])
    ids = archive['indices']
    if len(ids) < 4 or ids[-1] - ids[0] < .75 * (count - 1):
        return at, []
    source = np.tile(np.eye(4), (len(ids), 1, 1))
    source[:, :3] = archive['extrinsics']
    poses = np.linalg.inv(source)
    relative = source @ poses[0]
    turn = np.max(Rotation.from_matrix(relative[:, :3, :3]).magnitude())
    depths = archive['depth']
    if turn < np.deg2rad(3) and np.max(np.linalg.norm(relative[:, :3, 3], axis=1)) < .08 * np.median(depths):
        return at, []
    sample = np.clip(at, ids[0], ids[-1])
    sampled = np.tile(np.eye(4), (len(at), 1, 1))
    sampled[:, :3, :3] = Slerp(ids, Rotation.from_matrix(poses[:, :3, :3]))(sample).as_matrix()
    sampled[:, :3, 3] = np.column_stack([np.interp(sample, ids, poses[:, axis, 3]) for axis in range(3)])
    cap = cv2.VideoCapture(str(video))
    width = min(640, people['width'])
    height = round(width * people['height'] / people['width'])
    small = K.copy()
    small[0] *= width / people['width']
    small[1] *= height / people['height']
    rows = []
    try:
        if first:
            cap.set(cv2.CAP_PROP_POS_FRAMES, first)
        previous = None
        for i, frame in enumerate(at):
            cancel()
            for _ in range(frame - at[i - 1] - 1 if i else 0):
                if not cap.grab():
                    return at, []
            success, bgr = cap.read()
            if not success:
                return at, []
            gray = cv2.cvtColor(cv2.resize(bgr, (width, height)), cv2.COLOR_BGR2GRAY)
            mask = background.background_mask(people, frame, fps, width, height)
            if previous is not None:
                depth = depths[np.argmin(abs(ids - at[i - 1]))]
                row = _measure(previous, gray, points, old_mask, mask, depth, small, np.linalg.solve(sampled[i], sampled[i-1]))
                rows.append(row if row is not None else [np.nan] * 9)
            points = cv2.goodFeaturesToTrack(gray, 650, .003, 5, mask=mask, blockSize=5)
            previous, old_mask = gray, mask
    finally:
        cap.release()
    return at, np.asarray(rows)


def _trajectory(video, people, K, start, count, fps, archive, cancel):
    from scipy.ndimage import gaussian_filter1d
    at, rows = _observations(video, people, K, start, count, fps, archive, cancel)
    if not len(rows):
        return {}
    valid = np.isfinite(rows[:, 0])
    moving = valid & (rows[:, 6] > 3)
    blocks = np.array_split(valid, 3)
    if valid.mean() < .55 or min(np.mean(block) for block in blocks) < .30 or moving.sum() < max(10, .35 * len(rows)):
        return {}
    credible = rows[moving, 5] < .8 * rows[moving, 6]
    horizontal = abs(rows[moving, 3]) > 2 * abs(rows[moving, 4])
    travel = np.ptp(np.cumsum(np.where(valid, rows[:, 3], 0))) / min(640, people['width'])
    photo = rows[moving, 8].mean()
    if photo < .50 or (credible.mean() < .47 and (credible.mean() < .25 or photo < .65)) or horizontal.mean() < .75 or travel < .42:
        return {}
    # Short optical gaps may be crossed only between observations. Longer
    # gaps hold the camera; an off-screen actor cannot animate the camera.
    step = np.diff(at)
    midpoint = (at[:-1] + at[1:]) * .5
    velocity = rows[:, :3] / step[:, None]
    good = np.flatnonzero(valid)
    velocity = np.column_stack([np.interp(midpoint, midpoint[good], velocity[good, col], left=0., right=0.) for col in range(3)])
    for left, right in zip(good, good[1:]):
        if midpoint[right] - midpoint[left] > .55 * fps:
            velocity[left + 1:right] = 0.
    velocity = gaussian_filter1d(velocity, 1.15, axis=0, mode='nearest')
    return dict(first=int(start), frames=at.tolist(), increments=(velocity * step[:, None]).round(7).tolist(),
                measured_steps=int(valid.sum()), total_steps=len(rows), corroboration=round(float(credible.mean()), 3),
                photometric_confirmation=round(float(photo),3), horizontal_travel_widths=round(float(travel), 3),
                median_residual_px=round(float(np.median(rows[moving, 7])), 3))


def recover(video, people, K, E, report, fps, cancel=lambda: None):
    """Extend a failed fixed-anchor solution only with sustained and independent evidence."""
    from scipy.spatial.transform import Rotation
    rows = report.get('frames', [])
    if (len(rows) != len(E) or report.get('rotation_only') or 'focal_px' in report or not people.get('tracks')
            or any(report.get(key) for key in ('verified_rotation_gaps_v1','verified_pan_tilt_tail_v1','fixed_focal_pan_tail_v2'))):
        return E
    good = np.flatnonzero([row.get('inliers', 0) >= 15 for row in rows])
    start = int(good[-1]) if len(good) else 0
    if len(E) - start < 2.3 * fps or start > .42 * len(E):
        return E
    if KEY not in report:
        raw = Path(video).parent / 'da3-raw.npz'
        if not raw.is_file():
            return E
        with np.load(raw, allow_pickle=False) as archive:
            people = background.camera_input(video, people, len(E), fps)
            report[KEY] = _trajectory(video, people, K, start, len(E), fps, archive, cancel)
    data = report[KEY]
    if not data:
        return E
    at = np.asarray(data['frames'])
    yaw = np.r_[0., np.cumsum(np.asarray(data['increments'])[:, 0])]
    basis = Rotation.from_euler('y', yaw[:, None]).as_matrix()
    increments = np.column_stack((np.asarray(data['increments'])[:, 1:], np.zeros(len(at)-1)))
    # Integrated camera centres interpolate in a single shot-local world basis.
    centres = np.vstack((np.zeros(3), np.cumsum(-np.einsum('nji,nj->ni', basis[1:], increments), axis=0)))
    ticks = np.arange(start, len(E))
    rotations = Rotation.from_euler('y', np.interp(ticks, at, yaw)[:, None]).as_matrix()
    centres = np.column_stack([np.interp(ticks, at, column) for column in centres.T])
    relative = np.tile(np.eye(4), (len(ticks), 1, 1))
    relative[:, :3, :3] = rotations
    relative[:, :3, 3] = -np.einsum('nij,nj->ni', rotations, centres)
    result = E.copy()
    result[start:] = relative @ E[start]
    return result
