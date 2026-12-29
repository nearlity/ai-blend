"""Follow an observed face only while local texture and its original moving region agree."""
import cv2
import numpy as np


_LIFT = np.uint8(255 * (np.arange(256) / 255) ** .52)


def _texture(frame):
    return cv2.LUT(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), _LIFT)


def _estimate(before, after, center, diameter, expected):
    h, w = before.shape
    y, x = np.ogrid[:h, :w]
    mask = np.uint8((x-center[0])**2 + (y-center[1])**2 < (.54*diameter)**2)
    points = cv2.goodFeaturesToTrack(before, 50, .004, 1.7, mask=mask)
    if points is None or len(points) < 4:
        return None
    initial = points + np.float32(expected-center).reshape(1, 1, 2)
    options = dict(winSize=(13, 13), maxLevel=2, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
    moved, valid, _ = cv2.calcOpticalFlowPyrLK(before, after, points, initial, **options)
    if moved is None or valid is None:
        return None
    returned, reverse_valid, _ = cv2.calcOpticalFlowPyrLK(after, before, moved, points.copy(), **options)
    if returned is None or reverse_valid is None:
        return None
    reverse_error = np.linalg.norm(returned-points, axis=2).ravel()
    good = (reverse_error < 1.5) & (valid.ravel() != 0) & (reverse_valid.ravel() != 0)
    a, b = points[good, 0], moved[good, 0]
    if len(a) < 4:
        return None
    matrix, inliers = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=1.6)
    if matrix is None or inliers is None:
        return None
    keep = inliers.ravel().astype(bool)
    if keep.sum() < 4:
        return None
    transformed = matrix @ np.r_[center, 1.]
    scale = float(np.linalg.norm(matrix[0, :2]))
    span = np.ptp(a[keep], axis=0) / diameter
    residual = np.linalg.norm(a @ matrix[:, :2].T + matrix[:, 2] - b, axis=1)
    fb = float(np.median(reverse_error[good][keep]))
    err = float(np.median(residual[keep]))
    if (keep.mean() < .42 or fb > 1.0 or err > 1.2 or not .72 <= scale <= 1.30 or
            span.min() < .15 or span.max() < .33):
        return None
    return dict(center=transformed.tolist(), scale=scale, roll=float(np.arctan2(matrix[1, 0], matrix[0, 0])),
                points=int(keep.sum()), fraction=float(keep.mean()), median_fb=fb, median_native_residual=err,
                span=span.tolist(), seed_error=float(np.linalg.norm(transformed-expected)), matrix=matrix.tolist())


def follow(cap, first, group, trajectory, fps):
    if len(group) < 3:
        return [], []
    source_tracks = dict(trajectory)
    end, direct, _ = group[-1]
    direct = np.asarray(direct, dtype=float)
    anchors = group[-3:]
    if any(f not in source_tracks or face[2] <= 0 or
           np.linalg.norm(face[:2]-source_tracks[f][:2]) > .55*face[2] for f, face, _ in anchors):
        return [], []
    region = source_tracks[end]
    if region[2] <= 0:
        return [], []

    def read(frame):
        cap.set(cv2.CAP_PROP_POS_FRAMES, first+frame)
        ok, image = cap.read()
        return _texture(image) if ok else None

    original = read(end)
    if original is None:
        return [], []
    previous_frame, previous_face = original, direct
    additions, observations = [], []
    stop = min(max(source_tracks)+1, end+1+max(1, round(.16*fps)))
    for f in range(end+1, stop):
        if f not in source_tracks:
            break
        seed = source_tracks[f]
        ratio = seed[2]/region[2]
        if not .60 < ratio < 1.45:
            break
        current = read(f)
        if current is None:
            break
        expected = seed[:2] + (direct[:2]-region[:2])*ratio
        local = _estimate(previous_frame, current, previous_face[:2], previous_face[2], expected)
        fixed = _estimate(original, current, direct[:2], direct[2], expected)
        if local is None or fixed is None or max(local['seed_error'], fixed['seed_error']) > max(2., .21*direct[2]):
            break
        delta = np.subtract(local['center'], fixed['center'])
        if np.linalg.norm(delta) > .17*direct[2]:
            break
        face = direct.copy()
        face[:2] = np.asarray(fixed['center']) + .5*delta
        face[2] *= fixed['scale']
        face[3] += fixed['roll']
        face[-1] = 0.  # Texture is not a new face-detector observation.
        additions.append((f, face))
        observations.append(dict(frame=f, source_center=expected.tolist(), reference=fixed, previous=local))
        previous_frame, previous_face = current, face
    return additions, observations
