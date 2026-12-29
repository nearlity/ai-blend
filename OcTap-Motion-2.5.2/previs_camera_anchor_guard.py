"""Verify large registered-depth camera excursions against independent image bearings."""
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

if __package__:
    from . import previs_background as background
else:
    import previs_background as background


KEY = 'background_anchor_review_v1'


def _baseline(video, E):
    """Compare two estimates in the depth model's native, non-metric units."""
    path = Path(video).parent/'da3-raw.npz'
    if not path.is_file():
        return None
    try:
        with np.load(path, allow_pickle=False) as data:
            ix = data['indices'].astype(int)
            ext = data['extrinsics']
            depth = data['depth'][:, ::12, ::12]
    except (BadZipFile, OSError, KeyError, ValueError, IndexError):
        return None
    if (ix.ndim != 1 or len(ix) < 7 or ix[0] != 0 or ix[-1] < .9*(len(E)-1)
            or ix[-1] >= len(E) or np.any(np.diff(ix) < 1) or ext.shape != (len(ix), 3, 4)
            or not np.isfinite(ext).all()):
        return None
    valid = depth[np.isfinite(depth) & (depth > 0.)]
    if not len(valid):
        return None
    distance = np.median(valid)

    def span(pose):
        centers = -np.einsum('nji,nj->ni', pose[:, :3, :3], pose[:, :3, 3])
        return float(np.linalg.norm(np.ptp(centers, axis=0))/distance)

    raw, fitted = span(ext), span(E[ix])
    if not (raw < .06 and fitted > max(.24, 5.*raw)):
        return None
    return ix, ext, distance, dict(depth_span=raw, registered_span=fitted)


def _witness(a, b, K, relative, rotation, size):
    """A real translation must put each fixed point on its epipolar line, at any depth."""
    inv = np.linalg.inv(K)
    rays = np.column_stack((a, np.ones(len(a)))) @ inv.T
    target = np.column_stack((b, np.ones(len(b))))
    line = np.cross(rays @ relative[:3, :3].T, relative[:3, 3]) @ inv
    epipolar = np.abs((target*line).sum(1))/np.maximum(np.linalg.norm(line[:, :2], axis=1), 1.e-9)
    pred = rays @ rotation.T @ K.T
    if np.any(pred[:, 2] <= 0.):
        return None
    error = np.linalg.norm(b-pred[:, :2]/pred[:, 2, None], axis=1)
    width = size[0]
    # A single texture or a moving object cannot overturn the whole camera.
    bins = np.floor(a/size*[4, 3]).astype(int)
    votes = []
    for cell in np.unique(bins, axis=0):
        mask = (bins == cell).all(1)
        if (mask.sum() >= 4 and np.median(error[mask]) < .003*width
                and np.median(epipolar[mask]) > .005*width):
            votes.append(cell)
    broad = (len(votes) >= 4 and np.ptp(np.array(votes)[:, 0]) >= 2
             and np.ptp(np.array(votes)[:, 1]) >= 1)
    return dict(matches=len(a), rotation_px=float(np.median(error)), epipolar_px=float(np.median(epipolar)),
                regions=len(votes), contradiction=bool(broad and np.median(error) < .0025*width
                                                     and np.median(epipolar) > .005*width))


def _pair(gray, mask, other, allowed, K, relative, rotation):
    import cv2
    points = cv2.goodFeaturesToTrack(gray, 240, .008, 4, mask=mask, blockSize=5)
    if points is None or len(points) < 40:
        return None
    a = points[:, 0]
    predicted = cv2.perspectiveTransform(points, K @ rotation @ np.linalg.inv(K))[:, 0].copy()
    options = dict(winSize=(17, 17), maxLevel=2, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
    b, forward, err = cv2.calcOpticalFlowPyrLK(gray, other, a, predicted, **options)
    if b is None:
        return None
    back, reverse, _ = cv2.calcOpticalFlowPyrLK(other, gray, b, a.copy(), **options)
    if back is None:
        return None
    h, w = gray.shape
    keep = ((forward[:, 0] > 0) & (reverse[:, 0] > 0) & (np.linalg.norm(back-a, axis=1) < .9)
            & (err[:, 0] < 23.) & (b > 1.).all(1) & (b < [w-2, h-2]).all(1))
    x, y = np.rint(b[keep]).astype(int).T
    keep[keep] = allowed[y, x] > 0
    if keep.sum() < 40:
        return None
    return _witness(a[keep], b[keep], K, relative, rotation, (w, h))


def _review(video, people, K, E, fps, cancel, anchors, R):
    import cv2
    from scipy.spatial.transform import Rotation
    ix, raw, depth, details = anchors
    turns = R[ix[1:]] @ R[ix[:-1]].transpose(0, 2, 1)
    independent = raw[1:, :, :3] @ raw[:-1, :, :3].transpose(0, 2, 1)
    angles = Rotation.from_matrix(turns @ independent.transpose(0, 2, 1)).magnitude()
    # Small per-interval rotations can still accumulate into a translation
    # masquerading as a pan. Check long-baseline orientation as well.
    raw_turn = raw[:, :, :3] @ raw[0, :, :3].T
    residual = Rotation.from_matrix(R[ix] @ raw_turn.transpose(0, 2, 1)).magnitude()
    if np.max(angles) > np.deg2rad(2.) or np.max(residual) > np.deg2rad(3.):
        return None
    cap = cv2.VideoCapture(str(video))
    rows = []
    try:
        slot = 0
        for t in range(ix[-1]+1):
            cancel()
            if not cap.grab():
                return None
            if t != ix[slot]:
                continue
            ok, image = cap.retrieve()
            if not ok:
                return None
            h, w = image.shape[:2]
            sw = min(768, w)
            sh = round(h*sw/w)
            small = K.copy()
            small[:2] *= sw/w
            gray = cv2.cvtColor(cv2.resize(image, (sw, sh)), cv2.COLOR_BGR2GRAY)
            mask = background.background_mask(people, t, fps, sw, sh, source=(w, h))
            if slot:
                relative = E[t] @ np.linalg.inv(E[ix[slot-1]])
                row = _pair(previous, prior_mask, gray, mask, small, relative, turns[slot-1])
                if row is None or row['rotation_px'] > .012*sw:
                    return None
                row.update(first=int(ix[slot-1]), last=int(t), baseline=float(np.linalg.norm(relative[:3, 3])/depth))
                rows.append(row)
            previous, prior_mask = gray, mask
            slot += 1
    finally:
        cap.release()
    # One registration boundary alone can be a real dolly, a cut or a local mask gap.
    if (sum(r['contradiction'] and r['baseline'] > .10 for r in rows) < 2
            or np.mean([r['rotation_px'] < .004*sw for r in rows]) < .8):
        return None
    return dict(details, checks=rows)


def recover(video, people, K, E, report, fps, cancel):
    """Retain measured pans. Never rewrite the original camera-fit archive."""
    from scipy.spatial.transform import Rotation
    if (not video or len(E) < max(20, 2*fps) or 'focal_px' in report
            or report.get('verified_rotation_gaps_v1') or report.get('fixed_focal_pan_tail_v2')
            or report.get('verified_pan_tilt_tail_v1')):
        return E
    saved = report.get(KEY)
    if saved:
        curve = np.asarray(saved.get('rotations', []))
        if curve.shape != (len(E), 4) or not np.isfinite(curve).all() or np.any(np.linalg.norm(curve, axis=1) < .9):
            return E
        rotations = Rotation.from_quat(curve).as_matrix()
    else:
        links = report.get('registered_depth_anchors', [])
        if (report.get('rotation_only') or len(links) < 6 or report.get('supported_frames', 0) < .9*len(E)
                or not any(not .75 < entry.get('scale', 1.) < 1.35 for entry in links)):
            return E
        anchors = _baseline(video, E)
        if anchors is None:
            return E
        people = background.camera_input(video, people, len(E), fps)
        rotations, quality = background.track(video, people, K, len(E), fps, cancel)
        if any(row.get('inliers', 0) < 35 or max(row.get('coverage', (0., 0.))) < .65
               or row.get('error_px', np.inf) > 1.5 for row in quality[1:]):
            return E
        measured = _review(video, people, K, E, fps, cancel, anchors, rotations)
        if measured is None:
            return E
        report[KEY] = dict(measured, rotations=Rotation.from_matrix(rotations).as_quat().tolist())
    result = E.copy()
    result[:, :3, :3] = rotations @ E[0, :3, :3]
    result[:, :3, 3] = rotations @ E[0, :3, 3]
    report.update(rotation_only=True, motion_policy='multi-region background bearings; translation unresolved')
    return result
