"""Trace a measured grasp between two independent source exposures."""
import numpy as np


def _features(image, row, scale, *, palm):
    import cv2
    mask = np.zeros(image.shape, np.uint8)
    points = np.asarray(row['palm' if palm else 'axis'], np.float32)*scale
    if palm:
        cv2.fillConvexPoly(mask, cv2.convexHull(np.rint(points).astype(np.int32)), 255)
    else:
        width = max(2, round(row['width']*scale*.8))
        cv2.polylines(mask, [np.rint(points).astype(np.int32)], False, 255, width)
    found = cv2.goodFeaturesToTrack(image, 48, .008, 2, mask=mask, blockSize=5)
    if found is None or len(found) < 5:
        return None
    return found[:, 0]


def _trace(images, row, scale, palm):
    import cv2
    seeds = _features(images[0], row, scale, palm=palm)
    if seeds is None:
        return None
    origin = seeds.copy()
    targets = np.asarray(row['palm' if palm else 'axis'], np.float32)*scale
    trajectory = [targets]
    for old, new in zip(images, images[1:]):
        nxt, ok, _ = cv2.calcOpticalFlowPyrLK(old, new, seeds, None, winSize=(15, 15), maxLevel=2)
        if nxt is None:
            return None
        back, seen, _ = cv2.calcOpticalFlowPyrLK(new, old, nxt, None, winSize=(15, 15), maxLevel=2)
        if back is None:
            return None
        reliable = ok.ravel().astype(bool) & seen.ravel().astype(bool)
        reliable &= np.linalg.norm(back-seeds, axis=1) < .85
        origin, seeds = origin[reliable], nxt[reliable]
        if len(seeds) < 5:
            return None
        # Track the original image features through the interval. Transform only
        # the local palm or the local prop, so an independently moving background
        # does not become the motion of either.
        affine, mask = cv2.estimateAffinePartial2D(origin, seeds, method=cv2.RANSAC,
                                                   ransacReprojThreshold=1.5, maxIters=150)
        if affine is None or mask.sum() < max(5, .68*len(seeds)):
            return None
        if not .8 < np.linalg.norm(affine[0, :2]) < 1.25:
            return None
        origin, seeds = origin[mask.ravel()!=0], seeds[mask.ravel()!=0]
        trajectory.append(targets @ affine[:, :2].T+affine[:, 2])
    return np.asarray(trajectory)/scale


def _paired_trace(images, a, b, scale, palm):
    left = _trace(images, a, scale, palm)
    right = _trace(images[::-1], b, scale, palm)
    if left is None or right is None:
        return None
    right = right[::-1]
    distance = np.linalg.norm(left-right, axis=2)
    if palm:
        span = min(np.linalg.norm(np.subtract(v['palm'][0],v['palm'][9])) for v in (a,b))
        if distance[:,0].max() > max(3., .20*span) or np.percentile(distance[:,[0,5,9,13,17]],80) > .20*span:
            return None
    elif np.percentile(distance, 75, axis=1).max() > max(3., .28*min(a['width'], b['width'])):
        return None
    t = np.linspace(0., 1., len(images))[:,None,None]
    return left*(1.-t)+right*t


def connect(video, groups, fps, cancel):
    """Bridge only intervals proven by both the object's texture and the palm."""
    import cv2
    by_hand = {}
    for group in groups:
        key = (group['track'], group['run'], group['joint'])
        by_hand.setdefault(key, {}).update({r['frame']:r for r in group['views']})
    cap = cv2.VideoCapture(str(video))
    paths = []
    try:
        w, h = int(cap.get(3)), int(cap.get(4))
        if min(w, h) < 8:
            return paths
        scale = min(1., 720/max(w, h))
        for (track, run, joint), views in by_hand.items():
            anchors = sorted(views)
            chain = {}
            for first, last in zip(anchors, anchors[1:]):
                cancel()
                if last-first > min(60, 1.5*fps):
                    chain = {}
                    continue
                cap.set(cv2.CAP_PROP_POS_FRAMES, first)
                images = []
                for _ in range(first, last+1):
                    ok, image = cap.read()
                    if not ok:
                        break
                    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                    images.append(cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA))
                if len(images) != last-first+1:
                    chain = {}
                    continue
                a, b = views[first], views[last]
                axis = _paired_trace(images, a, b, scale, False)
                palm = _paired_trace(images, a, b, scale, True) if axis is not None else None
                if palm is None:
                    chain = {}
                    continue
                if not chain:
                    chain = dict(track=track, run=run, joint=joint, first=first,
                                 anchors=[first], wrist=[palm[0,0].round(3).tolist()],
                                 axis=[axis[0].round(3).tolist()])
                    paths.append(chain)
                chain['anchors'].append(last)
                chain['wrist'].extend(palm[1:,0].round(3).tolist())
                chain['axis'].extend(axis[1:].round(3).tolist())
    finally:
        cap.release()
    return paths
