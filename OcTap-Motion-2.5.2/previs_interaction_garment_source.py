"""Find performer-owned sleeve pixels while two bodies overlap at the image edge."""

import numpy as np


def sample_frames(fps, independent, targets, direct, peer_crop):
    # Both identities need an independent body, a cropped partner and a
    # temporally separate confirmed face. Avoid interrupting a visible face.
    active = np.flatnonzero(independent)
    seen = np.flatnonzero(np.isfinite(direct).all(1))
    if not len(active) or not len(seen):
        return []
    step = max(2, round(.09 * fps))
    eligible = []
    for f in active:
        if not peer_crop[f] or not np.isfinite(targets[f]).all():
            continue
        distance = np.min(abs(seen - f))
        if .10 * fps < distance <= .40 * fps:
            eligible.append(int(f))
    if not eligible:
        return []
    result = []
    for run in np.split(eligible, np.flatnonzero(np.diff(eligible) > 1) + 1):
        if len(run) < 2:
            continue
        sampled = run[(run - active[0]) % step == 0]
        # A short real overlap may straddle the sampling grid with just one
        # exposure. Both ends can be checked independently in the source.
        result.extend(map(int, sampled if len(sampled) >= 2 else run[[0, -1]]))
    return result


def _inside(mask, xy):
    x, y = np.rint(xy).astype(int)
    return 0 <= y < mask.shape[0] and 0 <= x < mask.shape[1] and mask[y, x]


def _connected_garment(raw, bgr, pose, span):
    import cv2
    clean = cv2.morphologyEx(raw.astype('uint8'), cv2.MORPH_OPEN, np.ones((3,3), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(clean, 8)
    if count < 2:
        return clean.astype(bool)
    core_id = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    core = labels == core_id
    distance = cv2.distanceTransform((~core).astype('uint8'), cv2.DIST_L2, 5)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(float)
    color = np.median(lab[core], axis=0)
    valid = core.copy()
    for i in range(1, count):
        if i == core_id or stats[i, cv2.CC_STAT_AREA] < max(25, .045 * core.sum()):
            continue
        piece = labels == i
        if (distance[piece].min() > .32 * span
                or np.linalg.norm((np.median(lab[piece], axis=0)-color)*[.45,1.,1.]) > 30):
            continue
        near = cv2.distanceTransform((~piece).astype('uint8'), cv2.DIST_L2, 5) < .45 * span
        if any(q[2] > .24 and _inside(near, q[:2]) for q in pose[7:11]):
            valid |= piece
    return valid


def measure(predictor, bgr, pair, tracks, target, source_size):
    """Return an observed garment patch in normalized source coordinates."""
    import cv2
    native = np.asarray(bgr.shape[:2][::-1])
    width = min(480, native[0])
    size = np.array([width, max(2, round(width*native[1]/native[0]))])
    scale = size / source_size
    poses = np.asarray(tracks).copy()
    poses[:,:,:2] *= scale
    own, peer = poses
    shoulder, hip = own[5:7,:2].mean(0), own[11:13,:2].mean(0)
    span = np.linalg.norm(shoulder-hip)
    if own[11:13,2].min() < .40 or own[5:7,2].max() < .32 or span < 12:
        return None
    seeds = np.array([shoulder*w + hip*(1-w) for w in (.3,.5,.72)])
    masks = [cv2.resize(m.astype('uint8'), tuple(size), interpolation=cv2.INTER_NEAREST)>0 for m in pair]
    if sum(_inside(masks[0], q) for q in seeds) >= 2:
        return None
    negatives = [q[:2] for q in peer[[5,6,7,8,11,12,13,14,15,16]]
                 if q[2] > .47 and np.linalg.norm(seeds-q[:2],axis=1).min() > max(8,.20*span)]
    if len(negatives) < 2:
        return None
    lower = [q[:2] for q in own[13:17] if q[2] > .45]
    points = np.vstack([*seeds, *negatives, *lower])
    predictor.set_image(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    candidates, scores, _ = predictor.predict(point_coords=(points*native/size).astype('float32'),
        point_labels=np.r_[np.ones(len(seeds)), np.zeros(len(points)-len(seeds))].astype('int32'),
        multimask_output=True)
    image = cv2.resize(bgr, tuple(size), interpolation=cv2.INTER_AREA)
    for j in np.argsort(-scores):
        area = cv2.resize(candidates[j].astype('uint8'), tuple(size), interpolation=cv2.INTER_NEAREST)>0
        if not .35*span**2 <= area.sum() <= 5*span**2 or sum(_inside(area, q) for q in seeds)<2:
            continue
        if masks[1][area].mean() > .14 or masks[0][area].mean() > .28:
            continue
        garment = _connected_garment(area, image, own, span) & ~masks[1]
        center = np.rint(target*scale).astype(int)
        # Compare the same fractional screen region on variable aspect ratios.
        rad = max(3, round(.045 * size[1]))
        if np.any(center-rad < 0) or np.any(center+rad >= size):
            continue
        x,y = center
        patch = garment[y-rad:y+rad+1, x-rad:x+rad+1]
        if patch.mean() < .64:
            continue
        return dict(mask=patch, origin=(center-rad)/size, spacing=1./size)
    return None
