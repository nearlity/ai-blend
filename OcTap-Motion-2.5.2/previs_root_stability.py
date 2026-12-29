"""Correct camera-space root oscillation supported by shoulders, hips and independent limbs."""
import numpy as np

try:
    from . import previs_geometry as geometry
    from .previs_temporal_review import reversals
except ImportError:
    import previs_geometry as geometry
    from previs_temporal_review import reversals


def refit(landmarks, roots, intrinsics, keypoints, width, height, fps):
    """Keep depth and the native pose; verify every move against measured pixels."""
    size = np.array([width, height])
    observed = np.asarray(keypoints)[:, geometry.COCO]
    visible = ((observed[:, :, 2] >= .65) & np.isfinite(observed).all(2)
               & (observed[:, :, :2] > 1).all(2) & (observed[:, :, :2] < size-1).all(2))
    trunk = [0, 1, 6, 7]  # shoulders and hips in the limb-only array
    if len(roots) < 3 or not np.any(visible[:, trunk].sum(1) >= 2):
        return roots, {}
    xyz = landmarks + roots[:, None]
    visible &= xyz[:, :, 2] > .15
    def project(points):
        pixel = np.einsum('fij,fkj->fki', intrinsics, points)
        return pixel[:, :, :2] / np.maximum(pixel[:, :, 2:], 1e-8)
    source = np.where(visible[:, :, None], observed[:, :, :2], np.nan)
    residual = project(xyz) - source
    scores = reversals(source, residual, fps)
    limit = max(1.5, .005*height)
    active = np.flatnonzero((scores[:, trunk] > limit).sum(1) >= 2)
    correction = np.zeros_like(roots)
    for i in active:
        # Require both a real excursion and agreeing witnesses from the torso.
        # Limbs are held out of the fit, including both ankles used for support.
        continuous = visible[i-1:i+2].all(0)
        anchors = [j for j in trunk if continuous[j] and scores[i,j] > limit]
        other = continuous.copy()
        other[trunk] = False
        if len(anchors) < 2 or not other.any():
            continue
        impulse = residual[i] - .5*(residual[i-1]+residual[i+1])
        target = np.median(impulse[anchors], axis=0)
        magnitude = np.linalg.norm(target)
        if magnitude < limit or np.max(np.linalg.norm(impulse[anchors]-target,axis=1)) > .65*magnitude:
            continue
        # The same translation projects farther for closer joints. Keep the
        # metric depth fixed and bound the adjustment before checking the limbs.
        move = (-target * np.median(xyz[i,anchors,2]) /
                intrinsics[i, (0,1), (0,1)]) * min(.65, .025*height/magnitude)
        delta = move*intrinsics[i, (0,1), (0,1)] / xyz[i,:,2:3]
        old = np.linalg.norm(residual[i], axis=1)
        new = np.linalg.norm(residual[i]+delta, axis=1)
        if (np.any(new > old + .4*limit) or np.any((old <= .02*height) & (new > .02*height))
                or np.mean(new[other]) > np.mean(old[other])
                or np.median(np.linalg.norm((impulse+delta)[other],axis=1)) >= np.median(np.linalg.norm(impulse[other],axis=1))):
            continue
        correction[i,:2] = move
    if not correction.any():
        return roots, {}
    adjusted = roots + correction
    final = project(landmarks+adjusted[:,None])-source
    new_scores = reversals(source, final, fps)
    before = np.nan_to_num(scores)
    after = np.nan_to_num(new_scores)
    if (np.any(after > before + .25*limit)
            or np.maximum(after-limit,0).sum() >= np.maximum(before-limit,0).sum()):
        return roots, {}
    return adjusted, dict(frames=int(np.any(correction,axis=1).sum()),
                          peak_correction_m=float(np.linalg.norm(correction,axis=1).max()),
                          threshold_px=float(limit))


def source_points(manifest, row, run, width, height, fps, count):
    """Use native detector exposures, removing points that another actor could own."""
    try:
        from . import previs_source_joints as source
    except ImportError:
        import previs_source_joints as source
    try:
        boxes = source._run_boxes(run)
        if boxes is None:
            return None
        wh = np.array([manifest['width'], manifest['height']])
        size = np.array([width,height])
        reading = source._row_frames(row,run,boxes,fps,manifest['fps'],size,wh,count)
        if reading is None:
            return None
        frames,ticks,points,valid = reading
        for rival in manifest['tracks']:
            if str(rival['id']) == str(row['person_id']):
                continue
            for rival_run in rival['runs']:
                observed = source._run_boxes(rival_run)
                if observed is None:
                    continue
                offsets = ticks-int(rival_run['first'])
                active = (offsets>=0) & (offsets<len(observed))
                box = observed[offsets[active],None]
                xy = points[active,:,:2]
                valid[active] &= ~((xy >= box[:,:,:2]) & (xy <= box[:,:,2:])).all(2)
        result = np.zeros((count,17,3),dtype=np.float32)
        points[:,:,2] = np.where(valid,points[:,:,2],0.)
        points[:,:,:2] *= size/wh
        result[frames] = points
        return result
    except source._ERRORS:
        return None
