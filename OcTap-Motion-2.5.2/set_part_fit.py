"""Project editable prop geometry and evaluate independent silhouettes."""
import numpy as np

def projected_mask(vertices, faces, camera, intrinsics, size, raster):
    import cv2

    xyz = (np.asarray(vertices) - camera[:3, 3]) @ camera[:3, :3] * (1., -1., -1.)
    if not np.isfinite(xyz).all() or np.any(xyz[:, 2] <= .04):
        return None
    uv = xyz @ intrinsics.T
    pixels = np.rint(uv[:, :2] / uv[:, 2:] * (np.asarray(raster) / size))
    pixels = pixels.clip(-1_000_000., 1_000_000.).astype(np.int32)
    mask = np.zeros(raster[::-1], dtype=np.uint8)
    for face in faces:
        cv2.fillPoly(mask, [pixels[list(face)]], 1)
    return mask.astype(bool)


def _overlap(one, other):
    return float(np.count_nonzero(one & other) / max(1, np.count_nonzero(one | other)))


def small_mask_alignment(candidate, source, *, sample_step=1):
    actual = np.column_stack(np.nonzero(source))
    predicted = np.column_stack(np.nonzero(candidate))
    offset = actual.mean(0)-predicted.mean(0) if len(actual) and len(predicted) else None
    ratio = float(len(predicted)/max(1,len(actual)))
    distance = float(np.linalg.norm(offset)) * sample_step if offset is not None else None
    fraction = float(np.linalg.norm(offset / np.maximum(1,np.ptp(actual,axis=0)))) if offset is not None else None
    return dict(center_error_fraction=fraction,center_error_px=distance,area_ratio=ratio,
                matches=fraction is not None and fraction<=.25 and .6<=ratio<=1.6)


def score_masks(candidate, source, baseline, foreground):
    """Evaluate geometry and conservative foreground conflict on one witness."""
    area = int(source.sum())
    previous = _overlap(baseline, source)
    iou = _overlap(candidate, source)
    before = int(np.count_nonzero((baseline ^ source) & foreground))
    after = int(np.count_nonzero((candidate ^ source) & foreground))
    report = dict(box_iou=previous, part_iou=iou, box_actor_overlap_error=before,
                  part_actor_overlap_error=after, area_fraction=area/source.size)
    if area / source.size < .005:
        alignment = small_mask_alignment(candidate,source)
        shape_matches = alignment.pop('matches')
        report.update(alignment)
    else:
        shape_matches = iou >= .50 and iou >= previous - .03
    report['accepted'] = shape_matches and after <= before
    return report
