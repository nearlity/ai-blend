"""Measure the lower outline of a single verified biped using the original shot clock."""
from pathlib import Path

import numpy as np


def _bottom(image, box, points):
    import cv2
    if not np.isfinite(box).all() or not np.isfinite(points).all():
        return np.nan
    x, y, right, bottom = box
    width, height = right-x, bottom-y
    if width < 30 or height < 50 or bottom >= .995 * image.shape[0]:
        return np.nan
    x0, y0 = max(0, int(x-.10*width)), max(0, int(y-.06*height))
    x1 = min(image.shape[1], int(right+.10*width+1))
    y1 = min(image.shape[0], int(bottom+.085*height+1))
    if x1-x0 < 16 or y1-y0 < 24:
        return np.nan
    roi = image[y0:y1, x0:x1]
    scale = min(1., 132 / max(roi.shape[:2]))
    small = cv2.resize(roi, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    sh, sw = small.shape[:2]
    origin = np.array([x0,y0])
    left, top = np.rint((np.array(box[:2])-origin)*scale).astype(int)
    right, bottom = np.rint((np.array(box[2:])-origin)*scale).astype(int)
    area = (right-left)*(bottom-top)
    mask = np.zeros((sh,sw), np.uint8)
    mask[max(1,top):min(sh-1,bottom+1), max(1,left):min(sw-1,right+1)] = cv2.GC_PR_FGD
    trunk = points[[5,6,12,11]]
    if trunk[:,2].min() < .17:
        return np.nan
    quad = (trunk[:,:2]-origin)*scale
    core = np.rint(quad.mean(0) + .45*(quad-quad.mean(0))).astype('int32')
    if ((core<1).any() or (core[:,0]>=sw-1).any() or (core[:,1]>=sh-1).any()
            or cv2.contourArea(core) < .009*area):
        return np.nan
    cv2.fillConvexPoly(mask, cv2.convexHull(core), cv2.GC_FGD)
    try:
        cv2.grabCut(small, mask, None, np.zeros((1,65)), np.zeros((1,65)), 1, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return np.nan
    # Isolate the component connected to the torso. A thin trailing prop
    # or detached shadow must not become the character's support.
    binary = cv2.morphologyEx(mask % 2, cv2.MORPH_OPEN, np.ones((3,3),np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(binary)
    cx, cy = np.rint(core.mean(0)).astype(int)
    label = labels[cy,cx]
    if not label or not .18*area < stats[label,4] < .88*area:
        return np.nan
    rows = np.flatnonzero((labels==label).sum(1) >= max(3,round(.07*(right-left))))
    if not len(rows):
        return np.nan
    last = rows[-1]
    value = y0 + last / scale
    if (value < box[3]-.28*height or value+.14*height < np.median(points[15:17,1])
            or not top+.60*(bottom-top) < last < sh-1 or last > bottom+2):
        return np.nan
    return value


def measure(source, runs, points, cancel):
    """NaN marks cropped, weak, disconnected, or ambiguous outlines."""
    result = np.full(len(points), np.nan, dtype=np.float32)
    if not Path(source).is_file():
        return result
    import cv2
    cv2.setRNGSeed(0)
    cap = cv2.VideoCapture(str(source))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps <= 0:
            return result
        frame = -1
        for run in runs:
            for i, box in enumerate(run['boxes']):
                cancel()
                index = run['first']+i
                if not 0 <= index < len(points):
                    continue
                target = round(index * fps / 30.)
                while frame < target:
                    if not cap.grab():
                        return result
                    frame += 1
                ok, image = cap.retrieve()
                if ok:
                    result[index] = _bottom(image, box, points[index])
        return result
    finally:
        cap.release()
