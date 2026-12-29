"""Recover a rigid surface of revolution from independently segmented original exposures."""
from itertools import combinations

import numpy as np


LEVELS = np.linspace(0., 1., 19)


def _ball(mask, points):
    import cv2

    contours, _ = cv2.findContours(mask.astype('uint8'), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    outline = max(contours, key=cv2.contourArea)[:, 0].astype(float)
    hull = cv2.convexHull(outline.astype('float32'), returnPoints=False).ravel()
    if len(hull) < 7:
        return None
    anchors = outline[hull[np.linspace(0, len(hull)-1, min(18, len(hull)), dtype=int)]]
    diameter = np.ptp(points, axis=0).max()
    best = None
    # Fingers can hide part of the ball. Require a visible circular arc over
    # more than a semicircle, with the remaining source pixels inside it.
    for a, b, c in combinations(anchors, 3):
        matrix = np.stack((b-a, c-a))
        if abs(np.linalg.det(matrix)) < 3:
            continue
        center = np.linalg.solve(2*matrix, np.sum(np.stack((b,c))**2-a*a, axis=1))
        radius = np.linalg.norm(a-center)
        if not .4*diameter < radius < .73*diameter:
            continue
        distance = np.linalg.norm(outline-center, axis=1)
        tolerance = max(1.3, .045*radius)
        error = np.abs(distance-radius)
        valid = error < tolerance
        if not np.any(valid) or (distance > radius+tolerance).mean() > .075:
            continue
        arc = outline[valid]-center
        angles = np.arctan2(arc[:,1], arc[:,0])
        sectors = len(np.unique(np.floor((angles+np.pi)*12/np.pi).astype(int)%24))
        score = sectors, int(valid.sum()), -float(np.median(error[valid]))
        if sectors >= 15 and (best is None or score > best[0]):
            best = score, center, radius
    if best is None or len(points) < .60*np.pi*best[2]**2:
        return None
    radii = .5*np.sqrt(np.maximum(0, 1-(2*LEVELS-1)**2))
    return dict(center=best[1].tolist(), height=float(2*best[2]), direction=[0.,1.],
                radii=radii.tolist(), clipped_bottom=False)


def measure(mask, kind):
    import cv2

    mask = np.asarray(mask, dtype='uint8')
    if mask.ndim != 2 or not np.any(mask) or mask[0].any() or mask[:,[0,-1]].any():
        return None
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    index = 1+int(stats[1:,4].argmax()) if count > 1 else 0
    ys, xs = np.where(labels == index)
    if not index or len(xs) < 110 or len(xs) < .96*mask.sum():
        return None
    pts = np.column_stack((xs,ys))
    clipped = bool(mask[-1].any())
    if kind == 'sports ball':
        return None if clipped else _ball(labels == index, pts)
    if kind not in {'bottle','cup','vase','wine glass'}:
        return None
    eigenvalues, axes = np.linalg.eigh(np.cov(pts.T))
    direction = axes[:,-1]
    if direction[1] < 0:
        direction = -direction
    if direction[1] < .91 or eigenvalues[-1] < 2.2*eigenvalues[0]:
        return None
    right = np.array([direction[1], -direction[0]])
    y, x = pts @ direction, pts @ right
    top, bottom = np.percentile(y, [.3,99.7])
    height = bottom-top
    if height < 15:
        return None
    level = np.clip((y-top)/height, 0., 1.)
    middle, radii = [], []
    for h in LEVELS:
        strip = x[np.abs(level-h) <= max(.5/height, .027)]
        if len(strip) < 3:
            return None
        left, edge = np.percentile(strip,[2,98])
        middle.append(.5*(left+edge))
        radii.append(.5*(edge-left+1.)/height)
    axis = np.median(middle)
    if (min(radii) < .014 or max(radii) > .44 or np.percentile(np.abs(np.asarray(middle)-axis),85)
            > max(2., .25*np.median(radii)*height)):
        return None
    center = .5*(bottom+top)*direction+axis*right
    return dict(center=center.tolist(), height=float(height), direction=direction.tolist(),
                radii=radii, clipped_bottom=clipped)


def surface(radii, height, clipped_bottom, sides=24):
    vertices, faces, rings = [], [], []
    angle = np.linspace(0., 2*np.pi, sides, endpoint=False)
    for level, radius in reversed(list(zip(LEVELS,radii))):
        z = height*(.5-level)
        if radius < .005:
            rings.append([len(vertices)])
            vertices.append([0.,0.,z])
        else:
            rings.append(list(range(len(vertices),len(vertices)+sides)))
            vertices.extend(np.column_stack((radius*height*np.cos(angle), radius*height*np.sin(angle),
                                             np.full(sides,z))).tolist())
    for lower, upper in zip(rings,rings[1:]):
        for i in range(sides):
            j = (i+1)%sides
            if len(lower)==1:
                faces.append([lower[0],upper[j],upper[i]])
            elif len(upper)==1:
                faces.append([lower[i],lower[j],upper[0]])
            else:
                faces.append([lower[i],lower[j],upper[j],upper[i]])
    if len(rings[0]) > 1 and not clipped_bottom:
        faces.append(list(reversed(rings[0])))
    if len(rings[-1]) > 1:
        faces.append(rings[-1])
    return vertices, faces
