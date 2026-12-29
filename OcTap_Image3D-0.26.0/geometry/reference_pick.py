"""Reference-plane picking, independent of Blender and image pixels."""
import math

import numpy as np


def plane_hit(origin, direction, matrix, width, height):
    """Return forward ray distance for a hit inside the displayed image plane."""
    if min(width, height) <= 0:
        return None
    try:
        inverse = np.linalg.inv(np.asarray(matrix, dtype=float))
        origin = inverse @ np.append(origin, 1.)
        direction = inverse[:3, :3] @ np.asarray(direction, dtype=float)
    except (ValueError, np.linalg.LinAlgError):
        return None
    if not np.all(np.isfinite(origin)) or not np.all(np.isfinite(direction)) or abs(direction[2]) < 1e-9:
        return None
    distance = -origin[2] / direction[2]
    if distance < 0:
        return None
    point = origin[:3] + direction * distance
    if abs(point[0]) > width * .5 or abs(point[1]) > height * .5:
        return None
    return float(distance)


def defer_click(mode, different_reference):
    """Polyline clicks on the current image still place their first vertex."""
    return mode != 'POLYLINE' or different_reference


def dragged(start, current, threshold=4.):
    return math.dist(start, current) > threshold
