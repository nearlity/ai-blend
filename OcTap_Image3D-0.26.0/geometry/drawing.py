"""Primitive drag outlines in image UV coordinates, without Blender dependencies.

The two drag positions describe opposite bounding-box corners. Physical image
width/height keep circles round on rectangular or scaled reference planes. Paths
are counterclockwise, omit the repeated closing point and are not clipped to UV
0..1; the caller decides how the outline intersects the image.
"""
from __future__ import annotations

import math
from numbers import Integral, Real


MODES = frozenset(("RECTANGLE", "CIRCLE", "ELLIPSE"))
MIN_SEGMENTS = 12
MAX_SEGMENTS = 512


def _number(value, name):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite number")
    try:
        result = float(value)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite number")
    return result


def _point(value, name):
    try:
        coordinates = tuple(value)
    except TypeError as exc:
        raise ValueError(f"{name} must contain two finite UV coordinates") from exc
    if len(coordinates) != 2:
        raise ValueError(f"{name} must contain two finite UV coordinates")
    return tuple(_number(coordinate, name) for coordinate in coordinates)


def primitive_path(mode, start_uv, end_uv, width, height, segments=64):
    """Return a CCW rectangle, circle or ellipse from opposite drag corners.

    Rectangle paths contain four corners. Curved paths contain ``segments``
    points (12..512, integer). A circle's physical diameter is the smaller drag
    extent, anchored at ``start_uv`` and extended with each drag-axis sign.
    Zero-area drags, invalid dimensions and non-finite input/results are rejected
    with ValueError. The supplied coordinate containers are never modified.
    """
    if not isinstance(mode, str) or mode not in MODES:
        raise ValueError("mode must be RECTANGLE, CIRCLE or ELLIPSE")
    if (isinstance(segments, bool) or not isinstance(segments, Integral)
            or not MIN_SEGMENTS <= segments <= MAX_SEGMENTS):
        raise ValueError("segments must be an integer between 12 and 512")
    width, height = _number(width, "width"), _number(height, "height")
    if width <= 0 or height <= 0:
        raise ValueError("physical width and height must be positive")
    start, end = _point(start_uv, "start_uv"), _point(end_uv, "end_uv")
    delta = (end[0] - start[0], end[1] - start[1])
    physical = (delta[0] * width, delta[1] * height)
    if any(not math.isfinite(value) or value == 0 for value in (*delta, *physical)):
        raise ValueError("drag must have finite nonzero extent on both axes")
    if mode == "CIRCLE":
        diameter = min(abs(value) for value in physical)
        delta = (math.copysign(diameter / width, delta[0]),
                 math.copysign(diameter / height, delta[1]))
        end = (start[0] + delta[0], start[1] + delta[1])
    left, right = sorted((start[0], end[0]))
    bottom, top = sorted((start[1], end[1]))
    if not left < right or not bottom < top:
        raise ValueError("drag is too small to represent a nonzero outline")
    if mode == "RECTANGLE":
        return [(left, bottom), (right, bottom), (right, top), (left, top)]
    radius_x, radius_y = (right - left) * .5, (top - bottom) * .5
    center = (left + radius_x, bottom + radius_y)
    if radius_x == 0 or radius_y == 0:
        raise ValueError("drag is too small to represent a nonzero outline")
    points = [(center[0] + radius_x * math.cos(index * math.tau / segments),
               center[1] + radius_y * math.sin(index * math.tau / segments))
              for index in range(segments)]
    if any(not math.isfinite(value) for point in points for value in point):
        raise ValueError("drag produced non-finite outline coordinates")
    return points
