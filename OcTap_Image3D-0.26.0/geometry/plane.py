"""A centered XY image plane, with its front normal along +Z."""

import math


def plane_geometry(pixel_width, pixel_height, height):
    if pixel_width <= 0 or pixel_height <= 0:
        raise ValueError("图片尺寸必须大于零")
    if not math.isfinite(height) or height <= 0:
        raise ValueError("平面高度必须是大于零的有限数值")
    width = height * pixel_width / pixel_height
    if not math.isfinite(width):
        raise ValueError("计算后的平面宽度无效")
    vertices = [(-width / 2, -height / 2, 0), (width / 2, -height / 2, 0),
                (width / 2, height / 2, 0), (-width / 2, height / 2, 0)]
    return vertices, [(0, 1, 2, 3)], [(0, 0), (1, 0), (1, 1), (0, 1)]
