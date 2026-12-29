"""Relative-depth sampling and conservative surfaces; no Blender or AI imports.

All arrays use row-major order from bottom to top (UV's lower-left origin).
Source pixel centers span UV [0, 1]. A mesh cell is rejected when any source
pixel contributing to its bilinear footprint is invalid, or an adjacent source
pixel pair differs by more than ``jump_threshold``. The rectangular footprint
is deliberately conservative for both triangles in a cell.
"""

from array import array
import math


MAX_DEPTH_PIXELS = 16_777_216
MAX_VERTICES = 65_536
RESOLUTIONS = (64, 128, 256)
ASPECT_POLICIES = ("REJECT", "CENTER_CROP")


def _positive_dimension(value, name):
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{name}必须为正整数")
    return value


def _finite(value, name):
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name}必须为有限数值") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name}必须为有限数值")
    return result


def depth_uv_transform(width, height, target_aspect=None, aspect_policy="REJECT"):
    """Map original-image UV to depth UV; cropping never changes image UV."""
    _positive_dimension(width, "深度宽度")
    _positive_dimension(height, "深度高度")
    if aspect_policy not in ASPECT_POLICIES:
        raise ValueError("宽高比策略必须为 REJECT 或 CENTER_CROP")
    source_aspect = width / height
    target_aspect = source_aspect if target_aspect is None else _finite(target_aspect, "目标宽高比")
    if target_aspect <= 0:
        raise ValueError("目标宽高比必须大于零")
    scale_u = scale_v = 1.0
    if not math.isclose(source_aspect, target_aspect, rel_tol=1e-6, abs_tol=0.0):
        if aspect_policy == "REJECT":
            raise ValueError("深度与原图宽高比不一致；请明确选择居中裁切")
        if source_aspect > target_aspect:
            scale_u = target_aspect / source_aspect
        else:
            scale_v = source_aspect / target_aspect
    return {
        "scale_u": scale_u, "scale_v": scale_v,
        "offset_u": (1.0 - scale_u) / 2.0, "offset_v": (1.0 - scale_v) / 2.0,
        "source_aspect": source_aspect, "target_aspect": target_aspect,
        "policy": aspect_policy,
    }


class DepthField:
    """An immutable normalized float32 field with explicit valid pixels.

    Finite values outside [0, 1] are rejected, not silently rescaled or clamped.
    NaN/Inf are stored as zero with valid=0. An explicitly masked finite sample
    must still be in [0, 1]. ``values`` is a read-only memoryview; ``valid`` is
    bytes containing 0/1. Input arrays are copied so cached safety checks remain
    valid if the caller later changes its source buffers.
    """

    __slots__ = ("_width", "_height", "_values", "_valid", "_jump_threshold",
                 "_horizontal_jumps", "_vertical_jumps")

    def __init__(self, width, height, values, valid=None):
        self._width = _positive_dimension(width, "深度宽度")
        self._height = _positive_dimension(height, "深度高度")
        count = width * height
        if count > MAX_DEPTH_PIXELS:
            raise ValueError(f"深度图不能超过 {MAX_DEPTH_PIXELS} 个像素")
        if len(values) != count or (valid is not None and len(valid) != count):
            raise ValueError("深度值/有效掩码长度与宽高不一致")
        import numpy as np
        try:
            numeric = np.asarray(values, dtype=np.float64)
            if numeric.shape != (count,):
                raise ValueError('深度值必须为一维数值')
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError('深度像素不是数值') from exc
        mask = (np.ones(count, dtype=np.uint8) if valid is None else
                np.frombuffer(valid, dtype=np.uint8) if isinstance(valid, (bytes, bytearray)) else np.asarray(valid))
        if mask.shape != (count,) or not np.all((mask == 0) | (mask == 1)):
            raise ValueError('有效掩码只能含 0 或 1')
        finite = np.isfinite(numeric)
        if np.any(finite & ((numeric < 0.) | (numeric > 1.))):
            raise ValueError('有限深度值必须在 0–1 范围内；请设置正确的输入范围')
        normalized = np.where(finite, numeric, 0.).astype(np.float32)
        validity = (mask.astype(bool) & finite).astype(np.uint8)
        if not validity.any():
            raise ValueError("深度图没有有效像素")
        # The bytes owner, not only the memoryview, is immutable.
        self._values = memoryview(normalized.tobytes()).cast('f')
        self._valid = validity.tobytes()
        self._jump_threshold = None
        self._horizontal_jumps = self._vertical_jumps = None

    @property
    def width(self):
        return self._width

    @property
    def height(self):
        return self._height

    @property
    def values(self):
        return self._values

    @property
    def valid(self):
        return self._valid

    @property
    def invalid_count(self):
        return self._valid.count(0)

    def _sample_source(self, u, v):
        x, y = u * (self.width - 1), v * (self.height - 1)
        x0, y0 = math.floor(x), math.floor(y)
        x1, y1 = min(x0 + 1, self.width - 1), min(y0 + 1, self.height - 1)
        fx, fy = x - x0, y - y0
        result = 0.0
        for px, py, weight in (
            (x0, y0, (1 - fx) * (1 - fy)), (x1, y0, fx * (1 - fy)),
            (x0, y1, (1 - fx) * fy), (x1, y1, fx * fy),
        ):
            if weight == 0:
                continue
            index = py * self.width + px
            if not self.valid[index]:
                return None
            result += self.values[index] * weight
        return result

    def sample(self, u, v, *, aspect_policy="REJECT", target_aspect=None):
        """Return a bilinear value, or None for an invalid interpolation footprint."""
        u, v = _finite(u, "U"), _finite(v, "V")
        if not 0 <= u <= 1 or not 0 <= v <= 1:
            raise ValueError("采样 UV 必须位于 0–1")
        transform = depth_uv_transform(self.width, self.height, target_aspect, aspect_policy)
        return self._sample_source(
            transform["offset_u"] + u * transform["scale_u"],
            transform["offset_v"] + v * transform["scale_v"],
        )

    def _prepare_jumps(self, threshold):
        """Two byte maps avoid huge integral tables and repeated float scans."""
        if self._jump_threshold == threshold:
            return
        horizontal = bytearray(self.width * self.height)
        vertical = bytearray(self.width * self.height)
        if threshold < 1.0:
            import numpy as np
            shape = (self.height, self.width)
            values = np.frombuffer(self.values, dtype=np.float32).reshape(shape)
            valid = np.frombuffer(self.valid, dtype=np.uint8).reshape(shape)
            h = np.frombuffer(horizontal, dtype=np.uint8).reshape(shape)
            v = np.frombuffer(vertical, dtype=np.uint8).reshape(shape)
            # Python's old float32 values were promoted before subtraction.
            # Keep that float64 comparison, with bounded temporary row blocks.
            step = max(1, 262144 // self.width)
            for start in range(0, self.height, step):
                end = min(self.height, start + step)
                delta = np.subtract(values[start:end, 1:], values[start:end, :-1], dtype=np.float64)
                h[start:end, 1:] = (np.abs(delta) > threshold) & valid[start:end, 1:] & valid[start:end, :-1]
                first = max(1, start)
                delta = np.subtract(values[first:end], values[first-1:end-1], dtype=np.float64)
                v[first:end] = (np.abs(delta) > threshold) & valid[first:end] & valid[first-1:end-1]
        self._horizontal_jumps = bytes(horizontal)
        self._vertical_jumps = bytes(vertical)
        self._jump_threshold = threshold

    def _footprint_status(self, x0, x1, y0, y1):
        """Status for an inclusive source-pixel rectangle: valid, invalid, jump."""
        width = self.width
        for y in range(y0, y1 + 1):
            start = y * width + x0
            if self.valid.find(b"\x00", start, start + x1 - x0 + 1) != -1:
                return "invalid"
        for y in range(y0, y1 + 1):
            start = y * width + x0
            stop = start + x1 - x0 + 1
            if self._horizontal_jumps.find(b"\x01", start + 1, stop) != -1:
                return "jump"
            if y > y0 and self._vertical_jumps.find(b"\x01", start, stop) != -1:
                return "jump"
        return "valid"


def _pixel_bounds(minimum, maximum, size):
    lower, upper = minimum * (size - 1), maximum * (size - 1)
    # Exact grid/pixel coincidences may gain a tiny rounding remainder after a
    # crop transform; avoid accidentally including an unrelated extra pixel.
    if abs(lower - round(lower)) < 1e-9:
        lower = round(lower)
    if abs(upper - round(upper)) < 1e-9:
        upper = round(upper)
    return max(0, math.floor(lower)), min(size - 1, math.ceil(upper))


def build_depth_surface(field, image_width, image_height, height=2, strength=1, offset=0,
                        invert=False, resolution=64, aspect_policy="REJECT", jump_threshold=0.25):
    """Return (vertices, CCW triangles, per-vertex image UVs, diagnostic stats).

    Longest grid edge is exactly 64/128/256 vertices; the shorter edge is
    max(2, round(resolution * short / long)). Vertices unreferenced by surviving
    faces are removed. With no surviving faces, raise instead of returning an
    empty success. Height is in Blender units; depth is relative, not metric.
    """
    if not isinstance(field, DepthField):
        raise ValueError("field 必须为 DepthField")
    _positive_dimension(image_width, "原图宽度")
    _positive_dimension(image_height, "原图高度")
    height, strength, offset = _finite(height, "高度"), _finite(strength, "强度"), _finite(offset, "偏移")
    jump_threshold = _finite(jump_threshold, "深度突变阈值")
    if height <= 0 or strength < 0:
        raise ValueError("高度必须大于零，强度不能为负；反向深度请使用反转选项")
    if not 0 <= jump_threshold <= 1:
        raise ValueError("深度突变阈值必须在 0–1 范围内")
    if type(resolution) is not int or resolution not in RESOLUTIONS:
        raise ValueError("最长边顶点数只能为 64、128 或 256")
    if image_width >= image_height:
        columns, rows = resolution, max(2, round(resolution * image_height / image_width))
    else:
        columns, rows = max(2, round(resolution * image_width / image_height)), resolution
    grid_count = columns * rows
    if grid_count > MAX_VERTICES:
        raise ValueError(f"深度网格不能超过 {MAX_VERTICES} 个顶点")
    aspect = image_width / image_height
    physical_width = height * aspect
    if not math.isfinite(physical_width) or physical_width <= 0:
        raise ValueError("平面宽度超出有效范围")
    transform = depth_uv_transform(field.width, field.height, aspect, aspect_policy)
    us = [index / (columns - 1) for index in range(columns)]
    vs = [index / (rows - 1) for index in range(rows)]
    source_us = [transform["offset_u"] + u * transform["scale_u"] for u in us]
    source_vs = [transform["offset_v"] + v * transform["scale_v"] for v in vs]
    vertices, uvs = [], []
    sampled = []
    for v, source_v in zip(vs, source_vs):
        for u, source_u in zip(us, source_us):
            depth = field._sample_source(source_u, source_v)
            sampled.append(depth)
            effective = (1.0 - depth if invert else depth) if depth is not None else offset
            z = strength * (effective - offset)
            if not math.isfinite(z):
                raise ValueError("深度位移超出有限数值范围")
            vertices.append(((u - 0.5) * physical_width, (v - 0.5) * height, z))
            uvs.append((u, v))
    field._prepare_jumps(jump_threshold)
    x_bounds = [_pixel_bounds(source_us[x], source_us[x + 1], field.width) for x in range(columns - 1)]
    y_bounds = [_pixel_bounds(source_vs[y], source_vs[y + 1], field.height) for y in range(rows - 1)]
    faces = []
    invalid_cells = jump_cells = 0
    for row in range(rows - 1):
        for column in range(columns - 1):
            a = row * columns + column
            b, c, d = a + 1, a + columns + 1, a + columns
            x0, x1 = x_bounds[column]
            y0, y1 = y_bounds[row]
            status = field._footprint_status(x0, x1, y0, y1)
            if status == "invalid" or any(sampled[index] is None for index in (a, b, c, d)):
                invalid_cells += 1
                continue
            if status == "jump":
                jump_cells += 1
                continue
            faces.extend(((a, b, c), (a, c, d)))
    if not faces:
        raise ValueError("没有可生成的连续有效网格面；请检查有效掩码或调整深度突变阈值")
    used = sorted({index for face in faces for index in face})
    if len(used) != grid_count:
        remap = {old: new for new, old in enumerate(used)}
        vertices = [vertices[index] for index in used]
        uvs = [uvs[index] for index in used]
        faces = [tuple(remap[index] for index in face) for face in faces]
    stats = {
        "columns": columns, "rows": rows, "grid_vertex_count": grid_count,
        "vertex_count": len(vertices), "face_count": len(faces),
        "invalid_cells": invalid_cells, "jump_cells": jump_cells,
        "invalid_source_pixels": field.invalid_count,
        "jump_threshold": jump_threshold, "transform": transform,
        "minimum_z": min(vertex[2] for vertex in vertices),
        "maximum_z": max(vertex[2] for vertex in vertices),
        "footprint_policy": "CONSERVATIVE_CELL_RECTANGLE",
    }
    return vertices, faces, uvs, stats
