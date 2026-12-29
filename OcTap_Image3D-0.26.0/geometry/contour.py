"""Simple UV polygons, shared subdivision, relative depth, and planar backs.

This module contains no Blender imports. It supports one simple boundary only;
holes and islands are not inferred or filled. Subdivision is uniform across
every triangle, and all incident triangles share a single midpoint per edge.
"""

import math

from .depth import DepthField, MAX_VERTICES, RESOLUTIONS, _finite, _pixel_bounds, depth_uv_transform


MAX_CONTOUR_POINTS = 256
MIN_EDGE_LENGTH = 1e-6
MIN_POLYGON_AREA = 1e-10
GEOMETRIC_EPSILON = 1e-12


def _cross(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _signed_area(points):
    return sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(points, points[1:] + points[:1])) / 2


def _on_segment(point, a, b):
    return (abs(_cross(a, b, point)) <= GEOMETRIC_EPSILON
            and min(a[0], b[0]) - GEOMETRIC_EPSILON <= point[0] <= max(a[0], b[0]) + GEOMETRIC_EPSILON
            and min(a[1], b[1]) - GEOMETRIC_EPSILON <= point[1] <= max(a[1], b[1]) + GEOMETRIC_EPSILON)


def _segments_intersect(a, b, c, d):
    ac, ad, ca, cb = _cross(a, b, c), _cross(a, b, d), _cross(c, d, a), _cross(c, d, b)
    if ((ac > GEOMETRIC_EPSILON and ad < -GEOMETRIC_EPSILON)
            or (ac < -GEOMETRIC_EPSILON and ad > GEOMETRIC_EPSILON)):
        if ((ca > GEOMETRIC_EPSILON and cb < -GEOMETRIC_EPSILON)
                or (ca < -GEOMETRIC_EPSILON and cb > GEOMETRIC_EPSILON)):
            return True
    return (_on_segment(c, a, b) or _on_segment(d, a, b)
            or _on_segment(a, c, d) or _on_segment(b, c, d))


def validate_contour(uv_points):
    """Return normalized CCW points; reject unsupported or ambiguous outlines."""
    try:
        raw = list(uv_points)
    except TypeError as exc:
        raise ValueError("轮廓必须是单个 UV 点列表，不支持孔洞或多岛") from exc
    if not 3 <= len(raw) <= MAX_CONTOUR_POINTS:
        raise ValueError("单一轮廓必须包含 3–256 个点")
    points = []
    for index, point in enumerate(raw):
        try:
            if len(point) != 2:
                raise ValueError("每个轮廓点必须只有 U、V 两个坐标")
            u, v = _finite(point[0], "U"), _finite(point[1], "V")
        except (TypeError, IndexError) as exc:
            raise ValueError("轮廓必须是单个 UV 点列表，不支持孔洞或多岛") from exc
        if not 0 <= u <= 1 or not 0 <= v <= 1:
            raise ValueError(f"轮廓点 {index + 1} 超出图片边界")
        if any(math.hypot(u - old[0], v - old[1]) <= 1e-9 for old in points):
            raise ValueError("轮廓包含重复点；结束时无需重复首点")
        points.append((u, v))
    count = len(points)
    for index, point in enumerate(points):
        other = points[(index + 1) % count]
        if math.hypot(point[0] - other[0], point[1] - other[1]) < MIN_EDGE_LENGTH:
            raise ValueError("轮廓包含过短的边，请合并相邻点")
    for first in range(count):
        for second in range(first + 1, count):
            if second == first + 1 or (first == 0 and second == count - 1):
                continue
            if _segments_intersect(points[first], points[(first + 1) % count],
                                   points[second], points[(second + 1) % count]):
                raise ValueError("轮廓自交或边界相互接触；只支持单一简单闭合轮廓")
    area = _signed_area(points)
    if abs(area) <= MIN_POLYGON_AREA:
        raise ValueError("轮廓面积为零或过小")
    if area < 0:
        points.reverse()
    return points


def _point_in_triangle(point, a, b, c):
    return (_cross(a, b, point) >= -GEOMETRIC_EPSILON
            and _cross(b, c, point) >= -GEOMETRIC_EPSILON
            and _cross(c, a, point) >= -GEOMETRIC_EPSILON)


def _triangulate(points):
    remaining = list(range(len(points)))
    triangles = []
    while len(remaining) > 3:
        for index, current in enumerate(remaining):
            previous = remaining[index - 1]
            following = remaining[(index + 1) % len(remaining)]
            a, b, c = points[previous], points[current], points[following]
            if _cross(a, b, c) <= GEOMETRIC_EPSILON:
                continue
            if any(_point_in_triangle(points[other], a, b, c)
                   for other in remaining if other not in (previous, current, following)):
                continue
            triangles.append((previous, current, following))
            del remaining[index]
            break
        else:
            raise ValueError("轮廓无法稳定三角化，请减少近共线点或过窄夹角")
    triangles.append(tuple(remaining))
    if any(_cross(*(points[index] for index in face)) <= 0 for face in triangles):
        raise ValueError("三角化产生零面积或翻向面")
    total_area = sum(_cross(*(points[index] for index in face)) / 2 for face in triangles)
    if not math.isclose(total_area, _signed_area(points), rel_tol=1e-8, abs_tol=1e-12):
        raise ValueError("三角化面积校验失败")
    return triangles


def _edge_key(a, b):
    return (a, b) if a < b else (b, a)


def _edge_span(a, b, scale_u, scale_v):
    return max(abs(a[0] - b[0]) * scale_u, abs(a[1] - b[1]) * scale_v)


def _max_span(uvs, triangles, scale_u, scale_v):
    return max(_edge_span(uvs[a], uvs[b], scale_u, scale_v)
               for face in triangles for a, b in zip(face, face[1:] + face[:1]))


def _subdivide(points, triangles, boundary, target, scale_u, scale_v, solid):
    uvs = list(points)
    rounds = 0
    factor = 2 if solid else 1
    maximum = _max_span(uvs, triangles, scale_u, scale_v)
    while maximum > target + 1e-12:
        edges = {_edge_key(a, b) for face in triangles for a, b in zip(face, face[1:] + face[:1])}
        predicted = (len(uvs) + len(edges)) * factor
        if predicted > MAX_VERTICES:
            raise ValueError(f"目标细分预计需要 {predicted} 个最终顶点，超过 {MAX_VERTICES}；请降低密度或简化轮廓")
        midpoints = {}
        for a, b in sorted(edges):
            midpoints[(a, b)] = len(uvs)
            uvs.append(((uvs[a][0] + uvs[b][0]) / 2, (uvs[a][1] + uvs[b][1]) / 2))
        refined = []
        for a, b, c in triangles:
            ab, bc, ca = midpoints[_edge_key(a, b)], midpoints[_edge_key(b, c)], midpoints[_edge_key(c, a)]
            refined.extend(((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)))
        expanded_boundary = []
        for a, b in zip(boundary, boundary[1:] + boundary[:1]):
            expanded_boundary.extend((a, midpoints[_edge_key(a, b)]))
        triangles, boundary = refined, expanded_boundary
        rounds += 1
        maximum = _max_span(uvs, triangles, scale_u, scale_v)
    return uvs, triangles, boundary, rounds, maximum


def _edge_occurrences(faces):
    edges = {}
    for face in faces:
        for a, b in zip(face, face[1:] + face[:1]):
            edges.setdefault(_edge_key(a, b), []).append((a, b))
    return edges


def _validate_front_boundary(faces, boundary):
    occurrences = _edge_occurrences(faces)
    actual = set()
    for directions in occurrences.values():
        if len(directions) == 1:
            actual.add(directions[0])
        elif len(directions) != 2 or directions[0] != directions[1][::-1]:
            raise ValueError("轮廓表面存在非流形或法线不一致的边")
    expected = set(zip(boundary, boundary[1:] + boundary[:1]))
    if actual != expected:
        raise ValueError("轮廓表面产生额外边界，不能自动封闭为厚度实体")
    # Verify all front vertices are connected, including interior vertices.
    adjacency = {}
    for a, b in occurrences:
        adjacency.setdefault(a, set()).add(b)
        adjacency.setdefault(b, set()).add(a)
    reached = set()
    pending = [boundary[0]]
    while pending:
        vertex = pending.pop()
        if vertex not in reached:
            reached.add(vertex)
            pending.extend(adjacency[vertex] - reached)
    if len(reached) != len(adjacency):
        raise ValueError("轮廓表面不连通，不能生成单一厚度实体")


def _depth_face_status(field, source_uvs, face):
    coordinates = [source_uvs[index] for index in face]
    x0, x1 = _pixel_bounds(min(point[0] for point in coordinates), max(point[0] for point in coordinates), field.width)
    y0, y1 = _pixel_bounds(min(point[1] for point in coordinates), max(point[1] for point in coordinates), field.height)
    return field._footprint_status(x0, x1, y0, y1)


def build_contour_surface(points, image_width, image_height, height=2, field=None, strength=1,
                          offset=0, invert=False, resolution=64, aspect_policy="REJECT",
                          jump_threshold=0.25, thickness=0):
    """Return vertices, triangles, vertex UVs, face material indices, and stats.

    Front material index is 0; side/back material index is 1. The back is a
    single plane at min(front_z)-thickness, not a normal-offset shell or a
    reconstructed hidden side. Missing depth remains a surface preview when
    thickness=0; any removed depth triangle forbids a solid.
    """
    points = validate_contour(points)
    for value in (image_width, image_height):
        if type(value) is not int or value <= 0:
            raise ValueError("原图宽高必须为正整数")
    height, strength = _finite(height, "高度"), _finite(strength, "深度强度")
    offset, thickness = _finite(offset, "深度偏移"), _finite(thickness, "厚度")
    jump_threshold = _finite(jump_threshold, "深度突变阈值")
    if height <= 0 or strength < 0 or thickness < 0:
        raise ValueError("高度必须大于零，深度强度和厚度不能为负")
    if type(resolution) is not int or resolution not in RESOLUTIONS:
        raise ValueError("采样密度只能为 64、128 或 256")
    if not 0 <= jump_threshold <= 1:
        raise ValueError("深度突变阈值必须在 0–1 范围内")
    if field is not None and not isinstance(field, DepthField):
        raise ValueError("深度数据必须为 DepthField")
    if aspect_policy not in ("REJECT", "CENTER_CROP"):
        raise ValueError("宽高比策略必须为 REJECT 或 CENTER_CROP")
    physical_width = height * image_width / image_height
    if not math.isfinite(physical_width) or physical_width <= 0:
        raise ValueError("轮廓宽度超出有效范围")
    largest = max(image_width, image_height)
    scale_u, scale_v = image_width / largest, image_height / largest
    target = 1.0 / (resolution - 1)
    triangles = _triangulate(points)
    initial_count = len(triangles)
    boundary = list(range(len(points)))
    uvs, triangles, boundary, rounds, maximum = _subdivide(
        points, triangles, boundary, target, scale_u, scale_v, thickness > 0)
    prefilter_vertex_count = len(uvs)
    if len(uvs) * (2 if thickness > 0 else 1) > MAX_VERTICES:
        raise ValueError("最终轮廓网格超过顶点上限")
    vertices, sampled, source_uvs = [], [], []
    transform = None
    if field is not None:
        transform = depth_uv_transform(field.width, field.height, image_width / image_height, aspect_policy)
        field._prepare_jumps(jump_threshold)
    for u, v in uvs:
        value = 0.0
        if field is not None:
            su = transform["offset_u"] + u * transform["scale_u"]
            sv = transform["offset_v"] + v * transform["scale_v"]
            source_uvs.append((su, sv))
            value = field._sample_source(su, sv)
        sampled.append(value)
        if field is None or value is None:
            z = 0.0
        else:
            z = strength * ((1.0 - value if invert else value) - offset)
        if not math.isfinite(z):
            raise ValueError("轮廓深度位移超出有限数值范围")
        vertices.append(((u - 0.5) * physical_width, (v - 0.5) * height, z))
    safe_faces = []
    invalid_triangles = jump_triangles = 0
    for face in triangles:
        status = "valid" if field is None else _depth_face_status(field, source_uvs, face)
        if status == "invalid" or any(sampled[index] is None for index in face):
            invalid_triangles += 1
        elif status == "jump":
            jump_triangles += 1
        else:
            safe_faces.append(face)
    discarded = invalid_triangles + jump_triangles
    if not safe_faces:
        raise ValueError("轮廓内没有连续有效的深度表面")
    if thickness > 0 and discarded:
        raise ValueError("深度无效区或突变产生缺口；可保留零厚度表面预览，不能自动封闭实体")
    front_area = sum(_cross(*(uvs[index] for index in face)) / 2 for face in safe_faces)
    if any(_cross(*(uvs[index] for index in face)) <= 0 for face in safe_faces):
        raise ValueError("轮廓细分产生零面积或翻向面")
    if not discarded:
        _validate_front_boundary(safe_faces, boundary)
    faces = list(safe_faces)
    material_indices = [0] * len(faces)
    back_z = None
    back_face_count = side_face_count = 0
    if thickness > 0:
        count = len(vertices)
        minimum_z = min(vertex[2] for vertex in vertices)
        back_z = minimum_z - thickness
        if not math.isfinite(back_z) or back_z >= minimum_z:
            raise ValueError("厚度在当前坐标数值下过小或超出范围")
        vertices.extend((x, y, back_z) for x, y, z in vertices[:count])
        uvs.extend(uvs[:count])
        backs = [(c + count, b + count, a + count) for a, b, c in safe_faces]
        faces.extend(backs)
        material_indices.extend([1] * len(backs))
        back_face_count = len(backs)
        for a, b in zip(boundary, boundary[1:] + boundary[:1]):
            faces.extend(((a + count, b + count, b), (a + count, b, a)))
            material_indices.extend((1, 1))
            side_face_count += 2
        if any(len(directions) != 2 or directions[0] != directions[1][::-1]
               for directions in _edge_occurrences(faces).values()):
            raise ValueError("厚度网格未形成法线一致的封闭实体")
    elif discarded:
        used = sorted({index for face in faces for index in face})
        remap = {old: new for new, old in enumerate(used)}
        vertices = [vertices[index] for index in used]
        uvs = [uvs[index] for index in used]
        faces = [tuple(remap[index] for index in face) for face in faces]
    stats = {
        "contour_point_count": len(points), "initial_triangle_count": initial_count,
        "subdivision_rounds": rounds, "target_edge_span": target, "max_edge_span": maximum,
        "edge_metric": "PHYSICAL_LONG_SIDE_NORMALIZED_LINF",
        "prefilter_front_vertex_count": prefilter_vertex_count,
        "front_vertex_count": len(vertices) // 2 if thickness > 0 else len(vertices),
        "vertex_count": len(vertices), "face_count": len(faces), "front_face_count": len(safe_faces),
        "back_face_count": back_face_count, "side_face_count": side_face_count,
        "original_boundary_vertex_count": len(boundary),
        "invalid_triangles": invalid_triangles, "jump_triangles": jump_triangles,
        "discarded_triangles": discarded, "depth_enabled": field is not None,
        "thickness": thickness, "back_z": back_z, "transform": transform,
        "contour_area_uv": _signed_area(points), "front_area_uv": front_area,
        "footprint_policy": "CONSERVATIVE_TRIANGLE_RECTANGLE",
    }
    return vertices, faces, uvs, material_indices, stats
