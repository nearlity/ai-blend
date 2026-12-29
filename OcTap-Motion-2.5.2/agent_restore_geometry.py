"""Non-mutating camera-space checks against source observations. Coordinates use the source display gate."""
import math
import re
from pathlib import Path

import numpy as np

from . import agent_frame_review as review


def _list(value, low, high, title):
    if not isinstance(value, list) or not low <= len(value) <= high:
        raise ValueError(f'{title}需要 {low} 至 {high} 项')
    return value


def _xy(value, size):
    point = _list(value, 2, 2, '坐标')
    if not all(type(x) in (int, float) and math.isfinite(x) and 0 <= x < v for x, v in zip(point, size)):
        raise ValueError('坐标需要位于原片显示范围内')
    return point


def _fields(value, allowed, required=()):
    if not isinstance(value, dict) or set(value) - set(allowed) or set(required) - set(value):
        raise ValueError('观测记录的字段无效')


def _validate(args, data, shot):
    size = [int(data['width']), int(data['height'])]
    claimed = _list(args.get('source_size'), 2, 2, '原片尺寸')
    if any(type(n) is not int for n in claimed) or claimed != size or min(size) < 1:
        raise ValueError('标注尺寸与预演原片不一致')
    targets = _list(args.get('objects'), 1, 48, '网格')
    if not all(isinstance(n, str) and n for n in targets) or len(set(targets)) != len(targets):
        raise ValueError('请指定不重复的准确网格名称')
    rows = _list(args.get('observations'), 1, 6, '曝光')
    for row in rows:
        _fields(row, ('frame', 'regions', 'points', 'source_edges'), ('frame',))
        if type(row.get('source_edges', False)) is not bool:
            raise ValueError('source_edges 需要布尔值')
        if 'regions' not in row and 'points' not in row and not row.get('source_edges'):
            raise ValueError('需要角点、轮廓或原片强边缘观测')
        if 'points' in row:
            for point in _list(row['points'], 1, 96, '角点'):
                _fields(point, ('xy', 'object', 'vertex'), ('xy',))
                _xy(point['xy'], size)
                if 'object' in point and point['object'] not in targets:
                    raise ValueError('角点归属不在选定网格中')
                if 'vertex' in point and ('object' not in point or type(point['vertex']) is not int or point['vertex'] < 0):
                    raise ValueError('绑定顶点需要有效的物件和非负编号')
        if 'regions' in row:
            for region in _list(row['regions'], 1, 16, '原片可见区域'):
                _fields(region, ('outer', 'holes'), ('outer',))
                for ring in [region['outer'], *_list(region.get('holes', []), 0, 16, '孔洞')]:
                    coords = np.array([_xy(p, size) for p in _list(ring, 3, 256, '轮廓点')], dtype=float)
                    if abs(np.sum(coords[:, 0] * np.roll(coords[:, 1], 1) - coords[:, 1] * np.roll(coords[:, 0], 1))) < 1:
                        raise ValueError('原片轮廓面积退化')
    if str(shot['id']) != args.get('shot_id'):
        raise ValueError('所选镜头不一致')
    review._select(data, None, [r['frame'] for r in rows], args['shot_id'])
    return size, targets, rows


def _plates(source, frames, size):
    from . import previs_reference_view, runtime
    if not frames:
        return {}
    if not Path(source).is_file():
        raise ValueError('找不到原始素材')
    ffmpeg = previs_reference_view._ffmpeg(runtime.runtime_python())
    expr = '+'.join(f'eq(n,{n-1})' for n in frames)
    raw = review._run([ffmpeg, '-nostdin', '-v', 'error', '-threads', '2', '-i', source,
                       '-map', '0:v:0', '-an', '-vf', f"select='{expr}'", '-vsync', '0',
                       '-frames:v', len(frames), '-threads', '1', '-c:v', 'pgm', '-f', 'image2pipe', '-']).stdout
    images = {}
    offset = 0
    for frame in sorted(frames):
        head = re.compile(rb'P5\s+(\d+)\s+(\d+)\s+255(?:\r\n|[ \n])').match(raw, offset)
        if not head or [int(head[1]), int(head[2])] != size:
            raise ValueError('源曝光数量或旋转后的显示尺寸与标注不一致')
        count = size[0] * size[1]
        images[frame] = np.frombuffer(raw, np.uint8, count=count, offset=head.end()).reshape(size[1], size[0])
        offset = head.end() + count
    if offset != len(raw):
        raise ValueError('原片解码返回了多余曝光')
    return images


def _collections(context):
    visible = set()
    layers = [context.view_layer.layer_collection]
    while layers:
        layer = layers.pop()
        if not layer.exclude and not layer.collection.hide_render and not layer.holdout:
            visible.add(layer.collection)
            layers.extend(layer.children)
    return visible


def _world_vertices(obj, matrix):
    coords = np.empty(len(obj.data.vertices) * 3, np.float32)
    obj.data.vertices.foreach_get('co', coords)
    transform = np.asarray(matrix)
    return coords.reshape(-1, 3) @ transform[:3, :3].T + transform[:3, 3]


def _tree(context, graph, targets, with_surfaces, *, only_targets=False):
    from mathutils.bvhtree import BVHTree
    visible = _collections(context)
    parts, vertices, faces, flags = {}, [], [], []
    count = 0
    for inst in graph.object_instances:
        obj = inst.object
        if obj.type != 'MESH' or obj.hide_render or not inst.show_self:
            continue
        owner = inst.parent.original if inst.is_instance and inst.parent else obj.original
        if owner.hide_render or not visible.intersection(owner.users_collection):
            continue
        target = obj.original.name in targets
        if not target and (not with_surfaces or only_targets):
            continue
        coords = _world_vertices(obj, inst.matrix_world)
        if target and len(coords):
            parts.setdefault(obj.original.name, []).append(coords)
        if with_surfaces and len(coords):
            mesh = obj.data
            mesh.calc_loop_triangles()
            triangles = np.empty(len(mesh.loop_triangles) * 3, np.int32)
            mesh.loop_triangles.foreach_get('vertices', triangles)
            if not len(triangles):
                continue
            vertices.append(coords)
            faces.append(triangles.reshape(-1, 3) + count)
            flags.append(np.full(len(triangles)//3, target, bool))
            count += len(coords)
    if not faces:
        return parts, None, None
    tree = BVHTree.FromPolygons(np.concatenate(vertices).tolist(), np.concatenate(faces).tolist(), all_triangles=True)
    return parts, tree, np.concatenate(flags)


def _matrix(context, graph, camera, size):
    render = context.scene.render
    if camera.data.type not in ('PERSP', 'ORTHO') or render.use_border:
        raise ValueError('度量需要完整的透视或正交相机画幅')
    if not math.isclose(render.pixel_aspect_x, render.pixel_aspect_y, rel_tol=1e-6):
        raise ValueError('非方形输出像素尚无已核实的映射')
    gx, gy, gw, gh = review._source_gate(*size, render)
    proj = camera.calc_matrix_camera(graph, x=render.resolution_x, y=render.resolution_y,
                                     scale_x=render.pixel_aspect_x, scale_y=render.pixel_aspect_y)
    pv = np.asarray(proj @ camera.matrix_world.normalized().inverted(), dtype=float)
    return pv, np.array([gx, gy])*size, np.array([gw, gh])*size


def _project(parts, pv, origin, gate):
    projected = {}
    for name, instances in parts.items():
        projected[name] = []
        for coords in instances:
            clip = coords @ pv[:, :3].T + pv[:, 3]
            ok = (clip[:, 3] > 1e-12) & (np.abs(clip[:, 2]) <= clip[:, 3])
            ndc = np.full((len(coords), 2), np.nan)
            ndc[ok] = clip[ok, :2] / clip[ok, 3, None]
            projected[name].append(origin + (ndc * [.5, -.5] + .5)*gate)
    return projected


def _point(point, projected):
    best = None
    for name, instances in projected.items():
        if point.get('object', name) != name:
            continue
        for instance, px in enumerate(instances):
            ix = np.flatnonzero(np.isfinite(px[:, 0]))
            if 'vertex' in point:
                ix = ix[ix == point['vertex']]
            if not len(ix):
                continue
            dist = np.linalg.norm(px[ix] - point['xy'], axis=1)
            i = int(np.argmin(dist))
            if best is None or dist[i] < best['distance_px']:
                best = dict(distance_px=float(dist[i]), mesh=name, instance=instance,
                            vertex=int(ix[i]), projected_xy=px[ix[i]].tolist())
    return dict(source_xy=point['xy'], nearest=best,
                status='geometric_projection' if best else 'no_projectable_vertex')


def _inside(ring, x, y):
    mask = np.zeros(np.broadcast_shapes(x.shape, y.shape), bool)
    a = ring[-1]
    for b in ring:
        if b[1] != a[1]:
            mask ^= ((a[1] > y) != (b[1] > y)) & (x < (b[0]-a[0])*(y-a[1])/(b[1]-a[1])+a[0])
        a = b
    return mask


def _strong_edges(gray, x, y, xx, yy):
    from mathutils.kdtree import KDTree
    if not len(xx):
        return dict(median_px=None, status='no_visible_outline')
    # Compute central gradients after a 3x3 binomial blur. Threshold is in source gray levels per pixel.
    f = np.pad(gray.astype(np.float32), 2, mode='edge')
    g = (f[:, :-2] + 2*f[:, 1:-1] + f[:, 2:])*.25
    g = (g[:-2] + 2*g[1:-1] + g[2:])*.25
    dy = (g[2:, 1:-1] - g[:-2, 1:-1])*.5
    dx = (g[1:-1, 2:] - g[1:-1, :-2])*.5
    magnitude = np.hypot(dx, dy)
    threshold = max(12., float(np.percentile(magnitude, 85)))
    ey, ex = np.nonzero(magnitude >= threshold)
    if not len(ex):
        return dict(median_px=None, status='no_source_strong_edge', threshold_gray_per_px=threshold)
    tree = KDTree(len(ex))
    for i, (px, py) in enumerate(zip(ex, ey)):
        tree.insert((px+x+.5, py+y+.5, 0), i)
    tree.balance()
    distances = [tree.find((px, py, 0))[2] for px, py in zip(xx, yy)]
    return dict(median_px=float(np.median(distances)), p90_px=float(np.percentile(distances, 90)),
                source_edge_pixels=len(ex), outline_samples=len(xx), threshold_gray_per_px=threshold,
                status='measured', direction='visible mesh outline to nearby source luminance edges')


def _silhouette(size, pv, origin, gate, tree, targets, projected, regions, gray):
    from mathutils import Vector
    all_xy = [q[np.isfinite(q[:, 0])] for v in projected.values() for q in v]
    all_xy += [np.asarray(r['outer']) for r in regions]
    all_xy = [q for q in all_xy if len(q)]
    if not all_xy:
        return dict(status='no_projectable_mesh', silhouette_iou=None, source_edges=None)
    xy = np.vstack(all_xy)
    lo = np.maximum(np.floor(xy.min(0)) - 8, 0).astype(int)
    hi = np.minimum(np.ceil(xy.max(0)) + 9, size).astype(int)
    if np.any(hi <= lo):
        return dict(status='outside_source_frame', silhouette_iou=None, source_edges=None)
    step = max(1, math.ceil(math.sqrt(np.prod(hi-lo)/8192)))
    xs, ys = [np.arange(a+step*.5, b, step) for a,b in zip(lo,hi)]
    x, y = np.meshgrid(xs, ys)
    uv = (np.stack((x,y), axis=-1).reshape(-1,2)-origin)/gate
    in_gate = ((uv >= 0) & (uv < 1)).all(1)
    ndc = np.column_stack((uv[:,0]*2-1, 1-uv[:,1]*2, np.zeros(len(uv)), np.ones(len(uv))))
    inv = np.linalg.inv(pv)
    def unproject(z):
        ndc[:,2] = z
        homogeneous = ndc @ inv.T
        return homogeneous[:,:3]/homogeneous[:,3,None]
    near = unproject(-1)
    far = unproject(1)
    direction = far-near
    distance = np.linalg.norm(direction, axis=1)
    modeled = np.zeros(len(uv), bool)
    if tree is not None:
        for i in np.flatnonzero(in_gate):
            _,_,face,_ = tree.ray_cast(Vector(near[i]), Vector(direction[i]/distance[i]), float(distance[i]))
            if face is not None:
                modeled[i] = targets[face]
    modeled = modeled.reshape(x.shape)
    result = dict(status='sampled', grid_step_px=step, grid_origin_center_xy=[float(lo[0]+step*.5), float(lo[1]+step*.5)],
                  sampled_bounds_xyxy=[*map(int,lo),*map(int,hi)], grid_shape=list(x.shape),
                  visible_mesh_cells=int(modeled.sum()))
    if regions:
        observed = np.zeros_like(modeled)
        for region in regions:
            mask = _inside(region['outer'], x, y)
            for h in region.get('holes', []):
                mask &= ~_inside(h, x, y)
            observed |= mask
        union = int((modeled | observed).sum())
        intersection = int((modeled & observed).sum())
        result.update(source_cells=int(observed.sum()), union_cells=union, intersection_cells=intersection,
                      silhouette_iou=(intersection/union if observed.any() and union else None))
        if not observed.any():
            result['silhouette_status'] = 'source_region_below_sampling_resolution'
        else:
            from .set_part_fit import small_mask_alignment
            alignment = small_mask_alignment(modeled,observed,sample_step=step)
            alignment['small_source_region'] = result['source_cells']*step*step < .005*float(np.prod(size))
            result['contour_alignment'] = alignment
    if gray is not None:
        # Do not count image borders or edges of the ROI as geometry contours.
        core = modeled[1:-1, 1:-1]
        boundary = core & ~(modeled[:-2,1:-1] & modeled[2:,1:-1] & modeled[1:-1,:-2] & modeled[1:-1,2:])
        yy, xx = np.nonzero(boundary)
        result['source_edges'] = _strong_edges(gray[lo[1]:hi[1], lo[0]:hi[0]], lo[0], lo[1], xs[xx+1], ys[yy+1])
    return result


def measure(context, shot, data, args):
    size, names, rows = _validate(args, data, shot)
    scene = context.scene
    missing = [n for n in names if scene.objects.get(n) is None or scene.objects[n].type != 'MESH']
    if missing:
        raise ValueError('找不到指定网格：' + '、'.join(missing))
    plates = _plates(data['source'], [r['frame'] for r in rows if r.get('source_edges')], size)
    old = scene.frame_current, scene.frame_subframe, scene.camera
    samples = []
    try:
        for row in rows:
            f = row['frame']
            scene.frame_set(f)
            graph = context.evaluated_depsgraph_get()
            cam = scene.camera.evaluated_get(graph) if scene.camera else None
            if cam is None or str(cam.get('octap_previs_shot_id', shot['id'])) != str(shot['id']):
                raise ValueError('曝光没有对应的活动相机')
            surfaces = bool(row.get('regions') or row.get('source_edges'))
            parts, tree, flags = _tree(context, graph, set(names), surfaces)
            pv, origin, gate = _matrix(context, graph, cam, size)
            projected = _project(parts, pv, origin, gate)
            result = dict(frame=f, camera=cam.name, points=[_point(p, projected) for p in row.get('points', [])])
            if surfaces:
                result.update(_silhouette(size, pv, origin, gate, tree, flags, projected,
                                          row.get('regions', []), plates.get(f)))
            samples.append(result)
    finally:
        scene.frame_set(old[0], subframe=old[1])
        if scene.camera != old[2]:
            scene.camera = old[2]
        context.view_layer.update()
    return dict(shot_id=str(shot['id']), source_size=size, coordinates='source display pixels, top-left origin',
                silhouette='sampled first opaque mesh surface; excludes optical transparency, volumes and post effects',
                objects=names, samples=samples)

