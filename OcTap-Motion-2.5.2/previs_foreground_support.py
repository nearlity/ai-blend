"""Conservative, source-anchored foreground furniture for calibrated blockouts.

A cropped low object alone cannot establish occlusion. Require a persistent
leading edge crossing a moving body, a depth step on its exposed side and a
stable support below it. Emit ordinary, shot-scoped solids in world space.
"""
import json
import math
from pathlib import Path

import numpy as np


def _anchors(view):
    for track in view.get('visible', ()):
        samples = [s for s in track.get('samples', ())
                   if s.get('kind') in {'chair', 'bench', 'sofa', 'table', 'railing', 'cabinet', 'bed'}
                   and s.get('confidence', 0.) >= .35]
        if len({s['frame'] for s in samples}) < 2:
            continue
        boxes = np.asarray([s['box'] for s in samples], float)
        if boxes.shape != (len(samples), 4) or not np.isfinite(boxes).all():
            continue
        box = np.median(boxes, axis=0)
        x, y, u, v = box
        if (0 <= x < u <= 1 and .055 < u-x < .55 and .50 < y < .87 and .94 < v <= 1
                and np.max(np.abs(boxes - box)) < .025):
            yield box


def _edges(images, box):
    """Bracket the furniture top by an overhanging straight lip, in image UV."""
    import cv2
    h, w = images.shape[1:]
    x, y, u, _ = box
    lo, hi = int(h*(y-.11)), int(h*(y+.02))
    gray = np.median(images[:, lo:hi], axis=0).astype('uint8')
    lines = cv2.createLineSegmentDetector().detect(gray)[0]
    if lines is None:
        return
    candidates = []
    for (a, b, c, d), in lines:
        if a > c:
            a, b, c, d = c, d, a, b
        if not .12*w < c-a < .72*w or abs(d-b) > .035*(c-a):
            continue
        edge = np.array([a, b+lo, c, d+lo], float) / [w, h, w, h]
        l, top, r, end = edge
        if (y-.07 < (top+end)/2 < y-.004 and
                min(u, r)-max(x, l) > .62*(u-x)):
            candidates.append(edge)
    yield from sorted(candidates, key=lambda e: e[0]-e[2])


def _witnesses(images, depths, people, edge, size):
    """Check the same line *inside* changing actor silhouettes and outside them."""
    l, y, r, end = edge
    _, h, w = images.shape
    dh, dw = depths.shape[1:]
    us = np.linspace(l, r, 96)
    vs = np.linspace(y, end, len(us))
    x = np.rint(us*(w-1)).astype(int)
    span = max(2, round(.005*h))
    yy = np.rint(vs*h).astype(int)[:, None] + np.arange(-span, span+1)
    # A one-pixel bright lip can have the same value on both sides.
    pixels = images[:, yy, x[:, None]]
    stable = np.ptp(pixels, axis=2) >= 12
    dx = (us*dw).astype(int)
    above = depths[:, ((vs-.075)*dh).astype(int), dx]
    rim = depths[:, ((vs+.005)*dh).astype(int), dx]
    witnesses = {}
    for i, detections in enumerate(people):
        if stable[i].mean() < .73:
            continue
        covered = np.zeros(len(us), bool)
        crossings = []
        for actor in detections:
            if actor.get('confidence', 0) < .35:
                continue
            a, b, c, d = np.array(actor['box']) / [*size, *size]
            if not b < y < d:
                continue
            inside = (us > a) & (us < c)
            covered |= inside
            if (b+.32*(d-b) < y < d-.06 and inside.mean() > .17
                    and stable[i, inside].mean() > .75):
                crossings.append((str(actor['id']), a, c))
        exposed = (~covered) & stable[i]
        if (exposed.mean() < .12 or
                np.mean(rim[i, exposed] < .87*above[i, exposed]) < .48):
            continue
        for key, a, c in crossings:
            witnesses.setdefault(key, []).append((i, a, c))
    for key, hits in witnesses.items():
        if len(hits) >= max(3, len(images)*.45) and np.ptp(np.array(hits)[:, 1:], axis=0).max() > .027:
            return key, [i for i, _, _ in hits]


def _lower_surface(depths, box, edge):
    """Trace a separate near-depth mass running towards the side of the frame."""
    x, y, u, _ = box
    l, _, r, _ = edge
    left = x-l > r-u
    a, b = (0., min(l, x)) if left else (max(r, u), 1.)
    if b-a < .14:
        return
    depth = np.median(depths, axis=0)
    h, w = depth.shape
    start = round((y+.045)*h)
    strip = depth[start:, round(a*w):round(b*w)]
    # A low platform has a depth discontinuity followed by a nearer surface
    # extending to the bottom border. A sloping floor alone is insufficient.
    step = max(2, round(h*.025))
    if len(strip) < 2*step:
        return
    jump = strip[step:] < .81*strip[:-step]
    valid = jump.any(axis=0) & (strip[-1] < .78*strip[0])
    if valid.mean() >= .65:
        return left, float((start+step*.5+np.median(jump[:, valid].argmax(axis=0)))/h)


def _volumes(shot, floor, camera, lens, size, actor_depth, edge, box, lower):
    """Use one level, yaw-aligned frame. No parenting to the camera or screen."""
    origin = camera[:3, 3]
    yaw = math.atan2(camera[1, 0], camera[0, 0])
    cs, sn = math.cos(yaw), math.sin(yaw)
    right = np.array([cs, sn, 0.])
    forward = np.array([-sn, cs, 0.])

    def point(u, v, depth):
        px, py = np.array([u, v])*size
        ray = camera[:3, :3] @ [(px-lens[0, 2])/lens[0, 0], (lens[1, 2]-py)/lens[1, 1], -1.]
        ray *= depth/(ray @ forward)
        return float(ray @ right), float(origin[2]+ray[2])

    l, y, r, end = edge
    x, top, u, _ = box
    # Reflective slabs often merge with the actor in monocular depth.
    # Infer the top footprint from its span and leave clearance behind it.
    back = actor_depth - .36
    ratio = (r-l)*size[0]/lens[0, 0]
    reach = float(np.clip(back*.85*ratio/(1+.85*ratio), .22, .68))
    front = back-reach
    if front < .65:
        return
    a, z0 = point(l, y, front)
    b, z1 = point(r, end, front)
    z = (z0+z1)/2
    if not (.18 < b-a < 2.8 and .45 < z-floor < 1.32):
        return
    thick = float(np.clip(z-point(l, top, front)[1], .017, .055))
    rows = []

    def add(key, name, lateral, distance, bottom, upper, color):
        x0, x1 = lateral
        d0, d1 = distance
        center = origin + right*((x0+x1)*.5) + forward*((d0+d1)*.5)
        center[2] = (bottom+upper)*.5
        rows.append(dict(id=f"shot-{shot['id']}-foreground-{key}", kind='BOX', name=name,
                         shot_id=shot['id'], frames=[shot['first']+1, shot['end']+1],
                         source='observed_foreground_support', foreground=True,
                         location=center.tolist(), rotation=[0., 0., yaw],
                         size=[x1-x0, d1-d0, upper-bottom], color=color))

    add('top', '前景 · 台面', (a, b), (front, back), z-thick, z, [.37, .32, .26])
    rail = front+.18*reach
    xmin = point(x, top, rail)[0]
    xmax = point(u, top, rail)[0]
    if min(b, xmax)-max(a, xmin) < .04:
        return
    add('end', '前景 · 端架', (xmin, xmax), (rail, rail+.30*reach),
        floor, z-thick, [.52, .54, .50])
    if lower:
        left, v = lower
        _, level = point(x, v, rail)
        outer = point(-.12 if left else 1.12, v, rail)[0]
        join = xmin+.65*(xmax-xmin) if left else xmax-.65*(xmax-xmin)
        if floor+.24 < level < z-thick-.045 and .38 < abs(outer-join) < 3.:
            bounds = sorted([outer, join])
            near = max(.28, rail-.92)
            add('pad', '前景 · 软垫', bounds, (near, rail), level-.13, level, [.30, .35, .39])
            add('base', '前景 · 底座', (bounds[0]+.03, bounds[1]-.03),
                (near+.025, rail-.015), floor, level-.13, [.34, .36, .37])
    return rows, dict(kind='supported_top', objects=[row['id'] for row in rows],
                      edge_uv=edge.tolist(), support_box_uv=box.tolist(),
                      front_depth_m=front, back_depth_m=back, actor_depth_m=actor_depth)


def _reprojection(top, edge, track, lenses, size):
    """A useful static placement must also hold up away from the sample frame."""
    a, b, c = np.array(top['size'])/2
    yaw = top['rotation'][2]
    cs, sn = math.cos(yaw), math.sin(yaw)
    lip = np.array([[-a*cs+b*sn, -a*sn-b*cs, c],
                    [a*cs+b*sn, a*sn-b*cs, c]]) + top['location']
    local = (lip-track[:, None, :3, 3]) @ track[:, :3, :3]
    if np.any(local[:, :, 2] >= 0):
        return
    image = (local*[1., -1., -1.]) @ lenses.transpose(0, 2, 1)
    uv = image[:, :, :2]/image[:, :, 2:]/size
    return float(np.max(np.abs(uv-edge.reshape(2, 2))))


def _fit(shot, anchors, size, floor, cancel):
    import cv2
    camera_path = Path(shot['camera'])
    folder = Path(shot.get('unrefined_camera') or camera_path).parent.parent
    detections = json.loads((folder/'people-detections.json').read_text('utf8'))
    with np.load(folder/'da3-raw.npz', allow_pickle=False) as da:
        frames = da['indices']
        if len(frames) < 3 or min(frames) < 0 or max(frames) >= len(detections):
            return
        depths = da['depth']
    with np.load(camera_path, allow_pickle=False) as cam:
        track = cam['camera_to_world']
        lenses = cam['intrinsics_frames'] if 'intrinsics_frames' in cam else np.broadcast_to(
            cam['intrinsics'], (len(track), 3, 3))
    if (len(track) <= max(frames) or len(lenses) != len(track) or len(depths) != len(frames) or
            not np.isfinite(track).all() or not np.isfinite(lenses).all() or
            (lenses[:, (0, 1), (0, 1)] <= 0).any() or not np.isfinite(depths).all() or depths.min() <= 0 or
            np.linalg.norm(track[:, :3, 3]-track[0, :3, 3], axis=1).max() > .10 or
            abs(track[:, 2, 2]).max() > .18 or abs(track[:, 2, 0]).max() > .04 or
            np.ptp(track[:, :3, :3], axis=0).max() > .035 or
            np.ptp(lenses[:, 0, 0]) > .025*lenses[0, 0, 0]):
        return
    images = []
    cap = cv2.VideoCapture(str(folder/'input.mp4'))
    try:
        for f in frames:
            cancel()
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(f))
            ok, image = cap.read()
            if not ok:
                return
            h, w = image.shape[:2]
            if max(h, w) > 1440:
                scale = 1440/max(h, w)
                image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            images.append(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
    finally:
        cap.release()
    images = np.asarray(images)
    people = [detections[i] for i in frames]
    for box in anchors:
        for edge in _edges(images, box):
            proof = _witnesses(images, depths, people, edge, size)
            if not proof:
                continue
            key, hits = proof
            actor = next((a for a in shot['actors'] if key in map(str, a.get('source_person_ids', ()))), None)
            if not actor:
                continue
            with np.load(actor['data'], allow_pickle=False) as body:
                indices = body['indices']
                delta = body['root_positions']-track[indices, :3, 3]
                distance = np.sum(delta * -track[indices, :3, 2], axis=1)
            if not len(distance) or not np.isfinite(distance).all():
                continue
            # Centre a single rigid placement across the measured camera drift.
            camera = np.mean(track[frames], axis=0)
            u, _, vt = np.linalg.svd(camera[:3, :3])
            camera[:3, :3] = u @ vt
            result = _volumes(shot, floor, camera, np.mean(lenses[frames], axis=0), size, float(distance.min()),
                              edge, box, _lower_surface(depths, box, edge))
            if result:
                rows, report = result
                error = _reprojection(rows[0], edge, track, lenses, size)
                if error is None or not error < .025:
                    continue
                report.update(actor=str(actor['id']), max_edge_error_uv=error,
                              sample_frames=[shot['first']+1+int(frames[i]) for i in hits])
                return rows, report


def augment(data, objects, reports, cancel):
    """Append one verified, editable foreground assembly per eligible shot."""
    views = {str(v['shot']): v for v in (data.get('scene_continuity') or {}).get('views', ())}
    by_shot = {str(r['shot_id']): r for r in reports}
    for shot in data['shots']:
        sid = str(shot['id'])
        report = by_shot.get(sid, {})
        if (not shot.get('actors') or not shot.get('camera') or sid not in views or
                report.get('mode') not in ('BOX', 'SLOPE') or report.get('cabin_context') or
                report.get('foreground_support') or report.get('registered_from') or report.get('seated_supports')):
            continue
        rows = [r for r in objects if str(r.get('shot_id')) == sid]
        floors = [r for r in rows if r.get('kind') == 'BOX' and r.get('name') == '地面']
        if len(floors) != 1 or any(r.get('foreground') or r.get('seat') for r in rows):
            continue
        anchors = list(_anchors(views[sid]))
        if not anchors:
            continue
        cancel()
        floor = floors[0]['location'][2] + .5*floors[0]['size'][2]
        try:
            result = _fit(shot, anchors, (data['width'], data['height']), floor, cancel)
        except InterruptedError:
            raise
        except (OSError, KeyError, IndexError, ValueError):
            # A legacy or partial job may have no per-shot visual witnesses.
            continue
        if not result:
            continue
        additions, evidence = result
        if len(objects)+len(additions) > 300 or set(evidence['objects']) & {r['id'] for r in objects}:
            continue
        objects.extend(additions)
        report['foreground_support'] = evidence
