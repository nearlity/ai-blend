"""A measured masonry face behind a cropped, stationary driving interior."""
import numpy as np


def eligible(shot, layout):
    """A label alone supplies neither a surface nor a depth."""
    return bool(layout and layout.get('space') == 'vehicle'
                and (shot.get('vehicle_view') or {}).get('travel') == 'parked'
                and any('wall' in label.casefold().split() for label in (layout.get('landmarks') or ())
                        if isinstance(label, str)))


def observe(images, window, subject, frame_width, sign):
    """Use repeated horizontal joints outside the other person's face and shoulders."""
    if (not window.get('steady_mount') or len(images) != 5 or len(subject) != len(images)
            or np.shape(subject) != (len(images), 17, 3) or not frame_width):
        return None
    points = np.asarray(subject)[:, [0, 5, 6]]
    valid = (points[:, :, 2] > .5).all(axis=1)
    if np.count_nonzero(valid) < 3:
        return None
    x = points[valid, :, 0]/frame_width
    if sign < 0:
        x = 1.-x
    edge = float(np.max(x))+.025
    _, height, width = images.shape
    y, x = np.ogrid[:height, :width]
    pillar = window['pillar_top']+window['pillar_slope']*y/height
    mask = ((x >= edge*width) & (x < (pillar-.028)*width) &
            (y > height*.105) & (y < height*(window['sill']-.066)))
    counts = mask.sum(axis=1)
    # A narrow ridge or groove has coherent contrast along its length.
    frames = np.asarray(images, float)
    contrast = frames-.5*(np.roll(frames, 2, axis=1)+np.roll(frames, -2, axis=1))
    threshold = np.maximum(3., .064*frames)
    fraction = np.maximum((mask & (contrast >= threshold)).sum(2),
                          (mask & (contrast <= -threshold)).sum(2))/np.maximum(1, counts)
    fraction[:, counts < .06*width] = 0
    support = np.maximum.reduce([np.roll(fraction, j, axis=1) for j in (-1, 0, 1)])
    scores = np.sort(support, axis=0)[-3]
    levels = []
    for peak in np.argsort(-scores, kind='stable'):
        if scores[peak] < .56:
            break
        if all(abs(peak-prev) > .065*height for prev in levels):
            # A dark-light pair gives adjacent maxima. Centre the relief on
            # the line with the strongest median contrast across the samples.
            span = range(max(0, peak-3), min(height, peak+4))
            level = max((j for j in span if scores[j] >= .56 and counts[j]), default=peak,
                        key=lambda j: float(np.median(np.abs(contrast[:, j, mask[j]]))))
            levels.append(int(level))
    if not 3 <= len(levels) <= 6:
        return None
    levels.sort()
    intervals = np.diff(levels)/height
    # Allow a single obscured course, never fabricate its missing groove.
    ratios = intervals/intervals.min()
    if (not .075 <= intervals.min() <= .18 or np.ptp(levels) < .24*height
            or np.any(np.minimum(abs(ratios-1), abs(ratios-2)) > .28)):
        return None
    return dict(rows=[(i+.5)/height for i in levels],
                witnesses=[int((support[:, i] >= .56).sum()) for i in levels])


def _background(rows, report):
    structure = report.get('structures') or {}
    ref = structure.get('screen_fit') or {}
    if structure.get('kind') != 'OBSERVED_BACKGROUND' or not ref.get('objects'):
        return None
    view = np.asarray(ref['world'])
    depths, colors = [], []
    for row in rows:
        if (row.get('id') not in ref['objects'] or row.get('name') != '背景结构面'
                or row.get('kind') != 'HULL'):
            continue
        xyz = np.asarray(row['vertices'])+row['location']
        depths.append((xyz-view[:3, 3]) @ -view[:3, 2])
        colors.append(row['color'])
    if len(depths) < 2:
        return None
    z = np.concatenate(depths)
    if z.min() < .5 or np.ptp(z) > .16*z.mean():
        return None
    return float(z.max()), np.median(colors, axis=0).tolist()


def wall(blockout, state, sid, frames, size, ground):
    """A single closed wall beyond both people and the observed depth fragments."""
    lines = state.get('window') or {}
    measured = lines.get('exterior_courses')
    if (not measured or not lines.get('steady_mount') or not state.get('outside_depth')
            or not 3 <= len(measured.get('rows', ())) <= 6):
        return None
    rows = [o for o in blockout['objects'] if str(o.get('shot_id')) == sid]
    if any('墙' in o.get('name', '') or 'wall' in o.get('name', '').casefold() for o in rows):
        return None
    report = next((r for r in blockout.get('reports', ()) if str(r.get('shot_id')) == sid), {})
    background = _background(rows, report)
    if not background:
        return None
    depth, colour = background
    # Do not relocate an uncertain depth through the person to make it fit.
    if depth <= state['outside_depth']+.5 or not np.allclose(state['cameras'], state['cameras'][0]):
        return None
    cam = state['cameras'][0]
    k = np.median(state['ks'], axis=0)
    lateral, up, sight = cam[:3, 0], cam[:3, 1], -cam[:3, 2]
    eye = cam[:3, 3]
    normal = sight.copy()
    normal[2] = 0
    if abs(sight[2]) > .22 or abs(lateral[2]) > .23 or up[2] < .92:
        return None
    normal /= np.linalg.norm(normal)
    w, h = size
    # Extend the visible horizontal reach just past the image margins.
    # The standing face stays vertical, with the base on the vehicle's support.
    corners = []
    for y in (-.035, 1.035):
        for x in (-.035, 1.035):
            direction = sight+lateral*((x*w-k[0, 2])/k[0, 0])-up*((y*h-k[1, 2])/k[1, 1])
            corners.append(direction/(direction @ normal))
    corners = np.array(corners)
    plane = (depth+.08)/min(corners @ sight)
    front = eye+plane*corners
    right = np.cross(normal, [0., 0., 1.])
    span = (front-eye) @ right
    top = float(front[:, 2].max())
    if top-ground < .5 or np.ptp(span) > 14. or top-ground > 8.:
        return None
    points = []
    for x in (span.min(), span.max()):
        p = normal*plane+right*x
        course = [(top, 0.)]
        for y in measured['rows']:
            ray_plane = up+sight*((y*h-k[1, 2])/k[1, 1])
            z = eye[2]-(p @ ray_plane)/ray_plane[2]
            if z < ground+.04 or z > course[-1][0]-.04:
                return None
            course.extend(((z+.012, 0.), (z, .009), (z-.012, 0.)))
        course.append((ground, 0.))
        course += [(z, .12) for z, _ in reversed(course)]
        for height, recess in course:
            q = eye+p+normal*recess
            points.append([float(q[0]), float(q[1]), float(height)])
    n = len(points)//2
    # Split side caps into strips to avoid spanning a recessed joint.
    faces = [[i, (i+1) % n, (i+1) % n+n, i+n] for i in range(n)]
    for i in range(n//2-1):
        faces.extend(([i, n-1-i, n-2-i, i+1], [n+i, n+i+1, 2*n-2-i, 2*n-1-i]))
    centre = np.mean(points, axis=0)
    return dict(id='shot-'+sid+'-driving-exterior', name='外侧分缝墙', kind='HULL', shot_id=sid,
                frames=frames, source='observed_exterior_courses', size=[1., 1., 1.], rotation=[0., 0., 0.],
                location=centre.tolist(), vertices=(np.asarray(points)-centre).tolist(),
                faces=faces, color=colour)
