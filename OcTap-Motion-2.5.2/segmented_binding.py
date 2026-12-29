"""Identify rigid human parts without touching the supplied geometry.

Only accept a complete upright, bilateral layout with a separate head, trunk,
arms and legs. A failed fit hands the input back to the normal skin solver.
"""
import numpy as np


def _islands(points, edges, weld):
    neighbours = [set() for _ in points]
    for a, b in edges:
        neighbours[a].add(b)
        neighbours[b].add(a)
    if weld:
        # A GLB or FBX may split every face at sharp normals. Connect equal
        # positions for the detection pass only. Keep all original indices.
        seen = {}
        for i, p in enumerate(points):
            other = seen.setdefault(tuple(p), i)
            neighbours[i].add(other)
            neighbours[other].add(i)
    remaining = set(range(len(points)))
    while remaining:
        stack = [remaining.pop()]
        ids = []
        while stack:
            i = stack.pop()
            ids.append(i)
            fresh = neighbours[i] & remaining
            remaining.difference_update(fresh)
            stack.extend(fresh)
        yield ids


def _fit(points, parts):
    low = points.min(axis=0)
    high = points.max(axis=0)
    h = high[2] - low[2]
    axis = (low[0] + high[0]) * .5
    if h <= 1.e-5 or not .20*h <= high[0]-low[0] <= 1.6*h:
        return None

    def center(ids):
        return points[ids].mean(axis=0)

    def cap(ids, k, sign):
        pts = points[ids]
        d = sign * pts[:, k]
        return pts[d >= d.max() - .2 * np.ptp(d)].mean(axis=0)

    def joint(a, b, k, direction):
        return (cap(a, k, direction) + cap(b, k, -direction)) * .5

    def x(ids):
        return (center(ids)[0] - axis) / h

    def z(ids):
        return (center(ids)[2] - low[2]) / h

    middle = sorted((ids for ids in parts if abs(x(ids)) < .028), key=z)
    if not 5 <= len(middle) <= 9 or z(middle[-1]) < .83 or not .38 < z(middle[0]) < .62:
        return None
    weights = dict(hips=middle[0], spine=sum(middle[1:-3], []),
                   chest=middle[-3], neck=middle[-2], head=middle[-1])
    guides = dict(hips=center(middle[0]), spine=joint(middle[0], middle[1], 2, 1),
                  chest=joint(middle[-4], middle[-3], 2, 1), neck=joint(middle[-3], middle[-2], 2, 1),
                  head=joint(middle[-2], middle[-1], 2, 1), head_top=cap(middle[-1], 2, 1))
    for prefix, sign in (('left_', 1), ('right_', -1)):
        side = [ids for ids in parts if x(ids)*sign >= .028]
        legs = sorted((ids for ids in side if .09 < z(ids) < .53), key=z)
        feet = sorted((ids for ids in side if z(ids) <= .09), key=lambda ids: center(ids)[1])
        arms = sorted((ids for ids in side if z(ids) >= .53), key=lambda ids: abs(x(ids)))
        long_parts = [ids for ids in arms if np.ptp(points[ids, 0]) > .08*h]
        if len(legs) != 2 or len(feet) not in (1, 2) or len(long_parts) != 2:
            return None
        shin, thigh = legs
        foot = feet[-1]
        upper, fore = long_parts
        if any(np.ptp(points[ids, 2]) < .12*h for ids in legs) or abs(x(upper)) >= abs(x(fore)):
            return None
        shoulders = [ids for ids in arms if abs(x(ids)) < abs(x(upper))]
        digits = [ids for ids in arms if abs(x(ids)) > abs(x(fore))]
        if len(shoulders) != 1 or not digits or len(digits)+3 != len(arms):
            return None
        shoulder = shoulders[0]
        hand = sum(digits, [])
        wrist = joint(fore, hand, 0, sign)
        # Do not fold an unrelated floating prop or garment into a hand.
        if any(np.linalg.norm(center(ids)-wrist) > .16*h for ids in digits):
            return None
        pieces = dict(shoulder=shoulder, upper_arm=upper, forearm=fore, hand=hand,
                      thigh=thigh, shin=shin, foot=foot)
        tips = dict(shoulder=cap(shoulder, 0, -sign), upper_arm=joint(shoulder, upper, 0, sign),
                    forearm=joint(upper, fore, 0, sign), hand=wrist, hand_tip=cap(hand, 0, sign),
                    thigh=cap(thigh, 2, 1), shin=joint(thigh, shin, 2, -1), foot=joint(shin, foot, 2, -1),
                    toe_tip=cap(feet[0], 1, -1))
        if len(feet) == 2:
            pieces['toe'] = feet[0]
            tips['toe'] = joint(foot, feet[0], 1, -1)
        else:
            tips['toe'] = .3*tips['foot'] + .7*tips['toe_tip']
        weights.update({prefix+k: ids for k, ids in pieces.items()})
        guides.update({prefix+k: point for k, point in tips.items()})

    if sorted(sum(weights.values(), [])) != list(range(len(points))):
        return None
    for key, point in guides.items():
        if key.startswith('left_'):
            opposite = guides['right_' + key[5:]].copy()
            opposite[0] = 2*axis - opposite[0]
            if np.linalg.norm(opposite-point) > .035*h:
                return None
    return guides, weights


def _simple_fit(points, parts):
    """Place the pivots of the original ten-part model on its actual caps."""
    from .characters import _simple_parts
    pieces = _simple_parts(points, parts)
    if not pieces:
        return None
    weights = {key: part[0] for key, part in pieces.items()}

    def cap(name, direction):
        pts = points[weights[name]]
        z = direction * pts[:, 2]
        return pts[z >= z.max() - .14*np.ptp(z)].mean(axis=0)

    hips = cap('chest', -1)
    crown = cap('head', 1)
    neck = .5*(cap('chest', 1)+cap('head', -1))
    torso = neck-hips
    guides = dict(hips=hips, spine=hips+.35*torso, chest=hips+.73*torso,
                  neck=hips+.93*torso, head=neck, head_top=crown)
    for side in ('left_', 'right_'):
        arm, fore = side+'upper_arm', side+'forearm'
        thigh, shin = side+'thigh', side+'shin'
        top = cap(arm, 1)
        shoulder = top.copy()
        shoulder[0] = .55*top[0]+.45*hips[0]
        elbow = .5*(cap(arm, -1)+cap(fore, 1))
        wrist = cap(fore, -1)
        knee = .5*(cap(thigh, -1)+cap(shin, 1))
        ankle = cap(shin, -1)
        length = np.linalg.norm(knee-ankle)
        tips = dict(shoulder=shoulder, upper_arm=top, forearm=elbow, hand=wrist,
                    hand_tip=wrist+.2*(wrist-elbow), thigh=cap(thigh, 1), shin=knee,
                    foot=ankle, toe=ankle+[0, -.20*length, 0], toe_tip=ankle+[0, -.35*length, 0])
        guides.update({side+k: point for k, point in tips.items()})
    return guides, weights


def fit(points, edges):
    """Return world guides and original vertex indices, including split seams."""
    points = np.asarray(points, dtype=float)
    if not 80 <= len(points) <= 8192 or not np.isfinite(points).all():
        return None
    for weld in (False, True):
        parts = list(_islands(points, edges, weld))
        if len(parts) != 10 and not 19 <= len(parts) <= 100:
            continue
        if any(not 8 <= len(ids) <= 256 for ids in parts):
            continue
        # Require solids. This also rejects face fragments and clothing strips.
        if any(np.any(np.ptp(points[ids], axis=0) < 1.e-8) for ids in parts):
            continue
        result = _simple_fit(points, parts) if len(parts) == 10 else _fit(points, parts)
        if result:
            return (*result, len(parts))
    return None


def detect(meshes):
    """Recover per-object groups for a single joined mesh or a set of parts."""
    if not 80 <= sum(len(o.data.vertices) for o in meshes) <= 8192:
        return None
    points, edges, spans = [], [], []
    for obj in meshes:
        if not obj.data.polygons:
            return None
        start = len(points)
        world = obj.matrix_world.copy()
        points.extend(tuple(world @ v.co) for v in obj.data.vertices)
        edges.extend((start+a, start+b) for a, b in (e.vertices for e in obj.data.edges))
        spans.append((start, len(points)))
    found = fit(points, edges)
    if not found:
        return None
    guides, weights, count = found
    from .characters import _bone_layout
    if any(np.linalg.norm(guides[b]-guides[a]) < 1.e-5 for _, a, b, _ in _bone_layout()):
        return None
    per_mesh = []
    for start, stop in spans:
        groups = {name: [i-start for i in ids if start <= i < stop] for name, ids in weights.items()}
        per_mesh.append({name: ids for name, ids in groups.items() if ids})
    return guides, per_mesh, count
