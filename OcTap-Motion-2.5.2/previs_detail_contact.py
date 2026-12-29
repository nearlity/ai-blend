"""Rigid block contact for an observed curved handle. Coordinates in metres."""
from mathutils import Matrix, Euler, Vector
from mathutils.bvhtree import BVHTree

from .compat import action_curves


def _envelope(samples, tolerance):
    """Thin a clearance curve without letting its linear fit cross the surface."""
    keep = {0, len(samples)-1}
    stack = [(0, len(samples)-1)]
    while stack:
        a, b = stack.pop()
        if b <= a+1:
            continue
        slope = (samples[b]-samples[a])/(b-a)
        error, split = max((abs(samples[i]-samples[a]-slope*(i-a)), i)
                           for i in range(a+1, b))
        if error > tolerance:
            keep.add(split)
            stack.extend(((a, split), (split, b)))
    return sorted(keep)


def seat_hook(pivot, body, first, last, *, far=False):
    # The default forearm is wholly weighted to one bone. In this space the
    # moving bone cancels out, even when the body curves are simplified.
    rig = pivot.parent
    bone = rig.data.bones[pivot.parent_bone]
    rest = bone.matrix_local @ Matrix.Translation((0, bone.length, 0))
    space = (rest @ pivot.matrix_parent_inverse).inverted() @ body.matrix_local
    group = body.vertex_groups[pivot.parent_bone].index
    vertices = {v.index for v in body.data.vertices
                if any(g.group == group and g.weight > .95 for g in v.groups)}
    forearm = BVHTree.FromPolygons([space @ v.co for v in body.data.vertices],
                                  [p.vertices[:] for p in body.data.polygons
                                   if set(p.vertices) <= vertices])
    hook = next(o for o in pivot.children if o.name.startswith('弯柄'))
    points = [v.co.copy() for v in hook.data.vertices]
    faces = [p.vertices[:] for p in hook.data.polygons]
    anim = pivot.animation_data
    curves = {(fc.data_path, fc.array_index): fc for fc in
              action_curves(anim.action, anim.action_slot, require_slot=True)} if anim and anim.action else {}

    def position(frame):
        def value(path, i):
            fc = curves.get((path, i))
            return fc.evaluate(frame) if fc else getattr(pivot, path)[i]
        rot = Euler(tuple(value('rotation_euler', i) for i in range(3))).to_matrix()
        offset = Vector((value('location', 0), 0., value('location', 2)))
        verts = [rot @ v + offset for v in points]

        side = -1 if far else 1

        def intersects(y):
            y *= side
            for v in verts:
                v.y += y
            hit = bool(forearm.overlap(BVHTree.FromPolygons(verts, faces)))
            for v in verts:
                v.y -= y
            return hit

        # Sweep from the selected side. At a regrip the far face puts
        # the cuff in front of the return without shrinking the prop.
        outer = min(side*(space @ body.data.vertices[i].co).y for i in vertices)
        lo = outer-max(side*v.y for v in verts)-.001
        hi = 0.
        if not intersects(hi):
            hi = next((lo+i*.005 for i in range(1, 51) if intersects(lo+i*.005)), None)
            if hi is None:
                raise ValueError('无法定位弯柄与前臂的接触面')
        for _ in range(14):
            mid = (lo+hi)*.5
            if intersects(mid):
                hi = mid
            else:
                lo = mid
        return side*(lo-.00025)

    if not any(k[0] in {'rotation_euler', 'location'} for k in curves):
        pivot.location.y = position(first)
        return
    offsets = [position(f) for f in range(first, last+1)]
    for i in _envelope(offsets, .00012):
        pivot.location.y = offsets[i]
        pivot.keyframe_insert('location', index=1, frame=first+i, group='握点收紧')
    for fc in action_curves(anim.action, anim.action_slot, require_slot=True):
        if fc.data_path == 'location' and fc.array_index == 1:
            for kp in fc.keyframe_points:
                kp.interpolation = 'LINEAR'
            fc.update()
