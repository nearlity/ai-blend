"""One editable object per physical part, with the measured camera-space placements at cuts."""
import json

import numpy as np


def place(collection, objects, key, views, owner=None):
    """Two rotations around a diagonal scale retain even a sheared camera registration."""
    import bpy
    from mathutils import Matrix
    from .compat import action_curves

    views = sorted(views, key=lambda view: view[1])
    outer = bpy.data.objects.new('场地 · 机位配准', None)
    inner = bpy.data.objects.new('场地 · 投影基准', None)
    inner.parent = outer
    for obj in (outer, inner):
        collection.objects.link(obj)
        obj.empty_display_size = .015
        obj.hide_select = True
        obj.rotation_mode = 'QUATERNION'
        if owner:
            obj['octap_blockout_owner'] = owner
    intervals = {}
    for sid, start, end, matrix in views:
        matrix = np.asarray(matrix, dtype=float)
        left, scale, right = np.linalg.svd(matrix[:3, :3])
        for axis, rotation in enumerate((left, right)):
            if np.linalg.det(rotation) < 0:
                if axis == 0:
                    left[:, -1] *= -1
                else:
                    right[-1] *= -1
                scale[-1] *= -1
        outer.location = matrix[:3, 3]
        outer.rotation_quaternion = Matrix(left.tolist()).to_quaternion()
        outer.scale = scale
        inner.rotation_quaternion = Matrix(right.tolist()).to_quaternion()
        for obj, channels in ((outer, ('location', 'rotation_quaternion', 'scale')), (inner, ('rotation_quaternion',))):
            for channel in channels:
                obj.keyframe_insert(channel, frame=start)
        intervals[start] = False
        intervals[end] = True
    for obj in objects:
        obj.parent = inner
        obj['octap_set_asset'] = key
        obj['octap_set_views'] = json.dumps([str(v[0]) for v in views])
        for channel in ('hide_viewport', 'hide_render'):
            for f, hidden in sorted({0: True, **intervals}.items()):
                setattr(obj, channel, hidden)
                obj.keyframe_insert(channel, frame=f)
    for obj in [outer, inner, *objects]:
        action = obj.animation_data.action
        if owner:
            action['octap_blockout_owner'] = owner
        for curve in action_curves(action):
            for point in curve.keyframe_points:
                point.interpolation = 'CONSTANT'


def layout(rows):
    """Return canonical rows and their per-cut transforms. Unrelated solids stay independent."""
    from mathutils import Euler
    from .blockout_spec import mesh_parts

    def points(row):
        verts = np.concatenate([v for _, v, _ in mesh_parts(row)])
        rotation = np.asarray(Euler(row['rotation']).to_matrix())
        return verts @ rotation.T + row['location']

    groups = {}
    for row in rows:
        if row.get('set_asset') and row.get('frames') and not any(row.get(k) for k in ('swing','seat_model','color_keys','vehicle_door_angles','vehicle_locations','vehicle_headings')):
            groups.setdefault(row['set_asset'], []).append(row)
    skip = set()
    placements = {}
    for key, members in groups.items():
        if len(members) < 2:
            continue
        base = members[0]
        source = points(base)
        basis = np.column_stack((source, np.ones(len(source))))
        views = [(base['shot_id'], *base['frames'], np.eye(4))]
        for row in members[1:]:
            target = points(row)
            if target.shape != source.shape:
                continue
            # Center the solve for far-off scenery and supply the unobserved normal of a planar part.
            a, b = source - source.mean(0), target - target.mean(0)
            if np.linalg.matrix_rank(a) == 2:
                edges = np.argsort(np.linalg.norm(a, axis=1))
                e = a[edges[-1]]
                j = np.argmax(np.linalg.norm(np.cross(e, a), axis=1))
                n = np.cross(e, a[j])
                m = np.cross(b[edges[-1]], b[j])
                if min(np.linalg.norm(n), np.linalg.norm(m)) < 1e-9:
                    continue
                a = np.vstack((a, n / np.sqrt(np.linalg.norm(n))))
                b = np.vstack((b, m / np.sqrt(np.linalg.norm(m))))
            linear, _, rank, _ = np.linalg.lstsq(a, b, rcond=None)
            if rank < 3:
                continue
            transform = np.eye(4)
            transform[:3,:3] = linear.T
            transform[:3,3] = target.mean(0) - linear.T @ source.mean(0)
            error = np.linalg.norm(basis @ transform[:3].T - target, axis=1).max()
            if error > max(.0002, .002*np.linalg.norm(np.ptp(target, axis=0))):
                continue
            views.append((row['shot_id'], *row['frames'], transform))
            skip.add(row['id'])
        if len(views) > 1:
            placements[base['id']] = (key, views)
    return skip, placements


def update_shared(rows,selected,changes):
    """Apply a proxy edit in the selected view's coordinate system to its physical part."""
    from mathutils import Euler, Matrix
    from .blockout_spec import vector
    asset=selected.get('set_asset')
    if not asset:return False
    members=[row for row in rows if row.get('set_asset')==asset]
    if len(members)<2:return False
    _,resolved=layout(members)
    if not resolved:return False
    _,views=next(iter(resolved.values()))
    basis={str(sid):m for sid,_,_,m in views}
    selected_view=str(selected['shot_id'])
    if selected_view not in basis:return False
    source_rotation=np.asarray(Euler(selected['rotation']).to_matrix())
    angles=vector(changes.get('rotation',selected['rotation']),3,'旋转')
    size=vector(changes.get('size',selected['size']),3,'尺寸')
    if min(size)<=.001:raise ValueError('尺寸必须大于零')
    scale=np.asarray(size)/selected['size']
    edit=np.eye(4)
    edit[:3,:3]=np.asarray(Euler(angles).to_matrix())@np.diag(scale)@source_rotation.T
    location=vector(changes.get('location',selected['location']),3,'位置')
    edit[:3,3]=location-edit[:3,:3]@selected['location']
    inverse=np.linalg.inv(basis[selected_view])
    for row in members:
        sid=str(row['shot_id'])
        if sid not in basis:continue
        placement=basis[sid]@inverse
        change=placement@edit@np.linalg.inv(placement)
        row['location']=(change[:3,:3]@row['location']+change[:3,3]).tolist()
        axes=change[:3,:3]@np.asarray(Euler(row['rotation']).to_matrix())
        if row['kind']=='HULL':
            row['vertices']=(np.asarray(row['vertices'])@axes.T).tolist()
            row['rotation']=[0.,0.,0.]
            row['size']=(np.asarray(row['size'])*scale).tolist()
        else:
            lengths=np.linalg.norm(axes,axis=0)
            row['rotation']=list(Matrix((axes/lengths).tolist()).to_euler())
            row['size']=(np.asarray(row['size'])*lengths).tolist()
    return True
