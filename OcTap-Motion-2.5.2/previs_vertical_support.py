"""A static, editable relief for witnessed travel on a steep nearby surface."""
from pathlib import Path
import warnings
from zipfile import BadZipFile

import numpy as np

from .previs_floor_contact import observed_points


def _witnesses(source, size, fps):
    """Exclude a level jump, travelling on a bar and a stationary hang."""
    valid = observed_points(source, *size, confidence=.55, margin=0.)
    shoulder, wrist, hip, ankle = (source[:, i:i+2, 1] for i in (5, 9, 11, 15))
    torso = hip-shoulder
    body = valid[:, 5:7] & valid[:, 11:13] & (torso > 5.)
    reach = body & valid[:, 9:11] & (shoulder-wrist > .2*torso)
    footing = body.all(1) & valid[:, 15:17].all(1) & (abs(ankle[:, 0]-ankle[:, 1]) > .5*torso.mean(1))
    joint = np.flatnonzero(reach.any(1) & footing)
    if (len(joint) < max(5, round(.35*fps)) or np.ptp(joint) < fps
            or np.ptp(np.percentile(hip[body], (10, 90))) < 1.5*np.median(torso[body])):
        return None
    return reach, footing, valid


def _surface(depth, confidence, indices, lens, views, rays, source, size, witnesses):
    """Register independent background samples in one viewing direction chart.

    A per-image median removes the arbitrary depth scale. The actor's box is
    excluded. The body must be shallow against the measured surrounding relief,
    not swinging against distant scenery.
    """
    if (indices.ndim != 1 or len(indices) < 5 or indices.dtype.kind not in 'iu'
            or indices[0] < 0 or indices[-1] >= len(source) or (np.diff(indices) <= 0).any()
            or depth.ndim != 3 or len(depth) != len(indices) or depth.shape != confidence.shape
            or min(depth.shape[1:]) < 20 or lens.shape != (len(depth), 3, 3)
            or views.shape != (len(source), 4, 4) or not np.isfinite(lens).all()
            or not np.isfinite(views).all()):
        return None
    reach, footing, valid = witnesses
    height, width = depth.shape[1:]
    crops = np.array([width, height])/size
    layers, anchors = [], []
    for z, conf, i, k in zip(depth, confidence, indices, lens):
        if valid[i].sum() < 4:
            continue
        xy = source[i, valid[i], :2]*crops
        lo, hi = xy.min(0), xy.max(0)
        pad = max(3., .12*np.ptp(xy, axis=0).max())
        # Blender's local camera looks down -Z with positive Y up.
        r = (rays @ views[i, :3, :3])*[1., -1., -1.]
        uv = (r @ k.T)[..., :2] / r[..., 2:].clip(.01)
        good = ((r[..., 2] > .5) & (uv >= 0.).all(-1) & (uv < [width, height]).all(-1)
                & ((uv < lo-pad) | (uv > hi+pad)).any(-1))
        x, y = np.clip(uv, 0, [width-1, height-1]).astype(int).transpose(2, 0, 1)
        sample = z[y, x]/r[..., 2].clip(.01)
        good &= (conf[y, x] >= 1.3) & np.isfinite(sample) & (sample > 0.)
        if good.mean() < .35:
            continue
        norm = np.median(sample[good])
        layers.append(np.where(good, sample/norm, np.nan))
        # Compare the observed limbs with background immediately outside the box.
        ring = good & (uv > lo-3.*pad).all(-1) & (uv < hi+3.*pad).all(-1)
        contacts = np.flatnonzero(np.r_[reach[i], valid[i, 15:17] & footing[i]])
        if len(contacts) and ring.sum() >= 4:
            pts = source[i, np.array([9, 10, 15, 16])[contacts], :2]*crops
            u, v = pts.astype(int).T
            reference = np.median(z[y[ring], x[ring]])
            reliable = conf[v, u] >= 1.25
            near = reliable & (abs(z[v, u]-reference) < .12*reference)
            if near.any():
                anchors.append((i, bool((contacts[near] < 2).any()), bool((contacts[near] >= 2).any())))
    if (len(layers) < 5 or len(anchors) < 3 or np.ptp([a[0] for a in anchors]) < .2*len(source)
            or not any(a[1] for a in anchors) or not any(a[2] for a in anchors)):
        return None
    stack = np.array(layers)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        median = np.nanmedian(stack, axis=0)
        spread = np.nanmedian(abs(stack-median), axis=0)
    stable = (np.isfinite(stack).sum(0) >= max(3, .4*len(stack))) & (spread < .055)
    if stable.mean() < .45:
        return None
    # Reject blank depth maps, distant vistas and abrupt depth boundaries.
    if not .035 < np.ptp(np.percentile(median[stable], [10, 90])) < .45:
        return None
    field = np.where(stable, np.clip(median, .82, 1.18), 1.)
    return field, dict(views=len(layers), near_limbs=len(anchors), stable_fraction=float(stable.mean()))


def _basis(cameras):
    centre = np.median(cameras[:, :3, 3], axis=0)
    direction = -np.median(cameras[:, :3, 2], axis=0)
    direction[2] = 0.
    length = np.linalg.norm(direction)
    if length < .85 or np.linalg.norm(cameras[:, :3, 3]-centre, axis=1).max() > .035:
        return None
    forward = direction/length
    basis = np.column_stack([np.cross(forward, [0., 0., 1.]), forward, [0., 0., 1.]])
    return centre, basis


def _envelope(local, triangles, xs, zs, margin):
    """Conservative angular coverage of whole triangles, including their edges."""
    result = np.zeros((len(zs), len(xs)))
    for start in range(0, len(local), 24):
        xyz = local[start:start+24]
        uv = xyz[..., [0, 2]]/xyz[..., 1:2]
        projected = uv[:, triangles].reshape(-1, 3, 2)
        depths = xyz[:, triangles, 1].max(-1).ravel()
        lo = projected.min(1)-margin
        hi = projected.max(1)+margin
        x0 = np.searchsorted(xs, lo[:, 0]).clip(1, len(xs)-1)-1
        x1 = np.searchsorted(xs, hi[:, 0]).clip(1, len(xs)-1)
        z0 = np.searchsorted(zs, lo[:, 1]).clip(1, len(zs)-1)-1
        z1 = np.searchsorted(zs, hi[:, 1]).clip(1, len(zs)-1)
        for i in range((z1-z0).max()+1):
            for j in range((x1-x0).max()+1):
                keep = (z0+i <= z1) & (x0+j <= x1)
                np.maximum.at(result, (z0[keep]+i, x0[keep]+j), depths[keep])
    return result


def _shape(field, required, distance):
    """Spread a safety correction into its neighbours, retaining broad ridges."""
    surface = np.maximum(field*distance, required+.03)
    for _ in range(5):
        # Spread the required depth across a broad ridge. Avoid deep slots
        # along the path of individual limbs.
        around = np.pad(surface, 1, mode='edge')
        high = np.maximum.reduce([around[:-2, 1:-1], around[2:, 1:-1],
                                  around[1:-1, :-2], around[1:-1, 2:]])
        surface = np.maximum(surface, high-.045*distance)
        padded = np.pad(surface, 1, mode='edge')
        smoothed = (padded[1:-1, :-2]+padded[1:-1, 2:]+padded[:-2, 1:-1]+padded[2:, 1:-1])*.25
        surface = np.maximum(.35*surface+.65*smoothed, required+.03)
    return surface


def _proximity(local, skin, witnesses, xs, zs, front):
    """Upper bound on axial distance to the surface at measured limb tips."""
    _, _, valid = witnesses
    counts = []
    for group, mask in ((skin[:2], valid[:, 9:11]), (skin[2:], valid[:, 15:17])):
        nearest = np.full(len(local), np.inf)
        for side, indices in enumerate(group):
            points = local[:, indices]
            x, d, z = points.transpose(2, 0, 1)
            i = np.searchsorted(xs, x/d).clip(1, len(xs)-1)-1
            j = np.searchsorted(zs, z/d).clip(1, len(zs)-1)-1
            a = np.clip((x/d-xs[i])/(xs[i+1]-xs[i]), 0., 1.)
            b = np.clip((z/d-zs[j])/(zs[j+1]-zs[j]), 0., 1.)
            # Perspective-correct distance on the same lower-left to upper-right diagonal.
            inv = ((1.-np.maximum(a, b))/front[j, i]+np.minimum(a, b)/front[j+1, i+1]
                   + (a-b).clip(0.)/front[j, i+1]+(b-a).clip(0.)/front[j+1, i])
            nearest = np.minimum(nearest, np.where(mask[:, side], (1./inv-d).min(1), np.inf))
        counts.append(int(np.count_nonzero(nearest < .25)))
    return counts


def _solid(xs, zs, front, bottom):
    """Build one closed faceted slab. The base and rear are planar."""
    back = float(front.max())+.12
    levels = np.r_[0., zs]
    u, v = np.meshgrid(xs, levels)
    vertices, faces = [], []
    rows, cols = u.shape
    count = u.size
    for index, depth in enumerate((np.vstack([front[0], front]), np.full_like(u, back))):
        xyz = np.stack([u*depth, depth, v*depth], axis=-1)
        xyz[0, :, 2] = bottom
        vertices.extend(xyz.reshape(-1, 3))
        for j in range(rows-1):
            for i in range(cols-1):
                n = index*count+j*cols+i
                for face in ((n, n+1, n+1+cols), (n, n+1+cols, n+cols)):
                    faces.append(face[::-1] if index else face)
    edges = np.arange(count).reshape(rows, cols)
    border = np.r_[edges[0, :-1], edges[:-1, -1], edges[-1, :0:-1], edges[:0:-1, 0]].tolist()
    for a, b in zip(border, border[1:]+border[:1]):
        faces.append((b, a, a+count, b+count))
    return np.array(vertices), faces


def _plan(depth_path, view_path, source, size, fps, cameras, points, triangles, skin, floor):
    witnesses = _witnesses(source, size, fps)
    transform = _basis(cameras)
    if witnesses is None or transform is None:
        return None
    eye, basis = transform
    local = (points-eye)@basis
    depth = local[..., 1]
    if not np.isfinite(local).all() or depth.min() < 2. or not .15 < eye[2]-floor < 4.:
        return None
    uv = local[..., [0, 2]]/depth[..., None]
    # A single static backing needs a narrow range of camera centres. Allow
    # the maximum parallax of all cameras when protecting the projected body.
    margin = .002+1.5*np.linalg.norm(cameras[:, :3, 3]-eye, axis=1).max()/depth.min()
    if abs(uv).max() > .75:
        return None
    with np.load(depth_path, allow_pickle=False) as raw, np.load(view_path, allow_pickle=False) as view:
        if not np.array_equal(raw['original_hw'], size[::-1]):
            return None
        field_width = size[0]/float(view['intrinsics'][0, 0])
        if not .4 < field_width < 2.:
            return None
        lens = view['intrinsics_frames'] if 'intrinsics_frames' in view else view['intrinsics']
        corners = np.array([[x, y, 1.] for x in (0, size[0]) for y in (0, size[1])])
        boundary = (corners @ np.linalg.inv(lens).swapaxes(-1, -2))*[1., -1., -1.]
        rays = boundary@cameras[:, :3, :3].transpose(0, 2, 1)@basis
        if rays[..., 1].min() < .5:
            return None
        aperture = rays[..., [0, 2]]/rays[..., 1:2]
        low, high = aperture.min((0, 1))-.02, aperture.max((0, 1))+.02
        xs = np.linspace(min(low[0], uv[..., 0].min()-.08), max(high[0], uv[..., 0].max()+.08), 89)
        zs = np.linspace(0., max(high[1], uv[..., 1].max()+.07), 29)
        u, v = np.meshgrid(xs, zs)
        rays = np.stack([u, np.ones_like(u), v], axis=-1)@basis.T
        measured = _surface(raw['depth'], raw['depth_conf'], raw['indices'], raw['intrinsics'],
                            view['camera_to_world'], rays, source, size, witnesses)
    if not measured:
        return None
    field, report = measured
    required = _envelope(local, triangles, xs, zs, margin)
    front = _shape(field, required, np.median(depth))
    if not np.isfinite(front).all():
        return None
    arms, legs = _proximity(local, skin, witnesses, xs, zs, front)
    if min(arms, legs) < max(3, round(.1*fps)):
        return None
    vertices, faces = _solid(xs, zs, front, floor-eye[2]+.002)
    return vertices@basis.T+eye, faces, dict(report, near_forearm_frames=arms, near_shin_frames=legs,
                                            mode='static_depth_relief', contact_solved=False)


def install(context, entry, data, sample):
    """Place only a complete unparented reference take with a measured floor."""
    import bpy
    from .compat import solid_material
    from .previs_set_objects import place

    camera, rig, shot, actor = entry
    if (not data.get('blockout') or not str(shot['id']).isdigit()
            or (shot.get('stage_roles') or {}).get('anchors')
            or len(sample['meshes']) != 1 or len(sample['frames']) > 1200
            or not sample['present'].all() or not sample['external'][0].all()
            or not np.isfinite(sample['gaps']).all() or np.min(sample['gaps']) < -.001
            or not shot.get('camera') or len(actor.get('source_person_ids', ())) != 1):
        return None
    folder = Path(data['blockout']).parent
    depth_path = folder/f"shot-{int(shot['id']):02d}"/'da3-raw.npz'
    if not depth_path.is_file():
        return None
    heights = sample['soles'][..., 2]-sample['foot_gap']
    if not np.isfinite(heights).all() or np.ptp(heights) > .005:
        return None
    mesh = sample['meshes'][0][0]
    if not 8 <= len(mesh.data.vertices) <= 2048:
        return None
    skin = []
    for name in ('left_forearm', 'right_forearm', 'left_shin', 'right_shin'):
        group = mesh.vertex_groups.get(name)
        if group is None:
            return None
        indices = [v.index for v in mesh.data.vertices if any(g.group == group.index and g.weight > .9
                                                              for g in v.groups)]
        if not indices:
            return None
        skin.append(indices)
    scene = context.scene
    points, cameras = [], []
    for frame in sample['frames']:
        scene.frame_set(int(frame))
        obj = mesh.evaluated_get(context.evaluated_depsgraph_get())
        if obj.hide_render or len(mesh.data.vertices) != len(obj.data.vertices):
            return None
        if not points:
            obj.data.calc_loop_triangles()
            triangles = np.array([tuple(t.vertices) for t in obj.data.loop_triangles])
            if not len(triangles):
                return None
        local = np.empty(3*len(obj.data.vertices), np.float32)
        obj.data.vertices.foreach_get('co', local)
        matrix = np.asarray(obj.matrix_world)
        points.append(local.reshape(-1, 3)@matrix[:3, :3].T+matrix[:3, 3])
        cameras.append(np.array(camera.matrix_world))
    try:
        plan = _plan(depth_path, shot['camera'], sample['source'][0], (data['width'], data['height']),
                     data['fps'], np.array(cameras), np.array(points), triangles, skin, float(heights.max()))
    except (OSError, ValueError, IndexError, KeyError, EOFError, BadZipFile, ZeroDivisionError, np.linalg.LinAlgError):
        return None
    if not plan:
        return None
    vertices, faces, report = plan
    # Do not intersect another reconstructed object or duplicate a support.
    lo, hi = vertices.min(0), vertices.max(0)
    for other in scene.objects:
        if other.type != 'MESH' or other == mesh or other.hide_render:
            continue
        bounds = np.array([other.matrix_world@v.co for v in other.data.vertices])
        if len(bounds) and (bounds.min(0) < hi).all() and (bounds.max(0) > lo).all():
            return None
    model = bpy.data.meshes.new('竖直支撑面')
    model.from_pydata(vertices.tolist(), [], faces)
    # Smooth the sampled front only. Keep the return edges of the solid sharp.
    for poly in model.polygons:
        if poly.loop_total == 3 and poly.vertices[0] < len(vertices)//2:
            poly.use_smooth = True
    model.materials.append(solid_material('支撑面', (.46, .49, .51, 1.), roughness=.93))
    model.update()
    backing = bpy.data.objects.new('竖直支撑面', model)
    backing['octap_previs_shot_id'] = str(shot['id'])
    collection = bpy.data.collections.new('场地 · 竖直支撑')
    scene.collection.children.link(collection)
    collection.objects.link(backing)
    place(collection, [backing], 'vertical_support/'+str(shot['id']),
          [(shot['id'], shot['first']+1, shot['end']+1, np.eye(4))])
    return dict(report, object=backing.name)
