"""Side exits measured against the empty background following a single walking actor."""
import subprocess
from pathlib import Path

import numpy as np


def _approach(points, present, width, height, fps):
    """Require a continuous lateral walk, lost torso and a receding trailing ankle."""
    active = np.flatnonzero(present)
    look = max(8, round(.4*fps))
    if (len(active) < 2*look or active[0] or np.any(np.diff(active) != 1)
            or len(present)-active[-1] < 9 or not 15. <= fps <= 60.):
        return None
    valid = (points[..., 2] >= .65) & np.isfinite(points).all(-1)
    ankle = valid[:, 15:17].any(1)
    measured = np.flatnonzero(ankle)
    if not len(measured) or not 0 <= active[-1]-measured[-1] <= 1:
        return None
    last = measured[-1]
    if valid[last+1:, :].any() or not ankle[last-3:last+1].all():
        return None
    torso = np.array([5, 6, 11, 12])
    idx = np.arange(last-look, last+1)
    seen = idx[valid[idx][:, torso].all(1)]
    if len(seen) < .5*look or seen[-1] < last-look//2:
        return None
    x = points[seen][:, torso, 0].mean(1)
    sign = 1 if x[0] > x[-1] else -1
    inward = x if sign > 0 else width-x
    if (inward[-1] > .09*width or inward[0]-inward[-1] < .12*width
            or np.mean(np.diff(inward) < 0.) < .8):
        return None
    feet = points[last-3:last+1, 15:17, 0]
    edges = np.where(valid[last-3:last+1, 15:17], feet if sign > 0 else width-feet, 0.).max(1)
    if (edges[-1] > .14*width or edges[0]-edges[-1] < .055*width
            or np.any(np.diff(edges) > .005*width)):
        return None
    y = np.median(points[seen][:, torso, 1], axis=0).reshape(2, 2).mean(1)
    foot = np.median(points[last-3:last+1, 15:17, 1][valid[last-3:last+1, 15:17]])
    if not (.1*height < y[0] < y[1] < foot < height and foot-y[0] > .25*height):
        return None
    return int(last), sign, (y[0], y[1], foot), float(edges[-1])


def _read(data, first, end):
    from .source_plate import ffmpeg
    from .storage import data_root

    path = Path(data.get('source', ''))
    if not path.is_file() or first < 0 or first > 600:
        return None
    w = min(432, int(data['width']))
    h = round(w*data['height']/data['width'])
    if h < 100 or h > 1024:
        return None
    try:
        command = [ffmpeg(data_root()), '-nostdin', '-v', 'error', '-threads', '1', '-filter_threads', '1',
                   '-i', str(path), '-an', '-vf', f'trim=start_frame={first}:end_frame={end},'
                   f'scale={w}:{h}:flags=area,format=rgb24', '-fps_mode', 'passthrough',
                   '-threads', '1', '-f', 'rawvideo', 'pipe:1']
        payload = subprocess.check_output(command, timeout=10, stderr=subprocess.DEVNULL,
                                          creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        return np.frombuffer(payload, np.uint8).reshape(end-first, h, w, 3)
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def _silhouette(images, bands):
    """Reject camera changes. Suppress texture noise using the far half of the frame."""
    _, h, w, _ = images.shape
    reference = np.median(images[-4:].astype(np.float32), axis=0)
    diff = np.abs(images-reference).max(3)
    for dim in (2, 1):
        padded = np.pad(diff, [(2, 2) if i == dim else (0, 0) for i in range(3)], mode='edge')
        diff = np.lib.stride_tricks.sliding_window_view(padded, 5, axis=dim).mean(-1)
    background = np.percentile(diff[:, :, w//2:], 98, axis=(1, 2))
    if background.max() > 60 or background[-3:].max() > 24:
        return None
    moving = diff > np.maximum(34., background+7.)[:, None, None]
    shoulder, hip, foot = np.array(bands)*h
    leg = foot-hip

    def edge(y0, y1, count):
        strip = moving[:, max(0, round(y0)):min(h, round(y1)), :w//3]
        return np.max(np.where(strip.sum(1) >= count, np.arange(strip.shape[2])+1, 0), axis=1)

    upper = edge(shoulder-.55*leg, hip+.17*leg, max(5, round(.018*leg*3)))
    lower = edge(hip+.32*leg, foot+.25*leg, max(3, round(.03*leg)))
    return np.column_stack((upper, lower))/w


def predict(images, bands, ankle, last):
    """At most one more exposure; require shrinking pixels and a clean empty tail."""
    bounds = _silhouette(images, bands)
    if bounds is None:
        return None
    upper, lower = bounds.T
    if (abs(lower[last]-ankle) > .11 or not .02 < lower[last] < .22
            or np.count_nonzero(upper[last:]) or np.any(lower[last+3:])
            or not .12 < lower[0] < .334 or upper[0] < .10):
        return None
    last_visible = last+int(lower[last+1] > 0.)+int(lower[last+2] > 0.)
    if (last_visible <= last or lower[last_visible] > .085
            or np.any(np.diff(lower[last-2:last_visible+1]) >= -.006)
            or np.any(np.diff(upper[last-3:last+1]) > .015)):
        return None
    return bounds[:last_visible+1]


def _visibility(obj, end):
    from .compat import action_curves
    anim = obj.animation_data
    if not anim or not anim.action or anim.nla_tracks or anim.drivers:
        return None
    curves = [c for c in action_curves(anim.action, anim.action_slot, require_slot=True)
              if c.data_path in ('hide_render', 'hide_viewport')]
    if len(curves) != 2:
        return None
    for curve in curves:
        points = curve.keyframe_points
        if (not points or abs(points[-1].co.x-end) > .05 or curve.modifiers
                or curve.evaluate(end-1) >= .5 or curve.evaluate(end) < .5):
            return None
    return curves


def _departed(images, points, bands, sign, width):
    """A leading ankle can be reassigned to the visible leg after crossing the border."""
    ankle = points[:, 15:17]
    visible = ankle[..., 2] >= .65
    x = ankle[..., 0]/width
    if sign < 0:
        x = 1.-x
    together = visible.all(1) & (np.abs(x[:, 1]-x[:, 0]) < .01) & (x.min(1) > .09)
    if together.sum() < 3:
        return None
    rows = np.flatnonzero(together)
    j = rows[0]
    if j < 4 or np.diff(rows).max() > 2:
        return None
    # A clear patch between the cropped leg and the remaining ankle confirms
    # that the missing ankle did not return to its detected position.
    _, hip, foot = bands
    _, h, w, _ = images.shape
    edge = images[:, round(h*(foot-.18*(foot-hip))):round(h*foot), :round(w*.06)]
    if not edge.size:
        return None
    delta = np.abs(edge-np.median(edge[-4:].astype(np.float32), axis=0)).max(-1)
    occupied = (delta > 40.).mean((1, 2))
    if (occupied[:j].max() < .45 or np.sum(occupied[rows] < .18) < 3):
        return None
    for side in (0, 1):
        prior = np.flatnonzero(visible[:j, side])
        if (len(prior) >= 2 and prior[-1] < j-1 and x[prior[-1], side] < .04
                and x[prior[-2], side] > x[prior[-1], side]
                and visible[prior[-1]:j, 1-side].all() and x[prior[-1]:j, 1-side].min() > .10):
            return side, int(prior[-1])
    return None


def _keep_outside(axis, skin, hip, view, edge, sign, offset, angle, start):
    """Continue the measured passing step without bringing the front leg back in."""
    def inward(a):
        from .previs_walk_support import _turn
        p = (skin-hip[:, None]) @ _turn(axis*a[:, None]).swapaxes(-1, -2)+hip[:, None]
        v = view[:, 0]+edge[:, None]*view[:, 2]
        return sign*((p+offset[:, None]) @ v[:, :3, None]+v[:, 3, None, None])[..., 0]

    from .previs_finish_ground_smoothing import _bounded_curve
    low = np.zeros_like(angle)
    high = np.full_like(angle, .45)
    for _ in range(10):
        mid = .5*(low+high)
        inside = inward(angle-mid).max(1) > -.003
        low, high = np.where(inside, mid, low), np.where(inside, high, mid)
    if np.max(high[start+1:]) >= .45:
        return None
    # Preserve a side-on forward reach instead of turning towards the frame
    # as soon as the root has moved beyond the border.
    low[:start] = 0.
    target = np.maximum.accumulate(low)
    target[:start+2] *= np.linspace(0., 1., start+2)
    cap = np.full_like(angle, .45)
    cap[0] = target[0] = 0.
    return angle-_bounded_curve(target, cap, 8.)


def _fit(context, camera, sample, frames, sign, bounds, departed):
    from .previs_walk_support import _turn, _unit
    from .previs_finish_ground_smoothing import _bounded_curve
    scene = context.scene
    mesh = sample['meshes'][0][0]
    torso = {g.index for g in mesh.vertex_groups if not g.name.endswith(('thigh', 'shin'))}
    top = [v.index for v in mesh.data.vertices if any(w.group in torso and w.weight > .99 for w in v.groups)]
    if not top:
        return None
    offset = np.zeros((len(frames), 3))
    angle = np.zeros(len(frames))
    axes = np.zeros_like(offset)
    hip = sample['legs'][:, :, 0]
    skin = np.array([[shin for shin, _ in row] for row in sample['shells']])
    views, edges = [], []
    ground = np.nanmedian(sample['soles'][..., 2]-sample['foot_gap'])
    if not np.isfinite(ground):
        return None
    # Work in signed horizontal coordinates measured from the exiting edge.
    # Solve a horizontal root shift and preserve the measured trailing lower leg.
    for i, f in enumerate(frames):
        scene.frame_set(int(f))
        view = np.asarray(camera.matrix_world.inverted())
        corners = np.asarray(camera.data.view_frame(scene=scene))
        slope = corners[:, 0]/-corners[:, 2]
        right = _unit(np.array([view[0, 0], view[0, 1], 0.]))*sign
        axes[i] = np.cross([0., 0., -1.], right)
        edge = slope.min() if sign > 0 else slope.max()
        views.append(view)
        edges.append(edge)
        span = np.ptp(slope)
        obj = mesh.evaluated_get(context.evaluated_depsgraph_get())
        vertices = np.array([obj.matrix_world @ obj.data.vertices[k].co for k in top])

        def distance(points, target):
            direction = view[0, :3]+(edge+sign*target*span)*view[2, :3]
            constant = view[0, 3]+(edge+sign*target*span)*view[2, 3]
            return ((points @ direction+constant)/(right @ direction)).max()

        upper, lower = bounds[i]
        # Continue moving once the torso has left the image. The lower
        # silhouette still constrains the last exposed part of the stride.
        shift = max(0., distance(vertices, upper))
        need = distance(skin[i], lower)
        if upper == 0.:
            shift = max(shift+.022, need+.045)
        shift = max(shift, need)
        offset[i] = -right*shift
        if shift > .34:
            return None
        left, high = 0., .10
        for _ in range(8):
            mid = .5*(left+high)
            test = (skin[i]-hip[i, :, None]) @ _turn(axes[i]*mid).T+hip[i, :, None]
            if distance(test, lower) < shift:
                left = mid
            else:
                high = mid
        angle[i] = left
    # Bound acceleration through a soft fit at the start of the correction.
    def smooth(x, radius):
        lo, hi = x-radius, x+radius
        lo[0], hi[0], lo[-1], hi[-1] = 0., 0., x[-1], x[-1]
        return _bounded_curve(lo, hi, 18.)
    offset = np.column_stack([smooth(c, .017) for c in offset.T])
    angle = smooth(angle, .02)
    pair = np.column_stack((angle, angle))
    if departed is not None:
        side, start = departed
        curve = _keep_outside(axes, skin[:, side], hip[:, side], np.asarray(views),
                              np.asarray(edges), sign, offset, angle, start)
        if curve is None:
            return None
        pair[:, side] = curve
    rot = _turn(axes[:, None]*pair[..., None])
    moved = (skin-hip[:, :, None]) @ rot.swapaxes(-1, -2)+hip[:, :, None]
    low = moved[..., 2].min(2)-ground
    offset[:, 2] = smooth(.004-low.min(1), .0015)
    if np.max(np.abs(offset[:, 2])) > .035 or np.max(np.linalg.norm(np.diff(offset, axis=0), axis=1)) > .095:
        return None
    return np.stack((rot, rot), axis=2), offset


def finish(context, entry, data, blockout, sample):
    """Try an observed edge exit on isolated actions. Keep the old walk on any regression."""
    from . import previs_finish_ground as ground
    from .previs_finish_ground_smoothing import _hinge_failures
    from .previs_walk_support import _keys
    camera, rig, shot, actor = entry
    scene = context.scene
    if (rig.parent or len(sample['meshes']) != 1 or camera.data.type != 'PERSP'
            or len(rig.children) != 1 or len(data.get('shots', ())) != 1):
        return False
    width, height, fps = data['width'], data['height'], data['fps']
    event = _approach(sample['source'][0], sample['present'], width, height, fps)
    if event is None:
        return False
    last, sign, bands, ankle = event
    first = last-max(9, round(.4*fps))
    images = _read(data, shot['first']+first, shot['first']+last+8)
    if images is None:
        return False
    images = images if sign > 0 else images[:, :, ::-1]
    bands = np.array(bands)/height
    bounds = predict(images, bands, ankle/width, last-first)
    if bounds is None:
        return False
    active = int(sample['present'].sum())
    count = first+len(bounds)
    if not active <= count <= active+1:
        return False
    mesh = sample['meshes'][0][0]
    end = int(sample['frames'][active])
    if not _visibility(rig, end) or not _visibility(mesh, end):
        return False
    before = ground._metrics(sample)
    prior = _hinge_failures(scene, entry, fps)
    with (ground._GroundActionTrials(scene, rig, sample['bones'][4:]) as action,
          ground._GroundActionTrials(scene, mesh, ()) as child):
        trial = action.copy(action.original)
        body = child.copy(child.original)
        action.bind(trial)
        child.bind(body)
        if count > active:
            for obj in (rig, mesh):
                for curve in _visibility(obj, end):
                    curve.keyframe_points[-1].co.x += 1.
                    curve.update()
                obj.update_tag()
        actual = ground._collect(context, *entry, data, blockout, source=sample['source'], floor=sample['floor'])
        if not np.array_equal(actual['present'], np.arange(len(actual['present'])) < count):
            return False
        frames = actual['frames'][first:count]
        window = {**actual, **{k: actual[k][first:count] for k in ('frames', 'legs', 'shells', 'soles', 'foot_gap')}}
        departed = _departed(images, sample['source'][0][first:count], bands, sign, width)
        fit = _fit(context, camera, window, frames, sign, bounds, departed)
        if fit is None:
            return False
        turns, translation = fit
        keys = _keys(scene, rig, window, turns, translation[:, 2])
        for (_, delta, _), shift in zip(keys, translation):
            delta.x += shift[0]
            delta.y += shift[1]
        ground._insert(rig, keys)
        check = ground._collect(context, *entry, data, blockout, source=sample['source'], floor=sample['floor'])
        result = ground._metrics(check)
        if (result['ground_failures'] or result['knee_failures']
                or result['source_median_px'] is None or before['source_median_px'] is None
                or result['source_median_px'] > before['source_median_px']+.005*height
                or not _hinge_failures(scene, entry, fps) <= prior
                or not ground._preserves_ground_samples(sample, sample, check)
                or ground._added_root_spikes(sample, check).any()):
            return False
        action.commit(trial)
        child.commit(body)
    rig['octap_walk_exit'] = len(frames)
    return True
