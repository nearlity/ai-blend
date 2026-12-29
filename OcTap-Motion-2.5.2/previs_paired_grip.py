"""Sustained, front-facing two-hand hold with independent thin-object evidence."""
from pathlib import Path

import numpy as np


def _pose(points, others):
    # Only measured joints survive observations()'s shared crop and visibility masks.
    shoulder = points[:, 5:7, :2]
    wrists = points[:, 9:11, :2]
    center = wrists.mean(1)
    width = shoulder[:, 0, 0] - shoulder[:, 1, 0]
    offset = center - shoulder.mean(1)
    gap = wrists[:, 0] - wrists[:, 1]
    elbow = points[:, 7:9]
    folded = ((elbow[:, :, 2] > .52)
              & ((elbow[:, :, 0] - wrists[:, :, 0]) * [1, -1] > .09 * width[:, None])
              & (abs(elbow[:, :, 1] - center[:, None, 1]) < .45 * width[:, None]))
    live = ((points[:, [5, 6, 9, 10], 2] > .60).all(1) & folded.any(1)
            & (width >= 105) & (abs(offset[:, 0]) < .32 * width)
            & (offset[:, 1] > .34 * width) & (offset[:, 1] < 1.13 * width)
            & (gap[:, 0] > .27 * width) & (gap[:, 0] < .86 * width)
            & (abs(gap[:, 1]) < .20 * width))
    for peer in others:
        near = np.linalg.norm(peer[:, :13, :2] - center[:, None], axis=2)
        live &= ~((peer[:, :13, 2] > .4) & (near < .59 * width[:, None])).any(1)
    return live


def _distance(a, b):
    delta = abs(a - b)
    return np.minimum(delta, 180 - delta)


def _object(image, points):
    """Look for matching chroma between the hands and emerging below one hand."""
    import cv2
    span = points[5, 0] - points[6, 0]
    wrists = points[9:11, :2]
    center = wrists.mean(0)
    x, y = np.rint(center - span * np.array([.49, .29])).astype(int)
    if min(x, y) < 0:
        return
    roi = image[y:y + round(.78 * span), x:x + round(.98 * span)]
    if roi.shape[0] < .52 * span or roi.shape[1] < .92 * span:
        return
    h, s, v = cv2.split(cv2.cvtColor(roi, cv2.COLOR_BGR2HSV))
    h = h.astype(float)
    # Estimate both hands' colours from inside the wrist line. Reject coloured
    # cuffs and cloth contiguous with either of those regions.
    masks = []
    strong = (s > 106) & (v > 28)
    radius = max(2, round(.043 * span))
    for u, t in np.rint(.62 * wrists + .38 * center - [x, y]).astype(int):
        sample = np.s_[t-radius:t+radius+1, u-radius:u+radius+1]
        tone = np.median(h[sample])
        if np.median(v[sample]) < 39 or np.median(s[sample]) < 24:
            return
        strong &= _distance(h, tone) > 24
        masks.append((_distance(h, tone) < 13) & (s > 18) & (v > .56 * np.median(v[sample])))
    _, labels, boxes, centers = cv2.connectedComponentsWithStats(strong.astype('uint8'))
    spans, drops = [], []
    for i, (u, t, w, height, area) in enumerate(boxes[1:], 1):
        if not max(5, .00014 * span**2) <= area < .013 * span**2:
            continue
        pos = centers[i] + [x, y]
        dx, dy = (pos - center) / span
        region = np.s_[t:t+height, u:u+w]
        hue = np.median(h[region][labels[region] == i])
        if (abs(dx) < .17 and -.22 < dy < .10 and .018 * span < w < .23 * span
                and height < min(1.05 * w, .085 * span)):
            spans.append((pos, hue))
        if (.05 < abs(dx) < .41 and .085 < dy < .39
                and .08 * span < height < .36 * span and height > 1.55 * w):
            drops.append((pos + [0, height / 2], hue))
    pairs = [(p, end, hue) for p, hue in spans for end, tint in drops
             if _distance(hue, tint) < 15 and .075 * span < abs(p[0]-end[0]) < .36 * span]
    if len(pairs) != 1:
        return
    p, end, hue = pairs[0]
    hands = []
    for i, mask in enumerate(masks):
        yy, xx = np.where(mask)
        xx, yy = xx + x, yy + y
        within = ((xx - p[0]) * (1-2*i) > 0) & ((xx - wrists[i, 0]) * (1-2*i) < .02 * span)
        within &= abs(yy - center[1]) < .20 * span
        if within.sum() < .021 * span**2:
            return
        hands.append([xx[within].mean(), yy[within].mean()])
    return [*p, *end, hue, *hands[0], *hands[1]]


def _track(points, ticks, rows, fps):
    from scipy.ndimage import gaussian_filter1d, median_filter
    n = len(points)
    if len(ticks) < max(.68*n, .42*fps, 7):
        return
    times = np.asarray(ticks)
    rows = np.asarray(rows)
    width = np.median(points[times, 5, 0] - points[times, 6, 0])
    side = np.sign(rows[:, 2] - rows[:, 0])
    if (times[0] > .10*fps or n-1-times[-1] > .10*fps or np.max(np.diff(times)) > .18*fps
            or np.ptp(side) or np.percentile(_distance(rows[:, 4], np.median(rows[:, 4])), 90) > 12
            or np.max(np.linalg.norm(np.diff(rows[:, :2], axis=0), axis=1) / np.diff(times)) > .095*width):
        return
    # The contact point follows the thin bridge. Use the two independently
    # visible hand centres to preserve differential movement without fingers.
    hands = rows[:, 5:].reshape(-1, 2, 2)
    delta = hands[:, 0] - hands[:, 1]
    delta[:, 0] -= np.median(delta[:, 0])
    values = np.column_stack([rows[:, :4], delta])
    filled = np.stack([np.interp(np.arange(n), times, col) for col in values.T], axis=1)
    smooth = gaussian_filter1d(median_filter(filled, size=(3, 1), mode='nearest'),
                               max(.65, .045*fps), axis=0, mode='nearest')
    return dict(side='left' if side[0] > 0 else 'right', targets=smooth.round(3).tolist(),
                evidence=dict(paired_wrists=len(times), matching_drop=True, shoulder_px=round(float(width), 2)))


def observe(shot, data, cancel):
    if __package__:
        from . import previs_source_joints as joints
    else:
        import previs_source_joints as joints
    n, fps = shot['end']-shot['first'], data['fps']
    actors = shot.get('actors', ())
    if (not 1 <= len(actors) <= 4 or n < max(.48*fps, 7)
            or any(shot.get(k) for k in ('held_props', 'grasp_segments', 'contact_groups', 'arm_lock',
                                         'forearm_exchange', 'detail_view', 'vehicle_view', 'edge_reach',
                                         'carried_flag', 'acro_support', 'stack_contact', 'fixed_support'))):
        return
    size = (data['width'], data['height'])
    points = [joints.observations(shot, a, size, fps) for a in actors]
    candidates = []
    for i, actor in enumerate(actors):
        if (len(actor.get('source_person_ids', ())) != 1
                or any(actor.get(k) for k in ('presence', 'schematic', 'support', 'raw_segments'))):
            continue
        live = _pose(points[i], points[:i] + points[i+1:])
        if live.mean() >= .80:
            candidates.append((actor, points[i], live))
    if len(candidates) != 1:
        return
    actor, p, live = candidates[0]
    import cv2
    path = Path(shot['camera']).parents[1] / 'input.mp4'
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    rows, ticks = [], []
    try:
        for t in range(n):
            if t % 8 == 0:
                cancel()
            ok, im = cap.read()
            if not ok or im.shape[1::-1] != size:
                return
            if live[t] and (row := _object(im, p[t])):
                rows.append(row)
                ticks.append(t)
    finally:
        cap.release()
    result = _track(p, ticks, rows, fps)
    if result:
        return dict(result, actor=str(actor['id']), first=shot['first']+1, last=shot['end'])


def collect(data, cancel, retake=None):
    if (data.get('block_model') != 'REFERENCE' or data.get('motion_profile') != 'SIMPLIFIED'
            or any(data.get('cast_signature') or ()) or data.get('held_prop_mode') != 'AUTO'):
        return
    for shot in data['shots']:
        if retake is not None and str(shot['id']) != str(retake):
            continue
        shot.pop('paired_grip', None)
        try:
            plan = observe(shot, data, cancel)
        except (OSError, ValueError, KeyError, IndexError):
            continue
        if plan:
            shot['paired_grip'] = plan


_SIDES = ('left_', 'right_')


def _solve(body, shoulders, tips, right, up):
    from .previs_acro_support import _axes, _unit
    from .previs_arm_lock import _gap, _lengths
    rotations, boxes = {}, []
    for side, sign, start, end in zip(_SIDES, (1, -1), shoulders, tips):
        upper, fore = side+'upper_arm', side+'forearm'
        a, b = _lengths(body, side)
        distance = np.linalg.norm(end-start)
        if not abs(a-b)+.015 < distance < a+b-.015:
            return
        ray = (end-start) / distance
        along = (a*a - b*b + distance*distance) / (2*distance)
        pole = .65*sign*right - up
        out = _unit(pole - (pole @ ray)*ray)
        joint = start + along*ray + np.sqrt(max(0., a*a-along*along))*out
        for name, src, dst, ref in (
                (upper, body.rest[fore], joint-start, np.cross(right, up)),
                (fore, body.ends[fore], end-joint, up)):
            rotations[name] = _axes(dst, ref) @ _axes(src-body.rest[name], [0., -1., 0.]).T
        boxes.append((body.skin[fore]-body.rest[fore]) @ rotations[fore].T + joint)
    if _gap(*boxes) < .003:
        return
    return rotations


def _poses(scene, camera, rig, body, frames, plan, size):
    import bpy
    graph = bpy.context.evaluated_depsgraph_get()
    poses, drops = [], []
    w, h = size
    for frame, row in zip(frames, plan['targets']):
        scene.frame_set(frame)
        if (scene.camera != camera or camera.data.type != 'PERSP' or rig.hide_render
                or camera.data.shift_x or camera.data.shift_y):
            return
        transform = np.array(camera.matrix_world)
        right, up, forward = transform[:3, 0], transform[:3, 1], -transform[:3, 2]
        origin = transform[:3, 3]
        shoulders = np.array([rig.matrix_world @ rig.pose.bones[s+'upper_arm'].head for s in _SIDES])
        span = (shoulders[0]-shoulders[1]) @ right
        if not .28 < span < .50 or up[2] < .90:
            return
        depth = (shoulders.mean(0) - origin) @ forward - .39
        f = camera.calc_matrix_camera(graph, x=w, y=h)[0][0]*w/2
        if depth <= .24 or f <= 0:
            return
        u, v, x, y, dx, dy = row
        scale = depth / f
        center = origin + depth*forward + ((u-w/2)*right + (h/2-v)*up)*scale
        across = right * (.109 + np.clip(dx*scale, -.012, .012)) - up*np.clip(dy*scale, -.024, .024)
        tips = np.array([center + .5*across, center - .5*across])
        rotations = _solve(body, shoulders, tips, right, up)
        if rotations is None:
            return
        poses.append((None, rotations))
        bottom = center + scale*((x-u)*right + (v-y)*up)
        drops.append(bottom - tips[int(plan['side']=='right')])
    return poses, drops


def _prop(scene, rig, body, shot, plan, drops):
    import bpy
    from mathutils import Vector
    from .previs_prop_fit import sparse
    from .previs_prop_mesh import _Geometry, _material
    from .previs_prop_scene import _show, _linear
    collection = scene.collection
    first = plan['first']

    def tag(obj):
        obj['octap_previs_shot_id'] = str(shot['id'])
        obj['octap_previs_actor_id'] = plan['actor']
        _show(obj, first, [True]*len(drops))

    # The mesh cap extends past the hand bone. Parent a native socket to
    # each actual cap so later FK edits continue to move the bridge.
    sockets = []
    for side in _SIDES:
        name = side+'forearm'
        bone = rig.data.bones[name]
        obj = bpy.data.objects.new('OcTap · 握点 · '+side[:-1], None)
        collection.objects.link(obj)
        obj.parent, obj.parent_type, obj.parent_bone = rig, 'BONE', name
        obj.location = bone.matrix_local.inverted() @ Vector(body.ends[name]) - Vector((0, bone.length, 0))
        obj.empty_display_size = .007
        obj.hide_select = True
        tag(obj)
        sockets.append(obj)
    if plan['side'] == 'right':
        sockets.reverse()
    mat = _material('PairedGrip', 'F6F6F2')
    block = _Geometry()
    block.sweep([(0, 0, 0), (0, .10, 0)], .009)
    bridge = block.attach(collection, rig, '双手握持', mat)
    bridge.parent = None
    bridge['octap_paired_grip'] = True
    bridge.constraints.new('COPY_LOCATION').target = sockets[0]
    stretch = bridge.constraints.new('STRETCH_TO')
    stretch.target, stretch.rest_length, stretch.volume = sockets[1], .10, 'NO_VOLUME'
    tag(bridge)
    cord = _Geometry()
    cord.sweep([(0, 0, 0), (0, 0, .1)], .006)
    drop = cord.attach(collection, rig, '垂端', mat)
    drop.parent = None
    drop.constraints.new('COPY_LOCATION').target = sockets[0]
    drop.rotation_mode = 'QUATERNION'
    for i in sparse(np.asarray(drops), .0015):
        v = Vector(drops[i])
        drop.rotation_quaternion = Vector((0, 0, 1)).rotation_difference(v)
        drop.scale.z = v.length / .1
        drop.keyframe_insert('rotation_quaternion', frame=first+int(i))
        drop.keyframe_insert('scale', index=2, frame=first+int(i))
    _linear(drop)
    tag(drop)


def _install(scene, camera, rig, shot, plan, size):
    from . import previs_acro_support as ac
    from .previs_finish_ground import _GroundActionTrials
    from .previs_prop_scene import _locked
    if (rig.get('octap_block_preset') != 'REFERENCE' or rig.get('octap_custom_character')
            or rig.parent or rig.constraints or _locked(rig)
            or not rig.animation_data or not rig.animation_data.action
            or plan['first'] != shot['first']+1 or plan['last'] != shot['end']
            or len(plan['targets']) != shot['end']-shot['first']):
        return
    frames = range(plan['first'], plan['last']+1)
    scene.frame_set(frames[0])
    geom = ac._geometry(rig)
    if not geom or not geom[0].shoulder_fk or any(len(geom[0].skin[s+'forearm']) != 8 for s in _SIDES):
        return
    body = geom[0]
    bones = [rig.pose.bones[s+k] for s in _SIDES for k in ('upper_arm', 'forearm')]
    if any(b.constraints or any(b.lock_rotation) or b.rotation_mode != 'QUATERNION' for b in bones):
        return
    result = _poses(scene, camera, rig, body, frames, plan, size)
    if not result:
        return
    poses, drops = result
    with _GroundActionTrials(scene, rig, bones) as trial:
        action = trial.copy(trial.original)
        trial.bind(action)
        if not ac._bind(scene, rig, poses, frames, move_root=False):
            return
        _prop(scene, rig, body, shot, plan, drops)
        trial.commit(action)
    return True


def install(scene, data, retake=None):
    from .previs_acceptance import current_cast
    initial = scene.frame_current
    changed = []
    try:
        for camera, rig, shot, actor, *_ in current_cast(scene, data):
            plan = shot.get('paired_grip')
            if (not plan or plan.get('applied') or str(actor['id']) != plan['actor']
                    or retake is not None and str(shot['id']) != str(retake)
                    or any(o.get('octap_paired_grip') and str(o.get('octap_previs_shot_id')) == str(shot['id'])
                           for o in scene.objects)):
                continue
            if _install(scene, camera, rig, shot, plan, (data['width'], data['height'])):
                rig['octap_paired_grip_span'] = [int(plan['first']), int(plan['last'])]
                plan['applied'] = True
                changed.append(shot['id'])
    finally:
        scene.frame_set(initial)
    return changed

