"""Keep off-screen feet from moving a supported, nearly horizontal portrait."""
import numpy as np


def supported(sample, size, fps):
    """Require persistent independent evidence in the source and in the solved torso."""
    source = sample['source'][0]
    n = len(source)
    if (n < max(10, .6*fps) or not sample['present'].all() or sample['constructed'].any()
            or np.any(sample['external']) or sample['visible_ankles'].any()
            or np.any(source[:, 13:17, 2] >= .55)):
        return False
    torso = sample['joints'][:, 1] - sample['joints'][:, 0]
    if not np.all(np.abs(torso[:, 2]) < .55*np.linalg.norm(torso, axis=1)):
        return False
    w, h = size
    valid = (source[:, [0, 5, 6], 2] >= .65).all(1)
    shoulders = source[:, 5:7, :2].mean(1)
    if (np.sum(valid) < .8*n or np.max(np.ptp(shoulders[valid], axis=0)/size) > .10
            or np.median(np.linalg.norm(source[valid, 5, :2] - source[valid, 6, :2], axis=1)) < .25*h):
        return False
    # A stationary upright person partly hidden by a foreground object cannot
    # qualify on cropping alone. Track the same side of the torso throughout.
    for hip in (11, 12):
        good = valid & (source[:, hip, 2] >= .55)
        axis = shoulders[good] - source[good, hip, :2]
        if len(axis) < .55*n:
            continue
        direction = np.sign(np.median(axis[:, 0]))
        if np.mean((axis[:, 0]*direction > .32*w) &
                   (np.abs(axis[:, 1]) < .55*np.abs(axis[:, 0]))) >= .90:
            return True
    return False


def _offset(obj, delta, frames):
    """Add a constant gauge shift without changing animated tangents or timing."""
    from .compat import action_curves
    anim = obj.animation_data
    curves = {c.array_index:c for c in action_curves(anim.action, anim.action_slot)
              if c.data_path == 'delta_location'}
    for axis, value in enumerate(delta):
        if abs(value) < 1.e-7:
            continue
        if axis in curves:
            curve = curves[axis]
            for key in curve.keyframe_points:
                key.co.y += value
                key.handle_left.y += value
                key.handle_right.y += value
            curve.update()
        else:
            obj.delta_location[axis] += value
            for f in (frames[0], frames[-1]):
                obj.keyframe_insert('delta_location', index=axis, frame=int(f))


def _framing(scene, camera, rig, sample, size, fps):
    from bpy_extras.object_utils import world_to_camera_view
    from mathutils import Vector
    w, h = size
    bone = rig.pose.bones['head']
    center = bone.bone.matrix_local.inverted() @ Vector(rig['octap_previs_head_center'])
    radius = .5*float(rig['octap_previs_head_width'])
    poses, axes, shoulders = [], [], []
    for i in range(0, len(sample['frames']), max(1, round(fps/6))):
        scene.frame_set(int(sample['frames'][i]))
        view = camera.matrix_world.to_3x3().normalized()
        point = rig.matrix_world @ bone.matrix @ center
        q = world_to_camera_view(scene, camera, point)
        edge = world_to_camera_view(scene, camera, point+view.col[0]*radius)
        poses.append((q.x*w, (1-q.y)*h, q.z, (edge.x-q.x)*w))
        axes.append(np.array(view))
        for idx in (2, 3):
            ref = sample['source'][0][i, idx+3]
            if ref[2] >= .65:
                joint = world_to_camera_view(scene, camera, Vector(sample['joints'][i, idx]))
                shoulders.append(joint.x*w - ref[0])
    x, y, depth, r = np.array(poses).T
    if (not np.isfinite(poses).all() or not shoulders or np.max(np.ptp(axes, axis=0)) > .03
            or depth.min() <= radius or r.min() < .10*h or r.max() > .42*h):
        return None
    # One static adjustment, anchored to the real shoulder line. Keep the
    # original lens, turns, and camera motion independent of individual frames.
    scale = np.clip(np.median(r)/(.22*h), 1., 1.15)
    dx = np.median(shoulders) - (scale-1)*(np.median(x)-w*.5)
    dx = np.clip(dx, np.max(x-w*.5+r)-scale*w*.5, np.min(x-w*.5-r)+scale*w*.5)
    dy = max(0., np.percentile(r-y, 95) - (scale-1)*h*.5)
    units = radius/np.median(r)
    return axes[0] @ np.array([units*dx, units*dy, (scale-1)*np.median(depth)])


def _arms(context, camera, rig, shot, actor, data, blockout, sample, size):
    from . import previs_finish_ground as ground, previs_reclined_arms as arms
    keys = arms.keys(context, camera, rig, sample, size, data['fps'])
    if not keys:
        return
    bones = {bone for rows in keys.values() for _, _, values in rows for bone, _ in values}
    with ground._GroundActionTrials(context.scene, rig, bones) as trial:
        sides = set(keys)
        while sides:
            action = trial.copy(trial.original)
            trial.bind(action)
            ground._insert(rig, [row for side in sorted(sides) for row in keys[side]], write_root=False)
            clear = arms.clear_sides(context, rig, sample['frames'], sides)
            if clear != sides:
                # An obstructed arm must not veto the other arm's valid solve.
                trial.discard(action)
                sides = clear
                continue
            check = ground._collect(context, camera, rig, shot, actor, data, blockout,
                                    source=sample['source'], floor=sample['floor'], external=sample['external'])
            if (check and np.isfinite(check['gaps']).all() and check['gaps'].min() >= -.0005
                    and np.allclose(check['joints'], sample['joints'], atol=1.e-4)):
                trial.commit(action)
                rig['octap_reclined_arms'] = ','.join(sorted(sides))
                return check
            return


def settle(context, camera, rig, shot, actor, data, blockout, sample, cast, *, arms_only=False):
    from . import previs_finish_ground as ground
    if (len(shot.get('actors', ())) != 1 or not camera or camera.data.type != 'PERSP'
            or not rig.get('octap_previs_head_width') or 'octap_previs_head_center' not in rig
            or any(c == camera and other != rig for c, other, _, _ in cast)
            or any(shot.get(k) for k in ('held_props', 'vehicle_view', 'detail_view', 'contact_groups'))
            or any(actor.get(k) for k in ('schematic', 'support', 'seat_event', 'seated_profile'))
            or any(o.parent or o.constraints or not o.animation_data or not o.animation_data.action
                   or o.animation_data.drivers or o.animation_data.nla_tracks for o in (camera, rig))
            or sample['floor'].source != 'evaluated_ground_mesh'
            or not np.isfinite(sample['gaps']).all()):
        return
    size = (data['width'], data['height'])
    if not supported(sample, size, data['fps']):
        return
    if arms_only:
        return _arms(context, camera, rig, shot, actor, data, blockout, sample, size)
    lift = max(0., .004 - float(sample['gaps'].min()))
    if lift > ground.ROOT_LIMIT:
        return
    scene = context.scene
    shift = _framing(scene, camera, rig, sample, size, data['fps'])
    if shift is None or np.linalg.norm(shift) > .55:
        return
    up = np.array([0., 0., lift])
    with (ground._GroundActionTrials(scene, rig, ()) as motion,
          ground._GroundActionTrials(scene, camera, ()) as lens):
        body, view = motion.copy(motion.original), lens.copy(lens.original)
        motion.bind(body)
        lens.bind(view)
        _offset(rig, up, sample['frames'])
        _offset(camera, up+shift, sample['frames'])
        check = ground._collect(context, camera, rig, shot, actor, data, blockout,
                                source=sample['source'], floor=sample['floor'], external=sample['external'])
        if (not check or not np.isfinite(check['gaps']).all() or check['gaps'].min() < -.0005
                or not np.allclose(check['joints'], sample['joints']+up, atol=1.e-4)
                or not np.allclose(check['camera'], sample['camera']+up+shift, atol=1.e-4)):
            return
        motion.commit(body)
        lens.commit(view)
    return _arms(context, camera, rig, shot, actor, data, blockout, check, size) or check
