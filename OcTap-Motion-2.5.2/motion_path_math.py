"""Ground-path editing of an evaluated Motion v1 clip; no inference or I/O."""
import copy
import numpy as np
from .text_adapter import _multiply, _inverse, _rotate


def warp(metadata, arrays, world_points, *, follow=True, offset=0., progress='MOTION'):
    """Return a separate clip. Body-relative rotations, height and time stay intact.

    Input must come from our Blender FK exporter. Curve coordinates are Blender
    world units; its Z is ignored. Turning is about world Z even for tilted rigs.
    """
    from . import motion_asset
    motion_asset.validate_asset(metadata, arrays)
    if metadata['producer']['adapter'] != 'blender-fk':
        raise ValueError('路径调整需要先采样当前角色动作')
    points = np.asarray(world_points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or not 2 <= len(points) <= 16385 or not np.isfinite(points).all():
        raise ValueError('路径需要有限的地面控制点')
    if not np.isfinite(offset) or progress not in ('TIME', 'MOTION'):
        raise ValueError('路径参数无效')
    transform = metadata['source_to_canonical']
    if np.any(np.asarray(transform['origin_m']) != 0):
        raise ValueError('路径来源坐标不受支持')
    unit = float(transform['scale_to_m'])
    q = np.asarray(transform['rotation_wxyz'], dtype=float)
    inverse = _inverse(q)
    old = _rotate(inverse, arrays['root_position_m'].astype(float))
    times = arrays['timestamps_s']
    if len(times) < 2 or times[-1] <= times[0]:
        raise ValueError('单帧姿势不能沿路径移动')
    xy = points[:, :2] * unit
    distance = np.r_[0., np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    keep = np.r_[True, np.diff(distance) > 1.e-7]
    xy, distance = xy[keep], distance[keep]
    if len(xy) < 2 or distance[-1] < .01:
        raise ValueError('路径在地面上的长度过短')
    # Smooth only the measured travel used to drive progress/heading. Never
    # smooth the animation, alter timestamps or impose guessed foot contacts.
    width = min(7, max(1, len(old) // 5 * 2 + 1))
    smooth = np.stack([np.convolve(np.pad(old[:, i], width//2, mode='edge'),
                       np.ones(width)/width, mode='valid') for i in range(2)], axis=1)
    travelled = np.r_[0., np.cumsum(np.linalg.norm(np.diff(smooth, axis=0), axis=1))]
    moving = np.max(np.linalg.norm(smooth-smooth[0], axis=1)) >= .1
    use_motion = progress == 'MOTION' and moving
    fraction = travelled / travelled[-1] if use_motion else (times-times[0])/(times[-1]-times[0])
    position = old.copy()
    for axis in range(2):
        position[:, axis] = np.interp(fraction*distance[-1], distance, xy[:, axis])
    yaw = np.full(len(times), float(offset))
    if follow:
        # Use path arc distance rather than frame differences: orientation stays
        # well-defined when the source stops and two output positions coincide.
        epsilon = max(.001, distance[-1]/1000)
        left = np.maximum(0, fraction*distance[-1]-epsilon)
        right = np.minimum(distance[-1], fraction*distance[-1]+epsilon)
        tangent = np.stack([np.interp(right, distance, xy[:, i])-np.interp(left, distance, xy[:, i]) for i in range(2)], axis=1)
        destination_heading = np.unwrap(np.arctan2(tangent[:, 1], tangent[:, 0]))
        # Face the curve using the evaluated pelvis heading, not the noisy
        # derivative of recovered video translation. Turn every world joint
        # together, preserving the authored body pose relative to the pelvis.
        # Near a vertical pelvis forward axis, interpolate the nearest usable
        # heading so a leaning pose cannot introduce NaN or a sudden fallback.
        forward = _rotate(inverse, _rotate(arrays['delta_world_quat'][:, 0], np.array([0., -1., 0.])))
        valid = np.linalg.norm(forward[:, :2], axis=1) > 1.e-4
        indices = np.flatnonzero(valid)
        if not len(indices):
            raise ValueError('角色朝向接近竖直，请关闭跟随路径转向')
        source_heading = np.interp(np.arange(len(old)), indices,
            np.unwrap(np.arctan2(forward[valid, 1], forward[valid, 0])))
        yaw += destination_heading-source_heading
    world_turn = np.stack((np.cos(yaw/2), np.zeros_like(yaw), np.zeros_like(yaw), np.sin(yaw/2)), axis=1)
    canonical_turn = _multiply(_multiply(q, world_turn), inverse)
    out = {key: value.copy() for key, value in arrays.items()}
    out['root_position_m'] = _rotate(q, position).astype(np.float32)
    rotations = _multiply(canonical_turn[:, None, :], arrays['delta_world_quat'])
    for frame in range(1, len(rotations)):
        continuous = arrays['rotation_valid'][frame] & arrays['rotation_valid'][frame-1]
        flip = continuous & (np.sum(rotations[frame]*rotations[frame-1], axis=1) < 0)
        rotations[frame, flip] *= -1
    out['delta_world_quat'][arrays['rotation_valid']] = rotations[arrays['rotation_valid']]
    if 'joints_world_m' in out:
        world_joints = _rotate(inverse, arrays['joints_world_m'])
        out['joints_world_m'] = _rotate(q, _rotate(world_turn[:, None, :], world_joints-old[:, None, :])+position[:, None, :]).astype(np.float32)
    out['foot_contacts'][:] = -1
    out['foot_anchor_valid'][:] = False
    out['foot_anchors_m'][:] = 0
    meta = copy.deepcopy(metadata)
    meta['processing']['motion_path'] = {'version': 1, 'length_m': float(distance[-1]),
        'source_travel_m': float(travelled[-1]), 'progress': 'MOTION' if use_motion else 'TIME',
        'follow_heading': bool(follow), 'heading_offset': float(offset), 'vertical_motion_preserved': True}
    motion_asset.validate_asset(meta, out)
    return meta, out
