"""Pose placement shared by the visible markers and the model request."""
import math
import numpy as np


def pose_array(payload):
    value = np.asarray(payload, dtype=float)
    if value.shape != (369,) or not np.isfinite(value).all():
        raise ValueError('姿态无效，请重新添加')
    return value.copy()


def place_pose(payload, position, direction=None):
    value = pose_array(payload)
    value[[0, 2]] = position
    if direction is not None and np.linalg.norm(direction) > 1.e-8:
        angle = math.atan2(direction[0], direction[1]) - math.atan2(value[4], value[3])
        c, s = math.cos(angle), math.sin(angle)
        rotation = np.array(((c, 0, s), (0, 1, 0), (-s, 0, c)))
        points = value[5:95].reshape(30, 3)
        value[5:95] = (points @ rotation.T).ravel()
        matrices = value[95:275].reshape(30, 2, 3).swapaxes(1, 2)
        value[95:275] = (rotation @ matrices).swapaxes(1, 2).ravel()
        heading = math.atan2(direction[0], direction[1])
        value[3:5] = math.cos(heading), math.sin(heading)
    return value


def joint_positions(payload):
    value = pose_array(payload)
    points = value[5:95].reshape(30, 3).copy()
    points[:, 0] += value[0]
    points[:, 2] += value[2]
    return points


def source_to_world(point):
    origin = np.asarray(point((0, 0, 0)))
    axes = np.stack([np.asarray(point(axis)) - origin for axis in np.eye(3)], axis=1)
    inverse = np.linalg.inv(axes)
    result = np.eye(4)
    result[:3, :3] = inverse
    result[:3, 3] = -inverse @ origin
    return result


def world_positions(payload, matrix):
    matrix = np.asarray(matrix).reshape(4, 4)
    if not np.isfinite(matrix).all():
        raise ValueError('姿态参考空间无效')
    return joint_positions(payload) @ matrix[:3, :3].T + matrix[:3, 3]
