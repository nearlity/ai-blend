"""Suppress brief arm-chain reversals while preserving observed gesture timing."""
import numpy as np
from scipy.spatial.transform import Rotation
try:
    from .previs_support import joint_positions
except ImportError:
    from previs_support import joint_positions


def stabilize(world, roots, rest, keypoints, indices, cameras, intrinsics, fps):
    if len(world) < 3:
        return world, {}
    centers = np.arange(1, len(world) - 1)
    contiguous = (np.diff(indices)[:-1] == 1) & (np.diff(indices)[1:] == 1)
    positions = joint_positions(world, roots, rest)
    basis = cameras[:, :3, :3] @ np.diag([1., -1., -1.])
    camera_xyz = (positions - cameras[:, None, :3, 3]) @ basis
    chest = world[:, 9]
    result = world.copy()
    changes = {}
    for joint, child, start, end in ((16, 18, 5, 7), (17, 19, 6, 8),
                                      (18, 20, 7, 9), (19, 21, 8, 10)):
        # A smooth wrist-local rotation can still shake as the upper arm or
        # forearm reverses. Measure the whole segment relative to the chest.
        arm = Rotation.from_matrix(chest.transpose(0, 2, 1) @ world[:, joint])
        prev = (arm[1:-1].inv() * arm[:-2]).as_rotvec()
        nxt = (arm[1:-1].inv() * arm[2:]).as_rotvec()
        a, b = np.linalg.norm(prev, axis=1), np.linalg.norm(nxt, axis=1)
        dot = (prev * nxt).sum(axis=1) / np.maximum(a * b, 1e-12)
        peak = np.minimum(a, b)
        reversal = contiguous & (dot > .20) & (peak > np.radians(.8 * min(1., 30. / fps)))
        if not reversal.any():
            continue
        neighbors = np.zeros(len(centers), bool)
        neighbors[1:] |= reversal[:-1]
        neighbors[:-1] |= reversal[1:]
        correction = .5 * (prev + nxt)
        magnitude = np.linalg.norm(correction, axis=1)
        weight = (np.clip((dot - .20) / .60, 0, 1)
                  * np.clip(2 * peak / np.maximum(np.maximum(a, b), 1e-10), 0, 1)
                  * np.where(neighbors, .50, .78) * reversal)
        weight = np.minimum(weight, np.radians(13.) / np.maximum(magnitude, 1e-10))
        proposed = world[centers, joint] @ Rotation.from_rotvec(correction * weight[:, None]).as_matrix()
        ray = (proposed @ (rest[child] - rest[joint]))[:, None, :] @ basis[centers]
        tip = camera_xyz[centers, joint] + ray[:, 0]

        def project(points):
            pixel = (intrinsics[centers] @ points[:, :, None])[:, :, 0]
            return pixel[:, :2] / np.maximum(pixel[:, 2:], 1e-5)

        valid_camera = np.minimum.reduce((camera_xyz[centers, joint, 2],
                                          camera_xyz[centers, child, 2], tip[:, 2])) > .1
        observed = keypoints[:, end, :2] - keypoints[:, start, :2]
        observed_turn = observed[centers] - .5 * (observed[:-2] + observed[2:])
        # Reliable agreement on a single quick change of direction protects the
        # gesture. Two adjacent alternating estimates can come from the detector
        # itself; even there allow only a small screen-space adjustment.
        delta_uv = project(tip) - project(camera_xyz[centers, child])
        pixel_step = np.linalg.norm(delta_uv, axis=1)
        opposition = -(observed_turn * delta_uv).sum(axis=1) / np.maximum(pixel_step, 1e-8)
        tolerance = np.maximum(1.5, np.linalg.norm(observed[centers], axis=1) * .018)
        confidence = keypoints[:, [start, end], 2].min(axis=1)
        reliable = np.minimum.reduce((confidence[:-2], confidence[centers], confidence[2:])) > .5
        protected = reliable & (opposition > tolerance)
        allowance = tolerance * np.where(neighbors, 2., 1.)
        weight *= np.where(protected, np.minimum(1., allowance / np.maximum(pixel_step, 1e-8)), 1.)
        weight *= valid_camera
        active = magnitude * weight > np.radians(.2)
        if not active.any():
            continue
        ids = centers[active]
        rotated = world[ids, joint] @ Rotation.from_rotvec(correction[active] * weight[active, None]).as_matrix()
        result[ids, joint] = rotated
        if joint in (18, 19):
            # Keep the recorded wrist articulation and finger pose attached to
            # the corrected forearm, including its axial roll.
            change = rotated @ world[ids, joint].transpose(0, 2, 1)
            for distal in (child, child + 2):
                result[ids, distal] = change @ world[ids, distal]
        changes[str(joint)] = int(active.sum())
    return (result, changes) if changes else (world, {})
