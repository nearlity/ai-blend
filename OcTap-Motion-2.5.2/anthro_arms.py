"""Refine a biped character's arm projections on the actual destination skeleton."""
import numpy as np

if __package__:
    from .previs_deck_contact import _positions, _rotate, _smooth
else:
    from previs_deck_contact import _positions, _rotate, _smooth


def _ray_offsets(joints, xy, cameras, intrinsics):
    # Keep the nearest point along the camera ray. One pixel observation
    # constrains two coordinates and cannot locate a wrist along that ray.
    image = np.column_stack((xy, np.ones(len(xy))))
    camera_rays = np.linalg.solve(intrinsics, image[..., None])[..., 0] * [1., -1., -1.]
    rays = (cameras[:, :3, :3] @ camera_rays[..., None])[..., 0]
    rays /= np.maximum(np.linalg.norm(rays, axis=1, keepdims=True), 1e-8)
    relative = joints - cameras[:, :3, 3]
    return rays * np.sum(relative * rays, axis=1, keepdims=True) - relative


def _bounded(values, limit):
    lengths = np.linalg.norm(values, axis=1, keepdims=True)
    return values * np.minimum(1., limit / np.maximum(1e-7, lengths))


def fit(rotations, roots, rest, keypoints, cameras, intrinsics, fps):
    """Use confident 2D evidence to aim a bounded, length-preserving two-bone chain."""
    if len(roots) < 3:
        return rotations
    count = len(roots)
    intrinsics = np.broadcast_to(intrinsics, (count, 3, 3))
    source = _positions(rotations, roots, rest)
    out = rotations.copy()
    radius = max(1, min(4, round(fps * .045)))
    image = (source - cameras[:, None, :3, 3]) @ cameras[:, :3, :3] * [1., -1., -1.]
    homogeneous = image @ np.swapaxes(intrinsics, 1, 2)
    xy = homogeneous[:, :, :2] / np.maximum(1e-6, homogeneous[:, :, 2:])
    # Anatomical labels may briefly flip on a spinning stylized character.
    # Opposite, distinctly separated shoulder directions cannot guide retargeting.
    screen = xy[:, 16] - xy[:, 17]
    observed = keypoints[:, 5, :2] - keypoints[:, 6, :2]
    ambiguous = np.sum(screen * observed, axis=1) < -.2 * (
        np.linalg.norm(screen, axis=1) * np.linalg.norm(observed, axis=1))
    for side in range(2):
        shoulder, elbow, wrist = 16 + side, 18 + side, 20 + side
        kp = keypoints[:, [5 + side, 7 + side, 9 + side]]
        chain = source[:, [shoulder, elbow, wrist]]
        reach = np.linalg.norm(rest[elbow] - rest[shoulder]) + np.linalg.norm(rest[wrist] - rest[elbow])
        offsets = _ray_offsets(chain[:, 2], kp[:, 2, :2], cameras, intrinsics)
        pole = _ray_offsets(chain[:, 1], kp[:, 1, :2], cameras, intrinsics)
        confidence = np.clip((np.min(kp[:, 1:, 2], axis=1) - .32) / .25, 0., 1.)
        confidence *= np.clip((kp[:, 0, 2] - .24) / .22, 0., 1.)
        confidence[ambiguous | (np.linalg.norm(offsets, axis=1) > .95 * reach)] = 0.
        offsets = _bounded(offsets, .43 * reach) * (.88 * confidence[:, None])
        pole = _bounded(pole, .25 * reach) * (.60 * confidence[:, None])
        filtered = np.stack([_smooth(v, radius) for v in offsets.T], axis=1)
        # Most temporal noise can be in the recovered wrist, while the image
        # observation is steady. Preserve its same-frame correction when trusted.
        same_frame = .76 * confidence[:, None]
        offsets = same_frame * offsets + (1. - same_frame) * filtered
        pole = np.stack([_smooth(v, radius) for v in pole.T], axis=1)
        for i in np.flatnonzero(np.linalg.norm(offsets, axis=1) > .002):
            sh, el, wr = chain[i]
            upper, lower = el - sh, wr - el
            la, lb = np.linalg.norm(upper), np.linalg.norm(lower)
            line = wr + offsets[i] - sh
            distance = np.linalg.norm(line)
            if min(la, lb, distance) < .001:
                continue
            axis = line / distance
            distance = np.clip(distance, abs(la - lb) + .001, la + lb - .001)
            projected_elbow = upper + pole[i]
            bend = projected_elbow - axis * (projected_elbow @ axis)
            if np.linalg.norm(bend) < .05 * la:
                continue
            along = (la*la - lb*lb + distance*distance) / (2 * distance)
            target_upper = axis * along + bend / np.linalg.norm(bend) * np.sqrt(max(0., la*la - along*along))
            up = _rotate(upper, target_upper, np.radians(30.))
            down = _rotate(lower, axis * distance - up @ upper, np.radians(42.))
            out[i, shoulder] = up @ rotations[i, shoulder]
            # Absolute joint rotations keep wrist and palm relative to their forearm.
            for joint in (elbow, wrist, 22 + side):
                out[i, joint] = down @ rotations[i, joint]
    return out
