"""Resolve a small camera pitch against two separated support points on open terrain."""
import numpy as np


def fit(scene, frames, supports, subjects, rate):
    from mathutils import Matrix, Quaternion, Vector
    difference = supports[:, 1] - supports[:, 0]
    distance = np.linalg.norm(difference[:, :2], axis=1)
    early = np.arange(len(frames)) < len(frames) / 3
    reliable = early & (distance > 1.3)
    if reliable.sum() < max(5, .45 * rate):
        return False
    direction = np.median(difference[reliable, :2] / distance[reliable, None], axis=0)
    if np.linalg.norm(direction) < .85:
        return False
    direction /= np.linalg.norm(direction)
    depth = difference[:, :2] @ direction
    reliable &= depth > 1.15
    if reliable.sum() < .45 * rate:
        return False
    slopes = difference[reliable, 2] / depth[reliable]
    middle = np.median(slopes)
    if not .018 < abs(middle) < .15 or np.median(abs(slopes-middle)) > .036:
        return False
    # The pitch ceases to be observable as the feet overlap. Ease it back to
    # the original solution instead of dividing by the inter-foot distance.
    limit = np.arctan(.12)
    raw = np.clip(np.arctan2(difference[:, 2], np.maximum(depth, .5)), -limit, limit)
    raw *= np.clip((depth - .45) / .6, 0., 1.)
    radius = max(1, round(.10 * rate))
    angles = np.median(np.lib.stride_tricks.sliding_window_view(
        np.pad(raw, radius, mode='edge'), 2 * radius + 1), axis=1)
    max_step = np.deg2rad(12.) / rate
    for i in range(1, len(angles)):
        angles[i] = np.clip(angles[i], angles[i-1]-max_step, angles[i-1]+max_step)
    axis = Vector((-direction[1], direction[0], 0.))
    # Camera-relative rigid transforms preserve the silhouettes, limb lengths
    # and contact distances. All original samples are read before any key write.
    channels = [[] for _ in subjects]
    guards = []
    for f in (frames.start - 1, frames.stop):
        if scene.frame_start <= f <= scene.frame_end:
            scene.frame_set(f)
            guards.append((f, [(o.location.copy(), o.rotation_quaternion.copy() if o.rotation_mode == 'QUATERNION'
                                else o.rotation_euler.copy()) for o in subjects]))
    for i, f in enumerate(frames):
        scene.frame_set(f)
        pivot = Vector(np.mean(supports[i], axis=0))
        turn = Quaternion(axis, angles[i]).to_matrix().to_4x4()
        transform = Matrix.Translation(pivot) @ turn @ Matrix.Translation(-pivot)
        for obj, track in zip(subjects, channels):
            prop = 'rotation_quaternion' if obj.rotation_mode == 'QUATERNION' else 'rotation_euler'
            old_pos, old_rot = obj.location.copy(), getattr(obj, prop).copy()
            obj.matrix_world = transform @ obj.matrix_world
            rotation = getattr(obj, prop).copy()
            if track:
                rotation.make_compatible(track[-1][1])
            track.append((obj.location.copy(), rotation, prop))
            obj.location = old_pos
            setattr(obj, prop, old_rot)
    for i, (obj, track) in enumerate(zip(subjects, channels)):
        prop = track[0][2]
        for f, guard in guards:
            obj.location, rotation = guard[i]
            setattr(obj, prop, rotation)
            obj.keyframe_insert('location', frame=f, group='场地朝向')
            obj.keyframe_insert(prop, frame=f, group='场地朝向')
        for f, (pos, rot, prop) in zip(frames, track):
            obj.location = pos
            setattr(obj, prop, rot)
            obj.keyframe_insert('location', frame=f, group='场地朝向')
            obj.keyframe_insert(prop, frame=f, group='场地朝向')
    return True
