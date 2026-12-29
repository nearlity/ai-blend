
"""Reduce FK leg shake while preserving witnessed poses and measured ground."""

import numpy as np

from . import previs_assembly_motion as motion

# Ground samples use these columns for the two shoulders, knees and ankles.
SOURCE_COLUMNS = (2, 3, 5, 6, 8, 9)
KNEE_WITNESSES = ((5, 13), (8, 14))


def _bounded_curve(lower, upper, strength):
    """Project a minimum-curvature correction onto per-exposure bounds."""
    # The squared norm of the second-difference stencil is bounded by 16.
    step = .9 / (1. + 16. * strength)
    correction = np.clip(np.zeros(len(lower)), lower, upper)
    for _ in range(400):
        curvature = strength * np.diff(correction, n=2)
        gradient = correction.copy()
        gradient[:-2] += curvature
        gradient[1:-1] -= 2. * curvature
        gradient[2:] += curvature
        updated = np.clip(correction - step * gradient, lower, upper)
        if np.max(np.abs(updated - correction)) < 1.e-8:
            break
        correction = updated
    return correction


def _limited_curve(frames, lower, upper, strength):
    result = np.empty(len(frames))
    for run in motion.contiguous(frames):
        result[run] = _bounded_curve(lower[run], upper[run], strength)
    return result


def _smooth_rotations(scene, rig, sample, indices, rapid, radius):
    from .previs_sole_guard import _local_quaternions

    frames = sample['frames'][indices]
    rotations = sample['leg_rotations'][indices]
    corrections = np.empty_like(rotations)
    for run in motion.contiguous(frames):
        filtered = motion.lowpass(rotations[run], radius)
        left, _, right = np.linalg.svd(filtered)
        left[..., :, -1] *= np.linalg.det(left @ right)[..., None]
        smooth = np.where(rapid[indices[run]][..., None, None], rotations[run], left @ right)
        corrections[run] = smooth @ rotations[run].swapaxes(-1, -2)
    bones = sample['bones'][4:]
    edits = []
    for i, frame in enumerate(frames):
        scene.frame_set(int(frame))
        values = []
        for side in range(2):
            chain = bones[3 * side:3 * side + 3]
            delta = corrections[i, 3 * side:3 * side + 2]
            values.extend(zip(chain, _local_quaternions(rig, chain, delta)))
        edits.append((int(frame), rig.delta_location.copy(), values))
    return edits


def _ankle_bounds(sample, support, indices, side, margin):
    from .previs_finish_ground import FOOT_TOLERANCE, GROUND_TOLERANCE

    gaps = np.empty(len(indices))
    for i, row in enumerate(indices):
        shell = np.vstack(sample['shells'][row][side])
        distances = shell[:, 2] - sample['floor'].at(shell)
        gaps[i] = distances[np.isfinite(distances)].min(initial=np.inf)
    if not np.isfinite(gaps).all():
        return None
    lower = -GROUND_TOLERANCE + margin - gaps
    upper = np.where(support[:, side], FOOT_TOLERANCE - margin - sample['foot_gap'][indices, side], .1)
    return lower, upper


def _ground_addback(scene, rig, start, sample, indices, strength, margin, locked):
    """Keep the hip and link lengths fixed, with bounded changes at the ankle."""
    from .previs_finish_ground import _local_quaternions, align, solve_chain

    frames = sample['frames'][indices]
    legs = sample['legs'][indices]
    feet = legs[:, :, 2].copy()
    lengths = np.linalg.norm(np.diff(legs, axis=2), axis=-1)
    is_gait = start['gait'][indices, None]
    support = start['support'][indices]
    standing = support & ~is_gait
    cap = np.where(is_gait, 15., 10.)
    incoming = start['angles'][indices]
    # Leave a small angular margin for evaluation of the baked FK keys.
    preferred = np.where(support, np.maximum(cap - .6, np.where(incoming > cap, incoming, 0.)), 179.)
    reach = np.sqrt((lengths ** 2).sum(2) + 2. * lengths.prod(2) * np.cos(np.deg2rad(preferred)))
    for side in range(2):
        bounds = _ankle_bounds(sample, standing, indices, side, margin)
        if bounds is None:
            return None
        lower, upper = bounds
        freeze = locked & (lower <= 0.) & (upper >= 0.)
        lower[freeze] = upper[freeze] = 0.
        if np.any(lower > upper):
            return None
        feet[:, side, 2] += _limited_curve(frames, lower, upper, strength)
        offset = feet[:, side] - legs[:, side, 0]
        radius = np.linalg.norm(offset[:, :2], axis=1)
        direction = np.divide(offset[:, :2], radius[:, None], out=np.zeros_like(offset[:, :2]),
                              where=radius[:, None] > .0001)
        minimum = np.sqrt(np.maximum(0., reach[:, side] ** 2 - offset[:, 2] ** 2)) - radius
        maximum = np.sqrt(np.maximum(0., (lengths[:, side].sum(1) - 1.e-5) ** 2 - offset[:, 2] ** 2)) - radius
        minimum[freeze] = maximum[freeze] = 0.
        if np.any(minimum > maximum):
            return None
        radial = _limited_curve(frames, minimum, maximum, strength)
        feet[:, side, :2] += direction * radial[:, None]
    edits = []
    bones = sample['bones'][4:]
    for i, frame in enumerate(frames):
        scene.frame_set(int(frame))
        values = []
        for side in range(2):
            start, knee, ankle = legs[i, side]
            foot = feet[i, side]
            if np.linalg.norm(foot - ankle) < 5.e-7:
                continue
            result = solve_chain(start, knee, ankle, foot, knee, foot[2])
            if result is not None:
                middle, end = result
                delta = (align(knee - start, middle - start), align(ankle - knee, end - middle))
                chain = bones[3 * side:3 * side + 3]
                values.extend(zip(chain, _local_quaternions(rig, chain, delta)))
        if values:
            edits.append((int(frame), rig.delta_location.copy(), values))
    return edits


def _bend_plane(chain, knee_angle, ankle_angle):
    """Rotate the two-link geometry without changing either link or ankle height."""
    start, knee, end = chain
    cosine, sine = np.cos(ankle_angle), np.sin(ankle_angle)
    yaw = np.array(((cosine, -sine, 0.), (sine, cosine, 0.), (0., 0., 1.)))
    end = start + yaw @ (end - start)
    knee = start + yaw @ (knee - start)
    axis = end - start
    axis /= np.linalg.norm(axis).clip(1.e-8)
    centre = start + axis * ((knee - start) @ axis)
    radial = knee - centre
    return centre + np.cos(knee_angle) * radial + np.sin(knee_angle) * np.cross(axis, radial), end


def _fit_source_knees(scene, camera, start, sample, indices, data):
    from mathutils import Vector
    from bpy_extras.object_utils import world_to_camera_view

    size = np.asarray((data['width'], data['height']))
    budget = .01 * size[1]
    result = np.zeros((len(indices), 2, 2))
    for side, (joint, source_joint) in enumerate(KNEE_WITNESSES):
        previous = start['errors'][indices, joint]
        difference = sample['errors'][indices, joint] - previous
        for i in np.flatnonzero(difference > budget):
            row = indices[i]
            scene.frame_set(int(sample['frames'][row]))
            chain = sample['legs'][row, side]
            witness = start['source'][0][row, source_joint, :2]
            candidates = []
            # Search a bounded movement of the ankle azimuth and the knee
            # pole. The final projection and all mesh checks still apply.
            for angle in np.deg2rad(np.arange(-55., 56.)):
                for azimuth in np.deg2rad(np.arange(-4.5, 5., .5)):
                    knee, ankle = _bend_plane(chain, angle, azimuth)
                    uv = world_to_camera_view(scene, camera, Vector(knee))
                    error = np.linalg.norm(np.array((uv.x, 1. - uv.y)) * size - witness) - previous[i]
                    if uv.z > 0. and error <= budget - .03:
                        cost = abs(angle) + 10. * np.linalg.norm(ankle - chain[2])
                        candidates.append((cost, angle, azimuth))
            if not candidates:
                return None
            result[i, side] = min(candidates)[1:]
    return result


def _apply_source_knees(scene, rig, sample, indices, fitted, radius):
    from .previs_finish_ground import _local_quaternions, align

    frames = sample['frames'][indices]
    turns = np.zeros_like(fitted)
    for run in motion.contiguous(frames):
        for row, side in np.argwhere(np.any(fitted[run] != 0., axis=2)):
            first = run[row]
            weight = np.exp(-.5 * ((run - first) / max(1., radius * .5)) ** 2)
            turns[run, side] += weight[:, None] * fitted[first, side]
    edits = []
    bones = sample['bones'][4:]
    for i, frame in enumerate(frames):
        scene.frame_set(int(frame))
        values = []
        for side in range(2):
            pole, azimuth = turns[i, side]
            if abs(pole) + abs(azimuth) < 1.e-6:
                continue
            chain = sample['legs'][indices[i], side]
            start, old_knee, old_ankle = chain
            knee, ankle = _bend_plane(chain, pole, azimuth)
            delta = (align(old_knee - start, knee - start), align(old_ankle - old_knee, ankle - knee))
            selected = bones[3 * side:3 * side + 3]
            values.extend(zip(selected, _local_quaternions(rig, selected, delta)))
        if values:
            edits.append((int(frame), rig.delta_location.copy(), values))
    return edits


def _projection_deltas(previous, sample):
    old = previous['errors'][:, SOURCE_COLUMNS]
    new = sample['errors'][:, SOURCE_COLUMNS]
    known = np.isfinite(old)
    return np.where(known, np.where(np.isfinite(new), new - old, np.inf), -np.inf)


def _hinge_failures(scene, cast_entry, fps):
    from .previs_finish_hinges import check

    return {(row.get('bone'), frame)
            for row in check(scene, [cast_entry], fps)
            for first, last in row.get('failed', ())
            for frame in range(first, last + 1)}



def _plate_geometry(scene, camera, rig, frames, names):
    """Capture the evaluated camera, lens and joint coordinates at the source exposures."""
    poses, transforms, corners, perspective = [], [], [], []
    for frame in frames:
        scene.frame_set(int(frame))
        view = scene.camera or camera
        poses.append([tuple(rig.matrix_world @ rig.pose.bones[name].head) for name in names])
        transforms.append(np.asarray(view.matrix_world.normalized().inverted(), float))
        triplet = np.asarray(view.data.view_frame(scene=scene)[:3], float)
        pinhole = view.data.type != 'ORTHO'
        if pinhole:
            triplet = -triplet / triplet[:, 2:3]
        corners.append((triplet[2, 0], triplet[1, 1], triplet[1, 0], triplet[0, 1]))
        perspective.append(pinhole)
    return tuple(np.asarray(x) for x in (poses, transforms, corners, perspective))


def _screen(geometry, shift, size):
    points, view, corners, perspective = geometry
    coordinates = np.einsum('tij,tnj->tni', view[:, :3, :3], points + shift[:, None, :]) + view[:, None, :3, 3]
    depth = -coordinates[..., 2]
    divisor = np.where(perspective[:, None], np.where(depth > .001, depth, np.nan), 1.)
    projected = (coordinates[..., :2] / divisor[..., None] - corners[:, None, :2]) / (
        corners[:, None, 2:] - corners[:, None, :2])
    projected[..., 1] = 1. - projected[..., 1]
    return projected * size


def capture_reference(scene, camera, rig, sample, data):
    """Read the previous native pose before this stage writes any root keys."""
    from .previs_pose_constraints import CHAINS

    names = [name for _, group in CHAINS for name in group]
    if not all(name in rig.pose.bones for name in names):
        return None
    indices = np.flatnonzero(sample['ground_editable'])
    size = np.asarray((data['width'], data['height']))
    geometry = _plate_geometry(scene, camera, rig, sample['frames'][indices], names)
    return indices, _screen(geometry, np.zeros((len(indices), 3)), size)


def _window_excess(indices, points, reference, candidate, size, fps):
    visible = ((points[..., 2] >= .65) & np.isfinite(points).all(-1)
               & (points[..., :2] >= 0.).all(-1) & (points[..., :2] < size).all(-1)
               & np.isfinite(reference).all(-1))
    old = np.linalg.norm(reference - points[..., :2], axis=-1)
    new = np.linalg.norm(candidate - points[..., :2], axis=-1)
    times = (indices / fps).astype(int)
    windows = []
    for second in np.unique(times):
        rows = times == second
        known = visible[rows]
        if known.any(0).sum() >= 4:
            latest = new[rows][known]
            increase = np.median(latest) - np.median(old[rows][known]) if np.isfinite(latest).all() else np.inf
            windows.append((rows, float(increase)))
    return windows, visible


def _root_jitter(sample, indices, path, rapid):
    frames = sample['frames'][indices]
    return motion.jitter(sample['leg_rotations'][indices, :1], path, frames, rapid[:, None])[1]


def _limited_root_target(scene, camera, rig, data, before, current, indices, width, reference, limit):
    from .previs_finish_ground import ROOT_HORIZONTAL_LIMIT
    from .previs_pose_constraints import CHAINS

    names = [name for _, group in CHAINS for name in group]
    columns = [joint for group, _ in CHAINS for joint in group]
    if not all(name in rig.pose.bones for name in names):
        return None
    size = np.asarray((data['width'], data['height']))
    frames = current['frames'][indices]
    evidence = current['source'][0][indices]
    rapid = motion.source_rapid(indices, evidence, size, data['fps'])[:, 0]
    points = evidence[:, columns]
    rest = before['joints'][indices, 0]
    root = current['joints'][indices, 0]
    relative = root - rest
    if reference is None or not np.array_equal(reference[0], indices):
        return None
    previous_pixels = reference[1]
    geometry = _plate_geometry(scene, camera, rig, frames, names)
    direction = root - current['camera'][indices]
    direction[:, 2] = 0.
    direction /= np.linalg.norm(direction, axis=1, keepdims=True).clip(1.e-8)
    smooth = _limited_vec(frames, relative, width) - relative
    depth_shift = (smooth * direction).sum(1)[:, None] * direction
    depth_shift[rapid] = 0.
    initial_root = _root_jitter(current, indices, root, rapid)
    weak = .8 if initial_root > limit else 0.
    for amount in (weak, 1.):
        displacement = depth_shift * amount
        trial_jitter = _root_jitter(current, indices, root + displacement, rapid)
        if trial_jitter > limit:
            continue
        projected = _screen(geometry, displacement, size)
        windows, visible = _window_excess(indices, points, previous_pixels, projected, size, data['fps'])
        bad = np.zeros(len(frames), bool)
        for frames_in_window, increase in windows:
            if increase > .01 * size[1]:
                bad |= frames_in_window
        if bad.any():
            witnessed = visible & bad[:, None] & np.isfinite(projected).all(-1)
            if witnessed.sum() < 4:
                continue
            x = (_screen(geometry, displacement + (.01, 0., 0.), size) - projected) / .01
            y = (_screen(geometry, displacement + (0., .01, 0.), size) - projected) / .01
            jacobian = np.column_stack((x[witnessed].ravel(), y[witnessed].ravel()))
            residual = (points[..., :2] - projected)[witnessed].ravel()
            translation = np.linalg.solve(jacobian.T @ jacobian + np.diag((3., 9.)), jacobian.T @ residual)
            # Make the smallest screen-driven move that clears the window
            # without extending the established ground fallback envelope.
            fade = _limited_vec(frames, bad.astype(float), max(width, int(np.ceil(.35 * data['fps']))))
            direction_xy = translation / np.linalg.norm(translation).clip(1.e-8)
            correction = fade[:, None] * np.r_[direction_xy, 0.]
            correction[rapid] = 0.
            bound = min(float(np.linalg.norm(translation)), ROOT_HORIZONTAL_LIMIT)
            low, high = 0., bound
            for _ in range(20):
                middle = .5 * (low + high)
                path = relative + displacement + correction * middle
                if np.linalg.norm(path[:, :2], axis=1).max() <= ROOT_HORIZONTAL_LIMIT:
                    low = middle
                else:
                    high = middle
            adopted = None
            for length in np.linspace(0., low, 11)[1:]:
                candidate = displacement + correction * length
                actual = _screen(geometry, candidate, size)
                checks, _ = _window_excess(indices, points, previous_pixels, actual, size, data['fps'])
                if (all(increase <= .01 * size[1] - .02 for _, increase in checks)
                        and _root_jitter(current, indices, root + candidate, rapid) <= limit):
                    adopted, windows = candidate, checks
                    break
            if adopted is None:
                continue
            displacement = adopted
        total = np.linalg.norm((relative + displacement)[:, :2], axis=1).max()
        if total > ROOT_HORIZONTAL_LIMIT + 1.e-7:
            continue
        return displacement, rapid, dict(before_metres_per_frame=initial_root, limit_metres_per_frame=float(limit),
                                         max_total_horizontal_m=float(total),
                                         source_windows=[dict(first=int(frames[rows][0]), last=int(frames[rows][-1]),
                                                              median_increase_px=increase)
                                                         for rows, increase in windows])
    return None


def _limited_vec(frames, values, radius):
    result = np.empty_like(values)
    for run in motion.contiguous(frames):
        result[run] = motion.lowpass(values[run], radius)
    return result


def _root_keys(scene, rig, frames, displacement):
    from mathutils import Vector

    edits = []
    for frame, shift in zip(frames, displacement):
        scene.frame_set(int(frame))
        offset = Vector(shift)
        if rig.parent:
            parent = (rig.parent.matrix_world @ rig.matrix_parent_inverse).to_3x3()
            offset = parent.inverted_safe() @ offset
        edits.append((int(frame), rig.delta_location.copy() + offset, ()))
    return edits



def refine(context, cast, camera, rig, shot, actor, data, before, start, action, reference,
           actions, measure, rapid, limit, root_limit):
    """Return the first isolated candidate that passes the native geometry gates."""
    from . import previs_finish_ground as ground

    indices = np.flatnonzero(start['ground_editable'])
    maximum = .01 * data['height']
    if len(indices) < max(3, round(.25 * data['fps'])) or not np.isfinite(start['errors'][:, SOURCE_COLUMNS]).any():
        return action, start, None
    accepted_shake = ground._leg_shake(start, rapid)
    if not np.any(accepted_shake > limit):
        return action, start, None
    metrics = ground._metrics(start)
    if (metrics['lowest_gap_mm'] is None or metrics['lowest_gap_mm'] < -3.
            or (metrics['standing_foot_max_gap_mm'] is not None and metrics['standing_foot_max_gap_mm'] > 20.)):
        # This stage removes jitter from an established ground solution. The
        # earlier solver owns unresolved or unmeasured support.
        return action, start, None

    scene = context.scene
    use = actions.bind
    radius = max(1, int(np.ceil(.125 * data['fps'])))
    for width in (radius, radius * 2):
        use(action)
        keys = _smooth_rotations(scene, rig, start, indices, rapid, width)
        trial = actions.copy(action)
        keep = False
        try:
            use(trial)
            ground._insert(rig, keys, write_root=False)
            sample = measure()

            def addback(current, strength, margin, lock):
                for _ in range(3):
                    edits = _ground_addback(scene, rig, start, current, indices, strength, margin, lock)
                    if edits is None:
                        return None
                    if not edits:
                        break
                    ground._insert(rig, edits, write_root=False)
                    current = measure()
                return current

            unlocked = np.zeros(len(indices), bool)
            sample = addback(sample, 6. * width * width, .0004, unlocked)
            if sample is None:
                continue
            fitted = _fit_source_knees(scene, camera, start, sample, indices, data)
            if fitted is None:
                continue
            locked = np.any(fitted != 0., axis=(1, 2))
            if locked.any():
                ground._insert(rig, _apply_source_knees(scene, rig, sample, indices, fitted, width),
                               write_root=False)
                sample = addback(measure(), .75 * width * width, .00025, locked)
                if sample is None:
                    continue

            projection = _projection_deltas(start, sample)
            candidate_shake = ground._leg_shake(sample, rapid)
            if (np.any(candidate_shake > limit + 1.e-5) or np.max(projection) > maximum
                    or not np.allclose(start['joints'][indices, 0], sample['joints'][indices, 0], atol=1.e-6, rtol=0.)
                    or not ground._preserves_ground_samples(before, start, sample)):
                continue
            previous_positions = np.linalg.norm(np.diff(start['legs'][indices], axis=2), axis=-1)
            new_lengths = np.linalg.norm(np.diff(sample['legs'][indices], axis=2), axis=-1)
            length_delta = float(np.max(np.abs(previous_positions - new_lengths)))
            if length_delta > 1.e-5:
                continue
            root_review = None
            if (root_limit is not None and np.isfinite(root_limit) and root_limit > 0.
                    and not start['constructed'][indices].any()):
                correction = _limited_root_target(scene, camera, rig, data, before, sample, indices,
                                                  width, reference, root_limit)
                if correction is None:
                    continue
                displacement, root_rapid, root_review = correction
                if np.any(np.abs(displacement) > 1.e-7):
                    ground._insert(rig, _root_keys(scene, rig, sample['frames'][indices], displacement))
                    sample = measure()
                projection = _projection_deltas(start, sample)
                root_shake = _root_jitter(sample, indices, sample['joints'][indices, 0], root_rapid)
                if (root_shake > root_limit + 1.e-6 or np.max(projection) > maximum
                        or not ground._preserves_ground_samples(before, start, sample)):
                    continue
                root_review['after_metres_per_frame'] = root_shake
            if ground._contact_regression(context, cast, data, shot, start, action, trial, use).any():
                continue
            entry = camera, rig, shot, actor
            new_wrong = _hinge_failures(scene, entry, data['fps'])
            use(action)
            previous_wrong = _hinge_failures(scene, entry, data['fps'])
            if not new_wrong <= previous_wrong:
                continue
            use(trial)
            keep = True
            return trial, sample, dict(filter_window_seconds=2 * width / data['fps'],
                                       before_deg_per_frame=accepted_shake.tolist(),
                                       after_deg_per_frame=candidate_shake.tolist(),
                                       assembly_limit_deg_per_frame=limit.tolist(),
                                       max_source_error_increase_px=float(np.max(projection)),
                                       max_leg_length_change_mm=1000. * length_delta,
                                       root=root_review,
                                       source_locked_ranges=ground._runs(start['frames'][indices], locked))
        finally:
            if not keep:
                use(action)
                actions.remove(trial)
    return action, start, None


