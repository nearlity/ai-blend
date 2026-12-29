"""Register a generated camera to the final FK projection of one measured subject."""
import numpy as np


def _bound_shift(shift, already_correct, tolerance):
    """Keep every previously correct observation inside its tolerance disk."""
    if not len(already_correct):
        return shift
    # The disks all contain zero. Project onto the most violated disk and
    # decline the correction if the final subset has no verified solution.
    for _ in range(32):
        offsets = shift - already_correct
        distances = np.linalg.norm(offsets, axis=1)
        index = np.argmax(distances)
        if distances[index] <= tolerance:
            return shift
        shift = already_correct[index] + offsets[index] * ((tolerance - .03) / distances[index])
    return shift if np.all(np.linalg.norm(already_correct - shift, axis=1) <= tolerance) else None


def _checks(residual, shift, check, height, tolerance):
    values = residual[check]
    before = np.linalg.norm(values, axis=1)
    after = np.linalg.norm(values - shift, axis=1)
    return (np.median(after) <= .15 * height and np.mean(before - after) >= .003 * height
            and np.mean(after < before) >= .60 and (after > tolerance).sum() < (before > tolerance).sum())


def _stays_in_view(before, after, size):
    inside = (before > 0).all(axis=-1) & (before < size).all(axis=-1)
    return np.all((after[inside] > 0) & (after[inside] < size))


def register(scene, camera, rig, shot, actor, observed, first, size, fps, residual):
    """Shift only this newly created camera; retain its lens, motion and all rigs."""
    render = scene.render
    if (len(shot.get('actors', ())) != 1 or len(observed) < 12
            or str(camera.get('octap_previs_shot_id')) != str(shot['id'])
            or camera.data.type != 'PERSP' or camera.data.sensor_fit != 'HORIZONTAL'
            or abs(render.pixel_aspect_x - render.pixel_aspect_y) > 1.e-5
            or render.resolution_x * size[1] != render.resolution_y * size[0]
            or camera.get('octap_upper_body_support') or camera.get('octap_planted_pan')
            or rig.get('octap_custom_character') or 'octap_previs_head_center' not in rig
            or len(actor.get('source_person_ids', ())) != 1 or actor.get('quality', {}).get('framing')
            or any(actor.get(k) for k in ('schematic', 'support', 'hand_supports', 'dark_face_entry'))
            or any(shot.get(k) for k in ('near_seats', 'cabin_partition', 'pavement_support'))):
        return residual, None
    size = np.asarray(size)
    height = size[1]
    tolerance = max(3., .02 * height)
    frame = np.arange(len(residual))
    valid = np.isfinite(residual).all(axis=2)
    torso = [5, 6, 11, 12]
    fit = valid[:, torso] & (frame % 3 == 0)[:, None]
    ticks = np.flatnonzero(fit.any(1))
    check = valid & (frame % 3 == 1)[:, None]
    if (len(ticks) < max(3, round(.15 * fps)) or np.ptp(ticks) < .5 * (len(frame)-1)
            or check.any(1).sum() < 4 or check.sum() < 12):
        return residual, None
    # Each exposure contributes one vote even when one side is occluded.
    offsets = np.nanmedian(np.where(fit[ticks, :, None], residual[ticks][:, torso], np.nan), axis=1)
    shift = np.median(offsets, axis=0)
    magnitude = np.linalg.norm(shift)
    if not .014 * height <= magnitude <= .28 * height:
        return residual, None
    shift *= min(1., .105 * height / magnitude)
    preserved = residual[valid & (np.linalg.norm(residual, axis=2) <= tolerance)]
    shift = _bound_shift(shift, preserved, tolerance)
    if shift is None or not _checks(residual, shift, check, height, tolerance):
        return residual, None

    from mathutils import Vector
    from .agent_screen_pose import Projection
    # Read the visible character's actual head centre after every limb and
    # placement edit; an off-screen or previously correct face is protected.
    face = observed[:, :5]
    visible = ((face[:, :, 2] >= .65) & (face[:, :, :2] > 1).all(2)
               & (face[:, :, :2] < size-1).all(2))
    head_frames = np.flatnonzero(visible.sum(1) >= 2)
    if np.sum(head_frames % 3 == 1) < 3:
        return residual, None
    head = rig.pose.bones['head']
    local = head.bone.matrix_local.inverted() @ Vector(rig['octap_previs_head_center'])
    predicted = np.full((len(frame), 2), np.nan)
    for i in head_frames:
        scene.frame_set(first+int(i))
        if rig.hide_render or scene.camera != camera:
            continue
        projection = Projection(scene, camera)
        world = rig.matrix_world @ head.matrix @ local
        if -(projection.view @ world).z > projection.near:
            predicted[i] = projection.project(world)[0] * size
    measured = np.isfinite(predicted).all(1)
    verify = measured & (frame % 3 == 1)
    if verify.sum() < 3:
        return residual, None
    face_center = np.nanmedian(np.where(visible[measured, :, None], face[measured, :, :2], np.nan), axis=1)
    head_residual = np.full_like(predicted, np.nan)
    head_residual[measured] = predicted[measured] - face_center
    before = np.linalg.norm(head_residual, axis=1)
    locks = np.vstack((preserved, head_residual[before <= tolerance]))
    shift = _bound_shift(shift, locks, tolerance)
    if shift is None:
        return residual, None
    after = np.linalg.norm(head_residual[verify] - shift, axis=1)
    points = (observed[:, :, :2] + residual)[valid]
    if (np.median(before[verify] - after) < .002 * height or np.mean(after < before[verify]) < .65
            or not _checks(residual, shift, check, height, tolerance)
            or not _stays_in_view(points, points - shift, size)
            or not _stays_in_view(predicted[measured], predicted[measured] - shift, size)):
        return residual, None

    camera.data.shift_x += float(shift[0] / size[0])
    camera.data.shift_y -= float(shift[1] / size[0])
    camera['octap_source_framing_offset_px'] = shift.tolist()
    return residual - shift, shift.tolist()

