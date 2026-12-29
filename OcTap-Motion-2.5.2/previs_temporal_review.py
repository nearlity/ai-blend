"""Measure screen-space reversals against the same performer's source exposures."""
import numpy as np


def reversals(source, residual, fps, frames=None, *, opposition=-.35):
    """Return unsupported excursion in pixels at the centre exposure of each triplet.

    A camera pan, steady travel and a faithfully reproduced fast reversal have
    zero excursion. Missing centres are never interpolated for this measurement.
    """
    supported = np.isfinite(residual).all(axis=2) & np.isfinite(source).all(axis=2)
    projected = source + residual
    scores = np.full(supported.shape, np.nan)
    # The native pose estimator operates at up to 30 Hz. Match its cadence on
    # faster sources without joining a dropout or a cut to an unrelated pose.
    gap = max(1, int(np.ceil(fps / 30.)))
    ticks = np.arange(len(source)) if frames is None else np.asarray(frames)
    for joint in range(supported.shape[1]):
        ix = np.flatnonzero(supported[:, joint])
        if len(ix) < 3:
            continue
        left, mid, right = ix[:-2], ix[1:-1], ix[2:]
        keep = ((ticks[mid]-ticks[left] <= gap) & (ticks[right]-ticks[mid] <= gap))
        left, mid, right = left[keep], mid[keep], right[keep]
        if not len(mid):
            continue
        blend = ((ticks[mid]-ticks[left])/(ticks[right]-ticks[left]))[:, None]
        actual = projected[:, joint]
        a = actual[mid] - actual[left]
        b = actual[right] - actual[mid]
        product = np.linalg.norm(a, axis=1)*np.linalg.norm(b, axis=1)
        opposing = (a*b).sum(1) < opposition*product
        turn = actual[mid] - ((1-blend)*actual[left] + blend*actual[right])
        length = np.linalg.norm(turn, axis=1)
        measured = source[:, joint]
        expected = measured[mid] - ((1-blend)*measured[left] + blend*measured[right])
        agreement = (turn*expected).sum(1) / np.maximum(length, 1e-8)
        # An incorrect reversal in the opposite direction is still limited to
        # its actual size on screen, independent of how fast the source moved.
        scores[mid, joint] = opposing*np.maximum(0., length - np.maximum(0., agreement))
    return scores


def motion_summary(scores, first, height):
    threshold = max(1.5, .005*height)
    exceed = np.where(scores > threshold, scores, 0.)
    peaks = exceed.max(axis=1)
    frames = np.flatnonzero(peaks)
    worst = sorted(frames, key=lambda i: -peaks[i])[:8]
    return dict(measured_triplets=int(np.isfinite(scores).sum()),
                threshold_px=round(float(threshold), 3),
                flagged_frames=len(frames), peak_px=round(float(peaks.max(initial=0.)), 3),
                examples=[dict(frame=int(first+i), joint=int(np.argmax(exceed[i])),
                               excursion_px=round(float(peaks[i]), 3)) for i in worst])


def introduces_arm_reversal(source, previous, proposed, tolerance):
    """Reject a new above-budget arm turn without a turn in either witness."""
    arm_source = source[:, 5:11]
    before = arm_source + previous[:, 5:11]
    candidate = arm_source + proposed[:, 5:11]

    def opposing(points):
        steps = np.diff(points, axis=0)
        return (steps[:-1] * steps[1:]).sum(axis=-1)

    amplitude = np.linalg.norm(candidate[1:-1] - .5*(candidate[:-2]+candidate[2:]), axis=2)
    return bool(np.any((opposing(arm_source) >= 0.) & (opposing(before) >= 0.)
                       & (opposing(candidate) < 0.) & (amplitude > tolerance)))


def refine_source_reversals(scene, camera, rig, shot, actor, evidence, first, size, fps, current):
    """Correct a measured short excursion even below the static pose tolerance.

    Fit a rigid segment to the neighbouring source-relative trajectory. A copied
    action survives only when all measured joints and both neighbouring triplets
    preserve their accuracy, velocity and visibility. Never infer missing points.
    """
    from .previs_pose_constraints import (_measure, _restore, _save_curve_samples,
                                         _velocity_error, _world_points, _turn)
    from .agent_screen_pose import Projection
    from . import previs_paired_heads
    pair = shot.get('paired_head_framing')
    if (actor.get('schematic') or actor.get('hand_supports') or actor.get('support')
            or rig.get('octap_custom_character') or fps > 30
            or any(shot.get(k) for k in ('near_seats', 'cabin_partition'))
            or (pair and actor['id'] in previs_paired_heads.members(pair, shot['actors']))):
        return current, []
    limit = max(1.5, .005*size[1])
    allowance = max(.25, .001*size[1])
    accepted = []
    from .previs_characters import stable_shoulders
    fixed_shoulders = stable_shoulders(rig)
    for joint, parent, child in ((5,'left_shoulder','left_upper_arm'),
            (6,'right_shoulder','right_upper_arm'), (7,'left_upper_arm','left_forearm'),
            (8,'right_upper_arm','right_forearm'), (9,'left_forearm','left_hand'),
            (10,'right_forearm','right_hand')):
        if fixed_shoulders and parent.endswith('_shoulder'):
            continue
        bone, tip = rig.pose.bones.get(parent), rig.pose.bones.get(child)
        if bone is None or tip is None or bone.constraints or tip.constraints:
            continue
        if bone.rotation_mode != 'QUATERNION' or tip.rotation_mode != 'QUATERNION':
            continue
        shoulder = joint in (5,6) and not shot.get('crowd_face_evidence')
        elbow = rig.pose.bones.get(parent.replace('_shoulder','_forearm')) if shoulder else None
        if elbow and (elbow.constraints or elbow.rotation_mode != 'QUATERNION'):
            elbow = None
        opposition = 0. if shoulder else -.35
        source = evidence[:,joint:joint+1,:2]
        scores = reversals(source, current[:,joint:joint+1], fps, opposition=opposition)
        for i in np.flatnonzero(scores[:,0] > limit):
            if i < 2 or i >= len(evidence)-2 or not np.isfinite(current[i-1:i+2,joint]).all():
                continue
            target = evidence[i,joint,:2] + (current[i-1,joint]+current[i+1,joint])/2
            goals = [target]
            if shoulder:
                trajectory = source[i-1:i+2,0] + current[i-1:i+2,joint]
                midpoint = (trajectory[0]+trajectory[2])/2
                centre = trajectory[1]
                for axis in np.argsort(-np.abs(midpoint-centre)):
                    single_axis = centre.copy()
                    single_axis[axis] = .5*(midpoint[axis]+centre[axis])
                    goals.append(single_axis)
            for goal in goals:
                scene.frame_set(first+int(i))
                turn = _turn(Projection(scene,camera), *_world_points(rig,[bone,tip]), goal, size, 1.)
                if turn.angle > .5:
                    continue
                edits = {}
                corrections = [(bone,turn),(tip,turn.inverted())]
                if elbow is not None:
                    # Carry the elbow direction through the shoulder shift
                    # and counter-rotate the forearm to protect wrist travel.
                    collar, shoulder_point, elbow_point = _world_points(rig,[bone,tip,elbow])
                    moved = collar+turn@(shoulder_point-collar)
                    upper = (elbow_point-shoulder_point).rotation_difference(elbow_point-moved)
                    corrections = [(bone,turn),(tip,turn.inverted()@upper),(elbow,upper.inverted())]
                for part, delta in corrections:
                    basis = (rig.matrix_world@part.matrix).to_quaternion()
                    old = part.rotation_quaternion.copy()
                    new = old @ (basis.inverted()@delta@basis)
                    if new.dot(old) < 0:new.negate()
                    edits[part.name] = {first+int(i):(tuple(old),tuple(new))}
                old, candidate, slot = _save_curve_samples(rig,edits)
                keep = False
                try:
                    witness = evidence[i-2:i+3]
                    new, _, _ = _measure(scene,camera,rig,witness,first+int(i)-2,size,solve=False)
                    previous = current[i-2:i+3]
                    measured = np.isfinite(previous).all(2)
                    error, baseline = np.linalg.norm(new,axis=2), np.linalg.norm(previous,axis=2)
                    before = reversals(witness[:,:,:2],previous,fps)
                    after = reversals(witness[:,:,:2],new,fps)
                    if shoulder:
                        local = witness[:,joint:joint+1,:2]
                        before[:,joint:joint+1] = reversals(local,previous[:,joint:joint+1],fps,opposition=0.)
                        after[:,joint:joint+1] = reversals(local,new[:,joint:joint+1],fps,opposition=0.)
                    keep = (np.array_equal(measured,np.isfinite(error))
                            and np.all(error[measured] <= baseline[measured]+allowance)
                            and np.nan_to_num(after-before).max() <= .8*allowance
                            and np.nansum(np.maximum(before-limit,0))-np.nansum(np.maximum(after-limit,0)) > .2
                            and not np.any(_velocity_error(new) > _velocity_error(previous)+allowance))
                    if keep:
                        current = current.copy();current[i-2:i+3] = new
                        candidate.name = rig.name+' · 原片往返校准'
                        accepted.append(dict(frame=first+int(i), joint=joint))
                        break
                finally:
                    if not keep:_restore(rig,old,candidate,slot)
    return current, accepted


def refine_arms(scene, camera, rig, shot, actor, evidence, first, size, fps, current):
    """Remove brief FK reversals on a new generated action after verifying its projection."""
    from .previs_pose_constraints import _measure, _restore, _save_curve_samples, _velocity_error
    from . import previs_paired_heads

    source = evidence[:, :, :2]
    scores = reversals(source, current, fps)
    limit = max(1.5, .005*size[1])
    measured = np.isfinite(current).all(axis=2)
    old_error = np.linalg.norm(current, axis=2)
    tolerance = max(3., .02*size[1])
    report = motion_summary(scores, first, size[1])
    pair = shot.get('paired_head_framing')
    if (not report['flagged_frames'] or actor.get('schematic') or actor.get('hand_supports')
            or actor.get('support') or rig.get('octap_custom_character')
            or any(shot.get(k) for k in ('near_seats', 'cabin_partition'))
            or (pair and actor['id'] in previs_paired_heads.members(pair, shot['actors']))):
        return current, report

    edits = {}
    joints = ((7,'left_upper_arm'), (8,'right_upper_arm'), (9,'left_forearm'), (10,'right_forearm'))
    from .previs_characters import stable_shoulders
    if not shot.get('crowd_face_evidence') and not stable_shoulders(rig):
        joints = ((5,'left_shoulder'), (6,'right_shoulder')) + joints
    for joint, name in joints:
        bone = rig.pose.bones.get(name)
        if bone is None or bone.rotation_mode != 'QUATERNION' or bone.constraints:
            continue
        frames = np.flatnonzero(scores[:, joint] > limit)
        # Fix only a single measured exposure between two physical neighbours.
        frames = [i for i in frames if measured[i-1:i+2, joint].all()]
        if not frames:
            continue
        poses = {}
        for i in sorted({f+d for f in frames for d in (-1,0,1)}):
            scene.frame_set(first+int(i))
            poses[i] = bone.rotation_quaternion.normalized()
        for i in frames:
            orig = poses[i]
            middle = poses[i-1].slerp(poses[i+1], .5)
            if middle.dot(orig) < 0:
                middle.negate()
            angle = orig.rotation_difference(middle).angle
            if .012 < angle < 1.7:
                candidate = orig.slerp(middle, min(.58, .16/angle))
                edits.setdefault(name, {})[first+int(i)] = (tuple(orig), tuple(candidate))
    for _ in range(2):
        if not edits:
            break
        old, candidate, slot = _save_curve_samples(rig, edits)
        keep = False
        try:
            new, _, _ = _measure(scene, camera, rig, evidence, first, size, solve=False)
            next_scores = reversals(source, new, fps)
            new_error = np.linalg.norm(new, axis=2)
            bad_frames = (np.any(measured != np.isfinite(new_error), axis=1)
                          | np.any((new_error > old_error+.75) | ((old_error <= tolerance) & (new_error > tolerance)), axis=1))
            new_peaks = np.nan_to_num(next_scores)
            old_peaks = np.nan_to_num(scores)
            speed_bad = np.any(_velocity_error(new) > _velocity_error(current) + .25*limit, axis=1)
            bad_frames[:-1] |= speed_bad
            bad_frames[1:] |= speed_bad
            # A moved centre also participates in its neighbours' triplets.
            increased = np.any(new_peaks > old_peaks + .25*limit, axis=1)
            radius = max(1, int(np.ceil(fps/30.)))
            for delta in range(-radius, radius+1):
                dest = np.flatnonzero(increased) + delta
                bad_frames[dest[(dest >= 0) & (dest < len(bad_frames))]] = True
            good = ~bad_frames & (np.maximum(old_peaks-limit, 0).sum(1)
                                  > np.maximum(new_peaks-limit, 0).sum(1) + .2)
            touched = {f for rows in edits.values() for f in rows}
            if all(good[f-first] for f in touched) and not bad_frames.any():
                keep = True
                old.use_fake_user = True
                candidate.name = rig.name+' · 原片动作稳定'
                result = motion_summary(next_scores, first, size[1])
                result.update(corrected_frames=len(touched), before_peak_px=report['peak_px'],
                              before_flagged_frames=report['flagged_frames'])
                return new, result
            kept = {n: {f: v for f, v in rows.items() if good[f-first]} for n, rows in edits.items()}
            if all(len(kept[n]) == len(rows) for n, rows in edits.items()):
                break
            edits = {n: rows for n, rows in kept.items() if rows}
        finally:
            if not keep:
                _restore(rig, old, candidate, slot)
    return current, report
