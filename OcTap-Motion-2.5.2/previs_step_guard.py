"""Check assembly corrections against source motion and reprojection evidence."""

from pathlib import Path

import numpy as np

from . import previs_assembly_motion as motion


def exposure_motion_reference(rotations, roots, indices, rapid, repeated):
    """Measure the unchanged motion as shown on the candidate's source clock."""
    from .previs_repeat_exposure import sampled_hold_rows

    take = sampled_hold_rows(indices, repeated)
    return motion.jitter(rotations[take], roots[take], indices, rapid)


def window_verdicts(indices, points, before, after, size, fps):
    """Compare identical visible source joints within each shot-relative second."""
    visible = ((points[..., 2] >= .65) & np.isfinite(points).all(axis=-1)
               & (points[..., :2] >= 0).all(axis=-1)
               & (points[..., :2] < size).all(axis=-1))
    shared = visible & np.isfinite(before).all(axis=-1) & np.isfinite(after).all(axis=-1)
    old = np.linalg.norm(before-points[..., :2], axis=-1)
    new = np.linalg.norm(after-points[..., :2], axis=-1)
    seconds = np.floor(indices / fps).astype(int)
    results = []
    for second in np.unique(seconds):
        rows = seconds == second
        mask = shared[rows]
        joints = int(mask.any(axis=0).sum())
        samples = int(mask.sum())
        first = float(np.median(old[rows][mask])) if samples else None
        last = float(np.median(new[rows][mask])) if samples else None
        state = 'insufficient'
        if joints >= 4:
            state = ('would_revert' if last-first > max(6, size[1]*.012) and last > 1.5*first
                     else 'allow')
        results.append(dict(second=int(second), first=int(indices[rows][0]), last=int(indices[rows][-1]),
                            joints=joints, samples=samples, before_px=first, after_px=last, state=state))
    return results


def rollback_weights(indices, fps, verdicts):
    """Return a smooth candidate-to-before transition inside each flagged run."""
    times = np.asarray(indices) / fps
    seconds = {row['second'] for row in verdicts if row['state'] == 'would_revert'}
    weight = np.zeros(len(times))
    for first in sorted(seconds):
        if first-1 in seconds:
            continue
        end = first+1
        while end in seconds:
            end += 1
        selected = (times >= first) & (times < end)
        ramp = np.minimum(times[selected]-first, end-times[selected]) / .2
        ramp = np.clip(ramp, 0, 1)
        weight[selected] = ramp*ramp*(3-2*ramp)
    return weight


def _project(world, cameras, intrinsics):
    camera = np.einsum('tji,tpj->tpi', cameras[:, :3, :3],
                       world-cameras[:, None, :3, 3])
    depth = -camera[..., 2]
    divisor = np.where(depth > .001, depth, np.nan)
    return np.stack((intrinsics[:, 0, 2, None]+intrinsics[:, 0, 0, None]*camera[..., 0]/divisor,
                     intrinsics[:, 1, 2, None]-intrinsics[:, 1, 1, None]*camera[..., 1]/divisor), axis=-1)


class AssemblyTrace:
    """Keep a source baseline and the latest accepted samples of a generated take."""

    def __init__(self, path, data):
        self.target = Path(path).with_name('assembly-trace.json')
        self.size = (data['width'], data['height'])
        self.fps = data['fps']
        self.actors = {}
        self._previous = {}
        self._evidence = {}
        self._motion = {}
        self._baseline = {}
        self._before_sole = {}
        self._native = {}
        self._coupled = {}

    @staticmethod
    def _key(rig, shot):
        return str(shot['id']), int(rig['octap_previs_actor_segment'])

    def _observations(self, key, shot, actor):
        from .previs_source_joints import observations

        if key not in self._evidence:
            self._evidence[key] = observations(shot, actor, self.size, self.fps)
        return self._evidence[key]

    def _rapid(self, key, shot, actor, indices):
        evidence = self._observations(key, shot, actor)
        points = np.full((len(indices), 17, 3), np.nan)
        valid = (indices >= 0) & (indices < len(evidence))
        points[valid] = evidence[indices[valid]]
        return motion.source_rapid(indices, points, self.size, self.fps)

    def leg_limits(self, cast):
        from .base_bodies import NAMES

        columns = [NAMES.index(f'{side}_{part}') for side in ('left', 'right')
                   for part in ('thigh', 'shin', 'foot')]
        return {(str(shot['id']), str(actor['id'])): self._before_sole.get(key, self._baseline[key])[0][columns] * 1.5 + .1
                for _, rig, shot, actor in cast if (key := self._key(rig, shot)) in self._baseline}

    def root_limits(self, cast):
        return {(str(shot['id']), str(actor['id'])): self._before_sole.get(key, self._baseline[key])[1] * 1.5 + .001
                for _, rig, shot, actor in cast if (key := self._key(rig, shot)) in self._baseline}

    def _projection_guard(self, indices, points, before, project, *, diagnostics=None, frame_offset=0):
        visible = ((points[..., 2] >= .65) & np.isfinite(points).all(-1)
                   & (points[..., :2] >= 0).all(-1) & (points[..., :2] < self.size).all(-1)
                   & np.isfinite(before).all(-1))
        previous = np.linalg.norm(before - points[..., :2], axis=-1)
        seconds = (indices / self.fps).astype(int)
        intervals = [(seconds == second) for second in np.unique(seconds)]
        checked = [(rows, visible[rows], np.median(previous[rows][visible[rows]]))
                   for rows in intervals if visible[rows].any(axis=0).sum() >= 4]

        def passes(rotations, roots):
            if not checked:
                return True
            current = np.linalg.norm(project(rotations, roots) - points[..., :2], axis=-1)
            approved = True
            for rows, seen, value in checked:
                distances = current[rows][seen]
                difference = float(np.median(distances) - value) if np.isfinite(distances).all() else None
                allowed = difference is not None and difference <= .01 * self.size[1]
                approved &= allowed
                if diagnostics is not None:
                    frames = indices[rows] + frame_offset
                    diagnostics.append(dict(first=int(frames[0]), last=int(frames[-1]),
                                            samples=int(seen.sum()), baseline_px=round(float(value), 5),
                                            change_px=None if difference is None else round(difference, 5),
                                            allowed=allowed))
            return approved

        return passes

    @staticmethod
    def _motion_record(baseline, raw, final, state, rejected, root_rejected, rapid):
        from .base_bodies import NAMES
        limit = baseline[0] * 1.5 + .1
        return dict(state=state,
                    degrees_per_frame={name: dict(baseline=round(float(base), 5),
                                                 before_guard=round(float(candidate), 5),
                                                 accepted=round(float(value), 5),
                                                 limit=round(float(cap), 5),
                                                 rapid_exposures=int(exempt))
                                       for name, base, candidate, value, cap, exempt in
                                       zip(NAMES, baseline[0], raw[0], final[0], limit, rapid.sum(0))},
                    root_metres_per_frame=dict(baseline=round(baseline[1], 6),
                                               before_guard=round(raw[1], 6),
                                               accepted=round(final[1], 6),
                                               limit=round(baseline[1] * 1.5 + .001, 6)),
                    reverted_parts=[NAMES[index] for index in rejected],
                    reverted_root=bool(root_rejected))

    def _record(self, rig, shot, actor, stage, indices, xy, roots, pelvis, up, same_rig_before=None,
                motion_record=None):
        key = self._key(rig, shot)
        from .previs_pose_constraints import CHAINS
        columns = [index for ids, _ in CHAINS for index in ids]
        points = self._observations(key, shot, actor)[:, columns]
        # Some generated actors intentionally extend beyond their observed cut.
        live = (indices >= 0) & (indices < len(points))
        indices, xy, roots, pelvis, up = (value[live] for value in (indices, xy, roots, pelvis, up))
        row = self.actors.setdefault(key, dict(shot=key[0], segment=key[1], actor=actor['id'],
                                             source_person_ids=actor.get('source_person_ids', []), steps=[]))
        prev_i, prev_xy = self._previous.get(key, (indices, xy))
        common, a, b = np.intersect1d(prev_i, indices, assume_unique=True, return_indices=True)
        def verdicts(samples, prior, current):
            windows = window_verdicts(samples, points[samples], prior, current, self.size, self.fps)
            for window in windows:
                window['first'] += shot['first']+1
                window['last'] += shot['first']+1
            return windows

        recorded = dict(stage=stage, first_source_frame=int(shot['first'])+1,
                        indices=indices.tolist(), pelvis_xyz=_serial(roots),
                        pelvis_px=_serial(pelvis), pelvis_world_up=_serial(up))
        if same_rig_before is not None:
            # Changing proportions is a separate source-fidelity observation.
            # Only the pose comparison is eligible to roll back an operation
            # on this rig. Both measurements keep the original thresholds.
            recorded['windows_across_proportions'] = verdicts(common, prev_xy[a], xy[b])
            recorded['windows'] = verdicts(indices, same_rig_before[live], xy)
            recorded['comparison'] = 'same_target_rig'
        else:
            recorded['windows'] = verdicts(common, prev_xy[a], xy[b])
        if motion_record is not None:
            recorded['motion'] = motion_record
        if stage == 'final':
            from .previs_temporal_review import reversals
            evidence = points[indices].copy()
            evidence[evidence[..., 2] < .65] = np.nan
            evidence[(evidence[..., :2] < 0).any(-1) | (evidence[..., :2] >= self.size).any(-1)] = np.nan
            scores = reversals(evidence[..., :2], xy-evidence[..., :2], self.fps, indices)
            threshold = max(1.5, .005*self.size[1])
            peaks = np.nan_to_num(scores).max(axis=1)
            flagged = indices[peaks > threshold]
            groups = np.split(flagged, np.flatnonzero(np.diff(flagged) != 1)+1)
            peak_by_index = dict(zip(indices, peaks))
            dominant = dict(zip(indices, np.nan_to_num(scores).argmax(axis=1)))
            recorded['reversal_measured'] = int(np.isfinite(scores).sum())
            recorded['unsupported_reversals'] = [dict(first=int(group[0]+shot['first']+1),
                                                       last=int(group[-1]+shot['first']+1),
                                                       peak_px=round(float(max(peak_by_index[i] for i in group)), 4),
                                                       source_joints=sorted({columns[dominant[i]] for i in group}))
                                                 for group in groups if len(group)]
        row['steps'].append(recorded)
        self._previous[key] = indices, xy

    def arrays(self, rig, shot, actor, stage, indices, rotations, roots, cameras, intrinsics, *,
               source=False, mount=None, before_rotations=None, basis=None, origin_shift=0.):
        from . import base_bodies
        from .previs_deck_contact import _positions
        from .previs_pose_constraints import CHAINS
        from .people_contact_groups import construction_mask

        names = base_bodies.NAMES
        ids = [names.index(name) for _, group in CHAINS for name in group]
        if source:
            rest = base_bodies.data()['joints'][int(actor['kind'] != 'BASE_1')]
        else:
            rest = np.asarray([rig.data.bones[name].head_local[:] for name in names])
        views = cameras[indices].copy()
        if mount is not None:
            lift, pitch = np.asarray(mount)[indices].T
            views[:, 2, 3] += lift
            angle = np.broadcast_to(np.eye(3), views[:, :3, :3].shape).copy()
            angle[:, 1, 1] = angle[:, 2, 2] = np.cos(pitch)
            angle[:, 1, 2], angle[:, 2, 1] = -np.sin(pitch), np.sin(pitch)
            views[:, :3, :3] = views[:, :3, :3] @ angle
        target_rest = rest @ base_bodies.MODEL_TO_BODY

        def project(samples, locations):
            positions = _positions(samples, locations, target_rest)
            return _project(positions[:, [0, *ids]], views, intrinsics[indices])

        key = self._key(rig, shot)
        rapid = self._rapid(key, shot, actor, indices)
        if key not in self._baseline:
            self._baseline[key] = motion.jitter(rotations, roots, indices, rapid)
        baseline = self._baseline[key]
        before_xy = None
        raw = final = baseline
        state, dropped, dropped_root = 'source_baseline', [], False
        owned = construction_mask(shot,actor,indices)
        candidate_rotations = rotations[owned].copy()
        candidate_roots = roots[owned].copy()
        if key in self._motion and not owned.all():
            prior_indices, prior_rotations, prior_roots = self._motion[key]
            common, current, previous = np.intersect1d(indices, prior_indices, assume_unique=True, return_indices=True)
            if len(common):
                old = rotations.copy()
                old_root = roots.copy()
                old[current] = prior_rotations[previous] if before_rotations is None else before_rotations[current]
                old_root[current] = prior_roots[previous]
                if basis is not None:
                    old[current] = basis[:3, :3] @ old[current]
                    old_root[current] = old_root[current] @ basis[:3, :3].T + basis[:3, 3]
                old_root[current, 2] -= origin_shift
                columns = [index for chain, _ in CHAINS for index in chain]
                evidence = self._observations(key, shot, actor)
                points = np.full((len(indices), len(columns), 3), np.nan)
                valid = (indices >= 0) & (indices < len(evidence))
                points[valid & ~owned] = evidence[indices[valid & ~owned]][:, columns]
                before_xy = project(old, old_root)[:, 1:]
                if np.array_equal(old, rotations) and np.array_equal(old_root, roots):
                    raw = final = motion.jitter(rotations, roots, indices, rapid)
                    state = 'unchanged'
                else:
                    check = self._projection_guard(indices, points, before_xy,
                                                   lambda r, t: project(r, t)[:, 1:])
                    rotations, roots, raw, final, state, dropped, dropped_root = motion.constrain(
                        old, rotations, old_root, roots, indices, rapid, baseline, self.fps, check)
            else:
                raw = final = motion.jitter(rotations, roots, indices, rapid)
                state = 'no_shared_exposures'
        if owned.any():
            rotations = rotations.copy()
            roots = roots.copy()
            rotations[owned] = candidate_rotations
            roots[owned] = candidate_roots
            final = motion.jitter(rotations, roots, indices, rapid)
            if owned.all():
                state = 'contact_construction_owned'
        self._motion[key] = (indices.copy(), rotations.copy(), roots.copy())
        screen = project(rotations, roots)
        self._record(rig, shot, actor, stage, indices, screen[:, 1:], roots, screen[:, 0],
                     rotations[:, 0] @ base_bodies.MODEL_TO_BODY.T[:, 2],
                     before_xy if before_rotations is not None else None,
                     self._motion_record(baseline, raw, final, state, dropped, dropped_root, rapid))
        return rotations, roots

    @staticmethod
    def _snapshot(obj):
        ad = obj.animation_data
        action = ad.action if ad else None
        slot = list(action.slots).index(ad.action_slot) if action and ad.action_slot else None
        props = {}
        if hasattr(obj, 'matrix_world'):
            props = {key: getattr(obj, key).copy() for key in (
                'location', 'delta_location', 'rotation_euler', 'rotation_quaternion',
                'delta_rotation_euler', 'delta_rotation_quaternion')}
        backup = action.copy() if action else None
        if backup is not None:
            backup.use_fake_user = False
        return obj, backup, slot, props

    @staticmethod
    def _dispose(snapshot, restore):
        import bpy
        obj, action, slot, props = snapshot
        if restore:
            if obj.animation_data is not None:
                obj.animation_data.action = action
                if slot is not None:
                    obj.animation_data.action_slot = action.slots[slot]
            for key, value in props.items():
                setattr(obj, key, value)
        if action is not None and not action.users:
            action.use_fake_user = False
            bpy.data.actions.remove(action)

    def baked(self, scene, cast, stage, *, checkpoint=False, enforce=False, coupled=False,
              source_clock=False, hard_constraints=False):
        """Measure a native stage and return the names of any restored rigs.

        A cut checkpoint also captures cameras and set pieces for a later coupled rollback.
        """
        from .base_bodies import MODEL_TO_BODY, NAMES
        from .previs_pose_constraints import CHAINS
        from .people_contact_groups import construction_mask
        from bpy_extras.object_utils import world_to_camera_view

        actors_by_cut = {}
        restored = set()
        for cam, rig, shot, actor in cast:
            if (self._key(rig, shot) in self.actors and rig.animation_data
                    and rig.animation_data.action and all(name in rig.pose.bones for name in NAMES)):
                actors_by_cut.setdefault(str(shot['id']), []).append((cam, rig, shot, actor))
        saved = scene.frame_current, scene.frame_subframe
        names = [name for _, group in CHAINS for name in group]
        columns = [joint for ids, _ in CHAINS for joint in ids]
        scale = np.asarray(self.size)
        try:
            for rows in actors_by_cut.values():
                shot = rows[0][2]
                holds = shot.get('repeated_exposures', ()) if source_clock else ()
                captures = [[] for _ in rows]
                mats = [[bone.matrix_local.to_quaternion().inverted().to_matrix()
                         for bone in (rig.data.bones[name] for name in NAMES)] for _, rig, _, _ in rows]
                for frame in range(shot['first']+1, shot['end']+1):
                    scene.frame_set(frame)
                    for (_, rig, _, _), capture, basis in zip(rows, captures, mats):
                        if rig.hide_render or scene.camera is None:
                            continue
                        camera = scene.camera
                        pelvis = rig.pose.bones['hips']
                        world = rig.matrix_world
                        root = world @ pelvis.head
                        bones = [rig.pose.bones[name] for name in names]
                        projected = [world_to_camera_view(scene, camera, world @ bone.head) for bone in bones]
                        pixels = [(p.x, 1-p.y) if p.z > .001 else (np.nan, np.nan) for p in projected]
                        p = world_to_camera_view(scene, camera, root)
                        rotations = np.asarray([(world @ rig.pose.bones[name].matrix).to_quaternion().to_matrix() @ inv
                                                for name, inv in zip(NAMES, basis)]) @ MODEL_TO_BODY
                        capture.append((frame-shot['first']-1, np.asarray(pixels)*scale, tuple(root),
                                        np.asarray((p.x, 1-p.y))*scale,
                                        tuple((world.to_3x3() @ pelvis.matrix.to_3x3()).col[1].normalized()),
                                        rotations))
                results = []
                for (_, rig, _, actor), capture in zip(rows, captures):
                    key = self._key(rig, shot)
                    backup = self._native.pop(key, None)
                    if not capture:
                        if backup is not None:
                            self._dispose(backup[1], False)
                        continue
                    arrays = tuple(np.asarray(value) for value in zip(*capture))
                    indices, xy, roots, _, _, rotations = arrays
                    rapid = self._rapid(key, shot, actor, indices)
                    baseline = self._baseline[key]
                    raw = motion.jitter(rotations, roots, indices, rapid)
                    if stage == 'before_sole_guard':
                        self._before_sole[key] = raw
                    prior = raw
                    over = np.zeros(len(NAMES), bool)
                    root_rejected = reject = False
                    projection = []
                    projection_rejected = presence_mismatch = False
                    if backup is not None and enforce:
                        previous = backup[0]
                        if np.array_equal(indices, previous[0]):
                            points = self._observations(key, shot, actor)[indices][:, columns].copy()
                            points[construction_mask(shot,actor,indices)] = np.nan
                            check = self._projection_guard(indices, points, previous[1], lambda *_: xy,
                                                           diagnostics=projection, frame_offset=shot['first']+1)
                            prior = motion.jitter(previous[-1], previous[2], indices, rapid)
                            compared = prior
                            if holds:
                                compared = exposure_motion_reference(previous[-1], previous[2], indices, rapid, holds)
                            over = raw[0] > np.maximum(baseline[0]*1.5+.1, compared[0]) + 1.e-5
                            root_rejected = raw[1] > max(baseline[1]*1.5+.001, compared[1]) + 1.e-6
                            projection_rejected = not check(rotations, roots)
                            reject = bool(over.any() or root_rejected or projection_rejected)
                        else:
                            reject = presence_mismatch = True
                            old_rapid = self._rapid(key, shot, actor, previous[0])
                            prior = motion.jitter(previous[-1], previous[2], previous[0], old_rapid)
                    verdict = dict(projection_windows=projection, projection_rejected=projection_rejected,
                                   presence_mismatch=presence_mismatch) if backup is not None and enforce else {}
                    if hard_constraints and verdict:
                        verdict['soft_guard_would_restore'] = reject
                        reject = False
                    if holds and verdict:
                        verdict['source_clock_reference'] = True
                    results.append((rig, actor, key, arrays, backup, baseline, raw, prior,
                                    rapid, over, root_rejected, verdict, reject))
                cut = str(shot['id'])
                reject_cut = coupled and any(row[-1] for row in results)
                for snapshot in self._coupled.pop(cut, ()):
                    self._dispose(snapshot, reject_cut)
                for rig, actor, key, arrays, backup, baseline, raw, prior, rapid, over, root_rejected, verdict, reject in results:
                    restore = bool(backup and (reject or reject_cut))
                    if backup is not None:
                        self._dispose(backup[1], restore)
                    final = prior if restore else raw
                    state = 'reverted_shot' if reject_cut else ('reverted_action' if restore else 'measured')
                    report = self._motion_record(baseline, raw, final, state, np.flatnonzero(over),
                                                 root_rejected, rapid)
                    report.update(verdict)
                    if restore:
                        arrays = backup[0]
                        restored.add(rig.name)
                    self._record(rig, shot, actor, stage, *arrays[:-1], motion_record=report)
                    if checkpoint:
                        self._native[key] = (arrays, self._snapshot(rig))
                if checkpoint == 'cut':
                    rigs = {row[1] for row in rows}
                    objects = {obj for obj in scene.objects if obj not in rigs and any(
                        str(obj.get(key, '')) == cut for key in ('octap_previs_shot_id', 'octap_blockout_shot'))}
                    camera_data = {obj.data for obj in objects if obj.type == 'CAMERA'}
                    self._coupled[cut] = [self._snapshot(obj) for obj in objects | camera_data]
        finally:
            scene.frame_set(saved[0], subframe=saved[1])
        return restored

    def write(self, *, complete=True):
        from .storage import atomic_json
        path = self.target if complete else self.target.with_name('assembly-trace.partial.json')
        atomic_json(path, dict(schema=3, policy='source_motion_guard', complete=complete, size=self.size, fps=self.fps,
                              actors=list(self.actors.values())))

    def adaptation_review(self):
        result = {}
        for actor in self.actors.values():
            for step in actor['steps']:
                if step['stage'] != 'adapt_motion' or step.get('comparison') != 'same_target_rig':
                    continue
                windows = [window for window in step['windows'] if window['state'] == 'would_revert']
                if windows:
                    result.setdefault(actor['shot'], []).append(dict(
                        actor=actor['actor'], segment=actor['segment'], state='observe_only', windows=windows))
        return result


def _serial(values):
    return np.where(np.isfinite(values), values.round(5), None).tolist()
