"""Publish editable controller curves on a copy of a solved Action."""
import json
from time import perf_counter

import numpy as np

from . import motion_curve_fit as fit


def enabled(scene):
    return bool(scene.get('octap_editable_motion', getattr(getattr(scene, 'octap_motion', None),
                                                          'editable_motion', True)))


def limits(name, members, unit):
    """Initial local error budgets. Final validation always measures the evaluated pose."""
    lower = name.lower().split(':')[-1]
    trunk = lower in {'root', 'motion_root', 'hips', 'torso'} or any(s in lower for s in ('chest','spine'))
    leg = any(s in lower for s in ('foot', 'thigh', 'shin', 'calf', 'leg', 'ankle', 'toe'))
    q = .00055 if trunk else .001 if leg else .0028
    budget = dict(location=(.0015 if leg or trunk else .0025)/unit,
                  rotation_quaternion=q, rotation_euler=2*q, scale=.00002)
    return np.asarray([budget[spec[3]] for _, spec in members])


def dependencies(rig, names, groups):
    """Follow the failed FK branch, including its parents, or the corresponding IK controls."""
    from .previs_keyframe_reduce import _limb
    controls = {b.name:b.path_from_id() for b in rig.pose.bones if b.path_from_id() in groups}
    result = []
    for name in names:
        bone = rig.pose.bones[name]
        branch = set()
        while bone:
            if bone.name in controls:
                branch.add(controls[bone.name])
            bone = bone.parent
        if rig.get('octap_rigify_native') or name.startswith('DEF-'):
            chain = _limb(name)
            branch.update(path for n,path in controls.items()
                          if (chain and _limb(n)==chain) or n in {'root','torso','hips','chest'})
        result.append(branch)
    return result


def recover(rig, names, checks, bad, dependencies, originals, restored, log, attempt):
    """Only restore the original bracketing keys where evaluated geometry failed."""
    if attempt >= 4:
        return
    for column in np.flatnonzero(bad.any(axis=0)):
        failed = checks[bad[:,column]]
        for group in dependencies[column]:
            ticks = originals[group]
            at = np.searchsorted(ticks, failed)
            for offset in range(-1-attempt, 1+attempt):
                restored[group].update(ticks[np.clip(at+offset,0,len(ticks)-1)])
            name = rig.path_resolve(group).name
            prior = log.get(name,{})
            log[name] = dict(reason='evaluated_chain_error', restored_times=len(restored[group]),
                             tighten=attempt==2 or prior.get('tighten',False),
                             first=min(float(min(failed)),prior.get('first',float('inf'))),
                             last=max(float(max(failed)),prior.get('last',-float('inf'))))


def _times(action, identifier, paths):
    from .compat import action_curves
    slot = next(s for s in action.slots if s.identifier == identifier)
    result = {}
    for curve in action_curves(action, slot, require_slot=True):
        name = paths.get(curve.data_path.rsplit('.',1)[0])
        if name and len(curve.keyframe_points):
            values = np.empty(2*len(curve.keyframe_points), np.float32)
            curve.keyframe_points.foreach_get('co', values)
            result.setdefault(name, set()).update(values[::2].tolist())
    return result


def record(rig, source, candidate, identifier, pins, recovered, report, fps, first, last):
    from .previs_keyframe_reduce import action_signature
    paths = {bone.path_from_id():bone.name for bone in rig.pose.bones}
    times = _times(candidate, identifier, paths)
    original = _times(source, identifier, paths)
    # A short walk-on must not be divided by the full duration of the shot.
    source_times = set().union(*original.values())
    first = max(float(first),min(source_times))
    last = min(float(last),max(source_times))
    controls = {name:fit.key_stats(t, fps, first, last) for name,t in times.items()}
    active = [stats['per_second'] for stats in controls.values() if stats['count'] > 2]
    events = {paths[k]: sorted(map(float, v.intersection(times.get(paths[k], ()))))
              for k,v in pins.items() if k in paths}
    for name,stats in controls.items():
        if stats['longest_run'] > max(3, .25*fps):
            stats['density_reason'] = ('evaluated_chain_error' if name in recovered else 'source_fit_or_protected_curve')
    report.update(recovery='local_events', controllers=controls, recovered=recovered,
                  controller_interval=[first,last], keyed_times_before=len(source_times),
                  keyed_times_after=len(set().union(*times.values())),
                  active_control_median_per_second=float(np.median(active)) if active else 0.,
                  event_times=len(set().union(*events.values())))
    candidate['octap_curve_version'] = 1
    candidate['octap_curve_events'] = json.dumps(events, separators=(',', ':'))
    candidate['octap_sparse_signature'] = action_signature(rig)
    candidate['octap_curve_report'] = json.dumps(report, separators=(',', ':'))


def reduce_active(scene, rig, *, camera=None, size=None, first=None, last=None, events=None, detached=False,
                  evidence=None):
    """Only call on a newly generated Action, or an isolated retarget candidate."""
    from . import previs_keyframe_reduce as reducer
    ad = rig.animation_data
    if not ad or not ad.action:
        return dict(status='preserved', reason='missing_action')
    source = ad.action
    if source.get('octap_curve_version'):
        return dict(status='preserved', reason='already_editable')
    if events is None:
        from . import motion_events
        events = motion_events.pinned_events(rig)
        if rig.get('octap_rigify_native') and events:
            from .previs_rigify import control_mapping
            mapping = control_mapping(rig)
            mapping['motion_root'] = 'root'
            if source.get('octap_rigify_ik_limbs'):
                for side,suffix in (('left','.L'),('right','.R')):
                    for part in ('hand','foot'):
                        mapping[side+'_'+part] = part+'_ik'+suffix
            events = {mapping.get(k,k):v for k,v in events.items()}
    first = source.frame_range.x if first is None else first
    last = source.frame_range.y if last is None else last
    size = size if size is not None else [scene.render.resolution_x,scene.render.resolution_y]
    fps = scene.render.fps/scene.render.fps_base
    signature = reducer.action_signature(rig)
    report = reducer._finish(reducer._reduce_steps(scene, rig, camera, first, last, np.asarray(size), fps, evidence,
                                                    event_mode=True, events=events, detached=detached))
    report['screen_checked'] = camera is not None
    if report['status'] == 'reduced':
        ad.action['octap_curve_report'] = json.dumps(report,separators=(',',':'))
        ad.action['octap_solved_signature'] = signature
        if not detached:
            rig['octap_sparse_spacing'] = 0
    return report


def _source_evidence(rig, shot, actor, data):
    """Use only measured joints on the corresponding native FK segment."""
    if (actor is None or rig.get('octap_custom_character') or rig.get('octap_rigify_native')
            or rig.get('octap_previs_detail_anchor')
            or not (actor.get('source_person_ids') or rig.get('octap_previs_actor_segments'))):
        return None
    from .previs_source_joints import bound_observations
    samples = bound_observations(shot, rig, actor, (data['width'], data['height']), data['fps'])
    if samples is None or samples.shape != (shot['end'] - shot['first'], 17, 3):
        return None
    samples = np.where(np.isfinite(samples).all(axis=2, keepdims=True), samples, 0)
    if not np.any(samples[:, 5:, 2] >= .65):
        return None
    samples[samples[:, :, 2] < .65] = 0
    return samples


def generated(scene, owners, data):
    """Run after merging and final rig conversion. Old or unrelated actors are never visited."""
    from .previs_acceptance import current_cast
    reports = []
    subjects = {rig: actor for _, rig, _, actor in current_cast(scene, data)}
    shots = {str(s['id']):s for s in data['shots']}
    cameras = {str(m.camera.get('octap_previs_shot_id')):m.camera for m in scene.timeline_markers if m.camera}
    for rig in sorted(owners, key=lambda obj:obj.name):
        if getattr(rig,'type',None) != 'ARMATURE' or 'octap_previs_actor' not in rig:
            continue
        start = perf_counter()
        key = str(rig.get('octap_previs_shot_id'))
        shot = shots.get(key)
        if shot is None or key not in cameras:
            result = dict(status='preserved', reason='missing_shot_or_camera')
        else:
            try:
                evidence = _source_evidence(rig, shot, subjects.get(rig), data)
                result = reduce_active(scene, rig, camera=cameras[key], size=[data['width'],data['height']],
                                       first=shot['first']+1, last=shot['end'], evidence=evidence)
            except (RuntimeError,ValueError,IndexError,KeyError,TypeError,AttributeError) as exc:
                result = dict(status='preserved', reason='editable_fit_failed', detail=str(exc))
        rig['octap_keyframe_review'] = json.dumps(result,separators=(',',':'))
        reports.append(dict(rig=rig.name, shot=key, actor=str(rig['octap_previs_actor']),
                            elapsed_seconds=round(perf_counter()-start,3), **result))
    scene['octap_keyframe_review'] = json.dumps(dict(schema=2,automatic=True,actors=reports))
    changed = any(r['status']=='reduced' for r in reports)
    if changed:
        scene['octap_sparse_scene'] = True
    return changed


def publish_asset(context, rig, output, metadata, settings):
    """Check a new target Action before NLA insertion. Restore the target and all strips."""
    from . import motion
    settings = settings or {}
    video = metadata.get('source', {}).get('type') in {'video', 'gvhmr_smplx_rotations', 'gvhmr_smpl24_npz'}
    if not settings.get('editable_motion', video and enabled(context.scene)) or output.get('octap_curve_version'):
        return output
    scene = context.scene
    saved = motion.capture_animation(rig)
    clock = scene.frame_current, scene.frame_subframe
    try:
        motion._set_action(rig, output)
        if len(output.slots)==1:
            rig.animation_data.action_slot = output.slots[0]
        events = {}
        src = metadata.get('processing',{}).get('motion_events') or {}
        if src.get('clock') == 'asset_sample_zero':
            from . import characters
            mapping = characters.auto_mapping(rig)
            if output.get('octap_rigify_native'):
                from .previs_rigify import control_mapping
                mapping = control_mapping(rig)
            fps = float(output.get('octap_source_fps', scene.render.fps/scene.render.fps_base))
            trim = float(output.get('octap_trim_offset_seconds', 0.))
            for event in src.get('entries',()):
                control = str(event.get('control',''))
                if settings.get('mirror'):
                    if control.startswith('left_'):control='right_'+control[5:]
                    elif control.startswith('right_'):control='left_'+control[6:]
                name = mapping.get(control,control)
                if output.get('octap_rigify_ik_limbs') and control.endswith(('hand','foot')):
                    name = control.split('_')[-1]+'_ik.'+('L' if control.startswith('left_') else 'R')
                for label in ('start_s','end_s'):
                    if label not in event:continue
                    frame = output.frame_range.x + (float(event[label])-trim)*fps/float(settings.get('speed',1.))
                    if output.frame_range.x <= frame <= output.frame_range.y:
                        events.setdefault(name,set()).add(round(frame))
        result = reduce_active(scene, rig, detached=True, events=events)
        candidate = rig.animation_data.action
        if result['status'] == 'reduced':
            candidate.use_fake_user = output.use_fake_user
            # The candidate owns the unmodified solved take. Discarding a preview
            # must not leave an otherwise unreferenced fake-user backup.
            candidate['octap_dense_action'] = output
            output.use_fake_user = False
        else:
            output['octap_curve_report'] = json.dumps(result)
        return candidate
    finally:
        motion.restore_animation(rig, saved)
        scene.frame_set(clock[0], subframe=clock[1])
        context.view_layer.update()

