"""Whole-take acceptance from generation measurements and current scene evidence."""

from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path

from .storage import atomic_json, read_json


KEY = 'octap_previs_acceptance'
CHECKS = ('people_complete', 'joint_bend', 'jitter', 'assembly_jitter', 'picture_stability',
          'placement', 'knees', 'ground_contact', 'contact', 'camera', 'scene_detail')
MOTION_CHECKS = ('joint_bend', 'jitter', 'assembly_jitter', 'placement', 'knees',
                 'ground_contact', 'intersections')


def _span(shot, **detail):
    return dict(shot=str(shot['id']), first=int(shot['first'])+1, last=int(shot['end']), **detail)


def _result(failures=(), pending=(), *, skip=False):
    failures, pending = list(failures), list(pending)
    status = 'fail' if failures else 'pending' if pending else 'skip' if skip else 'pass'
    return dict(status=status, failures=failures, pending=pending)


def _ranges(frames):
    out = []
    for frame in sorted(set(frames)):
        if out and frame == out[-1][1]+1:
            out[-1][1] = frame
        else:
            out.append([frame, frame])
    return out


def _locators(shot, values, **details):
    if not isinstance(values, (list, tuple)):
        return [_span(shot, **details)] if values else []
    ranges = []
    for item in values:
        extra = dict(details)
        if type(item) is int:
            first = last = item
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            first, last = item
        elif isinstance(item, dict):
            first = item.get('first', item.get('frame'))
            last = item.get('last', first)
            extra.update({key: value for key, value in item.items()
                          if key not in {'shot', 'shot_id', 'first', 'last', 'frame'}})
        else:
            return [_span(shot, **details)]
        if type(first) is not int or type(last) is not int:
            return [_span(shot, **details)]
        first, last = max(first, int(shot['first'])+1), min(last, int(shot['end']))
        if first <= last:
            ranges.append(dict(shot=str(shot['id']), first=first, last=last, **extra))
    return ranges


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _rows(values):
    rows = defaultdict(list)
    if isinstance(values, dict):
        values = values.get('actors', ())
    for row in values or ():
        rows[str(row.get('shot_id', row.get('shot')))].append(row)
    return rows


def _terminal(rows):
    return next((step for step in reversed(rows) if step.get('stage') == 'final'), {})


def _collision_ranges(shot, rows):
    groups = defaultdict(dict)
    for row in rows:
        key = (str(row.get('kind', 'mesh')), tuple(row.get('objects', ())), row.get('actor'), row.get('reason'))
        if type(row.get('frame')) is int:
            groups[key][row['frame']] = row
    for (kind, objects, actor, reason), samples in groups.items():
        details = dict(kind=kind)
        if objects:
            details['objects'] = list(objects)
        if actor:
            details['actor'] = actor
        if reason:
            details['reason'] = reason
        for first, last in _ranges(samples):
            depths = [item['penetration_m'] for frame, item in samples.items()
                      if first <= frame <= last and _finite(item.get('penetration_m'))]
            yield from _locators(shot, [[first, last]], **dict(details, **(
                {'peak_penetration_m': max(depths)} if depths else {})))

def _generation(data, trace, ground, hinges, collision, placement):
    shots = data.get('shots', ())
    trace = _rows(trace.actors.values() if trace is not None else ())
    ground, hinges = _rows(ground), _rows(hinges)
    collision = (collision or {}).get('shots', {})
    positions = _rows((placement or {}).get('actors', ()))
    fails, unknown = defaultdict(list), defaultdict(list)
    for shot in shots:
        key = str(shot['id'])
        if 'actors' not in shot:
            for check in MOTION_CHECKS:
                unknown[check].append(_span(shot, reason='missing_source_actor_manifest'))
            continue
        discarded = {str(row['actor']) for row in positions[key] if row.get('discarded')}
        actors = {str(row['id']) for row in shot.get('actors', ())} - discarded
        coverage = defaultdict(set)
        for row in trace[key]:
            actor = str(row['actor'])
            terminal = _terminal(row['steps'])
            if actor not in actors or not terminal:
                continue
            channels = terminal.get('motion', {}).get('degrees_per_frame', {})
            if channels and all(_finite(item.get('accepted')) and _finite(item.get('limit'))
                                for item in channels.values()):
                coverage['assembly_jitter'].add(actor)
                over = [name for name, item in channels.items() if item['accepted'] > item['limit']+1.e-5]
                root = terminal.get('motion', {}).get('root_metres_per_frame', {})
                if _finite(root.get('accepted')) and _finite(root.get('limit')) and root['accepted'] > root['limit']+1.e-6:
                    over.append('root')
                if over:
                    first = terminal['first_source_frame']
                    span = _ranges([first+i for i in terminal['indices']])
                    fails['assembly_jitter'] += _locators(shot, span, actor=actor, parts=over)
            if terminal.get('reversal_measured', 0) > 0:
                coverage['jitter'].add(actor)
                fails['jitter'] += _locators(shot, terminal.get('unsupported_reversals', ()), actor=actor)
        measured_hinges = defaultdict(set)
        for row in hinges[key]:
            if row.get('state') != 'measured' or not row.get('scanned'):
                continue
            actor = str(row['actor'])
            measured_hinges[actor].add(row['bone'])
            fails['joint_bend'] += _locators(shot, row.get('failed', ()), actor=actor, bone=row['bone'])
        coverage['joint_bend'] = {actor for actor, limbs in measured_hinges.items() if len(limbs) == 4}
        for row in ground[key]:
            actor = str(row['actor'])
            status = row.get('status', row.get('state'))
            if status in (None, 'unmeasured', 'unsupported', 'skipped', 'no_evidence', 'pending'):
                continue
            if row.get('measured_ground_frames', 0) > 0:
                coverage['ground_contact'].add(actor)
            fails['ground_contact'] += _locators(shot, row.get('ground_failures', ()), actor=actor)
            knee_fails = row.get('knee_failures', ())
            medians = {name: row.get(name) for name in ('stance_median_deg', 'gait_median_deg')}
            selected = [value for value in medians.values() if _finite(value)]
            classified = 'standing_knee_samples' in row and 'gait_knee_samples' in row
            if selected or knee_fails or classified:
                coverage['knees'].add(actor)
            above = {kind for kind, value, limit in (
                ('standing', medians['stance_median_deg'], 10.), ('gait', medians['gait_median_deg'], 15.))
                if _finite(value) and value > limit}
            if above:
                located = _locators(shot, [item for item in knee_fails if item.get('kind') in above],
                                    actor=actor)
                fails['knees'] += located or [_span(shot, actor=actor, **medians)]
        for row in positions[key]:
            if row.get('discarded'):
                continue
            actor = str(row['actor'])
            if row.get('frames', 0) > 0:
                coverage['placement'].add(actor)
            if row.get('reason'):
                fails['placement'] += _locators(shot, [[row['first'], row['last']]], actor=actor, reason=row['reason'])
            unsafe = _ranges(row.get('suspected_float_frames', ()))
            fails['placement'] += _locators(shot, unsafe, actor=actor, reason='floating')
        scans = collision.get(key)
        if scans is None and actors:
            unknown['intersections'].append(_span(shot, reason='missing_mesh_scan'))
        elif scans is not None:
            fails['intersections'] += _collision_ranges(shot, scans.get('contacts', ()))
            unknown['intersections'] += _collision_ranges(shot, scans.get('unmeasured', ()))
        for check in MOTION_CHECKS:
            if check == 'intersections':
                continue
            for actor in sorted(actors-coverage[check]):
                unknown[check].append(_span(shot, actor=actor, reason='missing_complete_measurement'))
    parts = {key: _result(fails[key], unknown[key]) for key in MOTION_CHECKS}
    parts['ground_contact'] = _result([*fails['ground_contact'], *fails['intersections']],
                                      [*unknown['ground_contact'], *unknown['intersections']])
    return parts


def _fingerprint(values):
    payload = json.dumps(values, ensure_ascii=False, separators=(',', ':'), default=str).encode()
    return hashlib.sha256(payload).hexdigest()


def _subject(obj):
    return obj.type == 'ARMATURE' and 'octap_previs_actor' in obj


def _set_piece(obj):
    return obj.type == 'MESH' and any(obj.get(key) for key in (
        'octap_set_asset', 'octap_scene_part_kind', 'octap_scene_part_fallback', 'octap_blockout_id'))


def _scope(obj):
    from .agent_set_review import _assigned_shots
    return _assigned_shots(obj)


def _object_state(obj):
    # Blender evaluates transforms and visibility at the user-selected frame.
    # Animated values are represented by their curve signatures instead.
    from .compat import action_curves
    from .previs_keyframe_reduce import action_signature

    action = action_signature(obj)

    anim = obj.animation_data
    keyed = ({curve.data_path for curve in action_curves(anim.action, anim.action_slot, require_slot=True)}
             if action else set())
    rotation = {'QUATERNION': 'rotation_quaternion', 'AXIS_ANGLE': 'rotation_axis_angle'}.get(
        obj.rotation_mode, 'rotation_euler')
    paths = ('location', rotation, 'scale', 'delta_location', 'delta_scale',
             'delta_rotation_quaternion' if obj.rotation_mode == 'QUATERNION' else 'delta_rotation_euler')
    transform = tuple((key, tuple(getattr(obj, key))) for key in paths if key not in keyed)
    hidden = bool(obj.hide_render) if 'hide_render' not in keyed else None
    return (obj.name, action, transform, hidden, tuple(obj.lock_location),
            tuple(sorted((coll.name, coll.hide_render) for coll in obj.users_collection)))


def _signatures(scene):
    from .previs_keyframe_reduce import action_signature
    from .agent_scene_mesh import _geometry_revision

    actors = sorted((_object_state(obj), str(obj.get('octap_previs_shot_id')),
                     str(obj.get('octap_previs_actor')), obj.get('octap_previs_actor_segments', ''),
                     tuple((bone.name, tuple(tuple(row) for row in bone.matrix_local)) for bone in obj.data.bones))
                    for obj in scene.objects if _subject(obj))
    markers = sorted((marker.frame, _object_state(marker.camera), action_signature(marker.camera.data),
                      marker.camera.data.type, None if marker.camera.data.animation_data
                      and marker.camera.data.animation_data.action else marker.camera.data.lens)
                     for marker in scene.timeline_markers if marker.camera)
    set_pieces = sorted((_object_state(obj), sorted(_scope(obj)), str(obj.get('octap_set_asset', '')),
                         _geometry_revision(obj.data))
                        for obj in scene.objects if _set_piece(obj))
    clock = (scene.frame_start, scene.frame_end, scene.render.fps, scene.render.fps_base)
    return dict(actor=_fingerprint((actors, clock)), camera=_fingerprint((markers, clock)),
                set=_fingerprint(set_pieces))


def _people(scene, data, generated):
    from .compat import action_curves
    from .previs_cast_segments import bindings
    from .previs_source_joints import bound_runs

    rigs = defaultdict(list)
    joined = defaultdict(list)
    for obj in scene.objects:
        if _subject(obj):
            key = str(obj.get('octap_previs_shot_id'))
            if obj.get('octap_manual_actor_join'):
                joined[key].append(obj)
            else:
                rigs[key, str(obj['octap_previs_actor'])].append(obj)
    fail, unknown = [], []
    discarded = {row['rig'] for row in generated.get('discarded', ()) if isinstance(row, dict)}
    for shot in data.get('shots', ()):
        key = str(shot['id'])
        explicit = defaultdict(list)
        for rig in joined[key]:
            for index, _, _ in bound_runs(shot, rig):
                explicit[index].append(rig)
        targets = set()
        for segment, actor in enumerate(shot.get('actors', ())):
            actorid = str(actor['id'])
            ids = {str(value) for value in actor.get('source_person_ids', ())}
            matches = rigs[key, actorid]
            candidates = list(explicit[segment])
            for rig in matches:
                spans = bindings(rig)
                if any(row[0] == segment for row in spans) or not spans and (
                        rig.get('octap_previs_actor_segment') == segment or
                        (len(matches) == 1 and not explicit[segment])):
                    candidates.append(rig)
            if not candidates:
                fail.append(_span(shot, actor=actorid, reason='missing_rig'))
                continue
            if len(candidates) > 1 and explicit[segment]:
                fail.append(_span(shot, actor=actorid, reason='ambiguous_joined_rig'))
                continue
            rig = candidates[0]
            if rig.name in discarded:
                continue
            ad = rig.animation_data
            curves = list(action_curves(ad.action, ad.action_slot, require_slot=True)) if ad and ad.action else []
            if not any(curve.data_path.startswith('pose.bones[') and len(curve.keyframe_points) and not curve.mute
                       for curve in curves):
                fail.append(_span(shot, actor=actorid, reason='missing_pose_animation'))
                continue
            targets.update(ids)
            hide = next((curve for curve in curves if curve.data_path == 'hide_render' and not curve.mute), None)
            try:
                import numpy as np
                with np.load(actor['data'], allow_pickle=False) as pose:
                    present = [int(shot['first'])+1+int(index) for index in pose['indices']]
            except (KeyError, OSError, ValueError):
                present = []
            if not present:
                unknown.append(_span(shot, actor=actorid, reason='missing_source_presence_clock'))
            elif hide is not None:
                missing = [frame for frame in present if hide.evaluate(frame) >= .5]
                fail += _locators(shot, _ranges(missing), actor=actorid, reason='animated_presence_gap')
            elif rig.hide_render:
                fail += _locators(shot, _ranges(present), actor=actorid, reason='hidden_rig')
        people_source = shot.get('camera') or next((row['data'] for row in shot.get('actors', ())
                                                   if row.get('data')), None)
        people = read_json(Path(people_source).parent.parent/'people.json', {}) if people_source else {}
        tracks = people.get('tracks')
        if tracks is None:
            unknown.append(_span(shot, reason='missing_source_people_observations'))
            continue
        # Only a track with sustained detections is independent evidence.
        fps = people.get('fps', data.get('fps', 0))
        exposures = people.get('decoded_source_frames', ())
        for track in tracks:
            first = int(track.get('first', 0))
            end = int(track.get('end', first))
            observed = track.get('observed_frames', end-first)
            if end-first < fps or (isinstance(observed, int) and observed < fps) or str(track['id']) in targets:
                continue
            local = exposures[max(0, first):end] if exposures else range(first, end)
            spans = _ranges([int(shot['first'])+int(frame)+1 for frame in local])
            fail += _locators(shot, spans, actor=str(track['id']), reason='unrepresented_source_track')
    return _result(fail, unknown)


def _manual(shot, rows, required, reason):
    result = (rows or {}).get(str(shot['id']), {})
    frames = result.get('frames', ()) if isinstance(result, dict) else ()
    if (isinstance(frames, (list, tuple)) and all(type(frame) is int for frame in frames)
            and set(required) <= set(frames) and type(result.get('passed')) is bool):
        return result['passed'], _span(shot, frames=sorted(set(frames)), evidence='manual_source_comparison')
    return None, _span(shot, frames=sorted(set(required)), reason=reason)


def _anchors(shot):
    first, last = int(shot['first'])+1, int(shot['end'])
    return {first, (first+last)//2, last}


def _contact(data, review):
    fails, pending, eligible = [], [], False
    for shot in data.get('shots', ()):
        groups = shot.get('contact_groups', ())
        if not groups and len(shot.get('actors', ())) < 2:
            continue
        eligible = True
        required = _anchors(shot)
        start,end = int(shot['first']),int(shot['end'])
        for group in groups if isinstance(groups, list) else ():
            for field in ('first', 'last', 'start_frame', 'end_frame'):
                frame = group.get(field)
                if type(frame) is int and start < frame <= end:
                    required.add(frame)
            for first,stop in group.get('contact_ranges', ()):
                if 0 <= first < stop <= end-start:
                    required.update((start+first+1,start+(first+stop+1)//2,start+stop))
            cut = group.get('closeint_hold_first')
            if type(cut) is int and 0 < cut < end-start:
                required.update((start+cut,start+cut+1,min(end,start+cut+1+int(.25*data['fps']))))
        value, note = _manual(shot, review, required, 'verify_contact_and_depth_from_source')
        if value is not True:
            (fails if value is False else pending).append(note)
    return _result(fails, pending, skip=not eligible)


def _camera_highpass(values):
    import numpy as np

    values = np.asarray(values, float)
    pads = ((2, 2),) + ((0, 0),)*(values.ndim-1)
    windows = np.lib.stride_tricks.sliding_window_view(np.pad(values, pads, mode='edge'), 5, axis=0)
    return values - windows.mean(axis=-1)


def _camera_comparison(baseline, actual, base_lens, lens, first, height):
    import numpy as np
    from .previs_assembly_motion import _rotvec

    base_axes = baseline[:, :3, :3]
    axes = actual[:, :3, :3]
    gauge = axes[0] @ base_axes[0].T
    def angular(rotations):
        return np.degrees(_rotvec(rotations[:-1].swapaxes(-1, -2) @ rotations[1:]))

    # Magnitudes are per source exposure in camera-local rotation and in a
    # rigidly aligned world gauge. Steady reframing is outside this test.
    samples = (
        ('rotation_deg', angular(base_axes), angular(axes), .1),
        ('translation_m', np.diff(baseline[:, :3, 3] @ gauge.T, axis=0),
         np.diff(actual[:, :3, 3], axis=0), .001),
        ('focal_percent', 100*np.diff(np.log(base_lens))[:, None], 100*np.diff(np.log(lens))[:, None],
         100*max(1.5, .005*height)/(.5*height)),
    )
    values, failures = {}, []
    for name, original, measured, floor in samples:
        baseline_hp = _camera_highpass(original)
        measured_hp = _camera_highpass(measured)
        reference = np.linalg.norm(baseline_hp, axis=1)
        added = np.linalg.norm(measured_hp-baseline_hp, axis=1)
        limit = reference*1.5 + floor
        flagged = np.flatnonzero(added > limit+1.e-6)
        values[name] = dict(source_rms=round(float(np.sqrt(np.mean(reference**2))), 6),
                            added_rms=round(float(np.sqrt(np.mean(added**2))), 6),
                            peak_added=round(float(added.max()), 6), minimum_limit=round(float(floor), 6),
                            source_multiplier=1.5, over_limit_exposures=int(len(flagged)))
        for start, end in _ranges([int(index)+first+1 for index in flagged]):
            rows = slice(start-first-1, end-first)
            failures.append(dict(first=start,last=end,channel=name,
                                 peak_added=round(float(added[rows].max()), 6),
                                 peak_over_limit=round(float((added[rows]-limit[rows]).max()), 6)))
    return values, failures


def _camera_measurements(context, data):
    import numpy as np
    from .agent_animation import capture_placements, restore_placements
    from .previs_finish_camera import source_clock_samples

    scene = context.scene
    prior = scene.frame_current, scene.frame_subframe, scene.camera
    poses = capture_placements(scene)
    output = {}
    try:
        for shot in data.get('shots', ()):
            key = str(shot['id'])
            first, last = int(shot['first'])+1, int(shot['end'])
            count = last-first+1
            height = data.get('height')
            result = dict(state='pending', reason='missing_source_camera_baseline')
            output[key] = result
            if not shot.get('camera') or not height or count < 3 or not data.get('fps'):
                continue
            try:
                with np.load(shot['camera'], allow_pickle=False) as raw:
                    baseline = raw['camera_to_world'].copy()
                    stamps = raw['timestamps_s']
                    focal = (raw['intrinsics_frames'][:, 0, 0] if 'intrinsics_frames' in raw
                             else np.full(count, raw['intrinsics'][0, 0]))
            except (OSError, ValueError, KeyError, IndexError):
                continue
            if (baseline.shape != (count,4,4) or focal.shape != (count,) or (focal <= 0).any()
                    or stamps.shape != (count,) or not np.isfinite(baseline).all()
                    or not np.isfinite(focal).all()
                    or not np.allclose(stamps-stamps[0],np.arange(count)/data['fps'],rtol=0.,atol=.25/data['fps'])):
                result['reason'] = 'camera_exposures_unmatched'
                continue
            baseline,focal=source_clock_samples(baseline,focal,shot)
            quality = read_json(shot.get('quality') or '', {}) or {}
            lens_observations = quality.get('lens_observations') or ()
            evidence = max(quality.get('supported_frames') or 0, quality.get('bearing_frames') or 0,
                           sum(bool(row) for row in lens_observations))
            qualified = evidence >= max(2, (count+1)//2)
            result.update(background_observed_exposures=min(count,int(evidence)), exposures=count,
                          source_fit=quality.get('motion_policy') or '', verified_background_support=qualified,
                          scope='high_pass_change_against_background_camera_estimate')
            matrices, lenses, wrong_cut = [], [], []
            expected = next((marker.camera for marker in scene.timeline_markers if marker.frame == first and marker.camera), None)
            if expected is None:
                result['reason'] = 'missing_active_camera'
                continue
            for frame in range(first, last+1):
                scene.frame_set(frame)
                camera = scene.camera
                if camera != expected:
                    wrong_cut.append(frame)
                    continue
                if camera.data.type != 'PERSP':
                    break
                world = camera.matrix_world
                transform = world.to_quaternion().to_matrix().to_4x4()
                transform.translation = world.translation
                matrices.append([tuple(row) for row in transform])
                sensor = camera.data.sensor_width
                pixels = scene.render.resolution_x
                if camera.data.sensor_fit == 'VERTICAL' or (camera.data.sensor_fit == 'AUTO'
                        and pixels*scene.render.pixel_aspect_x < scene.render.resolution_y*scene.render.pixel_aspect_y):
                    sensor = camera.data.sensor_height
                    pixels = scene.render.resolution_y
                lenses.append(camera.data.lens*pixels/sensor)
            if wrong_cut:
                result.update(state='fail', reason='evaluated_active_camera_differs',
                              failures=[dict(first=a,last=b) for a,b in _ranges(wrong_cut)])
                continue
            actual, lenses = np.asarray(matrices),np.asarray(lenses)
            if actual.shape != baseline.shape or not np.isfinite(lenses).all() or np.min(lenses) <= 0:
                result['reason'] = 'camera_projection_not_measurable'
                continue
            metrics, failures = _camera_comparison(baseline, actual, focal, lenses, first, height)
            result.update(metrics=metrics, failures=failures)
            if not qualified:
                result['reason'] = 'insufficient_background_camera_observations'
            elif failures:
                result.update(state='fail', reason='camera_additional_high_frequency_motion')
            elif quality.get('rotation_only') or 'translation unresolved' in result['source_fit']:
                result['reason'] = 'source_camera_translation_unresolved'
            else:
                result.update(state='pass')
                result.pop('reason', None)
    finally:
        if (scene.frame_current, scene.frame_subframe) != prior[:2]:
            scene.frame_set(prior[0], subframe=prior[1])
        if scene.camera != prior[2]:
            scene.camera = prior[2]
        restore_placements(poses)
    return output


def _camera(scene, data, review, measurements=None):
    fails, pending = [], []
    measurements = measurements or {}
    markers = {marker.frame: marker.camera for marker in scene.timeline_markers if marker.camera}
    expected = [int(shot['first'])+1 for shot in data.get('shots', ())]
    for shot in data.get('shots', ()):
        cut = int(shot['first'])+1
        key = str(shot['id'])
        camera = markers.get(cut)
        if (not camera or str(camera.get('octap_previs_shot_id', key)) != key
                or any(cut < frame <= int(shot['end']) for frame in set(markers)-set(expected))):
            fails.append(_span(shot, reason='camera_cut_differs_from_source'))
            continue
        evidence = measurements.get(key, {})
        if evidence.get('state') == 'fail':
            failures = evidence.get('failures') or [[cut, shot['end']]]
            fails += _locators(shot, failures, reason=evidence['reason'])
            continue
        value, note = _manual(shot, review, _anchors(shot),
                              evidence.get('reason') or 'verify_source_camera_motion')
        if value is False:
            fails.append(note)
        elif value is None and evidence.get('state') != 'pass':
            pending.append(note)
    result = _result(fails, pending)
    result['measurements'] = measurements
    result['scope'] = 'source_cut_alignment_and_change_against_estimated_background; visual_playback_not_inferred'
    return result


_GROUND_NAMES = {'ground', 'floor plane', '地面', '路面', '车库坡道'}
_SET_WORDS = {'wall': ('墙',), 'ceiling': ('顶面', '天花板', '顶板'), 'door': ('门',),
              'window': ('窗',), 'desk': ('桌',), 'table': ('桌',), 'chair': ('椅',),
              'bench': ('凳',), 'car': ('汽车', '轿车'), 'mountain': ('远山', '山体', '山脊'),
              'skyline': ('天际线', '远山', '建筑轮廓'), 'horizon': ('天际线', '远山轮廓')}


def _floor_only(obj):
    return (str(obj.get('octap_set_asset', '')).endswith('/ground')
            or obj.name.split('.')[0].strip().casefold() in _GROUND_NAMES
            or str(obj.get('octap_blockout_id', '')).endswith('-wheel-support'))


def _normalized(value):
    return ' '.join(value.casefold().replace('_', ' ').replace('-', ' ').split())


def _match(obj, label):
    from .agent_set_review import _candidate_ids

    name = _normalized(obj.name.split('.')[0])
    label = _normalized(label)
    part = str(obj.get('octap_scene_part_kind', ''))
    return (label == name or (part and part in _candidate_ids(label))
            or any(word in name for token, words in _SET_WORDS.items()
                   if token in label.split() for word in words))


def _required(observation):
    human = {'person','people','crowd','audience','spectators','onlookers','观众','人群'}
    candidates = {}
    for label in (observation.get('layout') or {}).get('landmarks', ()):
        if isinstance(label,str) and label.strip() and _normalized(label) not in human:
            candidates[label] = label
    for entity in observation.get('entities', ()):
        if not isinstance(entity, dict):
            continue
        role = entity.get('role')
        label = entity.get('description')
        # Principal and supporting subjects are reviewed under cast presence.
        if (role not in {'principal','supporting','person','actor'} and isinstance(label,str)
                and label.strip() and _normalized(label) not in human):
            candidates[str(entity.get('id') or label)] = label
    return candidates


def _scene_detail(scene, data, review):
    plan = data.get('scene_continuity') or {}
    source = (plan.get('performance_candidates') or {}).get('shots', ())
    observations = {str(row.get('shot')): row for row in source}
    places = {str(row.get('shot')): row.get('place') for row in plan.get('views', ())}
    pieces = [obj for obj in scene.objects if _set_piece(obj) and not _floor_only(obj)
              and not (obj.hide_render and not obj.animation_data)
              and not (obj.users_collection and all(coll.hide_render for coll in obj.users_collection))]
    fails, pending, assigned = [], [], defaultdict(list)
    for shot in data.get('shots', ()):
        key = str(shot['id'])
        shot_pieces = {obj.name: obj for obj in pieces if key in _scope(obj)}
        if not shot_pieces:
            fails.append(_span(shot, reason='ground_only_or_no_visible_set'))
            continue
        candidates = _required(observations.get(key, {}))
        submitted = (review or {}).get(key, {})
        value,note = _manual(shot,review,_anchors(shot),'verify_camera_set_visibility_and_contact')
        observed = submitted.get('observed', {}) if isinstance(submitted,dict) else {}
        if not isinstance(observed,dict) or any(not isinstance(k,str) or not isinstance(v,str) or not v.strip()
                                               for k,v in observed.items()):
            raise ValueError('人工场景观测须提供标识与原片可见结构名称')
        if value is True:
            for ident,label in observed.items():
                candidates.setdefault(ident,label)
        if not candidates:
            pending.append(_span(shot, frames=sorted(_anchors(shot)), reason='missing_source_set_observations'))
            continue
        mapping = submitted.get('entities', {}) if isinstance(submitted, dict) else {}
        if not isinstance(mapping, dict):
            raise ValueError('布景验收的 entities 须为语义标识到物体名称的映射')
        hidden = submitted.get('hidden', ()) if isinstance(submitted, dict) else ()
        if not isinstance(hidden, (list, tuple)) or any(not isinstance(item, str) for item in hidden):
            raise ValueError('布景验收的 hidden 须为语义标识列表')
        missing = []
        for ident, label in candidates.items():
            if ident in hidden and value is True:
                continue
            if _normalized(label) in {'sky','天空'} and getattr(scene,'world',None) is not None:
                from .previs_lighting import measured_sky
                if measured_sky(scene,int(shot['first'])+1):
                    continue
            declared = mapping.get(ident)
            if declared is not None and not isinstance(declared, str):
                raise ValueError('布景验收的映射值须为物体名称')
            physical = shot_pieces.get(declared) if declared else None
            matched = [obj for obj in shot_pieces.values() if _match(obj, label)] if not declared else []
            if physical is None and len(matched) == 1:
                physical = matched[0]
            if physical is None:
                missing.append(dict(id=ident, label=label))
            elif places.get(key):
                assigned[places[key], _normalized(label)].append(
                    (shot, str(physical.get('octap_set_asset') or physical.name), value))
        if missing:
            fails.append(_span(shot, reason='missing_set_entities', missing=missing))
        elif value is not True:
            (fails if value is False else pending).append(note)
    for (_, label), rows in assigned.items():
        # Without manually verified bindings a repeated generic label may
        # describe different pieces in the same place.
        if len({row[1] for row in rows}) > 1 and all(row[2] is True for row in rows):
            for shot, _, _ in rows:
                fails.append(_span(shot, reason='same_place_set_asset_differs', label=label))
    return _result(fails, pending)


def _picture(data, evidence, signature):
    if not evidence:
        return _result(skip=True)
    shots = data.get('shots', ())
    if not isinstance(evidence, dict):
        raise ValueError('画面稳定性证据必须包含测量回执')
    verified = False
    if (isinstance(evidence.get('video'), str) and isinstance(evidence.get('sha256'), str)
            and evidence.get('scene_signature') == signature):
        try:
            with Path(evidence['video']).open('rb') as stream:
                checksum = hashlib.sha256()
                for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                    checksum.update(chunk)
            verified = checksum.hexdigest() == evidence['sha256'].lower()
        except (OSError, ValueError):
            pass
    ratio = None
    live, preview = evidence.get('rev_live'), evidence.get('rev_previs')
    measured = evidence.get('measured_frames')
    frames = evidence.get('frames')
    span = data.get('frames')
    if span is None and shots:
        span = max(shot['end'] for shot in shots)
    if (verified and type(measured) is int and type(frames) is int and 0 < measured <= frames == span
            and all(_finite(value) and 0. <= value <= 1. for value in (live, preview))):
        ratio = preview / max(1.e-5, live)
    if ratio is None:
        return _result(pending=[_span(shot, reason='unverified_render_measurement') for shot in shots])
    result = _result([_span(shot, reason='whole_clip_reversal_limit') for shot in shots] if ratio > 2 else ())
    result.update(ratio=ratio, frames=frames, measured_frames=measured, video_sha256=evidence['sha256'])
    return result


def _empty(data):
    return {key: _result(pending=[_span(shot, reason='missing_generation_measurement')
                                 for shot in data.get('shots', ())]) for key in MOTION_CHECKS}


def _stored(scene):
    try:
        value = json.loads(scene.get(KEY, '{}'))
        return value if isinstance(value, dict) and value.get('schema') == 1 else {}
    except (TypeError, ValueError):
        return {}


def load(scene):
    """Return the most recent stored report for lightweight panel drawing."""
    return _stored(scene).get('latest', {})


def store(context, data, path, trace=None, ground=None, hinges=None, collision=None, placement=None, *,
          remeasure=False):
    """Save acceptance evidence for the current native scene."""
    scene = context.scene
    discarded = [row for row in (placement or {}).get('actors', ()) if row.get('discarded')]
    if remeasure:
        generation, measurements = _refresh(context, data, path, dict(discarded=discarded))
    else:
        generation = _generation(data, trace, ground, hinges, collision, placement)
        measurements = dict(ground=ground or (), hinges=hinges or (), collision=collision or {},
                            placement=placement or {})
    values = dict(schema=1, signatures=_signatures(scene), generation=generation,
                  camera_measurements=_camera_measurements(context, data), discarded=discarded)
    scene[KEY] = json.dumps(values, ensure_ascii=False)
    acceptance = check(context, data)
    values['latest'] = acceptance
    scene[KEY] = json.dumps(values, ensure_ascii=False)
    if path:
        target = Path(path).with_name('acceptance.json')
        atomic_json(target, dict(acceptance, measurements=measurements))
    return acceptance



def current_cast(scene, data, discarded=()):
    """Resolve the current rig of each saved shot actor for read-only checks."""
    cameras = {marker.frame: marker.camera for marker in scene.timeline_markers if marker.camera}
    by_shot = {str(shot['id']): shot for shot in data.get('shots', ())}
    rows = []
    for rig in scene.objects:
        if not _subject(rig) or rig.name in discarded:
            continue
        shot = by_shot.get(str(rig.get('octap_previs_shot_id')))
        if not shot:
            continue
        camera = cameras.get(int(shot['first'])+1)
        sources = shot.get('actors', ())
        actorid = str(rig['octap_previs_actor'])
        serial = rig.get('octap_previs_actor_segment')
        actor = sources[serial] if type(serial) is int and 0 <= serial < len(sources) else None
        if actor is None or str(actor['id']) != actorid:
            options = [row for row in sources if str(row['id']) == actorid]
            actor = options[0] if len(options) == 1 else None
        if camera and actor:
            rows.append((camera, rig, shot, actor))
    return rows


def _current_trace(context, cast, data, path):
    import numpy as np

    from . import base_bodies
    from .previs_step_guard import AssemblyTrace

    trace = AssemblyTrace(path or 'previs.json', data)
    supported = []
    for camera, rig, shot, actor in cast:
        if (rig.get('octap_custom_character') or rig.get('octap_previs_actor_segments')
                or 'octap_previs_actor_segment' not in rig or any(name not in rig.pose.bones for name in base_bodies.NAMES)):
            continue
        try:
            with np.load(actor['data'], allow_pickle=False) as pose, np.load(shot['camera'], allow_pickle=False) as camera_data:
                indices = pose['indices']
                matrices = camera_data['camera_to_world']
                intrinsics = (camera_data['intrinsics_frames'] if 'intrinsics_frames' in camera_data
                              else np.broadcast_to(camera_data['intrinsics'], (len(matrices), 3, 3)))
                trace.arrays(rig, shot, actor, 'source_baseline', indices, pose['world_rotations'],
                             pose['root_positions'], matrices, intrinsics, source=True)
        except (OSError, ValueError, KeyError, IndexError):
            continue
        supported.append((camera, rig, shot, actor))
    trace.baked(context.scene, supported, 'final')
    return trace


def _refresh(context, data, path, stored):
    from . import previs_finish_collision, previs_finish_ground, previs_finish_hinges, previs_finish_placement
    from .agent_animation import capture_placements, restore_placements

    scene = context.scene
    original = scene.frame_current, scene.frame_subframe, scene.camera
    placements = capture_placements(scene)
    discarded = {row['rig'] for row in stored.get('discarded', ())}
    cast = current_cast(scene, data, discarded)
    errors = {}
    try:
        def measure(key, call):
            try:
                return call() if cast and data.get('width') and data.get('height') and data.get('fps') else None
            except (OSError, ValueError, RuntimeError, KeyError, IndexError) as error:
                errors[key] = str(error)
                return None

        trace = measure('motion', lambda: _current_trace(context, cast, data, path))
        ground = measure('ground', lambda: previs_finish_ground.measure(context, cast, data))
        hinges = measure('joint_bend', lambda: previs_finish_hinges.check(scene, cast, data['fps']))
        collision = measure('intersections', lambda: {'shots': previs_finish_collision.scan(context, cast, data)})
        placement = measure('placement', lambda: previs_finish_placement.assess(context, cast, data))
        if stored.get('discarded'):
            placement = dict(placement or {})
            placement['actors'] = [*placement.get('actors', ()), *stored['discarded']]
        result = _generation(data, trace, ground, hinges, collision, placement)
        return result, dict(ground=ground or (), hinges=hinges or (), collision=collision or {},
                            placement=placement or {}, errors=errors)
    finally:
        if (scene.frame_current, scene.frame_subframe) != original[:2]:
            scene.frame_set(original[0], subframe=original[1])
        if scene.camera != original[2]:
            scene.camera = original[2]
        restore_placements(placements)


def check(context, data, *, path=None, contact_review=None, scene_review=None, camera_review=None,
          picture=None, refresh=False, persist=False):
    """Evaluate a take with live structural evidence and versioned source confirmations."""
    scene = context.scene
    stored = _stored(scene)
    current = _signatures(scene)
    signature = _fingerprint(current)
    manual = dict(stored.get('manual', {})) if stored.get('manual_signature') == signature else {}
    updates = {'contact': contact_review, 'scene': scene_review, 'camera': camera_review, 'picture': picture}
    for key, value in updates.items():
        if value is not None:
            if not isinstance(value, dict):
                raise ValueError('验收确认须为对象')
            manual[key] = value
    recent = stored.get('refresh') or {}
    measurements = None
    if refresh:
        results, measurements = _refresh(context, data, path, stored)
        camera_measurements = _camera_measurements(context, data)
        stored_sig = current
    elif recent.get('results'):
        results = dict(recent['results'])
        stored_sig = recent['signatures']
        camera_measurements = recent.get('camera_measurements')
    else:
        results = dict(stored.get('generation') or _empty(data))
        stored_sig = stored.get('signatures', {})
        camera_measurements = stored.get('camera_measurements')
    if stored_sig.get('camera') != current['camera']:
        camera_measurements = None
    for key in MOTION_CHECKS:
        required = ('actor', 'camera', 'set') if key in ('ground_contact', 'intersections') else ('actor', 'camera')
        if stored_sig and any(stored_sig.get(item) != current[item] for item in required):
            # Keep the generated history on the scene, but never return it as
            # a measurement of a changed Action, set or camera.
            results[key] = _result(pending=[_span(shot, reason='generation_measurement_stale')
                                            for shot in data.get('shots', ())])
    results.update(people_complete=_people(scene, data, stored),
                   contact=_contact(data, manual.get('contact')),
                   camera=_camera(scene, data, manual.get('camera'), camera_measurements),
                   scene_detail=_scene_detail(scene, data, manual.get('scene')),
                   picture_stability=_picture(data, manual.get('picture'), signature))
    response = dict(schema=1, scene_signature=signature, frame_ranges=[_span(shot) for shot in data.get('shots', ())],
                    status=_result([key for key in CHECKS if results[key]['status'] == 'fail'],
                                   [key for key in CHECKS if results[key]['status'] == 'pending'])['status'],
                    checks={key: results[key] for key in CHECKS},
                    intersections=results['intersections'])
    if measurements is not None:
        response['refresh_errors'] = measurements['errors']
    if persist and (refresh or any(value is not None for value in updates.values())):
        stored.update(schema=1, manual=manual, manual_signature=signature, latest=response)
        if refresh:
            stored['refresh'] = dict(signatures=current, results={key: results[key] for key in MOTION_CHECKS},
                                     camera_measurements=camera_measurements)
        scene[KEY] = json.dumps(stored, ensure_ascii=False)
        if path:
            target = Path(path).with_name('acceptance.json')
            record = read_json(target, {})
            if measurements is not None:
                record['refresh_measurements'] = measurements
            atomic_json(target, dict(record, **response, manual=manual))
    return response

