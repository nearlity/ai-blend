"""Add independently recovered actors to a copy of the edited camera cut."""
from pathlib import Path
import hashlib
import json

import numpy as np


def _face_samples(evidence, size):
    scale = np.asarray(size) / [evidence['width'], evidence['height']]
    samples = {}
    for frame, raw in evidence['points'].items():
        points = np.asarray(raw, dtype=float)
        if (points.shape != (5, 3) or not np.isfinite(points).all() or
                min(points[1:3, 2]) < .48 or min(points[3:5, 2]) < .4):
            continue
        xy = points[:, :2] * scale
        width = np.linalg.norm(xy[3] - xy[4])
        if 4 < width < .5 * min(size):
            x, y = xy[1:3].mean(axis=0)
            samples[int(frame)] = [float(x), float(y + .06 * width), float(width)]
    return samples


def _same_face(earlier, current):
    shared = sorted(earlier.keys() & current.keys())
    if len(shared) < max(6, .5 * min(len(earlier), len(current))):
        return False
    a, b = (np.asarray([rows[t] for t in shared]) for rows in (earlier, current))
    distance = np.linalg.norm(a[:, :2] - b[:, :2], axis=1) / np.minimum(a[:, 2], b[:, 2])
    return np.median(distance) < .35 and np.quantile(distance, .8) < .65


def _interpolate(samples, indices, fps):
    """Leave gaps without measured motion invisible."""
    times = sorted(samples)
    if len(times) < 6:
        return {}
    values = np.asarray([samples[f] for f in times])
    max_gap = max(1, round(.13 * fps))
    result = {}
    for t in indices:
        frame = int(t)
        if frame in samples:
            result[frame] = samples[frame]
            continue
        edge = np.searchsorted(times, frame)
        if 0 < edge < len(times) and times[edge] - times[edge-1] <= max_gap:
            result[frame] = [float(np.interp(frame, times, column)) for column in values.T]
    return result


def _head_vertices(created):
    parts = []
    for mesh in created['objects']:
        if mesh.type != 'MESH':
            continue
        group = mesh.vertex_groups.get('head')
        if group:
            ids = [v.index for v in mesh.data.vertices
                   if any(w.group == group.index and w.weight > .6 for w in v.groups)]
            if ids:
                parts.append((mesh, ids))
    if not parts:
        raise ValueError('当前角色缺少可定位的头部蒙皮')
    return parts


def _placement(scene, deps, parts, size, face):
    """Use measured head width to recover depth in the user's actual camera."""
    from mathutils import Vector
    camera = scene.camera.evaluated_get(deps)
    frame = np.asarray(camera.data.view_frame(scene=scene))
    view = camera.matrix_world.normalized()
    vertices = []
    for mesh, ids in parts:
        obj = mesh.evaluated_get(deps)
        xyz = np.empty(3 * len(obj.data.vertices), np.float32)
        obj.data.vertices.foreach_get('co', xyz)
        matrix = np.asarray(view.inverted() @ obj.matrix_world)
        vertices.append(xyz.reshape(-1, 3)[ids] @ matrix[:3, :3].T + matrix[:3, 3])
    cloud = np.concatenate(vertices)
    low, high = cloud.min(0), cloud.max(0)
    center = .5 * (low + high)
    if camera.data.type == 'PERSP':
        plane = frame[:, :2] / -frame[:, 2, None]
    elif camera.data.type == 'ORTHO':
        plane = frame[:, :2]
    else:
        raise ValueError('补回人物需要透视或正交镜头')
    origin, span = plane.min(0), np.ptp(plane, axis=0)
    xy = origin + span * [face[0] / size[0], 1 - face[1] / size[1]]
    wanted = span[0] * face[2] / size[0]
    if camera.data.type == 'PERSP':
        # Project the complete weighted head, including its depth at the image edge.
        width = np.ptp(cloud[:, 0] + xy[0] * cloud[:, 2])
        depth = width / wanted
        scale = 1.
        xy = xy * depth
    else:
        depth = -center[2]
        scale = wanted / max(high[0]-low[0], 1e-9)
    if not camera.data.clip_start < depth < camera.data.clip_end or not np.isfinite(scale):
        raise ValueError('当前镜头中无法确认补回人物的深度')
    target = view @ Vector((xy[0], xy[1], -depth))
    return target - scale * (view @ Vector(center)), scale


def _show_on(objects, visible):
    """Only newly generated objects get visibility keys."""
    from .compat import action_curves
    boundaries = sorted(set(visible) | {f+1 for f in visible})
    for obj in objects:
        obj.hide_render = obj.hide_viewport = True
        obj.keyframe_insert('hide_render', frame=0)
        obj.keyframe_insert('hide_viewport', frame=0)
        for frame in boundaries:
            if (frame in visible) != (frame-1 in visible):
                obj.hide_render = obj.hide_viewport = frame not in visible
                obj.keyframe_insert('hide_render', frame=frame)
                obj.keyframe_insert('hide_viewport', frame=frame)
        anim = obj.animation_data
        for curve in action_curves(anim.action, anim.action_slot):
            if curve.data_path in {'hide_render','hide_viewport'}:
                for point in curve.keyframe_points:
                    point.interpolation = 'CONSTANT'


def _create_actor(context, family, model, actor, identity, shot, effective, observations, segment):
    import bpy
    from . import previs_characters, previs_retake, previs_scene
    kind = (('BASE_2' if model in {'BASE_2','X_BOT'} else 'BASE_1')
            if model and family != 'BLOCK' else actor['kind'])
    created = previs_characters.create(context, family, kind, identity)
    rig = created['armature']
    rig.name = f"镜头 {shot['id']} · 人物 {identity}"
    rig['octap_previs_actor'] = rig['octap_previs_identity'] = str(identity)
    rig['octap_previs_actor_segment'] = segment
    rig['octap_previs_character_family'] = 'CUSTOM' if rig.get('octap_custom_character') else family
    rig['octap_previs_character_model'] = model if family != 'BLOCK' and model else kind
    with np.load(actor['data'], allow_pickle=False) as pose:
        indices = pose['indices']
        targets = _interpolate(observations, indices, effective['fps'])
        if not targets:
            raise ValueError('提示区间没有足够的原片头位与三维动作重叠')
        rotations = previs_characters.adapt_motion(rig, kind, pose['world_rotations'])
        rotations = previs_characters.adapt_bot_feet(rig, kind, rotations)
        roots = pose['root_positions'].copy()
        start = shot['first'] + 1
        previs_scene.bake(context, rig, rotations, roots, start + indices)
    parts = _head_vertices(created)
    scene = context.scene
    size = (effective['width'], effective['height'])
    keys = {}
    for offset, face in targets.items():
        frame = start + offset
        scene.frame_set(frame)
        keys[frame] = _placement(scene, context.evaluated_depsgraph_get(), parts, size, face)
    parent = bpy.data.objects.new('补回人物 · 位置', None)
    scene.collection.objects.link(parent)
    parent['octap_previs_root'] = True
    rig.parent = parent
    for frame, (location, scale) in keys.items():
        parent.location = location
        parent.keyframe_insert('location', frame=frame)
        if scale != 1. or scene.camera.data.type == 'ORTHO':
            parent.scale = (scale,)*3
            parent.keyframe_insert('scale', frame=frame)
    _show_on(created['objects'], set(keys))
    for obj in [parent, *created['objects']]:
        obj[previs_retake.SHOT] = str(shot['id'])
    if rig.get('octap_publish_stock_rigify') or rig.get('octap_rigify_template'):
        from .previs_rigify_cast import publish
        rig = publish(context,rig,shot['first']+1,shot['end'])
    if family == 'BLOCK':
        from .agent_cast_color import apply_saved
        apply_saved(scene, [rig])
    return sorted(targets)


def separate_saved(data, retake):
    """Let the regular scene builder rebuild the original cast and camera first."""
    saved = []
    shots = []
    for shot in data['shots']:
        if shot.get('cast_additions') and (not retake or str(shot['id']) == str(retake)):
            restored = set()
            for record in shot['cast_additions']:
                for segment in record['segments']:
                    actor = shot['actors'][segment]
                    if (segment in restored or not actor.get('guided_addition')
                            or str(actor['id']) != str(record['actor'])):
                        raise ValueError('补回角色的归属记录无效')
                    restored.add(segment)
                    saved.append((shot, actor, segment, {int(t):v for t,v in record['face_samples'].items()}))
            shot = dict(shot, actors=[a for i,a in enumerate(shot['actors']) if i not in restored])
        shots.append(shot)
    return dict(data, shots=shots), saved


def restore_saved(context, data, saved, family, model):
    from . import previs_quality
    for shot, actor, segment, samples in saved:
        _create_actor(context, family, model, actor, actor['id'], shot, data, samples, segment)
    previous = json.loads(context.scene.get('octap_previs_joint_review','{}')).get('shots', {})
    for ident in {shot['id'] for shot, *_ in saved}:
        previs_quality.store(context.scene, data, previous, int(ident))


def install(context, original, path, data, retake, family, model):
    import bpy
    from . import agent_animation, people_region_hint, previs_quality, previs_scene, storage
    from .previs_repeat_exposure import hold_curves
    effective = previs_scene.validate(bpy.path.abspath(original['octap_previs_result']), retake)
    if (not effective.get('source_sha256') or
            any(effective.get(k) != data.get(k) for k in ('source_sha256','width','height','fps','frames')) or
            [(s['id'], s['first'], s['end']) for s in effective['shots']] !=
            [(s['id'], s['first'], s['end']) for s in data['shots']]):
        raise ValueError('补回人物需要相同原片和镜头时间轴')
    scene = context.scene
    active = context.view_layer.objects.active
    selected = list(context.selected_objects)
    working_frame, subframe = scene.frame_current, scene.frame_subframe
    placements = agent_animation.capture_placements(scene)
    existing_objects, existing_actions = set(scene.objects), set(bpy.data.actions)
    shot, candidate = effective['shots'][retake-1], data['shots'][retake-1]
    target_folder = Path(candidate['camera']).parent.parent
    sampled_source = storage.read_json(target_folder/'people.json', {}).get('source')
    offset = shot['first'] if sampled_source and Path(sampled_source) == Path(data['source']) else 0
    evidence = people_region_hint.read_confirmed_faces(target_folder,
        source_count=shot['end'] - shot['first'], source_fps=data['fps'], source_offset=offset)
    prior_actors = {str(uid) for actor in shot['actors'] for uid in actor.get('source_person_ids', [])}
    prior_faces = [{int(t):v for t,v in a['face_samples'].items()} for a in shot.get('cast_additions', [])]
    used = {str(o.get('octap_previs_identity', '')) for o in scene.objects}
    used.update(str(a['id']) for s in effective['shots'] for a in s['actors'])
    next_id = max((int(v) for v in used if v.isdecimal()), default=0) + 1
    total = 0
    decisions = []
    for row in evidence:
        outcome = dict(hint=row['hint_index'], source_track=row.get('requested_source_track'),
                       status='unavailable', reason=row.get('reason'))
        decisions.append(outcome)
        if row['status'] != 'ready':
            continue
        source_track = row.get('requested_source_track')
        if source_track is not None and str(source_track) in prior_actors:
            outcome.update(status='already_present', reason=None)
            continue
        observations = _face_samples(row, (data['width'], data['height']))
        if any(_same_face(known, observations) for known in prior_faces):
            outcome.update(status='already_present', reason=None)
            continue
        roles = [a for a in candidate['actors'] if {str(row['public_id'])} == set(map(str, a.get('source_person_ids', [])))
                 and not a.get('schematic') and a.get('raw') and a.get('raw_sha256')]
        segments = []
        for actor in roles:
            with np.load(actor['data'], allow_pickle=False) as raw:
                if not _interpolate(observations, raw['indices'], data['fps']):
                    continue
            segment = len(shot['actors'])
            frames = _create_actor(context, family, model, actor, next_id, shot, effective, observations, segment)
            ids = [str(source_track)] if source_track is not None else []
            shot['actors'].append(dict(actor, id=str(next_id), color_id=str(next_id), source_person_ids=ids,
                                       guided_addition=True, presence=dict(visible_range=[min(frames),max(frames)])))
            segments.append(segment)
        if segments:
            outcome.update(status='added', actor=str(next_id), reason=None)
            shot.setdefault('cast_additions', []).append(dict(actor=str(next_id), segments=segments,
                source_track=source_track, face_samples=observations, original_job=str(target_folder)))
            prior_faces.append(observations)
            if source_track is not None:
                prior_actors.add(str(source_track))
            next_id += 1
            total += 1
        else:
            outcome['reason'] = 'insufficient_face_and_body_overlap'
    if not total:
        raise ValueError('未找到可单独补回的新三维人物，已有工程已保留')
    shot['cast_addition_review'] = decisions
    if shot.get('repeated_exposures'):
        hold_curves(set(scene.objects)-existing_objects, set(bpy.data.actions)-existing_actions, [shot])
    previous = json.loads(scene.get('octap_previs_joint_review','{}')).get('shots', {})
    previs_quality.store(scene, effective, previous, retake)
    scene.frame_set(working_frame, subframe=subframe)
    agent_animation.restore_placements(placements)
    for obj in list(context.selected_objects):
        obj.select_set(False)
    for obj in selected:
        obj.select_set(True)
    context.view_layer.objects.active = active
    context.view_layer.update()
    signature = hashlib.sha256(json.dumps(effective,sort_keys=True).encode()).hexdigest()[:24]
    output = Path(path).with_name('previs-cast-'+signature+'.json')
    storage.atomic_json(output, effective)
    return output
