"""Recover a below-floor optical centre without moving actors or shared sets."""
import math

import numpy as np


def _ordinary(shot, actor):
    stage = shot.get('stage_roles') or {}
    rows = stage.get('actors') or ()
    total = shot['end']-shot['first']
    if (stage.get('kind') != 'unknown' or stage.get('view') not in ('unknown', 'portrait')
            or len(rows) != 1 or len(shot.get('actors', ())) != 1 or not 8 <= total <= 1200
            or any(stage.get(k) for k in ('court', 'catwalk', 'low_stance'))
            or any(shot.get(k) for k in ('detail_view', 'held_props', 'vehicle_view',
                                        'contact_groups', 'view_motion', 'object_tracks'))):
        return False
    row = rows[0]
    quality = actor.get('quality') or {}
    evidence = row.get('evidence') or {}
    return (row.get('role') == 'principal' and row.get('confidence', 0) >= .45
            and row.get('first') == shot['first']+1 and row.get('last') == shot['end']
            and max(evidence.get('face_ratio', 0), evidence.get('feet_ratio', 0)) >= .58
            and quality.get('unobserved_frames', total) <= .12*total
            and quality.get('median_error_px', math.inf) < 15.)


def _heights(z, floor):
    """Keep the direction and timing of the rise or descent, compress its range."""
    low, high = float(min(z)), float(max(z))
    gain = min(1., 1.06/max(.001, high-low))
    return floor+.46+(np.asarray(z)-low)*gain


def _free(scene, shot, cam, rig):
    from .previs_prop_scene import _locked
    from .previs_stage_scene import _curves
    from .previs_contact_tasks import task
    from .previs_characters import simplified_block
    if (task(shot) or cam.get('octap_stage_installed') or cam.get('octap_floor_sight_previous')
            or cam.get('octap_camera_previous') or cam.data.type != 'PERSP'
            or cam.rotation_mode != 'QUATERNION' or cam.delta_rotation_quaternion.angle > 1.e-5
            or rig.get('octap_custom_character') or not simplified_block(rig)
            or not all(k in rig.pose.bones for k in ('head', 'chest'))
            or any(b.constraints for b in rig.pose.bones)
            or [m.frame for m in scene.timeline_markers if m.camera == cam] != [shot['first']+1]
            or any(m.camera and m.camera != cam and shot['first'] < m.frame <= shot['end']
                   for m in scene.timeline_markers)):
        return False
    for ob in (rig, cam):
        ad = ob.animation_data
        if (_locked(ob) or ob.parent or ob.constraints or ob.get('octap_stage_locked')
                or str(ob.get('octap_previs_shot_id', '')) != str(shot['id'])
                or not ad or not ad.action or ad.action.library or ad.drivers or ad.nla_tracks):
            return False
    return not any(c.lock or c.modifiers or c.mute or c.data_path.startswith('delta_rotation')
                   for c in _curves(cam))


def _measure(scene, cam, rig, first, last):
    """Only a floor that actually intersects both sightlines qualifies."""
    from bpy_extras.object_utils import world_to_camera_view
    from .previs_stage_scene import _ground
    scene.frame_set(first)
    _, floor = _ground(scene, str(rig['octap_previs_shot_id']))
    if floor is None:
        return
    data = []
    limits = set(np.linspace(first, last, 9, dtype=int))
    for t in range(first, last+1):
        scene.frame_set(t)
        eye = cam.matrix_world.translation.copy()
        if rig.hide_render or eye.z >= floor-.02:
            return
        points = [rig.matrix_world @ rig.pose.bones[k].head for k in ('head', 'chest')]
        uv = np.asarray([tuple(world_to_camera_view(scene, cam, p)) for p in points])
        if (not np.isfinite(uv).all() or uv[:,2].min() < 1. or uv[:,:2].min() < .018
                or uv[:,:2].max() > .982 or min(p.z for p in points) < floor+.12):
            return
        if t in limits:
            deps = scene.view_layers[0].depsgraph
            for p in points:
                hit = scene.ray_cast(deps, eye, (p-eye).normalized(), distance=(p-eye).length)
                ob = hit[4]
                if (not ob or ob.name.split('.')[0] != '地面' or not ob.get('octap_blockout_id')
                        or ob.hide_render or abs(hit[2].z) < .99 or abs(hit[1].z-floor) > .35):
                    return
        data.append((eye, cam.matrix_world.to_quaternion(), cam.delta_location.copy(), points, uv))
    return floor, data


def _reframe(rows, floor):
    """Rotate around the measured torso anchor. Delta location remains untouched."""
    from mathutils import Vector
    frames = []
    for record,z in zip(rows, _heights([r[0].z for r in rows], floor)):
        eye, rot, delta, points, _ = record
        target = (points[0]+points[1])*.5
        axis = eye-target
        dz = z-target.z
        if axis.xy.length < .45 or abs(dz) >= axis.length*.84:
            return
        horizontal = axis.xy.to_3d().normalized()*math.sqrt(axis.length**2-dz**2)
        corrected = horizontal+Vector((0., 0., dz))
        change = axis.rotation_difference(corrected)
        if change.angle > 1.05:
            return
        q = change @ rot
        if frames:
            q.make_compatible(frames[-1][1])
        frames.append((target+corrected-delta, q))
    return frames


def _lift(gaps):
    """Only a nearly constant bias across the clip is a floor registration error."""
    if len(gaps) < 8 or max(gaps) > -.025 or min(gaps) < -.36 or np.ptp(gaps) > .024:
        return 0.
    return .001-min(gaps)


def _sole_bias(scene, rig, shot, floor):
    from .previs_stage_scene import _curves
    meshes = [ob for ob in rig.children_recursive if ob.type == 'MESH' and not ob.hide_render]
    if (len(meshes) != 1 or any(c.data_path == 'location' for c in _curves(rig))
            or any(rig.lock_location)):
        return 0.
    gaps = []
    for t in range(shot['first']+1,shot['end']+1):
        scene.frame_set(t)
        ob = meshes[0].evaluated_get(scene.view_layers[0].depsgraph)
        if ob.hide_render or not len(ob.data.vertices):
            return 0.
        row = ob.matrix_world[2]
        gaps.append(min(row.xyz.dot(v.co)+row.w for v in ob.data.vertices)-floor)
    return _lift(gaps)


def _apply(scene, cam, rig, shot, rows, poses):
    import bpy
    from bpy_extras.object_utils import world_to_camera_view
    from .previs_stage_scene import _curves
    start = shot['first']+1
    ad = cam.animation_data
    from mathutils import Vector
    from .previs_stage_scene import _ground
    _, floor = _ground(scene, str(shot['id']))
    bias = _sole_bias(scene, rig, shot, floor) if floor is not None else 0.
    shift = Vector((0., 0., bias))
    previous = rig.location.copy()
    original, slot = ad.action, ad.action_slot
    candidate = original.copy()
    candidate.name = cam.name+' · 地面视线'
    kept = False
    try:
        if bias:
            rig.location = previous+shift
        ad.action = candidate
        if slot:
            ad.action_slot = next(s for s in candidate.slots if s.identifier == slot.identifier)
        for c in _curves(cam):
            if c.data_path in ('location', 'rotation_quaternion'):
                c.keyframe_points.clear()
        for t,(loc,rot) in enumerate(poses,start):
            cam.location = loc+shift
            cam.rotation_quaternion = rot
            cam.keyframe_insert('location',frame=t)
            cam.keyframe_insert('rotation_quaternion',frame=t)
        for c in _curves(cam):
            if c.data_path in ('location', 'rotation_quaternion'):
                for point in c.keyframe_points:
                    point.interpolation = 'LINEAR'
                c.update()
        peak = 0.
        targets = set(rig.children_recursive)
        for t,(_,_,_,points,reference) in enumerate(rows,start):
            scene.frame_set(t)
            eye = cam.matrix_world.translation.copy()
            for p,old in zip(points,reference):
                p = p+shift
                uv = world_to_camera_view(scene,cam,p)
                err = math.hypot(uv.x-old[0],uv.y-old[1])
                peak = max(peak,err)
                if err > .027 or uv.z <= 0:
                    return
                hit = scene.ray_cast(scene.view_layers[0].depsgraph,eye,(p-eye).normalized(),
                                     distance=(p-eye).length+.12)
                if hit[4] not in targets or hit[4].hide_render:
                    return
        if bias:
            rig['octap_floor_sight_initial_location'] = list(previous)
        cam['octap_floor_sight_previous'] = original
        kept = True
        return dict(changed=True,shot=str(shot['id']),kind='floor_sight',
                    frames=len(poses),sole_lift_m=round(bias,6),max_projection_delta=round(peak,6))
    finally:
        if not kept:
            if bias:
                rig.location = previous
            ad.action = original
            if slot:
                ad.action_slot = slot
            bpy.data.actions.remove(candidate)


def install(scene, data):
    from .previs_acceptance import current_cast
    if (data.get('block_model')!='REFERENCE' or data.get('motion_profile')!='SIMPLIFIED'
            or not data.get('include_blockout') or any(data.get('cast_signature') or ())
            or data.get('preserve_existing_cast')):
        return []
    reports = []
    before = scene.frame_current, scene.frame_subframe
    try:
        for cam, rig, shot, actor in current_cast(scene,data):
            if not _ordinary(shot,actor) or not _free(scene,shot,cam,rig):
                continue
            measured = _measure(scene,cam,rig,shot['first']+1,shot['end'])
            if not measured:
                continue
            floor, rows = measured
            poses = _reframe(rows,floor)
            if poses:
                result = _apply(scene,cam,rig,shot,rows,poses)
                if result:
                    reports.append(result)
    finally:
        scene.frame_set(before[0],subframe=before[1])
    return reports
