"""Resolve unsupported foreground cover by a single rigid offset on an automatic backdrop."""
from collections import defaultdict
import json
import math

import numpy as np


def _weak_vehicle(row, shot, report):
    """A parked library guess with contradictory class votes, never a tracked motion or driver."""
    if (row.get('source') != 'stock_vehicle_mask_fit' or row.get('kind') != 'BOX'
            or row.get('heading_evidence') != 'silhouette_estimate'
            or not row.get('set_part', {}).get('id', '').startswith('vehicle.')
            or any(k.startswith('vehicle_') for k in row)
            or (shot.get('vehicle_view') or {}).get('travel') != 'parked'
            or (shot.get('vehicle_view') or {}).get('door') in ('opening','closing','open')
            or shot.get('driving') or shot.get('driving_cabin') or report.get('cabin_context')):
        return None
    sid = str(shot['id'])
    tracks = [track for track in shot.get('object_tracks', ())
              if track.get('category') == 'vehicle' and row.get('id') == f"shot-{sid}-vehicle-{track['id']}"]
    if len(tracks) != 1:
        return None
    track = tracks[0]
    votes = list(track.get('label_votes', {}).values())
    if (track.get('motion') not in ('static', 'uncertain') or not track.get('visible_ranges')
            or any(track.get(k) for k in ('foreground','occluder','occlusion','driver','door','exterior_views'))
            or len(votes) < 2 or max(votes) > .70*sum(votes)):
        return None
    facts = [entry for entry in report.get('library_vehicles', ()) if str(entry.get('track')) == str(track['id'])]
    if (not any(e.get('reason') == 'ambiguous_heading' for e in facts) or
            not any(e.get('adopted') == row['set_part']['id'] and e.get('heading_evidence') == 'silhouette_estimate'
                    for e in facts)):
        return None
    views = [(v['frame'], v['box']) for t in shot.get('vehicle_observations', ())
             if str(t['id']) == str(track['id']) for v in t.get('views', ())]
    if len(views) < 2:
        return None
    return dict(rows=[row], views=views, protected=track['visible_ranges'], kind='ambiguous_parked_proxy')


def _groups(blockout, shot):
    """Match generator provenance and opening topology, not user-facing Blender object names."""
    sid = str(shot['id'])
    first, stop = shot['first']+1, shot['end']+1
    report = next((r for r in blockout.get('reports', ()) if str(r.get('shot_id'))==sid), {})
    rows = [r for r in blockout['objects'] if str(r.get('shot_id'))==sid]
    if (not report or report.get('cabin_context') or shot.get('driving') or shot.get('driving_cabin')
            or report.get('registered_from') or any(r.get('swing') or r.get('vehicle_door_angles') or
                                                        r.get('kind') == 'DOOR' for r in rows)):
        return
    def safe(row):
        return (list(row.get('frames') or ()) == [first, stop] and not any(k in row for k in (
            'source_prop', 'seat', 'swing', 'support', 'occluder', 'foreground', 'door', 'user_edit',
            'occlusion', 'set_views', 'vehicle_door_angles', 'registered_from', 'sample_range')))
    for row in rows:
        if safe(row):
            proxy = _weak_vehicle(row, shot, report)
            if proxy:
                yield proxy
    # Do not move a real door, complementary entrance views, a lintel, a reused set or a support.
    structures = report.get('structures')
    if report.get('mode') != 'OPEN_STRUCTURE' or not isinstance(structures, dict) or structures.get('stack_samples'):
        return
    # Facades report an integer count. Only measured passages carry edge geometry.
    openings = structures.get('openings')
    if not isinstance(openings, list) or len(openings) != 1 or not isinstance(openings[0], dict):
        return
    edges = openings[0].get('edges')
    if not isinstance(edges, dict) or len(edges) != 1:
        return
    parts = [r for r in rows if r.get('kind') == 'HULL']
    if (len(parts) == 3 and {r['name'] for r in parts} in (
            {'入口侧墙','入口侧壁','内景后墙'}, {'入口侧墙','入口侧壁','外景远面'})
            and all(safe(r) and not r.get('source') and not r.get('set_part') and
                    len(r.get('vertices', ())) == 8 for r in parts)):
        yield dict(rows=parts, views=[], protected=[], kind='single_sided_backdrop')


def _untouched(obj, row):
    from .compat import action_curves
    from .agent_scene_mesh import _geometry_revision
    if (obj.type != 'MESH' or obj.library or obj.parent or obj.children or obj.constraints or obj.modifiers
            or obj.get('octap_previs_seat_id') or obj.get('octap_agent_edited') or obj.get('octap_scene_asset')
            or obj.data.shape_keys or len(obj.users_scene) != 1 or obj.get('octap_set_views')
            or not obj.get('octap_blockout_owner') or obj.data.get('octap_blockout_owner') != obj.get('octap_blockout_owner')
            or str(obj.get('octap_blockout_shot')) != str(row['shot_id']) or any(obj.lock_location)
            or not np.allclose(obj.location, row['location'], rtol=0., atol=2.e-5)
            or not np.allclose(obj.rotation_euler, row.get('rotation',(0,0,0)), rtol=0., atol=2.e-5)
            or not np.allclose(obj.scale, 1.) or np.linalg.norm(obj.delta_location) > 1.e-6):
        return False
    ad = obj.animation_data
    if ad and (ad.drivers or ad.nla_tracks or (ad.action and any(
            c.data_path not in ('hide_render','hide_viewport') for c in action_curves(ad.action,ad.action_slot)))):
        return False
    if 'set_part' in row:
        return (obj.get('octap_scene_part_kind')==row['set_part']['id'] and
                obj.data.get('octap_scene_part_geometry')==_geometry_revision(obj.data))
    vertices=np.asarray([tuple(v.co) for v in obj.data.vertices])
    return (vertices.shape==(8,3) and np.allclose(vertices,row['vertices'],rtol=0.,atol=2.e-5)
            and [list(p.vertices) for p in obj.data.polygons]==[list(face) for face in row['faces']])


def _screen(box, projection, size):
    clip = box @ projection[:,:3].T + projection[:,3]
    if (clip[:,3] <= .01).any():
        return None
    xy = clip[:,:2]/clip[:,3,None]
    xy = (.5 + xy * np.array([.5,-.5])) * size
    return np.r_[np.clip(xy.min(0),0.,size), np.clip(xy.max(0),0.,size)]


def _iou(a, b):
    if a is None or b is None:
        return 0.
    overlap = np.prod(np.maximum(0., np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2])))
    return float(overlap/max(1., np.prod(a[2:]-a[:2])+np.prod(b[2:]-b[:2])-overlap))


def _direction(v):
    v = np.array(v, dtype=float, copy=True)
    v[...,2] = 0.
    return v/np.maximum(1.e-8, np.linalg.norm(v, axis=-1, keepdims=True))


def _shift(corners, blocked, views, size):
    """Move beyond the observed performer's depth, preserving anchor views and ground elevation."""
    centers = np.array([row['points'].mean(0) for row in blocked])
    origins = np.array([row['origin'] for row in blocked])
    axes = _direction(centers - origins)
    front = (axes @ corners.T).min(1)
    need = np.array([max(row['points'] @ axis) for row,axis in zip(blocked,axes)]) + .28 - front
    if max(need) <= .001:
        return None
    baseline = [_iou(_screen(corners,m,size),box) for m,box in views]
    origin = origins.mean(0)
    center = corners.mean(0)
    radial = _direction(center-origin)
    lateral = np.array([-radial[1],radial[0],0.])
    best = None
    for angle in np.linspace(-.75,.75,31):
        direction = math.cos(angle)*radial + math.sin(angle)*lateral
        gains = axes @ direction
        if min(gains) < .35:
            continue
        distance = float(max(need/gains))
        if distance > min(3.,np.linalg.norm(center-origin)*.32):
            continue
        delta = direction*distance
        scores = [_iou(_screen(corners+delta,m,size),box) for m,box in views]
        if scores and (np.mean(scores)<np.mean(baseline)-.09 or min(np.array(scores)-baseline)<-.18):
            continue
        score = distance - (5.*np.mean(scores) if scores else 0.)
        if best is None or score < best[0]:
            best = score,delta,dict(anchor_iou_before=float(np.mean(baseline)) if baseline else None,
                                    anchor_iou_after=float(np.mean(scores)) if scores else None)
    return None if best is None else best[1:]


def _probes(data, cast):
    from .previs_source_joints import observations
    from .agent_rig import joints
    rows = defaultdict(list)
    size = np.array([data['width'], data['height']])
    for camera, rig, shot, actor in cast:
        if actor.get('schematic') or rig.get('octap_custom_character'):
            continue
        names = joints(rig)
        parts = ['head','left_upper_arm','right_upper_arm','left_thigh','right_thigh']
        if not all(part in names for part in parts):
            continue
        measured = observations(shot,actor,size,data['fps'])[:,[0,5,6,11,12]]
        trusted = (measured[:,:,2] >= .55) & np.all((measured[:,:,:2]>=0)&(measured[:,:,:2]<size),axis=2)
        confident = trusted[:,0] & trusted[:,1:3].any(1) & trusted[:,3:5].any(1) & (trusted.sum(1)>=4)
        for f in np.flatnonzero(confident):
            rows[shot['first']+int(f)+1].append((rig,[names[p] for p in parts],measured[f],trusted[f]))
    return rows


def _scan(context, camera, probes, size, view_frames):
    scene = context.scene
    result = []
    projections = {}
    for frame in sorted(set(probes).union(view_frames)):
        scene.frame_set(frame)
        graph = context.evaluated_depsgraph_get()
        cam = camera.evaluated_get(graph)
        if cam.data.type != 'PERSP':
            continue
        matrix = np.array(cam.calc_matrix_camera(graph,x=int(size[0]),y=int(size[1])) @
                          cam.matrix_world.normalized().inverted_safe())
        projections[frame] = matrix
        origin = np.array(cam.matrix_world.translation)
        for rig,names,observed,known in probes.get(frame, ()):
            if rig.hide_render or rig.hide_viewport:
                continue
            subject = rig.evaluated_get(graph)
            points = np.array([tuple(subject.matrix_world @ subject.pose.bones[n].head) for n in names])
            clip = points @ matrix[:,:3].T + matrix[:,3]
            if (clip[:,3] < .01).any():
                continue
            projected = (.5 + clip[:,:2]/clip[:,3,None] * np.array([.5,-.5])) * size
            matched = np.linalg.norm(projected-observed[:,:2],axis=1) < .13*size[1]
            valid = matched & known
            if not valid[0] or valid.sum() < 4:
                continue
            hits = _hits(scene, graph, origin, points[valid])
            result.append(dict(frame=frame, actor=rig.name, points=points[valid], origin=origin,hits=hits))
    return result, projections


def _hits(scene, graph, origin, points):
    from mathutils import Vector
    hits = []
    for target in points:
        direction = Vector(target-origin)
        hit = scene.ray_cast(graph, Vector(origin),direction.normalized(),distance=direction.length+.001)
        obj = hit[4]
        hits.append(obj.get('octap_blockout_id') if obj and not obj.hide_render else None)
    return hits


def _blocked(sample, ids):
    count = sum(h in ids for h in sample['hits'])
    return count >= 3 and sample['hits'][0] in ids


def _sustained(rows, fps):
    by_actor=defaultdict(set)
    for r in rows:
        by_actor[r['actor']].add(r['frame'])
    need=max(3,round(.12*fps))
    return any(all(f+j in times for j in range(need)) for times in by_actor.values() for f in times)


def _ranges(values):
    runs=[]
    for f in sorted(set(values)):
        if runs and runs[-1][1]+1 == f:
            runs[-1][1] = f
        else:
            runs.append([f,f])
    return runs


def _resolve(context, shot, group, objects, samples, projections, size, fps, embedded):
    scene = context.scene
    ids = {row['id'] for row in group['rows']}
    rows = group['rows']
    first = shot['first'] + 1
    report = dict(shot=str(shot['id']), kind=group['kind'], ids=sorted(ids), checked=len(samples),
                  moved=False, exposure_ranges=[])
    blocked = [r for r in samples if _blocked(r, ids)]
    report['exposure_ranges'] = _ranges(r['frame'] for r in blocked)
    if not _sustained(blocked,fps):
        report['reason']='no_sustained_cover'
        return report
    obstructed = [row for row in samples if any(h in ids for h in row['hits'])]
    if any(lo-round(.3*fps) <= r['frame']-first < stop+round(.3*fps)
           for lo,stop in group['protected'] for r in obstructed):
        report['reason']='foreground_observation'
        return report
    # Compute one offset for the whole assembly. Include partial side hits for margin.
    boxes = np.array([tuple(o.matrix_world @ v.co) for o in objects for v in o.data.vertices])
    views = [(projections[first+f], np.array(box)) for f,box in group['views'] if first+f in projections]
    if len(views) != len(group['views']):
        report['reason']='missing_anchor'
        return report
    plan = _shift(boxes, obstructed, views, size)
    if plan is None:
        report['reason']='no_safe_static_offset'
        return report
    delta, quality = plan
    previous = [obj.location.copy() for obj in objects]
    try:
        for obj in objects:
            obj.location = tuple(np.array(obj.location)+delta)
        context.view_layer.update()
        after = []
        last = None
        for row in samples:
            if row['frame'] != last:
                last = row['frame']
                scene.frame_set(last)
                graph = context.evaluated_depsgraph_get()
            current = _hits(scene,graph,row['origin'],row['points'])
            if any(h in ids for h in current) or (_blocked(row,ids) and any(current)):
                report.update(reason='unresolved_or_new_cover', rejected_frame=last)
                return report
            after.append(current)
        for row, obj in zip(rows, objects):
            row['location'] = list(obj.location)
            embedded[row['id']]['location'] = list(obj.location)
        for row, hits in zip(samples, after):
            row['hits'] = hits
        report.update(moved=True, reason='clear_source_actor_behind_static_proxy', delta=delta.tolist(),
                      corrected_exposures=len(blocked), remaining=0, **quality)
        return report
    finally:
        if not report['moved']:
            for obj, prior in zip(objects, previous):
                obj.location = prior
            context.view_layer.update()


def apply(context, cast, data, blockout):
    """Run once after the final camera and cast. Do not alter visibility, animation or the cast."""
    scene = context.scene
    result = dict(groups=[], moved=0)
    if not blockout or not cast or not scene.get('octap_blockout_spec') or not blockout.get('reports'):
        return result
    saved = json.loads(scene['octap_blockout_spec'])
    embedded = {row['id']:row for row in saved['objects']}
    objects = defaultdict(list)
    for obj in scene.objects:
        if obj.get('octap_blockout_id'):
            objects[obj['octap_blockout_id']].append(obj)
    sizes = np.array([data['width'],data['height']])
    clock = scene.frame_current,scene.frame_subframe,scene.camera
    try:
        for shot in data['shots']:
            entries = [v for v in cast if str(v[2]['id']) == str(shot['id'])]
            if not entries:
                continue
            groups=[]
            for g in _groups(blockout, shot):
                if not all(r['id'] in embedded and len(objects[r['id']])==1 and
                           np.allclose(r['location'],embedded[r['id']]['location'],rtol=0.,atol=2.e-5) and
                           _untouched(objects[r['id']][0],r) for r in g['rows']):
                    continue
                groups.append(g)
            if not groups:
                continue
            camera = entries[0][0]
            probes = _probes(data,entries)
            if not probes:
                continue
            views = {shot['first']+1+f for g in groups for f,_ in g['views']}
            samples, projections = _scan(context,camera,probes,sizes,views)
            for group in groups:
                items = [objects[r['id']][0] for r in group['rows']]
                report = _resolve(context,shot,group,items,samples,projections,sizes,data['fps'],embedded)
                result['groups'].append(report)
                if report['moved']:
                    result['moved']+=1
                    scene['octap_blockout_spec'] = json.dumps(saved,ensure_ascii=False)
    finally:
        scene.frame_set(clock[0],subframe=clock[1])
        scene.camera = clock[2]
    return result

