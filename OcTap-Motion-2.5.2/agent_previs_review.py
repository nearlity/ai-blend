"""Per-shot locators for comparing measured tracks with the rendered Blender take."""
from itertools import combinations
from pathlib import Path
import subprocess
import uuid
from zipfile import BadZipFile

import numpy as np

from .storage import data_root, read_json
from .previs_presence_clock import frame_boxes, source_samples


def shot_for(data, ident):
    shots = data.get('shots', [])
    for index, shot in enumerate(shots):
        if (ident is None and index == 0) or str(shot['id']) == ident:
            return index, shot
    raise ValueError('找不到所选镜头')


def intervals(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(int)))
    return zip(edges[::2], edges[1::2])


def _track_events(people, actors, shot, fps, exposure_map=None):
    count = shot['end'] - shot['first']
    first = shot['first'] + 1
    if exposure_map is None:
        exposure_map, _ = source_samples(people, count, fps)
    mapped = (exposure_map>=0) & (exposure_map<count)
    sampled = np.unique(exposure_map[mapped])
    actor_ids = {}
    for actor in actors:
        for source_id in actor.get('source_person_ids', [actor['id']]):
            actor_ids.setdefault(str(source_id), set()).add(str(actor['id']))
    boxes = {}
    events = []
    presence = []
    tracks = people.get('tracks', [])
    for track in tracks:
        ident = str(track['id'])
        extent = max((r['end'] for r in track['runs']), default=0)
        if extent == 0:
            continue
        positions = np.full((len(exposure_map), 4), np.nan) if ident in actor_ids else None
        documented = np.zeros(len(exposure_map), dtype=bool)
        unknown = np.zeros(len(exposure_map), dtype=bool)
        for run in track['runs']:
            start, end = run['first'], run['end']
            flags = run.get('observed')
            if flags is None:
                unknown[start:end] = True
            else:
                documented[start:end] = flags
                if positions is not None:
                    positions[start:end] = run['boxes']
        confirmed = np.zeros(count, dtype=bool)
        confirmed[exposure_map[documented & mapped]] = True
        row = dict(source_track=ident, actor_ids=sorted(actor_ids.get(ident, ())),
                   observed_ranges=[[first+int(a), first+int(b)-1] for a,b in intervals(confirmed)],
                   flags_complete=all(r.get('observed') is not None for r in track['runs']))
        unverified = int((documented & (exposure_map<0)).sum())
        if unverified:
            row['unmapped_observation_count'] = unverified
        presence.append(row)
        if positions is None:
            continue
        positions[~documented] = np.nan
        boxes[ident] = positions
        if unverified:
            # A positive hit with unknown time could fill a purported absence.
            continue
        missing = ~confirmed
        missing[exposure_map[unknown & mapped]] = False
        gaps = np.zeros(count, dtype=bool)
        for a,b in intervals(missing[sampled]):
            if (a and b<len(sampled) and confirmed[sampled[a-1]] and confirmed[sampled[b]]
                    and sampled[b-1]-sampled[a]+1 <= max(2,round(.6*fps))):
                gaps[sampled[a:b]] = True
        for a,b in intervals(gaps):
            events.append(dict(kind='short_observation_gap', tracks=[ident],
                               frames=[first+int(a), first+int(b)-1]))
    for (left, x), (right, y) in combinations(boxes.items(), 2):
        common = np.maximum(0., np.minimum(x[:, 2:], y[:, 2:]) - np.maximum(x[:, :2], y[:, :2]))
        area = np.minimum(np.prod(x[:, 2:] - x[:, :2], axis=1), np.prod(y[:, 2:] - y[:, :2], axis=1))
        per_sample = np.prod(common, axis=1) / np.maximum(1., area)
        # Both tracks must overlap on the same detection sample; separate
        # person hits on two copies of one original frame cannot prove overlap.
        ratio = np.zeros(count)
        valid = mapped & np.isfinite(per_sample)
        np.maximum.at(ratio, exposure_map[valid], per_sample[valid])
        for a, b in intervals(ratio >= .25):
            peak = int(a + np.argmax(ratio[a:b]))
            events.append(dict(kind='observed_box_overlap', tracks=[left, right],
                               frames=[first+int(a), first+int(b)-1], peak_frame=first+peak,
                               overlap_smaller_box=round(float(ratio[peak]), 3)))
    events.sort(key=lambda e: e['frames'][0])
    return events, [str(t['id']) for t in tracks if str(t['id']) not in actor_ids], presence


def _peak(values, frames):
    if len(values) == 0:
        return None
    index = int(np.argmax(values))
    return dict(frame=int(frames[index]), maximum=round(float(values[index]), 4),
                median=round(float(np.median(values)), 4))


def _rotation_steps(rotations):
    # trace(Ra.T @ Rb) is the sum of the elementwise product.
    trace = (rotations[:-1] * rotations[1:]).sum(axis=(-2, -1))
    return np.degrees(np.arccos(np.clip((trace-1.)/2., -1., 1.)))


def _basic_action(points, roots, support, fps):
    """Classify a contiguous visible interval. Foot-static scores alone cannot prove weight or flight."""
    xy, visible = points[:,:,:2], points[:,:,2] >= .65
    good = (visible[:,5:7].any(1) & visible[:,11:13].any(1) & visible[:,15:17].all(1)
            & np.isfinite(support).all(1) & np.isfinite(roots).all(1))
    if not good.all() or len(points) < max(8, .55*fps):
        return 'uncertain'
    def center(pair):
        mask = visible[:,pair,None]
        return np.sum(np.where(mask,xy[:,pair],0.),axis=1)/mask.sum(1)
    shoulders, hips = center([5,6]), center([11,12])
    torso = hips-shoulders
    scale = np.maximum(1., np.linalg.norm(torso,axis=1))
    upright = np.mean(torso[:,1]/scale > .55) > .65
    # A genuine flight interval is bounded by supported exposures on both sides.
    supported = support.max(1) >= .60
    airborne = support.max(1) <= .32
    flights = [(a,b) for a,b in intervals(airborne) if 0<a<b<len(points)
               and b-a >= max(2,.055*fps) and supported[:a].any() and supported[b:].any()]
    net = roots[-1]-roots[0]
    horizontal = np.linalg.norm(net[:2])
    contact_side = np.where(support[:,0]-support[:,1]>.20,1,
                            np.where(support[:,1]-support[:,0]>.20,-1,0))
    events = [(side,a,b) for side in (-1,1) for a,b in intervals(contact_side==side)
              if b-a >= max(2,.08*fps)]
    sequence = [side for side,a,b in sorted(events,key=lambda x:x[1])]
    switches = sum(a!=b for a,b in zip(sequence,sequence[1:]))
    feet = (xy[:,15]-xy[:,16])/scale[:,None]
    stride = np.max(np.ptp(feet,axis=0)) > .22
    wrists = visible[:,9:11]
    # Count alternate hand placements relative to the torso, independent of image translation.
    relative = (xy[:,9]-xy[:,10])/scale[:,None]
    reach = wrists.all(1)
    hand_travel = reach.mean() >= .65 and np.max(np.ptp(relative[reach],axis=0)) > .25
    sole_y = xy[:,15:17,1].max(1)
    low_hand = ((abs(xy[:,9:11,1]-sole_y[:,None]) < .40*scale[:,None]) & wrists).any(1)
    overhead = ((xy[:,9:11,1] < shoulders[:,None,1]-.1*scale[:,None]) & wrists).any(1)
    if (np.mean(np.abs(torso[:,0])/scale>.65)>.65 and low_hand.mean()>.65 and hand_travel and stride
            and supported.mean()>.55 and horizontal>.12):
        return 'crawl'
    if (upright and hand_travel and overhead.mean()>.55 and stride and switches>=1
            and abs(net[2])>.18 and abs(net[2])>horizontal):
        return 'climb'
    if not upright:
        return 'uncertain'
    if switches >= 2 and stride and horizontal > .11:
        if len(flights)>=2 and np.mean(airborne)>.08:
            return 'run'
        if supported.mean()>=.78 and airborne.mean()<.06:
            return 'walk'
    for a,b in flights:
        apex = np.max(roots[a:b,2])
        if (b-a >= .13*fps and apex-max(roots[a-1,2],roots[b,2])>.08 and switches<2
                and np.median(support[max(0,a-round(.2*fps)):a].min(1))>.50
                and np.median(support[b:b+max(1,round(.2*fps))].min(1))>.50):
            return 'jump'
    return 'uncertain'


def _locomotion(shot, actor, size, fps, indices, roots, summary):
    from .previs_source_joints import observations
    result = dict(status='uncertain', segments=[], source='source_joints_and_model_foot_static')
    if actor.get('schematic') or len(indices)<max(8,.55*fps) or not summary:
        return result
    measured = observations(shot,actor,size,fps)
    if np.any(indices<0) or np.any(indices>=len(measured)):
        return result
    points = measured[indices]
    support = np.full((len(indices),2),np.nan)
    rate = summary.get('fps')
    if not isinstance(rate,(int,float)) or not np.isfinite(rate) or rate <= 0:
        return result
    raw = {Path(p) for p in [actor.get('raw'),*(s.get('path') for s in actor.get('raw_segments',[]))] if p}
    for row in summary.get('results',[]):
        if (not row.get('ok') or not row.get('skeleton') or row.get('completion') or
                Path(row['skeleton']).parent/'cache/input/hmr4d_results.pt' not in raw):
            continue
        evidence = row.get('metadata',{}).get('motion_processing',{}).get('target_contact_evidence',{})
        if not isinstance(evidence,dict):
            continue
        try:
            probs = np.asarray(evidence.get('probabilities',[]), dtype=float)
            times = np.asarray(evidence.get('timestamps_s',[]), dtype=float)
        except (ValueError,TypeError):
            continue
        if (not evidence.get('available') or evidence.get('semantics') !=
                ['left_ankle_static','left_foot_static','right_ankle_static','right_foot_static']
                or times.ndim!=1 or not times.size or probs.shape!=(len(times),4) or not np.isfinite(probs).all()
                or np.any((probs<0)|(probs>1))
                or not np.isfinite(times).all() or np.any(np.diff(times)<=0)):
            continue
        t = indices/fps-row['first']/rate
        mask = (t>=times[0]-.5/rate)&(t<=times[-1]+.5/rate)&(indices/fps<row['end']/rate)
        for side, scores in enumerate(probs.reshape(-1,2,2).mean(2).T):
            support[mask,side]=np.interp(t[mask],times,scores)
    valid = (points[:,5:7,2].max(1)>=.65)&(points[:,11:13,2].max(1)>=.65)&(points[:,15:17,2].min(1)>=.65)
    rows = np.flatnonzero(valid & np.isfinite(support).all(1))
    step = max(1,round(fps))
    for run in np.split(rows,np.flatnonzero(np.diff(indices[rows])!=1)+1):
        for offset in range(0,len(run),step):
            block = run[offset:offset+2*step]
            if len(block)<max(8,.55*fps):
                break
            action = _basic_action(points[block],roots[block],support[block],fps)
            if action!='uncertain':
                first,last = (int(shot['first']+indices[i]+1) for i in (block[0],block[-1]))
                segments=result['segments']
                if segments and segments[-1]['action']==action and first<=segments[-1]['last']+1:
                    segments[-1]['last']=last
                elif not segments or first>segments[-1]['last']:
                    segments.append(dict(first=first,last=last,action=action))
    if result['segments']:
        result['status']='observed_intervals'
    else:
        # Cropped ankles may still show stepping. They do not distinguish running from walking.
        for start in range(0,len(indices),step):
            sl=slice(start,start+2*step)
            window=points[sl]
            if len(window)<step or np.any(np.diff(indices[sl])!=1) or not np.isfinite(support[sl]).all():
                continue
            vis=window[:,:,2]>=.65
            knees=vis[:,13:15].any(1)
            if knees.mean()<.5 or vis[:,15:17].any(1).mean()<.15:
                continue
            delta=support[sl,0]-support[sl,1]
            events=sorted((a,sign) for sign in (-1,1) for a,b in intervals(sign*delta>.20)
                          if b-a>=max(2,.08*fps))
            if sum(u[1]!=v[1] for u,v in zip(events,events[1:])) < 2:
                continue
            excursion = []
            for hip,knee,shoulder in ((11,13,5),(12,14,6)):
                seen=vis[:,hip]&vis[:,knee]&vis[:,shoulder]
                if seen.sum()>=max(4,.35*fps):
                    body=window[seen,hip,:2]-window[seen,shoulder,:2]
                    leg=window[seen,knee,:2]-window[seen,hip,:2]
                    excursion.append(np.ptp(leg/np.maximum(1.,np.linalg.norm(body,axis=1))[:,None],axis=0).max())
            if not excursion or max(excursion)<.18:
                continue
            result['status']='gait_uncertain'
            result['segments'].append(dict(first=int(shot['first']+indices[sl][0]+1),last=int(shot['first']+indices[sl][-1]+1),
                                           action='stepping',candidates=['walk','run']))
            break
    return result


def _generated_camera(report, shot, data, frames):
    first, last = report['frame_range']
    try:
        with np.load(shot['camera'], allow_pickle=False) as archive:
            matrix = archive['camera_to_world']
            timeline = np.clip(np.rint((archive['timestamps_s']+shot['start_seconds'])*data['fps']).astype(int)+1, first, last)
            rotation = _peak(_rotation_steps(matrix[:, :3, :3]), timeline[1:])
            report['camera'] = dict(samples=len(matrix), rotation_step_deg=rotation,
                                    translation_step=_peak(np.linalg.norm(np.diff(matrix[:, :3, 3], axis=0), axis=1), timeline[1:]))
            if rotation:
                frames.add(rotation['frame'])
            return timeline
    except (OSError, KeyError, ValueError, IndexError):
        report['unavailable'].append('camera')
        return None


def review(data, ident=None, *, frames=None, acceptance=None):
    from .previs_cropped_sleeve import adjacent_cuts
    from .agent_default_review import acceptance_checks, AUTOMATIC_CHECKS
    index, shot = shot_for(data, ident)
    first, last = int(shot['first']) + 1, int(shot['end'])
    saved = frames is None and len(acceptance_checks(acceptance, shot['id'], (first, last))) == len(AUTOMATIC_CHECKS)
    requested = None
    if frames is not None:
        from .agent_frame_review import _select
        requested = [f for f, _ in _select(data, first, frames, str(shot['id']))]
    report = dict(shot_id=str(shot['id']), shot_ids=[str(s['id']) for s in data['shots']],
                  frame_range=[first, last], adjacent_cuts=adjacent_cuts(data, index),
                  actors=[], unavailable=[], limitations=shot.get('limitations', []))
    if shot.get('body_recovery'):
        report['body_recovery'] = shot['body_recovery']
    if shot.get('cast_addition_review'):
        report['cast_addition_review'] = shot['cast_addition_review']
        report['guided_actors'] = [dict(actor=a['actor'], source_track=a.get('source_track'),
                                        observed_source_frames=sorted(first+int(t) for t in a['face_samples']))
                                   for a in shot.get('cast_additions', [])]
    frames = {first, (first+last)//2, last}
    timeline = None if saved else _generated_camera(report, shot, data, frames)
    body_summary = read_json(Path(shot['camera']).parent.parent/'people-result.json', {}) if shot.get('camera') else {}
    for actor in shot.get('actors', []):
        row = dict(id=str(actor['id']), source_tracks=actor.get('source_person_ids', [actor['id']]),
                   fit=actor.get('quality', {}), schematic=bool(actor.get('schematic')))
        report['actors'].append(row)
        try:
            with np.load(actor['data'], allow_pickle=False) as pose:
                indices = pose['indices'].astype(int)
                if all(k in data for k in ('width','height','fps')):
                    row['basic_locomotion'] = _locomotion(shot,actor,(data['width'],data['height']),data['fps'],
                                                         indices,pose['root_positions'],body_summary)
                if timeline is None:
                    row['samples'] = len(indices)
                    continue
                contiguous = np.diff(indices) == 1
                keyed = timeline[indices]
                destinations = keyed[1:][contiguous]
                root = np.linalg.norm(np.diff(pose['root_positions'], axis=0), axis=1)
                angles = _rotation_steps(pose['world_rotations']).max(axis=1)
                row.update(samples=len(indices), keyed_range=[int(keyed[0]), int(keyed[-1])],
                           root_step_m=_peak(root[contiguous], destinations),
                           max_joint_step_deg=_peak(angles[contiguous], destinations))
                if row['max_joint_step_deg']:
                    frames.add(row['max_joint_step_deg']['frame'])
        except (OSError, KeyError, ValueError, IndexError):
            report['unavailable'].append('actor:'+row['id'])
    quality = read_json(shot['quality'], {}) if shot.get('quality') else {}
    if quality:
        report['camera_fit'] = {key:quality[key] for key in ('supported_frames', 'motion_policy', 'rotation_only', 'metric_scale_known') if key in quality}
    else:
        report['unavailable'].append('camera_fit')
    # Composition caches may have been rebuilt in a different result folder.
    # Look up the source tracking through the camera asset for this shot.
    part = Path(shot.get('camera', '')).parent.parent
    people = read_json(part/'people.json', {}) if shot.get('camera') else {}
    if shot.get('camera') and (part/'person-region-review.json').is_file():
        report['person_region_review'] = read_json(part/'person-region-review.json', [])
    events = []
    if people and people.get('fps', 0) > 0:
        fps = float(data['fps'])
        # A whole-source manifest uses absolute decoder ordinals. The usual
        # per-shot input starts with ordinal zero even for a later camera cut.
        whole_file = people.get('source') and data.get('source') and Path(people['source'])==Path(data['source'])
        exposure_map, method = source_samples(people, last-first+1, fps, first-1 if whole_file else 0)
        events, unrepresented, presence = _track_events(people, shot.get('actors', []), shot, fps, exposure_map)
        report['tracks_without_full_actor'] = unrepresented
        report['source_presence'] = dict(track_fps=people['fps'], inclusive=True, mapping=method, tracks=presence)
        if requested is not None:
            report['source_presence'].update(
                frame_samples=frame_boxes(people, exposure_map, presence, requested, first),
                box_coordinates='normalized original image [left, top, right, bottom]; origin top-left',
                detector_frame_unit='one-based prepared exposure; repeated observations kept individually')
    else:
        report['unavailable'].append('source_tracks')
    report['event_count'] = len(events)
    report['events'] = events[:40]
    report['sample_frames'] = sorted(frames)
    return report


def _source_faces(actor, evidence, size):
    """Source-only face centers. The joint reader already excludes ambiguous overlapping tracks."""
    points = evidence[:, :5]
    valid = ((points[:, :, 2] >= .65) & np.isfinite(points).all(2)
             & (points[:, :, :2] > 1).all(2) & (points[:, :, :2] < size-1).all(2))
    centers = np.full((len(evidence), 2), np.nan)
    for i in np.flatnonzero(valid.sum(1) >= 3):
        xy = points[i, valid[i], :2]
        if np.linalg.norm(np.ptp(xy, axis=0)) >= max(2., .003*size[1]):
            centers[i] = np.median(xy, axis=0)
    asset = (actor.get('interaction_heads') or {}).get('path')
    if asset:
        try:
            with np.load(asset, allow_pickle=False) as archive:
                direct = archive['confirmed_face_px']
                if direct.shape == centers.shape:
                    known = np.isfinite(direct).all(1) & (direct > 0).all(1) & (direct < size).all(1)
                    centers[known] = direct[known]
        except (OSError, ValueError, TypeError, KeyError, EOFError, BadZipFile):
            pass
    return centers


def _head_surface(mesh, graph, projection, groups=('head',)):
    """Camera-space triangles whose three evaluated vertices are predominantly head-weighted."""
    obj = mesh.evaluated_get(graph)
    indices={g.index for name in groups if (g:=obj.vertex_groups.get(name)) is not None}
    if not indices:
        return None
    surface = obj.data
    weighted = np.fromiter((sum(w.weight for w in v.groups if w.group in indices) > .5
                            for v in surface.vertices), bool, count=len(surface.vertices))
    if not weighted.any():
        return None
    surface.calc_loop_triangles()
    triangles = np.empty(len(surface.loop_triangles)*3, dtype=np.int32)
    surface.loop_triangles.foreach_get('vertices', triangles)
    triangles = triangles.reshape(-1, 3)
    triangles = triangles[weighted[triangles].all(1)]
    if not len(triangles):
        return None
    coords = np.empty(len(weighted)*3, dtype=np.float32)
    surface.vertices.foreach_get('co', coords)
    transform = np.asarray(projection.view @ obj.matrix_world)
    return coords.reshape(-1, 3)[triangles] @ transform[:3, :3].T + transform[:3, 3]


def _crosses_frame(triangles):
    """2D separating axes for triangles with no vertex in the unit camera rectangle."""
    candidates = triangles[(triangles.max(1) > 0).all(1) & (triangles.min(1) < 1).all(1)]
    if not len(candidates):
        return False
    edges = np.roll(candidates, 1, axis=1) - candidates
    normals = np.stack((-edges[:, :, 1], edges[:, :, 0]), axis=2)
    dots = np.einsum('nvc,nac->nva', candidates, normals)
    lo, hi = np.minimum(normals, 0).sum(2), np.maximum(normals, 0).sum(2)
    return bool(((dots.max(1) > lo) & (dots.min(1) < hi)).all(1).any())


def _head_framing(rig, meshes, graph, renderable, camera, projection, size, face, *, head='head', groups=('head',)):
    row = dict(state='unmeasurable', bounds_px=None, camera=camera.name if camera else None,
               basis=None, reason=None, source_face='observed' if face else 'unconfirmed',
               source_face_conflict=None, occlusion='not_tested', rig_hide_render=bool(rig.hide_render))
    enabled = [mesh for mesh in meshes if not mesh.hide_render and mesh in renderable]
    if rig.hide_render and meshes and not enabled:
        return dict(row, state='rig_hidden', reason='rig_and_head_surfaces_hidden')
    if projection is None:
        return dict(row, reason='unavailable_camera_projection')
    if rig.mode == 'EDIT' or any(mesh.mode == 'EDIT' for mesh in enabled):
        return dict(row, reason='pending_geometry_edit')
    if not head or not rig.pose.bones.get(head):
        return dict(row, reason='missing_head_bone')
    surfaces = []
    for mesh in enabled:
        # A viewport dependency graph cannot certify different render geometry.
        if (not mesh.visible_get() or any(m.show_render != m.show_viewport or
                (m.show_render and m.type in {'SUBSURF','MULTIRES'} and m.levels != m.render_levels)
                for m in mesh.modifiers)):
            return dict(row, reason='render_evaluation_differs')
        surface = _head_surface(mesh, graph, projection, groups)
        if surface is not None:
            surfaces.append(surface)
    if not surfaces:
        return dict(row, reason='no_renderable_weighted_head_surface')
    xyz = np.concatenate(surfaces)
    if not np.isfinite(xyz).all():
        return dict(row, reason='invalid_head_coordinates')
    row['basis'] = 'evaluated_head_weighted_surface'
    depth = -xyz[:, :, 2]
    if depth.max() <= projection.near or depth.min() >= projection.far:
        reason = 'before_near_clip' if depth.max() <= projection.near else 'beyond_far_clip'
        return dict(row, state='outside', reason=reason, source_face_conflict=True if face else None)
    if depth.min() <= projection.near or depth.max() >= projection.far:
        return dict(row, reason='near_clip_intersection' if depth.min() <= projection.near else 'far_clip_intersection')
    scale = projection.unit/depth if projection.unit else 1.
    uv = np.stack(((xyz[:, :, 0]*scale-projection.left)/projection.span_x,
                   (projection.top-xyz[:, :, 1]*scale)/projection.span_y), axis=2)
    sides = uv[:, 1:] - uv[:, :1]
    area = sides[:, 0, 0]*sides[:, 1, 1] - sides[:, 0, 1]*sides[:, 1, 0]
    uv = uv[np.abs(area) > np.finfo(float).eps]
    if not len(uv):
        return dict(row, reason='degenerate_projected_surface')
    lo, hi = uv.min(axis=(0, 1)), uv.max(axis=(0, 1))
    row['bounds_px'] = np.r_[lo*size, hi*size].round(3).tolist()
    if (lo >= 0).all() and (hi <= 1).all():
        state = 'inside'
    elif (hi <= 0).any() or (lo >= 1).any():
        state = 'outside'
    elif ((uv > 0) & (uv < 1)).all(2).any() or _crosses_frame(uv):
        state = 'partial'
    else:
        state = 'outside'
    return dict(row, state=state, source_face_conflict=(state == 'outside') if face else None)


def live_joints(scene, data, ident, frames):
    """Measure the current editable take against the original detections at requested frames."""
    import bpy
    from .agent_frame_review import _select
    from .agent_screen_pose import Projection
    from .previs_pose_constraints import CHAINS, CONFIDENCE
    from .previs_cast_segments import bindings as source_segments
    from .previs_retake import SHOT
    from .previs_source_joints import observations, overlapping_identity
    from . import agent_rig
    from .render_template import _renderable_objects

    _, shot = shot_for(data, ident)
    if frames is None:
        raise ValueError('请选择要测量的原片帧')
    requested = [f for f, _ in _select(data, scene.frame_current, frames, str(shot['id']))]
    size = np.array([data['width'], data['height']])
    tolerance = max(3., .02*int(size[1]))
    rigs = [o for o in scene.objects if o.type == 'ARMATURE' and str(o.get(SHOT)) == str(shot['id'])]
    tracks = shot.get('actors', [])
    bindings = []
    head_meshes = {}
    joint_names = {}
    skin_groups = {}
    faces = {}
    head_only = {}
    unavailable = []
    spans = {}
    owners = {}
    for i, track in enumerate(tracks):
        key = str(track['id'])
        # An explicitly joined rig can carry observations from a differently
        # numbered actor after an occlusion. Bind by the original segment.
        matches = [o for o in rigs if str(o.get('octap_previs_actor')) == key or
                   (o.get('octap_manual_actor_join') and any(s[0] == i for s in source_segments(o)))]
        spans_by_rig = {o: {segment:(first,last) for segment,first,last in source_segments(o)} for o in matches}
        bound = [o for o in matches if i in spans_by_rig[o] or
                 (not spans_by_rig[o] and o.get('octap_previs_actor_segment') == i)]
        if (not bound and len(matches) == 1 and 'octap_previs_actor_segment' not in matches[0]
                and sum(str(a['id']) == key for a in tracks) == 1):
            bound = matches
        if len(bound) != 1:
            unavailable.append(dict(track=key, segment=i, reason='unresolved_actor_binding'))
            continue
        rig = bound[0]
        owners[i] = rig
        if i in spans_by_rig[rig]:
            spans[i] = spans_by_rig[rig][i]
        evidence = observations(shot, track, size, data['fps'])
        bindings.append((rig, key, i, evidence))
        names=joint_names[i]=agent_rig.joints(rig)
        skin_groups[i]=agent_rig.head_skin(rig,names)
        head_meshes[i] = [o for o in scene.objects if o.type == 'MESH' and o.find_armature() == rig
                          and any(o.vertex_groups.get(n) is not None for n in skin_groups[i])]
        faces[i] = _source_faces(track, evidence, size)
        if rig.get('octap_previs_character_family') not in {'BLOCK','BASE','BOTS'} and not any(
                name in names for _,chain in CHAINS for name in chain):
            item = dict(actor=rig.name, reason='unsupported_rig')
            unavailable.append(item)
            head_only[i] = item

    raw_competitors = {}
    if len(bindings) == 2 and bindings[0][0] != bindings[1][0]:
        first_rig, _, i, _ = bindings[0]
        other_rig, _, j, _ = bindings[1]
        overlap = overlapping_identity(shot, tracks[i], tracks[j], size, data['fps']) or {}
        for frame in set(requested).intersection(overlap.get('matching_face_frames', [])):
            raw_competitors[i, frame] = other_rig.name
            raw_competitors[j, frame] = first_rig.name
    original, sub, original_camera = scene.frame_current, scene.frame_subframe, scene.camera
    # The public bridge already protects the rig pose and camera placement.
    # Sampling animation may also overwrite a manually posed shape key.
    from .agent_animation import restore_placements
    saved = []
    for mesh in {obj for meshes in head_meshes.values() for obj in meshes}:
        rotation = {'QUATERNION':'rotation_quaternion','AXIS_ANGLE':'rotation_axis_angle'}.get(mesh.rotation_mode, 'rotation_euler')
        saved.extend((mesh, name, tuple(getattr(mesh, name))) for name in
                     ('location', rotation, 'scale', 'delta_location', 'delta_rotation_euler', 'delta_rotation_quaternion', 'delta_scale'))
        saved.extend((mesh, name, getattr(mesh, name)) for name in ('hide_render','hide_viewport'))
        if mesh.data.shape_keys:
            saved.extend((key, 'value', key.value) for key in mesh.data.shape_keys.key_blocks)
    for camera in {obj.data for obj in scene.objects if obj.type == 'CAMERA'}:
        saved.extend((camera, name, getattr(camera, name)) for name in ('clip_start', 'clip_end'))
    saved.extend((rig, 'hide_render', rig.hide_render) for rig, _, _, _ in bindings)
    samples = []
    framing = {}
    try:
        # Sample the active frame first to retain any unkeyed adjustment on it.
        for f in sorted(requested, key=lambda f: f != original):
            if (scene.frame_current, scene.frame_subframe) != (f, 0.):
                scene.frame_set(f)
            camera = scene.camera
            graph = bpy.context.evaluated_depsgraph_get()
            renderable = set()
            for layer in scene.view_layers:
                if layer.use:
                    renderable.update(_renderable_objects(layer.layer_collection))
            projection = None
            if camera and camera.type == 'CAMERA' and camera.data.type in {'PERSP','ORTHO'}:
                try:
                    projection = Projection(scene, camera.evaluated_get(graph))
                except ValueError:  # An edited camera can have a singular world matrix.
                    pass
            index = f-int(shot['first'])-1
            for rig, key, segment, evidence in bindings:
                if segment in spans and not spans[segment][0]<=f<=spans[segment][1]:
                    continue
                source = evidence[index]
                center = faces[segment][index]
                shared_face = sorted({owners[other].name for other, rival in faces.items()
                                      if owners[other] != rig and np.isfinite(center).all()
                                      and np.linalg.norm(center-rival[index]) < max(3., .01*size[1])})
                rival = raw_competitors.get((segment, f))
                if rival and rival not in shared_face:
                    shared_face.append(rival)
                face = np.isfinite(center).all() and not shared_face
                # A render crop has its own output domain; the source-sized
                # bounds would otherwise imply a complete camera aperture.
                names=joint_names[segment]
                framing[segment, f] = _head_framing(rig, head_meshes[segment], graph, renderable, camera,
                                                    None if scene.render.use_border else projection, size, face,
                                                    head=names.get('head'),groups=skin_groups[segment])
                if scene.render.use_border and framing[segment, f]['state'] == 'unmeasurable':
                    framing[segment, f]['reason'] = 'render_border'
                if segment in head_only:
                    continue
                row = dict(frame=f, actor=rig.name, track=key, segment=segment, joints={}, unprojected=[],
                           competing_face_actors=shared_face)
                samples.append(row)
                evaluated=rig.evaluated_get(graph)
                for indices, chain in CHAINS:
                    for j, name in zip(indices, chain):
                        x, y, confidence = source[j]
                        if not (np.isfinite((x, y, confidence)).all() and confidence >= CONFIDENCE
                                and 1 < x < size[0]-1 and 1 < y < size[1]-1):
                            continue
                        bone = evaluated.pose.bones.get(names.get(name,''))
                        if rig.hide_render or not projection or bone is None:
                            row['unprojected'].append(name)
                            continue
                        try:
                            uv, depth = projection.project(evaluated.matrix_world @ bone.head)
                        except ValueError:
                            row['unprojected'].append(name)
                            continue
                        if depth >= projection.far:
                            row['unprojected'].append(name)
                            continue
                        pixel = uv*size
                        error = float(np.linalg.norm(pixel - (x, y)))
                        row['joints'][name] = dict(source_px=[round(float(x),2),round(float(y),2)],
                            current_px=pixel.round(2).tolist(), error_px=round(error,2), over_tolerance=error>tolerance)
                row['measured_points'] = len(row['joints'])
                row['trusted_points'] = row['measured_points'] + len(row['unprojected'])
                if row['trusted_points'] == 0:
                    row['status'] = 'no_trusted_observations'
                elif row['unprojected']:
                    row['status'] = 'incomplete_projection'
                else:
                    row['status'] = 'measured'
        order = {frame:index for index,frame in enumerate(requested)}
        samples.sort(key=lambda row:order[row['frame']])
        from .previs_temporal_review import reversals
        joint_ids = {name:j for ids,names in CHAINS for j,name in zip(ids,names)}
        for rig,key,segment,_ in bindings:
            if segment in head_only:
                head_only[segment]['head_samples'] = [dict(frame=f, head_framing=framing[segment, f])
                                                       for f in requested if (segment,f) in framing]
                continue
            sequence = sorted((r for r in samples if r['actor']==rig.name and r['segment']==segment),key=lambda r:r['frame'])
            points = np.full((len(sequence),17,2),np.nan)
            residual = np.full_like(points,np.nan)
            for i,row in enumerate(sequence):
                for name,joint in row['joints'].items():
                    j = joint_ids[name]
                    points[i,j] = joint['source_px']
                    residual[i,j] = joint['current_px'] - points[i,j]
            scores = reversals(points,residual,data['fps'],[r['frame'] for r in sequence])
            for i,row in enumerate(sequence):
                row['temporal_triplets'] = int(np.isfinite(scores[i]).sum())
                row['unsupported_reversals_px'] = {name:round(float(scores[i,j]),2) for name,j in joint_ids.items()
                                                    if scores[i,j] > max(1.5,.005*size[1])}
                row['head_framing'] = framing[segment, row['frame']]
        return dict(image_size=size.tolist(), tolerance_px=tolerance, confidence=CONFIDENCE,
                    samples=samples, unavailable=unavailable)
    finally:
        if (scene.frame_current, scene.frame_subframe) != (original, sub):
            scene.frame_set(original, subframe=sub)
        if scene.camera != original_camera:
            scene.camera = original_camera
        restore_placements(saved)


def decode_reference_frames(source, frames, ffmpeg, folder):
    """Decode by display ordinal, including repeated exposures and container edit lists."""
    ordered=sorted(set(frames))
    folder.mkdir(parents=True,exist_ok=True)
    prefix=uuid.uuid4().hex+'-'
    targets={frame:folder/(prefix+str(i)+'.jpg') for i,frame in enumerate(ordered,1)}
    select='+'.join(f'eq(n\\,{frame-1})' for frame in ordered)
    cmd=[ffmpeg,'-nostdin','-v','error','-threads','2','-i',str(source),'-map','0:v:0','-an','-sn',
         '-vf','select='+select+',scale=640:-2','-vsync','0','-frames:v',str(len(ordered)),
         '-threads','1','-q:v','2','-start_number','1',str(folder/(prefix+'%d.jpg'))]
    try:
        subprocess.run(cmd,capture_output=True,timeout=120,check=True,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        if not all(path.is_file() and path.stat().st_size for path in targets.values()):
            raise ValueError('无法读取指定的原片曝光')
        return targets
    except Exception:
        for path in targets.values():path.unlink(missing_ok=True)
        raise


def reference_image(data, frame, ident=None):
    from . import previs_reference_view, runtime
    if type(frame) != int or not 1 <= frame <= data['frames']:
        raise ValueError('原片帧超出范围')
    if ident is not None:
        _, shot = shot_for(data, ident)
        if not shot['first'] < frame <= shot['end']:
            raise ValueError('此帧不属于所选镜头')
    source = Path(data['source'])
    if not source.is_file():
        raise ValueError('原视频不可访问')
    ffmpeg = previs_reference_view._ffmpeg(runtime.runtime_python())
    if not ffmpeg:
        raise ValueError('未找到原片解码器')
    out = decode_reference_frames(source,[frame],ffmpeg,data_root()/'agent'/'images')[frame]
    manifest = data
    if data.get('raw_shots'):
        raw = read_json(data['raw_shots'], {})
        if raw.get('source') and Path(raw['source']).resolve() == source.resolve() and raw.get('source_sha256') == data.get('source_sha256'):
            manifest = raw
    exposure_clock=manifest.get('exposure_clock')
    answer=dict(images=[str(out)], frame=frame)
    if exposure_clock:
        from .previs_exposure_clock import source_time
        answer['source_pts_seconds'],answer['source_exposure_seconds']=source_time(exposure_clock,frame-1)
        answer['source_time_seconds']=manifest['source_pts_s'][frame-1]-manifest['source_pts_s'][0]
    return answer
