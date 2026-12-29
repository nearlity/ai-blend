"""Refit generated FK limbs against measured image points in the final shot camera."""
import json
import math
from pathlib import Path

import numpy as np
from mathutils import Quaternion, Vector

from .agent_screen_pose import Projection
from .previs_source_joints import observations


# COCO left/right shoulder, elbow, wrist, hip, knee and ankle correspond to the
# heads of these FK bones. A nose measurement is not a head-centre measurement.
CHAINS = (
    ((5, 7, 9), ('left_upper_arm', 'left_forearm', 'left_hand')),
    ((6, 8, 10), ('right_upper_arm', 'right_forearm', 'right_hand')),
    ((11, 13, 15), ('left_thigh', 'left_shin', 'left_foot')),
    ((12, 14, 16), ('right_thigh', 'right_shin', 'right_foot')),
)
CONFIDENCE = .65
WINDOW_SOURCE_FIT = True


def _world_points(rig, bones):
    return [rig.matrix_world @ b.head for b in bones]


def _pixels(camera, points, size):
    if any(-(camera.view @ p).z <= camera.near for p in points):
        return None
    return np.array([camera.project(p)[0] for p in points]) * size


def _turn(camera, parent, child, pixel, size, weight):
    # Intersect the original bone-length sphere with the observed camera ray.
    # Of its two depth solutions use the one nearest the original endpoint.
    start = camera.unproject(pixel / size, camera.near)
    ray = (camera.unproject(pixel / size, camera.near + 1) - start).normalized()
    limb = child - parent
    nearest = start + ray * (parent - start).dot(ray)
    offset = nearest - parent
    along = math.sqrt(max(0., limb.length_squared - offset.length_squared))
    target = offset + math.copysign(along, limb.dot(ray)) * ray
    if min(target.length, limb.length) < 1.e-6:
        return Quaternion()
    rotation = limb.rotation_difference(target)
    # Restrict large changes caused by a wrong 2D association or depth ambiguity.
    return Quaternion().slerp(rotation, weight * min(1., math.radians(35) / max(rotation.angle, 1.e-7)))


def _propose(rig, bones, camera, size, target, weight, leg):
    a, b, c = _world_points(rig, bones)
    xy = _pixels(camera, (a, b, c), size)
    if xy is None:
        return None
    tolerance = max(3., .02 * size[1])
    errors = np.linalg.norm(xy - target, axis=1)
    if max(errors[1:]) <= tolerance or errors[0] > max(2*tolerance, .45*np.linalg.norm(xy[0]-xy[1])):
        return None
    upper = _turn(camera, a, b, target[1], size, weight)
    elbow = a + upper @ (b-a)
    lower = _turn(camera, elbow, elbow + upper @ (c-b), target[2], size, weight) @ upper
    tip = elbow + lower @ (c-b)
    if leg and abs(tip.z - c.z) > .025:
        return None
    corrected = _pixels(camera, (elbow, tip), size)
    if corrected is None:
        return None
    remaining = np.linalg.norm(corrected-target[1:], axis=1)
    if np.any(remaining > errors[1:]+.5) or errors[1:].sum()-remaining.sum() < 1.:
        return None
    # Change in world orientation -> pose-bone local rotation. Compensate for
    # the rotation inherited from the upper segment, including at the hand/foot.
    world = [(rig.matrix_world @ bone.matrix).to_quaternion() for bone in bones]
    local_turns = (upper, upper.inverted() @ lower, lower.inverted())
    return [bone.rotation_quaternion @ (basis.inverted() @ delta @ basis)
            for bone, basis, delta in zip(bones, world, local_turns)]


def _save_curve_samples(rig, samples):
    from .compat import action_curves
    ad = rig.animation_data
    original, slot = ad.action, ad.action_slot
    index = list(original.slots).index(slot)
    candidate = original.copy()
    try:
        ad.action = candidate
        ad.action_slot = candidate.slots[index]
        paths = {rig.pose.bones[name].path_from_id('rotation_quaternion'): rows for name, rows in samples.items()}
        for curve in action_curves(candidate, ad.action_slot, require_slot=True):
            rows = paths.get(curve.data_path)
            if not rows:
                continue
            # The generated FK action can have fractional key times. Write
            # boundary samples on both sides of touched runs on its copy only.
            guards = {f+d for f in rows for d in (-1, 1)} - rows.keys()
            values = {f: curve.evaluate(f) for f in guards}
            values.update({f: pose[1][curve.array_index] for f, pose in rows.items()})
            for f, value in sorted(values.items()):
                k = curve.keyframe_points.insert(f, value, options={'FAST'})
                k.interpolation = 'LINEAR'
            curve.update()
        candidate.update_tag()
    except Exception:
        _restore(rig, original, candidate, index)
        raise
    return original, candidate, index


def _restore(rig, original, candidate, index):
    import bpy
    rig.animation_data.action = original
    rig.animation_data.action_slot = original.slots[index]
    candidate.use_fake_user = False
    if not candidate.users:
        bpy.data.actions.remove(candidate)


def _measure(scene, camera, rig, evidence, first, size, *, solve):
    residuals = np.full((len(evidence), 17, 2), np.nan)
    edits = {}
    visible = np.zeros(len(evidence), bool)
    valid = ((evidence[:, :, 2] >= CONFIDENCE) & np.isfinite(evidence).all(axis=2)
             & (evidence[:, :, :2] > 1).all(axis=2) & (evidence[:, :, :2] < size-1).all(axis=2))
    for i in range(len(evidence)):
        scene.frame_set(first+i)
        if rig.hide_render or scene.camera != camera:
            continue
        visible[i] = True
        if not valid[i, 5:].any():
            continue
        projection = Projection(scene, camera)
        for ids, names in CHAINS:
            cols = list(ids)
            mask = valid[i, cols]
            if not mask.any():
                continue
            bones = [rig.pose.bones[n] for n in names]
            xy = _pixels(projection, _world_points(rig, bones), size)
            if xy is None:
                continue
            target = evidence[i, cols, :2]
            residuals[i, np.array(cols)[mask]] = xy[mask]-target[mask]
            if not solve or not mask.all():
                continue
            # Isolated high-score detections must not animate a limb. Start
            # and end each continuous run gently, without smoothing across cuts.
            near = valid[max(0,i-2):min(len(valid),i+3), cols].all(axis=1)
            centre = min(2, i)
            left = int(np.sum(np.cumprod(near[:centre][::-1])))
            right = int(np.sum(np.cumprod(near[centre+1:])))
            if left + right < 2:
                continue
            values = _propose(rig, bones, projection, size, target, (1+min(left,right))/3., ids[0]>=11)
            if values:
                for name, bone, quat in zip(names, bones, values):
                    if quat.dot(bone.rotation_quaternion) < 0:
                        quat.negate()
                    edits.setdefault(name, {})[first+i] = (tuple(bone.rotation_quaternion), tuple(quat.normalized()))
    return residuals, visible, edits


def _velocity_error(residuals):
    # Delta(projected - observed) is velocity error, including any real camera pan.
    return np.linalg.norm(np.diff(residuals, axis=0), axis=2)


def _smooth_runs(edits, first, before, after, allowance, *, discard=False):
    """Ease a limb's correction around unstable transitions, or drop the affected run."""
    old_speed, new_speed = _velocity_error(before), _velocity_error(after)
    shift = np.nan_to_num(np.linalg.norm(after-before, axis=2), nan=0.)
    kept = {}
    for ids, names in CHAINS:
        frames = sorted(edits.get(names[0], {}))
        if not frames:
            continue
        increase = np.nan_to_num(new_speed[:,ids]-old_speed[:,ids], nan=0.).max(axis=1)
        for run in np.split(frames, np.flatnonzero(np.diff(frames) != 1) + 1):
            indices = run - first
            lo, hi = max(0, indices[0]-1), min(len(increase), indices[-1]+1)
            if not np.any(increase[lo:hi] > allowance):
                for name in names:
                    kept.setdefault(name, {}).update((f, edits[name][f]) for f in run)
                continue
            if discard:
                continue
            # Cap both ends of an unstable step. Propagate the cap gently into
            # neighbouring frames in proportion to how far the limb would move.
            cap = np.ones(len(before))
            bad = np.flatnonzero(increase[lo:hi] > allowance) + lo
            local_limit = .6 * allowance / increase[bad]
            np.minimum.at(cap, bad, local_limit)
            np.minimum.at(cap, bad+1, local_limit)
            travel = shift[:,ids].max(axis=1)
            for ordered in (indices, indices[::-1]):
                for a,b in zip(ordered[:-1], ordered[1:]):
                    cap[b] = min(cap[b], cap[a] + .3*allowance/max(travel[a],travel[b],1.))
            for name in names:
                rows = kept.setdefault(name, {})
                for frame, i in zip(run, indices):
                    orig, new = edits[name][frame]
                    rows[frame] = (orig, tuple(Quaternion(orig).slerp(Quaternion(new),cap[i])))
    return kept


def _partial_fit(scene, camera, rig, evidence, first, size, initial, current, allowance, tolerance,
                 follow_arm=False, *, window_source=False):
    from . import previs_limb_refinement as refinement
    from .previs_characters import stable_shoulders
    fixed_shoulders = stable_shoulders(rig)
    count=len(evidence)
    measured=np.isfinite(current[:,:,0])
    frame_rows=[[None]*count for _ in CHAINS]
    for i in np.flatnonzero(np.any(np.linalg.norm(current,axis=2)>tolerance,axis=1)):
        scene.frame_set(first+int(i))
        projection=refinement.camera_parameters(Projection(scene,camera),size)
        for j,(ids,chain) in enumerate(CHAINS):
            leg=ids[0]>=11
            names=chain if leg else (chain[0].split('_')[0]+'_shoulder',*chain)
            if not all(n in rig.pose.bones for n in names):continue
            cols=list(ids)
            valid=measured[i,cols]
            # Low-confidence isolated points cannot create a new gesture.
            near=measured[max(0,i-1):min(count,i+2),cols].sum(axis=0)
            valid=valid & (near>=2)
            if fixed_shoulders and not leg:
                # The solver enables its collar pivot only with a movable shoulder target.
                valid[0] = False
            if not np.any(valid & (np.linalg.norm(current[i,cols],axis=1)>tolerance)):continue
            frame_rows[j][i]=refinement.frame(rig,names,projection,size,evidence[i,cols,:2],valid,
                                              measured[i,cols],initial[i,cols],leg,tolerance,allowance,follow_arm)
    edits={}
    for (ids,chain),rows in zip(CHAINS,frame_rows):
        if not any(rows):continue
        leg=ids[0]>=11
        names=chain if leg else (chain[0].split('_')[0]+'_shoulder',*chain)
        cols=list(ids[1:] if leg else ids)
        source = None
        if window_source:
            source = np.where(measured[:,cols,None], evidence[:,cols,:2], np.nan)
        chosen=refinement.select(rows,current[:,cols],initial[:,cols],allowance,source)
        for i,k in enumerate(chosen):
            if not k:continue
            pose,states=rows[i]
            for name,(old,new) in zip(names,refinement.local_pose(pose,states[k][2])):
                if fixed_shoulders and name.endswith('_shoulder'):
                    continue
                edits.setdefault(name,{})[first+i]=(tuple(old),tuple(new))
    return edits


def _diagnostics(evidence, visible, first, size, before, final, temporal):
    from .previs_head_review import pixel_errors

    after = np.linalg.norm(final, axis=2)
    measured = np.isfinite(after)
    tolerance = max(3., size[1]*.02)
    trusted = (evidence[:,:,2] >= CONFIDENCE) & (evidence[:,:,:2] > 1).all(2) & (evidence[:,:,:2] < size-1).all(2)
    trusted[:,:5] = False
    missing = int(np.count_nonzero(trusted & ~measured))
    failed = int(np.count_nonzero(after > tolerance))
    empty = visible & ~measured.any(axis=1)
    boundaries = np.flatnonzero(np.diff(np.r_[False,empty,False].astype(int))).reshape(-1,2)
    summary = dict(status='over_tolerance' if failed else ('incomplete' if missing or not measured.any() else 'measured_points_within_tolerance'),
                   tolerance_px=tolerance, confidence=CONFIDENCE, visible_frames=int(visible.sum()),
                   frames_with_points=int(measured.any(axis=1).sum()), frames=len(evidence),
                   measured_points=int(measured.sum()), unprojected_points=missing, over_tolerance=failed,
                   unobserved_ranges=[[first+int(a),first+int(b)-1] for a,b in boundaries], temporal=temporal, joints={},
                   wrist_ankle_error=pixel_errors(after[:, (9, 10, 15, 16)]))
    for ids,names in CHAINS:
        for j,name in zip(ids,names):
            mask = measured[:,j]
            if mask.any():
                summary['joints'][name] = dict(points=int(mask.sum()),before_median_px=round(float(np.median(before[mask,j])),3),
                    after_median_px=round(float(np.median(after[mask,j])),3),p95_px=round(float(np.percentile(after[mask,j],95)),3),
                    worst_frame=first+int(np.nanargmax(after[:,j])),max_px=round(float(np.nanmax(after[:,j])),3))
    return summary


def fit(scene, camera, rig, shot, actor, size, fps, partner=None, *, measure_only=False):
    """Check the final keyed skeleton, keep a candidate only after a second evaluation."""
    size = np.asarray(size, dtype=float)
    first = int(shot['first']) + 1
    evidence = observations(shot, actor, tuple(map(int,size)), fps)
    if evidence is None or not len(evidence) or not np.any(evidence[:,5:,2] >= CONFIDENCE):
        return dict(status='no_observations', frames=int(shot['end']-shot['first']))
    old_frame, subframe = scene.frame_current, scene.frame_subframe
    original = None
    try:
        from . import previs_temporal_review, previs_limb_texture
        initial, visible, edits = _measure(scene, camera, rig, evidence, first, size, solve=not measure_only)
        before = np.linalg.norm(initial, axis=2)
        if measure_only:
            scores = previs_temporal_review.reversals(evidence[:,:,:2],initial,fps)
            result=_diagnostics(evidence,visible,first,size,before,initial,previs_temporal_review.motion_summary(scores,first,size[1]))
            result['surface_motion']=previs_limb_texture.motion_report(shot,actor,size,evidence,initial,first)
            return result
        after = before
        final = initial
        allowance = max(1.5, float(size[1]) * .005)
        # Keep the existing motion of grouped crowd shots until each actor's
        # overlapping source limbs can be evaluated independently.
        window_source = WINDOW_SOURCE_FIT and not shot.get('crowd_face_evidence')
        if edits:
            original, candidate, index = _save_curve_samples(rig, edits)
            final, _, _ = _measure(scene, camera, rig, evidence, first, size, solve=False)
            for discard in (False, True):
                if not np.any(_velocity_error(final) > _velocity_error(initial) + allowance):
                    break
                kept = _smooth_runs(edits, first, initial, final, allowance, discard=discard)
                _restore(rig, original, candidate, index)
                original, edits, final = None, kept, initial
                if edits:
                    original, candidate, index = _save_curve_samples(rig, edits)
                    final, _, _ = _measure(scene, camera, rig, evidence, first, size, solve=False)
        if original is not None:
            after = np.linalg.norm(final, axis=2)
            measured = np.isfinite(before)
            if (not np.isfinite(after[measured]).all() or np.any(after[measured] > before[measured]+1.)
                    or np.sum(after[measured]) >= np.sum(before[measured])
                    or np.any(_velocity_error(final) > _velocity_error(initial) + allowance)):
                _restore(rig, original, candidate, index)
                original = None
                after, final, edits = before, initial, {}
            else:
                original.use_fake_user = True
                candidate.name = original.name + ' · 原片二维约束'
                original = None
        tolerance = max(3., size[1]*.02)
        extra=_partial_fit(scene,camera,rig,evidence,first,size,initial,final,allowance,tolerance,
                           window_source=window_source)
        if extra:
            original,candidate,index=_save_curve_samples(rig,extra)
            proposal,_,_=_measure(scene,camera,rig,evidence,first,size,solve=False)
            error=np.linalg.norm(proposal,axis=2)
            measured=np.isfinite(after)
            if (np.all(np.isfinite(error[measured])) and error[measured].sum()<after[measured].sum() and
                    np.all(error[measured]<=after[measured]+.75) and
                    np.all(error[measured]<=before[measured]+1.) and
                    not np.any((after<=tolerance)&(error>tolerance)) and
                    not np.any(_velocity_error(proposal)>_velocity_error(initial)+allowance) and
                    not (window_source and previs_temporal_review.introduces_arm_reversal(
                        evidence[:,:,:2],final,proposal,allowance))):
                original.use_fake_user=True
                candidate.name=rig.name+' · 原片关节修整'
                after,final=error,proposal
                for name,rows in extra.items():edits.setdefault(name,{}).update(rows)
            else:
                _restore(rig,original,candidate,index)
            original=None
        from . import previs_actor_alignment
        final,alignment=previs_actor_alignment.fit(scene,camera,rig,shot,actor,evidence,first,size,initial,final)
        # Re-evaluate the residual after body placement and the first FK pass.
        # Unseen wrists may follow a measured elbow, without changing bone
        # scale or replacing the original animation on unobserved frames.
        remaining=_partial_fit(scene,camera,rig,evidence,first,size,initial,final,allowance,tolerance,
                               follow_arm=True,window_source=window_source)
        if remaining:
            original,candidate,index=_save_curve_samples(rig,remaining)
            proposal,_,_=_measure(scene,camera,rig,evidence,first,size,solve=False)
            current_error=np.linalg.norm(final,axis=2)
            next_error=np.linalg.norm(proposal,axis=2)
            valid=np.isfinite(current_error)
            if (np.array_equal(np.isfinite(next_error),valid)
                    and np.sum(next_error[valid])<np.sum(current_error[valid])
                    and np.all(next_error[valid]<=current_error[valid]+.75)
                    and not np.any((current_error<=tolerance)&(next_error>tolerance))
                    and not np.any(_velocity_error(proposal)>_velocity_error(initial)+allowance)
                    and not (window_source and previs_temporal_review.introduces_arm_reversal(
                        evidence[:,:,:2],final,proposal,allowance))):
                original.use_fake_user=True
                candidate.name=rig.name+' · 遮挡关节跟随'
                final=proposal
                for name,rows in remaining.items():edits.setdefault(name,{}).update(rows)
            else:
                _restore(rig,original,candidate,index)
            original=None
        if not alignment:
            final,alignment=previs_actor_alignment.fit_cropped_upper_body(
                scene,camera,rig,shot,actor,evidence,first,size,initial,final)
        paired_placement=None
        if partner is not None:
            from . import previs_paired_placement
            other_rig,guides=partner
            final,paired_placement=previs_paired_placement.fit(
                scene,camera,rig,other_rig,shot,actor,guides,evidence,first,size,initial,final)
        from . import previs_composition_shift
        final, framing = previs_composition_shift.register(scene,camera,rig,shot,actor,evidence,first,size,fps,final)
        final, temporal = previs_temporal_review.refine_arms(scene,camera,rig,shot,actor,evidence,first,size,fps,final)
        final, reversal_edits = previs_temporal_review.refine_source_reversals(
            scene,camera,rig,shot,actor,evidence,first,size,fps,final)
        if reversal_edits:
            temporal = previs_temporal_review.motion_summary(
                previs_temporal_review.reversals(evidence[:,:,:2],final,fps),first,size[1])
            temporal['source_reversal_edits'] = reversal_edits
        from . import previs_palm_ground
        contact=previs_palm_ground.contact(scene,camera,rig,shot,actor,evidence,first,size,fps)
        from . import previs_grasp_pose
        grasp=previs_grasp_pose.refine(scene,camera,rig,shot,actor,evidence,size,fps)
        sleeve = False
        if not (contact or grasp) and actor.get('interaction_heads',{}).get('garment_witnesses'):
            from . import previs_interaction_sleeve
            sleeve = previs_interaction_sleeve.apply(scene,camera,rig,shot,actor,size,fps)
        if contact or grasp or sleeve:
            final,_,_=_measure(scene,camera,rig,evidence,first,size,solve=False)
        if sleeve:
            reversals = previs_temporal_review.reversals(evidence[:,:,:2],final,fps)
            temporal = previs_temporal_review.motion_summary(reversals,first,size[1])
        summary = _diagnostics(evidence,visible,first,size,before,final,temporal)
        if sleeve:
            summary['source_sleeve_occlusion'] = True
        if contact:summary['palm_ground_contact']=contact
        if grasp:summary['grasp_contact']=grasp
        summary['surface_motion']=previs_limb_texture.motion_report(shot,actor,size,evidence,final,first)
        summary['adjusted_frames'] = len({f for rows in edits.values() for f in rows})
        if alignment:
            summary['placement']=alignment
        if paired_placement:
            summary['paired_placement']=paired_placement
        if framing is not None:
            summary['camera_offset_px'] = framing
        old_speed, new_speed = _velocity_error(initial), _velocity_error(final)
        paired = np.isfinite(old_speed) & np.isfinite(new_speed)
        if paired.any():
            summary['motion'] = dict(measured_transitions=int(paired.sum()), max_allowed_regression_px=allowance,
                                     before_p95_px=round(float(np.percentile(old_speed[paired],95)),3),
                                     after_p95_px=round(float(np.percentile(new_speed[paired],95)),3),
                                     worst_regression_px=round(float(np.max(new_speed[paired]-old_speed[paired])),3))
        return summary
    finally:
        if original is not None:
            _restore(rig, original, candidate, index)
        scene.frame_set(old_frame, subframe=subframe)


def review_cast(scene, cast, path, data, retake, *, measure_only=False):
    from . import storage
    key = 'octap_previs_joint_review'
    shots = json.loads(scene.get(key, '{}')).get('shots', {}) if retake else {}
    for s in data['shots']:
        if retake is None or str(s['id']) == str(retake):
            shots[str(s['id'])] = []
    from .previs_source_joints import nested_face_guides, overlapping_identity
    from itertools import combinations
    size=(data['width'],data['height'])
    partners={}
    by_camera={}
    for item in cast:by_camera.setdefault(item[0],[]).append(item)
    for pair in by_camera.values():
        if len(pair)!=2 or len(pair[0][2].get('actors',[]))!=2:continue
        candidates=[]
        for (_,rig,shot,actor),(_,other_rig,_,other) in (pair,pair[::-1]):
            guides=nested_face_guides(shot,actor,other,size,data['fps'])
            if guides is not None and np.isfinite(guides[:,0]).sum()>=24:
                candidates.append((rig,other_rig,guides))
        if len(candidates)==1:
            rear,front,guides=candidates[0]
            partners[rear]=(front,guides)
    results={}
    # Complete the front actor first so every rear placement uses the final
    # front pose. Preserve the original actor ordering in the saved report.
    def review_order(item):
        has_garment = bool(item[3].get('interaction_heads',{}).get('garment_witnesses'))
        return has_garment, item[1] in partners
    from .previs_contact_native import protected_intervals
    for camera,rig,shot,actor in sorted(cast,key=review_order):
        contact = protected_intervals(shot, actor)
        results[rig]=fit(scene,camera,rig,shot,actor,size,data['fps'],partners.get(rig),
                         measure_only=measure_only or bool(contact))
    from . import previs_head_review
    previs_head_review.review(scene,by_camera,data,results)
    for same_shot in by_camera.values():
        for (_,left,shot,a),(_,right,_,b) in combinations(same_shot,2):
            if str(a['id'])!=str(b['id']) or not a.get('source_person_ids') or not b.get('source_person_ids'):
                continue
            overlap=overlapping_identity(shot,a,b,size,data['fps'])
            if overlap:
                for own,other in ((left,right),(right,left)):
                    results[own].setdefault('overlapping_identity_segments',[]).append(
                        dict(other_rig=other.name,**overlap))
    for _,rig,shot,actor in cast:
        segments=list(map(str,actor.get('source_person_ids',[])))
        if rig.get('octap_motionbricks_review'):
            results[rig]['motionbricks'] = json.loads(rig['octap_motionbricks_review'])
        shots[str(shot['id'])].append(dict(actor=rig.name,track=str(actor['id']),
                                          source_tracks=segments,**results[rig]))
    report = dict(schema=1, source_sha256=data.get('source_sha256'), source_frames=data['frames'],
                  scope='measured COCO limb joints on final camera and keyed FK; visual acceptance pending', shots=shots)
    records = [item for rows in shots.values() for row in rows for item in row.get('motionbricks', ())]
    from collections import Counter
    states = Counter(item.get('state', 'legacy') for item in records)
    enabled = bool(data.get('motionbricks', {}).get('enabled'))
    if not records:
        states['resource_unavailable' if not enabled else 'no_eligible_assembled_track'] = 1
    report['motionbricks'] = dict(enabled=enabled, invoked=sum(bool(x.get('invoked')) for x in records),
                                  applied=sum(bool(x.get('applied')) for x in records), states=dict(states))
    scene[key] = json.dumps(report, ensure_ascii=False, separators=(',', ':'))
    from . import previs_quality
    quality = previs_quality.store(scene,data,shots,retake)
    folder = Path(path).resolve().parent
    if folder.parent == (storage.data_root()/'jobs').resolve():
        try:
            storage.atomic_json(folder/'joint-review.json', report)
            storage.atomic_json(folder/'generation-quality.json', quality)
        except OSError:
            pass  # The editable scene also retains the measurements when its job folder is read-only.
