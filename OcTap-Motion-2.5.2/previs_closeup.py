"""Match sustained foreground close-ups to source framing and visible leg support."""
from pathlib import Path
import zipfile
import numpy as np
from .storage import read_json
from . import base_bodies, previs_portrait_framing


def _smooth(values, radius):
    pad = np.pad(values, ((radius,radius),(0,0)), mode='edge')
    window = np.lib.stride_tricks.sliding_window_view(pad, 2*radius+1, axis=0)
    return np.median(window, axis=-1)


def _folded_support_weights(visible, fps):
    """Ease each occluded leg into its support pose as landmark evidence changes."""
    # A median rejects brief false detections, but still returns a binary step.
    # Crossfade that step over a short support transition before solving the floor.
    stable = _smooth(visible.astype(float), max(1, round(.10*fps)))
    radius = max(2, round(.28*fps))
    window = np.hanning(2*radius+3)[1:-1]
    window /= window.sum()
    padded = np.pad(1.-stable, ((radius,radius),(0,0)), mode='edge')
    return np.lib.stride_tricks.sliding_window_view(padded,len(window),axis=0) @ window


def observations(shot, actor, indices, fps, *, min_seconds=1.0, include_held_edges=False):
    ids = actor.get('source_person_ids', [])
    if len(ids) != 1 or actor.get('schematic') or actor.get('support'):
        return None
    directory = Path(shot['camera']).parent.parent
    tracks = read_json(directory/'people.json', {}) or {}
    people = read_json(directory/'people-result.json', {}) or {}
    track = next((t for t in tracks.get('tracks',[]) if t['id']==ids[0]), None)
    runs = track.get('runs',[]) if track else []
    rows = [r for r in people.get('results',[]) if r.get('person_id')==ids[0] and r.get('review_data_path')]
    if len(rows)!=1 or len(runs)!=1:
        return None
    run= runs[0]
    row = rows[0]
    t = indices / fps * tracks['fps']
    box_index = np.rint(t - run['first']).astype(int)
    j = np.rint(t - row['first']).astype(int)
    held = include_held_edges and bool(actor.get('presence', {}).get('within_shot'))
    if len(j)<min_seconds*fps or not run['boxes']:
        return None
    if not held and (t.min()<run['first']-.5 or t.max()>run['end']+.5):
        return None
    box_index=np.clip(box_index,0,len(run['boxes'])-1)
    if not held and j.min() < -1:
        return None
    try:
        with np.load(Path(row['review_data_path'])/'projection-data.npz',allow_pickle=False) as a:
            kp = a['keypoints']
            if not len(kp) or kp.shape[1:]!=(17,3) or (not held and j.max()>len(kp)):return None
            kp = kp[np.clip(j,0,len(kp)-1)]
    except (OSError, KeyError, ValueError, zipfile.BadZipFile):
        return None
    box=np.array(run['boxes'])[box_index,:4]
    if not np.isfinite(box).all() or not np.isfinite(kp).all():return None
    return box,kp


def _horizontal_head_center(keypoints, usable, fps):
    """Use both visible sides when near-equal ear scores exchange the lead."""
    def weighted_x(landmarks, fallback):
        weights = np.clip((landmarks[:, :, 2] - .40) / .20, 0., 1.)
        total = weights.sum(axis=1)
        return np.divide((landmarks[:, :, 0] * weights).sum(axis=1), total,
                         out=fallback.copy(), where=total > 0)

    eyes = keypoints[:, 1:3]
    ears = keypoints[:, 3:5]
    mean_eye_x = eyes[:, :, 0].mean(axis=1)
    eye_x = weighted_x(eyes, mean_eye_x)
    ear_min = ears[:, :, 0].min(axis=1)
    ear_max = ears[:, :, 0].max(axis=1)
    interior = np.minimum(eye_x - ear_min, ear_max - eye_x)
    bilateral = np.clip(4 * interior / np.maximum(ear_max - ear_min, 1.), 0., 1.)
    stronger_left = ears[:, 0, 2] > ears[:, 1, 2]
    best_ear = np.where(stronger_left, ears[:, 0, 0], ears[:, 1, 0])
    original = .55 * mean_eye_x + .45 * best_ear
    verified = usable & (bilateral > 0) & (keypoints[:, 1:5, 2].min(axis=1) > .40)
    # A switch can correct its own uninterrupted, two-sided observation only.
    # Ease back to the original framing before a turn, crop or detection gap.
    radius = max(1, round(.40 * fps))
    weight = np.zeros(len(usable))
    runs = np.flatnonzero(np.diff(np.r_[False, verified, False])).reshape(-1, 2)
    for first, end in runs:
        changes = np.flatnonzero(np.diff(stronger_left[first:end])) + first + 1
        for change in changes:
            left, right = max(first, change - 2*radius), min(end, change + 2*radius + 1)
            frames = np.arange(left, right)
            fade = np.clip(2 - np.abs(frames - change) / radius, 0., 1.)
            if first:
                fade = np.minimum(fade, (frames - first) / radius)
            if end < len(usable):
                fade = np.minimum(fade, (end - 1 - frames) / radius)
            weight[left:right] = np.maximum(weight[left:right], fade)
    if not np.any(weight):
        return original
    ear_x = weighted_x(ears, eye_x)
    blended = .55 * eye_x + .45 * ear_x
    weight *= bilateral
    return original + weight * weight * (3 - 2*weight) * (blended - original)


def _fit_cropped_crown(box, kp, clear, rotations, rest, head_center, roots, candidate,
                       cameras, K, width, height, fps, source):
    """Fit both shoulders and the visible face when the frame clips the apparent crown."""
    from .previs_close_face_scale import _joint_offset, _pixels

    shoulders = kp[:, 5:7, :2]
    span = np.linalg.norm(shoulders[:, 0] - shoulders[:, 1], axis=1)
    measured = (clear & (box[:, 1] < .025 * height) & (kp[:, 5:7, 2].min(1) >= .70)
                & (kp[:, 1:5, 2].min(1) >= .60)
                & (kp[:, 1:5, :2] > 0).all(axis=(1, 2)) & (kp[:, 1:5, :2] < [width, height]).all(axis=(1, 2))
                & (shoulders > 0).all(axis=(1, 2)) & (shoulders < [width, height]).all(axis=(1, 2))
                & (span > .10 * width))
    minimum = max(6, .55 * fps, .60 * len(clear))
    if source is None or measured.sum() < minimum:
        return None
    center = shoulders.mean(1)
    offsets = [_joint_offset(rotations, rest, joint) for joint in (16, 17)]

    def compare(position):
        a, b = [_pixels(position + shift, cameras, K) for shift in offsets]
        width_ratio = np.linalg.norm(a - b, axis=1) / np.maximum(1., span)
        center_error = np.linalg.norm(.5 * (a + b) - center, axis=1) / np.maximum(1., span)
        return width_ratio, center_error

    before, old_error = compare(roots)
    after, new_error = compare(candidate)
    contradicted = ((before > .75) & (before < 1.25) & (after < .70)
                    & (after < before * .75) & (new_error >= old_error))
    if contradicted[measured].mean() < .80:
        return None
    # The rectangle alone does not establish whose face or shoulders it contains.
    # Source joints reject shared measurements inside a competing person's track.
    from . import previs_source_joints
    shot, actor, indices = source
    owned = previs_source_joints.observations(shot, actor, (width, height), fps)[indices, :7]
    difference = np.linalg.norm(owned[:, :, :2] - kp[:, :7, :2], axis=2)
    measured &= (owned[:, :, 2].min(1) >= .55) & (difference.max(1) < .06 * span)
    eyes = kp[:, 1:3, :2].mean(1)
    ears = kp[:, 3:5, :2].mean(1)
    ear_span = np.linalg.norm(kp[:, 3, :2] - kp[:, 4, :2], axis=1)
    face = np.column_stack((.5 * (eyes[:, 0] + ears[:, 0]),
                            .65 * eyes[:, 1] + .35 * kp[:, 0, 1] + .10 * ear_span))
    head = previs_portrait_framing._head_offset(rotations, rest, head_center)
    world = roots[:, None, :] + np.stack([*offsets, head], axis=1)
    cv_axes = np.array([1., -1., -1.])
    local = np.einsum('tnj,tji->tni', world - cameras[:, None, :3, 3], cameras[:, :3, :3]) * cv_axes
    goal = np.stack((shoulders[:, 0], shoulders[:, 1], face), axis=1)
    rays = (goal - K[:, None, :2, 2]) / K[:, None, [0, 1], [0, 1]]
    # Each measured point implies dx - ray_x * dz and dy - ray_y * dz.
    # Eliminate translation in the image plane before solving relative depth.
    delta = rays * local[:, :, 2:] - local[:, :, :2]
    ray_dev = rays - rays.mean(axis=1, keepdims=True)
    denom = (ray_dev * ray_dev).sum(axis=(1, 2))
    dz = -((delta - delta.mean(axis=1, keepdims=True)) * ray_dev).sum(axis=(1, 2)) / np.maximum(denom, 1e-8)
    translation = np.column_stack((delta.mean(1) + rays.mean(1) * dz[:, None], dz))
    use = np.flatnonzero(measured & (local[:, :, 2].min(1) > .10) & (denom > 1e-6))
    if (len(use) < minimum or use[0] != 0 or use[-1] != len(roots) - 1
            or np.max(np.diff(use)) > max(1, .35 * fps)):
        return None
    # Reserve every third measurement to check the actual interpolation across motion.
    hold = use[1:-1:3]
    train = np.delete(use, np.arange(1, len(use) - 1, 3))
    frames = np.arange(len(roots))
    delta_cv = _smooth(np.column_stack([np.interp(frames, train, v[train]) for v in translation.T]),
                       max(1, round(.07 * fps)))
    composed = roots + np.einsum('tij,tj->ti', cameras[:, :3, :3], delta_cv * cv_axes)
    span_ratio, error = compare(composed)
    face_error = np.linalg.norm(_pixels(composed + head, cameras, K) - face, axis=1)
    old_face_error = np.linalg.norm(_pixels(roots + head, cameras, K) - face, axis=1)
    improved = ((span_ratio > .75) & (span_ratio < 1.25) & (error < old_error) & (face_error < old_face_error))
    if improved[hold].mean() < .85:
        return None
    return composed


def _visible_crown(box, kp, tight, width, height, fps):
    """Continue the measured eye-to-crown distance when the top of a face exits frame."""
    top = box[:, 1].copy()
    face = kp[:, :5]
    eyes = face[:, 1:3, :2].mean(1)
    span = np.linalg.norm(face[:, 3, :2] - face[:, 4, :2], axis=1)
    eye_span = np.linalg.norm(face[:, 1, :2] - face[:, 2, :2], axis=1)
    reliable = (tight & (face[:, :, 2].min(1) >= .65)
                & (face[:, :, :2] > 0).all(axis=(1, 2))
                & (face[:, :, :2] < [width, height]).all(axis=(1, 2))
                & (span > .12 * height) & (eye_span > .24 * span) & (eye_span < .56 * span))
    for first, end in np.flatnonzero(np.diff(np.r_[False, reliable, False])).reshape(-1, 2):
        local = np.arange(first, end)
        clipped = top[local] <= .025 * height
        for start, stop in np.flatnonzero(np.diff(np.r_[False, clipped, False])).reshape(-1, 2):
            crop = local[start:stop]
            if len(crop) < max(3, .18 * fps):
                continue
            # Only calibrate on the adjacent uninterrupted part of the same face.
            # Either side may show the crown first, including a subject leaving a close-up.
            left = start
            while left > 0 and not clipped[left-1] and start-left < fps:
                left -= 1
            right = stop
            while right < len(local) and not clipped[right] and right-stop < fps:
                right += 1
            ref = np.r_[local[left:start], local[stop:right]]
            if len(ref) < max(6, .35 * fps):
                continue
            ratio = (eyes[ref, 1] - top[ref]) / span[ref]
            scale = np.median(ratio)
            if not .45 < scale < 1.45 or np.quantile(abs(ratio-scale), .8) > .12 * scale:
                continue
            expected = eyes[crop, 1] - scale * span[crop]
            if np.min(expected) >= -.06 * height:
                continue
            # A turn into profile invalidates the reference facial proportions.
            shape = eye_span / np.maximum(span, 1.)
            same_view = abs(shape[crop] - np.median(shape[ref])) < .09
            if same_view.all():
                top[crop] = np.minimum(top[crop], expected)
    return top


def fit(rig, rotations, roots, observed, cameras, K, width, height, fps, *, source=None):
    rotations, candidate, target = _fit_face(rig, rotations, roots, observed, cameras, K,
                                            width, height, fps, source=source)
    if (source is None or observed is None or rig.get('octap_custom_character')
            or rig.get('octap_folded_support_reference_samples') or rig.get('octap_closeup_measured_shoulders')):
        return rotations, candidate, target
    from . import previs_cropped_back
    if not previs_cropped_back.eligible(*source[:2]):
        return rotations, candidate, target
    rest = np.array([rig.data.bones[n].head_local[:] for n in base_bodies.NAMES]) @ base_bodies.MODEL_TO_BODY
    result = previs_cropped_back.fit(*observed, rotations, rest, candidate, cameras, K,
                                     (width, height), fps, source)
    if result is None:
        return rotations, candidate, target
    composed, samples = result
    rig['octap_cropped_back_shoulder_samples'] = samples
    if 'octap_closeup_face_samples' in rig:
        del rig['octap_closeup_face_samples']
    return rotations, composed, _measured_head_target(rig, rotations, composed, cameras, K)


def _measured_head_target(rig, rotations, roots, cameras, K):
    envelope = head_camera_points(rig, rotations, roots, cameras)
    if envelope is not None:
        depth = -envelope[:, :, 2]
        if np.all(depth > .05):
            upper = (K[:, None, 1, 2] - K[:, None, 1, 1] * envelope[:, :, 1] / depth).min(1)
            return upper, np.ones(len(upper))
    return None


def _fit_face(rig, rotations, roots, observed, cameras, K, width, height, fps, *, source=None):
    if observed is None:return rotations,roots,None
    box,kp=observed
    tight=(box[:,3]>.91*height)&(box[:,2]-box[:,0]>.34*width)
    if tight.mean()<.63:return rotations,roots,None
    top = box[:, 1]
    if source is not None and source[0].get('framing_actor_count', len(source[0]['actors'])) == 1 and not rig.get('octap_custom_character'):
        top = _visible_crown(box, kp, tight, width, height, fps)
    eyes=kp[:,1:3,:2].mean(1)
    eye_y=eyes[:,1]
    face=(kp[:,1:3,2].max(1)>.59)&(kp[:,0,2]>.57)
    clear=tight & face & (eye_y-top>.10*height)&(eye_y-top<.59*height)
    clear &= ((eye_y>.09*height)|(top<0))&(eye_y<height*.88)
    good=np.flatnonzero(clear)
    if len(good)<max(5,.20*len(clear)):return rotations,roots,None
    # Require a sustained folded support in the actual track and reject a visible
    # extended leg. Carry that actor's observed leg pose through cropped intervals.
    hip=kp[:,11:13];knee=kp[:,13:15];ankle=kp[:,15:17]
    seen=(knee[:,:,2]>.28)&(ankle[:,:,2]>.27)&(knee[:,:,1]<.96*height)&(ankle[:,:,1]<.97*height)
    folded=seen & (knee[:,:,1]>hip[:,:,1]+.04*height) & (knee[:,:,1]>ankle[:,:,1]+.10*height)
    extended=seen & (ankle[:,:,1]>hip[:,:,1]+.42*height)&(ankle[:,:,2]>.55)
    anchors=np.flatnonzero(folded.any(1)&tight)
    rotations=rotations.copy()
    if len(anchors)>.6*fps and extended.any(1).sum()<.15*fps:
        ref=anchors[len(anchors)//2]
        from mathutils import Matrix
        weights=_folded_support_weights(folded, fps)
        for side, leg in enumerate(((1,4,7,10),(2,5,8,11))):
            offset=rotations[ref,0].T @ rotations[ref,list(leg)]
            for i in np.flatnonzero(weights[:,side]):
                for j,m in zip(leg,offset):
                    a=Matrix(rotations[i,j]).to_quaternion()
                    b=Matrix(rotations[i,0]@m).to_quaternion()
                    rotations[i,j]=np.array(a.slerp(b,float(weights[i,side])*.83).to_matrix())
        rig['octap_folded_support_reference_samples']=len(anchors)
    # The upper detection edge and eye line measure the head even in profile.
    # Fit the actual mesh rather than moving the scene camera or the second actor.
    head_height=np.clip((eye_y-top)*1.72,.12*height,.82*height)
    landmarks = kp[:, 1:5, :2]
    in_frame = ((landmarks >= 0) & (landmarks < [width, height])).all(axis=(1, 2))
    center_x = _horizontal_head_center(kp, clear & in_frame, fps)
    center_y=top+head_height*.5
    measured=np.stack((center_x,center_y,head_height),axis=1)
    reference=np.stack([np.interp(np.arange(len(kp)),good,row[good]) for row in measured.T],1)
    reference=_smooth(reference,max(1,round(.09*fps)))
    head_mesh=next(o for o in rig.children if o.type=='MESH')
    group=head_mesh.vertex_groups['head'].index
    z=[v.co.z for v in head_mesh.data.vertices if any(w.group==group and w.weight>.5 for w in v.groups)]
    rest=np.array([rig.data.bones[n].head_local[:] for n in base_bodies.NAMES])@base_bodies.MODEL_TO_BODY
    center=np.array(rig['octap_previs_head_center'])@base_bodies.MODEL_TO_BODY
    target=previs_portrait_framing.frame_roots(rotations,rest,center,np.ptp(z),reference,cameras,K)
    # Interpolate camera-space offsets over an occlusion. This preserves the
    # observed camera pan when it deliberately leaves the subject's head.
    offset=np.einsum('tji,tj->ti',cameras[:,:3,:3],target-roots)
    offset=np.stack([np.interp(np.arange(len(kp)),good,row[good]) for row in offset.T],1)
    offset=_smooth(offset,max(1,round(.12*fps)))
    positions=np.arange(len(kp))
    nearest=np.searchsorted(good,positions)
    distance=np.minimum(abs(positions-good[np.maximum(0,nearest-1)]),
                        abs(positions-good[np.minimum(nearest,len(good)-1)]))
    retain=np.clip(1-distance/max(1,.48*fps),0,1)
    offset*= (retain*retain*(3-2*retain))[:,None]
    candidate=roots+np.einsum('tij,tj->ti',cameras[:,:3,:3],offset)
    if source is not None and not rig.get('octap_custom_character'):
        composed = _fit_cropped_crown(box, kp, clear, rotations, rest, center, roots, candidate,
                                      cameras, K, width, height, fps, source)
        if composed is not None:
            rig['octap_closeup_measured_shoulders'] = True
            # Grounding runs after this fit. Preserve the measured mesh silhouette
            # through the same head-protection step as other facial observations.
            return rotations, composed, _measured_head_target(rig, rotations, composed, cameras, K)
    rig['octap_closeup_face_samples']=len(good)
    top=_smooth(np.interp(positions,good,top[good])[:,None],max(1,round(.05*fps)))[:,0]
    return rotations,candidate,(top,retain*retain*(3-2*retain))

def head_camera_points(rig,rotations,roots,cameras):
    mesh=next(o for o in rig.children if o.type=='MESH')
    group=mesh.vertex_groups['head'].index
    verts=np.array([v.co[:] for v in mesh.data.vertices if any(g.group==group and g.weight>.9 for g in v.groups)])
    if not len(verts):return None
    rest=np.array([rig.data.bones[n].head_local[:] for n in base_bodies.NAMES])@base_bodies.MODEL_TO_BODY
    head=roots+previs_portrait_framing._head_offset(rotations,rest,rest[15])
    p=head[:,None]+np.einsum('tij,vj->tvi',rotations[:,15],verts@base_bodies.MODEL_TO_BODY-rest[15])
    return np.einsum('tvi,tij->tvj',p-cameras[:,None,:3,3],cameras[:,:3,:3])


def restore_visible_head(rig, rotations, roots, cameras, K, observed, width, height, fps):
    """Recover a narrow waist-up crop when the solved head is persistently above frame."""
    if observed is None or len(observed[0]) != len(roots):
        return roots, 0
    boxes, pose = observed
    points = pose[:, :, :2]
    valid = ((pose[:, :, 2] >= .58) & (points > 0).all(2)
             & (points < [width, height]).all(2))
    eyes = points[:, 1:3].mean(1)
    ears = points[:, 3:5].mean(1)
    ear_width = np.linalg.norm(points[:, 3] - points[:, 4], axis=1)
    crop_width = boxes[:, 2] - boxes[:, 0]
    eye_clearance = eyes[:, 1] - boxes[:, 1]
    good = ((valid[:, :7].sum(1) == 7) & (crop_width > .12 * width)
            & (crop_width < .28 * width) & (boxes[:, 3] > .94 * height)
            & (eye_clearance > .045 * height) & (eye_clearance < .23 * height)
            & (ear_width > .035 * width) & (ear_width < .13 * width)
            & (np.abs(ears[:, 0] - eyes[:, 0]) < .23 * ear_width)
            & ~valid[:, 13:].any(1))
    indices = np.flatnonzero(good)
    if (len(indices) < max(round(.55 * fps), .58 * len(good))
            or np.max(np.diff(indices), initial=0) > .55 * fps):
        return roots, 0
    vertices = head_camera_points(rig, rotations, roots, cameras)
    if vertices is None or np.min(-vertices[indices, :, 2]) <= .05:
        return roots, 0

    def projected(local):
        z = np.maximum(-local[:, :, 2], .05)
        x = K[:, None, 0, 0] * local[:, :, 0] / z + K[:, None, 0, 2]
        y = K[:, None, 1, 2] - K[:, None, 1, 1] * local[:, :, 1] / z
        return np.column_stack(((x.min(1) + x.max(1)) * .5, (y.min(1) + y.max(1)) * .5,
                                x.max(1) - x.min(1)))

    before = projected(vertices)
    if np.mean(before[indices, 1] < 0) < .80:
        return roots, 0
    target = np.column_stack((.55 * eyes[:, 0] + .45 * ears[:, 0],
                              boxes[:, 1] + .87 * eye_clearance, 1.12 * ear_width))
    frames = np.arange(len(roots))
    train = np.delete(indices, np.arange(1,len(indices),3))
    desired = _smooth(np.column_stack([np.interp(frames, train, v[train]) for v in target.T]),
                      max(1, round(.10 * fps)))
    center = vertices.mean(1)
    depth = -center[:, 2] * np.clip(before[:, 2] / desired[:, 2], .70, 1.70)
    # A head-only dolly can reveal boots where the source is cropped at the
    # thighs. Use credible in-frame hips to preserve the apparent torso scale.
    hips = points[:, 11:13, 1].mean(1)
    torso = train[valid[train, 11:13].all(1)
                  & (hips[train]-target[train, 1] > .32*height)
                  & (hips[train] < .97*height)]
    if len(torso) >= .45 * len(train):
        hips = np.interp(frames, torso, hips[torso])
        root_local = np.einsum('ti,tij->tj',roots-cameras[:, :3, 3],cameras[:, :3, :3])
        difference = root_local - center
        hip_ray = (K[:, 1, 2] - hips) / K[:, 1, 1]
        gap = np.maximum(.20*height, hips-desired[:, 1]) / K[:, 1, 1]
        torso_depth = -(difference[:, 1] + hip_ray*difference[:, 2]) / gap
        torso_depth = _smooth(np.clip(torso_depth, depth/1.34, depth)[:, None],
                              max(1, round(.10*fps)))[:, 0]
        depth = .23*depth + .77*torso_depth
    xy = (desired[:, :2] - K[:, :2, 2]) / K[:, [0, 1], [0, 1]]
    local_offset = np.column_stack((xy * depth[:, None], depth)) * [1., -1., -1.] - center
    candidate = roots + np.einsum('tij,tj->ti', cameras[:, :3, :3], local_offset)
    score = projected(vertices + local_offset[:, None, :])
    test = indices[1::3]
    error = lambda p: np.linalg.norm(p[test, :2] - target[test, :2], axis=1)
    if (np.median(error(score)) > .045 * height or np.max(error(score)) > .10 * height
            or np.median(error(score)) >= .5 * np.median(error(before))):
        return roots, 0
    return candidate, len(indices)


def protect_head(rig,rotations,roots,cameras,K,target):
    """Keep the measured upper silhouette after ground and support corrections."""
    if target is None:return roots
    top,weight=target
    local=head_camera_points(rig,rotations,roots,cameras)
    if local is None:return roots
    depth=-local[:,:,2]
    delta=(((K[:,1,2]-top)/K[:,1,1])[:,None]*depth-local[:,:,1]).min(1)
    weight=np.where(depth.min(1)>.05,weight,0.)
    return roots+cameras[:,:3,1]*(delta*weight)[:,None]



def entry_roots(rig, rotations, roots, cameras, intrinsics, bounds, width, height, kind):
    """Fit the visible edges of the character to a measured partial silhouette."""
    if rig.get('octap_previs_character_family')=='BLOCK':
        mesh=next(o for o in rig.children if o.type=='MESH')
        weights=np.array([max(v.groups,key=lambda g:g.weight).group for v in mesh.data.vertices])
        groups={g.index:g.name for g in mesh.vertex_groups}
        verts=np.array([v.co[:] for v in mesh.data.vertices])@base_bodies.MODEL_TO_BODY
    else:
        body=base_bodies.data()
        # Sample the standard body envelope for skin with additional unmapped bones.
        verts=body['vertices'][int(kind[-1])-1,::4]@base_bodies.MODEL_TO_BODY
        weights=np.argmax(body['weights'][::4],axis=1)
        groups=dict(enumerate(base_bodies.NAMES))
    rest=np.array([rig.data.bones[n].head_local[:] for n in base_bodies.NAMES])@base_bodies.MODEL_TO_BODY
    from .previs_geometry import PARENTS
    joints=np.zeros_like(rotations[:,:,:,0])
    for j in range(1,24):
        p=PARENTS[j]
        joints[:,j]=joints[:,p]+rotations[:,p]@(rest[j]-rest[p])
    posed=np.zeros((len(roots),len(verts),3))
    for group,name in groups.items():
        if name not in base_bodies.NAMES:continue
        j=base_bodies.NAMES.index(name)
        selected=weights==group
        posed[:,selected]=joints[:,j,None]+np.einsum('tij,vj->tvi',rotations[:,j],verts[selected]-rest[j])
    result=roots.copy()
    previous_depth=None
    for i in reversed(range(len(roots))):
        camera=cameras[i];K=intrinsics[i]
        x0,y0,x1,y1=bounds[i]
        local=posed[i]@camera[:3,:3]*[1,-1,-1]
        span=np.ptp(local,axis=0)
        clipped=x0<.015*width or x1>.985*width
        depth=K[0,0]*span[0]/max(.12*width,x1-x0)
        if y0>.015*height:
            depth=K[1,1]*span[1]/max(.15*height,y1-y0)
        if clipped and previous_depth is not None:depth=previous_depth
        depth=max(.42-local[:,2].min(),min(25.,depth))
        previous_depth=depth
        # Match the visible side and the lowest garment edge. When the actor
        # enters through a side, their centre may legitimately be off screen.
        z=local[:,2]+depth
        def left(x):return np.max((x-K[0,2])/K[0,0]*z-local[:,0])
        def right(x):return np.min((x-K[0,2])/K[0,0]*z-local[:,0])
        u=left(x0) if x1>.985*width else right(x1) if x0<.015*width else (left(x0)+right(x1))*.5
        v=np.min((y1-K[1,2])/K[1,1]*z-local[:,1])
        result[i]=camera[:3,3]+camera[:3,:3]@(np.array([u,v,depth])*[1,-1,-1])
    return result
