"""Reconstruct the framing of a large, rising frontal face from its own landmarks."""
from pathlib import Path
import pickle

import numpy as np

try:
    from . import previs_geometry as geom
except ImportError:
    import previs_geometry as geom


def face_track(observations, frames, boxes, size, fps, *, extreme=False):
    """Return head centre, projected width and roll for an observed bottom-edge entry."""
    from scipy.ndimage import gaussian_filter1d

    width, height = size
    nose, left, right, ear_l, ear_r = observations[:, :5].transpose(1, 0, 2)
    ears = ear_l[:, 0] - ear_r[:, 0]
    eyes = left[:, :2] - right[:, :2]
    eye_mid = (left[:, :2] + right[:, :2]) * .5
    head_mid = np.column_stack(((ear_l[:, 0] + ear_r[:, 0]) * .5,
                                eye_mid[:, 1] + ears * .13))
    valid = ((observations[:, :5, 2].min(1) >= .59)
             & (ears > width * .23) & (eyes[:, 0] > ears * .27)
             & (eyes[:, 0] < ears * .55) & (abs(eyes[:, 1]) < ears * .12)
             & (abs(nose[:, 0] - head_mid[:, 0]) < ears * .19)
             & (boxes[:, 3] > height * .88)
             & (head_mid[:, 0] >= boxes[:, 0]) & (head_mid[:, 0] <= boxes[:, 2])
             & (eye_mid[:, 1] >= boxes[:, 1] - height * .04)
             & (eye_mid[:, 1] <= height * 1.1))
    # A confidently visible hand or lower body needs its own measured pose.
    body = observations[:, [9, 10, 13, 14, 15, 16]]
    body_visible = ((body[:, :, 2] >= .55) & (body[:, :, 1] > 0)
                    & (body[:, :, 1] < height) & (body[:, :, 0] > 0) & (body[:, :, 0] < width))
    good = np.flatnonzero(valid)
    if (len(good) < max(.65 * len(frames), fps * .55) or np.any(body_visible.sum(0) > .15 * fps)
            or np.any(np.diff(good) > .24 * fps) or good[0] > .48 * fps
            or good[-1] < len(frames) - 1 - .12 * fps):
        return None
    lead = good[:max(3, round(.2 * fps))]
    tail = good[-max(3, round(.3 * fps)):]
    if extreme:
        # Two well-separated eyes must be inside a persistent, single face
        # that dominates the actual frame. Border-clipped limbs are not cues.
        eyes_inside=((left[:,:2]>0)&(left[:,:2]<[width,height])&
                     (right[:,:2]>0)&(right[:,:2]<[width,height])).all(axis=1)
        clear=valid&eyes_inside&(np.linalg.norm(eyes,axis=1)>.25*width)
        torso=observations[:,[5,6,11,12]]
        torso_seen=(torso[:,:,2]>.52)&(torso[:,:,0]>0)&(torso[:,:,0]<width)&(torso[:,:,1]>0)&(torso[:,:,1]<height)
        if not clear[0] or not clear[-1] or clear.mean()<.9 or (torso_seen.sum(1)>=2).mean()>.1:return None
    elif (head_mid[lead, 1].mean() < .70 * height
          or head_mid[lead, 1].mean() - head_mid[tail, 1].mean() < .31 * height):
        return None
    # Camera-space head size and width come from both ears, independent of the
    # model silhouette. Before the eyes enter, continue the observed rising
    # motion over at most half a second, avoiding an unrelated background face.
    controls = np.column_stack((head_mid, ears * 1.09,
                                np.arctan2(eyes[:, 1], eyes[:, 0]),
                                np.clip((nose[:, 0] - eye_mid[:, 0]) / ears * 2.4, -.35, .35)))
    series = np.stack([np.interp(frames, frames[good], row[good]) for row in controls.T], axis=1)
    first = good[0]
    velocity = np.median(np.diff(controls[lead, :2], axis=0) / np.diff(frames[lead])[:, None], axis=0)
    if first and -.14 * height <= velocity[1] <= -.006 * height:
        series[:first, :2] += (frames[:first] - frames[first])[:, None] * velocity
    elif first:
        return None
    return gaussian_filter1d(series, max(.55, fps * .035), axis=0, mode='nearest')


def _head_offset(rotations, rest, center):
    offset = np.einsum('tij,j->ti', rotations[:, 15], center - rest[15])
    j = 15
    while j:
        parent = geom.PARENTS[j]
        offset += np.einsum('tij,j->ti', rotations[:, parent], rest[j] - rest[parent])
        j = parent
    return offset


def frame_roots(rotations, rest, center, physical_width, observed, cameras, intrinsics):
    """Place the actual rig's head at the observed screen bearing and scale."""
    depth = intrinsics[:, 0, 0] * physical_width / observed[:, 2]
    xy = (observed[:, :2] - intrinsics[:, :2, 2]) / intrinsics[:, [0, 1], [0, 1]]
    target = np.column_stack((xy * depth[:, None], depth)) * [1., -1., -1.]
    world = np.einsum('tij,tj->ti', cameras[:, :3, :3], target) + cameras[:, :3, 3]
    return world - _head_offset(rotations, rest, center)


def edge_profile(points, boxes, height, fps=30):
    """Measure a side-on head from the actor's crown, eyes and facing direction."""
    from scipy.ndimage import median_filter
    boxes=np.asarray(boxes)
    if boxes.shape!=(len(points),4) or not np.isfinite(boxes).all():
        return None
    nose=points[:,0]
    if np.any(points[:,13:17,2]>=.65):
        return None
    eye,ear=max(((1,3),(2,4)),key=lambda pair:np.minimum(
        points[:,pair[0],2],points[:,pair[1],2]).sum())
    eye,ear=points[:,eye],points[:,ear]
    face=nose[:,0]-ear[:,0]
    side=(ear[:,2]>=.65)&(eye[:,2]>=.65)&(abs(face)>.045*height)
    if side.sum()<max(4,.45*len(points)) or abs(np.mean(np.sign(face[side])))<.9:
        return None
    direction=np.sign(np.median(face[side]))
    crown=boxes[:,1]
    upper_face=eye[:,1]-crown
    reliable=((nose[:,2]>=.65)&(eye[:,2]>=.65)&(upper_face>.13*height)&
              (upper_face<.44*height)&(boxes[:,3]>.90*height))
    good=np.flatnonzero(reliable)
    if (len(good)<.85*len(points) or good[0]!=0 or good[-1]!=len(points)-1 or
            np.any(np.diff(good)>max(2,.15*fps))):
        return None
    # The round proxy has one diameter for a taller, narrower human head.
    # Use the measured crown-to-eye distance and keep its leading outline
    # within the actual person box as the camera uncovers the profile.
    span=1.45*upper_face
    front=nose[:,0]+direction*.08*span
    front=np.minimum(front,boxes[:,2]) if direction>0 else np.maximum(front,boxes[:,0])
    target=np.column_stack((front-direction*.5*span,crown+.55*span,span))
    return median_filter(np.column_stack([np.interp(np.arange(len(points)),good,col[good])
                                         for col in target.T]),size=(3,1),mode='nearest')


def _rest_offscreen_arms(rotations, reference, rest):
    from scipy.spatial.transform import Rotation
    for shoulder, elbow, hand in ((16, 18, 20), (17, 19, 21)):
        for joint, child, outward in ((shoulder, elbow, .23), (elbow, hand, .07)):
            arm = rest[child] - rest[joint]
            goal = np.array([np.sign(arm[0]) * outward, -1., .05])
            neutral = Rotation.align_vectors([goal / np.linalg.norm(goal)], [arm / np.linalg.norm(arm)])[0].as_matrix()
            rotations[:, joint] = reference @ neutral
        rotations[:, hand] = rotations[:, elbow]
        rotations[:, hand + 2] = rotations[:, elbow]


def profile_framing(shot, actor, archive, boxes, cameras, intrinsics, size, fps):
    """Frame a short profile shot when the body solve made a measured face tiny."""
    from scipy.ndimage import median_filter
    from scipy.spatial.transform import Rotation
    try:from .previs_source_joints import observations
    except ImportError:from previs_source_joints import observations
    count=len(cameras)
    if (not 6<=count<=round(1.5*fps) or actor.get('schematic') or
            not np.array_equal(archive['indices'],np.arange(count)) or not np.isfinite(boxes).all()):
        return None
    width,height=size
    cropped=(boxes[:,1]<.12*height)&(boxes[:,3]>.85*height)&((boxes[:,2]-boxes[:,0])>.30*width)
    if cropped.mean()<.85:return None
    points=observations(shot,actor,size,fps)
    # One ear must stay separated from the eye and lie behind it as viewed
    # from the nose. Ambiguous far-ear and offscreen limb estimates do not
    # establish head scale.
    nose=points[:,0]
    side=max(((1,3),(2,4)),key=lambda ids:np.minimum(points[:,ids[0],2],points[:,ids[1],2]).sum())
    eye,ear=points[:,side[0]],points[:,side[1]]
    horizontal=ear[:,0]-eye[:,0]
    visible=(np.minimum(eye[:,2],ear[:,2])>=.65)&(nose[:,2]>=.60)
    profile=(visible&(abs(horizontal)>.23*height)&
             (abs(ear[:,1]-eye[:,1])<abs(horizontal)*.45)&
             ((eye[:,0]-nose[:,0])*np.sign(horizontal)>-.04*height))
    good=np.flatnonzero(profile)
    if (len(good)<max(4,np.ceil(.36*count)) or np.any(np.diff(good)>.20*fps) or
            np.abs(np.mean(np.sign(horizontal[good])))<.95 or
            np.any((points[:,7:17,2]>=.65).sum(axis=0)>=max(2,.12*count))):
        return None
    span=float(np.median(abs(horizontal[good]))*2.0)
    if span<.65*height:return None
    with np.load(Path(__file__).with_name('base-bodies.npz')) as bodies:
        kind=int(actor['kind'][-1])-1
        rest=bodies['joints'][kind]@geom.MODEL_TO_BODY
        head=bodies['vertices'][kind,bodies['weights'][:,15]>.5]@geom.MODEL_TO_BODY
    rotations=archive['world_rotations']
    world=archive['root_positions']+_head_offset(rotations,rest,head.mean(0))
    depth=-np.einsum('ti,ti->t',world-cameras[:,:3,3],cameras[:,:3,2])
    projected=intrinsics[:,0,0]*np.ptp(head[:,0])/np.maximum(depth,.001)
    if np.median(projected)>.42*span:return None
    # A turn away foreshortens the eye-to-ear distance. Track the measured
    # box translation after the profile disappears, keeping its head scale.
    fraction=((eye[good,:2]*.30+ear[good,:2]*.70)-boxes[good,:2])/(boxes[good,2:]-boxes[good,:2])
    centre=boxes[:,:2]+np.median(fraction,axis=0)*(boxes[:,2:]-boxes[:,:2])
    centre=median_filter(centre,size=(3,1),mode='nearest')
    observed=np.column_stack((centre,np.full(count,span)))
    result={key:archive[key] for key in archive.files}
    result.pop('block_root_positions',None)
    result.pop('block_rotations',None)
    # No elbow, wrist, hip or knee has sustained measurements here. Keep
    # speculative hands away from the lens and orient the same rig by the
    # sighted side. Depth/scale are solved separately from perspective yaw.
    facing=-np.sign(np.median(horizontal[good]))
    basis=cameras[:,:3,:3]@Rotation.from_euler('y',facing*.65).as_matrix()
    rotations=(basis@rotations[:,0].transpose(0,2,1))[:,None]@rotations
    rotations[:,[0,3,6,9,12,13,14]]=basis[:,None]
    offsets=np.interp(np.arange(count),np.flatnonzero(visible),abs(horizontal[visible]))
    ratio=np.clip(median_filter(offsets,size=3,mode='nearest')/(span*.5),0.,1.)
    yaw=facing*(1.10+.72*(1-ratio))
    rotations[:,15]=cameras[:,:3,:3]@Rotation.from_euler('y',yaw[:,None]).as_matrix()
    _rest_offscreen_arms(rotations,basis,rest)
    result['world_rotations']=rotations
    result['root_positions']=frame_roots(rotations,rest,head.mean(0),np.ptp(head[:,0]),observed,cameras,intrinsics)
    result['portrait_framing']=observed
    return result


def rig_roots(rig, kind, rotations, observed, cameras, intrinsics, *, measured_eyes=None):
    from . import base_bodies
    rest = np.array([rig.data.bones[n].head_local[:] for n in base_bodies.NAMES]) @ geom.MODEL_TO_BODY
    if 'octap_previs_head_width' in rig:
        center = np.array(rig['octap_previs_head_center']) @ geom.MODEL_TO_BODY
        width = float(rig['octap_previs_head_width'])
        mesh = next(o for o in rig.children if o.type == 'MESH')
        group = mesh.vertex_groups['head'].index
        z = [v.co.z for v in mesh.data.vertices
             if any(w.group == group and w.weight > .5 for w in v.groups)]
        height = np.ptp(z)
    else:
        bodies = base_bodies.data()
        vertices = bodies['vertices'][int(kind[-1])-1, bodies['weights'][:, 15] > .5] @ geom.MODEL_TO_BODY
        center, width = vertices.mean(0), np.ptp(vertices[:, 0])
        height = np.ptp(vertices[:, 1])
    # Fit both dimensions of a human head. Stylised heads may be unusually
    # round or elongated; fitting width alone crops the Bot's entire chin.
    projected_width = max(width, height / 1.27)
    fitted = observed.copy()
    entry = np.clip(observed[:, 1] / np.maximum(1., 2 * intrinsics[:, 1, 2]) - .40, 0., 1.)
    fitted[:, 1] -= observed[:, 2] * (.045 + entry * (.12 + .5 * max(0., 1.27 - height/width)))
    roots=frame_roots(rotations, rest, center, projected_width, fitted, cameras, intrinsics)
    if measured_eyes is not None and rig.get('octap_block_preset')=='REFERENCE' and 'octap_previs_head_width' in rig:
        # Material slot 1 contains the factory mesh's pale details. Its head
        # faces identify the actual eye panel regardless of character colour.
        head_vertices={v.index for v in mesh.data.vertices if any(w.group==group and w.weight>.5 for w in v.groups)}
        panel={i for p in mesh.data.polygons if p.material_index==1 and all(i in head_vertices for i in p.vertices)
               for i in p.vertices}
        if panel:
            eye_center=np.mean([mesh.data.vertices[i].co[:] for i in sorted(panel)],axis=0)@geom.MODEL_TO_BODY
            eye_world=roots+_head_offset(rotations,rest,eye_center)
            axes=cameras[:,:3,:3]
            eye_camera=np.einsum('tji,tj->ti',axes,eye_world-cameras[:,:3,3])
            target=(measured_eyes-intrinsics[:,:2,2])/intrinsics[:,[0,1],[0,1]]
            offset=target*(-eye_camera[:,2,None])*[1.,-1.]-eye_camera[:,:2]
            roots+=np.einsum('tij,tj->ti',axes[:,:,:2],offset)
    return roots


def fit_held_entry(rig, kind, actor, indices, rotations, roots, cameras, intrinsics):
    """Align only the already-visible prefix; retain the incoming solve at its first observation."""
    record = actor['dark_face_entry']
    held = actor.get('presence',{}).get('within_shot',{}).get('previous_range',[])
    first,entry = record['first'],record['entry']
    if not held or held[0]!=entry or not first<indices[0]<entry:
        return roots
    take = np.flatnonzero((indices>first)&(indices<=entry))
    if len(take)<2 or indices[take[-1]]!=entry:return roots
    framing = np.asarray(record['framing'])[indices[take]-first]
    fitted = rig_roots(rig,kind,rotations[take],framing,cameras[take],intrinsics[take])
    progress = (indices[take]-first)/(entry-first)
    fitted += progress[:,None]*(roots[take[-1]]-fitted[-1])
    result = roots.copy()
    result[take[:-1]] = fitted[:-1]
    return result


def low_light_face(path, indices, fps, size):
    """Locate only the visible frontal head within its accepted dark partial track."""
    width, height = size
    if not Path(path).is_file() or not len(indices):
        return None
    with np.load(path, allow_pickle=False) as record:
        poses = record['keypoints']
        sample = np.rint(np.asarray(indices)*30/fps).astype(int)
        if sample[0] < 0 or sample[-1] >= len(poses):
            return None
        points = poses[sample]
    nose, left, right = points[:, :3].transpose(1,0,2)
    eyes = (left[:, :2]+right[:, :2])*.5
    span = np.linalg.norm(left[:, :2]-right[:, :2], axis=1)
    eye_vector = left[:, :2]-right[:, :2]
    good = ((np.minimum(left[:, 2], right[:, 2]) >= .30) & (nose[:, 2] >= .25)
            & (span >= max(6., .032*height)) & (span <= .23*width)
            & (eye_vector[:, 0] > .68*span)
            & (np.linalg.norm(nose[:, :2]-eyes, axis=1) < 1.3*span))
    valid = np.flatnonzero(good)
    if (len(valid) < max(4,.35*len(sample)) or np.max(np.diff(valid), initial=0) > .36*fps
            or valid[0] > .18*fps or len(sample)-1-valid[-1] > .18*fps
            or np.count_nonzero(points[:, 13:17, 2] >= .45) > .3*len(sample)):
        return None
    target = np.column_stack((eyes, 2.55*span, np.arctan2(eye_vector[:, 1], eye_vector[:, 0])))
    resolved = np.column_stack([np.interp(np.arange(len(sample)), valid, v[valid]) for v in target.T])
    radius = max(1, round(.08*fps))
    # The subject's measured motion is retained; single-frame size jumps from
    # a barely visible eye cannot change the camera-relative scale.
    window = np.lib.stride_tricks.sliding_window_view(
        np.pad(resolved, ((radius,radius),(0,0)), mode='edge'), 2*radius+1, axis=0)
    held = []
    for side, elbow, wrist, knee, ankle in ((0,7,9,13,15), (1,8,10,14,16)):
        if np.count_nonzero(np.max(points[:, [elbow,wrist], 2], axis=1) >= .35) < 2:
            held.append(('arm', side))
        if not np.any(points[:, [knee,ankle], 2] >= .40):
            held.append(('leg', side))
    head_only = len(held) == 4 and np.mean(points[:,5:7,2].min(axis=1) >= .40) < .2
    return np.median(window, axis=-1), held, head_only


def hold_unseen_limbs(rig, rotations, held, head_only, cameras, face):
    """Hold an unobserved limb in its relaxed local pose throughout the cut."""
    from mathutils import Vector
    from . import base_bodies

    if not held:
        return rotations
    posed = rotations.copy()
    rest = np.array([rig.data.bones[n].head_local[:] for n in base_bodies.NAMES]) @ geom.MODEL_TO_BODY
    if head_only:
        # With only a frontal face, the full-body estimator may pitch the
        # entire figure on a diagonal. Retain the observed head roll on a
        # gravity-aligned rest body instead of animating that unconstrained lean.
        forward = cameras[:, :3, 2].copy()
        forward[:, 2] = 0.
        length = np.linalg.norm(forward, axis=1)
        if np.all(length > .15):
            forward /= length[:, None]
            up = np.tile([0.,0.,1.], (len(forward),1))
            basis = np.stack((np.cross(up,forward), up, forward), axis=-1)
            posed[:, [0,3,6,9,12]] = basis[:, None]
            roll = np.repeat(np.eye(3)[None], len(face), axis=0)
            cosine, sine = np.cos(face[:,3]), np.sin(face[:,3])
            roll[:,0,0] = roll[:,1,1] = cosine
            roll[:,0,1], roll[:,1,0] = sine, -sine
            posed[:,15] = basis @ roll
    for part, side in held:
        if part == 'leg':
            posed[:, [1+side,4+side,7+side,10+side]] = posed[:, 0, None]
            continue
        basis = posed[:, 9]
        posed[:, 13+side] = basis
        for joint, child, outward in ((16+side,18+side,.23), (18+side,20+side,.07)):
            bone = rest[child]-rest[joint]
            relaxed = Vector((np.sign(bone[0])*outward,-1.,.06))
            correction = np.array(Vector(bone).rotation_difference(relaxed).to_matrix())
            posed[:, joint] = basis @ correction
        posed[:, 20+side] = posed[:, 22+side] = posed[:, 18+side]
    return posed


def restore(archive, actor, track, boxes, cameras, intrinsics, fps, size, detector_fps, *, extreme=False):
    from scipy.spatial.transform import Rotation
    try:
        from . import motion_smplx
    except ImportError:
        import motion_smplx

    ix = archive['indices']
    duration=.55 if extreme else .8
    if (actor.get('raw_segments') or actor.get('kind') not in ('BASE_1', 'BASE_2')
            or len(track['runs']) != 1 or len(ix) < fps * duration
            or not np.all(np.diff(ix) == 1) or ix[0] > .24 * fps):
        return None
    if extreme and (ix[0]!=0 or ix[-1]!=len(cameras)-1):return None
    source = actor.get('raw')
    if not source or not Path(source).is_file():
        return None
    try:
        kp = motion_smplx.read_cache(source)['kp2d']
    except (OSError, ValueError, EOFError, KeyError, RuntimeError, pickle.UnpicklingError):
        return None
    if np.ndim(kp) != 3 or kp.shape[1:] != (17, 3) or not len(kp):
        return None
    frames = np.arange(ix[-1] + 1)
    run = track['runs'][0]
    sample = np.rint((frames / fps - run['first'] / detector_fps) * 30).astype(int).clip(0, len(kp)-1)
    observed = face_track(kp[sample], frames, boxes[frames], size, fps, extreme=extreme)
    if observed is None:
        return None
    with np.load(Path(__file__).with_name('base-bodies.npz')) as bodies:
        i = int(actor['kind'][-1]) - 1
        rest = bodies['joints'][i] @ geom.MODEL_TO_BODY
        vertices = bodies['vertices'][i, bodies['weights'][:, 15] > .5] @ geom.MODEL_TO_BODY
    old = archive['world_rotations']
    bearing = cameras[ix, :3, :3] @ np.array([0., 0., 1.])
    face_normal = old[:, 15, :, 2]
    # Leave an already credible frontal pose alone. This solver is for the
    # full-body fit that pitches forward while the observed face stays upright.
    if not extreme and np.median(np.sum(face_normal * bearing, axis=1)) > .67:
        return None
    frontal = cameras[frames, :3, :3]
    reference = frontal @ Rotation.from_euler('z', -observed[:, 3:4]).as_matrix()
    head = reference @ Rotation.from_euler('y', observed[:, 4:5]).as_matrix()
    oldframes = np.searchsorted(ix, frames).clip(0, len(ix)-1)
    result = {k: archive[k] for k in archive.files}
    rotations = (reference @ old[oldframes, 0].transpose(0, 2, 1))[:, None] @ old[oldframes]
    rotations[:, [0, 3, 6, 9, 12, 13, 14]] = reference[:, None]
    rotations[:, 15] = head
    _rest_offscreen_arms(rotations,reference,rest)
    roots = frame_roots(rotations, rest, vertices.mean(0), np.ptp(vertices[:, 0]),
                        observed, cameras[frames], intrinsics[frames])
    # A block-specific partial-body pose from the rejected full-body fit
    # cannot be reused. The actual rig is reframed after its normal retarget.
    result.pop('block_root_positions', None)
    result.pop('block_rotations', None)
    result.update(indices=frames, world_rotations=rotations, root_positions=roots,
                  portrait_framing=observed[:, :3])
    return result, dict(frames=int(len(frames)), source='frontal_face_track')


def _leaning_profile(shot, points, size, fps):
    """Look for a sustained, measured, shoulder-cropped profile with no arm evidence."""
    count = len(points)
    if (not 4<=count<=1.5*fps or len(shot['actors'])!=1 or shot['end']-shot['first']!=count
            or any(shot.get(k) for k in ('held_props','detail_view','contact_groups','near_seats',
                                         'grasp_segments','cabin_partition','hand_detail','repeated_exposures'))
            or points.shape!=(count,17,3) or not np.isfinite(points).all() or np.any(points[:,7:,2]>.40)
            or np.any(points[:,:3,:2]<0.) or np.any(points[:,:3,:2]>=size)):
        return
    width,height = size
    eyes = points[:,1:3,:2]
    mid = eyes.mean(1)
    direction = eyes[:,0]-eyes[:,1]
    ear = points[:,3:5].mean(0)[:,2].argmax()
    anchor = points[:,3+ear]
    span = 2.*np.linalg.norm(anchor[:,:2]-eyes[:,ear],axis=1)
    shoulder = points[:,5+ear]
    side = np.sign(.5-ear)
    valid = ((points[:,:3,2].min(1)>.70)&(anchor[:,2]>.70)&(shoulder[:,2]>.54)
             &(shoulder[:,1]>.67*height)&(side*(shoulder[:,0]-mid[:,0])>.24*width)
             &(side*(anchor[:,0]-mid[:,0])>.32*height)&(span>.54*height)&(span<1.12*height)
             &(direction[:,0]>.08*height)&(abs(direction[:,1])>.04*height)
             &(mid[:,1]>.22*height)&(mid[:,1]<.77*height))
    if (not valid.all() or np.ptp(span)>.20*height or
            np.max(np.linalg.norm(np.diff(mid,axis=0),axis=1))>.09*height):
        return
    return mid,direction,anchor,side,float(np.median(span))


def leaning_closeup(rig, shot, points, rotations, roots, cameras, intrinsics, size, fps):
    """Frame an oblique portrait from its eye line when invented arms enter the face."""
    if 'octap_previs_head_width' not in rig or len(points)!=len(roots):
        return rotations,roots
    target_pose = _leaning_profile(shot, points, size, fps)
    if target_pose is None:
        return rotations,roots
    count = len(roots)
    mid,direction,anchor,side,size_px = target_pose
    center = np.array(rig['octap_previs_head_center'])@geom.MODEL_TO_BODY
    from . import base_bodies
    from .previs_deck_contact import _positions
    rest = np.array([rig.data.bones[n].head_local[:] for n in base_bodies.NAMES])@geom.MODEL_TO_BODY
    joints = _positions(rotations,roots,rest)
    head = roots+_head_offset(rotations,rest,center)
    offset = head[:,None]-joints[:,18:20]
    arm = joints[:,20:22]-joints[:,18:20]
    u = ((offset*arm).sum(2)/(arm*arm).sum(2).clip(1.e-6)).clip(0.,1.)
    radius = float(rig['octap_previs_head_width'])*.5
    contact = np.linalg.norm(offset-u[:,:,None]*arm,axis=2).min(1)
    depth = np.sum((cameras[:,:3,3]-head)*cameras[:,:3,2],axis=1)
    if ((contact<radius+.08).mean()<.5 or depth.min()<.2
            or np.median(2.*radius*intrinsics[:,0,0]/depth)>.85*size_px):
        return rotations,roots
    fitted = hold_unseen_limbs(rig,rotations,[('arm',0),('arm',1)],False,cameras,None)
    target = .54*anchor[:,:2]+.46*mid+[0.,.04*size_px]
    xy = (mid-target)*[2.,-2.]/size_px
    z = np.column_stack((xy,np.sqrt(np.maximum(.1,1.-(xy*xy).sum(1)))))
    z /= np.linalg.norm(z,axis=1)[:,None]
    x = direction*[1.,-1.]
    x = np.column_stack((x,-(z[:,:2]*x).sum(1)/z[:,2]))
    x /= np.linalg.norm(x,axis=1)[:,None]
    fitted[:,15] = cameras[:,:3,:3]@np.stack((x,np.cross(z,x),z),axis=2)
    measured = np.column_stack((target,np.full(count,size_px)))
    # Preserve the original floor and leg solve. Lean the torso from the pelvis
    # into the face bearing rather than lowering the feet into an unseen floor.
    error = np.inf
    basis = cameras[:,:3,:3]
    joints = [3,6,9,12,13,14,16,17]
    for angle in np.linspace(0.,.72,25):
        c,s = np.cos(angle),side*np.sin(angle)
        lean = np.array([[c,-s,0.],[s,c,0.],[0.,0.,1.]])
        change = basis@lean@basis.transpose(0,2,1)
        trial = fitted.copy()
        trial[:,joints] = change[:,None]@trial[:,joints]
        moved = frame_roots(trial,rest,center,2.*radius,measured,cameras,intrinsics)
        loss = np.max(abs(moved[:,2]-roots[:,2]))
        if loss<error:
            error,solution,aligned = loss,trial,moved
    if error>.055:
        return rotations,roots
    aligned[:,2] = roots[:,2]
    return solution,aligned
