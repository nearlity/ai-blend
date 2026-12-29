"""Fit an observed biped's support to the actual preview rig in its shot camera."""
import numpy as np

from . import anthro_temporal, previs_deck_contact as deck


def observations(track, indices, fps):
    """Legacy projects remain bakeable without the detector cache."""
    path = track.get('pose_observations')
    if not path:
        return None
    try:
        with np.load(path, allow_pickle=False) as archive:
            measured = archive['keypoints']
            sole = archive['sole_y'] if 'sole_y' in archive else None
    except (OSError, ValueError, KeyError):
        return None
    if measured.ndim != 3 or measured.shape[1:] != (17, 3) or not len(measured):
        return None
    boxes = np.zeros((len(measured), 4))
    for run in track['runs']:
        boxes[run['first']:run['end']] = run['boxes']
    points, bounds = anthro_temporal.sample(measured, boxes, indices, fps)
    observed_sole = np.full(len(indices), np.nan)
    if sole is not None and sole.shape == (len(measured),):
        time = np.asarray(indices) * 30. / fps
        valid = np.flatnonzero(np.isfinite(sole))
        # A disconnected foot can briefly raise the detected bottom by the
        # full length of the shin. Keep real jumps spanning successive samples.
        if len(valid) >= 3:
            left, mid, right = valid[:-2], valid[1:-1], valid[2:]
            stature = np.maximum(1., boxes[mid, 3]-boxes[mid, 1])
            neighbour = .5*(sole[left]+sole[right])
            isolated = ((right-left <= 5) & (np.abs(sole[left]-sole[right]) < .035*stature)
                        & (np.abs(sole[mid]-neighbour) > .065*stature))
            valid = np.setdiff1d(valid, mid[isolated], assume_unique=True)
        if len(valid) >= 4:
            cuts = np.flatnonzero(np.diff(valid) > 3) + 1
            for span in np.split(valid, cuts):
                if len(span) >= 3:
                    inside = (time >= span[0]) & (time <= span[-1])
                    observed_sole[inside] = np.interp(time[inside], span, sole[span])
    return points, bounds, observed_sole


def standing(points, boxes, visible, height, fps):
    # Stable soles alone also occur in a deep squat. Require an upright image
    # torso, hips over the feet and a continuous still interval at both ends.
    shoulders = points[:, [5, 6], 1].mean(1)
    hips = points[:, [11, 12], 1].mean(1)
    feet = points[:, [15, 16], 1].mean(1)
    half = max(2, round(fps*.20))
    mark = np.zeros(len(points))
    for f in range(len(mark)):
        sl = slice(max(0, f-half), min(len(mark), f+half+1))
        good = visible[sl]
        if sum(good) < max(4, .8*len(good)):
            continue
        bent = np.zeros(len(good), dtype=bool)
        for h, k, a in ((11,13,15),(12,14,16)):
            chain = points[sl][:,[h,k,a]]
            upper, lower = np.diff(chain[:,:,:2],axis=1).transpose(1,0,2)
            lengths = np.linalg.norm(upper,axis=1)*np.linalg.norm(lower,axis=1)
            bent |= ((chain[:,:,2].min(1)>.40) & (lengths > (.03*height)**2)
                     & ((upper*lower).sum(1) < lengths*.35))
        if bent[good].mean()>.3:
            continue
        if (np.ptp(shoulders[sl][good]) < height*.055 and np.ptp(boxes[sl,3][good]) < height*.045
                and np.ptp(feet[sl][good]) < height*.08
                and np.median(hips[sl][good]-shoulders[sl][good]) > height*.15
                and np.median(feet[sl][good]-hips[sl][good]) > height*.13):
            mark[f] = 1
    return deck._smooth(mark, max(1, round(fps*.12)))


def adapt(created, track, indices, rotations, roots, cameras, intrinsics, fps, height, *, width=None):
    samples = observations(track, indices, fps)
    if samples is None or len(roots) < 5:
        return rotations, roots
    kp, boxes, observed_sole = samples
    rest, probes = deck.rig_soles(created)
    if not probes:
        return rotations, roots
    C, K = cameras, intrinsics
    rotations = anthro_temporal.frontal_rotation(rotations, rest, kp, boxes, C, fps)
    pos = deck._positions(rotations, roots, rest)
    ankles = kp[:, [15, 16]]
    observed = ankles[:, :, 1].max(1)
    body_height = boxes[:, 3]-boxes[:, 1]
    cutoff = height*.005
    grounded_view = ((boxes[:,3] < height-cutoff) & (body_height > height*.16)
                     & (np.min(ankles[:,:,2],axis=1) > .18)
                     & (observed > boxes[:,1]+body_height*.61)
                     & (observed < boxes[:,3]+body_height*.025)
                     & (np.min(kp[:,[5,6],2],axis=1) > .30))
    fixed = standing(kp, boxes, grounded_view, height, fps)
    result = rotations.copy()
    for side in range(2):
        hip, knee, ankle = 1+side, 4+side, 7+side
        reach = np.linalg.norm(rest[hip]-rest[knee]) + np.linalg.norm(rest[knee]-rest[ankle])
        delta = pos[:,ankle]-pos[:,hip]
        lateral = np.sum(delta*C[:,:3,0], axis=1).clip(-.19*reach,.19*reach)
        direction = -.94*reach*C[:,:3,1] + lateral[:,None]*C[:,:3,0]
        deck._ankle_ik(result, pos, side, (direction-delta)*fixed[:,None], limit_degrees=70)
    standard = created.get('armature', {}).get('octap_previs_character_family') in {'BOTS', 'BASE'}
    if standard:
        from . import anthro_stance
        result = anthro_stance.correct(result, roots, rest, kp, observed_sole, C, fps, height)
    pos = deck._positions(result, roots, rest)
    def project(points):
        rel = np.einsum('fpi,fij->fpj', points-C[:,None,:3,3], C[:,:3,:3])
        z = np.maximum(-rel[:,:,2], .1)
        return K[:,None,1,2] - K[:,None,1,1]*rel[:,:,1]/z, z
    mesh = np.concatenate([deck._skin(result, pos, rest, side) for side in probes],axis=1)
    sole = project(mesh)[0].max(1)
    shoulders = pos[:,[16,17]].mean(1)
    y, depth = [a[:,0] for a in project(shoulders[:,None])]
    shoulder_y = kp[:,[5,6],1].mean(1)
    radius = max(1,round(fps*.035))
    # The detection box measures the outer silhouette, the ankle measures
    # sustained vertical movement inside it. Respect both on visible feet.
    gap = boxes[:,3]-observed
    reliable = grounded_view & (np.min(ankles[:,:,2],axis=1)>.38)
    margin = np.clip(np.median(gap[reliable]),height*.025,height*.08) if reliable.any() else height*.045
    target = np.minimum(boxes[:,3],observed+margin)
    target = .66*target + .34*boxes[:,3]
    reliable_outline = np.isfinite(observed_sole)
    if reliable_outline.any():
        target[reliable_outline] = .94*observed_sole[reliable_outline] + .06*target[reliable_outline]
        grounded_view |= reliable_outline
    # Fill only inside a short gap bracketed by direct full-body evidence.
    valid = np.flatnonzero(grounded_view)
    if len(valid) >= 4:
        nearest = np.interp(np.arange(len(roots)), valid, target[valid])
        eligible = grounded_view.copy()
        for left, right in zip(valid,valid[1:]):
            if right-left <= round(fps*.10) and np.all(boxes[left:right+1,3] < height-cutoff):
                eligible[left:right+1] = True
        target = deck._smooth(nearest, radius)
        weight = deck._smooth(eligible.astype(float),radius)
        # Move the camera-space depth about the projected shoulder anchor.
        # This preserves an articulated human's bone lengths and hand-to-face
        # contacts even if its legs are considerably longer than the source.
        shoulder_target = y + np.clip(shoulder_y-y, -height*.09, height*.09)*.65
        factor = ((target-shoulder_target)/np.maximum(sole-y, height*.12)).clip(.72,1.16)
        factor = deck._smooth(factor, radius)
        new_z = depth / factor
        shoulder_rel = np.einsum('fi,fij->fj',shoulders-C[:,:3,3],C[:,:3,:3])
        new_rel = shoulder_rel.copy()
        new_rel[:,0] /= factor
        new_rel[:,1] = (K[:,1,2]-shoulder_target)*new_z/K[:,1,1]
        new_rel[:,2] = -new_z
        shift = np.einsum('fij,fj->fi', C[:,:3,:3],new_rel-shoulder_rel)
        moved = mesh+shift[:,None]
        y2,z2 = project(moved)
        bottom=np.argmax(y2,axis=1);rows=np.arange(len(roots))
        delta=(y2[rows,bottom]-target)*z2[rows,bottom]/K[:,1,1]
        shift += C[:,:3,1]*deck._smooth(delta,radius)[:,None]
        roots = roots + shift*weight[:,None]
    from . import anthro_arms
    result = anthro_arms.fit(result, roots, rest, kp, C, K, fps)
    if standard:
        from . import anthro_intent
        result = anthro_intent.fit(result, roots, rest, kp, C, K, fps)
    from . import anthro_back_hand
    if width is None:
        width = 2*np.broadcast_to(intrinsics,(len(roots),3,3))[0,0,2]
    result = anthro_back_hand.fit(result, roots, rest, kp, fps, width, height, created, C)
    return anthro_temporal.smooth_rotations(result, fps), roots
