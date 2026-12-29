"""Keep cropped arm motion consistent with the source shoulder, elbow and wrist observations."""

import numpy as np

from .previs_deck_contact import _positions, _rotate, _smooth


def _project(points, cameras, intrinsics):
    local = np.einsum('tji,tpj->tpi', cameras[:, :3, :3], points-cameras[:, None, :3, 3])
    pixels = (local * [1, -1, -1]) @ intrinsics.transpose(0, 2, 1)
    return pixels[:, :, :2] / np.maximum(pixels[:, :, 2:], 1.e-6)


def relax_cropped_forearms(rotations, roots, rest, points, cameras, intrinsics, size, fps):
    """Ease an unsupported upward fold below a continuous shoulder-level crop."""
    width, height = size
    count = len(points)
    if count < max(6, round(.2*fps)):
        return rotations, 0
    shoulders = points[:, 5:7]
    wide_crop = ((shoulders[:,:,2] >= .65).all(1) & (shoulders[:,:,1] >= .60*height).all(1)
                 & (np.linalg.norm(shoulders[:,0,:2]-shoulders[:,1,:2],axis=1) >= .30*width))
    if np.count_nonzero(wide_crop) < max(4, round(.18*fps)):
        return rotations, 0
    positions = _positions(rotations, roots, rest)
    projected = _project(positions, cameras, intrinsics)
    radius = min((count-1)//2, max(2, round(.15*fps)))
    neighborhood = np.ones(radius*2+1, int)
    crop_nearby = np.convolve(wide_crop,neighborhood,mode='same') > 0
    changed = 0
    output = rotations
    for side in (0,1):
        upper, fore, hand = 16+side, 18+side, 20+side
        observed = (points[:,[7+side,9+side],2] >= .65).any(1)
        missing = np.convolve(observed,neighborhood,mode='same') == 0
        elbow_y, wrist_y = projected[:,[fore,hand],1].T
        active = crop_nearby & missing & (elbow_y > 1.1*height) & (wrist_y < elbow_y-.15*height)
        gain = np.where(active,_smooth(active.astype(float),max(1,round(.08*fps))),0.)
        for i in np.flatnonzero(gain>.3):
            a,b,c = positions[i,[upper,fore,hand]]
            lead, trailing = b-a, c-b
            angle = np.arctan2(np.linalg.norm(np.cross(trailing,lead)), trailing@lead)
            change = _rotate(trailing,lead,.8*gain[i]*angle)
            if output is rotations:
                output = rotations.copy()
            output[i,[fore,hand,22+side]] = change @ rotations[i,[fore,hand,22+side]]
            changed += 1
    return output, changed


def _trajectory(joint, radius):
    # A single high scoring localization can still land on the wrong patch.
    padded = np.pad(joint[:, :2], ((1, 1), (0, 0)), mode='edge')
    median = np.median(np.stack([padded[:-2], padded[1:-1], padded[2:]]), axis=0)
    confidence = joint[:, 2].clip(0, 1)
    weight = np.maximum(1.e-5, confidence**2)
    xy = np.column_stack([_smooth(axis*weight, radius) for axis in median.T])
    return xy/_smooth(weight, radius)[:, None], _smooth(confidence, radius)


def _direction(parent, child, xy, camera, intrinsics):
    ray = camera[:3, :3] @ [(xy[0]-intrinsics[0, 2])/intrinsics[0, 0],
                           -(xy[1]-intrinsics[1, 2])/intrinsics[1, 1], -1.]
    ray /= np.linalg.norm(ray)
    limb = child-parent
    radius = np.linalg.norm(limb)
    centre = parent-camera[:3, 3]
    normal = (centre @ ray)*ray-centre
    # Reach the pixel on the original depth branch, or aim as far as this bone can reach.
    depths = np.sqrt(max(0., radius**2-normal@normal))
    return normal + np.copysign(depths, limb@ray)*ray


def _contact_samples(points, side, height, fps):
    shoulder, other, elbow, wrist = points[:, [5+side, 6-side, 7+side, 9+side]].transpose(1, 0, 2)
    across = other[:, :2] - shoulder[:, :2]
    span = np.linalg.norm(across, axis=1)
    offset = wrist[:, :2] - shoulder[:, :2]
    along = np.sum(across * offset, axis=1) / np.maximum(span**2, 1.)
    reliable = (np.minimum.reduce([p[:, 2] for p in (shoulder, other, elbow, wrist)]) > .52)
    support = (reliable & (span > .14*height) & (along > .48) & (along < 1.45)
               & (np.linalg.norm(wrist[:, :2]-other[:, :2], axis=1) < .78*span)
               & (elbow[:, 1]-wrist[:, 1] > .07*span))
    # A single frame of crossed limbs is ambiguous. Keep runs with continuous evidence.
    edges = np.flatnonzero(np.diff(np.r_[False, support, False]))
    for start, end in edges.reshape(-1, 2):
        if end-start < max(4, round(.24*fps)):
            support[start:end] = False
    return support


def register_contact(rotations, roots, rest, observed, cameras, intrinsics, height, fps):
    """Fit a cropped solo performer's shoulder midpoint and separation during verified contact."""
    box, points = observed
    contact = _contact_samples(points, 0, height, fps) | _contact_samples(points, 1, height, fps)
    contact &= (box[:, 3] > .92*height) & (points[:, 13:17, 2].max(1) < .45)
    if not contact.any():
        return roots
    shoulders = _positions(rotations, roots, rest)[:, [16, 17]]
    pixels = _project(shoulders, cameras, intrinsics)
    seen = points[:, 5:7, :2]
    actual = pixels[:, 0]-pixels[:, 1]
    target = seen[:, 0]-seen[:, 1]
    span = np.linalg.norm(target, axis=1)
    model_span = np.linalg.norm(actual, axis=1)
    cosine = (actual*target).sum(1)/np.maximum(model_span*span, 1.)
    ratio = model_span/np.maximum(span, 1.)
    good = contact & (cosine > .83) & (ratio > .43) & (ratio < 1.8)
    hits = np.flatnonzero(good)
    if len(hits)<max(5, round(.3*fps)):
        return roots
    middle = shoulders.mean(1)
    depth = np.einsum('ti,ti->t', cameras[:, :3, 3]-middle, cameras[:, :3, 2])
    target_z = depth*np.clip(ratio, .63, 1.45)
    xy = (seen.mean(1)-intrinsics[:, :2, 2])/intrinsics[:, (0,1),(0,1)]
    local = np.column_stack((xy[:, 0], -xy[:, 1], -np.ones(len(xy))))*target_z[:,None]
    offset = cameras[:, :3, 3] + np.einsum('tij,tj->ti', cameras[:, :3, :3], local)-middle
    ticks = np.arange(len(xy))
    delta = np.column_stack([_smooth(np.interp(ticks, hits, axis[hits]), max(1,round(.11*fps)))
                             for axis in offset.T])
    left = np.searchsorted(hits, ticks)
    distance = np.minimum(abs(ticks-hits[np.maximum(0,left-1)]), abs(ticks-hits[np.minimum(len(hits)-1,left)]))
    blend = np.clip(1.-distance/max(1., .85*fps), 0., 1.)
    return roots+delta*(blend*blend*(3.-2.*blend))[:,None]


def _cross_chest(rotations, roots, rest, points, cameras, intrinsics, height, fps):
    """Recover a sustained wrist crossing toward the opposite shoulder of the same body."""
    output = rotations
    radius = max(1, round(.08 * fps))
    for side in (0, 1):
        shoulder, other, elbow, wrist = points[:, [5+side, 6-side, 7+side, 9+side]].transpose(1, 0, 2)
        span = np.linalg.norm(other[:, :2]-shoulder[:, :2], axis=1)
        support = _contact_samples(points, side, height, fps)
        if not np.any(support):
            continue
        weight = _smooth(support.astype(float), radius)
        anchors = np.flatnonzero(support)
        obs = np.arange(len(points))
        def relative(joint):
            rel = (joint[:, :2]-shoulder[:, :2]) / np.maximum(span[:, None], 1.)
            return np.column_stack([_smooth(np.interp(obs, anchors, col[anchors]), radius) for col in rel.T])
        aim_wrist, aim_elbow = relative(wrist), relative(elbow)
        upper, fore, hand = 16+side, 18+side, 20+side
        joints = _positions(output, roots, rest)
        xy = _project(joints[:, [upper, 17-side]], cameras, intrinsics)
        if output is rotations:
            output = rotations.copy()
        for i in np.flatnonzero(weight > .01):
            cam = cameras[i]
            s, e, w = joints[i, [upper, fore, hand]]
            arm, lower = e-s, w-e
            l1, l2 = np.linalg.norm(arm), np.linalg.norm(lower)
            # Transfer the arm relative to the rendered shoulders. A crop or a change
            # of character proportions must not pull the wrist away from its contact.
            rendered_span = np.linalg.norm(xy[i, 1]-xy[i, 0])
            z = (cam[:3, 3]-joints[i, 17-side]) @ cam[:3, 2] - .12*(l1+l2)
            if z <= .1 or min(l1, l2) < 1e-5:
                continue
            def at_depth(delta):
                pixel = xy[i, 0] + rendered_span*delta
                local = (pixel-intrinsics[i, :2, 2]) * z / intrinsics[i, (0,1), (0,1)]
                return cam[:3, 3] + cam[:3, :3] @ [local[0], -local[1], -z]
            reach = at_depth(aim_wrist[i])-s
            axis = reach/max(np.linalg.norm(reach), 1e-8)
            d = np.clip(np.linalg.norm(reach), abs(l1-l2)+1e-5, l1+l2-1e-5)
            centre = (l1*l1-l2*l2+d*d)/(2*d)
            pole = at_depth(aim_elbow[i])-s
            radial = pole-axis*(pole @ axis)
            if np.linalg.norm(radial) < 1e-5:
                continue
            wanted = centre*axis + np.sqrt(max(0., l1*l1-centre*centre))*radial/np.linalg.norm(radial)
            def towards(old, new):
                angle = np.arctan2(np.linalg.norm(np.cross(old, new)), old @ new)
                return _rotate(old, new, weight[i]*angle)
            turn = towards(arm, wanted)
            bend = towards(turn @ lower, d*axis-wanted) @ turn
            output[i, upper] = turn @ rotations[i, upper]
            for joint in (fore, hand, 22+side):
                output[i, joint] = bend @ rotations[i, joint]
    return output


def fit(rotations, roots, rest, observed, cameras, intrinsics, height, fps):
    if observed is None:
        return rotations
    box, points = observed
    radius = max(1, round(.065*fps))
    # Unseen legs and a large box clipped by the frame distinguish a portrait from a full figure.
    cropped = ((box[:, 3] > .90*height) & (box[:, 2]-box[:, 0] > .51*height)
               & (points[:, 13:17, 2].max(axis=1) < .45))
    if cropped.sum() < max(4, .28*fps):
        return _cross_chest(rotations, roots, rest, points, cameras, intrinsics, height, fps)
    joints = _positions(rotations, roots, rest)
    xy = _project(joints, cameras, intrinsics)
    output = rotations
    for side in range(2):
        upper, fore, hand = (16+side, 18+side, 20+side)
        sh, sscore = _trajectory(points[:, 5+side], radius)
        el, escore = _trajectory(points[:, 7+side], radius)
        wr, wscore = _trajectory(points[:, 9+side], radius)
        upper_xy = el-sh
        shoulder = xy[:, upper]
        elbow = shoulder+upper_xy
        measured = (cropped & (sscore > .22) & (escore > .18)
                    & (np.linalg.norm(upper_xy, axis=1) > .06*height))
        # A detector clamps a cropped elbow to the bottom row. Its y is a lower bound.
        beyond = (el[:, 1] > .94*height) & ((upper_xy[:, 1] > .075*height) | (sh[:, 1] > .80*height))
        elbow[beyond, 1] = np.maximum.reduce([elbow[beyond, 1], xy[beyond, fore, 1],
                                               np.full(beyond.sum(), 1.05*height)])
        wrist = shoulder + wr-sh
        # Require repeated visible wrist evidence for a raised hand. In low light isolated
        # weak wrists sometimes attach to a face while the visible upper arm points down.
        reliable = (wscore >= .31) & (wr[:, 1] < .94*height)
        reliable &= ~beyond | (wscore > .48) | (wr[:, 1] < .78*height)
        low = ((upper_xy[:, 1] > .09*height) | beyond) & ~reliable
        lower_xy = np.maximum(el[:, 1]-sh[:, 1], .09*height)
        wrist[low, 1] = elbow[low, 1] + .30*lower_xy[low]
        wrist[low, 0] = elbow[low, 0] + .22*upper_xy[low, 0]
        disagree = np.maximum(abs(elbow[:, 1]-xy[:, fore, 1]),
                              np.where(low|reliable, abs(wrist[:, 1]-xy[:, hand, 1]), 0))
        strength = np.clip((disagree/height-.045)/.13, 0, 1) * measured
        if (strength > .35).sum() < max(4, .16*fps):
            continue
        # The gate ramps down at lost observations; genuine gestures remain time varying.
        strength = _smooth(strength, radius)
        if output is rotations:
            output = rotations.copy()
        for i in np.flatnonzero(strength > .015):
            shoulder_3d, elbow_3d, wrist_3d = joints[i, [upper, fore, hand]]
            arm = elbow_3d-shoulder_3d
            forearm = wrist_3d-elbow_3d
            direction = _direction(shoulder_3d, elbow_3d, elbow[i], cameras[i], intrinsics[i])
            dot = (arm @ direction)/max(np.linalg.norm(arm)*np.linalg.norm(direction), 1.e-8)
            turn = _rotate(arm, direction, strength[i]*np.arccos(np.clip(dot, -1, 1)))
            output[i, upper] = turn@rotations[i, upper]
            new_elbow = shoulder_3d+turn@arm
            aim = turn@forearm
            if reliable[i] or low[i]:
                direction = _direction(new_elbow, new_elbow+aim, wrist[i], cameras[i], intrinsics[i])
                dot = (aim @ direction)/max(np.linalg.norm(aim)*np.linalg.norm(direction), 1.e-8)
                bend = _rotate(aim, direction, strength[i]*np.arccos(np.clip(dot, -1, 1)))
                turn = bend@turn
            for joint in (fore, hand, 22+side):
                output[i, joint] = turn@rotations[i, joint]
    return _cross_chest(output, roots, rest, points, cameras, intrinsics, height, fps)
