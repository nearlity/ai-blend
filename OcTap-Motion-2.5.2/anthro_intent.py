"""Transfer observed biped gestures in the destination character's torso frame."""
import numpy as np

from .previs_deck_contact import _positions, _rotate, _smooth


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-7)


def _ramp(x, low, high):
    return np.clip((x-low)/(high-low), 0., 1.)


def fit(rotations, roots, rest, points, cameras, intrinsics, fps):
    joints = _positions(rotations, roots, rest)
    sh = points[:, [5, 6], :2].mean(1)
    hip = points[:, [11, 12], :2].mean(1)
    down = _unit(hip-sh)
    right = np.stack((down[:, 1], -down[:, 0]), axis=1)
    span = ((points[:, 5, :2]-points[:, 6, :2])*right).sum(1)
    height = np.linalg.norm(hip-sh, axis=1)
    valid = (span > .32*height) & (height > 6) & (points[:, [5, 6], 2].min(1) > .28)
    if not valid.any():
        return rotations
    delta = points[:, :, :2]-sh[:, None]
    x = (delta*right[:, None]).sum(2)/np.maximum(1., span[:, None])
    y = (delta*down[:, None]).sum(2)/np.maximum(1., height[:, None])
    # Brief mirror swaps collapse the projected shoulder width. Interpolate
    # trustworthy body-relative coordinates, never an unbounded ratio.
    seen = np.broadcast_to(valid[:, None], x.shape).copy()
    for side, sign in ((0, 1.), (1, -1.)):
        ek, wk = 7+side, 9+side
        duplicate = ((sign*x[:,wk] < .15) & (sign*x[:,ek] > .6)
                     & (sign*x[:,10-side] < -.64) & (np.abs(x[:,9]-x[:,10]) < 1.1))
        seen[:,wk] &= ~duplicate
    conf = points[:,:,2].copy()
    ticks = np.arange(len(points))
    for joint in (5,6,7,8,9,10):
        good = np.flatnonzero(seen[:,joint])
        if not len(good):
            return rotations
        for coords in (x, y):
            coords[:,joint] = np.interp(ticks, good, coords[good,joint])
        missing = ~seen[:,joint]
        conf[missing,joint] = 0
        for a,b in zip(good[:-1], good[1:]):
            if (1 < b-a <= round(.24*fps) and
                    np.hypot(x[b,joint]-x[a,joint],y[b,joint]-y[a,joint]) < .55):
                conf[a+1:b,joint] = min(conf[a,joint],conf[b,joint])
    center = joints[:, [16, 17]].mean(1)
    horizontal = joints[:, 16]-joints[:, 17]
    vertical = joints[:, [1, 2]].mean(1)-center
    front = _unit(np.cross(horizontal, -vertical))
    across = _unit(horizontal)
    up = -_unit(vertical)
    # Opposed, inward-moving forearms at the same height can hold a prop.
    # Extended arms, low-confidence side swaps and passing hands are distinct.
    left_in, right_in = x[:, 7]-x[:, 9], x[:, 10]-x[:, 8]
    grasp = (_ramp(np.minimum(left_in, right_in), .08, .21)
             * _ramp(.90-np.abs(x[:, 9]-x[:, 10]), 0., .23)
             * _ramp(.35-np.abs(y[:, 9]-y[:, 10]), 0., .16)
             * _ramp(points[:, 7:11, 2].min(1), .36, .57) * valid)
    radius = max(1, round(fps*.05))
    grasp = _smooth(grasp, radius)
    base = center[:, None]+horizontal[:, None]*x[:, :, None]+vertical[:, None]*y[:, :, None]
    camera_origin = cameras[:, :3, 3]
    camera_basis = cameras[:, :3, :3]
    k = np.broadcast_to(intrinsics, (len(points), 3, 3))
    rays = np.linalg.inv(k)

    def project(world):
        relative = np.einsum('fi,fij->fj', world-camera_origin, camera_basis)*[1.,-1.,-1.]
        pixels = np.einsum('fij,fj->fi', k, relative)
        return pixels[:, :2]/np.maximum(1e-5, pixels[:, 2:])

    def on_ray(world, xy):
        depth = -np.sum((world-camera_origin)*camera_basis[:,:,2], axis=1)
        ray = np.einsum('fij,fj->fi', rays, np.column_stack((xy, np.ones(len(xy)))))
        return camera_origin+np.einsum('fij,fj->fi',camera_basis,ray*[1.,-1.,-1.])*depth[:,None]

    shoulders = project(center)
    dest_width = project(joints[:,16])-project(joints[:,17])
    dest_height = project(joints[:,[1,2]].mean(1))-shoulders
    screen = shoulders[:,None]+dest_width[:,None]*x[:,:,None]+dest_height[:,None]*y[:,:,None]
    head_length = np.linalg.norm(rest[15]-rest[12])
    mouth = joints[:, 15]+head_length*(.60*up + .72*front)
    cheek_weights = []
    for wk in (9, 10):
        nose_dist = np.linalg.norm(points[:, wk, :2]-points[:, 0, :2], axis=1)/np.maximum(1., span)
        near = (_ramp(.80-nose_dist, 0., .27)*_ramp(.30-y[:, wk], 0., .30)
                * _ramp(points[:, 0, 2], .30, .55)*_ramp(points[:, wk, 2], .27, .44)*valid)
        cheek_weights.append(_smooth(near, radius))
    out = rotations.copy()
    for side, sign in ((0, 1.), (1, -1.)):
        sk, ek, wk = 5+side, 7+side, 9+side
        shoulder, elbow, wrist, palm = 16+side, 18+side, 20+side, 22+side
        l1, l2 = np.linalg.norm(rest[elbow]-rest[shoulder]), np.linalg.norm(rest[wrist]-rest[elbow])
        hand = np.linalg.norm(rest[palm]-rest[wrist])
        reach = l1+l2
        # A single camera primarily constrains the plane of the torso. Keep
        # the observed elbow plane; inward-bent forearms place hands in front.
        inward = _ramp(sign*(x[:, ek]-x[:, wk]), .03, .36)
        target = on_ray(base[:, wk]+front*(reach*(.15+.33*inward))[:, None], screen[:,wk])
        pole = on_ray(base[:, ek]+front*(.035*reach), screen[:,ek])
        shared = on_ray(base[:, [9, 10]].mean(1)+front*(.46*reach), screen[:,[9,10]].mean(1))
        held = shared + sign*hand*(.93*across + .10*front)
        target += (held-target)*grasp[:, None]
        cheek = cheek_weights[side]
        contact = mouth + sign*.47*head_length*across
        touching = contact + hand*(sign*.35*across-.88*up+.20*front)
        target += (touching-target)*cheek[:, None]
        confidence = _ramp(conf[:,wk], .23, .48)*_ramp(conf[:,ek], .23, .48)
        # With one palm at the face, the other wrist can be hidden beyond a
        # visible low elbow. Inherit a relaxed flank position until it returns.
        hidden = (cheek_weights[1-side]*_ramp(.34-points[:, wk, 2], .0, .15)
                  * _ramp(points[:, ek, 2], .27, .40)*_ramp(y[:,ek], .32, .60))
        hidden = _smooth(hidden, radius)
        flank = center+sign*.54*horizontal+.86*vertical-.12*reach*front
        target += (flank-target)*hidden[:,None]
        confidence = np.maximum(confidence, .87*hidden)
        confidence = _smooth(confidence, radius)
        for i in np.flatnonzero(confidence > .02):
            sh3, el, wr, pa = joints[i, [shoulder, elbow, wrist, palm]]
            weight = confidence[i]
            goal = wr + weight*(target[i]-wr)
            axis = _unit(goal-sh3)
            distance = np.clip(np.linalg.norm(goal-sh3), abs(l1-l2)+1e-4, .995*reach)
            bend = pole[i]-sh3
            bend -= axis*(axis @ bend)
            if np.linalg.norm(bend) < .045*l1:
                continue
            chord = (l1*l1-l2*l2+distance*distance)/(2*distance)
            target_elbow = chord*axis+np.sqrt(max(0.,l1*l1-chord*chord))*_unit(bend)
            upper = _rotate(el-sh3, target_elbow, np.pi)
            lower = _rotate(wr-el, distance*axis-target_elbow, np.pi)
            out[i, shoulder] = upper @ rotations[i, shoulder]
            out[i, elbow] = lower @ rotations[i, elbow]
            hand_rot = lower
            w = weight*max(grasp[i], cheek[i])
            if w > .02:
                aim = contact[i] if cheek[i]>grasp[i] else shared[i]
                aim_dir = aim - (sh3+axis*distance)
                hand_rot = _rotate(lower @ (pa-wr), aim_dir, w*np.pi) @ lower
            out[i, wrist] = hand_rot @ rotations[i, wrist]
            out[i, palm] = hand_rot @ rotations[i, palm]
    return out
