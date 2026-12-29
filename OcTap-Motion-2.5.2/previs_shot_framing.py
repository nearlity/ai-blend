"""Recover a single performer's framing from a sustained, uncropped horizontal outline."""
import numpy as np

from . import base_bodies, previs_closeup, previs_deck_contact


def _bounds(points, edges, intrinsics, height):
    depth = -points[:, 2]
    if depth.min() < .08:
        return None
    uv = points[:, :2] * [1., -1.] / depth[:, None]
    uv = uv * intrinsics[(0, 1), (0, 1)] + intrinsics[:2, 2]
    bottom = uv[:, 1] <= height
    if not bottom.any():
        return None
    xs = uv[bottom, 0]
    a, b = edges[bottom[edges[:, 0]] != bottom[edges[:, 1]]].T
    if len(a):
        fraction = (height-uv[a, 1])/(uv[b, 1]-uv[a, 1])
        xs = np.r_[xs, uv[a, 0] + fraction*(uv[b, 0]-uv[a, 0])]
    return np.array([xs.min(), uv[:, 1].min(), xs.max()])


def _contradicted_by_shoulders(joints, cameras, intrinsics, kp, good, solo, offsets):
    """After a foreground exit the outline can broaden while the torso stays put.

    A broad stylized forearm or an unclipped elbow must not make a shared shot
    zoom out when measured shoulder separation already agrees with the camera.
    Preserve genuine size corrections and existing single-person framing.
    """
    if solo.all():
        return False
    seen = kp[:, 5:7]
    direction = seen[:, 0, :2]-seen[:, 1, :2]
    span = np.linalg.norm(direction, axis=1)
    valid = good & (seen[:, :, 2].min(1) >= .60) & (span > .1*intrinsics[:, 0, 0])
    if np.count_nonzero(valid) < max(10, .65*good.sum()):
        return False
    shoulder = joints[valid, 16:18]
    camera = cameras[valid]
    local = (shoulder-camera[:, None, :3, 3])@camera[:, :3, :3]
    target = direction[valid]
    def ratio(delta):
        xyz = local-delta
        if (xyz[..., 2] > -.08).any():
            return None
        xy = xyz[..., :2]*[1., -1.]/-xyz[..., 2:]
        projected = (xy[:, 0]-xy[:, 1])*intrinsics[valid][:, (0, 1), (0, 1)]
        # Both sides must face the observed way. Mirrored joints or a
        # foreshortened profile are poor witnesses to camera distance.
        length = np.linalg.norm(projected, axis=1)
        agree = np.sum(projected*target, axis=1) > .96*length*span[valid]
        if agree.mean() < .9:
            return None
        return length/span[valid]
    before, after = ratio(0.), ratio(offsets[valid, None])
    if before is None or after is None:
        return False
    return bool(np.mean((abs(before-1.) < .09) & (after < .85)
                        & (abs(after-1.)-abs(before-1.) > .10)) > .6)


def camera_offsets(rig, rotations, roots, cameras, intrinsics, observed, width, height, fps, solo):
    if observed is None or not len(solo) or solo.mean() < .55:
        return None
    box, kp = observed
    # With both sides and the crown in view, the person's width is measurable
    # even when the legs leave the picture. Reject edge entries and occlusions.
    good = ((box[:, 0] > .045*width) & (box[:, 2] < .955*width)
            & (box[:, 1] > .015*height) & (box[:, 1] < .33*height) & (box[:, 3] > .94*height)
            & (kp[:, 1:3, 2].min(1) > .65) & (kp[:, 5:7, 2].min(1) > .42))
    good &= solo
    if good.sum() < max(12, .75*solo.sum()):
        return None
    obj = next(obj for obj in rig.children if obj.type=='MESH')
    mesh = obj.data
    rest = np.array([rig.data.bones[n].head_local[:] for n in base_bodies.NAMES]) @ base_bodies.MODEL_TO_BODY
    verts = np.array([v.co[:] for v in mesh.vertices]) @ base_bodies.MODEL_TO_BODY
    groups = {g.index:base_bodies.NAMES.index(g.name) for g in obj.vertex_groups if g.name in base_bodies.NAMES}
    bones = np.array([groups[max(v.groups, key=lambda g:g.weight).group] for v in mesh.vertices])
    edges = np.array([e.vertices[:] for e in mesh.edges])
    joints = previs_deck_contact._positions(rotations, roots, rest)
    offsets = np.full((len(roots), 3), np.nan)
    ratios = []
    for i in np.flatnonzero(good):
        world = joints[i, bones] + np.einsum('vij,vj->vi', rotations[i, bones], verts-rest[bones])
        points = (world-cameras[i, :3, 3]) @ cameras[i, :3, :3]
        before = _bounds(points, edges, intrinsics[i], height)
        if before is None:
            continue
        target_width = box[i, 2] - box[i, 0]
        ratio = (before[2]-before[0])/target_width
        ratios.append(ratio)
        # Back the camera away from this pose. Keep the camera's inferred
        # lens and the actor's ground position, proportions and animation.
        head = points[bones==15].mean(0)
        back = -head[2] * np.clip(ratio-1., 0., .7)
        local = np.array([0., 0., back])
        for _ in range(4):
            rect = _bounds(points-local, edges, intrinsics[i], height)
            if rect is None:
                break
            z = -head[2] + local[2]
            local[2] += z * np.clip((rect[2]-rect[0])/target_width-1., -.12, .12)
            local[0] += ((rect[0]+rect[2])-(box[i, 0]+box[i, 2]))*.5*z/intrinsics[i, 0, 0]
            local[1] += (box[i, 1]-rect[1])*z/intrinsics[i, 1, 1]
        offsets[i] = local
    # Consistent scale mismatch across the take matters more than one wide gesture.
    ratios = np.asarray(ratios)
    if len(ratios) < max(12, .7*solo.sum()) or np.percentile(ratios, 20) < 1.15 or np.median(ratios) > 1.85:
        return None
    valid = np.isfinite(offsets[:, 0])
    times = np.arange(len(roots))
    offsets = np.stack([np.interp(times, times[valid], values[valid]) for values in offsets.T], axis=1)
    offsets = previs_closeup._smooth(offsets, max(2, round(.15*fps)))
    if not solo.all():
        # Approach the shared framing before a second performer comes into view.
        shared = times[~solo]
        index = np.searchsorted(shared, times)
        distance = np.minimum(abs(times-shared[np.maximum(index-1, 0)]),
                              abs(times-shared[np.minimum(index, len(shared)-1)]))
        t = np.clip(distance/max(3., .4*fps), 0., 1.)
        offsets *= (t*t*(3.-2.*t))[:, None]
    if _contradicted_by_shoulders(joints, cameras, intrinsics, kp, good, solo, offsets):
        return None
    return np.einsum('tij,tj->ti', cameras[:, :3, :3], offsets)

def travelling_subject(rig, rotations, roots, cameras, intrinsics, observed, other_boxes, width, height, fps):
    """Fit only the horizontal placement of a cropped performer in a verified tracking shot."""
    box, points = observed
    if np.mean(box[:, 3] > .94 * height) < .65:
        return roots
    eyes = points[:, 1:3]
    nearest = np.argmax(points[:, 3:5, 2], axis=1) + 3
    ear = points[np.arange(len(points)), nearest]
    target = .55 * eyes[:, :, :2].mean(1) + .45 * ear[:, :2]
    good = ((eyes[:, :, 2].min(1) > .55) & (ear[:, 2] > .55)
            & (target[:, 0] > box[:, 0]) & (target[:, 0] < box[:, 2])
            & (target[:, 1] > box[:, 1]) & (target[:, 1] < box[:, 1] + .48 * (box[:, 3] - box[:, 1])))
    for shared, other in other_boxes:
        xy = target[shared]
        good[shared] &= ~((xy[:, 0] > other[:, 0]) & (xy[:, 0] < other[:, 2]) &
                          (xy[:, 1] > other[:, 1]) & (xy[:, 1] < other[:, 1] + .40 * (other[:, 3] - other[:, 1])))
    if np.mean(good) < .55:
        return roots
    head = previs_closeup.head_camera_points(rig, rotations, roots, cameras)
    if head is None:
        return roots
    center = head.mean(1)
    depth = -center[:, 2]
    good &= depth > .1
    anchors = np.flatnonzero(good)
    if len(anchors) < .55 * len(points):
        return roots
    error = target[:, 0] - (center[:, 0] / np.maximum(depth, .1) * intrinsics[:, 0, 0] + intrinsics[:, 0, 2])
    if np.median(abs(error[good])) < .03 * width:
        return roots
    ticks = np.arange(len(roots))
    shift = np.clip(error, -.14 * width, .14 * width) * depth / intrinsics[:, 0, 0]
    shift = np.interp(ticks, anchors, shift[anchors])
    radius = max(2, round(.22 * fps))
    kernel = np.hanning(2 * radius + 3)[1:-1]
    smoothed = np.convolve(np.pad(shift, radius, mode='edge'), kernel/kernel.sum(), mode='valid')
    # During long occlusions return smoothly to the body solve. A passing
    # face can neither pull the actor sideways nor change its ground height.
    pos = np.searchsorted(anchors, ticks)
    dist = np.minimum(abs(ticks - anchors[np.maximum(0,pos-1)]), abs(ticks - anchors[np.minimum(len(anchors)-1,pos)]))
    retain = np.clip(1 - dist/max(.45*fps,1), 0, 1)
    right = cameras[:, :3, 0].copy()
    right[:, 2] = 0
    right /= np.maximum(np.linalg.norm(right, axis=1, keepdims=True), 1e-6)
    rig['octap_travelling_face_samples'] = int(good.sum())
    return roots + right * (smoothed * retain**2 * (3-2*retain))[:,None]
