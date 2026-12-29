"""Track a visible sleeve across a reverse angle and pose the same rig at the crop."""

from pathlib import Path

import numpy as np


def adjacent_cuts(data, index):
    """Return adjoining source exposures and the evidence for a possible change of viewpoint."""
    continuity = data.get('scene_continuity') or {}
    observations = {str(row['shot']): row for row in
                    (continuity.get('performance_candidates') or {}).get('shots', []) if 'shot' in row}
    views = {str(row['shot']): row for row in continuity.get('views', []) if 'shot' in row}
    shots = data['shots']
    cuts = []
    for k in range(max(1, index), min(len(shots), index + 2)):
        pair = []
        for shot, boundary in ((shots[k-1], 'end'), (shots[k], 'first')):
            ident = str(shot['id'])
            observed = observations.get(ident, {})
            layout = observed.get('layout') or {}
            pair.append(dict(shot=ident, frame=int(shot[boundary]) + int(boundary == 'first'),
                             place=views.get(ident, {}).get('place'), space=layout.get('space'),
                             framing=layout.get('framing'), subjects=observed.get('subjects', []),
                             entities=observed.get('entities', []), relations=observed.get('relations', [])))
        a, b = pair
        shared_space = a['space'] not in (None, '', 'unknown') and a['space'] == b['space']
        shared_place = bool(a['place'] and a['place'] == b['place'])
        close_sizes = {'close', 'close_up', 'extreme_close'}
        check_reverse = (shared_space or shared_place) and all(len(side['subjects']) >= 2 for side in pair) and any(
            side['framing'] in close_sizes for side in pair)
        cuts.append(dict(before=a, after=b, same_registered_place=shared_place,
                         check_reverse_angle=check_reverse))
    return cuts


def preserve_edge_position(rig, shot, actor, indices, rotations, roots, cameras, intrinsic, size, fps):
    """A partial foreground actor must not follow the other person's face across the reverse shot."""
    from .previs_closeup import head_camera_points
    from .previs_source_joints import _pair_samples

    others = [a for a in shot["actors"] if a.get("source_person_ids") != actor.get("source_person_ids")]
    if len(others) != 1:
        return roots
    other = others[0]
    pair = _pair_samples(shot, actor, other, size, fps)
    if pair is None:
        return roots
    ((frames, boxes, pose, valid), (other_frames, other_boxes, rival, rival_valid)), count, native_size = pair
    common, a, b = np.intersect1d(frames, other_frames, return_indices=True)
    width = native_size[0]
    error = np.max(np.linalg.norm(pose[a,:3,:2]-rival[b,:3,:2], axis=2), axis=1)
    same = valid[a,:3].all(1) & rival_valid[b,:3].all(1) & (error < .015*width)
    # Only a crop which expands from one edge to envelop a separate, tighter subject.
    broad = boxes[a,2]-boxes[a,0] > .88*width
    narrow = other_boxes[b,2]-other_boxes[b,0] < .75*width
    borrowed = common[same & broad & narrow]
    if len(borrowed) < max(.5*fps, .40*count):
        return roots
    start = borrowed[0]
    near = (frames < start) & (frames >= start-fps)
    sides = [(1, near & (boxes[:,0] > .43*width) & (boxes[:,2] > .97*width)),
             (-1, near & (boxes[:,2] < .57*width) & (boxes[:,0] < .03*width))]
    sign, witnesses = max(sides, key=lambda item: np.count_nonzero(item[1]))
    runs = np.split(frames[witnesses], np.flatnonzero(np.diff(frames[witnesses]) != 1)+1)
    anchor = runs[-1]
    if len(anchor) < max(4, .22*fps) or start-anchor[-1] > .65*fps:
        return roots
    # A genuinely separate visible face during the supposed overlap ends this inference.
    distinct = valid[a,:3].all(1) & rival_valid[b,:3].all(1) & (error > .12*width)
    if np.count_nonzero(distinct & (common >= start)) >= max(3, .12*fps):
        return roots
    reference = np.isin(indices, anchor)
    points = head_camera_points(rig, rotations, roots, cameras)
    if reference.sum() < 4 or points is None or np.any(-points[:,:,2] < .05):
        return roots
    head = points.mean(axis=1)
    pixel = intrinsic[:,0,0]*head[:,0]/-head[:,2] + intrinsic[:,0,2]
    edge = np.median(pixel[reference])
    if sign*(edge/size[0]-.5) < .17:
        return roots
    nearest = np.searchsorted(borrowed, indices)
    distance = np.minimum(abs(indices-borrowed[np.maximum(0,nearest-1)]),
                          abs(indices-borrowed[np.minimum(nearest,len(borrowed)-1)]))
    weight = np.clip(1-distance/max(1., .35*fps), 0., 1.)
    ramp = np.clip((indices-anchor[-1])/max(1., start-anchor[-1]), 0., 1.)
    weight *= ramp*ramp*(3-2*ramp)
    # Preserve the observed side on the same floor. Leave depth and animation to the existing solve.
    right = cameras[:,:3,0].copy()
    right[:,2] = 0.
    norm = np.linalg.norm(right, axis=1)
    if np.min(norm) < .9:
        return roots
    meters = sign*np.maximum(0., sign*(edge-pixel))*(-head[:,2])/intrinsic[:,0,0]
    rig['octap_reverse_edge_samples'] = int(len(borrowed))
    return roots + right*(meters*weight/norm**2)[:,None]


def _mask_and_band(image, tone):
    import cv2

    h, s, v = cv2.split(cv2.cvtColor(image, cv2.COLOR_BGR2HSV))
    delta = np.abs(h.astype(int) - tone)
    return ((np.minimum(delta, 180 - delta) < 18) & (s > 38) & (v > 45)).astype(np.uint8)


def _axis_sample(image, tone):
    import cv2

    h, w = image.shape[:2]
    original = _mask_and_band(image, tone)
    mask = cv2.morphologyEx(original, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    candidates = []
    for label, (x, y, sw, sh, area) in enumerate(stats[1:], 1):
        if x > 0.27 * w or sw < 0.23 * w or sw > 0.98 * w or area < 0.045 * w * h:
            continue
        region = labels == label
        # Take columnwise medians across the sleeve's outer and inner halves.
        rows = []
        for column in np.linspace(x + 0.13 * sw, x + 0.92 * sw, 11):
            xx = int(column)
            yy = np.flatnonzero(original[:, xx] & region[:, xx])
            if len(yy) >= 4:
                rows.append((column, np.median(yy)))
        if len(rows) < 7:
            continue
        P = np.array(rows)
        v1, v2, xc, yc = cv2.fitLine(P.astype(np.float32), cv2.DIST_L1, 0, 0.02, 0.02).ravel()
        if abs(v1) < 0.5:
            continue
        slope = v2 / v1
        if abs(slope) > 1.2:
            continue
        residual = abs(P[:, 1] - (yc + (P[:, 0] - xc) * slope))
        if (residual < 0.11 * h).mean() < 0.72:
            continue
        b, g, r = (v.astype(int) for v in cv2.split(image))
        skin = (r > g + 7) & (r > b * 0.77) & (r > 40)
        along = np.array([1.0, slope])
        along /= np.linalg.norm(along)
        normal = np.array([-along[1], along[0]])
        xs = np.arange(x + 0.70 * sw, min(w - 3, x + sw + 3), 2)
        ys = np.arange(-0.17 * sh, 0.17 * sh + 1, 2)
        u, vv = np.meshgrid(xs, ys)
        pts = np.stack((u, yc + (u - xc) * slope + vv), axis=-1).reshape(-1, 2)
        pts = pts[(pts[:, 1] >= 4) & (pts[:, 1] < h - 3)]
        if not len(pts):
            continue

        def score(field, distances, along=along, normal=normal, pts=pts):
            offsets = np.asarray([a * along + b * normal for a in distances for b in (-3, 0, 3)])
            coords = np.clip(np.rint(pts[:, None] + offsets).astype(int), 0, [w - 1, h - 1])
            return field[coords[:, :, 1], coords[:, :, 0]].mean(1)

        accepted = (score(original, (-12, -8, -4)) > 0.70) & (score(skin, (4, 8, 12)) > 0.55)
        cuff = pts[accepted]
        if len(cuff):
            pts = cuff
            tip = np.median(pts, axis=0)
            quality = len(pts) / max(6, sw)
            if np.ptp(pts[:, 0]) > 0.35 * sw:
                continue
        else:
            tip = np.array([x + sw * 0.96, yc + (x + sw * 0.96 - xc) * slope])
            quality = 0.0
        # Estimate the thickness of the visible cloth at the forearm.
        col = int(np.clip(tip[0] - 0.13 * sw, 0, w - 1))
        yy = np.flatnonzero(original[:, col] & region[:, col])
        yy = yy[abs(yy - (yc + (col - xc) * slope)) < 0.22 * sh]
        width = max(4, (np.ptp(yy) if len(yy) > 2 else 0.12 * sh) / np.sqrt(1 + slope * slope))
        candidates.append((area / (w * h), quality, tip, along, width))
    return max(candidates, key=lambda p: p[0] + 0.04 * min(1, p[1]), default=None)


def recover(shot, folder, output, data, boxes, cancel):
    import cv2
    from scipy.ndimage import gaussian_filter1d, median_filter

    try:
        from . import previs_within_shot as within
        from .previs_crop_continuity import write_extension
    except ImportError:
        import previs_within_shot as within
        from previs_crop_continuity import write_extension
    fps = data["fps"]
    n = shot["end"] - shot["first"]
    size = np.array([data["width"], data["height"]])
    for previous in shot["actors"]:
        if not previous.get("presence", {}).get("reacquired_head"):
            continue
        cut = within._window(previous)[1]
        opposite = [a for a in shot["actors"] if a.get("presence", {}).get("reverse_angle_head")]
        same = [
            a for a in shot["actors"] if a is not previous and a.get("color_id") == previous["color_id"]
        ]
        if len(opposite) != 1 or len(same) != 1:
            continue
        actor = same[0]
        start, end = within._window(actor)
        who = actor.get("source_person_ids", [])
        if len(who) != 1 or who[0] not in boxes or end != n or not 0.45 * fps <= start - cut <= 2.4 * fps:
            continue
        track = boxes[who[0]][start:end]
        track = track[np.isfinite(track).all(1)]
        if len(track) < 0.38 * fps or np.median((track[:, 2] - track[:, 0]) / size[0]) > 0.21:
            continue
        left = np.mean(track[:, 0] < 0.04 * size[0]) > 0.76
        right = np.mean(track[:, 2] > 0.96 * size[0]) > 0.76
        if left == right:
            continue
        cap = cv2.VideoCapture(str(Path(folder) / "input.mp4"))
        try:
            frames = within._read(cap, max(0, cut - round(1.2 * fps)), n - 1, fps, cancel)
        finally:
            cap.release()
        if cut not in within._cuts(frames) or any(k > cut for k in within._cuts(frames)):
            continue
        image_size = np.array([320, round(320 * size[1] / size[0])])
        scale = size / image_size
        # Learn the performer's garment hue below their verified face in the
        # preceding view; lighting differences can make neutral cloth appear blue.
        head = previous["occluded_faces"][-1]
        heads = np.asarray(head["head"])
        hist = np.zeros(180)
        for i in range(max(head["first"], min(frames)), cut, 4):
            x, y, w = heads[i - head["first"]] / np.array([scale[0], scale[1], scale[0]])
            im = cv2.resize(frames[i], tuple(image_size), interpolation=cv2.INTER_AREA)
            a = int(np.clip(y + 0.55 * w, 0, image_size[1]))
            b = int(np.clip(y + 1.15 * w, 0, image_size[1]))
            l = int(np.clip(x - 0.46 * w, 0, image_size[0]))
            r = int(np.clip(x + 0.46 * w, 0, image_size[0]))
            if b <= a or r <= l:
                continue
            hue, sat, val = cv2.split(cv2.cvtColor(im[a:b, l:r], cv2.COLOR_BGR2HSV))
            h = hue[(sat > 45) & (val > 45)]
            hist += np.bincount(h, minlength=180)
        if hist.sum() < 160:
            continue
        window = sum(np.roll(hist, j) for j in range(-8, 9))
        tone = int(window.argmax())
        if window[tone] < 0.50 * hist.sum() or tone < 22 or tone > 163:
            continue
        measured = {}
        for frame in range(cut, n):
            cancel()
            im = cv2.resize(frames[frame], tuple(image_size), interpolation=cv2.INTER_AREA)
            row = _axis_sample(im if left else im[:, ::-1], tone)
            if row is not None:
                _, skin, tip, along, width = row
                if skin > 0.035:
                    measured[frame] = np.r_[tip, along, width]
        keys = np.array(list(measured), int)
        if (
            len(keys) < 0.55 * (start - cut)
            or keys[0] > cut + 2
            or keys[-1] < start - 4
            or np.max(np.diff(keys)) > max(4, 0.25 * fps)
        ):
            continue
        vals = np.stack(list(measured.values()))
        if np.ptp(vals[:, 0]) < 0.17 * image_size[0] or np.median(vals[:, 2]) < 0.75:
            continue
        timeline = np.arange(cut, n)
        columns = [np.interp(timeline, keys, vals[:, j]) for j in range(5)]
        trace = np.stack(columns, axis=1)
        for first_index in range(keys[0] - cut):
            trace[first_index, :2] = vals[0, :2] + (timeline[first_index] - keys[0]) * (
                vals[1, :2] - vals[0, :2]
            ) / (keys[1] - keys[0])
        # Once the source crop clips the hand, extrapolate only if the coloured
        # sleeve still meets that edge. Otherwise preserve the original actor.
        if keys[-1] < n - 1:
            if n - 1 - keys[-1] > 0.85 * fps or vals[-1, 1] > 0.22 * image_size[1]:
                continue
            recent = keys >= keys[-1] - max(4, round(0.4 * fps))
            v = np.polyfit(keys[recent], vals[recent, :2], 1)[0]
            if v[1] >= 0:
                continue
            tail_ok = True
            for frame in range(keys[-1] + 1, n):
                im = cv2.resize(frames[frame], tuple(image_size), interpolation=cv2.INTER_AREA)
                im = im if left else im[:, ::-1]
                cloth = _mask_and_band(im, tone)[: int(0.26 * image_size[1]), : int(0.80 * image_size[0])]
                if np.count_nonzero(cloth) < 0.006 * np.prod(image_size):
                    tail_ok = False
                    break
                trace[frame - cut, :2] = vals[-1, :2] + (frame - keys[-1]) * v
            if not tail_ok:
                continue
        trace[:, :4] = gaussian_filter1d(trace[:, :4], 0.85, axis=0, mode="nearest")
        trace[:, 4] = gaussian_filter1d(
            median_filter(trace[:, 4], size=5, mode="nearest"), 1.0, mode="nearest"
        )
        if right:
            trace[:, 0] = image_size[0] - trace[:, 0]
            trace[:, 2] *= -1
        trace[:, :2] *= scale
        trace[:, 4] *= scale[1]
        with np.load(actor["data"], allow_pickle=False) as pose:
            ix = pose["indices"]
        if int(ix[0]) != start:
            continue
        ids = np.arange(start, cut - 1, -1)
        center = trace[ids - cut, :2]
        base = track[0]
        delta = center - center[0]
        bounds = np.rint(base + np.tile(delta, (1, 2))).astype(int).tolist()
        slot = next(i for i, a in enumerate(shot["actors"]) if a is actor)
        write_extension(
            actor,
            shot,
            Path(output) / f"actor-{slot + 1}",
            [(ids, center, bounds)],
            [start, end],
            "cropped_sleeve",
        )
        actor["cropped_sleeve"] = {
            "first": cut,
            "stroke": trace.round(4).tolist(),
            "side": "left" if left else "right",
            "cuff_frames": keys.tolist(),
            "hue": tone,
        }


def fit(rig, actor, indices, rotations, roots, cameras, intrinsics, width):
    from . import base_bodies, previs_deck_contact
    from .previs_geometry import PARENTS

    entry = actor["cropped_sleeve"]
    track = np.asarray(entry["stroke"])
    rows = indices - entry["first"]
    use = np.flatnonzero((rows >= 0) & (rows < len(track)))
    if not len(use):
        return rotations, roots
    rest = (
        np.array([rig.data.bones[k].head_local[:] for k in base_bodies.NAMES]) @ base_bodies.MODEL_TO_BODY
    )
    side = int(rest[17, 0] > rest[16, 0]) if entry["side"] == "left" else int(rest[17, 0] < rest[16, 0])
    chain = [16 + side, 18 + side, 20 + side, 22 + side]
    lengths = np.linalg.norm(np.diff(rest[chain], axis=0), axis=1)
    side_sign = 1.0 if entry["side"] == "left" else -1.0
    rotations = rotations.copy()
    roots = roots.copy()
    for i in use:
        sample = track[rows[i]]
        x, y, dx, dy, breadth = sample[:5]
        K = intrinsics[i]
        view = cameras[i]
        direction = view[:3, 0] * (dx / K[0, 0]) - view[:3, 1] * (dy / K[1, 1])
        direction /= max(np.linalg.norm(direction), 1e-6)
        # The wrist is visible, but the torso is cropped. Set a depth that
        # keeps the real shoulder outside and preserves the sampled sleeve width.
        torso_left = entry.get("torso_edge", "left" if side_sign > 0 else "right") == "left"
        pixels = max(0.12 * width, x if torso_left else width - x)
        depth = min(
            K[1, 1] * 0.105 / max(1, breadth),
            K[0, 0] * lengths[:2].sum() * abs(dx) / (pixels + 0.085 * width),
        )
        target = view[:3, 3] + view[:3, :3] @ (
            np.array([(x - K[0, 2]) / K[0, 0], -(y - K[1, 2]) / K[1, 1], -1]) * depth
        )
        basis = view[:3, :3]
        upper_direction = direction
        if len(sample)==7:
            # The receiving camera sees the partner's near shoulder. Keep the
            # torso on its observed edge while the two arm segments follow the bend.
            if (rest[chain[0],0] > 0) != torso_left:
                basis = basis @ np.diag([-1.,1.,-1.])
            upper_direction = view[:3,0]*(sample[5]/K[0,0])-view[:3,1]*(sample[6]/K[1,1])
            upper_direction /= max(np.linalg.norm(upper_direction),1e-6)
        rotations[i] = basis
        for index in range(len(chain) - 1):
            parent, child = chain[index : index + 2]
            original = basis @ (rest[child] - rest[parent])
            original /= max(1e-8, np.linalg.norm(original))
            rotations[i, parent] = previs_deck_contact._rotate(original, upper_direction if index==0 else direction, np.pi) @ basis
        rotations[i, chain[-1]] = rotations[i, chain[-2]]
        joint = chain[2]
        offset = np.zeros(3)
        while joint:
            par = PARENTS[joint]
            offset += rotations[i, par] @ (rest[joint] - rest[par])
            joint = par
        roots[i] = target - offset
    if track.shape[1] == 7:
        from .previs_observed_arms import rest_arm_clearance
        spare = 1 - side
        chain = [16 + spare, 18 + spare, 20 + spare, 22 + spare]
        rotations[np.ix_(use, chain)] = rotations[np.ix_(use, chain)] @ rest_arm_clearance(rig, rest, rotations[use], roots[use], spare)
    return rotations, roots
