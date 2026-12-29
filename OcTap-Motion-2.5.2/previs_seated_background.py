"""Separate briefly exposed passengers from the cast established by reverse shots."""

import json

import numpy as np


def _exit_trace(part, info, track, direction, width, height, length, cancel):
    """Follow a departing head and shoulder beyond the last full person detection."""
    import cv2

    if not info:
        return None
    first, keypoints, rate = info
    k = keypoints[:length - first]
    if len(k) < .45 * rate or first + len(k) >= length:
        return None
    nose = k[:, 0, :2]
    ear = max((k[:, 3], k[:, 4]), key=lambda e: np.median(np.abs(nose[:, 0]-e[:, 0])))
    span = np.abs(nose[:, 0] - ear[:, 0])
    good = ((span > .07 * height) & (span < .58 * height)
            & (ear[:, 2] > .23) & (k[:, 0, 2] > .28))
    times = np.arange(len(k))
    if good.mean() < .65:
        return None
    size = float(np.median(span[good]) * 1.38)
    head = .53 * ear[:, :2] + .47 * nose
    head[:, 1] -= .19 * span
    head = np.column_stack([np.interp(times, times[good], col[good]) for col in head.T])
    speed = float(np.median(np.diff(head[max(0, len(head)-13):, 0])))
    if direction * speed < .004 * width:
        return None
    # The bottom of the near occupant is cropped. When even the wrists have
    # little direct support, retain the best observed arm pose for the exit.
    arms = k[:, 7:11, 2]
    anchor = int(np.argmax(np.min(arms[:max(3, len(k)//2)], axis=1)))
    hold_arms = np.mean(np.min(arms, axis=1) > .42) < .2
    cap = cv2.VideoCapture(str(part / "people-input.mp4"))
    centers = []
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, first)
        predicted = head[0, 0]
        velocity = speed
        for t in range(min(length-first, len(k) + round(rate))):
            cancel()
            ok, im = cap.read()
            if not ok:
                break
            sx = im.shape[1]/width
            # Learn the garment's chroma independently from the adjacent seats.
            # A fading face detector frequently migrates onto the seat behind it.
            band = im[round(.26*im.shape[0]):round(.76*im.shape[0])].astype(np.float32)
            blue, green, red = band.transpose(2, 0, 1)
            color = np.stack((red-green, red-blue), axis=-1)
            if not t:
                x0, _, x1, _ = np.asarray(track["boxes"][0]) * sx
                bw = x1-x0
                def sample(lo, hi):
                    return color[:, max(0, round(x0+lo*bw)):min(im.shape[1], round(x0+hi*bw))].reshape(-1, 2)
                body = sample(.36, .63)
                sides = np.concatenate([sample(-.36, -.08), sample(1.08, 1.36)])
                if min(len(body), len(sides)) < 16:
                    return None
                axis = np.median(body, axis=0) - np.median(sides, axis=0)
                distance = np.linalg.norm(axis)
                if distance < 12:
                    return None
                axis /= distance
                cutoff = np.percentile(body @ axis, 25) - max(2., .09 * distance)
                if np.mean(sides @ axis > cutoff) > .18:
                    return None
            counts = (color[:, :, 0]*axis[0] + color[:, :, 1]*axis[1] > cutoff).mean(0)
            smooth = max(3, round(im.shape[1] * .006))
            edges = np.diff(np.r_[0, np.convolve(counts, np.ones(smooth)/smooth, "same") > .35, 0].astype(int))
            segments = []
            for lo, hi in zip(np.flatnonzero(edges==1), np.flatnonzero(edges==-1)):
                lo, hi = lo/sx, hi/sx
                if hi-lo < max(3., .035 * size) or hi-lo > 1.9 * size:
                    continue
                clipped = (direction > 0 and hi > width*.985) or (direction < 0 and lo < width*.015)
                if t and clipped:
                    mid = lo+.5*span0 if direction > 0 else hi-.5*span0
                else:
                    mid = .5*(lo+hi)
                if abs(mid-predicted) < .60*size:
                    segments.append((abs(mid-predicted)-.12*(hi-lo), mid, hi-lo))
            if segments:
                _, x, extent = min(segments)
                if not t:
                    if extent < .48*size:
                        return None
                    offset = head[0, 0]-x
                    span0 = extent
                elif t <= min(5, len(head)-1) and abs(x+offset-head[t, 0]) > .28*size:
                    return None
                if centers:
                    velocity = .5*velocity + .5*(x+offset-centers[-1][0])
                x += offset
            else:
                if not centers or t < len(head) or direction*(centers[-1][0]-(.5+.5*direction)*width) < -.2*size:
                    return None
                x = centers[-1][0]+velocity
            y = head[min(t, len(head)-1), 1]
            centers.append([x, y])
            predicted = x - offset + velocity
            if t >= len(head) and direction*(x-(.5+.5*direction)*width) >= 1.05*size:
                break
    finally:
        cap.release()
    if len(centers) <= len(head) or direction*(centers[-1][0]-(.5+.5*direction)*width) < .65*size:
        return None
    return dict(start=int(first), fps=float(rate), anchor=anchor, hold_arms=bool(hold_arms),
                samples=np.column_stack((centers, np.full(len(centers), size))).round(3).tolist())


def fit_exit(rig, record, indices, rotations, cameras, intrinsics, fps):
    from . import previs_cropped_dialogue

    samples = np.asarray(record["samples"])
    ticks = np.arange(len(samples)) + record["start"]
    times = indices * record["fps"] / fps
    target = np.column_stack([np.interp(times, ticks, col) for col in samples.T])
    posed = rotations.copy()
    if record["hold_arms"]:
        anchor = int(np.argmin(abs(times - (record["start"] + record["anchor"]))))
        # Absolute joint rotations share the torso's frame on this passive
        # passenger. Keep its measured sitting pose while the camera tracks.
        posed[:, 13:22] = (posed[:, 9] @ posed[anchor, 9].T)[:, None] @ posed[anchor, 13:22]
    return posed, previs_cropped_dialogue._frame(rig, posed, cameras, intrinsics, target)


def _trace_seated_entry(part, record, width, height, length, cancel):
    """Continue a seated head backward only while its own image features remain visible."""
    import cv2

    ticks = np.asarray(record["indices"],dtype=int) + record["start"]
    rate = record["fps"]
    anchor = int(ticks[0])
    if anchor < 2 or len(ticks) < 8 or anchor > min(.65*length, round(3*rate)):
        return None
    sample = np.asarray(record["samples"][0], dtype=float)
    cap = cv2.VideoCapture(str(part/"people-input.mp4"))
    try:
        frames = []
        for _ in range(anchor + 1):
            cancel()
            ok, image = cap.read()
            if not ok:
                return None
            if not frames:
                scale = min(1.0, 720.0 / image.shape[1])
                dims = (round(scale * image.shape[1]),round(scale * image.shape[0]))
            small = cv2.resize(image, dims, interpolation=cv2.INTER_AREA)
            frames.append(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
    finally:
        cap.release()
    units = np.asarray(dims) / [width, height]
    center = (sample[:2] * units).astype(np.float32)
    radius = float(sample[2] * units[0] * .45)
    if radius < 6:
        return None
    mask = np.zeros_like(frames[-1])
    cv2.ellipse(mask,tuple(np.rint(center).astype(int)),(round(radius),round(radius)),0,0,360,255,-1)
    pts = cv2.goodFeaturesToTrack(frames[-1],55,.009,max(2.,radius / 12),mask=mask)
    if pts is None or len(pts) < 7:
        return None
    points = pts.reshape(-1, 2)
    # Original points stay attached to their own texture. Re-seeding while hidden
    # would silently start following an adjacent seat or another passenger.
    minimum_features = max(5, int(np.ceil(.12 * len(points))))
    traced = []
    for t in range(anchor - 1, -1, -1):
        cancel()
        old, new = frames[t + 1], frames[t]
        inferred, valid, _ = cv2.calcOpticalFlowPyrLK(old, new, points, None, winSize=(15, 15), maxLevel=2)
        if inferred is None:
            break
        reverse, back, _ = cv2.calcOpticalFlowPyrLK(new, old, inferred, None, winSize=(15, 15), maxLevel=2)
        if reverse is None:
            break
        mask = ((valid.ravel()>0)&(back.ravel()>0)&(np.linalg.norm(reverse-points,axis=1)<1.)
                &(inferred[:,0]>=1)&(inferred[:,0]<dims[0]-1)&(inferred[:,1]>=1)&(inferred[:,1]<dims[1]-1))
        if mask.sum() < minimum_features:
            break
        delta = inferred - points
        movement = np.median(delta[mask], axis=0)
        mask &= np.linalg.norm(delta-movement,axis=1)<max(1.5,radius * .07)
        if mask.sum() < minimum_features or np.linalg.norm(movement)> .38 * radius:
            break
        movement = np.median(delta[mask], axis=0)
        center += movement
        points = inferred[mask]
        if np.max(np.ptp(points,axis=0))<.27*radius:
            break
        traced.append((t, center.copy() / units))
    if len(traced)<max(3,round(rate*.18)):
        return None
    # A missing start within a shot is safe only at its cut, or when the head
    # actually crosses the image edge. Do not pop a full head into mid-frame.
    first, xy = traced[-1]
    margin = .5*sample[2]
    if first>0 and min(xy[0],width-xy[0],xy[1],height-xy[1])>margin*.45:
        return None
    rows = []
    for tick, xy in reversed(traced):
        shoulder = sample[3:] + xy - sample[:2]
        rows.append((tick, [*xy.tolist(), float(sample[2]), *shoulder.tolist()]))
    return rows


def _background_reason(track, actor, pose, width, height, length):
    runs = track.get("runs", [])
    boxes = np.asarray([box[:4] for run in runs for box in run.get("boxes", [])])
    if not len(boxes) or len(boxes) > .48 * length:
        return None
    left, top, right, bottom = np.median(boxes, axis=0)
    if (right - left) > .12 * width:
        return None
    missing = actor.get("quality", {}).get("unobserved_frames", 0)
    if pose is None:
        # Fragment completion can fill a long interval from intermittent detections
        # of a distant seated silhouette. Its standing solve is not a visible pose.
        if (actor.get("raw_segments") and len(runs) > 1 and missing >= len(boxes) * .65
                and np.ptp(boxes[:, [0, 2]].mean(1)) < .45 * (right - left)):
            return "intermittent background silhouette without a continuous pose"
        return None
    joints = pose[1]
    limbs = joints[:, [5, 6, 7, 8, 11, 12, 13, 14], 2]
    torso_supported = (limbs[:, :2].min(1) > .38) & (limbs[:, 4:6].max(1) > .38)
    if ((bottom - top) < .62 * height and np.mean(torso_supported) < .15
            and np.median(limbs) < .29):
        return "partly visible background passenger without a supported body"
    return None


def refine(shots, actors_by_shot, current, width, height, fps, cancel):
    """Called only after independent frontal wardrobe and shared profiles agree."""
    next_id = 1 + max((int(a["id"]) for s in shots for a in s["actors"]
                       if str(a.get("id", "")).isdigit()), default=0)
    for shot, part, observations in actors_by_shot:
        if shot["id"] not in current or len(shot["actors"]) < 2:
            continue
        try:
            manifest = json.loads((part / "people.json").read_text("utf8"))
        except (ValueError, OSError):
            continue
        tracks = {str(track["id"]): track for track in manifest.get("tracks", [])}
        rate = manifest.get("fps") or fps
        length = round((shot["end"] - shot["first"]) * rate / fps)
        retained, omitted = [], []
        for actor, pose in observations:
            ids = actor.get("source_person_ids", [])
            track = tracks.get(str(ids[0]), {}) if len(ids) == 1 else {}
            reason = None
            if not (actor.get("seated_profile") or actor.get("schematic")):
                reason = _background_reason(track, actor, pose, width, height, length)
            if reason:
                omitted.append({"source_person_ids": ids, "reason": reason})
            else:
                retained.append(actor)
        if omitted and retained:
            shot["actors"] = retained
            shot["background_passengers"] = omitted

        # A foreground passenger can leave at one edge while a known speaker
        # enters from the opposite edge during the same lateral camera move.
        # Do not merge them merely because they were never seen together.
        for speaker in shot["actors"]:
            if not speaker.get("seated_profile"):
                continue
            record = speaker["seated_profile"]
            entry = _trace_seated_entry(part, record, width, height, length, cancel)
            if entry:
                old_ticks = np.asarray(record["indices"]) + record["start"]
                start = entry[0][0]
                record["indices"] = [t - start for t, _ in entry] + (old_ticks - start).tolist()
                record["samples"] = [sample for _, sample in entry] + record["samples"]
                record["start"] = start
                record["entry_frames"] = len(entry)
            for other in shot["actors"]:
                if other.get("seated_profile") or other.get("schematic") or other["id"] != speaker["id"]:
                    continue
                actor_ids = other.get("source_person_ids", [])
                if len(actor_ids) != 1:
                    continue
                sruns = tracks.get(str(speaker["source_person_ids"][0]), {}).get("runs", [])
                oruns = tracks.get(str(actor_ids[0]), {}).get("runs", [])
                if len(sruns) != 1 or len(oruns) != 1:
                    continue
                lead, follow = oruns[0], sruns[0]
                if not 0 <= follow["first"] - (lead["first"] + len(lead["boxes"])) < .70 * rate:
                    continue
                before, after = (np.asarray(r["boxes"])[:, [0, 2]].mean(1) for r in (lead, follow))
                if min(len(before), len(after)) < 6:
                    continue
                travel = np.sign(before[-1] - before[0])
                if (travel * (before[-1] - after[0]) < .78 * width
                        or travel * (before[-1] - before[0]) < .15 * width
                        or travel * (after[-1] - after[0]) < .10 * width):
                    continue
                other["previous_cast_id"] = other["id"]
                other["id"] = other["color_id"] = str(next_id)
                next_id += 1
                info = next((pose for actor, pose in observations if actor is other), None)
                exit_trace = _exit_trace(part, info, lead, travel, width, height, length, cancel)
                if exit_trace:
                    other["passenger_exit"] = exit_trace
