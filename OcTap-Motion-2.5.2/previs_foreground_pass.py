"""Track a crossing foreground head through the point where its pose crop borrows a face."""
from pathlib import Path

import numpy as np

try:
    from .previs_paired_heads import _observations, members
    from .storage import read_json
except ImportError:
    from previs_paired_heads import _observations, members
    from storage import read_json


def _exit_window(bounds, boxes, points, width, height, fps):
    start, end = bounds
    first = end - round(.85*fps)
    if first < start or end >= len(boxes) or end-first < 12:
        return None
    box = boxes[first:end]
    if not np.isfinite(box).all() or np.median(box[:, 3]) < .92*height:
        return None
    center = (box[:, 0] + box[:, 2])*.5
    direction = 1 if center[-1] > center[0] else -1
    edge = width-box[-1, 2] if direction > 0 else box[-1, 0]
    if edge > .025*width or direction*(center[-1]-center[0]) < .38*width:
        return None
    eyes, ears = points[first, 1:3], points[first, 3:5]
    if eyes[:, 2].min() < .65 or ears[:, 2].max() < .7:
        return None
    eye = eyes[:, :2].mean(0)
    size = (eye[1]-box[0, 1])*1.85
    if not .075*width < size < .28*width:
        return None
    x = .72*ears[:, 0].mean() + .28*eye[0]
    return first, end, direction, np.array([x, eye[1], size])


def _match(before, image, head, velocity):
    import cv2
    h, w = before.shape[:2]
    x, y, size = head
    # Keep only the part of the previous patch that can still be seen
    # after the next step. A full-width template picks the background at exits.
    xa = max(0, round(x-.54*size), round(-velocity)+2)
    xb = min(w, round(x+.54*size), w-round(velocity)-2)
    ya, yb = max(0, round(y-.50*size)), min(h, round(y+.37*size))
    if min(xb-xa, yb-ya) < 7:
        return None
    template = before[ya:yb, xa:xb]
    left, top = max(0, round(x-size*1.55)), max(0, round(y-size*.86))
    search = image[top:min(h, round(y+size*.86)), left:min(w, round(x+size*1.55))]
    best = None
    for scale in (.98, 1., 1.025, 1.05, 1.08):
        patch = cv2.resize(template, None, fx=scale, fy=scale)
        if np.any(np.array(search.shape[:2]) < patch.shape[:2]):
            continue
        scores = cv2.matchTemplate(search, patch, cv2.TM_CCOEFF_NORMED)
        _, score, _, pos = cv2.minMaxLoc(scores)
        if best is None or score > best[0]:
            xy = np.array([left, top])+pos+scale*(head[:2]-[xa, ya])
            best = score, np.r_[xy, size*scale]
    return best


def _follow(video, candidate, boxes, points, width, height, fps, cancel):
    import cv2
    first, end, direction, anchor = candidate
    scale = min(1., 640/width)
    cap = cv2.VideoCapture(str(video))
    rate = cap.get(cv2.CAP_PROP_FPS)
    if not np.isfinite(rate) or rate <= 0:
        cap.release()
        return None
    cursor = round(first*rate/fps)-1
    cap.set(cv2.CAP_PROP_POS_FRAMES, cursor+1)
    head = anchor*scale
    velocity = 0.
    path = []
    supported = []
    before = None
    try:
        for frame in range(first, end):
            cancel()
            step = round(frame*rate/fps)
            while cursor < step:
                ok, source = cap.read()
                if not ok:
                    return None
                image = cv2.resize(source, (round(width*scale), round(height*scale)), interpolation=cv2.INTER_AREA)
                cursor += 1
            direct = True
            if before is not None and np.mean(cv2.absdiff(before, image)) > .7:
                result = _match(before, image, head, velocity)
                if (result is None or result[0] < .68
                        or direction*(result[1][0]-head[0]) < -.06*head[2]):
                    # The head is already crossing the border. A short
                    # continuation may only reach this track's measured end.
                    edge = image.shape[1]-head[0] if direction > 0 else head[0]
                    if edge > .23*head[2] or end-frame > .15*fps or direction*velocity < .02*width*scale:
                        return None
                    head = head.copy()
                    head[0] += velocity
                    direct = False
                else:
                    measured = result[1]
                    delta = measured[0]-head[0]
                    if direction*delta > 1.:
                        velocity = delta
                    head = measured
                    head[1] = .80*head[1] + .20*(boxes[frame, 1]*scale+.57*head[2])
            extent = head.copy()/scale
            ears = points[frame, 3:5]
            span = abs(ears[0, 0]-ears[1, 0])
            if (ears[:, 2].min() >= .46 and .73*extent[2] < span < 1.55*extent[2]
                    and abs(ears[:, 0].mean()-extent[0]) < .28*extent[2]):
                extent[2] = max(extent[2], 1.14*span)
            path.append(extent)
            supported.append(direct)
            before = image
    finally:
        cap.release()
    path = np.array(path)
    edge = width-path[-1, 0] if direction > 0 else path[-1, 0]
    if edge > .08*width or np.mean(supported) < .78:
        return None
    # Approaching the camera increases the apparent head width. Once a
    # trailing ear leaves the frame, a cropped template cannot measure shrinkage.
    from scipy.ndimage import median_filter
    sizes = median_filter(path[:, 2], size=3, mode='nearest')
    if np.max(sizes[-max(4, round(.3*fps)):]) < 1.23*sizes[0]:
        return None
    path[:, 2] = np.maximum.accumulate(sizes)
    return path


def _rear_head_track(points, front, fps, repeated=()):
    """Track one ear relative to the rear person's observed eyes."""
    eyes = points[:, 1:3, :2].mean(1)
    ears = points[:, 3:5]
    confidence = ears[..., 2]
    targets = .57*eyes[:, None] + .43*ears[..., :2]
    eye_confidence = points[:, 1:3, 2]
    eyes_seen = (np.isfinite(eye_confidence) & (eye_confidence > .68)).all(1)
    supported = (eyes_seen[:, None] & np.isfinite(confidence) & (confidence > .65)
                 & np.isfinite(targets).all(2)
                 & (abs(targets[..., 0]-front[:, None, 0]) > .55*front[:, None, 2]))
    target = np.zeros_like(eyes)
    reliable = np.zeros(len(eyes), dtype=bool)
    confirm = max(2, round(.08*fps))
    transition = max(2, round(.12*fps))
    side = None
    streak = 0
    previous = None
    switch = None
    last_seen = -transition - 1
    repeated = set(repeated)
    for i, valid in enumerate(supported):
        if not valid.any():
            streak = 0
            continue
        if side is None or i-last_seen > transition:
            # A longer occlusion starts a new measured segment; an old ear
            # offset is no longer evidence after this gap.
            if i in repeated:
                continue
            side = int(np.argmax(np.where(valid, confidence[i], -np.inf)))
            previous = None
            switch = None
            streak = 0
        other = 1-side
        offsets = targets[i]-eyes[i]
        if previous is not None and valid[other]:
            # Carry the old offset on the current eyes. This follows observed
            # image motion without substituting the opposite ear at a tie.
            residual = np.linalg.norm(offsets-previous, axis=1)
            margin = max(2., .08*np.linalg.norm(offsets[0]-offsets[1]))
            preferable = (not valid[side] or
                          (confidence[i, other] > confidence[i, side]+.12
                           and residual[other]+margin < residual[side]))
            if preferable:
                streak += i not in repeated
                if streak < confirm:
                    continue
                side = other
                switch = (i, previous.copy())
            streak = 0
        else:
            streak = 0
        if not valid[side]:
            continue
        point = targets[i, side]
        if switch is not None:
            start, prior = switch
            mix = min(1., (i-start+1)/transition)
            point = eyes[i]+(1.-mix)*prior+mix*offsets[side]
            if mix == 1.:
                switch = None
            # Two individually valid ears can span the foreground. A mixed
            # candidate must still meet the same identity separation.
            if abs(point[0]-front[i, 0]) <= .55*front[i, 2]:
                continue
        target[i] = point
        reliable[i] = True
        previous = point-eyes[i]
        last_seen = i
    return target, reliable


def refine(shot, folder, data, cancel):
    if (len(shot['actors']) < 2 or data.get('motion_profile') != 'SIMPLIFIED'
            or data.get('block_model') not in ('REFERENCE','RIGIFY')):
        return
    protected = members(shot.get('paired_head_framing'), shot['actors'])
    actors = [actor for actor in shot['actors'] if actor.get('id') not in protected]
    if len(actors) < 2:
        return
    folder = Path(folder)
    manifest = read_json(folder/'people.json', {}) or {}
    source = folder/'input.mp4'
    if not manifest.get('fps') or not source.is_file():
        return
    rows = read_json(folder/'people-original.json', {}) or read_json(folder/'people-result.json', {}) or {}
    count, fps = shot['end']-shot['first'], data['fps']
    w, h = data['width'], data['height']
    frames = np.rint(np.arange(count)*manifest['fps']/fps).astype(int)
    people = []
    for actor in actors:
        bounds = actor.get('presence', {}).get('visible_range')
        if actor.get('raw_segments') or any(actor.get(k) for k in ('schematic', 'support', 'complete_partial')):
            continue
        if not bounds:
            # Two-person shots usually use the animation samples themselves
            # for visibility. This also covers older completed jobs.
            path = actor.get('data')
            if not path or not Path(path).is_file():
                continue
            with np.load(path, allow_pickle=False) as pose:
                indices = pose['indices']
            if not len(indices) or not np.all(np.diff(indices) == 1):
                continue
            bounds = (int(indices[0]), int(indices[-1])+1)
        if bounds[0] < 0 or bounds[1] > count:
            continue
        obs = _observations(folder, actor, manifest, rows.get('results', []), frames)
        if obs is not None:
            people.append((actor, bounds, *obs))
    for actor, bounds, boxes, points in people:
        candidate = _exit_window(bounds, boxes, points, w, h, fps)
        if candidate is None:
            continue
        first, end, direction, anchor = candidate
        for rival, interval, other_boxes, other in people:
            if actor is rival or interval[0] > first or interval[1] < end:
                continue
            a, b = points[first:end, 1:3], other[first:end, 1:3]
            rival_eyes = b[:, :, :2].mean(1)
            borrowed = ((np.linalg.norm(a[:, :, :2].mean(1)-rival_eyes, axis=1) < .06*w)
                        & (b[:, :, 2].min(1) > .70) & (a[:, :, 2].mean(1) < b[:, :, 2].mean(1)-.18))
            if borrowed.sum() < max(2, round(.08*fps)):
                continue
            head = _follow(source, candidate, boxes, points, w, h, fps, cancel)
            if head is None:
                continue
            relative = direction*(head[:, 0]-rival_eyes[:, 0])
            if not (relative[0] < -.16*w and relative[-1] > .13*w
                    and np.any(borrowed & (relative > .11*w))):
                continue
            # Use the far face only on both sides of the obstruction. Hold
            # neither the foreground person's false eyes nor the background pose.
            repeated = {i-first for i in shot.get('repeated_exposures', ())}
            target, reliable = _rear_head_track(other[first:end], head, fps, repeated)
            if reliable[:4].sum() < 2 or reliable[-4:].sum() < 2:
                continue
            for axis in range(2):
                target[:, axis] = np.interp(np.arange(len(target)), np.flatnonzero(reliable), target[reliable, axis])
            crossing = np.flatnonzero(direction*(head[:, 0]-target[:, 0]) >= -.45*head[:, 2])
            if not len(crossing):
                continue
            # Begin blending just before the heads meet. When both people
            # are still clear of each other, their measured arm reach is intact.
            begin = max(0, int(crossing[0])-round(.20*fps))
            actor['foreground_pass'] = dict(first=first+begin, head=head[begin:].round(3).tolist(),
                                           borrowed_frames=int(borrowed.sum()), partner=rival['id'])
            rival.setdefault('occluded_faces', []).append(dict(first=first+begin, head=target[begin:].round(3).tolist()))
            break


def measured_heading(actor,indices,rotations,cameras,fps):
    from mathutils import Matrix
    corrected=None
    for entry in actor.get('occluded_faces',[]):
        frames=np.asarray(entry.get('frontal_frames',[]))
        if not len(frames):continue
        for i in np.flatnonzero((indices>=entry['first'])&(indices<entry['first']+len(entry['head']))):
            distance=np.min(np.abs(frames-indices[i]))
            confidence=float(np.clip(1.-distance/(.46*fps),0.,1.))
            if confidence<=0:continue
            if corrected is None:corrected=rotations.copy()
            goal=Matrix(cameras[i,:3,:3].tolist()).to_quaternion()
            for joint,factor in ((12,.42),(15,.87)):
                current=Matrix(rotations[i,joint].tolist()).to_quaternion()
                corrected[i,joint]=np.asarray(current.slerp(goal,confidence*factor).to_matrix())
    return rotations if corrected is None else corrected


def fit(rig, actor, indices, rotations, roots, cameras, intrinsics, fps):
    from . import base_bodies, previs_portrait_framing
    rest = np.array([rig.data.bones[n].head_local[:] for n in base_bodies.NAMES]) @ base_bodies.MODEL_TO_BODY
    center = np.asarray(rig['octap_previs_head_center']) @ base_bodies.MODEL_TO_BODY
    width = float(rig['octap_previs_head_width'])
    roots = roots.copy()
    for entry in [actor.get('foreground_pass'), *actor.get('occluded_faces', [])]:
        if not entry:
            continue
        target = np.asarray(entry['head'])
        t = indices-entry['first']
        where = np.flatnonzero((t >= 0) & (t < len(target)))
        if not len(where):
            continue
        at = t[where]
        observed = target[at]
        fade = np.ones(len(at)) if entry.get('cut_entry') else at/max(2., .18*fps)
        if observed.shape[1] == 2:
            # Preserve the previously fitted depth of the far actor.
            head = roots[where]+previs_portrait_framing._head_offset(rotations[where], rest, center)
            depth = -np.einsum('ij,ij->i', head-cameras[where, :3, 3], cameras[where, :3, 2])
            observed = np.column_stack((observed, intrinsics[where, 0, 0]*width/np.maximum(depth, .1)))
            fade = np.minimum(fade, (len(target)-1-at)/max(2., .26*fps))
        fitted = previs_portrait_framing.frame_roots(rotations[where], rest, center, width, observed,
                                                       cameras[where], intrinsics[where])
        weight = np.clip(fade, 0., 1.)
        roots[where] += (fitted-roots[where])*(weight**2*(3.-2.*weight))[:, None]
    return roots
