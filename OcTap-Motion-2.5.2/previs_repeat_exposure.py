"""Keep generated FK and camera motion on the source shot's exposure cadence."""
import math

import numpy as np


def _static_compression_edges(before, after, patches):
    """A few coded edges can differ, but independent local motion cannot."""
    import cv2

    active = patches > 4.
    if patches.max() > 8. or active.mean() > .0003:
        return False
    mask = cv2.dilate(active.astype(np.uint8), np.ones((31, 31), np.uint8))
    points = cv2.goodFeaturesToTrack(before, 64, .025, 3, mask=mask)
    if points is None or len(points) < 8:
        return False
    following, status, _ = cv2.calcOpticalFlowPyrLK(before, after, points, None, winSize=(9, 9), maxLevel=1)
    if following is None:
        return False
    returned, consistent, _ = cv2.calcOpticalFlowPyrLK(after, before, following, None, winSize=(9, 9), maxLevel=1)
    if returned is None:
        return False
    kept = status[:, 0].astype(bool) & consistent[:, 0].astype(bool)
    kept &= np.linalg.norm((returned - points)[:, 0], axis=1) <= .4
    if kept.sum() < max(8, .7 * len(points)):
        return False
    speed = np.linalg.norm((following - points)[kept, 0], axis=1)
    return np.median(speed) <= .45 and np.quantile(speed, .9) <= .6 and np.max(speed) <= 1.


def _compressed_hold(previous, current):
    """Reject real local motion on a suspected re-encoded duplicate exposure."""
    import cv2

    before = cv2.cvtColor(previous, cv2.COLOR_BGR2GRAY)
    after = cv2.cvtColor(current, cv2.COLOR_BGR2GRAY)
    residual = cv2.absdiff(cv2.GaussianBlur(before, (5, 5), 1.1),
                           cv2.GaussianBlur(after, (5, 5), 1.1))
    if residual.mean() > .55:
        return False
    patches = cv2.boxFilter(residual, cv2.CV_32F, (12, 12))
    if patches.max() > 4. and not _static_compression_edges(before, after, patches):
        return False
    h, w = before.shape
    if max(h,w) > 800:
        scale = 800 / max(h,w)
        size = (max(1,round(w*scale)),max(1,round(h*scale)))
        before = cv2.resize(before,size,interpolation=cv2.INTER_AREA)
        after = cv2.resize(after,size,interpolation=cv2.INTER_AREA)
        h,w = before.shape
    if min(h,w) < 32:
        return False
    # Collect features across the whole view. A textured backdrop alone must
    # not establish the timing of a small, separately moving foreground actor.
    points, tiles = [], []
    for y in range(3):
        for x in range(4):
            top,left = y*h//3, x*w//4
            view = before[top:(y+1)*h//3,left:(x+1)*w//4]
            corners = cv2.goodFeaturesToTrack(view, 16, .025, 4)
            if corners is not None:
                points.extend(corners.reshape(-1,2) + (left,top))
                tiles.extend([y*4+x]*len(corners))
    if len(points) < 24:
        return False
    points = np.asarray(points,np.float32).reshape(-1,1,2)
    target, valid, _ = cv2.calcOpticalFlowPyrLK(before,after,points,None,winSize=(15,15),maxLevel=2)
    if target is None:
        return False
    back, consistent, _ = cv2.calcOpticalFlowPyrLK(after,before,target,None,winSize=(15,15),maxLevel=2)
    if back is None:
        return False
    active = valid.ravel().astype(bool) & consistent.ravel().astype(bool)
    active &= np.linalg.norm((back-points)[:,0],axis=1) <= .6
    if active.sum() < max(24,.8*len(points)):
        return False
    travel = np.linalg.norm((target-points)[active,0],axis=1)
    tiles = np.asarray(tiles)[active]
    covered = [travel[tiles==tile] for tile in np.unique(tiles) if (tiles==tile).sum()>=3]
    return (len(covered) >= 6 and np.median(travel) <= .17 and np.quantile(travel,.9) <= .45
            and all(np.median(group) <= .4 for group in covered)
            and np.count_nonzero(travel>1.0) < 3)


def _distributed_hold(previous, current):
    """Measure bidirectional motion in textured regions throughout the frame."""
    import cv2

    before = cv2.cvtColor(previous, cv2.COLOR_BGR2GRAY)
    after = cv2.cvtColor(current, cv2.COLOR_BGR2GRAY)
    residual = cv2.absdiff(cv2.GaussianBlur(before, (5, 5), 1.1),
                           cv2.GaussianBlur(after, (5, 5), 1.1))
    if residual.mean() > .26 or min(before.shape) < 64:
        return False

    # A small changed foreground patch can fit between the sampled tracks.
    patches = cv2.boxFilter(residual, cv2.CV_32F, (12, 12))
    if patches.max() > 10.:
        return False

    height, width = before.shape
    grid_rows, grid_columns = 4, 6
    points, labels, bounds = [], [], []
    for y in range(grid_rows):
        for x in range(grid_columns):
            top, bottom = y * height // grid_rows, (y + 1) * height // grid_rows
            left, right = x * width // grid_columns, (x + 1) * width // grid_columns
            bounds.append((slice(top, bottom), slice(left, right)))
            features = cv2.goodFeaturesToTrack(before[top:bottom, left:right], 40, .015, 5)
            if features is not None:
                points.extend(features.reshape(-1, 2) + (left, top))
                labels.extend([y * grid_columns + x] * len(features))
    if len(points) < 128:
        return False

    points = np.asarray(points, np.float32).reshape(-1, 1, 2)
    labels = np.asarray(labels)
    target, status, _ = cv2.calcOpticalFlowPyrLK(before, after, points, None, winSize=(19, 19), maxLevel=2)
    if target is None or status is None:
        return False
    returned, consistent, _ = cv2.calcOpticalFlowPyrLK(after, before, target, None, winSize=(19, 19), maxLevel=2)
    if returned is None or consistent is None:
        return False
    good = status.ravel().astype(bool) & consistent.ravel().astype(bool)
    good &= np.linalg.norm((returned - points)[:, 0], axis=1) < .35
    if good.sum() < .55 * len(points):
        return False
    travel = np.linalg.norm((target - points)[good, 0], axis=1)
    if np.quantile(travel, .9) > .4 or np.count_nonzero(travel > 2.) > 4:
        return False

    # Dark or featureless regions may yield too few reliable tracks.
    # Check their native-resolution local residual instead of treating
    # missing optical flow as stillness.
    tracked_tiles = 0
    point_counts = np.bincount(labels, minlength=len(bounds))
    tracked_labels = labels[good]
    for tile, crop in enumerate(bounds):
        group = travel[tracked_labels == tile]
        small_reliable_group = len(group) >= 5 and len(group) >= .7 * point_counts[tile]
        if len(group) < 8 and not small_reliable_group:
            region = patches[crop]
            if region.max() > 4. or region.mean() > .45:
                return False
            continue
        if np.median(group) > .5 or np.quantile(group, .9) > 1.3:
            return False
        tracked_tiles += int(len(group) >= 8)
    return tracked_tiles >= 16


def _supported_cadence(index, stamps):
    """A cadence can survive an unverified intermediate exposure in this shot."""
    for period in range(2, 9):
        window = [s for s in range(index - 5*period, index + 5*period + 1)
                  if s != index and s in stamps]
        aligned = [s for s in window if (s-index) % period == 0]
        if (len(aligned) >= 4 and len(window) - len(aligned) <= 1
                and min(abs(s-index) for s in aligned) <= 2*period):
            return True
    return False


def _fractional_cadence(verified, quiet, fps, *, bracketed=False):
    """Confirm a sampled repeat interval, optionally requiring its two neighbours."""
    if len(quiet) < 5 or not math.isfinite(fps) or fps <= 0:
        return set()
    samples = np.asarray(sorted(quiet))
    periods = np.arange(3., 1.25 * fps + .125, .25)
    supported = set()
    tolerance = .8 if bracketed else 1.125
    for index in verified & quiet:
        relative = samples - index
        relative = relative[np.abs(relative) <= math.ceil(7.5 * fps)]
        for period in periods:
            positions = np.rint(relative / period)
            aligned = (np.abs(relative - positions * period) <= tolerance) & (np.abs(positions) <= 6)
            slots = np.unique(positions[aligned])
            if bracketed and not {-1, 1}.issubset(slots):
                continue
            if len(slots) >= 5 and slots[-1] - slots[0] + 1 <= len(slots) + 1:
                supported.add(index)
                break
    return supported


def sampled_hold_rows(indices, repeated):
    """Map a held exposure to its predecessor within an observed actor run."""
    rows = np.arange(len(indices))
    lookup = {int(frame): number for number, frame in enumerate(indices)}
    for frame in sorted(repeated):
        if frame in lookup and frame - 1 in lookup:
            rows[lookup[frame]] = rows[lookup[frame - 1]]
    return rows


def repeats(source, shots, cancel):
    import cv2
    cap = cv2.VideoCapture(str(source))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        for shot in shots:
            first, end = shot['first'], shot['end']
            if not cap.set(cv2.CAP_PROP_POS_FRAMES, first) and first != 0:
                continue
            exact, candidates, compressed, motion = [], [], [], []
            verified, distributed = set(), set()
            pending = None
            prev = None
            for index in range(first, end):
                cancel()
                ok, im = cap.read()
                if not ok:
                    break
                if prev is not None:
                    diff = cv2.absdiff(prev, im)
                    level = float(np.mean(diff))
                    motion.append(level)
                    if pending is not None:
                        previous_level = motion[-2]
                        if level >= max(2.5, 8 * previous_level) and _distributed_hold(pending, prev):
                            distributed.add(index - 1)
                    pending = (prev if len(motion) > 1 and 0 < level <= .45
                               and motion[-2] >= max(2.5, 8 * level) else None)
                    if level == 0:
                        exact.append(index)
                    elif level <= .30:
                        peaks = diff.max(axis=2)
                        patches = cv2.boxFilter(peaks, cv2.CV_32F, (8, 8), normalize=True)
                        if patches.max() <= 8 and np.mean(peaks > 5) <= .01:
                            candidates.append(index)
                            if _compressed_hold(prev, im):
                                verified.add(index)
                        elif _compressed_hold(prev, im):
                            verified.add(index)
                            compressed.append(index)
                    elif level <= 1.3 and _compressed_hold(prev, im):
                        verified.add(index)
                        compressed.append(index)
                prev = im
            else:
                near = []
                for index in candidates:
                    t = index - first - 1
                    if 0 < t < len(motion) - 1 and min(motion[t-1], motion[t+1]) >= max(1.5, 16 * motion[t]):
                        near.append(index)
                for index in compressed:
                    t = index - first - 1
                    if 0 < t < len(motion) - 1 and min(motion[t-1], motion[t+1]) >= max(2., 6*motion[t]):
                        near.append(index)
                stamps = set(near) | set(exact)
                isolated = set(near)
                for index in exact:
                    t = index - first - 1
                    if 0 < t < len(motion)-1 and min(motion[t-1], motion[t+1]) >= 1.5:
                        isolated.add(index)
                measured = set(exact)
                for index in near:
                    if any((index-step in stamps and index+step in stamps)
                           or (index+step in stamps and index+2*step in stamps)
                           or (index-step in stamps and index-2*step in stamps) for step in range(2, 9)):
                        measured.add(index)
                    elif index in verified and _supported_cadence(index, isolated):
                        measured.add(index)
                # Brightness contrast establishes phase only. Each adopted
                # exposure independently passes the local motion check.
                quiet = {first + i + 1 for i in range(1, len(motion) - 1)
                         if motion[i] <= .75 and min(motion[i-1], motion[i+1]) >= max(1.5, 6 * motion[i])}
                measured.update(_fractional_cadence(verified, quiet, fps))
                if distributed - measured:
                    # The brightness cadence supplies neighbouring witnesses.
                    # Only the independently checked frame may be held.
                    strong_quiet = {first + i + 1 for i in range(1, len(motion) - 1)
                                    if motion[i] <= .77 and min(motion[i-1], motion[i+1]) >= max(2.5, 8 * motion[i])}
                    measured.update(_fractional_cadence(distributed - measured, strong_quiet, fps, bracketed=True))
                if measured:
                    shot['repeated_exposures'] = sorted(int(i - first) for i in measured)
    finally:
        cap.release()


def _hold_visibility(curve, frames):
    """Move a generated visibility transition to the next distinct exposure."""
    points = curve.keyframe_points
    if any(key.interpolation != 'CONSTANT' or abs(key.co.x-round(key.co.x)) >= .001
           for key in points):
        return 0
    authored = {round(key.co.x): key for key in points}
    restore = {}
    replacements = {}
    held = set(frames)
    for start in frames:
        if start-1 in held:
            continue
        end = start
        while end+1 in held:
            end += 1
        old = curve.evaluate(start-1)
        for frame in range(start, end+1):
            if frame in authored and authored[frame].co.y != old:
                replacements[frame] = old
        if end+1 not in authored and curve.evaluate(end+1) != old:
            restore[end+1] = curve.evaluate(end+1)
    for frame, value in replacements.items():
        authored[frame].co.y = value
    for frame, value in restore.items():
        points.insert(frame, value, options={'FAST'}).interpolation = 'CONSTANT'
    if replacements:
        curve.update()
    return len(replacements)


def hold_curves(objects, new_actions, shots):
    """Touch only the action slots created from this source, on dense channels."""
    from .compat import action_curves
    cuts = {str(s['id']): [s['first'] + i + 1 for i in s.get('repeated_exposures', ())
                           if 0 < i < s['end'] - s['first']] for s in shots}
    seen = set()
    changed = 0
    for obj in objects:
        frames = cuts.get(str(obj.get('octap_previs_shot_id')), [])
        if not frames:
            continue
        for owner in (obj, obj.data):
            ad = getattr(owner, 'animation_data', None)
            if not ad or ad.action not in new_actions or (ad.action, ad.action_slot) in seen:
                continue
            seen.add((ad.action, ad.action_slot))
            for curve in action_curves(ad.action, ad.action_slot, require_slot=True):
                points = curve.keyframe_points
                if not len(points) or curve.modifiers or curve.mute or curve.lock:
                    continue
                if curve.data_path in ('hide_render', 'hide_viewport'):
                    changed += _hold_visibility(curve, frames)
                    continue
                # An actor can disappear on the next exposure. For a dense FK
                # channel ending on a held image, preserve its old value beyond
                # the visible interval before changing the last authored key.
                last_frame = round(points[-1].co.x)
                if (last_frame in frames and len(points) >= 2
                        and curve.extrapolation == 'CONSTANT' and points[-1].interpolation == 'LINEAR'
                        and abs(points[-1].co.x-last_frame) < .001
                        and abs(points[-2].co.x-(last_frame-1)) < .001
                        and (last_frame-1 in frames or points[-1].co.y != points[-2].co.y)):
                    restore = points.insert(last_frame+1, curve.evaluate(last_frame+1), options={'FAST'})
                    restore.interpolation = 'LINEAR'
                # The source clock is stored in seconds; conversion back to
                # Blender frames can place an authored integer 0.00002 away.
                keys = {round(k.co.x): k for k in points if abs(k.co.x-round(k.co.x)) < .001}
                values = {f: curve.evaluate(f-1) for f in frames if f in keys}
                dirty = False
                for frame in frames:
                    previous, current = keys.get(frame-1), keys.get(frame)
                    if previous is None or current is None or frame + 1 not in keys:
                        continue
                    target = values.get(frame-1, values[frame]) if frame-1 in frames else values[frame]
                    values[frame] = target
                    delta = target - current.co.y
                    if delta:
                        offset = frame - current.co.x
                        current.co = (frame, target)
                        current.handle_left.x += offset
                        current.handle_right.x += offset
                        current.handle_left.y += delta
                        current.handle_right.y += delta
                        changed += 1
                        dirty = True
                if dirty:
                    curve.update()
    return changed
