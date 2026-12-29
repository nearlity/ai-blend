"""Veto a narrow rigid background detection before body inference.

A missing detection, a static subject or a one-person caption alone cannot
exclude anyone. Retain all raw detections and measurements in the manifest.
"""
from pathlib import Path
from zipfile import BadZipFile

import cv2
import numpy as np


def _pair(manifest, job, focus):
    tracks = manifest['tracks']
    cast = job.get('world_cast') or {}
    people = cast.get('entities') or []
    owner = focus.get('semantic_tracks') or {}
    if (len(tracks) != 2 or len(owner) != 1 or len(people) != 1
            or people[0].get('role') != 'principal' or people[0]['id'] not in owner.values()
            or cast.get('temporal_observations') or manifest.get('contact_groups')
            or job.get('person_hints') or job.get('travelling_cast') or job.get('preserve_existing_cast')
            or any(job.get('cast_signature') or ()) or job.get('previous_anthropomorphic')
            or any(t.get('region_confirmed') for t in tracks)
            or any(e.get('kind') != 'crossing' or not e.get('depth_separated')
                   for e in manifest.get('overlap_events', []))):
        return
    if set(focus['selected_ids']) != {t['id'] for t in tracks} or focus['suppressed_ids']:
        return
    main, edge = sorted(tracks, key=lambda t: t['id'] not in owner)
    if (main['id'] not in owner or edge['id'] in owner
            or focus['reasons'].get(edge['id']) == 'source_confirmed_travel'
            or edge.get('pose_source') != 'vitpose_h_full_frame'
            or len(edge.get('source_ids', [])) != 1):
        return

    # Require continuous direct observations from the first frame, a later
    # foreground crossing and a separate exposure after the detector stopped.
    n, fps = manifest['frames'], manifest['fps']
    end = edge['end']
    if (main['end'] != n or not max(.5*n, fps, 16) <= end <= min(n-3, 8*fps)
            or Path(manifest['source']).name != 'input.mp4' or manifest.get('start_seconds', 0)):
        return
    boxes = []
    for track in (main, edge):
        if len(track['runs']) != 1:
            return
        run = track['runs'][0]
        a = np.asarray(run['boxes'], float)
        if (run['first'] or run['end'] != track['end'] or a.shape != (track['end'], 4)
                or len(run['observed']) != len(a) or not all(run['observed'])
                or not np.isfinite(a).all() or (a[:, 2:] <= a[:, :2]).any()):
            return
        boxes.append(a)
    actor, target = boxes
    width, height = manifest['width'], manifest['height']
    x, y, r, b = target.T
    right = x[0] > width/2
    margin = width-r if right else x
    if (margin.min() < .01*width or margin.max() > .16*width
            or y.min() < .01*height or b.max() > .99*height
            or (r-x).max() > .13*width or np.median((r-x)/(b-y)) > .26):
        return
    if right and actor[0, 2] >= x[0] or not right and actor[0, 0] <= r[0]:
        return
    covered = np.minimum(actor[end:, 2:], target[-1, 2:]) - np.maximum(actor[end:, :2], target[-1, :2])
    if np.count_nonzero((covered > .5*(target[-1, 2:]-target[-1, :2])).all(axis=1)) < 3:
        return
    return edge, actor, target, right


def _contradiction(edge, boxes, right, clock):
    end = len(boxes)
    with np.load(edge['pose_observations'], allow_pickle=False) as data:
        if (not np.array_equal(clock, data['decoded_source_frames'])
                or not (data['observation_kind'][:end] == 1).all()
                or not data['measured_joints'][:end].all()):
            return
        p = data['keypoints'][:end]
    if p.shape != (end, 17, 3) or not np.isfinite(p).all():
        return
    x, y, r, b = boxes.T
    shoulders = p[:, 5:7]
    outside = (shoulders[:, :, 0] > r[:, None] if right else shoulders[:, :, 0] < x[:, None])
    # Both shoulders are consistently in the wall beyond the box, and the
    # most reliable shoulder is well above the putative nose. Do not count
    # propagated joints or a mirrored/physically plausible profile against it.
    best = shoulders[np.arange(end), shoulders[:, :, 2].argmax(axis=1)]
    inverted = (p[:, 0, 1] > best[:, 1] + .10*(b-y)) & (best[:, 2] > .7) & (p[:, 0, 2] > .3)
    reliable = p[:, :, 2] > .5
    face = (reliable[:, :5].sum(axis=1) >= 2) & (p[:, 0, 1] < best[:, 1])
    leg = ((reliable[:, 11:13] & reliable[:, 13:15])
           | (reliable[:, 13:15] & reliable[:, 15:17])).any(axis=1)
    off = outside.all(axis=1).mean()
    if (off < .95 or inverted.mean() < .75 or face.any()
            or (leg[1:] & leg[:-1]).any() or np.quantile(p[:, 11:, 2], .9) >= .45):
        return
    return dict(shoulders_outside=round(float(off), 4), inverted=round(float(inverted.mean()), 4))


def _register(first, image, anchors):
    points, ok, error = cv2.calcOpticalFlowPyrLK(first, image, anchors, None)
    good = (ok.ravel() != 0) & (error.ravel() < 15)
    if good.sum() < 32:
        return
    transform, inliers = cv2.findHomography(anchors[good], points[good], cv2.RANSAC, 2.)
    if transform is None or inliers.sum() < max(32, .5*good.sum()):
        return
    span = np.ptp(anchors[good][inliers.ravel() != 0, 0], axis=0)
    if (span < .45*np.array(first.shape[::-1])).any():
        return
    return transform


def _evidence(video, size, clock, actor, target):
    # Use the original exposure clock. Fit perspective on independent scene
    # points only, then check texture at the predicted position, without
    # tracking the candidate to realign the image.
    end = len(target)
    scale = min(1., 960/max(size))
    grid = tuple(round(v*scale) for v in size)
    factors = np.tile(np.divide(grid, size), 2)
    boxes = target*factors
    l, t, r, b = np.rint(boxes[0]).astype(int)
    if r-l < 16 or b-t < 64:
        return
    pad = max(2, round(.06*(r-l)))
    if min(l, t, grid[0]-r, grid[1]-b) <= pad:
        return
    rows = np.linspace(t, b, 5, dtype=int)
    centre = np.array([[(l+r)/2, (t+b)/2]], np.float32)
    slots = {clock[i]: i for i in np.linspace(0, end-1, 13, dtype=int)}
    slots[clock[end]] = end
    cap = cv2.VideoCapture(str(video))
    scores, moves, errors = [], [], []
    try:
        if tuple(round(cap.get(k)) for k in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT)) != size:
            return
        for frame in range(clock[end]+1):
            if not cap.grab():
                return
            if frame not in slots:
                continue
            ok, image = cap.retrieve()
            if not ok:
                return
            image = cv2.resize(image, grid, interpolation=cv2.INTER_AREA)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            if frame == 0:
                first = image
                mask = np.full_like(first, 255)
                for x, y, u, v in np.rint([boxes[0], actor[0]*factors]).astype(int):
                    cv2.rectangle(mask, (x-6, y-6), (u+6, v+6), 0, -1)
                anchors = cv2.goodFeaturesToTrack(first, 500, .008, 8, mask=mask)
                bands = [first[a:z, l:r] for a, z in zip(rows, rows[1:])]
                if anchors is None or min(part.std() for part in bands) < 12:
                    return
                continue
            transform = _register(first, image, anchors)
            if transform is None:
                return
            at = cv2.perspectiveTransform(centre[None], transform)[0, 0]
            moves.append(float(np.linalg.norm(at-centre[0])))
            i = slots[frame]
            if i < end:
                observed = boxes[i].reshape(2, 2).mean(axis=0)
                errors.append(float(np.linalg.norm(observed-at)))
            aligned = cv2.warpPerspective(image, transform, grid,
                                          flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
            current = []
            for a, z, part in zip(rows, rows[1:], bands):
                crop = aligned[a-pad:z+pad, l-pad:r+pad]
                match = cv2.matchTemplate(crop, part, cv2.TM_CCOEFF_NORMED)
                current.append(float(match.max()))
            scores.append(current)
    finally:
        cap.release()
    # The foreground may begin to cover the bottom bands just before the
    # detector stops. The top half must still persist on the next exposure.
    corr = np.array(scores)
    travel = max(moves)/(r-l)
    residual = float(np.quantile(errors, .9))/(r-l)
    if (travel < .3 or residual > .18 or not np.isfinite(corr).all()
            or np.min(corr[:-2]) < .8 or np.min(corr[:, :2]) < .8
            or np.quantile(corr[:-1], .1) < .87):
        return
    return dict(samples=len(slots), camera_travel_widths=round(travel, 3),
                box_error_p90_widths=round(residual, 3), texture_p10=round(float(np.quantile(corr[:-1], .1)), 3),
                after_end_top_min=round(float(np.min(corr[-1, :2])), 3))


def review(folder, manifest, job, focus):
    """Change only the inference selection, with an auditable reason. Fail open."""
    try:
        pair = _pair(manifest, job, focus)
        if pair is None:
            return
        edge, actor, target, right = pair
        clock = np.asarray(manifest['decoded_source_frames'], dtype=int)
        if (clock.shape != (manifest['frames'],) or clock[0] or (np.diff(clock) <= 0).any()
                or clock[len(target)] > 600):
            return
        pose = _contradiction(edge, target, right, clock)
        if pose is None:
            return
        pixels = _evidence(Path(folder)/'input.mp4', (manifest['width'], manifest['height']),
                           clock, actor, target)
        if pixels is None:
            return
    except (cv2.error, OSError, BadZipFile, EOFError, KeyError, AttributeError, IndexError, ValueError,
            TypeError, OverflowError):
        return
    key = edge['id']
    focus['selected_ids'].remove(key)
    focus['suppressed_ids'].append(key)
    focus['reasons'][key] = 'rigid_edge_background'
    focus['edge_presence'] = dict(track=key, observed_frames=len(target), **pose, **pixels)
