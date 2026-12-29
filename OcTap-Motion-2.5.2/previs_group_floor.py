"""Calibrate an unsupported camera gauge from a stationary row of people.

A moving camera and a stationary floor can have the same 2D reprojection
as a camera following an entire drifting cast. Use multiple independent
planted silhouettes to solve the common transform before foot IK. Never
translate individual performers relative to one another.
"""
from pathlib import Path

import numpy as np


# Blender camera coordinates to a level +Y view, +Z up.
_LEVEL = np.array([[1., 0., 0.], [0., 0., -1.], [0., 1., 0.]])


def _witness(track, actor, size, count, fps):
    path = Path(track.get('pose_observations') or '')
    if not path.is_file() or track.get('role_type'):
        return
    measured = np.zeros(count, bool)
    for run in track.get('runs', ()):
        first, end = run['first'], run['end']
        flags = np.asarray(run.get('observed', ()), bool)
        if not 0 <= first < end <= count or flags.shape != (end-first,):
            return
        measured[first:end] |= flags
    with np.load(path, allow_pickle=False) as archive:
        if 'keypoints' not in archive:
            return
        pose = archive['keypoints']
    if pose.shape != (count, 17, 3):
        return
    indices = actor['indices']
    joints = pose[indices][:, [5, 6, 11, 12, 15, 16]]
    good = measured[indices] & np.isfinite(joints).all((1, 2)) & (joints[:, :, 2].min(1) > .5)
    xy = joints[:, :, :2]
    good &= ((xy > 1) & (xy < size-1)).all((1, 2))
    shoulders, hips, feet = xy.reshape(-1, 3, 2, 2).mean(2).transpose(1, 0, 2)
    span = feet[:, 1]-shoulders[:, 1]
    good &= (span > size[1]*.16) & (np.abs(feet[:, 0]-shoulders[:, 0]) < .16*span)
    good &= (hips[:, 1]-shoulders[:, 1] > .2*span) & (feet[:, 1]-hips[:, 1] > .45*span)
    good &= np.abs(xy[:, 4, 1]-xy[:, 5, 1]) < .075*span
    good &= np.abs(xy[:, 4, 0]-xy[:, 5, 0]) < .34*span
    if good.sum() < max(fps, .55*count):
        return
    height = np.median(span[good])
    spread = np.ptp(np.percentile(feet[good], (10, 90), axis=0), axis=0)
    if spread[1] > .18*height or spread[0] > .48*height:
        return
    return good, feet, np.sort(xy[:, :2, 0], axis=1)


def _translation(feet, fps):
    """Recover camera displacement opposite to common measured foot movement."""
    from scipy.ndimage import gaussian_filter1d, median_filter
    # Each witness has one vote at most. Do not count missing samples as motion.
    anchors = np.nanmedian(feet, axis=1)
    available = np.isfinite(feet[:, :, 0]).sum(0) >= 3
    ticks = np.flatnonzero(available)
    direction = np.nanmedian(anchors[:, None]-feet[:, ticks], axis=0)
    raw = np.stack([np.interp(np.arange(feet.shape[1]), ticks, values) for values in direction.T], axis=1)
    shift = gaussian_filter1d(median_filter(raw, size=(3, 1), mode='nearest'),
                              max(1., fps*.075), axis=0, mode='nearest')
    return shift


def _fit(rows, fps, size):
    """Require persistent independent support, including held-out exposures."""
    if len(rows) < 4:
        return
    xy = np.array([row['center'] for row in rows])
    if np.ptp(xy[:, 0]) < .30*size[0] or np.ptp(xy[:, 1]) > .10*size[1]:
        return
    if np.min(np.diff(np.sort(xy[:, 0]))) < .017*size[0]:
        return
    old = np.stack([row['original'] for row in rows])
    feet = np.stack([row['level'] for row in rows])
    count = feet.shape[1]
    available = np.isfinite(feet[:, :, 0]).sum(0) >= 3
    if available.sum() < .78*count:
        return
    # Do not bridge a cut, a long unobserved head/tail, or a mass jump.
    if np.diff(np.r_[-1, np.flatnonzero(available), count]).max() > .55*fps:
        return
    # Prefer the native solve when the observed row is steady in world Z.
    # Persistent front/back offsets (e.g. risers) do not imply camera drift.
    height = np.nanmedian(old[:, available, 2], axis=0)
    if np.ptp(np.percentile(height, (5, 95))) < .17:
        return
    held = np.arange(count) % 3 == 1
    train = feet.copy()
    train[:, held] = np.nan
    if np.min(np.isfinite(train[:, :, 0]).sum(1)) < .3*fps:
        return
    shift = _translation(train, fps)
    floor = float(np.nanmedian(train[:, :, 2]))
    level = feet+shift[None]
    steady = np.nanmedian(level[:, ~held, :2], axis=1)
    # A walking crowd, staggered steps and jumps cannot define this plane.
    drift = np.linalg.norm(level[:, held, :2]-steady[:, None], axis=-1)
    before = np.abs(old[:, held, 2]-np.nanmedian(old[:, ~held, 2]))
    after = np.abs(level[:, held, 2]-floor)
    if np.isfinite(after).sum() < fps or np.nanpercentile(drift, 85) > .55:
        return
    old_error, new_error = [float(np.nanpercentile(x, 90)) for x in (before, after)]
    if not np.isfinite([old_error, new_error]).all() or old_error < .17 or new_error > min(.12, .55*old_error):
        return
    shift = _translation(feet, fps)
    if np.max(np.linalg.norm(np.diff(shift, axis=0), axis=1))*fps > 5.:
        return
    return shift, dict(mode='stationary_group_camera_gauge', ground_z=floor-.07,
                       actor_ids=[row['person'] for row in rows], feet_observed=True,
                       old_ankle_spread_m=old_error, new_ankle_spread_m=new_error,
                       confirmed_frames=int(available.sum()))


def _move(world, cameras, shift):
    proposed = cameras.copy()
    proposed[:, :3, :3] = _LEVEL
    proposed[:, :3, 3] = shift
    rotation = _LEVEL @ cameras[:, :3, :3].transpose(0, 2, 1)
    cast = []
    for actor in world:
        ix = actor['indices']
        relative = actor['root_positions']-cameras[ix, :3, 3]
        roots = np.einsum('tij,tj->ti', rotation[ix], relative)+shift[ix]
        rotations = rotation[ix, None] @ actor['world_rotations']
        cast.append(dict(actor, root_positions=roots, world_rotations=rotations))
    return proposed, cast


def _background_zoom(video, manifest, pixels, fps, size, cancel):
    """Measure zoom outside body masks and confirm it on independent foot traces."""
    import cv2
    if __package__:
        from .previs_background import background_mask
    else:
        from previs_background import background_mask
    w, h = size
    n = pixels.shape[1]
    support = np.isfinite(pixels[:, :, 0]).sum(0)
    strongest = np.flatnonzero(support == support.max())
    anchor = int(strongest[len(strongest)//2])
    if support[anchor] < 4:
        return
    source = cv2.VideoCapture(str(video))
    def grab(i):
        source.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, image = source.read()
        if not ok or image.shape[:2] != (h, w):
            return None, None
        mask = background_mask(manifest, i, fps, w, h, pad=max(4, round(.015*h)))
        mask[:int(.04*h)] = mask[int(.82*h):] = 0
        mask[:, :int(.04*w)] = mask[:, int(.94*w):] = 0
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), mask
    step = max(1, round(fps/5))
    interval = range(0, n, step)
    votes = []
    try:
        reference, mask = grab(anchor)
        if reference is None:
            return
        pts = cv2.goodFeaturesToTrack(reference, 300, .007, 4, mask=mask)
        if pts is None or len(pts) < 20:
            return
        for i in interval:
            cancel()
            feet = pixels[:, [anchor, i]]
            feet = feet[np.isfinite(feet).all((1, 2))]
            if len(feet) < 4 or np.ptp(feet[:, 0, 0]) < .30*w:
                continue
            image, valid = grab(i)
            if image is None:
                continue
            args = dict(winSize=(27, 27), maxLevel=3)
            y, ok, error = cv2.calcOpticalFlowPyrLK(reference, image, pts, None, **args)
            z, back, _ = cv2.calcOpticalFlowPyrLK(image, reference, y, None, **args)
            keep = (back & ok).ravel().astype(bool) & (error.ravel() < 20)
            keep &= np.linalg.norm(pts-z, axis=2).ravel() < 1.5
            q = np.rint(y[:, 0]).astype(int)
            keep &= valid[q[:, 1].clip(0, h-1), q[:, 0].clip(0, w-1)] != 0
            if keep.sum() < 15:
                continue
            affine, inliers = cv2.estimateAffinePartial2D(pts[keep], y[keep], ransacReprojThreshold=1.8)
            if affine is None or inliers.sum() < max(15, .40*keep.sum()):
                continue
            spread = np.ptp(pts[keep][inliers.ravel().astype(bool), 0], axis=0)
            if np.any(spread < np.array([.21*w, .10*h])):
                continue
            expected = feet[:, 0] @ affine[:, :2].T + affine[:, 2]
            residual = np.median(np.linalg.norm(expected-feet[:, 1], axis=1))
            votes.append((i, float(np.linalg.norm(affine[:, 0])), residual, float(affine[1, 0])))
    except cv2.error:
        # This optional optical check never makes a valid body solve unusable.
        return
    finally:
        source.release()
    return anchor, votes, len(interval)


def _matched_dolly(rows, fps, size, cameras, lenses, manifest, video, cancel):
    """Leave rigid scene, animated camera, partial profile or moving row alone."""
    if (video is None or len(rows) < 4 or len(cameras) < 2*fps
            or np.min(lenses[:, 0, 0]) < size[0] or np.ptp(lenses[:, 0, 0]) > .001*lenses[0, 0, 0]
            or np.linalg.norm(np.ptp(cameras[:, :3, 3], axis=0)) > .04
            or np.max(np.abs(cameras[:, :3, 2]-cameras[0, :3, 2])) > .009
            or np.max(np.abs(cameras[:, :3, :3]-cameras[0, :3, :3])) > .035
            or np.max(np.abs(cameras[:, 2, 2])) > .13):
        return
    pixels = np.stack([row['image'] for row in rows])
    feet = np.stack([row['original'] for row in rows])
    width, height = manifest['width'], manifest['height']
    visible = np.isfinite(pixels[:, :, 0])
    enough = visible.sum(0) >= 4
    if (np.min(visible.mean(1)) < .78 or np.mean(enough) < .85
            or np.max(np.diff(np.r_[-1, np.flatnonzero(enough), len(cameras)])) > .35*fps):
        return
    centers = np.nanmedian(pixels, axis=1)
    if np.ptp(centers[:, 0]) < .4*width or np.ptp(centers[:, 1]) > .075*height:
        return
    sorted_x = np.argsort(centers[:, 0])
    for a, b in zip(sorted_x, sorted_x[1:]):
        seen = visible[a] & visible[b]
        clearance = rows[b]['shoulders'][seen, 0]-rows[a]['shoulders'][seen, 1]
        if np.any(clearance <= 0) or np.any(pixels[b, seen, 0] <= pixels[a, seen, 0]):
            return
    # Work in the existing plane. The shift is shared by every person and
    # camera, so joint projections and all actor-actor distances are invariant.
    indices = np.arange(len(cameras))
    held = indices % 3 == 1
    train = feet.copy()
    train[:, held] = np.nan
    shift = _translation(train, fps)
    shift[:, 2] = 0.
    origin = np.nanmedian(train, axis=1)[:, None]
    def drift(change):
        errors = np.linalg.norm((feet+change-origin)[:, held], axis=-1)
        return np.nanpercentile(errors, 90, axis=1)
    before, after = drift(0.), drift(shift)
    if (not np.isfinite([before, after]).all() or np.median(before) < .45
            or np.median(after) >= .27*np.median(before) or np.any(after > before+.03)):
        return
    shift = _translation(feet, fps)
    shift[:, 2] = 0.
    shift -= np.median(shift, axis=0)
    travel = np.ptp(shift @ cameras[0, :3, 2])
    sideways = np.ptp(shift @ cameras[0, :3, 0])
    if (travel < .45 or sideways > .30*travel
            or np.max(np.linalg.norm(np.diff(shift, axis=0), axis=1))*fps > 5.):
        return
    # A common body trajectory alone cannot distinguish group motion
    # from a change in framing. Require an independent background vote.
    evidence = _background_zoom(video, manifest, pixels*np.array(size)/[width, height], fps, size, cancel)
    if not evidence:
        return
    anchor, votes, samples = evidence
    if len(votes) < max(7, .70*samples):
        return
    tick, scale, pixel_error, roll = np.array(votes).T
    tick = tick.astype(int)
    good = (pixel_error < .018*size[1]) & (np.abs(roll) < .02)
    changed = np.abs(scale-1) > .075
    if (good.mean() < .80 or (good & changed).sum() < max(4, .15*samples)
            or np.max(np.abs(scale[good]-1)) > .26):
        return
    # Scale inferred from depth must agree with the independently measured
    # scenery zoom. A row walking toward a locked camera fails this gate.
    ranges = np.einsum('ntj,tj->nt', feet-cameras[None, :, :3, 3], -cameras[:, :3, 2])
    distances = np.nanmedian(ranges[:, tick[good]], axis=0)
    if np.any(distances < 1.5):
        return
    predicted = np.nanmedian(ranges[:, anchor])/distances
    if not np.isfinite(predicted).all() or np.percentile(abs(predicted-scale[good]), 90) > .044:
        return
    return shift, dict(mode='stationary_row_dolly', actor_ids=[row['person'] for row in rows],
                       measured_scale_range=[float(scale[good].min()), float(scale[good].max())],
                       background_samples=int(good.sum()), distance_m=float(np.max(np.linalg.norm(shift, axis=1))),
                       initial_foot_drift_m=float(np.median(before)), corrected_foot_drift_m=float(np.median(after)))


def align(world, cameras, lenses, manifest, bodies, fps, size, *, video=None, cancel=lambda:None):
    count = len(cameras)
    if (len(world) < 4 or not 15 <= fps <= 60 or count < 1.5*fps
            or manifest.get('frames') != count or abs(manifest.get('fps', 0)-fps) > .01
            or any(a.get('support') for a in world)
            or np.ptp(lenses[:, 0, 0]) > .02*lenses[0, 0, 0]):
        return
    if __package__:
        from . import previs_geometry as geo, previs_support
    else:
        import previs_geometry as geo, previs_support
    detector_size = np.array([manifest['width'], manifest['height']])
    if np.any(detector_size < 64) or abs(np.ptp(np.array(size)/detector_size)) > .02:
        return
    tracks = {str(t['id']): t for t in manifest.get('tracks', ())}
    rows = {}
    turn = _LEVEL @ cameras[:, :3, :3].transpose(0, 2, 1)
    for actor in world:
        person = str(actor['person_id'])
        identity = str(actor.get('identity', person))
        if person not in tracks or identity in rows or actor.get('raw_segments'):
            continue
        try:
            witness = _witness(tracks[person], actor, detector_size, count, fps)
        except (ValueError, OSError, EOFError, IndexError):
            continue
        if witness is None:
            continue
        good, feet, edges = witness
        ix = actor['indices'][good]
        rest = bodies['joints'][actor['kind']] @ geo.MODEL_TO_BODY * actor.get('height_scale', 1.)
        points = previs_support.joint_positions(actor['world_rotations'][good], actor['root_positions'][good], rest)
        original = np.full((count, 3), np.nan)
        original[ix] = points[:, [7, 8]].mean(1)
        level = np.einsum('tij,tj->ti', turn, original-cameras[:, :3, 3])
        if np.nanmedian(level[:, 1]) < 1.5:
            continue
        image = np.full((count, 2), np.nan)
        shoulders = np.full_like(image, np.nan)
        image[ix] = feet[good]
        shoulders[ix] = edges[good]
        rows[identity] = dict(center=np.median(feet[good], axis=0), image=image, shoulders=shoulders,
                              original=original, level=level, person=person)
    result = _fit(list(rows.values()), fps, detector_size)
    if result:
        shift, report = result
        camera, cast = _move(world, cameras, shift)
        return camera, cast, report
    if len(rows) == len(world):
        result = _matched_dolly(list(rows.values()), fps, size, cameras, lenses, manifest, video, cancel)
        if result:
            shift, report = result
            camera = cameras.copy()
            camera[:, :3, 3] += shift
            cast = [dict(actor, root_positions=actor['root_positions']+shift[actor['indices']])
                    for actor in world]
            return camera, cast, report

