"""Calibrate an observed approach on an editable pavement after final camera framing."""
from pathlib import Path

import numpy as np

from . import previs_deck_contact as deck, previs_floor_contact as floor
from .previs_presence import observed_boxes
from .storage import read_json


def fit_levels(points, direction, knots, old, reliable):
    """Keep the foreground support fixed and fit the outer two levels to observed soles."""
    along = points[:, :2] @ direction
    weights = np.column_stack([np.interp(along, knots, column) for column in np.eye(3)])
    design = weights[reliable, 1:]
    target = points[reliable, 2] - old[0] * weights[reliable, 0]
    keep = np.ones(len(target), dtype=bool)
    for _ in range(3):
        if keep.sum() < 8 or np.linalg.matrix_rank(design[keep]) < 2:
            return None
        fit = np.linalg.lstsq(design[keep], target[keep], rcond=None)[0]
        error = target - design @ fit
        deviation = np.abs(error - np.median(error))
        keep = deviation < max(.035, 3.5 * np.median(deviation))
    levels = np.r_[old[0], fit]
    grade = np.diff(levels) / np.diff(knots)
    if grade.min() < 0 or grade.max() > .35 or np.median(np.abs(error)) > .12:
        return None
    if np.median(abs(target - design @ old[1:])) < np.median(abs(error)) + .025:
        return old
    return levels


def ground_ranges(eyes, rays, direction, knots, levels, prior):
    """Intersect observed sole rays with the static piecewise planar ground."""
    ranges = np.full(len(prior), np.nan)
    difference = np.full(len(prior), np.inf)
    slope = np.r_[0., np.diff(levels) / np.diff(knots), 0.]
    edges = np.r_[-np.inf, knots, np.inf]
    intercept = np.r_[levels[0], levels[:-1] - slope[1:-1]*knots[:-1], levels[-1]]
    for i, (grade, height) in enumerate(zip(slope, intercept)):
        denom = rays[:, 2] - grade * (rays[:, :2] @ direction)
        distance = np.divide(height + grade * (eyes[:, :2] @ direction) - eyes[:, 2],
                             denom, out=np.full(len(prior), np.nan), where=abs(denom) > 1e-6)
        along = (eyes[:, :2] + distance[:, None] * rays[:, :2]) @ direction
        error = abs(prior - distance)
        good = ((distance > .5*prior) & (distance < 1.65*prior) & (along >= edges[i])
                & (along <= edges[i+1]) & (error < difference))
        ranges[good] = distance[good]
        difference[good] = error[good]
    return ranges


def approach_ranges(observed, prior, full, measured, fps):
    """Suppress range reversals when the full-body depths establish a one-way approach."""
    samples = prior[full]
    window = max(3, round(.5*fps))
    groups = np.asarray([np.median(samples[i:i+window]) for i in range(0, len(samples)-window+1, window)])
    if len(groups) < 4:
        return observed
    distance = groups[0]-groups[-1]
    if distance < 3. or np.max(groups-np.minimum.accumulate(groups)) > .1*distance:
        return observed
    # At grazing incidence tiny detector errors give enormous depth changes.
    # In the complete-body stretches its independently estimated size supplies range too.
    values = np.where(full[measured], .75*prior[measured]+.25*observed, observed)
    totals, counts = [], []
    for value in values:
        totals.append(value)
        counts.append(1)
        while len(totals) >= 2 and totals[-2]/counts[-2] < totals[-1]/counts[-1]:
            value, count = totals.pop(), counts.pop()
            totals[-1] += value
            counts[-1] += count
    return np.repeat(np.asarray(totals)/counts, counts)


def regrade(rows, direction, knots, change):
    """Move connected mesh vertices by the same elevation at the same world XY."""
    for row in rows:
        position = np.asarray(row['location'])
        if row.get('kind') == 'HULL' and not np.any(row.get('rotation', [0, 0, 0])):
            vertices = np.array(row['vertices'], dtype=float)
            vertices[:, 2] += np.interp((vertices[:, :2] + position[:2]) @ direction, knots, change)
            row['vertices'] = vertices.tolist()
        else:
            row['location'] = [*position[:2], position[2] + np.interp(position[:2] @ direction, knots, change)]


def correct(shot, blockout, entry, cameras, intrinsics, size, fps):
    created, actor, indices, rotations, roots = entry
    report = next((r for r in blockout.get('reports', []) if r.get('shot_id') == shot['id']), {})
    pavement = report.get('pavement_support', {})
    if (str(pavement.get('actor')) != str(actor['id']) or len(pavement.get('knots', [])) != 3
            or len(pavement.get('heights', [])) != 3 or len(actor.get('source_person_ids', [])) != 1):
        return roots
    direction = np.asarray(pavement['direction'])
    knots = np.asarray(pavement['knots'])
    old = np.asarray(pavement['heights'])
    if np.any(np.diff(knots) <= 0):
        return roots
    manifest = read_json(Path(shot['camera']).parent.parent / 'people.json', {}) or {}
    track = next((t for t in manifest.get('tracks', []) if t['id'] == actor['source_person_ids'][0]), None)
    if track is None:
        return roots
    boxes = observed_boxes(track, indices, manifest['fps'], fps)
    width, height = size
    visible = np.isfinite(boxes).all(1) & (boxes[:, 3] < .985*height)
    visible &= (boxes[:, 0] > .005*width) & (boxes[:, 2] < .995*width)
    full = visible & (boxes[:, 1] > .015*height)
    if full.sum() < 2*fps:
        return roots
    points, joints = floor._contact_points(actor['kind'], rotations, roots, created['armature']['octap_block_preset'])
    soles = np.column_stack((joints[:, [7, 8], :2].mean(1), points[:, :, 2].min(1)))
    view = cameras[indices]
    eye, basis = view[:, :3, 3], view[:, :3, :3]
    K = intrinsics[indices]
    contact_uv = np.column_stack(((boxes[:, 0]+boxes[:, 2])*.5, boxes[:, 3]))
    bearing = (contact_uv-K[:, :2, 2]) / K[:, (0, 1), (0, 1)] * [1, -1]
    rays = np.einsum('tij,tj->ti', basis, np.column_stack((bearing, -np.ones(len(roots)))))
    depth = np.einsum('ti,ti->t', soles-eye, -basis[:, :, 2])
    levels = fit_levels(eye+depth[:, None]*rays, direction, knots, old, full)
    if levels is None:
        return roots
    distance = ground_ranges(eye, rays, direction, knots, levels, depth)
    measured = np.flatnonzero(visible & np.isfinite(distance))
    if len(measured) < 2*fps:
        return roots
    # Bounded optical evidence places the feet. Interpolate in world space while
    # both feet leave the picture, so the camera tilt never becomes actor motion.
    optical = rays[measured, :2]
    along_eye = eye[measured, :2] @ direction
    forward = optical @ direction
    if np.any(forward <= .25):
        return roots
    along = approach_ranges(along_eye+distance[measured]*forward, soles[:, :2]@direction, full, measured, fps)
    xy = eye[measured, :2] + ((along-along_eye)/forward)[:, None]*optical
    frames = np.arange(len(roots))
    path = np.column_stack([deck._smooth(np.interp(frames, measured, axis), max(1, round(.18*fps))) for axis in xy.T])
    rows = [r for r in blockout['objects'] if str(r.get('shot_id')) == str(shot['id'])]
    if not any(r.get('name') == '地面' and r.get('kind') == 'HULL' for r in rows):
        return roots
    shift = np.zeros_like(roots)
    shift[:, :2] = path - soles[:, :2]
    # Stage edits until every pose can meet the real ground triangles.
    updated = [dict(r) for r in rows]
    regrade(updated, direction, knots, levels-old)
    faces = floor.ground_faces({'objects': updated}, shot['id'])
    gaps = deck.clearance(points + shift[:, None], faces)
    if not np.isfinite(gaps).all():
        return roots
    shift[:, 2] = .002 - gaps
    for row, calibrated in zip(rows, updated):
        row.update(calibrated)
    pavement['heights'] = levels.tolist()
    return roots + shift
