"""Carry credible leg poses through a camera tilt that crops a standing or walking actor."""
from pathlib import Path
import zipfile

import numpy as np

from . import base_bodies
from .storage import read_json


LEGS = (1, 2, 4, 5, 7, 8, 10, 11)


def _points(path):
    try:
        with np.load(path, allow_pickle=False) as archive:
            points = archive['keypoints']
        if points.ndim == 3 and points.shape[1:] == (17, 3):
            return points
    except (OSError, KeyError, ValueError, zipfile.BadZipFile):
        pass
    return None


def _runs(directory, person, indices, fps):
    manifest = read_json(directory/'people.json', {}) or {}
    track = next((t for t in manifest.get('tracks', []) if t['id'] == person), {})
    runs = track.get('runs', [])
    if len(runs) < 2:
        return []
    rate = manifest.get('fps', 30)
    time = np.rint(indices * rate / fps).astype(int)
    track_points = _points(track['pose_observations']) if track.get('pose_observations') else None
    rows = {}
    if track_points is None or any(run['end'] > len(track_points) for run in runs):
        result = read_json(directory/'people-result.json', {}) or {}
        original = result.get('completion', {}).get('original_result')
        sources = [directory/'people-original.json', *([Path(original)] if original else [])]
        remaining = {(r['first'], r['end']) for r in runs}
        for path in [None, *dict.fromkeys(sources)]:
            records = result if path is None else (read_json(path, {}) or {})
            for item in records.get('results', []):
                span = (item.get('first'), item.get('end'))
                if item.get('person_id') == person and item.get('review_data_path') and span in remaining:
                    cache = Path(item['review_data_path'])/'projection-data.npz'
                    if cache.is_file():
                        rows[span] = cache
                        remaining.remove(span)
            if not remaining:
                break
    samples = []
    for run in runs:
        first, end = run['first'], run['end']
        ids = np.flatnonzero((time >= first) & (time < end))
        kp = track_points[first:end] if track_points is not None else None
        if kp is None or len(kp) != end-first:
            path = rows.get((first,end))
            kp = _points(path) if path is not None else None
        boxes = np.asarray(run.get('boxes', []))
        direct = np.asarray(run.get('observed', np.ones(end-first)), dtype=bool)
        if kp is None or len(kp) != end-first or boxes.shape != (end-first,4) or direct.shape != (end-first,):
            samples.append(None)
            continue
        local = time[ids]-first
        samples.append((ids, kp[local], boxes[local], direct[local]))
    return samples


def _upright_anchor(run, cameras, intrinsics, height, fps, entering):
    ids, kp, boxes, direct = run
    # In both directions, walk from the crop edge back to a reliable pose.
    order = np.arange(min(len(ids), round(1.5*fps)))
    if not entering:
        order = len(ids)-1-order
    if len(order) < 5:
        return None
    ids, kp, boxes, direct = (a[order] for a in (ids, kp, boxes, direct))
    feet = kp[:,15:17,1]
    visible_feet = (feet.min(1) > 0) & (feet.max(1) < height) & (kp[:,15:17,2].min(1) > .35)
    edges = np.flatnonzero(direct & (boxes[:,1] < .02*height) & visible_feet)
    if not len(edges) or edges[0] > .15*fps:
        return None
    edge = edges[0]
    hip, knee, ankle = kp[:,11:13], kp[:,13:15], kp[:,15:17]
    upper = knee[:,:,:2]-hip[:,:,:2]
    lower = ankle[:,:,:2]-knee[:,:,:2]
    thigh, shin = np.linalg.norm(upper,axis=2), np.linalg.norm(lower,axis=2)
    confidence = np.minimum.reduce((hip[:,:,2], knee[:,:,2], ankle[:,:,2]))
    inside = (hip[:,:,1] > .06*height) & (ankle[:,:,1] < .98*height)
    reliable = (confidence > .45) & inside & direct[:,None]
    # Foreshortened or horizontally folded thighs are not standing support.
    straight = (upper[:,:,1] > .75*thigh) & (lower[:,:,1] > .75*shin)
    straight &= (thigh > .5*shin) & (thigh < 1.8*shin) & (shin > .035*height)
    duration = max(3, round(.15*fps))
    clear = (reliable & straight).all(1)
    if len(clear) < duration:
        return None
    starts = np.flatnonzero(np.convolve(clear.astype(int), np.ones(duration), 'valid') == duration)
    if not len(starts):
        return None
    anchor = starts[0]
    visible_legs = (hip[:,:,1] > .01*height) & (ankle[:,:,1] < .98*height) & (confidence > .50) & direct[:,None]
    folded = (visible_legs & ~straight)[:anchor].all(1)
    if anchor <= edge or np.any(folded[:-1] & folded[1:]):
        return None
    # Verify that the feet leaving the image follow the independently measured
    # camera rotation. A jump or movement behind an occluder is not a camera tilt.
    a, e = ids[anchor], ids[edge]
    if np.linalg.norm(cameras[a,:3,3]-cameras[e,:3,3]) > .05:
        return None
    xy = ankle[anchor,:,:2].mean(0)
    ray = np.r_[(xy-intrinsics[a,:2,2])/intrinsics[a,(0,1),(0,1)]*[1,-1], -1.]
    turned = ray @ cameras[a,:3,:3].T @ cameras[e,:3,:3]
    if turned[2] >= -.1:
        return None
    predicted = intrinsics[e,1,2] + intrinsics[e,1,1]*turned[1]/turned[2] - xy[1]
    measured = ankle[edge,:,1].mean()-xy[1]
    if predicted > -.08*height or abs(predicted-measured) > .28*abs(predicted)+.015*height:
        return None
    return int(a)


def correct(shot, actor, indices, rotations, rig, cameras, intrinsics, height, fps):
    people = actor.get('source_person_ids', ())
    if len(people) != 1 or not actor.get('gap_frames') or np.any(np.diff(indices) != 1):
        return rotations, []
    directory = Path(shot['camera']).parent.parent
    runs = _runs(directory, people[0], indices, fps)
    spans = []
    for previous, following in zip(runs, runs[1:]):
        if previous is None or following is None or not len(previous[0]) or not len(following[0]):
            continue
        gap = following[0][0]-previous[0][-1]-1
        if not .15*fps <= gap <= 5*fps+1:
            continue
        a = _upright_anchor(previous, cameras, intrinsics, height, fps, False)
        b = _upright_anchor(following, cameras, intrinsics, height, fps, True)
        if a is not None and b is not None and (not spans or a >= spans[-1][1]):
            spans.append((a,b))
    if not spans:
        return rotations, []
    from mathutils import Matrix
    rest = np.array([rig.data.bones[n].head_local[:] for n in base_bodies.NAMES]) @ base_bodies.MODEL_TO_BODY
    result = rotations.copy()
    for a,b in spans:
        # Test the two 3-D knees together. An ordinary individual swing phase
        # and a sound bridge already joining two walking poses stay untouched.
        cosines = []
        for hip,knee,ankle in ((1,4,7),(2,5,8)):
            upper = rotations[a:b+1,hip] @ (rest[knee]-rest[hip])
            lower = rotations[a:b+1,knee] @ (rest[ankle]-rest[knee])
            cosines.append((upper*lower).sum(1)/(np.linalg.norm(upper,axis=1)*np.linalg.norm(lower,axis=1)))
        if not np.any((np.max(cosines,axis=0) < .6) & (np.min(cosines,axis=0) < .2)):
            continue
        for joint in LEGS:
            start = Matrix(rotations[a,joint]).to_quaternion()
            end = Matrix(rotations[b,joint]).to_quaternion()
            for i in range(a+1,b):
                t = (i-a)/(b-a)
                result[i,joint] = start.slerp(end,t*t*(3.-2.*t)).to_matrix()
    return result, spans
