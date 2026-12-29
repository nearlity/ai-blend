"""Keep an overlapping partial crop from spawning a copy of the visible subject."""
import pickle
from pathlib import Path

import numpy as np


def same_face(primary, candidate, width):
    """Aligned COCO observations in full-image pixels, sampled at detector rate."""
    # Inspect the nose and both eyes. Profiles and mirrored estimates can
    # interchange anatomical left and right without changing the pictured face.
    face = primary[:, :3]
    other = candidate[:, :3]
    visible = np.all(face[:, :, 2] > .50, axis=1) & np.all(other[:, :, 2] > .25, axis=1)
    span = np.linalg.norm(face[:, 1, :2] - face[:, 2, :2], axis=1)
    tolerance = np.clip(.50 * span, .009 * width, .030 * width)
    def distance(a, b):
        return np.linalg.norm(a[:, :, :2] - b[:, :, :2], axis=2)
    eyes = face[:, 1:3]
    other_eyes = other[:, 1:3]
    eye_error = np.minimum(distance(eyes, other_eyes).max(1), distance(eyes, other_eyes[:, ::-1]).max(1))
    same = visible & (distance(face, other)[:, 0] <= tolerance) & (eye_error <= tolerance)
    if same.mean() < .78 or np.median(face[:, :, 2] - other[:, :, 2]) < .13:
        return False
    # A real second actor can borrow a face under occlusion. Preserve them
    # when a complete arm or leg has independent, confident image support.
    joints = distance(primary, candidate)
    for chain in ((5,7,9),(6,8,10),(11,13,15),(12,14,16)):
        own = np.all(candidate[:, chain, 2] > .55, axis=1)
        separate = np.sum(joints[:, chain] > tolerance[:, None] * 2, axis=1) >= 2
        if np.mean(own & separate) > .18:
            return False
    return True


def filter_shared_faces(shot, manifest, fps):
    """In key-person mode, compare short edge crops to a sustained on-screen actor."""
    actors = shot['actors']
    # The body estimator writes 30 Hz observations, aligned to prepared crops.
    if len(actors) < 2 or manifest.get('fps') != 30:
        return
    count = round((shot['end'] - shot['first']) * manifest['fps'] / fps)
    width, height = manifest['width'], manifest['height']
    tracks = {t['id']: t for t in manifest['tracks']}
    runs = {}
    for i, actor in enumerate(actors):
        origins = actor.get('source_person_ids', [])
        if len(origins) != 1 or actor.get('raw_segments') or not actor.get('raw') or actor.get('schematic'):
            continue
        track = tracks.get(origins[0], {})
        if len(track.get('runs', [])) == 1:
            runs[i] = track['runs'][0]
    anchors = [i for i, r in runs.items() if r['first'] == 0 and r['end'] >= .90 * count]
    cache = {}
    def poses(i):
        if i not in cache:
            try:
                from .motion_smplx import read_cache
            except ImportError:
                from motion_smplx import read_cache
            try:
                cache[i] = read_cache(Path(actors[i]['raw']))['kp2d']
            except (OSError, ValueError, EOFError, KeyError, RuntimeError, pickle.UnpicklingError):
                cache[i] = None
        return cache[i]
    dropped = {}
    for i, r in runs.items():
        first, end = r['first'], min(count, r['end'])
        if not anchors or first < 2 or end - first < max(6, .25 * manifest['fps']):
            continue
        boxes = np.asarray(r['boxes'][:end-first], float)[:, :4] / [width, height, width, height]
        edges = (boxes[:, :2] < .035).sum(1) + (boxes[:, 2:] > .965).sum(1)
        extent = boxes[:, 2:] - boxes[:, :2]
        if np.mean((edges >= 2) & (extent[:, 0] >= .32) & (extent[:, 1] >= .68)) < .65:
            continue
        for j in anchors:
            stop = min(end, runs[j]['end'])
            if stop < first + .9 * (end-first):
                continue
            a, b = poses(j), poses(i)
            if a is None or b is None or len(a) < stop or len(b) < stop-first:
                continue
            observed = np.asarray(r.get('observed', np.ones(end-first)), bool)[:stop-first]
            observed = observed & np.asarray(runs[j].get('observed', np.ones(stop)), bool)[first:stop]
            if observed.sum() >= max(6, .70 * (end-first)) and same_face(a[first:stop][observed], b[:stop-first][observed], width):
                dropped[i] = dict(track=actors[i]['source_person_ids'][0], shares_face_with=actors[j]['source_person_ids'][0])
                break
    if dropped:
        shot['shared_face_crops'] = list(dropped.values())
        shot.setdefault('framing_actor_count', len(actors))
        shot['actors'] = [actor for i, actor in enumerate(actors) if i not in dropped]
