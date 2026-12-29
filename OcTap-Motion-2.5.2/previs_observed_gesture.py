"""Suppress unsupported arm intrusions in a repeated, measured over-shoulder view."""

import numpy as np

from . import base_bodies, previs_closeup
from .previs_closeup_arms import _project
from .previs_deck_contact import _positions


def _crop_signature(observed, size, fps):
    if observed is None:
        return None
    boxes, points = observed
    width, height = size
    if len(points) < max(8, round(.6 * fps)):
        return None
    # A momentarily visible hand or elbow in either shot is a veto.
    if not np.isfinite(points).all() or np.any(points[:, 7:11, 2] >= .35):
        return None
    bounds = boxes / [width, height, width, height]
    left = np.median(bounds[:, 0]) < .03
    edge = bounds[:, 0] < .04 if left else bounds[:, 2] > .96
    crop = edge & (bounds[:, 1] < .05) & (bounds[:, 3] > .94)
    breadth = bounds[:, 2] - bounds[:, 0]
    crop &= (breadth > .19) & (breadth < .51)
    shoulders = points[:, 5:7]
    side = np.argmax(np.median(shoulders[:, :, 2], axis=0))
    near = shoulders[:, side]
    visible = ((near[:, 2] >= .45) & (near[:, 1] > .78 * height)
               & (near[:, 1] < height) & (near[:, 0] >= 0) & (near[:, 0] < width))
    if np.mean(crop & visible) < .8:
        return None
    coords = np.median(near[crop & visible, :2], axis=0) / [width, height]
    return left, np.r_[np.median(bounds[crop], axis=0), coords]


def _companion(data, shot, actor):
    shots = data['shots']
    index = next(i for i, row in enumerate(shots) if row['id'] == shot['id'])
    cast = {a['id'] for a in shot['actors']}
    for peer in shots[max(0, index-2):index+3]:
        if (peer['id'] == shot['id'] or len(peer['actors']) != 2
                or {a['id'] for a in peer['actors']} != cast):
            continue
        for other in peer['actors']:
            if other['id'] == actor['id'] and other.get('edge_framing', {}).get('kind') == 'back':
                yield peer, other


def _suppress(rotations, roots, rest, cameras, intrinsics, size):
    width, height = size
    source = _project(_positions(rotations, roots, rest), cameras, intrinsics)
    output = rotations
    changed = []
    for side in (0, 1):
        upper, fore, wrist, palm = (j + side for j in (16, 18, 20, 22))
        distal = source[:, [fore, wrist]]
        near_frame = (distal[:, :, 0] > -.08 * width) & (distal[:, :, 0] < 1.08 * width)
        raised = distal[:, :, 1] < source[:, upper, None, 1] - .12 * height
        if np.mean((raised & near_frame).any(axis=1)) < .75:
            continue
        # The established back-shoulder fit uses the mannequin's relaxed arms
        # relative to the chest. Leave both wrist and palm rotations untouched.
        trial = output.copy()
        trial[:, [upper, fore]] = rotations[:, 9, None]
        projected = _project(_positions(trial, roots, rest), cameras, intrinsics)
        if not np.all(projected[:, [fore, wrist, palm], 1] > height):
            continue
        output = trial
        changed.append(side)
    return output, changed


def fit(rig, actor, shot, data, indices, rotations, roots, cameras, intrinsics):
    """Recover the visible silhouette only when another measured shot supports it."""
    if (rig.get('octap_block_preset') != 'REFERENCE' or rig.get('octap_custom_character')
            or len(shot['actors']) != 2 or len(actor.get('source_person_ids', [])) != 1
            or any(actor.get(k) for k in ('edge_framing', 'schematic', 'support', 'hand_supports',
                                          'interaction_heads', 'phone_performance'))
            or not np.array_equal(indices, np.arange(shot['end'] - shot['first']))):
        return rotations, []
    companions = list(_companion(data, shot, actor))
    if not companions:
        return rotations, []
    size, fps = (data['width'], data['height']), data['fps']
    own = _crop_signature(previs_closeup.observations(shot, actor, indices, fps, min_seconds=.6), size, fps)
    if own is None:
        return rotations, []
    for peer, other in companions:
        other_frames = np.arange(peer['end'] - peer['first'])
        reference = _crop_signature(
            previs_closeup.observations(peer, other, other_frames, fps, min_seconds=.6), size, fps)
        if reference is None or reference[0] != own[0]:
            continue
        if np.any(np.abs(reference[1] - own[1]) > [.09, .07, .09, .07, .11, .12]):
            continue
        rest = np.asarray([rig.data.bones[n].head_local[:] for n in base_bodies.NAMES]) @ base_bodies.MODEL_TO_BODY
        return _suppress(rotations, roots, rest, cameras, intrinsics, size)
    return rotations, []
