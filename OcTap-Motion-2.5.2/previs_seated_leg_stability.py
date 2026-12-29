"""Retain a sustained seated pose across short losses of joint confidence."""

import numpy as np

from .previs_floor_contact import observed_points


def preserve(shot, actor, data, present, source, raw, projected, seen, bent):
    """Protect a background seat from being mistaken for standing support.

    Use only source observations and the independent 3-D fit. In particular
    do not classify an IK trial by the knees that trial has already edited.
    """
    if (data.get('block_model') != 'REFERENCE' or data.get('motion_profile') != 'SIMPLIFIED'
            or any(actor.get(k) for k in ('seat_event', 'support', 'seated_profile',
                                          'schematic', 'complete_partial', 'hand_supports'))
            or any(shot.get(k) for k in ('contact_groups', 'fixed_support', 'mobile_support',
                                         'vehicle_view', 'detail_view', 'foot_contact_mode'))):
        return bent
    owner = str(actor['id'])
    tracks = list(map(str, actor.get('source_person_ids', ())))
    roles = [row for row in (shot.get('stage_roles') or {}).get('actors', ())
             if str(row.get('actor')) == owner]
    if (len(tracks) != 1 or len(roles) != 1 or roles[0].get('role') != 'background'
            or list(map(str, roles[0].get('tracks', ()))) != tracks
            or any(str(prop.get('actor')) == owner for prop in shot.get('held_props', ()))):
        return bent

    # A witnessed extension or an independent unfolding of the knees
    # ends the run immediately, even at a single exposure.
    folded = ((raw >= 65.) & (raw <= 125.)).all(1)
    valid = present & folded & ~(seen & (projected < 32.)).any(1)
    fps = data['fps']
    minimum = max(5, round(.4*fps))
    if valid.sum() < minimum:
        return bent
    visible = observed_points(source, data['width'], data['height'], confidence=.5, margin=0.)
    shoulder, hip, knee, ankle = [source[:, i:i+2, :2] for i in (5, 11, 13, 15)]
    torso = hip[..., 1]-shoulder[..., 1]
    upright_shin = ((ankle[..., 1]-knee[..., 1] > .6*torso)
                    & (np.abs(ankle[..., 0]-knee[..., 0]) < .5*torso))
    horizontal_thigh = np.abs(knee[..., 1]-hip[..., 1]) < .42*torso
    witness = (visible[:, 5:7] & visible[:, 11:17].reshape(-1, 3, 2).all(1)
               & (torso > max(8., .05*data['height'])) & (projected > 42.)
               & upright_shin & horizontal_thigh)
    out = bent.copy()
    rows = np.flatnonzero(valid)
    grace = max(1, round(.13*fps))
    for run in np.split(rows, np.flatnonzero(np.diff(rows) != 1)+1):
        anchored = witness[run].all(1)
        # Weak hip detections can maintain an established seat but cannot
        # establish one independently. Do not cross shot/visibility gaps.
        if (len(run) < minimum or anchored.mean() < .7
                or (anchored & seen[run].all(1)).sum() < minimum//2):
            continue
        anchors = run[anchored]
        nearest = np.searchsorted(anchors, run)
        distance = np.minimum(abs(run-anchors[np.maximum(0, nearest-1)]),
                              abs(run-anchors[np.minimum(len(anchors)-1, nearest)]))
        out[run[distance <= grace]] = True
    return out
