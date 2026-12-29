"""Protect ordinary motion takes when a foreground actor hides the observed body."""
from hashlib import sha256
from pathlib import Path

import numpy as np

try:
    from . import motion_asset
except ImportError:
    import motion_asset


def occluded_tail(person, run, people, fps):
    """Return a local start index only for a short, severely obscured exit."""
    count = run['end'] - run['first']
    window = round(.7 * fps)
    reference = max(4, round(.4 * fps))
    if count < window + reference:
        return None
    target = np.asarray(run['boxes'][-window-reference:], dtype=float)
    size = target[:, 2:] - target[:, :2]
    area = size.prod(axis=1)
    ref_height = np.median(size[:reference, 1])
    ref_area = np.median(area[:reference])
    target, size, area = target[reference:], size[reference:], area[reference:]
    coverage = np.zeros(window)
    first = run['end'] - window
    for peer in people:
        if peer['id'] == person['id']:
            continue
        for other in peer['runs']:
            left, right = max(first, other['first']), min(run['end'], other['end'])
            if right <= left:
                continue
            dst = slice(left-first, right-first)
            src = slice(left-other['first'], right-other['first'])
            foreground = np.asarray(other['boxes'][src], dtype=float)
            own = target[dst]
            intersection = np.maximum(0., np.minimum(own[:, 2:], foreground[:, 2:]) -
                                      np.maximum(own[:, :2], foreground[:, :2])).prod(axis=1)
            visible = np.asarray(other['observed'][src], dtype=bool)
            larger = (foreground[:, 2:] - foreground[:, :2]).prod(axis=1) > 1.7 * area[dst]
            coverage[dst] = np.maximum(coverage[dst], intersection / np.maximum(1., area[dst]) * (visible & larger))
    # A jump, zoom, or crouch by itself provides no foreground occluder.
    proof = max(3, round(.13 * fps))
    severe = (size[:, 1] < .40*ref_height) & (area < .24*ref_area) & (coverage > .90)
    if not severe[-proof:].all() or not all(run['observed'][-proof:]):
        return None
    losing_body = ((size[:, 1] < .85*ref_height) | (area < .60*ref_area)) & (coverage > .63)
    reliable = np.flatnonzero(~losing_body)
    if not len(reliable):
        return None
    return count - window + int(reliable[-1]) + 1


def protect_motion(result, first, fps, folder):
    """Keep the original cache. Publish a held copy only for an implausible depth excursion."""
    metadata, arrays = motion_asset.read_asset(result['motion_asset'])
    root = arrays['root_position_m']
    previous = max(0, first - round(.3*fps))
    if not 0 < first < len(root) or not arrays['root_valid'][previous:first].all():
        return result
    anchor = root[first-1]
    # Real takeoff leading into an overlap is still motion evidence.
    if anchor[2] - root[previous, 2] > .10:
        return result
    baseline = np.linalg.norm(root[previous:first, :2] - anchor[:2], axis=1).max()
    depth_drift = np.linalg.norm(root[first:, :2] - anchor[:2], axis=1).max()
    if depth_drift < max(.60, 4*baseline + .15):
        return result
    evidence = dict(policy='occluded_tail_v1', first_held=first, held_frames=len(root)-first,
                    original_horizontal_displacement_m=round(float(depth_drift), 4))
    for name, values in arrays.items():
        if name != 'timestamps_s' and not name.startswith('reference_'):
            values[first:] = values[first-1]
    arrays['confidence'][first:] = 0
    arrays['confidence_valid'][first:] = False
    metadata.setdefault('processing', {})['occluded_tail'] = evidence
    dest = Path(folder)/('occluded-tail-' + result['motion_identity'] + '-' + str(first))
    if not dest.exists():
        motion_asset.write_asset(dest, metadata, arrays)
    saved, _ = motion_asset.read_asset(dest)
    fingerprint = sha256((result['motion_identity'] + ':' + saved['npz_sha256']).encode('ascii')).hexdigest()
    details = dict(result['metadata'], motion_identity=fingerprint, motion_npz_sha256=saved['npz_sha256'],
                   motion_processing=saved['processing'], original_motion_identity=result['motion_identity'])
    return dict(result, motion_asset=str(dest), motion_identity=fingerprint, metadata=details)
