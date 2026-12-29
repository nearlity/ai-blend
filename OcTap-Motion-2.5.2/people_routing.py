"""Conservative automatic routing; discovery always owns the complete cast.

Box overlap is a contact candidate, not proof of a particular interaction.
Never discard an additional person to fit the pair-only backend.
"""
import numpy as np

PAIR_BACKEND = 'closeint-0904267'


def backend_for(manifest):
    return 'INTERACTION' if manifest.get('tracking', {}).get('policy') == PAIR_BACKEND else 'STANDARD'


def choose(manifest, interaction_available=True, device='cuda'):
    report = dict(version=1, backend='STANDARD', reason='cast_size', people=len(manifest['tracks']))
    if report['people'] != 2:
        return report
    if manifest.get('cut_frames') or manifest.get('tracking', {}).get('camera_cuts'):
        return dict(report, reason='separate_camera_shots')
    n = manifest['frames']; fps = float(manifest['fps'])
    boxes = np.full((n, 2, 4), np.nan)
    for p, person in enumerate(manifest['tracks']):
        for run in person['runs']:
            valid = np.asarray(run.get('observed', [True] * len(run['boxes'])), bool)
            values = np.asarray(run['boxes'], float)
            boxes[run['first']:run['end'], p] = np.where(valid[:, None], values, np.nan)
    valid = np.isfinite(boxes).all(axis=(1, 2))
    size = boxes[:, :, 2:] - boxes[:, :, :2]
    valid &= (size > 0).all(axis=(1, 2))
    area = size.prod(-1)
    intersection = np.maximum(0, np.minimum(boxes[:, 0, 2:], boxes[:, 1, 2:]) -
                              np.maximum(boxes[:, 0, :2], boxes[:, 1, :2])).prod(-1)
    overlap = np.where(valid, intersection / np.maximum(1, area.min(-1)), 0)
    # The pair tracker currently initializes on frame zero, before occlusion.
    # Missing/merged identities at entry cannot safely be repaired by guessing.
    initial = max(1, round(fps * .2))
    clear_entry = valid[0] and overlap[0] < .2 and valid[:initial].mean() >= .8
    contact = valid & (overlap > .38)
    edges = np.diff(np.r_[False, contact, False].astype(int))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    longest = float(max(ends - starts, default=0) / fps)
    # The ordinary detector can lose one or both bodies precisely when they
    # embrace. A real, sustained approach ending in an interior occlusion is
    # useful evidence; padded/missing boxes on their own are not.
    occluded_contact = False
    width = manifest.get('width', float('inf'))
    for first, end in zip(starts, ends):
        if end-first < round(fps*.3) or end >= n or overlap[end-1] < .7:
            continue
        last = boxes[end-1]
        inside = (last[:, 0] > 3).all() and (last[:, 2] < width-3).all()
        window = valid[end:min(n, end+round(fps))]
        if inside and len(window) >= round(fps*.8) and window.mean() < .2:
            occluded_contact = True
    report.update(clear_entry=bool(clear_entry), contact_seconds=float(contact.sum()/fps),
                  longest_contact_seconds=longest, contact_fraction=float(contact.mean()),
                  interior_contact_occlusion=bool(occluded_contact))
    if not clear_entry:
        report['reason'] = 'ambiguous_entry'
    elif not occluded_contact and (longest < 1.5 or contact.mean() < .2):
        report['reason'] = 'no_sustained_contact'
    elif device != 'cuda' or not interaction_available:
        report['reason'] = 'interaction_unavailable'
    else:
        report.update(backend='INTERACTION', reason='sustained_pair_contact')
    return report
