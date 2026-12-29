"""Recover sustained, measured approaches suppressed by the default depth rate."""
import numpy as np


def witnesses(manifest, rows, identities):
    """Count co-visible identities on the 30 Hz clock, ignoring interpolated boxes."""
    if manifest.get('contact_groups') or len(set(identities.values())) < 3:
        return {}
    tracks = {p['id']:p for p in manifest.get('tracks', ())}
    counts = np.zeros(manifest['frames'], int)
    measured = {}
    by_actor = {}
    for row in rows:
        pid, index = row['person_id'], row['run']
        person = tracks[pid]
        if (person.get('role_type') or person.get('contact_pair_view') or
                not 0 <= index < len(person['runs'])):
            continue
        run = person['runs'][index]
        start, end = run['first'], run['end']
        if (run.get('crowd_pan') or start != row['first'] or end != row['end']
                or len(run.get('observed', ())) != end-start):
            continue
        actor = identities[pid]
        if actor not in by_actor:
            by_actor[actor] = np.zeros_like(counts, bool)
        by_actor[actor][start:end] |= run['observed']
        if len(person.get('source_ids') or [pid]) == 1:
            measured[pid,index] = run
    for times in by_actor.values():
        counts += times
    return {key:(run, counts[run['first']:run['end']] >= 3)
            for key,run in measured.items()}


def restore(stable, raw, points, focal, width, height, evidence, fps=30):
    """Relax the rate bound only along a coherent approach of a cropped torso.

    Never extrapolate across a missing actor or change lens/rig scale. The
    caller refits XY against the original joints at the recovered depth.
    """
    from scipy.ndimage import gaussian_filter1d, median_filter
    run, together = evidence
    boxes = np.asarray(run['boxes'], float)
    if boxes.shape != (len(stable), 4) or len(stable) < round(.25*fps):
        return stable, []
    torso = points[:,[5,6,11,12]]
    xy = torso[:,:,:2]
    shoulders, hips = xy[:,:2].mean(1), xy[:,2:].mean(1)
    span = np.linalg.norm(hips-shoulders, axis=1)
    size = boxes[:,2:]-boxes[:,:2]
    center = boxes[:,0]+.5*size[:,0]
    valid = (together & np.asarray(run['observed'], bool)
             & np.isfinite(torso).all((1,2)) & (torso[:,:,2].min(1) >= .50)
             & (xy >= boxes[:,None,:2]-4).all((1,2)) & (xy <= boxes[:,None,2:]+4).all((1,2))
             & (boxes[:,3] >= .94*height) & (size[:,1] >= .44*height)
             & (hips[:,1]-shoulders[:,1] > .15*height) & (span < .76*size[:,1])
             & (span*raw > .26*focal) & (span*raw < .67*focal)
             & (raw > 1.) & (raw < stable*.94))
    ticks = np.flatnonzero(valid)
    if not len(ticks):
        return stable, []
    # A cropped passer replacing a distant body must not inherit its scale.
    jump = (np.diff(ticks) > 2) | (np.abs(np.diff(center[ticks])) > .13*width)
    for samples in (span, size[:,0], raw):
        jump |= np.abs(np.diff(np.log(samples[ticks]))) > np.log(1.65)
    result = stable.copy()
    review = []
    for ix in np.split(ticks, np.flatnonzero(jump)+1):
        if (len(ix) < max(4,round(.13*fps)) or np.ptp(center[ix]) < .05*width
                or np.ptp(span[ix]) < .15*np.median(span[ix])
                or np.median(raw[ix[-2:]]) >= .94*np.median(raw[ix[:2]])
                or np.max(span[ix[2:]]) < 1.1*np.median(span[ix[:2]])
                or np.max(span[ix]) < .21*height or np.median(raw[ix]/stable[ix]) > .84):
            continue
        # Repeated exposures and a single jump are not a continuous pass.
        if np.count_nonzero(np.abs(np.diff(center[ix])) > .005*width) < 3:
            continue
        # Bridge only one interior exposure supported on both sides. No
        # invented pose or actor visibility goes back into the measurements.
        path = np.arange(ix[0], ix[-1]+1)
        if len(path) > 1.4*len(ix) or not together[path].all():
            continue
        target = np.interp(path, ix, median_filter(raw[ix], size=3, mode='nearest'))
        drop = np.minimum(stable[path]-target, .40*stable[path]).clip(min=0.)
        # Bound both entry and release speed against the unchanged track.
        ramp = 5.4/fps*np.arange(1,len(path)+1)
        for view, anchored in ((drop, ix[0]>0), (drop[::-1], ix[-1]<len(stable)-1)):
            if anchored:
                np.minimum(view, ramp, out=view)
            view[:] = np.minimum.accumulate(view-ramp)+ramp
        padded = np.r_[0. if ix[0] else drop[0],drop,0. if ix[-1]<len(stable)-1 else drop[-1]]
        drop = gaussian_filter1d(padded, max(.65, fps*.025), mode='nearest')[1:-1]
        if ix[0] > 0:
            np.minimum(drop, ramp, out=drop)
        if ix[-1] < len(stable)-1:
            np.minimum(drop, ramp[::-1], out=drop)
        # Do not manufacture a retreat while the observed torso still grows.
        depth = stable[path]-drop
        peak = int(ix[np.argmax(span[ix])]-ix[0])
        depth[:peak+1] = np.maximum.accumulate(depth[peak::-1])[::-1]
        result[path] = np.minimum(stable[path], depth)
        review.append(dict(first=int(ix[0]), end=int(ix[-1]+1),
                           max_depth_recovery_m=round(float(np.max(stable[path]-result[path])),4)))
    return result, review
