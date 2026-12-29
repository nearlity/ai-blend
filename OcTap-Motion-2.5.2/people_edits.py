"""Preserve independent motion takes and match cast across evidenced camera edits."""
from collections import deque

import numpy as np

try:
    from . import person_tracking
    from .person_identity import overlaps
except ImportError:
    import person_tracking
    from person_identity import overlaps


class CameraEdits:
    """Inspect six small normalized views while the detector already has each frame."""
    def __init__(self):
        self.views = deque(maxlen=6)
        self.cuts = []

    def observe(self, frame, image):
        import cv2
        gray = cv2.cvtColor(cv2.resize(image, (64, 36)), cv2.COLOR_BGR2GRAY).astype(np.float32)
        gray -= gray.mean()
        gray /= max(8., float(gray.std()))
        self.views.append(gray)
        if len(self.views) < 6:
            return
        a, b, c, d, e, f = self.views
        def distance(x, y):
            return float(np.sqrt(np.mean((x-y)**2)))
        jump = distance(c, d)
        if jump < .95:
            return
        within = max(distance(a,b), distance(b,c), distance(d,e), distance(e,f))
        if jump > 1.8*within and min(distance(x,y) for x in (a,b,c) for y in (d,e,f)) > .85:
            self.cuts.append(frame-2)


def _split(track, cuts):
    runs = []
    for run in track['runs']:
        first, end = run['first'], run['end']
        interior = [c for c in cuts if first < c < end]
        if not interior:
            runs.append(run)
            continue
        for left, right in zip([first, *interior], [*interior, end]):
            lo, hi = left-first, right-first
            observed = np.flatnonzero(run['observed'][lo:hi])
            if len(observed) < 2:
                continue
            start, stop = lo + int(observed[0]), lo + int(observed[-1]) + 1
            if stop-start >= 4:
                runs.append(dict(run, first=first+start, end=first+stop,
                                 boxes=run['boxes'][start:stop], observed=run['observed'][start:stop]))
    if runs:
        return dict(track, runs=runs, first=runs[0]['first'], end=runs[-1]['end'],
                    observed_frames=sum(sum(r['observed']) for r in runs))
    return None


def _samples(person, banks, first, end):
    keys = set(person.get('source_ids', ())) | {person['id']}
    return np.asarray([r['vector'] for k in keys for r in banks.get(str(k), ())
                       if first <= r['frame'] < end], dtype=np.float32)


def _similarity(a, b):
    if min(len(a), len(b)) < 4:
        return 0.
    # OSNet supplies unit vectors. Require several matching observations in both directions.
    matches = a @ b.T
    count = min(matches.shape)
    return float(min(np.median(np.sort(matches.max(axis=axis))[-count:]) for axis in (0,1)))


def reconcile(people, banks, cuts, frames, fps, width, height):
    """A two-person reverse shot needs a recognizable common actor and an independent match."""
    if not cuts:
        return people, []
    people = [p for track in people if (p := _split(track, cuts))]
    joins = []
    if not banks:
        return people, joins
    boundaries = [0, *cuts, frames]
    for i, cut in enumerate(cuts):
        before, after = boundaries[i], boundaries[i+2]
        # Consider cast near the edit, including actors temporarily behind another performer.
        window = max(4, round(fps))
        def cast(start, end):
            return {p['id']:p for p in people if any(min(r['end'],end)-max(r['first'],start) >= 4 for r in p['runs'])}
        left = cast(max(before,cut-window), cut)
        right = cast(cut,min(after,cut+window))
        shared = left.keys() & right.keys()
        if len(left) != 2 or len(right) != 2 or len(shared) != 1:
            continue
        anchor = shared.pop()
        old = left[(left.keys()-{anchor}).pop()]
        new = right[(right.keys()-{anchor}).pop()]
        if overlaps(old,new) or old['first'] >= new['first']:
            continue
        left_anchor = _samples(left[anchor],banks,before,cut)
        right_anchor = _samples(right[anchor],banks,cut,after)
        outgoing = _samples(old,banks,before,cut)
        incoming = _samples(new,banks,cut,after)
        same = _similarity(outgoing,incoming)
        anchor_score = _similarity(left_anchor,right_anchor)
        rival = max(_similarity(left_anchor,incoming), _similarity(outgoing,right_anchor))
        # The immediately adjacent views must both be discriminative. A previously
        # verified view can supply the stronger appearance match for a turning actor.
        history = _similarity(_samples(old,banks,0,cut),incoming)
        if min(same,anchor_score) < .60 or min(same,anchor_score)-rival < .06 or history < .72:
            continue
        manifest = dict(schema=person_tracking.SCHEMA, fps=fps, frames=frames, width=width, height=height, tracks=people)
        people = person_tracking.merge_tracks(manifest, new['id'], old['id'])['tracks']
        joins.append(dict(frame=cut, source=new['id'], target=old['id'], anchor=anchor,
                          appearance=round(same,4), earlier_views=round(history,4), rival=round(rival,4)))
    return people, joins
