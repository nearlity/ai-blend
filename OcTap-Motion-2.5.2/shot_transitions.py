"""Streaming evidence for gradual edits, independent of camera and person tracking."""
from collections import deque

import numpy as np


def _band(image):
    """Longest low-variance strip across the picture, without constant letterboxing."""
    flat = image.std(axis=1).mean(axis=1) < 5
    starts = np.flatnonzero(np.diff(np.r_[0, flat, 0])).reshape(-1, 2)
    if not len(starts):
        return None
    l, r = starts[np.argmax(starts[:, 1]-starts[:, 0])]
    if r-l < .06*len(flat) or r-l > .93*len(flat):
        return None
    return (l+r)/(2*len(flat)), image[(l+r)//2].mean(axis=0)


def _mix(sequence):
    """A dissolve jointly removes and reveals detail in distinct parts of the frame."""
    left, q1, mid, q3, right = sequence
    d = right - left
    change = np.mean(np.abs(d))
    if change < 25:
        return
    gray = d.mean(axis=2)
    minority = min(np.mean(gray > 12), np.mean(gray < -12))
    if minority < .10:
        return
    l = left-left.mean()
    r = right-right.mean()
    if min(left.std(), right.std()) < 18 or (l*r).mean() > .69*left.std()*right.std():
        return
    # A darker venue dissolving into a bright one need not have equal areas
    # of growing and fading detail. Require two independent, synchronous
    # fades in that case. A pan, a flash and a global gain change lack this.
    if minority < .15:
        if change < 35 or (l*r).mean() > .45*left.std()*right.std():
            return
        for mask in (gray > 12, gray < -12):
            delta = d[mask]
            ratios = [np.sum((img[mask]-left[mask])*delta)/np.sum(delta*delta)
                      for img in (q1,mid,q3)]
            if min(np.diff(ratios)) < .1 or max(abs(np.array(ratios)-[.25,.5,.75])) > .15:
                return
    norm = np.sum(d*d)
    penalty = 0.
    for image, expected in ((mid, .5), (q1, .25), (q3, .75)):
        residual = image-left
        alpha = np.sum(residual*d)/norm
        error = np.mean(np.abs(residual-alpha*d))/change
        if abs(alpha-expected) > (.06 if minority < .15 else .115) or error > .32:
            return
        penalty += error+abs(alpha-expected)
    return float(change/(1+penalty))


class GradualEdits:
    def __init__(self, fps):
        self.stride = max(1, round(fps/16))
        self.gaps = sorted({max(1, round(fps*span/(4*self.stride))) for span in (.55, .8, 1., 1.5)})
        self.frames = deque(maxlen=4*max(self.gaps)+1)
        self.strips = [[], []]
        self.events = []
        self.fps = fps

    def _flush(self, trace):
        if 5 <= len(trace) <= 2.5*self.fps/self.stride:
            pos = np.array([r[1] for r in trace])
            travel = abs(pos[-1]-pos[0])
            if (travel > .74 and np.abs(np.diff(pos)).sum() < travel+.09
                    and max(abs(np.diff(pos))) < .32
                    and np.median(np.std([r[2] for r in trace], axis=0)) < 43):
                at = int(np.argmin(abs(pos-.5)))
                self.events.append((trace[at][0], 'wipe', float(travel), trace[0][0], trace[-1][0]))
        trace.clear()

    def add(self, index, small):
        if index % self.stride:
            return
        import cv2
        thumb = cv2.resize(small, (64, 48), interpolation=cv2.INTER_AREA).astype(np.float32)
        for trace, view in zip(self.strips, (thumb, thumb.swapaxes(0, 1))):
            b = _band(view)
            if b is None or (trace and abs(trace[-1][1]-b[0]) > .32):
                self._flush(trace)
            if b:
                trace.append((index,*b))
                if len(trace) > 3*self.fps/self.stride:
                    trace.clear()
        self.frames.append(thumb)
        for g in self.gaps:
            if len(self.frames) > 4*g:
                fit = _mix([self.frames[-1-step*g] for step in (4,3,2,1,0)])
                if fit:
                    w = 2*g*self.stride
                    self.events.append((index-w, 'dissolve', fit, index-2*w, index))

    def finish(self, cuts, timestamps, minimum):
        for trace in self.strips:
            self._flush(trace)
        anchors = [0, *[c[0] for c in cuts], len(timestamps)-1]
        chosen = []
        for i, kind, strength, lo, hi in sorted(self.events, key=lambda e: -e[2]):
            if any(lo <= t <= hi or abs(timestamps[t]-timestamps[i]) < minimum for t in anchors):
                continue
            if any(a['first'] <= i <= a['last'] for a in chosen):
                continue
            anchors.append(i)
            chosen.append(dict(frame=i,kind=kind,first=lo,last=hi))
        return sorted(chosen, key=lambda x:x['frame'])

