"""Measure alternating heel rises in a tracked close-up, in shot-local time."""
import numpy as np


def _measure(directory, row, bottom, cancel):
    import cv2

    # A stable vertical band avoids following the bounding box up with the shoe.
    radius = int(np.clip(np.median(row['size'][:, 0]) * 180, 22, 55))
    y = round(bottom * 180)
    movie = cv2.VideoCapture(str(directory / 'input.mp4'))
    previous = None
    samples = [(0., 0., 0.)]
    try:
        for i in range(row['times'][-1] + 1):
            if i % 8 == 0:
                cancel()
            ok, frame = movie.read()
            if not ok:
                break
            gray = cv2.cvtColor(cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA),
                                cv2.COLOR_BGR2GRAY)
            band = gray[max(0, y - 55):y + 9]
            if previous is not None:
                x = round(np.clip(np.interp(i, row['times'], row['center']), 0., 1.) * 320)
                flow = cv2.calcOpticalFlowFarneback(previous, band, None, .5, 2, 13, 2, 5, 1.2, 0)
                lo, hi = max(0, x - radius), min(320, x + radius)
                fg = flow[:, lo:hi, 1]
                bg = np.hstack((flow[:, :lo, 1], flow[:, hi:, 1]))
                # Cancel shared camera motion. The faster upward pixels belong
                # to the swinging foot, even when the planted foot dominates.
                up = np.median(bg) - fg
                rise = max(0., np.percentile(up, 90))
                active = np.maximum(up - rise * .5, 0)
                weight = active.sum(axis=0)
                offset = np.dot(weight, np.arange(lo, hi) + .5 - x) / (radius * weight.sum() + 1e-6)
                pan = np.median(np.hstack((flow[:, :lo, 0], flow[:, hi:, 0])))
                across = np.sum(active * (flow[:, lo:hi, 0] - pan)) / (weight.sum() + 1e-6)
                samples.append((rise, offset, across))
            previous = band
    finally:
        movie.release()
    return np.asarray(samples).T


def _solve(rise, offset, fps, across=None):
    """Fit one beat per step. Require repetition and alternating lateral evidence."""
    if len(rise) < max(9, .8 * fps) or not np.isfinite((rise, offset)).all():
        return {}
    # Smooth over duplicate exposures without changing the time coordinate.
    window = np.ones(1 + max(1, round(.06 * fps)))
    smooth = np.convolve(rise, np.convolve(window, window) / len(window)**2, 'same')
    base, high = np.percentile(smooth, [50, 85])
    if (high - base) * fps < 18 or high < base * 1.5:
        return {}
    peaks = []
    spacing = max(3, round(.34 * fps))
    for i in np.argsort(-smooth):
        if smooth[i] < (base + high) / 2:
            break
        nearby = smooth[max(0, i - spacing):i + spacing + 1]
        if smooth[i] == nearby.max() and all(abs(i - j) >= spacing for j in peaks):
            peaks.append(i)
    if len(peaks) < 3:
        return {}

    peaks.sort()
    beats = np.arange(len(peaks))
    period, first = np.polyfit(beats, peaks, 1)
    if (not .36 * fps <= period <= .96 * fps
            or np.max(np.abs(first + beats * period - peaks)) > .13 * period
            or max(first, len(rise) - 1 - peaks[-1]) > 1.15 * period):
        return {}

    radius = max(1, round(.15 * period))
    votes, travel = [], []
    for k, peak in enumerate(peaks):
        span = slice(max(0, peak - radius), peak + radius + 1)
        energy = rise[span].sum()
        travel.append(energy)
        votes.append((-1)**k * np.dot(offset[span], rise[span]) / max(energy, 1e-6))
    # A crossing foot can be nearly centred. Reject one-sided motion, e.g.
    # a prop swinging repeatedly at the same edge of the tracked region.
    votes = np.asarray(votes)
    side = votes.mean()
    if (abs(side) < .08 or abs(side) < .6 * np.abs(votes).mean()
            or not all(np.any(votes[k::2] * np.sign(side) > .05) for k in (0, 1))):
        return {}

    # Crossed ankles can put the leaving heel on the opposite side. Only
    # reverse the estimate when the outward motion and the later, separated
    # heel agree over successive swings in both directions.
    crossed_steps = False
    if across is not None:
        crossed = []
        for k, peak in enumerate(peaks):
            early = slice(max(0, peak-radius), peak+radius+1)
            late = slice(peak+round(.19*period), peak+round(.48*period)+1)
            if rise[late].sum() < .08*travel[k]:
                continue
            expected = -np.sign(side)*(-1)**k
            drift = np.average(across[early], weights=rise[early])
            spread = np.average(offset[late], weights=rise[late])
            if expected*drift*fps > 20 and expected*spread > .12:
                crossed.append(k)
        if len(crossed) >= max(3,.75*len(peaks)) and len({i%2 for i in crossed}) == 2:
            side = -side
            crossed_steps = True

    # Heel rotation produces peak upward flow shortly after toe-off. Anchor
    # phase zero to the start of the swing, not to its fastest exposure.
    # Use the same approximate image-height to metre scale as the shoe plan.
    return dict(step_frames=round(float(period), 3), lead='left' if side < 0 else 'right',
                crossed_steps=crossed_steps, phase=round(float(.10 - first / period), 5),
                lift=round(float(np.clip(np.median(travel) / 180 * .56, .052, .125)), 4))


def estimate(directory, row, scores, fps, cancel):
    """Return only reliable corrections to the existing foot plan, or none."""
    if (not np.isfinite(fps) or fps <= 0 or len(row['times']) < .8 * fps
            or len({q[0] for q in scores.get('feet', ())}) < 3):
        return {}
    bottom = float(np.median(row['boxes'][:, 3]))
    if not .5 < bottom <= 1.05:
        return {}
    rise, offset, across = _measure(directory, row, bottom, cancel)
    if len(rise) <= row['times'][-1]:
        return {}
    return _solve(rise, offset, fps, across)
