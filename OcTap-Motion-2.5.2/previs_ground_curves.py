"""Work out bounded ground curves before writing Blender animation."""
import numpy as np


def _envelope(lower, upper, low_step, high_step):
    lower, upper = lower.copy(), upper.copy()
    for i in range(len(lower)-2, -1, -1):
        lower[i] = max(lower[i], lower[i+1] - high_step[i])
        upper[i] = min(upper[i], upper[i+1] - low_step[i])
    for i in range(1, len(lower)):
        lower[i] = max(lower[i], lower[i-1] + low_step[i-1])
        upper[i] = min(upper[i], upper[i-1] + high_step[i-1])
    return lower, upper


def support_curve(samples, wanted, low_step, high_step, fps):
    """Preserve the existing rate and fade while meeting reliable support bounds."""
    known = np.flatnonzero(np.isfinite(samples))
    minimum = max(4, round(.15 * fps))
    trusted = np.zeros(len(samples),bool)
    for span in np.split(known,np.flatnonzero(np.diff(known)>fps)+1):
        if len(span)>=minimum:
            trusted[span] = True
    lower = np.where(trusted, np.maximum(-.65,samples-.01), -.65)
    upper = np.where(trusted, np.minimum(.65,samples+.0495), .65)
    floor, ceiling = _envelope(lower,upper,low_step,high_step)
    if np.any(floor > ceiling + 1e-9):
        # Prefer staying above the real floor when the same physical
        # trajectory cannot satisfy both sides of the band exactly.
        return wanted
    curve = np.clip(np.where(trusted,np.maximum(samples,wanted),wanted),floor,ceiling)
    for i in range(1,len(curve)):
        curve[i] = np.clip(curve[i],max(floor[i],curve[i-1]+low_step[i-1]),
                          min(ceiling[i],curve[i-1]+high_step[i-1]))
    return curve


def limiting_ray_delta(desired, rays, roots, fps, *, root_speed=1.8):
    """Limit each root step while keeping its correction on the measured view ray."""
    lengths = np.linalg.norm(rays,axis=1)
    direction = np.divide(rays,lengths[:,None],out=np.zeros_like(rays),where=lengths[:,None]>1e-8)
    allowed = np.maximum(0.,root_speed/fps-np.linalg.norm(np.diff(roots,axis=0),axis=1))
    relevant = np.isfinite(allowed)
    allowed = np.where(relevant,allowed,np.inf)
    target = desired*lengths
    turn = np.linalg.norm(np.diff(direction,axis=0),axis=1)
    turning = (target[:-1]>1e-8) & (target[1:]>1e-8) & (turn>1e-6) & relevant
    # A change of direction consumes part of the same step budget as a change
    # of distance. A difficult exposure affects its immediate neighbourhood.
    angular_cap = np.full_like(turn,np.inf)
    angular_cap[turning] = .35*allowed[turning]/turn[turning]
    target = np.minimum(target,np.minimum(np.r_[np.inf,angular_cap],np.r_[angular_cap,np.inf]))
    step = np.maximum(0.,allowed-turn*np.minimum(target[:-1],target[1:]))
    for i in range(len(target)-2,-1,-1):
        target[i] = min(target[i],target[i+1]+step[i])
    for i in range(1,len(target)):
        target[i] = min(target[i],target[i-1]+step[i-1])
    return direction*target[:,None]


def vertical_curve(required, low_step, high_step):
    """Minimal nonnegative lift that satisfies the lower bounds and root speed."""
    lower = np.maximum(required, 0.)
    for i in range(len(lower)-2, -1, -1):
        lower[i] = max(lower[i], lower[i+1] - high_step[i])
    for i in range(1, len(lower)):
        lower[i] = max(lower[i], lower[i-1] + low_step[i-1])
    return lower


