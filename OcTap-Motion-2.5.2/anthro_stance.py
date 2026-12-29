"""Recover a standard character's relaxed stance after a visible jump landing."""
import numpy as np

from . import previs_deck_contact as deck


def _recovery(points, sole, fps, height):
    n = len(sole)
    result = np.zeros(n)
    valid = np.flatnonzero(np.isfinite(sole))
    if len(valid) < max(6, int(.5*fps)):
        return result
    floor = np.percentile(sole[valid], 85)
    values = np.interp(np.arange(n), valid, sole[valid])
    supported = values > floor-.035*height
    ankles = points[:, [15,16]]
    def ankles_still(frames):
        sample = ankles[frames]
        return (sample[:,:,2].min()>.24 and np.ptp(sample[:,:,1],axis=0).max()<.045*height)
    supported[:valid[0]] = False
    if n-1-valid[-1] > .08*fps or not ankles_still(slice(valid[-1],n)):
        supported[valid[-1]+1:] = False
    for left, right in zip(valid[:-1], valid[1:]):
        if right-left > .24*fps or (right-left > .08*fps and not ankles_still(slice(left,right+1))):
            supported[left+1:right] = False
    shoulders = points[:, [5,6], :2].mean(1)
    hips = points[:, [11,12], :2].mean(1)
    feet = points[:, [15,16], :2].mean(1)
    quality = np.minimum(points[:, [5,6], 2].mean(1), points[:, [11,12], 2].mean(1))
    edges = np.flatnonzero(np.diff(np.r_[False,supported,False].astype(int)))
    for first, end in edges.reshape(-1,2):
        if end-first < .45*fps:
            continue
        prior = sole[max(0,first-round(.6*fps)):first]
        if np.count_nonzero(prior < floor-.07*height) < max(2, round(.05*fps)):
            continue
        # Feet stay at one level while shoulders and pelvis rise out of compression.
        s = slice(first,end)
        top = shoulders[s,1]
        hip = hips[s,1]
        delta = np.minimum(np.maximum.accumulate(top)-top, np.maximum.accumulate(hip)-hip)
        stature = np.maximum(floor-top, .1*height)
        recovered = np.clip((delta/height-.022)/.073, 0., 1.)
        upright = np.clip(((floor-hip)/stature-.34)/.14, 0., 1.)
        balanced = (np.abs(feet[s,0]-hips[s,0]) < stature*.22)
        balanced &= (np.abs(hips[s,0]-shoulders[s,0]) < stature*.19)
        evidence = np.clip((quality[s]-.17)/.10, 0., 1.)
        result[s] = recovered * upright * balanced * evidence
    return deck._smooth(result, max(1, round(fps*.08)))


def correct(rotations, roots, rest, points, sole, cameras, fps, height):
    weight = _recovery(points, sole, fps, height)
    if not np.any(weight):
        return rotations
    C = cameras[:, :3, :3]
    # A moving/tilted camera can make the source appear to rise above a fixed foot.
    depth = np.median(np.linalg.norm(roots-cameras[:,:3,3], axis=1))
    if (np.ptp(cameras[:,:3,3],axis=0).max() > .035*depth
            or np.min(C[:,:,2] @ C[0,:,2]) < .997 or np.min(C[:,2,1]) < .90):
        return rotations
    result = rotations.copy()
    pos = deck._positions(result, roots, rest)
    torso = pos[:,12]-pos[:,0]
    local = np.einsum('ti,tij->tj', torso, C)
    pitch = np.arctan2(local[:,2], local[:,1])
    limit = np.radians(11.)
    correction = (np.clip(pitch,-limit,limit)-pitch)*weight
    c,s = np.cos(correction),np.sin(correction)
    turn = np.broadcast_to(np.eye(3), (len(roots),3,3)).copy()
    turn[:,1,1],turn[:,1,2],turn[:,2,1],turn[:,2,2] = c,-s,s,c
    world = C @ turn @ C.transpose(0,2,1)
    upper = [0,3,6,9,12,13,14,15,16,17,18,19,20,21,22,23]
    result[:,upper] = world[:,None] @ result[:,upper]
    pos = deck._positions(result, roots, rest)
    for side in (0,1):
        hip,knee,ankle = 1+side,4+side,7+side
        a,b = np.linalg.norm(rest[hip]-rest[knee]),np.linalg.norm(rest[knee]-rest[ankle])
        reach = np.sqrt(a*a+b*b+2*a*b*np.cos(np.radians(17.)))
        current = pos[:,ankle]-pos[:,hip]
        lateral = current[:,:2].copy()
        radius = np.linalg.norm(lateral,axis=1)
        lateral *= np.minimum(1., .20*reach/np.maximum(radius,1e-8))[:,None]
        target = np.column_stack((lateral, -np.sqrt(np.maximum(0.,reach**2-(lateral*lateral).sum(1)))))
        deck._ankle_ik(result, pos, side, (target-current)*weight[:,None], limit_degrees=105.)
    return result
