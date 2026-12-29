"""Recover an inverted leg only when its visible source chain contradicts FK."""
import numpy as np
from scipy.spatial.transform import Rotation


def _spans(mask):
    return np.flatnonzero(np.diff(np.r_[False, mask, False].astype(int))).reshape(-1, 2)


def restore(local, rest, roots, intrinsics, keypoints, width, height, fps=30):
    try:
        from .previs_geometry import fk
    except ImportError:
        from previs_geometry import fk
    if len(local) < max(8, round(.3*fps)):
        return local, []
    _, positions = fk(local, rest, roots)
    pixels = np.einsum('tij,tkj->tki', intrinsics, positions)
    pixels = pixels[:,:,:2] / np.maximum(pixels[:,:,2:], .01)
    result = local
    reports = []
    for side in (0, 1):
        hip, knee, ankle = 1+side, 4+side, 7+side
        chain = keypoints[:, [11+side, 13+side, 15+side]]
        xy, score = chain[:,:,:2], chain[:,:,2]
        observed = np.diff(xy, axis=1)
        length = np.linalg.norm(observed, axis=2)
        measured = ((score.min(1) >= .60) & (length.min(1) > max(6., .018*height)) &
                    (xy[:,:,0].min(1) > .005*width) & (xy[:,:,0].max(1) < .995*width) &
                    (xy[:,:,1].min(1) > .005*height) & (xy[:,:,1].max(1) < .985*height))
        # A bent or raised leg can be a deliberate kick or a crouch. Only
        # an observed, extended downward chain supplies a standing reference.
        upright = measured & np.all(observed[:,:,1] > .72*length, axis=1)
        exits_bottom = ((score[:,:2].min(1) >= .60) & (xy[:,1,1] < .98*height) &
                        (xy[:,2,1] >= .96*height) & (xy[:,0,1] > 0) &
                        (xy[:,:2,0].min(1) > .005*width) & (xy[:,:2,0].max(1) < .995*width) &
                        (observed[:,0,1] > max(6., .04*height)) & (observed[:,0,1] > .72*length[:,0]))
        if not upright.any():
            continue
        predicted = np.diff(pixels[:, [hip, knee, ankle]], axis=1)
        predicted_length = np.linalg.norm(predicted, axis=2)
        agreement = np.sum(predicted*observed, axis=2) / np.maximum(predicted_length*length, 1e-6)
        bad = upright & (agreement.min(1) < -.15)
        trusted = upright & (agreement.min(1) > .90) & np.all(predicted_length > .48*length, axis=1)
        if not bad.any() or not trusted.any():
            continue
        for first, end in _spans(bad):
            if end-first < max(4, round(.18*fps)):
                continue
            # Include the transition into the fold. A landmark disappearing
            # near the frame edge allows only a brief ease back to raw motion.
            lo, hi = first, end
            while lo and upright[lo-1] and not trusted[lo-1]:
                lo -= 1
            while hi < len(local) and upright[hi] and not trusted[hi]:
                hi += 1
            # As the ankle leaves the bottom edge, the detector often pins it
            # to the last pixel. Keep the supported stance briefly while the
            # observed thigh continues out instead of flashing a folded leg.
            grace = round(.8*fps)
            while lo and lo > first-grace and exits_bottom[lo-1]:
                lo -= 1
            while hi < len(local) and hi < end+grace and exits_bottom[hi]:
                hi += 1
            radius = round(.7*fps)
            left = np.flatnonzero(trusted[max(0,lo-radius):lo]) + max(0,lo-radius)
            right = np.flatnonzero(trusted[hi:hi+radius]) + hi
            if not len(left) and not len(right):
                continue
            # Select the closest matching leg directions from each connected
            # side. Preserve the current pelvis/torso and local foot flex.
            ref = []
            direction = np.median(observed[first:end]/length[first:end,:,None],axis=0)
            for candidates in (left, right):
                if len(candidates):
                    delta = observed[candidates]/length[candidates,:,None] - direction
                    ref.append(candidates[np.argmin(np.sum(delta*delta,axis=(1,2)))])
            ramp = max(2, round(.13*fps))
            start, stop = max(0,lo-ramp), min(len(local),hi+ramp)
            frames = np.arange(start,stop)
            weight = np.minimum(np.clip((frames-start)/ramp,0,1),
                                np.clip((stop-1-frames)/ramp,0,1))
            if start == 0:weight[frames < lo] = 1.
            if stop == len(local):weight[frames >= hi] = 1.
            if result is local:
                result = local.copy()
            for joint in (hip, knee):
                target = Rotation.from_matrix(local[ref[0],joint])
                if len(ref)==2:
                    blend = np.clip((frames-ref[0])/(ref[1]-ref[0]),0,1)
                    turn = Rotation.from_matrix(local[ref[1],joint]) * target.inv()
                    target = Rotation.from_rotvec(blend[:,None]*turn.as_rotvec()) * target
                original = Rotation.from_matrix(local[frames,joint])
                delta = (target * original.inv()).as_rotvec()
                result[frames,joint] = (Rotation.from_rotvec(weight[:,None]*delta)*original).as_matrix()
            reports.append(dict(side=side, observed_range=[int(first), int(end)], references=[int(f) for f in ref]))
    return result, reports
