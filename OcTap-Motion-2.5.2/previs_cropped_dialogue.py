"""Frame a sustained cropped shoulder and an independently observed profile/collar."""

from typing import NamedTuple

import numpy as np

from . import base_bodies, previs_closeup, previs_portrait_framing


def _track(values, good, fps, continuous_outline=None):
    at = np.flatnonzero(good)
    t = np.arange(len(values))
    if (
        len(at) < max(6, 0.65 * len(t))
        or at[0] > 0.18 * fps
        or t[-1] - at[-1] > 0.22 * fps
    ):
        return None
    for i in np.flatnonzero(np.diff(at) > 0.32 * fps):
        left, right = at[i:i+2]
        if (continuous_outline is None or right-left > 0.65*fps
                or not np.all(continuous_outline[left:right+1])):
            return None
    # Each frame keeps its measured position and size, including real pushes and pans.
    series = np.stack([np.interp(t, at, col[at]) for col in values.T], axis=1)
    radius = max(1, round(0.09 * fps))
    series = previs_closeup._smooth(series, radius)
    window = np.hanning(radius * 2 + 3)[1:-1]
    return np.column_stack(
        [
            np.convolve(
                np.pad(col, radius, mode="edge"), window / window.sum(), mode="valid"
            )
            for col in series.T
        ]
    )


def back_shoulder(observed, partner, width, height, fps):
    if observed is None or partner is None:
        return None
    box, k = observed
    other_box, other = partner
    if len(box) < fps or len(box) != len(other_box):
        return None
    # The edge person shows a sliver of their head and the near shoulder, while
    # the independently tracked speaker has two separated eyes and a visible arm.
    gap_left, gap_right = box[:, 0], width - box[:, 2]
    edge = -1 if np.median(gap_left) < np.median(gap_right) else 1
    inward = -edge
    side_gap = gap_left if edge == -1 else gap_right
    inner = box[:, 2] if edge == -1 else box[:, 0]
    separate = other_box[:, 0] - inner if edge == -1 else inner - other_box[:, 2]
    ears = k[:, 3:5, :2].mean(1)
    eyes = k[:, 1:3, :2].mean(1)
    collar = k[:, 5:7, 1].mean(1)
    box_span = box[:, 2] - box[:, 0]
    clearly_separate = (separate > 0.14 * width) & (other[:, 1:3, 2].min(1) > 0.60)
    clearly_separate &= np.abs(other[:, 1, 0] - other[:, 2, 0]) > 0.075 * height
    if np.mean(clearly_separate) < 0.85:
        return None
    good = (
        (side_gap < 0.025 * width)
        & (box[:, 1] < 0.08 * height)
        & (box[:, 3] > 0.93 * height)
        & (box_span > 0.13 * width)
        & (box_span < 0.36 * width)
        & (k[:, 3:5, 2].max(1) > 0.43)
        & (k[:, :3, 2].max(1) > 0.48)
        & (k[:, 5:7, 2].max(1) > 0.34)
        & (k[:, 9:11, 2].max(1) < 0.36)
        & (np.abs(k[:, 1, 0] - k[:, 2, 0]) < 0.055 * height)
        & (np.abs(k[:, 3, 0] - k[:, 4, 0]) < 0.10 * height)
        & (np.abs(k[:, 5, 0] - k[:, 6, 0]) < 0.18 * height)
        & (eyes[:, 1] < 0.26 * height)
        & (collar - ears[:, 1] > 0.27 * height)
        & (collar - ears[:, 1] < 0.67 * height)
    )
    # The inner face outline lies close to the only visible nose/ear profile.
    # The inner lower shoulder outline supplies an independent minimum size.
    tip = inward * np.max(inward * k[:, :5, 0], axis=1)
    span = 0.64 * 1.16 * (collar - ears[:, 1]) + 0.36 * 1.12 * np.abs(inner - tip)
    target = np.column_stack(
        (tip - inward * 0.47 * span, ears[:, 1] - 0.13 * span, span)
    )
    # A shoulder remains at the edge while an ear landmark briefly loses
    # confidence. Bridge only while that person's measured inner contour stays
    # there and the shot still separates the two performers.
    edge_step = np.abs(np.diff(inner, prepend=inner[0])) < .035 * width
    continuous = (clearly_separate & edge_step & (side_gap < .025 * width)
                  & (box[:, 3] > .93 * height) & (k[:, 9:11, 2].max(1) < .4))
    measured = _track(target, good, fps, continuous)
    return None if measured is None else (inward, measured)


class _QuietShoulder(NamedTuple):
    inward: int
    measured: np.ndarray


def quiet_edge(observed, partner, width, height, fps):
    """A persistent profile at a border may have no measurable arm at all.

    Require independent evidence of a second speaker and a stable silhouette
    throughout. Any credible elbow or wrist sample wins over the resting pose.
    """
    if observed is None or partner is None:
        return None
    box,k=observed
    other_box,other=partner
    if len(box)<fps or len(box)!=len(other_box) or np.any(k[:,7:11,2]>=.48):
        return None
    inward=1 if np.median(box[:,0])<np.median(width-box[:,2]) else -1
    gap=box[:,0] if inward==1 else width-box[:,2]
    inner=box[:,2] if inward==1 else box[:,0]
    separation=other_box[:,0]-inner if inward==1 else inner-other_box[:,2]
    width_ratio=(box[:,2]-box[:,0])/width
    edge=((gap<width*.02) & (box[:,1]<.14*height) & (box[:,3]>.92*height)
          & (width_ratio>.12) & (width_ratio<.36) & (separation>.12*width))
    if edge.mean()<.95 or (other[:,1:3,2].min(1)>.60).mean()<.78:
        return None
    if (other[:,7:11,2].max(1)>.56).mean()<.65 or np.any(k[:,13:,2]>.50):
        return None
    face=k[:,:5,:2]
    ears=k[:,3:5,1].mean(1)
    collar=k[:,5:7,1].mean(1)
    profile=((np.ptp(k[:,1:3,0],axis=1)<.055*height)
             & (np.ptp(k[:,5:7,0],axis=1)<.12*height)
             & (np.ptp(face[:,:,0],axis=1)<.22*height))
    good=(edge & profile & (k[:,:5,2].max(1)>.4) & (k[:,5:7,2].max(1)>.25)
          & (collar-ears>.23*height) & (collar-ears<.67*height))
    tip=inward*np.max(inward*face[:,:,0],axis=1)
    span=.66*1.16*(collar-ears)+.34*1.12*np.abs(inner-tip)
    # The head is clipped. Bound the hidden centre by the independently
    # measured shoulder silhouette rather than losing the whole collar.
    span = np.minimum(span, box[:,2]-box[:,0])
    centre = tip-inward*.42*span
    edge_x = 0. if inward == 1 else width
    bound = np.minimum(inward*inner-1.03*span, inward*edge_x-.06*span)
    centre += inward*np.clip(bound-inward*centre, 0., .24*span)
    # An ear can drift upwards at the crop while the nose and shoulder stay put.
    head_y = np.maximum(ears-.12*span, np.minimum(collar-span, face[:,0,1]))
    target=np.column_stack((centre,head_y,span))
    measured=_track(target,good,fps,edge)
    return None if measured is None else _QuietShoulder(inward, measured)


def profile_collar(observed, width, height, fps):
    if observed is None or width < 2.35 * height:
        return None
    box, k = observed
    if len(k) < 0.4 * fps:
        return None
    nose = k[:, 0]
    # Choose the side that persistently places a visible ear behind the nose.
    ear = max(
        (k[:, 3], k[:, 4]),
        key=lambda e: np.median(e[:, 2] * np.abs(e[:, 0] - nose[:, 0])),
    )
    sign = 1 if np.median(nose[:, 0] - ear[:, 0]) > 0 else -1
    span = sign * (nose[:, 0] - ear[:, 0])
    shoulder = k[:, 5:7]
    good = (
        (k[:, 1:3, 2].max(1) > 0.60)
        & (nose[:, 2] > 0.54)
        & (ear[:, 2] > 0.52)
        & (span > 0.30 * height)
        & (span < 0.68 * height)
        & (shoulder[:, :, 1].min(1) > 0.87 * height)
        & (shoulder[:, :, 2].max(1) > 0.32)
        & (box[:, 3] > 0.89 * height)
        & (box[:, 0] > 0.05 * width)
        & (box[:, 2] < 0.95 * width)
        & (np.abs(ear[:, 1] - nose[:, 1]) < 0.38 * span)
    )
    # Reject an actual hand in the face crop, including briefly raised hands.
    limbs = k[:, 7:11]
    visible = (limbs[:, :, 2] > 0.36) & (limbs[:, :, 1] < 0.88 * height)
    if np.any(visible) or np.any(np.mean(k[:, 9:11, 2] > 0.4, axis=0) > 0.10):
        return None
    width_px = 1.48 * span
    target = np.column_stack(
        (
            ear[:, 0] + 0.46 * (nose[:, 0] - ear[:, 0]),
            ear[:, 1] - 0.14 * width_px,
            width_px,
        )
    )
    measured = _track(target, good, fps)
    return None if measured is None else (sign, measured)


def _frame(rig, posed, cameras, intrinsic, measured):
    rest = (
        np.array([rig.data.bones[n].head_local[:] for n in base_bodies.NAMES])
        @ base_bodies.MODEL_TO_BODY
    )
    center = np.array(rig["octap_previs_head_center"]) @ base_bodies.MODEL_TO_BODY
    return previs_portrait_framing.frame_roots(
        posed,
        rest,
        center,
        rig["octap_previs_head_width"],
        measured,
        cameras,
        intrinsic,
    )


def _basis(cameras, toward, across):
    up = cameras[:, :3, 1]
    forward = (across * cameras[:, :3, 0] + toward * cameras[:, :3, 2]) / np.hypot(
        across, toward
    )
    return np.stack((np.cross(up, forward), up, forward), axis=-1)


def fit_back(rig, rotations, cameras, intrinsic, crop):
    inward, measured = crop
    basis = _basis(cameras, -0.88, inward * 0.47)
    posed = basis[:, None] @ rotations[:, 9, None].transpose(0, 1, 3, 2) @ rotations
    # Upright shoulder and back are the visible anatomy. Keep the inferred lower
    # body and retain any actual wrist or arm gesture by rejecting that crop above.
    posed[:, [3, 6, 9, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23]] = basis[:, None]
    if isinstance(crop, _QuietShoulder) and rig.get('octap_block_preset') == 'REFERENCE':
        # This close, the neutral mannequin has a visible neck seam. Nod from
        # the neck pivot, preserving the head bearing. Let the near shoulder
        # slope into the lower edge instead of presenting a vertical arm.
        from mathutils import Matrix
        def tilt(angle):
            return np.asarray(Matrix.Rotation(inward*angle, 3, 'Z'))
        chest = basis @ tilt(.08)
        posed[:, [3, 6, 9, 13, 14]] = chest[:, None]
        posed[:, 12] = chest @ np.asarray(Matrix.Rotation(.22, 3, 'X'))
        near = int(inward > 0)
        posed[:, [16+near,18+near,20+near,22+near]] = (basis @ tilt(-.34))[:, None]
    rig["octap_cropped_back_shoulder_samples"] = len(measured)
    return posed, _frame(rig, posed, cameras, intrinsic, measured)


def fit_countershot(rig, actor, indices, rotations, roots, cameras, intrinsic, width):
    evidence = actor["edge_framing"]
    if evidence["kind"] == "sleeve":
        from . import previs_cropped_sleeve
        return previs_cropped_sleeve.fit(rig, {"cropped_sleeve": evidence}, indices,
                                         rotations, roots, cameras, intrinsic, width)
    measured = np.asarray(evidence["samples"])[indices]
    if evidence["kind"] == "back":
        from .previs_observed_arms import rest_arm_clearance
        posed, roots = fit_back(rig, rotations, cameras, intrinsic, (evidence["side"], measured))
        rest = np.asarray([rig.data.bones[n].head_local[:] for n in base_bodies.NAMES]) @ base_bodies.MODEL_TO_BODY
        for side in (0, 1):
            chain = [16 + side, 18 + side, 20 + side, 22 + side]
            posed[:, chain] = posed[:, chain] @ rest_arm_clearance(rig, rest, posed, roots, side)
        return posed, roots
    from mathutils import Matrix
    basis = cameras[:,:3,:3]
    posed = rotations.copy()
    bearing = np.array([Matrix.Rotation(yaw, 3, 'Y') @ Matrix.Rotation(-roll, 3, 'Z')
                        for roll, yaw in measured[:,3:5]])
    posed[:,15] = basis @ bearing
    return posed, _frame(rig, posed, cameras, intrinsic, measured[:,:3])


def fit_collar(rig, rotations, cameras, intrinsic, crop):
    side, measured = crop
    basis = _basis(cameras, 0.49, side * 0.87)
    posed = rotations.copy()
    posed[:, [3, 6, 9, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23]] = basis[:, None]
    rig["octap_cropped_collar_samples"] = len(measured)
    return posed, _frame(rig, posed, cameras, intrinsic, measured)
