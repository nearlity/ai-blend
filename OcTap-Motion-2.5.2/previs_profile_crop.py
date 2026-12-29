"""Anchor an edge-cropped foreground profile to landmarks belonging to that person."""
import numpy as np

from . import base_bodies, previs_closeup, previs_deck_contact, previs_portrait_framing


def measure(shot, actor, observed, width, height):
    if observed is None or shot.get('framing_actor_count', len(shot['actors'])) < 2:
        return None
    # Reserve this refit for a poor 3D solution beside a separately tracked person.
    error = actor.get('quality', {}).get('median_error_px')
    if error is None or error < .045 * width:
        return None
    box, points = observed
    full_height = (box[:, 1] < .065 * height) & (box[:, 3] > .94 * height)
    right_edge = np.mean(full_height & (box[:, 2] > .98 * width) & (box[:, 0] > .28 * width))
    left_edge = np.mean(full_height & (box[:, 0] < .02 * width) & (box[:, 2] < .72 * width))
    if max(left_edge, right_edge) < .75:
        return None
    edge = 1 if right_edge > left_edge else -1
    nose = points[:, 0]
    choices = []
    for eye_i, ear_i in ((1, 3), (2, 4)):
        eye, ear = points[:, eye_i], points[:, ear_i]
        span = edge * (ear[:, 0] - eye[:, 0])
        # The far eye may belong to the other face. Only use a consistent
        # same-side eye and ear that lie within this actor's tracking box.
        good = ((eye[:, 2] > .4) & (ear[:, 2] > .6) & (nose[:, 2] > .38)
                & (eye[:, 0] >= box[:, 0]) & (eye[:, 0] <= box[:, 2])
                & (span > .035 * width) & (span < .24 * width)
                & (abs(ear[:, 1]-eye[:, 1]) < .16 * height)
                & (abs(nose[:, 0]-eye[:, 0]) < .70 * span))
        choices.append((int(good.sum()), eye, ear, span, good))
    count, eye, ear, span, good = max(choices, key=lambda item: item[0])
    if count < max(7, .55 * len(box)):
        return None
    size = 3.6 * span
    features = np.column_stack((ear[:, 0] + .50 * (ear[:, 0]-eye[:, 0]),
                                ear[:, 1] - .22 * size, size))
    t = np.arange(len(box))
    measured = np.stack([np.interp(t, t[good], values[good]) for values in features.T], axis=1)
    arms = []
    for side in (0, 1):
        elbow, wrist = points[:, 7+side], points[:, 9+side]
        usable = ((wrist[:, 2] > .38) & (elbow[:, 2] > .28)
                  & (wrist[:, 0] >= box[:, 0] - .02*width) & (wrist[:, 0] <= box[:, 2] + .02*width)
                  & (wrist[:, 1] < .92*height))
        if usable.sum() < max(5, .5 * len(box)):
            continue
        xy = np.column_stack((elbow[:, :2], wrist[:, :2]))
        track = np.stack([np.interp(t, t[usable], values[usable]) for values in xy.T], axis=1)
        arms.append((side, float(np.median(wrist[usable, 2])), previs_closeup._smooth(track, 2)))
    # A tight profile can show only the face and the collar. Require both
    # same-person eye and ear estimates to agree before assuming cropped arms.
    if not arms:
        eyes = np.linalg.norm(points[:, 1, :2] - points[:, 2, :2], axis=1)
        ears = np.linalg.norm(points[:, 3, :2] - points[:, 4, :2], axis=1)
        collar = points[:, 5:7, 1].min(1) > .77*height
        paired = (points[:, 1:5, 2].min(1) > .45) & (eyes < .055*width) & (ears < .055*width)
        partial = (box[:, 2]-box[:, 0] < .39*width) & (span > .105*width)
        if np.mean(good & collar & paired & partial) < .55:
            return None
    if len(arms)==2:
        separation = np.linalg.norm(arms[0][2][:, 2:] - arms[1][2][:, 2:], axis=1)
        if np.median(separation) < .06 * height:
            _, confidence, track = max(arms, key=lambda a: a[1])
            # Both estimators followed the same visible hand. Its contour
            # belongs to the near side of this over-the-shoulder profile.
            arms = [(0 if edge == 1 else 1, confidence, track)]
    return edge, previs_closeup._smooth(measured, 2), count, arms


def fit(rig, rotations, cameras, intrinsics, measured):
    edge, observed, count, arms = measured
    # The subject looks inwards across the image. The near ear is visible,
    # while the opposite eye is occluded. Align the torso and head to this view.
    up = cameras[:, :3, 1]
    forward = (-edge * cameras[:, :3, 0] - .52 * cameras[:, :3, 2]) / np.hypot(1., .52)
    basis = np.stack((np.cross(up, forward), up, forward), axis=-1)
    correction = basis @ rotations[:, 9].transpose(0, 2, 1)
    posed = correction[:, None] @ rotations
    posed[:, 12] = basis
    posed[:, 15] = basis
    rest = np.array([rig.data.bones[n].head_local[:] for n in base_bodies.NAMES]) @ base_bodies.MODEL_TO_BODY
    center = np.array(rig['octap_previs_head_center']) @ base_bodies.MODEL_TO_BODY
    roots = previs_portrait_framing.frame_roots(posed, rest, center, rig['octap_previs_head_width'],
                                               observed, cameras, intrinsics)
    # When a wrist is hidden at the crop edge there is no evidence for a raised
    # forearm. Carry that arm with the torso. Fit independently observed limbs.
    for joint in (16, 17, 18, 19, 20, 21, 22, 23):
        posed[:, joint] = basis
    fit_arms(rig,posed,roots,rest,cameras,intrinsics,arms)
    rig['octap_profile_crop_samples'] = count
    return posed, roots


def _ray_sphere(origin,direction,center,length):
    # Positive ray intersections preserve both the observed pixel and bone
    # length. When the measurement is out of reach, keep the nearest point.
    axis=direction/np.linalg.norm(direction)
    nearest=origin+axis*max(.05,np.dot(center-origin,axis))
    off=nearest-center
    discriminant=length**2-np.dot(off,off)
    if discriminant<0:return [center+off*length/np.linalg.norm(off)]
    step=axis*np.sqrt(discriminant)
    return [p for p in (nearest-step,nearest+step) if np.dot(p-origin,axis)>.04] or [nearest+step]


def fit_arms(rig,posed,roots,rest,cameras,intrinsics,arms, *, use_rays=False, behind=False):
    joints = previs_deck_contact._positions(posed, roots, rest)
    from .previs_door_hand import rigid_hand_end
    for side, _, track in arms:
        shoulder, elbow, wrist, palm = (16+side, 18+side, 20+side, 22+side)
        upper = rest[elbow] - rest[shoulder]
        end_face = rigid_hand_end(rest, 'RIGHT' if side else 'LEFT', rig['octap_block_preset'])
        forearm = np.mean(end_face, axis=0) - rest[elbow]
        length1, length2 = np.linalg.norm(upper), np.linalg.norm(forearm)
        for i, camera in enumerate(cameras):
            start = joints[i, shoulder]
            depth = -(camera[:3, :3].T @ (start - camera[:3, 3]))[2]
            xy = (track[i].reshape(2, 2) - intrinsics[i, :2, 2]) / intrinsics[i, (0,1), (0,1)]
            local = np.column_stack((xy[:, 0], -xy[:, 1], -np.ones(2))) * depth
            hint, target = local @ camera[:3, :3].T + camera[:3, 3]
            if use_rays:
                origin=camera[:3,3]
                possible=[]
                for elbow_point in _ray_sphere(origin,hint-origin,start,length1):
                    for end in _ray_sphere(origin,target-origin,elbow_point,length2):
                        # When two depths project identically, the hand in
                        # front of the chest is closer to the camera.
                        axis=(target-origin)/np.linalg.norm(target-origin)
                        ray_error=np.linalg.norm(np.cross(end-origin,axis))
                        depth_bias=(-1 if behind else 1)*.012*np.linalg.norm(end-origin)
                        score=ray_error+depth_bias+.008*np.linalg.norm(elbow_point-hint)
                        possible.append((score,elbow_point,end))
                _,bend_point,end=min(possible,key=lambda item:item[0])
                arm=bend_point-start
                lower=end-bend_point
            else:
                reach = target - start
                axis = reach / max(np.linalg.norm(reach), 1e-6)
                distance = np.clip(np.linalg.norm(reach), abs(length1-length2)+.001, length1+length2-.001)
                bend = hint - start
                bend -= axis * (axis @ bend)
                if np.linalg.norm(bend) < .001:
                    continue
                bend /= np.linalg.norm(bend)
                along = (length1**2 - length2**2 + distance**2)/(2*distance)
                arm = along * axis + np.sqrt(max(0., length1**2 - along**2))*bend
                lower=distance*axis-arm
            rot = previs_deck_contact._rotate(posed[i,shoulder] @ upper, arm, np.pi) @ posed[i,shoulder]
            posed[i, shoulder] = rot
            rot = previs_deck_contact._rotate(rot @ forearm, lower, np.pi) @ rot
            posed[i, [elbow, wrist, palm]] = rot

def facing_partner(rig, rotations, roots, observed, cameras, intrinsics, width, height):
    if observed is None:return rotations,roots
    box,kp=observed
    ear=kp[:,3:5]
    span=np.abs(ear[:,0,0]-ear[:,1,0])
    good=(kp[:,1:5,2].min(1)>.50)&(span>.10*width)&(span<.34*width)
    good&=(box[:,3]>.94*height)&(kp[:,5:7,2].min(1)>.45)
    if good.mean()<.65:return rotations,roots
    size=1.20*span
    eyes=kp[:,1:3,:2].mean(1)
    center_x=(ear[:,0,0]+ear[:,1,0])*.5
    measured=np.column_stack((center_x,eyes[:,1]-.08*size,size))
    t=np.arange(len(kp))
    measured=previs_closeup._smooth(np.stack([np.interp(t,t[good],v[good]) for v in measured.T],1),2)
    rest=np.array([rig.data.bones[n].head_local[:] for n in base_bodies.NAMES])@base_bodies.MODEL_TO_BODY
    center=np.array(rig['octap_previs_head_center'])@base_bodies.MODEL_TO_BODY
    roots=previs_portrait_framing.frame_roots(rotations,rest,center,rig['octap_previs_head_width'],measured,cameras,intrinsics)
    arms=[]
    for side in (0,1):
        el,wr=kp[:,7+side],kp[:,9+side]
        seen=(el[:,2]>.40)&(wr[:,2]>.50)&(wr[:,1]<.82*height)
        if seen.mean()<.55:continue
        track=np.column_stack((el[:,:2],wr[:,:2]))
        arms.append((side,0,previs_closeup._smooth(np.stack([np.interp(t,t[seen],v[seen]) for v in track.T],1),1)))
    posed=rotations.copy()
    fit_arms(rig,posed,roots,rest,cameras,intrinsics,arms,use_rays=True)
    return posed,roots
