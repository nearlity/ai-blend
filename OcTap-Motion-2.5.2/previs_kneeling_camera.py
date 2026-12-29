"""Recover a stationary kneeling subject and a panning camera from separate cues."""
import numpy as np

from . import previs_camera, previs_closeup, previs_deck_contact as deck, previs_floor_contact as floor


def trusted_background(report, count, fps):
    """Require tracked background or a separately verified rotation through every long gap."""
    if not report or not report.get('rotation_only'):
        return False
    frames = report.get('frames', [])
    if len(frames) != count or count < fps:
        return False
    supported = np.array([row.get('inliers', 0) >= 15 for row in frames])
    for gap in report.get(previs_camera.ROTATION_GAPS_KEY, []):
        first = int(gap['first'])
        supported[first:first+len(gap['rotations'])] = True
    start = previs_camera.pan_tail_start(report,count,fps)
    if start is not None and any(len(report.get(key,[])) == count-start for key in (previs_camera.PAN_TILT_KEY,previs_camera.PAN_TAIL_KEY)):
        supported[start:] = True
    missing = np.flatnonzero(np.diff(np.r_[False, ~supported, False])).reshape(-1, 2)
    return supported.mean() >= .75 and all(end-first <= .35*fps for first,end in missing)


def tripod_framing(head, K, observed, face, width, height, fps):
    """One camera-local mount for the shot. A moving or cropped face cannot steer the lens."""
    if head is None:
        return np.eye(3)
    box, points = observed
    top, confidence = face
    margin = .01*height
    clear = (confidence > .9) & (box[:,1] > margin) & (box[:,0] > 0) & (box[:,2] < width)
    clear &= np.max(head[:,:,2], axis=1) < -.05
    if np.count_nonzero(clear) < max(3, round(.3*fps)):
        return np.eye(3)
    head = head[clear]
    K = K[clear]
    top = top[clear]
    box = box[clear]
    # The detector box may include a raised arm. Prefer the eyes and nearer
    # ear to estimate the centre of the face when the features are visible.
    keypoints = points[clear]
    eyes = keypoints[:,1:3,0].mean(1)
    ear = np.where(keypoints[:,3,2] > keypoints[:,4,2], keypoints[:,3,0], keypoints[:,4,0])
    good_face = (keypoints[:,1:3,2].min(1) > .55) & (keypoints[:,3:5,2].max(1) > .55)
    target_x = np.where(good_face, .55*eyes+.45*ear, (box[:,0]+box[:,2])*.5)
    center = (head.min(1)+head.max(1))*.5
    yaw = np.median(np.arctan2(center[:,0],-center[:,2])-np.arctan2(target_x-K[:,0,2],K[:,0,0]))
    c,s = np.cos(yaw), np.sin(yaw)
    horizontal = np.array([[c,0,-s],[0,1,0],[s,0,c]])
    turned = head@horizontal
    crown = np.arctan2(turned[:,:,1],-turned[:,:,2]).max(1)
    pitch = np.median(crown-np.arctan2(K[:,1,2]-top,K[:,1,1]))
    # Preserve a small headroom reserve where the source actually contains a
    # complete head. Ignore isolated high poses and never guard a cropped face.
    clearance = crown-np.arctan2(K[:,1,2]-margin,K[:,1,1])
    pitch = max(pitch, np.quantile(clearance,.98))
    c,s = np.cos(pitch), np.sin(pitch)
    return horizontal @ np.array([[1,0,0],[0,c,-s],[0,s,c]])


def recover(rig, kind, rotations, roots, cameras, K, observed, face, width, height, fps, faces, *, background=False):
    if observed is None or not faces or len(roots) < fps:
        return None
    # A measured translation or a travelling subject needs its original solution.
    if np.ptp(cameras[:, :3, 3], axis=0).max() > .035 or rig.get('octap_folded_support_reference_samples',0) < .75*fps:
        return None
    box, kp = observed
    top, face_confidence = face
    points, joints = floor._contact_points(kind, rotations, roots, rig['octap_block_preset'])
    anchor = np.median(roots[face_confidence > .9, :2], axis=0) if np.any(face_confidence > .9) else np.median(roots[:, :2], axis=0)
    shift = np.zeros_like(roots)
    shift[:, :2] = anchor - roots[:, :2]
    gap = deck.clearance(points + shift[:, None], faces)
    if not np.isfinite(gap).all():
        return None
    shift[:, 2] = .002 - gap
    planted = roots + shift
    R = cameras[:, :3, :3]
    if background:
        head = previs_closeup.head_camera_points(rig, rotations, planted, cameras)
        return planted, R @ tripod_framing(head, K, observed, face, width, height, fps)
    posed = joints + shift[:, None]
    eye = cameras[:, :3, 3]
    # Shoulders remain visible as the crown exits, followed by hips and knees.
    # Fit their angular offset. The median resists isolated limb tracking errors.
    pairs = ((16,5),(17,6),(1,11),(2,12),(4,13),(5,14))
    residuals=[]
    for joint, landmark in pairs:
        local=np.einsum('ti,tij->tj',posed[:,joint]-eye,R)
        obs=kp[:,landmark]
        valid=(obs[:,2]>.38)&(obs[:,0]>0)&(obs[:,0]<width)&(obs[:,1]>0)&(obs[:,1]<height)&(local[:,2]<-.1)
        target=(obs[:,:2]-K[:,:2,2])/K[:,(0,1),(0,1)]
        delta=local[:,:2]/(-local[:,2:])*[1,-1]-target
        residuals.append(np.where(valid[:,None],delta,np.nan))
    with np.errstate(invalid='ignore'):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',RuntimeWarning)
            delta=np.nanmedian(residuals,axis=0)
    times=np.arange(len(roots))
    for axis in range(2):
        good=np.isfinite(delta[:,axis])
        if not good.any():return None
        delta[:,axis]=np.interp(times,times[good],delta[good,axis])
    # On a clear face, retain the measured crown and the recovered screen x.
    # protect_head works with the real mesh after it has been planted.
    adjusted=previs_closeup.protect_head(rig,rotations,planted,cameras,K,(top,np.ones(len(top))))
    head_view=np.einsum('ti,tij->tj',posed[:,15]-eye,R)
    old_view=np.einsum('ti,tij->tj',joints[:,15]-eye,R)
    face_delta=np.column_stack((head_view[:,0]/-head_view[:,2] - old_view[:,0]/-old_view[:,2],
                                np.einsum('ti,ti->t',adjusted-planted,R[:,:,1]) / np.maximum(.15,-head_view[:,2])))
    # A detector box touching the upper image edge measures the frame border.
    # Use the position of the eyes (including slightly off-screen points) as
    # the camera tilts past the face, then hand off to torso and knee landmarks.
    from . import base_bodies
    center=(np.array(rig['octap_previs_head_center'])-rig.data.bones['head'].head_local[:]) @ base_bodies.MODEL_TO_BODY
    mid=posed[:,15]+rotations[:,15]@center
    local=np.einsum('ti,tij->tj',mid-eye,R)
    depth=np.maximum(.1,-local[:,2])
    eyes=kp[:,1:3,:2].mean(1)
    near_ear=np.where((kp[:,3,2]>kp[:,4,2])[:,None],kp[:,3,:2],kp[:,4,:2])
    target=eyes.copy()
    target[:,0]=.55*eyes[:,0]+.45*near_ear[:,0]
    target[:,1]-=.14*rig['octap_previs_head_width']*K[:,1,1]/depth
    eye_delta=local[:,:2]/depth[:,None]*[1,-1]-(target-K[:,:2,2])/K[:,(0,1),(0,1)]
    eye_weight=np.clip((kp[:,1:3,2].min(1)-.40)/.20,0,1)
    delta=delta*(1-eye_weight[:,None])+eye_delta*eye_weight[:,None]
    crown_weight=face_confidence*np.clip((box[:,1]/height-.005)/.035,0,1)
    delta=delta*(1-crown_weight[:,None])+face_delta*crown_weight[:,None]
    delta=previs_closeup._smooth(delta,max(1,round(.10*fps)))
    # Moving the optical axis right/down shifts projected subjects left/up.
    # Keep a fixed tripod centre and preserve the original camera roll.
    forward=np.column_stack((delta[:,0],-delta[:,1],-np.ones(len(delta))))
    forward/=np.linalg.norm(forward,axis=1)[:,None]
    right=np.cross(forward,[0,1,0]);right/=np.linalg.norm(right,axis=1)[:,None]
    basis=np.stack((right,np.cross(right,forward),-forward),axis=2)
    return planted,R@basis
