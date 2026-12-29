"""Measured single-person transitions into or out of a stationary seat.

The detector reports a time interval. A separate opt-in calibration handles
independently measured outdoor views. All returned times are inclusive
zero-based shot frames in the same clock as indices.
"""
import re
from zipfile import BadZipFile

import numpy as np


_SEAT = re.compile(r'\b(?:chairs?|armchairs?|couch(?:es)?|sofas?|benches|bench|stools?|recliners?|settees?)\b', re.I)
_LOAD = re.compile(r'\b(?:jump\w*|squat\w*|deadlift\w*|weightlift\w*|barbells?|dumbbells?|weights?|'
                   r'cartons?|box(?:es)?|crates?|lunges?|kneel\w*)\b', re.I)


def source_points(track, indices):
    """Map raw full-frame measurements to output frames without propagating poses."""
    if not track or track.get('pose_source') != 'vitpose_h_full_frame':
        return
    try:
        with np.load(track['pose_observations'], allow_pickle=False) as data:
            pose = np.asarray(data['keypoints'], float)
            ticks = data['decoded_source_frames']
            measured = data['measured_joints'].astype(bool)
            raw = data['observation_kind'] == 1
    except (OSError, ValueError, TypeError, AttributeError, KeyError, EOFError, BadZipFile):
        return
    ix = np.asarray(indices)
    if (pose.ndim != 3 or pose.shape[1:] != (17, 3) or measured.shape != pose.shape[:2]
            or raw.shape != (len(pose),) or ticks.shape != raw.shape or not np.issubdtype(ticks.dtype, np.integer)
            or not raw.any() or ix.ndim != 1 or not len(ix) or np.any(np.diff(ix) <= 0)):
        return
    pose[~measured | ~np.isfinite(pose).all(axis=2)] = 0.
    # Multiple tracking exposures can correspond to one decoded frame. Keep
    # one coherent measured skeleton with the strongest trunk/leg evidence.
    result = np.zeros((len(ix), 17, 3))
    quality = pose[:, [0, 5, 6, 11, 12, 15, 16], 2].sum(axis=1)
    slots = np.searchsorted(ix, ticks)
    best = np.zeros(len(ix))
    for i in np.flatnonzero(raw & (slots < len(ix))):
        k = slots[i]
        if ix[k] == ticks[i] and quality[i] > best[k]:
            result[k] = pose[i]
            best[k] = quality[i]
    if best.any():
        return result


def _seat_evidence(layout, semantic):
    if (layout.get('camera') != 'static' or layout.get('framing') in ('detail', 'closeup')
            or len(semantic.get('subjects') or []) > 1):
        return
    # Reject a conflicting scene even if there's a bench in the background.
    actions = str(semantic.get('subjects') or []) + ' ' + str(semantic.get('held_items') or [])
    entities = [e for e in semantic.get('entities') or [] if isinstance(e, dict)]
    if _LOAD.search(actions) or any(_LOAD.search(str(e.get('description', '')))
                                    for e in entities if e.get('role') in ('principal','prop')):
        return
    for row in semantic.get('background_motion') or []:
        xy = row.get('shift_xy') or [0., 0.]
        if (np.linalg.norm(xy) > .045 or abs(row.get('scale', 1.)-1.) > .04
                or abs(row.get('roll_degrees', 0.)) > 2.):
            return
    if _SEAT.search(str(layout.get('landmarks') or [])):
        return 'landmark'
    # An outdoor chair may be described only in the actor's interaction.
    # Require corroboration in a separate scene field, even if the caption
    # calls the posture seated.
    if (_SEAT.search(str(semantic.get('subjects') or []))
            and any(_SEAT.search(str(e.get('description', ''))) for e in entities)):
        return 'subject_and_entity'


def _angle(a, b):
    length = np.linalg.norm(a, axis=2)*np.linalg.norm(b, axis=2)
    if (length < 1e-8).any():
        return
    return np.degrees(np.arccos(np.clip((a*b).sum(axis=2)/length, -1., 1.)))


def _image_path(kp, fps):
    # Require direct measurements throughout, including the two endpoints.
    # Interpolate only short gaps (e.g. a 30 Hz detector for 60 Hz footage).
    observed = np.isfinite(kp).all(axis=2) & (kp[:, :, 2] >= .48)
    track = []
    ix = np.arange(len(kp))
    for ids in ([0], [5, 6], [11, 12], [15, 16]):
        good = np.flatnonzero(observed[:, ids].all(axis=1))
        if (len(good) < .35*len(kp) or good[0] > .12*fps or ix[-1]-good[-1] > .12*fps
                or np.diff(good).max(initial=0) > max(3, .20*fps)):
            return
        y = kp[good][:, ids, 1]
        values = y.max(axis=1) if ids[0] == 15 else y.mean(axis=1)
        track.append(np.interp(ix, good, values))
    return np.column_stack(track)


def _smooth(values, fps):
    half = max(1, round(fps*.075))
    padded = np.pad(values, ((half,half),(0,0)), mode='edge')
    windows = np.lib.stride_tricks.sliding_window_view(padded, 2*half+1, axis=0)
    return np.median(windows, axis=2)


def detect(joints, indices, fps, layout, kp2d, *, semantic=None):
    """Detect one sit/rise in Z-up SMPL joints with same-clock COCO17 points."""
    if not isinstance(layout, dict) or kp2d is None or not np.isfinite(fps) or fps <= 0:
        return
    seat = _seat_evidence(layout, semantic or {})
    if not seat:
        return
    xyz = np.asarray(joints, float)
    ix = np.asarray(indices)
    points = np.asarray(kp2d, float)
    if (ix.ndim != 1 or len(ix) < max(16, 1.35*fps) or np.any(np.diff(ix) != 1)
            or xyz.ndim != 3 or xyz.shape[0] != len(ix) or xyz.shape[1] < 18 or xyz.shape[2] != 3
            or points.shape != (len(ix), 17, 3) or not np.isfinite(xyz).all()):
        return
    image = _image_path(points, fps)
    if image is None:
        return

    hip, knee, ankle, shoulder = [xyz[:, ids] for ids in ([1,2], [4,5], [7,8], [16,17])]
    thigh, shin = knee-hip, ankle-knee
    flex = _angle(thigh, shin)
    bend = _angle(thigh, hip-shoulder)
    if flex is None or bend is None:
        return
    length = np.linalg.norm(thigh, axis=2)+np.linalg.norm(shin, axis=2)
    extension = ((hip-ankle)[:, :, 2]/length).mean(axis=1)
    metrics = _smooth(np.column_stack((flex.min(axis=1), flex.mean(axis=1), bend.mean(axis=1),
                                       extension, image)), fps)
    # Process both directions in standing-to-seated order. Require sustained
    # endpoint phases, bilateral knee flexion and actual loss of hip height
    # over the feet. Absolute root height is unreliable in monocular solves.
    hold = max(4, round(.45*fps))
    rising = np.median(metrics[:hold,1]) > np.median(metrics[-hold:,1])
    if rising:
        ix,metrics = ix[::-1],metrics[::-1]
    stand, seated = np.median(metrics[:hold], axis=0), np.median(metrics[-hold:], axis=0)
    if (stand[1] > 30 or stand[2] > 40 or stand[3] < .81
            or seated[0] < 53 or not 63 <= seated[1] <= 128 or seated[2] < 55
            or stand[3]-seated[3] < .13 or not .28 <= seated[3] <= .82
            or np.mean(metrics[:hold,1] < 36) < .85 or np.mean(metrics[-hold:,0] > 50) < .85):
        return

    height = stand[7]-stand[5]
    if height <= 1. or stand[4] >= stand[5] or stand[5] >= stand[6]:
        return
    # The face, shoulders and pelvis must travel in the same direction while
    # the lower ankle stays near the floor. Includes an airborne-phase veto.
    face, shoulders, hips, feet = (seated[4:]-stand[4:])/height
    if (not .16 <= face <= .82 or not .15 <= shoulders <= .65 or not .075 <= hips <= .45
            or abs(feet) > .10 or np.max(abs(metrics[:,7]-stand[7])) > .16*height):
        return
    # A weight at shoulder height, or both arms stretched out for balance
    # during a squat, contradicts the supported pose in this narrow solver.
    wrists = points[:,9:11]
    raised = (np.isfinite(wrists).all(axis=2) & (wrists[:,:,2] > .55)
              & (wrists[:,:,1] < points[:,5:7,1]+.10*height)).all(axis=1)
    if raised.sum() >= max(4,.35*fps):
        return
    relative = (metrics[:,1:7]-stand[1:7])/(seated[1:7]-stand[1:7])
    progress = np.clip(np.median(relative, axis=1), 0., 1.)
    if np.max(np.maximum.accumulate(progress)-progress) > .30:
        return
    # A deep forward bow precedes many sit-downs. Require pelvis descent
    # and leg compression together before assigning seat support.
    settling = .5*(relative[:,2]+relative[:,5])
    settled = (progress >= .79) & (settling >= .87) & (metrics[:,0] >= 50)
    runs = np.lib.stride_tricks.sliding_window_view(settled, hold)
    stable = np.flatnonzero(runs.mean(axis=1) >= .85)
    onset = np.flatnonzero(progress >= .14)
    if not len(stable) or not len(onset):
        return
    contact = int(stable[0]+np.argmax(runs[stable[0]]))
    begin = int(onset[0])
    if (not .22*fps <= contact-begin <= 3.5*fps or begin < .24*fps
            or np.mean(progress[contact:] >= .68) < .90):
        return
    bounds = sorted([int(ix[contact]), int(ix[-1])])
    return dict(first=bounds[0], last=bounds[1], kind='SEATED',
                transition='rise' if rising else 'sit',
                transition_range=sorted([int(ix[begin]),int(ix[contact])]),
                seat_evidence=seat, knee_flexion_deg=round(float(seated[1]),1),
                hip_flexion_deg=round(float(seated[2]),1),
                shoulder_travel_ratio=round(float(shoulders),3))


def _sample_ground(path, depth, count, cancel):
    """Decode only depth witnesses, on the same upright clock as composition."""
    import cv2
    frames = np.asarray(depth['indices'])
    if (frames.ndim!=1 or len(frames)!=len(depth['depth']) or len(frames)<6
            or not np.issubdtype(frames.dtype,np.integer) or np.any(np.diff(frames)<=0)
            or frames[0]<0 or frames[-1]>=count):
        return
    # Limit processing on longer shots, retaining both endpoints.
    slots = np.unique(np.linspace(0,len(frames)-1,min(12,len(frames))).round().astype(int))
    cap = cv2.VideoCapture(str(path),cv2.CAP_FFMPEG,
                           [cv2.CAP_PROP_HW_ACCELERATION,cv2.VIDEO_ACCELERATION_NONE])
    try:
        if not cap.isOpened() or round(cap.get(cv2.CAP_PROP_FRAME_COUNT))!=count:
            return
        cursor = 0
        for slot in slots:
            index = int(frames[slot])
            while cursor<index:
                if cursor%24==0:
                    cancel()
                if not cap.grab():
                    return
                cursor+=1
            cancel()
            ok,image = cap.read()
            if not ok:
                return
            cursor+=1
            yield index,image,depth['depth'][slot]
    finally:
        cap.release()


def seat_view(video, depth, cameras, intrinsics, rotations, roots, blocks, joints, indices,
              points, event, layout, orientation, size, detector_size, cancel, *, output=None):
    """Supplement an unresolved outdoor seat view without changing an existing gravity solve."""
    from pathlib import Path
    if (not isinstance(layout,dict) or layout.get('camera')!='static'
            or layout.get('setting')!='outdoor' or layout.get('space')!='open_ground'
            or layout.get('ceiling')!='open' or not isinstance(orientation,dict)
            or orientation.get('state')!='fallback_first_frame_camera'
            or orientation.get('reason')!='no_visible_planted_standing_actor'
            or 'rotation_to_world_up' in orientation or not event or output is None
            or not np.array_equal(indices,np.arange(len(cameras))) or min(detector_size)<2):
        return
    if __package__:
        from . import previs_seat_view as view
    else:
        import previs_seat_view as view
    scale = np.asarray(size,float)/np.asarray(detector_size,float)
    if abs(scale[0]-scale[1])*min(detector_size)>2*max(scale):
        return
    source = np.array(points,float,copy=True)
    if source.shape!=(len(cameras),17,3):
        return
    source[:,:,:2]*=scale
    here = Path(__file__).parent
    try:
        import cv2
    except ImportError:
        return
    try:
        with np.load(here/'base-bodies.npz',allow_pickle=False) as body:
            height = np.ptp(body['vertices'][0,:,2])
        with np.load(here/'previs-reference.npz',allow_pickle=False) as model:
            paired = model['joints'][[16,17,1,2,4,5,7,8],2].reshape(-1,2)
            heights = (paired.mean(axis=1)-model['vertices'][:,2].min())*height
        fit = view.estimate(cameras,intrinsics,size,source,event,
                            _sample_ground(video,depth,len(cameras),cancel),heights)
    except (OSError,ValueError,TypeError,AttributeError,IndexError,KeyError,cv2.error,
            BadZipFile,EOFError,np.linalg.LinAlgError):
        return
    if fit is None:
        return
    R = fit['rotation']
    world,placed = view.rotate_actor(rotations,roots,fit)
    soles = (joints@R.T)[:,[7,8,10,11],2].min(axis=1)-.045
    floor = float(np.median(soles[fit['keep']]))
    if not np.isfinite(floor) or abs(floor+fit['eye'])>.23:
        return
    report = dict(state='adopted',method='stationary_feet_and_floor_vanishing_lines',
                  source_state=orientation['state'],source_reason=orientation['reason'],
                  rotation_to_world_up=R.tolist(),world_up_before=R[2].tolist(),
                  direction_tilt_deg=fit['angle'],seat_floor=floor,range=[0,len(cameras)],
                  actor_count=1,witnesses=[dict(index=int(i),pitch=a,depth_pitch=b,lines=n)
                                           for i,(a,b,n) in fit['evidence'].items()])
    # Keep observations in the job, separate from the Blender scene and from source data.
    save = Path(output)/'seat-view.npz'
    try:
        np.savez_compressed(save,observed=fit['observed'],keep=fit['keep'],standing=fit['standing'],
                            intrinsics=intrinsics)
    except OSError:
        return
    detail = dict(method=report['method'],eye=fit['eye'],ankle_p90_m=fit['spread'])
    return fit['camera'],world,placed,R@blocks,report,detail
