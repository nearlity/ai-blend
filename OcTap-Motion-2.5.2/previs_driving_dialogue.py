"""Observed motion in a fixed driving two-shot. All time indices are local to the cut."""
import json
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from .previs_vehicle_contact import _smooth


def window_samples(shot, actor, pose, driver, size, fps, side):
    """Recover distinct face and shoulder samples inside the driver's much larger box.

    Use only original detector exposures with an independently observed box and
    a clear distance from the driver's face. Do not infer palms behind the sill.
    """
    from .people_contact_groups import _track_arrays, source_clock

    ids = actor.get('source_person_ids', ())
    if len(ids) != 1 or not shot.get('camera'):
        return pose
    try:
        manifest = json.loads((Path(shot['camera']).parent.parent/'people.json').read_text('utf8'))
        tracks = [t for t in manifest['tracks'] if str(t['id']) == str(ids[0])]
        if len(tracks) != 1 or not tracks[0].get('pose_observations'):
            return pose
        n = int(manifest['frames'])
        wh = np.array([manifest['width'], manifest['height']], float)
        scale = np.asarray(size) / np.maximum(1., wh)
        if min(wh) < 2 or abs(scale[0]-scale[1])*min(wh) > 2*max(scale):
            return pose
        with np.load(tracks[0]['pose_observations'], allow_pickle=False) as z:
            raw = z['keypoints']
            measured = z['measured_joints']
            frames = z['decoded_source_frames']
            kind = z['kind_names'][z['observation_kind']]
        if (raw.shape != (n,17,3) or measured.shape != (n,17) or kind.shape != (n,)
                or frames.shape != (n,) or not np.array_equal(frames, manifest['decoded_source_frames'])):
            return pose
        boxes, seen = _track_arrays(tracks[0], n)
        ticks = source_clock(manifest, len(pose), fps)
    except (OSError, ValueError, KeyError, IndexError, TypeError, BadZipFile, EOFError):
        return pose
    rows = np.flatnonzero(ticks >= 0)
    t = ticks[rows]
    xy = raw[t,:,:2]
    inside = ((xy >= boxes[t,None,:2]) & (xy <= boxes[t,None,2:])).all(2)
    valid = measured[t].astype(bool) & np.isfinite(raw[t]).all(2) & inside
    sample = raw[t].astype(float)
    sample[:,:,:2] *= scale
    sample[:,:,2] = np.where(valid, sample[:,:,2], 0.)
    near = 3+side
    sign = 1 if side else -1
    ear = driver[rows,near]
    gap = sign*(sample[:,near,0]-ear[:,0])
    height = sample[:,5:7,1].mean(1)-sample[:,0,1]
    good = (seen[t] & (kind[t]=='measured') & (ear[:,2]>.6) & (gap>.07*size[0])
            & (sample[:,[0,1,2,near],2].min(1)>.6) & (sample[:,5:7,2].min(1)>.5)
            & (height>.07*size[1]) & (height<.35*size[1]))
    # The independent source must agree with the uncontested part of the track.
    common = good & (pose[rows,0,2]>.6)
    distance = np.linalg.norm(sample[:,0,:2]-pose[rows,0,:2], axis=1)
    if common.sum() < max(4, .3*fps) or np.median(distance[common]) > .02*size[1]:
        return pose
    take = good & (pose[rows,0,2]<.5)
    out = pose.copy()
    out[rows[take],:9] = sample[take,:9]
    return out


def window_turn(pose, fps, side):
    """Normalize widening eyes by head scale. A second ear confirms the turn."""
    near, far = pose[:,3+side], pose[:,4-side]
    nose = pose[:,0]
    width = (1 if side else -1)*(nose[:,0]-near[:,0])
    eyes = np.linalg.norm(pose[:,1,:2]-pose[:,2,:2], axis=1)
    good = ((pose[:,[0,1,2,3+side],2].min(1)>.55) & (width>3.)
            & (eyes>.05*width) & (eyes<1.2*width))
    profile = good & (far[:,2]<.5)
    turned = good & (far[:,2]>.60)
    if min(profile.sum(), turned.sum()) < max(3, .25*fps):
        return None
    ratio = eyes/np.maximum(1.,width)
    low, high = np.median(ratio[profile]), np.median(ratio[turned])
    if high-low < .12:
        return None
    # A face is already near frontal before the far ear clears the hair.
    x = np.clip(((ratio[good]-low)/(high-low)-.10)/.78, 0., 1.)
    x = x*x*(3.-2.*x)
    ticks = np.arange(len(pose))
    turn = np.interp(ticks, ticks[good], x)
    # Never extend a momentary greeting across an unobserved interval.
    turn[np.convolve(good.astype(float),np.ones(min(len(pose),2*round(.28*fps)+1)),'same')==0] = 0.
    return _smooth(turn, round(.14*fps))


def drop_center(pose, release, fps):
    """Locate the descent while a wrist is still visible, before it disappears."""
    ticks = np.arange(len(pose))
    shoulder = pose[:,5:7]
    level = shoulder[:,:,1].mean(1)
    base = (ticks>=release-.6*fps) & (ticks<release-.25*fps)
    recent = (ticks>=release-.25*fps) & (ticks<=release)
    candidates = []
    for s in (0,1):
        wrist = pose[:,9+s]
        dy = wrist[:,1]-level
        known = (wrist[:,2]>.5) & (shoulder[:,:,2].min(1)>.5)
        if (known & base).sum() < max(3,.15*fps):
            continue
        folded = np.median(dy[known & base])
        if folded <= 0:
            continue
        falling = ticks[recent & known & (dy>1.06*folded)]
        if len(falling)>=2 and np.max(dy[falling])>1.12*folded:
            candidates.append(int(falling[0]))
    return min(candidates, default=release)


def arm_swing(pose, release, fps, side):
    """Preserve the visible shoulder-elbow swing after the wrists leave frame."""
    shoulder, elbow = pose[:,5+side], pose[:,7+side]
    dx,dy = (elbow[:,:2]-shoulder[:,:2]).T
    ticks = np.arange(len(pose))
    good = ((ticks>release+.20*fps) & (np.minimum(shoulder[:,2],elbow[:,2])>.5)
            & (dy>3.) & (abs(dx)<.55*dy))
    if good.sum()<max(4,.5*fps):
        return np.zeros(len(pose))
    slope = dx[good]/dy[good]
    swing = np.clip(slope-np.median(slope),-.20,.20)
    return _smooth(np.interp(ticks, ticks[good], swing), round(.11*fps))


def driver_lean(pose, yaw, side, width, fps):
    """Use observed ear advance relative to the shoulder at comparable head yaw."""
    zeros = np.zeros(len(pose))
    if yaw is None:
        return zeros
    ear, shoulder = pose[:,3+side], pose[:,5+side]
    good = (ear[:,2]>.65) & (shoulder[:,2]>.5) & (abs(yaw)>np.deg2rad(48.))
    if good.sum()<max(6,.6*fps):
        return zeros
    sign = 1 if side else -1
    extension = sign*(ear[:,0]-shoulder[:,0])
    height = np.median((shoulder[:,1]-ear[:,1])[good])
    advance = extension-np.median(extension[good])
    if height<.06*width or (good & (advance>.02*width)).sum()<.22*fps:
        return zeros
    tilt = np.clip(np.arctan2(advance-.006*width, height), 0., np.deg2rad(9.))
    return _smooth(np.where(good, tilt, 0.), round(.18*fps))


def face_partner(scene, rig, partner, frames, amount, sign):
    """Split a bounded look at the other actor between neck and head after seating."""
    from mathutils import Matrix
    from .previs_detail_back import _rotation
    from .previs_prop_posture import _curves, _record
    from .previs_stage_scene import _head
    from .previs_vehicle_contact import _horizontal

    neck, head = (rig.pose.bones[key] for key in ('neck','head'))
    if any(len(_curves(rig,b)) != 4 for b in (neck,head)):
        return
    values = [[],[]]
    for f,weight in zip(frames,amount):
        scene.frame_set(f)
        chest = neck.parent
        front = -np.asarray(rig.matrix_world@chest.matrix@chest.bone.matrix_local.inverted())[:3,1]
        to_peer = np.asarray(_head(partner)-_head(rig))
        level = _horizontal(front)
        bearing = level.T@to_peer
        yaw = sign*np.rad2deg(np.arctan2(bearing[0], -bearing[1]))
        if (weight<.001 or not 5.<yaw<125. or np.linalg.norm(to_peer[:2])<.2
                or rig.hide_render or partner.hide_render):
            for output, bone in zip(values,(neck,head)):
                output.append(bone.rotation_quaternion.copy())
            continue
        pitch = -np.rad2deg(np.arctan2(to_peer[2], np.linalg.norm(to_peer[:2])))
        aim = level@_rotation(2,sign*min(77.,yaw))@_rotation(0,np.clip(pitch,-18.,22.))
        target = rig.matrix_world.to_quaternion().inverted()@Matrix(aim).to_quaternion()
        parent = chest.matrix
        for output,bone,share in zip(values,(neck,head),(.38,1.)):
            current = (bone.matrix@bone.bone.matrix_local.inverted()).to_quaternion()
            pose = current.slerp(target,float(share*weight)).to_matrix().to_4x4()@bone.bone.matrix_local
            pose.translation = bone.matrix.translation
            local = bone.bone.convert_local_to_pose(pose,bone.bone.matrix_local,invert=True,
                    parent_matrix=parent,parent_matrix_local=bone.parent.bone.matrix_local)
            output.append(local.to_quaternion())
            parent = pose
    for bone,sequence in zip((neck,head),values):
        _record(rig,bone,frames,sequence)
