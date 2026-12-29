"""Keep a single measured approach in frame as it grows from full body to close-up."""
import numpy as np


def _approach(obs, width, height, fps):
    n = len(obs)
    if not 0 < fps < np.inf or n < max(20, fps * 1.5):
        return
    k = n // 5
    span = obs[:, 5, 0] - obs[:, 6, 0]
    eyes = obs[:, 1:3, 1].mean(axis=1)
    good = ((obs[:, [0, 1, 2, 5, 6], 2].min(axis=1) > .55) &
            (eyes > .08 * height) & (eyes < .8 * height) & np.isfinite(span))
    feet = obs[:, 15:17, 2].max(axis=1) > .5
    if (good.mean() < .75 or good[-k:].mean() < .85 or feet[:k].mean() < .6
            or feet[-k:].mean() > .15):
        return
    widths = [np.median(np.abs(span[g])) for g in np.array_split(np.arange(n), 5)]
    if (widths[0] < .02 * width or widths[-1] < max(.13 * width, widths[0] * 2.3)
            or np.any(np.diff(widths) < -.15 * widths[0])):
        return
    return np.interp(np.arange(n), np.flatnonzero(good), eyes[good]), np.where(obs[:, 5:7, 2].min(axis=1) > .50, span, 0.)


def _track(rig, shot, actor, data):
    if (rig.get('octap_block_preset') != 'REFERENCE' or rig.get('octap_custom_character')
            or shot.get('contact_groups') or shot.get('verified_exit_framing')
            or shot.get('detail_view') or actor.get('seated_profile') or actor.get('schematic')):
        return
    roles = (shot.get('stage_roles') or {}).get('actors', [])
    if [str(r['actor']) for r in roles if r.get('role') != 'background'] != [str(actor['id'])]:
        return
    from . import previs_source_joints
    size = (data['width'], data['height'])
    obs = previs_source_joints.observations(shot, actor, size, data['fps'])
    return _approach(obs, *size, data['fps'])


def _heading(span, rotations, fps):
    # An instantaneous left/right label swap with no intervening profile can
    # turn an approaching actor around twice. Keep genuine profile turns.
    turns = np.flatnonzero(span[:-1] * span[1:] < 0)
    axis = rotations[:, 0, :2, 2]
    yaw = np.arctan2(axis[:, 1], axis[:, 0])
    change = np.zeros_like(yaw)
    arc = lambda v: np.arctan2(np.sin(v), np.cos(v))
    for i, j in zip(turns, turns[1:]):
        width = abs(span[i:j+2])
        if (j-i > .32*fps or width.min() < .55*width.max()
                or np.linalg.norm(axis[i:j+2], axis=1).min() < .6):
            continue
        margin = max(1, round(.06 * fps))
        left, right = max(0, i-margin), min(len(span)-1, j+1+margin)
        if (not np.all(span[left:i+1]*span[i] > 0)
                or not np.all(span[j+1:right+1]*span[i] > 0)):
            continue
        end = arc(yaw[right]-yaw[left])
        if abs(end) > .9:
            continue
        diff = arc(np.linspace(yaw[left], yaw[left]+end, right-left+1) - yaw[left:right+1])
        if np.max(abs(diff)) > 1.0:
            change[left+1:right] = diff[1:-1]
    # An inconsistent lead-in can occur before both feet are observed.
    k = max(3, int(.25*fps))
    width = abs(span[:k+3])
    if (width.min() > .8*width.max() and np.all(span[:k+3]*span[0] > 0)
            and np.linalg.norm(axis[:k+3],axis=1).min() > .65
            and abs(arc(yaw[k:k+3]-yaw[k])).max() < .25
            and abs(arc(yaw[k]-yaw[0])) > 1.6
            and abs(arc(np.diff(yaw[:k+1]))).max() > .50):
        change[:k] = arc(yaw[k]-yaw[:k])
    if not change.any():
        return rotations
    out = rotations.copy()
    use = np.flatnonzero(change)
    c, s = np.cos(change[use]), np.sin(change[use])
    rot = np.tile(np.eye(3), (len(use),1,1))
    rot[:,0,0], rot[:,0,1], rot[:,1,0], rot[:,1,1] = c,-s,s,c
    out[use] = rot[:,None] @ rotations[use]
    return out


def _accept(trace, indices, before, candidate, roots, points, rapid, project):
    """Test absolute poses after shape calibration, without filtering the inverse spike."""
    from . import previs_assembly_motion as motion, previs_step_guard

    prior = motion.jitter(before, roots, indices, rapid)[0]
    revised = motion.jitter(candidate, roots, indices, rapid)[0]
    if (not np.isfinite(revised).all() or revised[0] >= prior[0]
            or np.any(revised > prior + .1)):
        return False
    old = project(before, roots)
    check = trace._projection_guard(indices, points, old, project)
    if not check(candidate, roots):
        return False
    # Do not let unchanged samples hide a bad correction on a short interval.
    changed = np.any(np.abs(candidate-before) > 1.e-6, axis=(1, 2, 3))
    new = project(candidate, roots)
    windows = previs_step_guard.window_verdicts(
        indices[changed], points[changed], old[changed], new[changed], trace.size, trace.fps)
    return bool(windows) and all(row['state'] == 'allow' for row in windows)


def steady(rig, shot, actor, indices, rotations, data, trace, roots, rest, cameras, intrinsics):
    track = _track(rig, shot, actor, data)
    if track is None or not np.array_equal(indices, np.arange(len(track[0]))):
        return rotations
    revised = _heading(track[1], rotations, data['fps'])
    if revised is rotations:
        return rotations

    from . import base_bodies, previs_step_guard
    from .previs_deck_contact import _positions
    from .previs_pose_constraints import CHAINS

    key = trace._key(rig, shot)
    points = trace._observations(key, shot, actor)[:, [i for chain, _ in CHAINS for i in chain]]
    joints = [base_bodies.NAMES.index(name) for _, names in CHAINS for name in names]
    rapid = trace._rapid(key, shot, actor, indices)

    def project(matrices, positions):
        world = _positions(matrices, positions, rest)[:, joints]
        return previs_step_guard._project(world, cameras[indices], intrinsics[indices])

    if _accept(trace, indices, rotations, revised, roots, points, rapid, project):
        return revised
    return rotations


def _lift(eyes, y, depth, focal, height, fps):
    k = len(eyes)//5
    if (not np.isfinite([eyes,y,depth,focal]).all() or min(depth) <= 0 or min(focal) <= 0
            or np.median(depth[-k:]) > .55*np.median(depth[:k])
            or np.sum(y[-2*k:] < .08*height) < .2*fps):
        return
    gap = np.maximum(0., eyes-y)
    gain = np.clip((gap/height-.04)/.16,0.,1.)
    distance = gap*depth/focal * gain*gain*(3.-2.*gain)
    if distance.max() > 1.3:
        return
    radius = max(2, round(fps*.35))
    window = np.hanning(2*radius+1)
    return np.convolve(np.pad(distance,radius,'edge'),window/window.sum(),'valid')


def finish(scene, cast, data):
    from bpy_extras.object_utils import world_to_camera_view
    from mathutils import Vector
    from .previs_exit_framing import _move_camera
    frame, sub = scene.frame_current, scene.frame_subframe
    try:
        for cam, rig, shot, actor in cast:
            if (not cam or cam.data.type != 'PERSP' or cam.data.sensor_fit != 'HORIZONTAL'
                    or not rig.get('octap_previs_head_center')):
                continue
            track = _track(rig, shot, actor, data)
            if track is None:
                continue
            eyes = track[0]
            bone = rig.pose.bones['head']
            local = bone.bone.matrix_local.inverted() @ Vector(rig['octap_previs_head_center'])
            start = scene.frame_start + shot['first']
            original = np.zeros((len(eyes),3))
            up = np.zeros_like(original)
            y,depth,focal = np.zeros((3,len(eyes)))
            for i in range(len(eyes)):
                scene.frame_set(start+i)
                pos = world_to_camera_view(scene,cam,rig.matrix_world @ bone.matrix @ local)
                y[i],depth[i] = (1-pos.y)*data['height'],pos.z
                original[i] = cam.location
                up[i] = cam.matrix_world.to_quaternion() @ Vector((0.,1.,0.))
                focal[i] = cam.data.lens*data['width']/cam.data.sensor_width
            lift = _lift(eyes,y,depth,focal,data['height'],data['fps'])
            if lift is not None:
                _move_camera(cam,start,original,up*lift[:,None])
    finally:
        if scene.frame_current != frame or scene.frame_subframe != sub:
            scene.frame_set(frame,subframe=sub)
