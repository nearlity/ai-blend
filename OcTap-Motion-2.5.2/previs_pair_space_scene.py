"""Contact in profile, solved on two original FK skeletons, in metres."""
import math
import numpy as np

from . import previs_acro_support as support


def _yaw(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array(((c, -s, 0.), (s, c, 0.), (0., 0., 1.)))


def _lean(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array(((c, 0., s), (0., 1., 0.), (-s, 0., c)))


def _sphere(body):
    vertices = body.skin['head']
    middle = (vertices.min(0)+vertices.max(0))*.5
    return middle, np.linalg.norm(vertices-middle, axis=1).max()


def _stance(body, sign, bend, pitch, floor):
    centre, radius = _sphere(body)
    upright = _yaw(sign*math.pi*.5)
    torso = _lean(sign*bend)@upright
    head = _lean(sign*(bend+pitch))@_yaw(sign*1.12)
    height = body.pivot[2] - min(body.skin[s+'shin'][:, 2].min() for s in ('left_', 'right_'))
    root = np.array([0., 0., floor+height+.001])
    body.place(root, torso)
    body.parts['head'] = head
    face = body.point('head')+head@(centre-body.rest['head'])
    for side in ('left_', 'right_'):
        for part in ('thigh', 'shin', 'upper_arm', 'forearm'):
            fan = -.075 if side == 'left_' else .090
            body.parts[side+part] = upright@_lean(fan) if part.endswith('arm') else upright
    return face, radius


def _box(vertices):
    centre = vertices.mean(0)
    residual = vertices-centre
    _, axes = np.linalg.eigh(residual.T@residual)
    radius = abs(residual@axes).max(0)
    return centre, axes, radius


def _outer_gap(vertices, axes, torso, basis):
    # Separating axes from the torso, forearm and every edge pair.
    transverse = np.cross(axes.T[:, None], basis.T[None, :]).reshape(-1, 3)
    lengths = np.linalg.norm(transverse, axis=1)
    transverse = transverse[lengths > 1.e-5]/lengths[lengths > 1.e-5, None]
    normals = np.vstack((axes.T, basis.T, transverse)).T
    a, b = vertices@normals, torso@normals
    return max((a.min(0)-b.max(0)).max(), (b.min(0)-a.max(0)).max())


def _reach(body, partner, sign, centre, radius, sweep):
    # Ring the cheek with the actual square end of the forearm. Keep the
    # elbow outside both shoulders while the contact migrates behind the ear.
    side = 'left_' if sign > 0 else 'right_'
    shoulder = body.point(side+'upper_arm')
    bend = shoulder+np.array([-sign*.28, -.66, -.13])
    forearm = side+'forearm'
    goal = centre+radius*np.array([sign*(-.035+.94*sweep), 0., -.203-.18*sweep])
    _, axes, half = _box(body.skin[forearm])
    shoulder_part = ('right_' if sign > 0 else 'left_') + 'upper_arm'
    anchor = partner.parts[shoulder_part]
    arm = (partner.skin[shoulder_part]-partner.rest[shoulder_part])@anchor.T+partner.point(shoulder_part)
    arm_axes = anchor@_box(partner.skin[shoulder_part])[1]
    near, far = .65, 2.2
    for _ in range(10):
        distance = (near+far)*.5
        goal[1] = centre[1]-radius*distance
        endpoint = body.limb(side, False, goal, bend)
        direction = (centre-body.shapes[forearm].mean(0))@body.parts[forearm]@axes
        nearest = np.maximum(abs(direction)-half, 0.)
        gap = _outer_gap(body.shapes[forearm], body.parts[forearm]@axes, partner.shapes['torso'], partner.basis)
        clearance = _outer_gap(body.shapes[forearm], body.parts[forearm]@axes, arm, arm_axes)
        if np.linalg.norm(nearest) < radius+.002 or min(gap, clearance) < .002:
            near = distance
        else:
            far = distance
    return (np.linalg.norm(endpoint-goal) < .003 and min(gap, clearance) > 0.
            and np.linalg.norm(nearest) > radius)


def _solve(bodies, plan, floor, plane):
    sign = plan['sign']
    tracks = [[], []]
    framing = []
    for x, y, span, pitch, elevation, depth, sweep in plan['samples']:
        slots = []
        for body, side in zip(bodies, (sign, -sign)):
            orientation = side*sign
            bend = .13 + .80*max(-orientation*elevation, 0.)
            slots.append(_stance(body, side, bend, orientation*pitch*.53, floor))
        (a, r), (b, s) = slots
        distance = r+s+.0008
        dy, dz = distance*min(.64, .025+depth*2.40), a[2]-b[2]
        dx = sign*math.sqrt(distance**2-dy**2-dz**2)
        # Each pair has one contact plane. Do not interpret a shrinking
        # detection of the hidden partner as movement away from the camera.
        mid = np.array([0., plane, .5*(a[2]+b[2])])
        extent = np.array([dx, dy, -dz])*.5
        bodies[0].move(mid-extent-a)
        bodies[1].move(mid+extent-b)
        if plan['hold'] and not _reach(bodies[1], bodies[0], sign, mid-extent, r, sweep):
            return
        for track, body in zip(tracks, bodies):
            track.append(body.result())
        framing.append((mid, x, y, span/(r+s)))
    return tracks, framing


def _camera(cam, framing, frames, w, h):
    from mathutils import Quaternion
    from .previs_tabletop_scene import _linear
    cam.animation_data_clear()
    cam.data.animation_data_clear()
    cam.data.type = 'PERSP'
    cam.data.sensor_fit = 'HORIZONTAL'
    cam.data.shift_x = cam.data.shift_y = 0.
    cam.data.clip_start = .015
    cam.delta_location = (0., 0., 0.)
    cam.rotation_mode = 'QUATERNION'
    cam.delta_rotation_quaternion = Quaternion()
    cam.rotation_quaternion = Quaternion((1., 0., 0.), math.pi*.5)
    focal = w*cam.data.lens/cam.data.sensor_width
    for frame, (centre, x, y, scale) in zip(frames, framing):
        cam.location = centre + np.array([w*.5-x, -focal, y-h*.5])/scale
        cam.keyframe_insert('location', frame=frame)
    _linear(cam)


def install(scene, shot, actors, cam, w, h, fps):
    from . import previs_stage_scene as stage
    from .previs_prop_posture import _curves
    plan = shot['pair_space']
    frames = range(shot['first']+1, shot['end']+1)
    by_segment = {row['segment']: rig for rig, row in actors}
    rigs = [by_segment.get(k) for k in plan['segments']]
    if len(frames) != len(plan['samples']) or not all(rigs) or rigs[0] == rigs[1]:
        return
    scene.frame_set(frames[0])
    _, floor = stage._ground(scene, str(shot['id']))
    pairs = [support._geometry(rig) for rig in rigs]
    if floor is None or not all(pairs):
        return
    # Preserve the initial occupied depth, including variations in staging.
    plane = np.mean([(rig.matrix_world@rig.pose.bones['head'].head).y for rig in rigs])
    solution = _solve([p[0] for p in pairs], plan, floor, plane)
    if not solution:
        return
    poses, framing = solution
    if any(len(_curves(rig, rig.pose.bones[name])) != 4
           for rig, track in zip(rigs, poses) for name in track[0][1]):
        return
    for frame in frames:
        scene.frame_set(frame)
        if any(rig.hide_render or not np.allclose(np.array(rig.matrix_world)[:3, :3], np.eye(3), atol=.001)
               for rig in rigs):
            scene.frame_set(frames[0])
            return
    for rig, track in zip(rigs, poses):
        if not support._bind(scene, rig, track, frames, group='双人近景'):
            raise RuntimeError('双人近景角色绑定状态发生变化')
    _camera(cam, framing, frames, w, h)
    scene.frame_set(frames[0])
    return dict(changed=True, actor=plan['actor'], partner=plan['partner'], hold=plan['hold'])
