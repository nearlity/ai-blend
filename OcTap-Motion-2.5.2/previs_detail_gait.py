"""World-space travel for the native FK reference mannequin.

Call on an unparented, reset shot copy. The caller owns the camera, props,
visibility, hands, body acting and rollback. The leg chains inherit the neutral
hips and motion_root; only the object's heading/translation and the selected
thigh and shin rotations are authored. No mesh or rig edits are performed.
"""
from math import atan2, cos, isfinite, pi, sin, sqrt

from mathutils import Quaternion, Vector

from .compat import action_curves


_SIDES = ('left', 'right')


def _channels(rig):
    anim = rig.animation_data
    if anim and anim.action:
        return {(fc.data_path, fc.array_index): fc for fc in
                action_curves(anim.action, anim.action_slot, require_slot=True)}
    return {}


def _validate(rig, first, last, origin, yaw):
    if (rig.type != 'ARMATURE' or rig.get('octap_previs_character_family') != 'BLOCK'
            or rig.get('octap_block_preset') != 'REFERENCE' or rig.get('octap_custom_character')):
        raise ValueError('Expected a native FK reference mannequin')
    if (first != int(first) or last != int(last) or first > last or len(origin) != 3
            or not all(isfinite(x) for x in (*origin, yaw))):
        raise ValueError('Invalid gait range or transform')
    if (rig.parent or rig.constraints or min(rig.scale) <= 0 or max(rig.scale) - min(rig.scale) > 1e-5
            or rig.delta_location.length > 1e-6 or abs(rig.delta_rotation_quaternion.angle) > 1e-6
            or any(abs(x) > 1e-6 for x in rig.delta_rotation_euler)
            or any(abs(x - 1) > 1e-6 for x in rig.delta_scale)):
        raise ValueError('Reset the reference object; positive uniform scale is supported')
    names = ('motion_root', 'hips') + tuple(side + part for side in _SIDES for part in ('_thigh', '_shin'))
    for name in names:
        pb = rig.pose.bones.get(name)
        if pb is None or pb.constraints or not pb.matrix_basis.is_identity:
            raise ValueError('Expected reset FK controls: ' + name)
    prefixes = tuple(rig.pose.bones[n].path_from_id() + '.' for n in names)
    if any(path in ('location', 'rotation_quaternion', 'rotation_euler', 'rotation_axis_angle')
           or path.startswith(prefixes) for path, _ in _channels(rig)):
        raise ValueError('Use a fresh shot action for root and lower-body channels')
    action = rig.animation_data and rig.animation_data.action
    if action and action.users - int(action.use_fake_user) > 1:
        raise ValueError('Use a separate shot action')
    return int(first), int(last)


class _Leg:
    """Measure the two edges of the skinned block, not the unweighted toe bone."""

    def __init__(self, rig, side):
        self.thigh = side + '_thigh'
        self.shin = side + '_shin'
        self.hip = rig.data.bones[self.thigh].head_local.copy()
        self.knee = rig.data.bones[self.shin].head_local.copy()
        self.length = (self.hip - self.knee).length
        meshes = [m for m in rig.children if m.type == 'MESH' and m.find_armature() == rig
                  and m.vertex_groups.get(self.shin)]
        if len(meshes) != 1:
            raise ValueError('Reference shin mesh is missing or ambiguous')
        obj = meshes[0]
        group = obj.vertex_groups[self.shin].index
        verts = [v.co for v in obj.data.vertices if any(
            g.group == group and g.weight > .999 for g in v.groups)]
        if not verts:
            raise ValueError('No rigid shin vertices')
        floor = min(v.z for v in verts)
        sole = [v for v in verts if v.z < floor + self.length * .09]
        if len(sole) != 4:
            raise ValueError('Expected the original reference sole')
        toe, heel = min(sole, key=lambda v: v.y), max(sole, key=lambda v: v.y)
        self.half = .5 * sqrt((toe.y - heel.y)**2 + (toe.z - heel.z)**2)
        self.flat = atan2(heel.z - toe.z, heel.y - toe.y)
        self.edges = [(self.knee.y - v.y, self.knee.z - v.z, sign * self.half, sign)
                      for sign, v in ((1, toe), (-1, heel))]
        self.width = max(v.x for v in sole) - min(v.x for v in sole)
        self.center = .5 * (max(v.x for v in sole) + min(v.x for v in sole)) - self.knee.x
        self.height = self.hip.z - (toe.z + heel.z) * .5
        self.side = 1 if self.hip.x > 0 else -1

    def tracked_step(self, d, h, lane):
        # Keep the knees apart, then angle the shins towards a narrow
        # footprint. Solve in a coronal frame aligned to the banked shin.
        roll = atan2(self.side * (.55 * self.width - lane), self.edges[0][1])
        edge = .5 * self.width if roll > 0 else -.5 * self.width
        # Pin the low corner, rather than a sole centre that would shift
        # sideways when the shin tilts.
        tx = self.side * lane - self.hip.x + cos(roll) * edge
        dx = cos(roll)*tx + sin(roll)*h - self.center - edge
        u, v = self.solve(d, cos(roll)*h - sin(roll)*tx, dx)
        return Quaternion((0, 1, 0), roll) @ u, v

    def solve(self, d, h, dx):
        # In the forward/up plane, intersect the thigh and knee-to-edge
        # circles. Always select the knee in front, including backward travel.
        candidates = []
        for x, z, pivot, sign in self.edges:
            reach = sqrt((pivot - d)**2 + h*h)
            chord = (self.length**2 - dx*dx - x*x - z*z + reach**2) / (2 * reach)
            offset_sq = self.length**2 - dx*dx - chord*chord
            if offset_sq < -1e-8:
                continue
            offset = sqrt(max(0., offset_sq))
            ky = d + ((pivot - d) * chord + h * offset) / reach
            kz = h + ((pivot - d) * offset - h * chord) / reach
            angle = atan2(pivot - ky, kz) - atan2(x, z)
            # The non-pivot edge must be at or above the contact plane.
            if sign * (angle - self.flat) > 1e-5:
                continue
            u = (self.knee - self.hip).rotation_difference(Vector((dx, d - ky, kz - h)))
            v = u.inverted() @ Quaternion((1, 0, 0), -angle)
            candidates.append((abs(angle - self.flat), u, v))
        if not candidates:
            raise ValueError('Unreachable reference step')
        _, upper, lower = min(candidates, key=lambda q: q[0])
        return upper, lower


def _spans(values, tolerance):
    """Least-squares cubic handles. Keep endpoints and bound error per frame."""
    def fit(i, j):
        n = j - i
        a, b = values[i], values[j]
        p, q = a + (b-a)/3, b - (b-a)/3
        if n == 2:
            p = q = (8 * values[i+1] - a - b) / 6
        if n >= 3:
            xx = xy = yy = xz = yz = 0.
            for k in range(i+1, j):
                t = (k-i)/n
                u = 1-t
                x, y = 3*u*u*t, 3*t*t*u
                z = values[k] - u**3*a - t**3*b
                xx += x*x
                xy += x*y
                yy += y*y
                xz += x*z
                yz += y*z
            det = xx*yy - xy*xy
            p, q = (yy*xz - xy*yz)/det, (xx*yz - xy*xz)/det
            for k in range(i+1, j):
                t = (k-i)/n
                u = 1-t
                if abs(values[k] - (a*u**3 + 3*p*u*u*t + 3*q*t*t*u + b*t**3)) > tolerance:
                    mid = (i+j)//2
                    yield from fit(i, mid)
                    yield from fit(mid, j)
                    return
        yield i, j, p, q
    if len(values) > 1:
        yield from fit(0, len(values)-1)


def _key_channel(fc, first, values, tolerance):
    spans = list(_spans(values, tolerance))
    points = fc.keyframe_points
    for _, j, _, _ in spans:
        points.insert(first+j, values[j], options={'FAST'})
    for k in points:
        k.interpolation = 'BEZIER'
        k.handle_left_type = k.handle_right_type = 'FREE'
    for k, (i, j, p, q) in enumerate(spans):
        points[k].handle_right = (first+i+(j-i)/3, p)
        points[k+1].handle_left = (first+j-(j-i)/3, q)
    fc.update()


def _apply(rig, first, yaw, positions, poses):
    rig.rotation_mode = 'XYZ'
    rig.rotation_euler = (0., 0., yaw)
    rig.location = positions[0]
    rig.keyframe_insert('location', frame=first, group='Travel')
    channels = {'location': positions}
    for name, samples in poses.items():
        pb = rig.pose.bones[name]
        pb.rotation_mode = 'QUATERNION'
        basis = pb.bone.matrix_local.to_quaternion()
        values = [basis.inverted() @ q @ basis for q in samples]
        for prev, cur in zip(values, values[1:]):
            if prev.dot(cur) < 0:
                cur.negate()
        pb.rotation_quaternion = values[0]
        pb.keyframe_insert('rotation_quaternion', frame=first, group=name)
        channels[pb.path_from_id('rotation_quaternion')] = values
    curves = _channels(rig)
    for path, rows in channels.items():
        tolerance = .000025 if path == 'location' else .000055
        for axis, values in enumerate(zip(*rows)):
            _key_channel(curves[path, axis], first, values, tolerance)


def fit_walk(rig, first, last, fps, *, speed, step_frames, lift, lead, phase, origin, yaw, direction=1,
             narrow=False, crossed=False):
    """Author alternating FK support, starting at origin.xy on floor origin.z.

    At phase zero lead leaves the floor, one step later the opposite leg
    leaves. Yaw zero faces -Y. Distances are metres. Returned values include
    the effective travel rate if the request exceeds the measured leg reach.
    """
    first, last = _validate(rig, first, last, origin, yaw)
    if (not all(isfinite(x) for x in (fps, speed, step_frames, lift, phase))
            or min(fps, speed) <= 0 or step_frames < 2 or lift < 0
            or lead not in _SIDES or direction not in (-1, 1)):
        raise ValueError('Invalid gait parameters')
    legs = [_Leg(rig, side) for side in _SIDES]
    scale = rig.scale.x
    height = min(leg.height for leg in legs)
    # Bound forward travel by measured hip height, not by a fixed human
    # scale. The double-support phase shortens as stride length grows.
    stride = min(speed * step_frames / (fps * scale), .81 * height)
    raise_by = min(lift / scale, .22 * height)
    # Only converge the planted feet when the image shows repeated crossing
    # and there is enough forward travel and clearance to pass safely.
    crossed = narrow and crossed and direction > 0 and .34 < stride / height < .70 and raise_by > .03 * height
    swing_time = .72 + .11 * (stride / height - .5)
    if crossed:
        # Budget enough samples for a continuous plant and release. With
        # fewer frames use more of the cycle for swing and less heel delay.
        delay = min(1., max(0., (step_frames - 17.) / 4.))
        swing_time += .11 * (1. - delay)
    centre = 1 - swing_time / 2
    upright = height * .995
    down = sqrt(upright**2 - (stride * centre)**2) - .008 * height
    if crossed:
        # Keep short, low steps wider. Reduce pelvis bob to allow toe-off
        # without locking the supporting knee in mid-swing.
        planted = .08 + max(0., .51 - stride / height) * 1.65 + max(0., .1 - raise_by / height) * .71
        down += .021 * height
        upright -= .016 * height
    # Motion is solved in rig space. Translation and floor clearance are in metres.
    positions = []
    poses = {name: [] for leg in legs for name in (leg.thigh, leg.shin)}
    for i in range(last-first+1):
        clock = phase + i / step_frames
        flight = sin(pi * min(1., (clock % 1) / swing_time))**2
        pelvis = down + (upright-down) * flight
        travel = direction * stride * scale * (i / step_frames)
        positions.append((origin[0] + travel*sin(yaw), origin[1] - travel*cos(yaw),
                          origin[2] + scale*(pelvis - legs[0].hip.z)))
        for side, leg in zip(_SIDES, legs):
            time = (clock - int(side != lead)) % 2
            t = min(1., time / swing_time)
            arc = sin(pi*t)**2
            # Quintic travel comes to rest with zero speed and acceleration.
            if crossed:
                # Rise before advancing the heel. Preserve both contact times.
                t -= .115 * delay * arc
            progress = t**3 * (10 + t * (-15 + 6*t))
            d = direction * stride * (time + centre - 2*progress)
            clearance = .0003 / scale + arc * raise_by
            # Narrow tracking inserts plant closer to the centre line.
            # Open the lane while the swinging shin passes its partner.
            if crossed:
                swing = arc * (1. - max(0., 1. - clearance / (.015 * height))**2)
                lane = leg.width * (planted + (1.12 - planted) * swing)
                upper, lower = leg.tracked_step(d, pelvis - clearance, lane)
            else:
                lane = leg.width * ((.523 + .07 * arc) if narrow else (.53 + .36 * arc))
                upper, lower = leg.solve(d, pelvis - clearance, leg.side * lane - leg.hip.x)
            poses[leg.thigh].append(upper)
            poses[leg.shin].append(lower)
    _apply(rig, first, yaw, positions, poses)
    return dict(speed=stride * scale * fps / step_frames, step_frames=step_frames,
                step_length=stride * scale, lift=raise_by * scale, direction=direction)


def pose_stance(rig, first, last, origin, yaw):
    """Keep both original support edges horizontal without altering the arms."""
    first, last = _validate(rig, first, last, origin, yaw)
    legs = [_Leg(rig, side) for side in _SIDES]
    scale = rig.scale.x
    poses = {}
    soles = []
    for leg in legs:
        x, z, _, _ = leg.edges[0]
        soles.append(leg.knee.z + x*sin(leg.flat) - z*cos(leg.flat))
        poses[leg.thigh] = [Quaternion()] * (last-first+1)
        poses[leg.shin] = [Quaternion((1, 0, 0), -leg.flat)] * (last-first+1)
    point = (origin[0], origin[1], origin[2] + .0003 - scale*min(soles))
    _apply(rig, first, yaw, [point] * (last-first+1), poses)
    return dict(speed=0., step_length=0., lift=0.)

