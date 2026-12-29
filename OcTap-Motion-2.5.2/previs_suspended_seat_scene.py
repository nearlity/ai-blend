"""Assemble an isolated stock-FK swing shot with a continuously moving camera."""
import math

import numpy as np

from mathutils import Quaternion, Vector

from . import previs_stage_scene as stage
from .compat import solid_material
from .previs_tabletop_scene import _linear, _tips

# Dimensions in metres relative to the original REFERENCE rig's rest pose.
_SEAT = .7951
_GUARD = 1.072
_FRONT = -.412
_SOCKET = -.133
_LIP = -.302
_BACK = .138
_SIDE = .386
_LENGTH = 2.42
_SPACING = 2.46


def _chain(obj):
    """Alternating interlocked links in one local mesh, pivot at top socket."""
    verts, faces = [], []
    count, segments, sides = 42, 12, 6
    step = _LENGTH/count
    for i in range(count):
        turn = math.pi*(.12 if i%2 else .62)
        u = Vector((math.cos(turn), math.sin(turn), 0.))
        n = Vector((-u.y, u.x, 0.))
        up = Vector((0., 0., 1.))
        for j in range(segments):
            a = 2*math.pi*j/segments
            radial = math.cos(a)*u+math.sin(a)*up
            point = math.cos(a)*u*.017+up*step*(.62*math.sin(a)-i-.5)
            for k in range(sides):
                v = 2*math.pi*k/sides
                verts.append(point+.0068*(math.cos(v)*radial+math.sin(v)*n))
                nxt = (k+1)%sides
                p, q = (i*segments+j)*sides, (i*segments+(j+1)%segments)*sides
                faces.append((p+k, p+nxt, q+nxt, q+k))
    obj.data.clear_geometry()
    obj.data.from_pydata(verts, [], faces)
    obj.data.update()
    obj.rotation_mode = 'XYZ'


def _set(scene, shot, track, deck, w, h):
    mats = {}
    blue, guard, wood = (.038, .144, .41), (.024, .24, .26), (.48, .24, .095)
    iron, rubber = (.054, .065, .075), (.10, .14, .15)

    def part(label, kind, loc, size, color, parent=None, cylinder=False):
        if color not in mats:
            mats[color] = solid_material('摆椅 · '+label, (*color, 1.))
        obj = stage._new_piece(scene, shot, label, kind, loc, size, mats[color], round_edge=cylinder)
        if parent:
            obj.parent = parent
        return obj

    def bar(label, kind, a, b, diameter, color, parent=None):
        a, b = Vector(a), Vector(b)
        obj = part(label, kind, (a+b)*.5, (diameter, diameter, (b-a).length), color, parent, True)
        obj.rotation_euler = (b-a).to_track_quat('Z', 'Y').to_euler()
        return obj

    def chair(x, label):
        # Seat mesh origin shares the FK origin. Contacts are solved in this
        # frame and stay invariant over the entire pendulum arc.
        rear = _BACK+.04
        root = part(label, 'swing_seat', (x, 0., deck), (.78, rear-_LIP, .056), rubber)
        for vertex in root.data.vertices:
            vertex.co += Vector((0., (_LIP+rear)*.5, _SEAT-.028))
        chains = []
        for s in (-1., 1.):
            for y in (_LIP+.035, _BACK-.014):
                bar('座椅立撑', 'seat_stay', (s*.357, y, _SEAT), (s*.357, y, _GUARD), .048, wood, root)
            bar('扶手', 'seat_rail', (s*.36, _FRONT, _GUARD), (s*.36, _BACK, _GUARD), .062, guard, root)
            bar('吊点', 'seat_hinge', (s*.355, _SOCKET, _GUARD), (s*_SIDE, _SOCKET, _GUARD), .078, iron, root)
            chain = part('吊链', 'suspension', (x+s*_SIDE, _SOCKET, deck+_GUARD+_LENGTH),
                         (.01, .01, .01), iron)
            _chain(chain)
            chains.append(chain)
        bar('前护栏', 'front_rail', (-.37, _FRONT, _GUARD), (.37, _FRONT, _GUARD), .073, guard, root)
        bar('靠背', 'back_rail', (-.37, _BACK, _GUARD), (.37, _BACK, _GUARD), .073, guard, root)
        bar('前挡', 'seat_stay', (0., _LIP+.024, _SEAT), (0., _FRONT, _GUARD), .033, wood, root)
        return root, chains

    primary = chair(0., '吊座')
    direction = track['direction'] or 1
    spacing = _SPACING*track['direction']
    if spacing:
        chair(spacing, '空吊座')
    # Ray-cast post bases onto the same ground as the swing. A median
    # tolerates brief occlusions or a pole mistaken for a trouser leg.
    legs = []
    for row in track['anchors']:
        if 'post' not in row:
            continue
        camera, rotation = _lens(track, row, w, h, _base(row, deck))
        px, py = row['post']
        ray = rotation@Vector(((px-w*.5)/track['focal'], (h*.5-py)/track['focal'], -1.))
        if ray.z < -.15:
            point = camera-ray*(camera.z/ray.z)
            if .78 < -direction*point.x < 3. and abs(point.y) < 4.:
                legs.append((point.x, point.y))
    left, rear = (np.median(legs, axis=0) if len(legs) >= 6 else (-direction*1.25, _SOCKET))
    right = spacing+direction*1.24
    top = deck+_GUARD+_LENGTH
    for x in (left, right):
        bar('秋千立柱', 'swing_post', (x, rear, 0.), (x, rear, top), .148, blue)
        if abs(rear-_SOCKET) > .05:
            bar('悬挑梁', 'swing_beam', (x, rear, top), (x, _SOCKET, top), .16, blue)
    bar('悬臂横梁', 'swing_beam', (left, _SOCKET, top), (right, _SOCKET, top), .16, blue)
    part('场地', 'playground', (0., 2., -.021), (50., 48., .052), (.23, .33, .27))
    part('防滑垫', 'play_mat', (spacing*.4, 0., .007), (10., 8.4, .014), (.52, .285, .225), cylinder=True)
    if track.get('fence'):
        for x in range(-12, 13):
            bar('围栏立柱', 'fence', (x, 6., 0.), (x, 6., 1.3), .058, rubber)
        for z in (.3, .84, 1.24):
            bar('围栏', 'fence', (-12., 6., z), (12., 6., z), .05, rubber)
    return primary


def _turn(bone, rotation, frame=None):
    rest = bone.bone.matrix_local.to_quaternion()
    q = rest.inverted()@rotation@rest
    q.make_compatible(bone.rotation_quaternion)
    bone.rotation_quaternion = q
    if frame is not None:
        bone.keyframe_insert('rotation_quaternion', frame=frame, group=bone.name)


def _pose(rig, tips, track):
    """Rebuild the unsupported gait on the original stock rig, retaining head turns."""
    bones = rig.pose.bones
    rig.animation_data_clear()
    rig.rotation_mode = 'QUATERNION'
    rig.rotation_quaternion = Quaternion()
    rig.delta_location = (0., 0., 0.)
    for b in bones:
        b.location = (0., 0., 0.)
        b.scale = (1., 1., 1.)
        b.rotation_mode = 'QUATERNION'
        b.rotation_quaternion = Quaternion()
    for side, sign in [('left', 1), ('right', -1)]:
        up, fore = (bones[side+'_'+name] for name in ('upper_arm', 'forearm'))
        s = up.bone.head_local
        u = fore.bone.head_local-s
        v = tips[side]-fore.bone.head_local
        # The two stock forearm meshes differ slightly. Offset tip centres
        # so the lower sloping faces sit tangent to the 73 mm guard tube.
        clearance = .1225 if side == 'left' else .1246
        target = Vector((sign*.177, _FRONT-.012, _GUARD+clearance))
        axis = target-s
        reach = (axis.length_squared+u.length_squared-v.length_squared)/(2*axis.length)
        axis.normalize()
        pole = Vector((sign*.25, -.15, -1.))
        bend = (pole-axis*pole.dot(axis)).normalized()
        elbow = s+axis*reach+bend*math.sqrt(max(0., u.length_squared-reach*reach))
        a = u.rotation_difference(elbow-s)
        f = v.rotation_difference(target-elbow)
        thigh, shin, foot = (bones[side+'_'+name] for name in ('thigh', 'shin', 'foot'))
        hip_axis = shin.bone.head_local-thigh.bone.head_local
        shin_axis = foot.bone.head_local-shin.bone.head_local
        for anchor in (track['anchors'][0], track['anchors'][-1]):
            _turn(up, a, anchor['frame'])
            _turn(fore, a.inverted()@f, anchor['frame'])
        for anchor in track['anchors']:
            frame = anchor['frame']
            rise = max(0., -sign*anchor['leg'])
            leg = hip_axis.rotation_difference(Vector((sign*.095, -1., .023+rise*.55)))
            lower = shin_axis.rotation_difference(Vector((-sign*.074, .055+rise*.66, -1.)))
            _turn(thigh, leg, frame)
            _turn(shin, leg.inverted()@lower, frame)
            _turn(foot, lower.inverted(), frame)
    for anchor in track['anchors']:
        yaw, nod = map(math.radians, anchor['head'])
        rot = Quaternion((0., 0., 1.), yaw)@Quaternion((1., 0., 0.), nod)
        _turn(bones['head'], rot, anchor['frame'])


def _lens(track, row, w, h, base):
    """Frame the measured front rail, shoes and (on a pan) the empty rim."""
    focal = track['focal']
    x, y = row['wrist']
    d = row['depth']
    tx, ty, cropped = row['feet']
    blend = row['pan']
    sign = track['direction'] or 1
    def ray(px, py):
        return Vector(((px-w*.5)/focal, (h*.5-py)/focal, -1.))
    yaw = sign*math.radians(7.)
    pitch = math.radians(29.+6.*cropped)
    roll = sign*math.radians(4.)
    if blend:
        ex, ey, width, slope = row['empty']
        yaw += (-sign*.205-yaw)*blend
        pitch += (.38-pitch)*blend
        roll += (math.atan(slope)*.75-roll)*blend
    rot = (Quaternion((0., 0., 1.), yaw)@Quaternion((1., 0., 0.), math.pi*.5-pitch)
           @Quaternion((0., 0., 1.), roll))
    loc = base+Vector((0., _FRONT, _GUARD+.04))-rot@ray(x, y)*d
    if cropped:
        shoe = base+Vector((0., -.402, .435))
        loc = loc.lerp(shoe-rot@ray(tx, ty)*d, cropped)
    if blend:
        centre = Vector((sign*_SPACING, _SOCKET, .39+_GUARD))
        distance = focal*.76/track['empty_width']
        loc = loc.lerp(centre-rot@ray(ex, ey)*distance, blend)
    return loc, rot


def _base(row, deck):
    y = row['travel']
    return Vector((0., y, deck+_LENGTH-math.sqrt(_LENGTH**2-y**2)))


def _bake(rig, chair, chains, cam, track, deck, w, h):
    cam.animation_data_clear()
    cam.data.animation_data_clear()
    cam.data.type = 'PERSP'
    cam.data.sensor_fit = 'HORIZONTAL'
    cam.data.lens = cam.data.sensor_width*track['focal']/w
    cam.data.shift_x = cam.data.shift_y = 0.
    cam.data.clip_start = .04
    cam.delta_location = (0., 0., 0.)
    cam.delta_rotation_quaternion = Quaternion()
    cam.rotation_mode = 'QUATERNION'
    for row in track['anchors']:
        f = row['frame']
        theta = math.asin(row['travel']/_LENGTH)
        base = _base(row, deck)
        for obj in (chair, rig):
            obj.location = base
            obj.keyframe_insert('location', frame=f)
        for chain in chains:
            chain.rotation_euler.x = theta
            chain.keyframe_insert('rotation_euler', index=0, frame=f)
        cam.location, cam.rotation_quaternion = _lens(track, row, w, h, base)
        cam.keyframe_insert('location', frame=f)
        cam.keyframe_insert('rotation_quaternion', frame=f)
    for obj in (rig, chair, *chains, cam):
        _linear(obj)


def install(scene, shot, actors, cam, w, h, fps):
    from .previs_court_stage import _independent
    from .previs_prop_scene import _locked
    from .previs_characters import simplified_block
    from .previs_scene import _visibility
    track = shot.get('suspended_seat')
    if not track or len(actors) != 1 or len(shot['actors']) != 1 or cam.get('octap_stage_installed'):
        return
    rig, row = actors[0]
    if not simplified_block(rig) or row['actor'] != track['actor'] or row['segment'] != track['segment']:
        return
    sid = str(shot['id'])
    scene.frame_set(shot['first']+1)
    floor, _ = stage._ground(scene, sid)
    if not floor or not _independent(scene, shot, cam, floor, actors, _locked):
        return
    mesh = next((m for m in rig.children if m.type == 'MESH' and m.find_armature() == rig), None)
    tips = _tips(rig, mesh) if mesh else None
    if not tips:
        return
    for o in scene.objects:
        if o != floor and str(o.get('octap_blockout_shot', '')) == sid and o.get('octap_blockout_kind') == 'HULL':
            o.animation_data_clear()
            o.hide_render = o.hide_viewport = True
    deck = .39
    chair, chains = _set(scene, shot, track, deck, w, h)
    _pose(rig, tips, track)
    _bake(rig, chair, chains, cam, track, deck, w, h)
    _visibility([rig], shot['first']+1, shot['end']+1)
    stage._visible(rig, shot['first']+1, shot['end'])
    rig['octap_stage_role'] = 'suspended_seat'
    rig['octap_stage_support'] = 'seated'
    return dict(shot=sid, kind='suspended_seat', changed=True, actor=track['actor'], segment=track['segment'],
                anchors=track['review_frames'], evidence=track['evidence'])
