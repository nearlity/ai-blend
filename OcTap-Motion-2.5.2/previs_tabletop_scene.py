"""Editable geometry and FK solve for measured overhead table inserts."""
import colorsys
import math

from mathutils import Quaternion, Vector

from .compat import solid_material
from . import previs_stage_scene as stage

# Metric scale is estimated from the table's reach envelope. Camera, both
# stock arms and both packs share the same perspective frustum.
_HEIGHT = 1.05
_SPAN = 1.08
_TABLE = .75


def _point(raster, x, y, z):
    w, h = raster
    scale = _SPAN*(1-z/_HEIGHT)/w
    return Vector(((x-w*.5)*scale, (h*.5-y)*scale, _TABLE+z))


def _linear(obj):
    for curve in stage._curves(obj):
        if curve.data_path not in ('hide_viewport', 'hide_render'):
            for k in curve.keyframe_points:
                k.interpolation = 'LINEAR'


def _setup(scene, shot, cam, floor):
    cam.animation_data_clear()
    cam.data.animation_data_clear()
    cam.data.type = 'PERSP'
    cam.data.sensor_fit = 'HORIZONTAL'
    cam.data.lens = cam.data.sensor_width*_HEIGHT/_SPAN
    cam.data.shift_x = cam.data.shift_y = 0.
    cam.data.clip_start = .015
    cam.delta_location = (0., 0., 0.)
    cam.rotation_mode = 'QUATERNION'
    cam.rotation_quaternion = cam.delta_rotation_quaternion = Quaternion()
    cam.location = (0., 0., _TABLE+_HEIGHT)
    cam['octap_stage_pitch'] = 90.
    for o in scene.objects:
        if (o != floor and str(o.get('octap_blockout_shot', '')) == str(shot['id'])
                and o.get('octap_blockout_kind') == 'HULL'):
            o.animation_data_clear()
            o.hide_render = o.hide_viewport = True


def _build(scene, shot, track):
    mats = {}

    def piece(label, kind, loc, size, color, parent=None, yaw=0., round_edge=False):
        if color not in mats:
            mats[color] = solid_material('桌面 · '+label, (*color, 1.))
        obj = stage._new_piece(scene, shot, label, kind, loc, size, mats[color],
                               yaw=yaw, round_edge=round_edge)
        if parent:
            obj.parent = parent
        return obj

    raster = track['raster']
    piece('桌板', 'table', (0., .11, _TABLE-.022), (1.55, .91, .044), (.46, .29, .16))
    dark, paper, ink = (.027, .031, .045), (.85, .81, .7), (.095, .115, .145)
    red, blue, green = (.73, .075, .12), (.075, .40, .75), (.26, .76, .045)
    unit = _SPAN/raster[0]
    if track['device']:
        x, y, a, b, bearing = track['device']
        device = piece('掌上设备', 'device', _point(raster, x, y, .024), (a*unit, b*unit, .048),
                       dark, yaw=math.radians(-bearing))
        bevel = device.modifiers.new('圆角', 'BEVEL')
        bevel.width, bevel.segments = .021, 3
        x, y, w, h, bearing = track['display']
        piece('显示屏', 'device', _point(raster, x, y, .05), (w*unit, h*unit, .004),
              (.22, .52, .75), yaw=math.radians(-bearing))
        for side in (-1, 1):
            piece('设备按键', 'device', (side*a*unit*.37, 0., .028), (.045, .045, .012),
                  ink, device, round_edge=True)

    # A single rigid card. The front object and reverse print never swap
    # meshes or visibility at the turn. Free space around the emblem stays open.
    accent = colorsys.hsv_to_rgb(track['evidence']['accent_hue']/180., .89, .74)
    rim = colorsys.hsv_to_rgb(track['evidence']['rim_hue']/180., .86, .55)
    size = unit*min(v['pack'][2] for v in track['anchors'] if v['pack'])*.94
    card = piece('小包装 · 背板', 'pack', (0., 0., 0.), (size, size*1.5, .006), paper)
    def small(name, x, y, z, a, b, c, color, round_edge=False):
        return piece(name, 'pack', (x*size, y*size, z*size), (a*size, b*size, c*size),
                     color, card, round_edge=round_edge)
    small('包装顶标', 0., .53, .03, .99, .40, .02, accent)
    small('包装色带', -.24, .52, .047, .48, .18, .02, red)
    small('包装内衬', 0., -.17, .03, .92, .95, .016, ink)
    small('底托', 0., -.25, .095, .56, .56, .12, dark, True)
    small('展示件', 0., -.23, .20, .35, .43, .15, accent, True)
    small('展示件顶面', 0., -.16, .29, .31, .27, .05, accent, True)
    for side in (-1, 1):
        small('防护边', side*.47, -.18, .11, .033, 1., .18, paper)
    small('底边', 0., -.67, .1, .98, .053, .18, paper)
    for x, y, color in ((-.21, -.4, green), (.21, -.4, red), (-.21, .39, blue), (.21, .39, ink)):
        small('背印色块', x, y, -.032, .31, .31, .02, color, True)
    small('背印横条', 0., 0., -.029, .79, .12, .014, ink)

    # Open carton, shared pivot at its volume centre. Print is fixed on the
    # exterior of the far wall and comes into view only as the box turns.
    width = track['anchors'][0]['carton'][2]*unit*.76
    depth = track['carton_depth']*unit*.76
    height = width*1.21
    sign = track['side']
    box = piece('外盒 · 盒底', 'carton', (0., 0., 0.), (width, depth, .006), (.39, .33, .26))
    for vert in box.data.vertices:
        vert.co.z -= height*.5
    def large(name, loc, size, color=paper):
        return piece(name, 'carton', loc, size, color, box)
    for side in (-1, 1):
        large('盒侧', (side*width*.5, 0., 0.), (.007, depth, height))
        large('盒壁', (0., side*depth*.5, 0.), (width, .007, height))
        large('侧盖', (side*width*.72, 0., height*.5), (width*.44, depth, .005))
    large('近侧盖', (0., -depth*.84, height*.5), (width, depth*.68, .005))
    large('隔板', (0., 0., 0.), (width, .006, height*.97))
    large('侧隔板', (-sign*width*.32, 0., 0.), (.006, depth, height*.98))
    large('盒沿色带', (-sign*width*.46, 0., height*.5+.003), (.11*width, depth, .006), rim)
    large('外盒印刷面', (0., depth*.5+.005, 0.), (.92*width, .003, .79*height), ink)
    large('外盒标识', (0., depth*.5+.006, -.444*height), (.25*width, .003, .064*height), red)
    for i, color in enumerate((green, red, blue)):
        z = (i-1)*.245*height
        large('印刷色块', ((-.27 if i%2 else .27)*width, depth*.5+.009, z),
              (.26*width, .003, .19*height), color)
        for j in (-1, 0, 1):
            large('印刷条纹', ((.14 if i%2 else -.14)*width, depth*.5+.009, z+j*.054*height),
                  (width*(.43-.08*j), .003, .016*height))
    return card, box, size, height, depth


def _key(obj, frame, pos, angle, pitch):
    obj.location = pos
    obj.rotation_mode = 'XYZ'
    obj.rotation_euler = (math.radians(pitch), 0., -math.radians(angle))
    obj.keyframe_insert('location', frame=frame)
    obj.keyframe_insert('rotation_euler', frame=frame)


def _animate(track, card, box, size, height, depth):
    raster = track['raster']
    last = True
    grips = {}
    placed = track['windows']['placed']
    side = track['side']
    for row in track['anchors']:
        frame, mark = row['frame'], row['pack']
        if bool(mark) != last:
            for part in (card, *card.children):
                part.hide_render = part.hide_viewport = not mark
                part.keyframe_insert('hide_render', frame=frame)
                part.keyframe_insert('hide_viewport', frame=frame)
            last = bool(mark)
        if mark:
            x, y, width, a, pitch = mark
            # The tracked datum is the emblem, not the centre of the card.
            face = min(1., max(0., (105-pitch)/42.))
            pitch_rad = math.radians(pitch)
            lift = _HEIGHT*(1-size*raster[0]/(_SPAN*width))-.27*size*face
            lift = max(.006+size*.75*abs(math.sin(pitch_rad)), min(.53, lift))
            offset = Quaternion((0., 0., 1.), math.radians(-a)) @ Quaternion((1., 0., 0.), pitch_rad)
            origin = _point(raster, x, y, lift+.27*size*face)
            pivot = origin-offset@Vector((0., -.23*size*face, .27*size*face))
            _key(card, frame, pivot, a, pitch)
            # When only the carton-side arm carries the pack, the projected
            # emblem can be far above its actual supporting side rail. Bind
            # the terminal face to that rigid edge until the release.
            if width <= raster[1]*.38 and not any(lo <= frame <= hi for lo, hi in placed):
                edge = pivot+offset@Vector((side*.50*size, -.28*size, .11*size))
                # Clear the tabletop with the lower half of the stock block.
                edge.z = max(edge.z, _TABLE+.077)
                # The source contour leads the rigid card briefly on entry
                # and leaves it on release. Ease out as their separation grows.
                i = 3 if side > 0 else 0
                gap = math.dist(row['arms'][i:i+2], (x, y))/width
                weight = min(1., max(0., (1.44-gap)/.74))
                grips[frame] = edge, row.get('pack_grip', weight*weight*(3.-2.*weight))
        x, y, width, a, tilt = row['carton']
        # Lift through the diagonal, keeping the far corner above the table.
        theta = math.radians(tilt)
        z = height*.5+.004+.242*math.sin(theta)
        centre = _point(raster, x, y, z+.5*(depth*math.sin(theta)+height*math.cos(theta)))
        centre.z = _TABLE+z
        _key(box, frame, centre, a, tilt)
    for obj in (card, box):
        _linear(obj)
    return grips


def _tips(rig, mesh):
    """Actual rigid terminal face centre, including the stock wrist extension."""
    result = {}
    for side in ('left', 'right'):
        name = side+'_forearm'
        group = mesh.vertex_groups.get(name)
        if not group:
            return
        pts = [v.co for v in mesh.data.vertices if any(g.group == group.index and g.weight > .95 for g in v.groups)]
        bone = rig.data.bones[name]
        axis = (bone.tail_local-bone.head_local).normalized()
        span = max(((p-bone.head_local).dot(axis) for p in pts), default=0.)
        tip = [p for p in pts if (p-bone.head_local).dot(axis) > span*.86]
        if len(tip) < 3:
            return
        result[side] = sum(tip, Vector())/len(tip)
    return result


def _arms(rig, tips, track, grips):
    """Rotate only the two original arm chains. Keep shoulders and lengths rigid."""
    rig.animation_data_clear()
    rig.rotation_mode = 'QUATERNION'
    rig.rotation_quaternion = Quaternion((0., 0., 1.), math.pi)
    rig.location = (0., -.426, 0.)
    rig.delta_location = (0., 0., 0.)
    for b in rig.pose.bones:
        b.scale = (1., 1., 1.)
        b.location = (0., 0., 0.)
        b.rotation_mode = 'QUATERNION'
        b.rotation_quaternion = Quaternion()
    stage._visible(rig, track['anchors'][0]['frame'], track['anchors'][-1]['frame'])
    previous = {}
    for row in track['anchors']:
        for side, i, sign in (('left', 0, 1), ('right', 3, -1)):
            upper = rig.pose.bones[side+'_upper_arm']
            fore = rig.pose.bones[side+'_forearm']
            s = upper.bone.head_local
            u = fore.bone.head_local-s
            f = tips[side]-fore.bone.head_local
            p = _point(track['raster'], *row['arms'][i:i+3])
            if -sign == track['side'] and row['frame'] in grips:
                edge, weight = grips[row['frame']]
                p = p.lerp(edge, weight)
            target = rig.rotation_quaternion.inverted() @ (p-rig.location)
            axis = (target-s).normalized()
            dist = max(abs(u.length-f.length)+.001, min(u.length+f.length-.001, (target-s).length))
            reach = (dist*dist+u.length_squared-f.length_squared)/(2*dist)
            pole = Vector((.45*sign, .78, -1.))
            bend = (pole-axis*pole.dot(axis)).normalized()
            elbow = s+axis*reach+bend*math.sqrt(max(0., u.length_squared-reach*reach))
            ua = u.rotation_difference(elbow-s)
            fa = f.rotation_difference(target-elbow)
            for bone, turn in ((upper, ua), (fore, ua.inverted()@fa)):
                rest = bone.bone.matrix_local.to_quaternion()
                q = rest.inverted()@turn@rest
                if bone.name in previous and previous[bone.name].dot(q) < 0:
                    q.negate()
                previous[bone.name] = q
                bone.rotation_quaternion = q
                bone.keyframe_insert('rotation_quaternion', frame=row['frame'])
    _linear(rig)


def install(scene, shot, actors, cam, w, h, fps):
    from .previs_court_stage import _independent
    from .previs_prop_scene import _locked
    from .previs_characters import simplified_block
    from .previs_scene import _visibility
    track = shot.get('tabletop')
    if (not track or not actors or len(actors) != len(shot['actors'])
            or any(not simplified_block(r) for r, _ in actors)
            or cam.get('octap_stage_installed')):
        return
    scene.frame_set(shot['first']+1)
    floor, _ = stage._ground(scene, str(shot['id']))
    if not floor or not _independent(scene, shot, cam, floor, actors, _locked):
        return
    rig = next((r for r, a in actors if a['segment'] == track['segment'] and a['actor'] == track['actor']), None)
    if not rig:
        return
    mesh = next((m for m in rig.children if m.type == 'MESH' and m.find_armature() == rig), None)
    tips = _tips(rig, mesh) if mesh else None
    if not tips:
        return
    _setup(scene, shot, cam, floor)
    grips = _animate(track, *_build(scene, shot, track))
    for other, _ in actors:
        if other != rig:
            stage._visible(other, scene.frame_end+2, scene.frame_end+3)
    _arms(rig, tips, track, grips)
    _visibility([rig], shot['first']+1, shot['end']+1)
    rig['octap_stage_role'] = 'tabletop'
    return dict(shot=str(shot['id']), kind='tabletop', changed=True, actor=track['actor'],
                segment=track['segment'], windows=track['windows'], anchors=track['review_frames'],
                evidence=track['evidence'])
