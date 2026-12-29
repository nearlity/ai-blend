"""Bounded side-view corrections after a witnessed bilateral overhead hold."""
from pathlib import Path
import json
import numpy as np

from . import previs_finish_hinges as hinges
from .previs_folded_roll import _axis_turn, _samples


def _ceiling(roof, rear, frames):
    """Preserve the shared back seam. Lift only the unobserved near edge."""
    if (roof.shape != (4, 3) or rear.shape != (4, 3) or not np.isfinite(roof).all()
            or np.ptp(roof[:, 2]) > .001 or not np.isfinite(rear).all()
            or np.max(np.linalg.norm(roof[[1, 2]]-rear[[3, 2]], axis=1)) > .003):
        return
    axis = roof[1, :2]-roof[0, :2]
    length = np.linalg.norm(axis)
    if length < 1. or np.linalg.norm(roof[2, :2]-roof[3, :2]-axis) > .003:
        return
    normal = axis/length
    height = roof[0, 2]
    rise = .0
    for points, camera, focal, principal in frames:
        if (not np.isfinite(points).all() or not np.isfinite(camera).all()
                or (camera[:2, 3]-roof[0, :2])@normal <= 0.):
            return
        above = points[points[:, 2] > height-.035]
        if not len(above):
            continue
        rays = (above-camera[:3, 3])@camera[:3, :3]
        if (np.any(rays[:, 2] >= -.05)
                or np.any(principal+focal*rays[:, 1]/rays[:, 2] >= 0.)):
            return
        remaining = 1.-((above[:, :2]-roof[0, :2])@normal)/length
        if np.min(remaining) < .33 or np.max(remaining) > 1.:
            return
        rise = max(rise, float(np.max((above[:, 2]-height+.035)/remaining)))
    if .0 < rise < .3*length:
        changed = roof.copy()
        changed[[0, 3], 2] += rise
        return changed


def _roll(axis, points, offset, outward, extent, limit):
    """One constant roll for the take. No direction or length changes."""
    for angle in range(limit+1):
        for sign in (1., -1.):
            degrees = angle*sign
            turn = _axis_turn(axis, np.full(len(axis), np.radians(degrees)))
            rotated = points@turn.swapaxes(-1, -2)+offset
            closest = (rotated*outward[:, None]).sum(-1).min(1)-extent
            if closest.min() >= .002:
                return degrees, turn


def _sleeve(upper, axis):
    """Sample the rigid block past the shoulder joint and at its distal end."""
    distance = (upper*axis[:, None]).sum(-1)
    # Reference shirts attach within one sleeve thickness of the shoulder.
    ring = upper[0, np.argsort(distance[0])[:4]]
    spacing = np.sort(np.linalg.norm(ring[:, None]-ring[None], axis=-1), axis=-1)
    thickness = float(np.median(spacing[:, 2]))
    if not .08 < thickness < .13:
        return
    near = distance < thickness
    if (near.sum(1) != 4).any():
        return
    # Intersections of all corner chords with the section include the
    # boundary and interior points. The support plane needs only the extremes.
    a, b = distance[:, :, None], distance[:, None]
    span = b-a
    t = (thickness-a)/np.where(abs(span) > 1.e-8, span, 1.)
    cross = upper[:, :, None]+t[..., None]*(upper[:, None]-upper[:, :, None])
    section = cross[near[:, :, None] & ~near[:, None]].reshape(len(upper), 16, 3)
    return np.concatenate((section, upper[~near].reshape(len(upper), 4, 3)), axis=1)


def _solve(points, forward, upper, lower, trunk, wrists):
    turns, info = [], []
    for k in (0, 1):
        chain = points[:, k]
        start, middle, end = chain.transpose(1, 0, 2)
        arm = hinges._unit(middle-start)
        low = hinges._unit(end-middle)
        outward = hinges._unit(start-points[:, 1-k, 0])
        if (np.max(arm[:, 2]) > -.62 or np.max(low[:, 2]) > -.36
                or np.min((arm*outward).sum(-1)) <= .07):
            return
        surface = _sleeve(upper[:, k]-start[:, None], arm)
        if surface is None:
            return
        extent = ((trunk-start[:, None])*outward[:, None]).sum(-1).max(1)
        shoulder = _roll(arm, surface, .0, outward, extent, 26)
        forearm = _roll(low, lower[:, k]-middle[:, None], (middle-start)[:, None],
                        outward, extent, 0 if wrists[k] else 45)
        if shoulder is None or forearm is None:
            return
        facing = (shoulder[1]@forward[:, k, :, None])[:, :, 0]
        if hinges.readings(chain, facing, 1.)[1].any():
            return
        turns.append((shoulder[1], forearm[1]))
        info.append((shoulder[0], forearm[0]))
    return turns, info


def _eligible(row, actor, source, height):
    if (row.get('kind') not in ('cropped', 'release') or source is None
            or any(actor.get(k) for k in ('presence', 'support', 'hand_supports', 'schematic',
                                          'seated_profile', 'complete_partial', 'raw_segments'))
            or len(actor.get('source_person_ids', [])) != 1):
        return False
    shoulders = source[:, 5:7]
    elbows = source[:, 7:9]
    wrists = source[:, 9:11]
    standing = ((shoulders[..., 2].min(1) > .52) & (shoulders[..., 1].min(1) > .38*height)
                & (shoulders[:, 0, 0]-shoulders[:, 1, 0] > .19*height))
    lowered = (elbows[..., 2] > .52) & (elbows[..., 1]-shoulders[..., 1] > .1*height)
    if (standing.mean() < .66 or np.min(lowered.mean(0)) < .30
            or np.any((wrists[..., 2] > .45) & (wrists[..., 1] < .8*height))):
        return False
    return True


def _vertices(mesh, graph):
    obj = mesh.evaluated_get(graph)
    vertices = np.empty(len(obj.data.vertices)*3, dtype=np.float32)
    obj.data.vertices.foreach_get('co', vertices)
    mat = np.asarray(obj.matrix_world)
    return vertices.reshape(-1, 3)@mat[:3, :3].T+mat[:3, 3]


def _write(scene, rig, arms, frames, solution):
    from .previs_sole_guard import _local_quaternions
    from .previs_finish_ground import _insert
    rows, previous = [], {}
    for i, frame in enumerate(frames):
        scene.frame_set(int(frame))
        values = []
        for chain, (upper, lower) in zip(arms, solution):
            for bone, quat in zip(chain, _local_quaternions(rig, chain, (upper[i], lower[i]))):
                quat.make_compatible(previous.get(bone.name, bone.rotation_quaternion))
                previous[bone.name] = quat
                values.append((bone, quat))
        rows.append((int(frame), None, values))
    _insert(rig, rows, write_root=False)


def _arm_fit(context, rig, mesh, frames, source, before, cast, data):
    from . import previs_assembly_motion as motion, previs_finish_ground as ground
    from . import previs_finish_collision as collision
    arms = [[rig.pose.bones.get(side+'_'+key) for key in ('upper_arm', 'forearm', 'hand')]
            for side in ('left', 'right')]
    if (not collision._editable(rig) or not rig.animation_data or not rig.animation_data.action
            or not rig.animation_data.action_slot or rig.data.library or rig.data.animation_data
            or rig.mode != 'OBJECT' or any(b.constraints for b in rig.pose.bones)
            or any(not b or b.rotation_mode != 'QUATERNION' or not b.parent for arm in arms for b in arm)):
        return
    mapping = {key:key for key in ('left_thigh', 'right_thigh')}
    basis = [hinges._rest_direction(rig, chain[0], mapping) for chain in arms]
    scene = context.scene
    sample = _samples(scene, rig, arms, frames, basis)
    if sample is None:
        return
    points, forward, rotations = sample
    names = np.array([mesh.vertex_groups[max(v.groups, key=lambda g:g.weight).group].name
                      if v.groups else '' for v in mesh.data.vertices])
    ids = [[np.flatnonzero(names == side+'_'+part) for side in ('left', 'right')]
           for part in ('upper_arm', 'forearm')]
    if any(len(a) != 8 for pair in ids for a in pair):
        return
    trunk = np.isin(names, ['chest', 'upper_chest', 'hips'])
    if trunk.sum() < 8:
        return
    vertices = np.stack(before)
    if vertices.shape[1] != len(names):
        return
    wrists = source[:, 9:11, 2].max(0) > .42
    fit = _solve(points, forward, vertices[:, ids[0]], vertices[:, ids[1]], vertices[:, trunk], wrists)
    if fit is None:
        return
    solution, info = fit
    def shake(rotation):
        return motion.jitter(rotation, points[:, 0, 0], frames)[0]
    with ground._GroundActionTrials(scene, rig, rig.pose.bones) as trial:
        candidate = trial.copy(trial.original)
        trial.bind(candidate)
        _write(scene, rig, arms, frames, solution)
        result = _samples(scene, rig, arms, frames, basis)
        if result is None:
            return
        updated, axes, final = result
        if (not np.isfinite(updated).all() or not np.isfinite(final).all()
                or np.max(np.linalg.norm(updated-points, axis=-1)) > 1.e-5
                or np.any(shake(final) > shake(rotations)+1.e-5)
                or any(hinges.readings(updated[:, k], axes[:, k], 1.)[1].any() for k in (0, 1))):
            return
        key = str(cast[0][2]['id'])
        checked = collision.scan(context, cast, data).get(key)
        if not checked or checked['contacts'] or checked['unmeasured']:
            return
        trial.commit(candidate)
        return info


def _roof_trial(scene, data, key, contacts, samples):
    from .previs_prop_scene import _locked
    if not contacts or not data.get('blockout'):
        return
    try:
        spec = json.loads(Path(data['blockout']).read_text('utf-8-sig'))
    except (ValueError, OSError):
        return
    layout = next((r.get('enclosure') for r in spec.get('reports', ()) if str(r.get('shot_id')) == key), None)
    if (not layout or layout.get('ceiling') != 'implied'
            or layout.get('source') != 'semantic_room_and_masked_depth'
            or set(layout.get('added', [])) != {'室内天花', '室内远墙'}):
        return
    panels = []
    for label in ('室内天花', '室内远墙'):
        ids = [o['id'] for o in spec.get('objects', ()) if str(o.get('shot_id')) == key
               and o.get('kind') == 'HULL' and o.get('name') == label]
        targets = [o for o in scene.objects if o.type == 'MESH' and o.get('octap_blockout_id') in ids]
        if len(targets) != 1:
            return
        obj = targets[0]
        if (_locked(obj) or obj.parent or obj.modifiers or obj.constraints or obj.data.users != 1
                or obj.data.shape_keys or len(obj.data.vertices) != 4 or len(obj.data.polygons) != 1
                or obj.data.library or obj.data.animation_data):
            return
        panels.append(obj)
    roof, rear = panels
    if any(roof.name not in row['objects'] for row in contacts):
        return
    def world(obj):
        return np.array([tuple(obj.matrix_world@v.co) for v in obj.data.vertices])
    initial = world(roof)
    revised = _ceiling(initial, world(rear), samples)
    if revised is None:
        return
    from mathutils import Vector
    inverse = roof.matrix_world.inverted()
    original = [v.co.copy() for v in roof.data.vertices]
    for i in (0, 3):
        roof.data.vertices[i].co = inverse@Vector(revised[i])
    roof.data.update()
    return roof, original, float(revised[0, 2]-initial[0, 2])


def _attempt(context, cast, data, change):
    from . import previs_finish_collision as collision
    from .previs_prop_scene import _locked
    from .previs_source_joints import observations
    scene = context.scene
    key = str(change['shot'])
    rows = [t for t in cast if str(t[2]['id']) == key]
    if len(rows) != 2:
        return
    rows.sort(key=lambda t: str(t[3]['id']) != str(change['actor']))
    (camera, subject, shot, _), (_, rig, _, actor) = rows
    if (any(shot.get(k) for k in ('contact_groups', 'held_props', 'grasp_segments', 'driving_interior'))
            or any(_locked(r) or r.get('octap_block_preset') != 'REFERENCE' or r.get('octap_custom_character')
                   for r in (subject, rig)) or rig.get('octap_fixed_support')
            or not rig.get('octap_measured_closeup_arms') or subject.get('octap_fixed_support') != change['kind']):
        return
    frames = np.arange(shot['first']+1, shot['end']+1)
    source = observations(shot, actor, (data['width'], data['height']), data['fps'])
    if not _eligible(change, actor, source, data['height']) or len(source) != len(frames):
        return
    scan = collision.scan(context, rows, data).get(key)
    if not scan or scan['unmeasured'] or not scan['contacts']:
        return
    ceiling, arms = [], []
    for hit in scan['contacts']:
        if hit['kind'] == 'set' and hit['objects'][0] == subject.name and change['kind'] == 'cropped':
            ceiling.append(hit)
        elif hit['kind'] == 'self' and hit['objects'] == [rig.name]:
            arms.append(hit)
        else:
            return
    meshes = [[o for o in r.children_recursive if o.type == 'MESH' and o.find_armature() == r]
              for r in (subject, rig)]
    if any(len(t) != 1 for t in meshes):
        return
    front, other = meshes[0][0], meshes[1][0]
    samples, before = [], []
    for frame in frames:
        scene.frame_set(int(frame))
        if rig.hide_render or other.hide_render:
            return
        graph = context.evaluated_depsgraph_get()
        rear = _vertices(other, graph)
        before.append(rear)
        if subject.hide_render:
            continue
        fg = _vertices(front, graph)
        camera_world = np.asarray(camera.matrix_world)
        depth = -camera_world[:3, 2]
        if (rear@depth).min()-(fg@depth).max() < .1:
            return
        if ceiling:
            samples.append((fg, camera_world.copy(), camera.data.lens*data['width']/camera.data.sensor_width,
                            data['height']*.5+camera.data.shift_y*data['width']))
    trial = _roof_trial(scene, data, key, ceiling, samples)
    if ceiling and trial is None:
        return
    commit = False
    try:
        if arms:
            info = _arm_fit(context, rig, other, frames, source, before, rows, data)
            if not info:
                return
            change['observer_roll_degrees'] = info
        else:
            check = collision.scan(context, rows, data).get(key)
            if not check or check['contacts'] or check['unmeasured']:
                return
        commit = True
        if trial:
            change['near_edge_rise_m'] = trial[2]
        return True
    finally:
        if trial and not commit:
            obj, coords, _ = trial
            for vertex, value in zip(obj.data.vertices, coords):
                vertex.co = value
            obj.data.update()


def crop_profile(source, shoulders, head, head_radius, waist, box, width, height, focal, depth, fps):
    """Use measured shoulder separation only on a sustained, partial face crop."""
    if source is None or len(source) != len(waist) or len(waist) < .8*fps:
        return
    side = np.sign(box[0]+box[2]-width)
    seen = source[:, 5:7]
    span = seen[:, 0, 0]-seen[:, 1, 0]
    good = ((seen[:, :, 2].min(1) > .60) & (span > .12*width) & (span < .35*width)
            & (seen[:, :, 1].min(1) > .02*height)
            & (seen[:, :, 1].max(1) < .36*height)
            & (abs(seen[:, 0, 1]-seen[:, 1, 1]) < .22*span))
    ears = source[:, 3:5]
    visible = ((ears[..., 2] > .62) & (ears[..., 1] > 0.) & (ears[..., 1] < .13*height)).any(1)
    marks = good & visible
    if (not side or good.sum() < max(.5*fps, .38*len(source))
            or marks.sum() < max(.25*fps, .12*len(source))
            or (source[:, 1:3, 2].max(1) > .55).mean() > .04
            or np.percentile(span[good], 90) > 1.35*np.percentile(span[good], 10)):
        return
    angle = side*(.06+.25*waist/height)
    x = (box[0]+box[2])*.5-side*.135*waist
    def project(offsets, yaw, distance):
        c, s = np.cos(yaw), np.sin(yaw)*(-side)
        a, b, h = np.asarray(offsets).T
        u, v = c*a-s*b, s*a+c*b
        lateral = np.cos(angle[:, None])*u+np.sin(angle[:, None])*h
        vertical = np.cos(angle[:, None])*h-np.sin(angle[:, None])*u
        xx = width*.5+((x[:, None]-width*.5)*distance+focal*lateral)/(distance+v)
        yy = height*.5+((waist[:, None]-height*.5)*distance-focal*vertical)/(distance+v)
        return np.stack([xx, yy], axis=-1), distance+v
    def errors(yaw, distance):
        pose, _ = project(shoulders, yaw, distance)
        gap = np.median(np.abs((pose[:, 0, 0]-pose[:, 1, 0])[good]-span[good]))
        loss = np.median(np.linalg.norm(pose[good]-seen[good, :, :2], axis=-1))
        return gap, loss
    base_gap, base_loss = errors(.83, depth)
    if base_gap < .30*np.median(span[good]):
        return
    choices = []
    for yaw in np.linspace(.83, 1.36, 14):
        for distance in depth*np.linspace(1., 1.10, 9):
            projected, dist = project(head[None], yaw, distance)
            chin = projected[:, 0, 1]+head_radius*focal/dist[0]
            if chin.max() > .095*height or chin[~visible].max(initial=0.) > .035*height:
                continue
            gap, loss = errors(yaw, distance)
            if gap < .32*base_gap and loss < .70*base_loss:
                choices.append((loss+.4*gap, yaw, distance))
    if choices:
        return min(choices)[1:]


def _profile_trial(context, data, cast, change):
    """Re-fit the foreground only if the complete side-view trial is safe."""
    if change.get('kind') != 'cropped':
        return False
    from . import previs_finish_collision as collision, previs_finish_ground as ground
    from . import previs_fixed_support as fixed
    from .previs_source_joints import observations

    actors = [t for t in cast if str(t[2]['id']) == str(change['shot'])
              and str(t[3]['id']) == str(change['actor'])]
    if len(actors) != 1:
        return False
    camera, rig, shot, actor = actors[0]
    if (not collision._editable(rig) or not rig.animation_data or not rig.animation_data.action
            or not rig.animation_data.action_slot or rig.mode != 'OBJECT'
            or not rig.get('octap_previs_head_width') or rig.get('octap_previs_head_center') is None
            or len(shot['actors']) != 2 or any(shot.get(k) for k in ('contact_groups', 'held_props', 'grasp_segments'))):
        return False
    scene = context.scene
    scene.frame_set(shot['first']+1)
    width, height = data['width'], data['height']
    row = shot['fixed_support']
    start = rig.data.bones['hips'].head_local
    shoulders = np.array([tuple(rig.data.bones[side+'_upper_arm'].head_local-start) for side in ('left', 'right')])
    head = np.asarray(rig['octap_previs_head_center'])-np.asarray(start)
    source = observations(shot, actor, (width, height), data['fps'])
    waist = fixed.observe(row['keys'], np.arange(shot['end']-shot['first']))[:, 0]
    focal = camera.data.lens*width/camera.data.sensor_width
    # Use the just-solved foreground depth. A principal-point offset requires
    # an off-axis fit and is left untouched here.
    if abs(camera.data.shift_x)+abs(camera.data.shift_y) > .001:
        return False
    depth = -(camera.matrix_world.inverted()@(rig.matrix_world@rig.pose.bones['hips'].head)).z
    if depth <= 0.:
        return False
    proposal = crop_profile(source, shoulders, head, .5*rig['octap_previs_head_width'],
                            waist, row['box'], width, height, focal, depth, data['fps'])
    if proposal is None:
        return False
    with ground._GroundActionTrials(scene, rig, rig.pose.bones) as trial:
        candidate = trial.copy(trial.original)
        trial.bind(candidate)
        record = dict(change)
        if not fixed._apply(scene, data, shot, row, rig, camera, profile=proposal):
            return False
        if not _attempt(context, cast, data, record):
            return False
        trial.commit(candidate)
        change.update(record, foreground_profile=list(map(float, proposal)))
        return True



def finish(context, data, changes):
    sides = [row for row in changes if row.get('kind') in ('cropped', 'release')]
    if not sides:
        return
    from .previs_acceptance import current_cast
    cast = current_cast(context.scene, data)
    scene = context.scene
    saved = scene.frame_current, scene.frame_subframe
    try:
        for row in sides:
            if not _profile_trial(context, data, cast, row):
                _attempt(context, cast, data, row)
    finally:
        scene.frame_set(saved[0], subframe=saved[1])
