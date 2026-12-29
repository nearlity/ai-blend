"""Finish standing and walking against a measured ground, preserving limb lengths."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import base_bodies, previs_assembly_motion, previs_deck_contact, previs_floor_contact, previs_source_joints
from .compat import action_curves
from .previs_block_motion import align
from .people_contact_groups import construction_mask, legacy_support_envelope
from .previs_floor_contact import observed_points
from .previs_limb_ground import floor_at, solve_chain
from .previs_sole_guard import _ground_object, _local_quaternions
from .storage import read_json


SIDES = ('left', 'right')
LEGS = tuple(tuple(f'{side}_{joint}' for joint in ('thigh','shin','foot')) for side in SIDES)
BONES = ('hips','head','left_upper_arm','right_upper_arm', *LEGS[0], *LEGS[1])
COCO = (None, 0, 5, 6, 11, 13, 15, 12, 14, 16)
GROUND_TOLERANCE = .003
FOOT_TOLERANCE = .020
ROOT_LIMIT = .65
ROOT_HORIZONTAL_LIMIT = .19


def _angle(chain):
    segments = np.diff(chain, axis=-2)
    upper, lower = segments[...,0,:], segments[...,1,:]
    length = np.linalg.norm(upper, axis=-1) * np.linalg.norm(lower, axis=-1)
    dot = (upper * lower).sum(-1) / np.maximum(1e-9, length)
    return np.where(length > 1e-9, np.degrees(np.arccos(np.clip(dot,-1.,1.))), np.nan)


def _runs(frames, mask):
    values = frames[np.asarray(mask, dtype=bool)]
    if not len(values):
        return []
    return [dict(first=int(run[0]), last=int(run[-1]))
            for run in np.split(values, np.flatnonzero(np.diff(values)>1)+1)]


def _filter(values, fps):
    radius = max(1, int(np.ceil(.125*fps)))
    kernel = np.hanning(2*radius+3)[1:-1]
    kernel /= kernel.sum()
    padded = np.pad(values, (radius,radius), mode='edge')
    return np.convolve(padded, kernel, mode='valid')


def _airborne_frames(foot_gap, root_speed, fps):
    detached = (foot_gap > .07).all(1)
    airborne = detached & (_filter(np.nan_to_num(root_speed), fps) > .68)
    max_apex_frames = max(1, int(np.floor(.25 * fps)))
    moving = np.flatnonzero(airborne)
    for left, right in zip(moving[:-1], moving[1:]):
        if 1 < right - left <= max_apex_frames + 1 and detached[left + 1:right].all():
            # Vertical speed falls toward zero at the apex even while both soles remain clear.
            airborne[left + 1:right] = True
    return airborne


def _smooth_delta(values, present, fps, *, required=False):
    result = np.zeros_like(values)
    fade = max(1, int(np.ceil(.25*fps)))
    bounds = np.flatnonzero(np.diff(np.r_[False,present,False])).reshape(-1,2)
    for first,end in bounds:
        segment = values[first:end]
        if required:
            # Spread a necessary lift across the neighbourhood first so that
            # smoothing cannot bring the original penetration back.
            pad = max(1,int(np.ceil(.125*fps)))
            padded = np.pad(segment,(pad,pad),mode='edge')
            segment = np.lib.stride_tricks.sliding_window_view(padded,2*pad+1).max(1)
        result[first:end] = _filter(segment, fps)
        if not required and len(segment) >= 2 and (first or end < len(values)):
            weight = np.ones(len(segment))
            if first:
                weight = np.minimum(weight, np.minimum(np.arange(1,len(segment)+1)/fade,1.))
            if end < len(values):
                weight = np.minimum(weight, np.minimum(np.arange(len(segment),0,-1)/fade,1.))
            result[first:end] *= weight*weight*(3.-2.*weight)
    return result


def _mesh_samples(rig):
    for mesh in rig.children_recursive:
        if mesh.type != 'MESH' or mesh.find_armature() != rig:
            continue
        probes = [[[],[]] for _ in SIDES]
        for i,(side,short) in enumerate(zip(SIDES,('L','R'))):
            shins = {g.index for g in mesh.vertex_groups if g.name in {f'{side}_shin',f'DEF-shin.{short}'}}
            feet = {g.index for g in mesh.vertex_groups if g.name in
                    {f'{side}_foot',f'{side}_toe',f'DEF-foot.{short}',f'DEF-toe.{short}'}}
            for vertex in mesh.data.vertices:
                shin = sum(link.weight for link in vertex.groups if link.group in shins)
                foot = sum(link.weight for link in vertex.groups if link.group in feet)
                if shin+foot>.49:
                    probes[i][int(foot>shin)].append(vertex.index)
        yield mesh, probes


def _world_skin(context, meshes, floor, *, keep_shell=False):
    graph = context.evaluated_depsgraph_get()
    soles = np.full((2,3),np.nan)
    sole_gaps = np.full(2, np.inf)
    shells = [[[],[]] for _ in SIDES]
    bottom = np.inf
    for mesh, probes in meshes:
        obj = mesh.evaluated_get(graph)
        if obj.hide_render or not len(obj.data.vertices):
            continue
        coords = np.empty(3*len(obj.data.vertices),np.float32)
        obj.data.vertices.foreach_get('co',coords)
        matrix = np.asarray(obj.matrix_world)
        world = coords.reshape(-1,3) @ matrix[:3,:3].T+matrix[:3,3]
        gaps = world[:, 2] - floor.at(world)
        bottom = min(bottom, gaps[np.isfinite(gaps)].min(initial=np.inf))
        for i, parts in enumerate(probes):
            for j, indices in enumerate(parts):
                if indices and max(indices)<len(world):
                    foot = world[indices]
                    if keep_shell:
                        shells[i][j].append(foot)
                    clearances = np.where(np.isfinite(gaps[indices]), gaps[indices], np.inf)
                    closest = clearances.argmin()
                    if clearances[closest] < sole_gaps[i]:
                        soles[i], sole_gaps[i] = foot[closest], clearances[closest]
                    elif not np.isfinite(sole_gaps[i]):
                        point = foot[foot[:, 2].argmin()]
                        if not np.isfinite(soles[i, 2]) or point[2] < soles[i, 2]:
                            soles[i] = point
    return soles, bottom if np.isfinite(bottom) else np.nan, [
        tuple(np.vstack(verts) if verts else np.empty((0, 3)) for verts in parts) for parts in shells]


@dataclass
class Floor:
    height: float
    faces: tuple = ()
    source: str = 'unmeasured'
    surface: tuple = ()

    @property
    def measured(self):
        return bool(self.faces or self.surface) or np.isfinite(self.height)

    def at(self, points):
        local = np.full(len(points),self.height)
        if self.surface:
            tree, top = self.surface
            for i in np.flatnonzero(np.isfinite(points[:, :2]).all(1)):
                contact, _, _, _ = tree.ray_cast((points[i, 0], points[i, 1], top), (0., 0., -1.))
                if contact is not None:
                    local[i] = contact.z
        if self.faces:
            raised = floor_at(points,self.faces)
            local = np.fmax(local, np.where(np.isfinite(raised), raised, np.nan))
        return local


def _native_floor(scene, shot_id):
    """Measure the visible support triangles including applied modifiers."""
    ground = _ground_object(scene, shot_id)
    platforms = [obj for obj in scene.objects if obj.type == 'MESH' and obj != ground
                 and str(obj.get('octap_previs_shot_id', '')) == str(shot_id)
                 and obj.get('octap_stage_support_surface') == 'platform'
                 and not obj.hide_render and not obj.hide_viewport]
    return _surface_of(ground, *platforms)


def _surface_of(ground, *platforms):
    import bpy
    from mathutils.bvhtree import BVHTree

    vertices, triangles = [], []
    for item in (ground, *platforms):
        if item is None:
            continue
        obj = item.evaluated_get(bpy.context.evaluated_depsgraph_get())
        mesh = obj.data
        mesh.calc_loop_triangles()
        start = len(vertices)
        vertices.extend(obj.matrix_world @ vertex.co for vertex in mesh.vertices)
        for triangle in mesh.loop_triangles:
            indices = tuple(start+i for i in triangle.vertices)
            a, b, c = (vertices[i] for i in indices)
            normal = (b - a).cross(c - a)
            if normal.z > .5 * normal.length:
                triangles.append(indices)
    if not triangles:
        return ()
    top = max(vertex.z for vertex in vertices) + 1.
    return BVHTree.FromPolygons(vertices, triangles, all_triangles=True), top


def _floor(scene, shot_id, blockout, actor=None):
    source_people = list(map(str,(actor or {}).get('source_person_ids', ())))
    raised = ()
    if len(source_people)==1:
        raised = tuple(face for (cut,person),faces in previs_deck_contact.confirmed_surfaces(blockout).items()
                       if str(cut)==str(shot_id) and str(person)==source_people[0] for face in faces)
    surface = _native_floor(scene, shot_id)
    if surface:
        return Floor(np.nan, raised, 'evaluated_ground_and_confirmed_support' if raised else 'evaluated_ground_mesh',
                     surface)
    faces = (*previs_floor_contact.ground_faces(blockout,shot_id),*raised)
    if faces:
        return Floor(np.nan,faces,'saved_ground_and_confirmed_support' if raised else 'saved_ground_mesh')
    return Floor(np.nan)


def _pose_bones(rig):
    native = rig.get('octap_rigify_native')
    if not native:
        return [rig.pose.bones.get(name) for name in BONES]
    from .previs_rigify import mapping
    names = mapping(rig)
    return [rig.pose.bones.get(names.get(name,'') or '') for name in BONES]


def _source(shot,actor,data):
    source = previs_source_joints.observations(shot,actor,(data['width'],data['height']),data['fps'])
    raw = np.full((len(source),2),np.nan)
    if actor.get('data'):
        try:
            with np.load(actor['data'],allow_pickle=False) as pose:
                rest = base_bodies.data()['joints'][int(actor.get('kind') == 'BASE_2')] @ base_bodies.MODEL_TO_BODY
                moves = pose['world_rotations']
                indices = pose['indices']
                joints = previs_deck_contact._positions(moves,np.zeros((len(moves),3)),rest)
                valid = (indices>=0)&(indices<len(raw))
                raw[indices[valid]] = _angle(joints[:,((1,4,7),(2,5,8))][valid])
        except (OSError,ValueError,KeyError,IndexError):
            pass
    return source, raw


def _stance_strength(indices, event):
    """Hand the legs back to the standing solver after the loaded thigh leaves."""
    if not event or event.get('transition') not in ('sit','rise'):
        return None
    start,end=event['transition_range']
    if end<=start:
        return None
    phase=(indices-start)/float(end-start)
    if event['transition']=='sit':
        phase=1.-phase
    t=np.clip((phase-.54)/.46,0.,1.)
    return t*t*(3.-2.*t)


def _physical_approach(shot, actor, indices):
    """The contact solve owns the hold; its approach still needs shoe support."""
    who = str(actor['id'])
    editable = np.ones(len(indices), dtype=bool)
    for group in shot.get('contact_groups', ()):
        if who in map(str, group['members']):
            for first, end in group.get('construction_ranges') or group.get('transition_ranges', ()):
                editable &= (indices < first) | (indices >= end)
    return editable


def _alternating_support(gaps, present, hip_speed, fps):
    """Recognise alternating support in the mesh, independently of ankle visibility."""
    valid = present & np.isfinite(gaps).all(axis=1)
    speed = np.nan_to_num(hip_speed)
    # The backward difference is undefined at the cut. Use the first
    # measured interval, without borrowing a sample from another shot.
    if len(speed) > 1 and valid[0] and valid[1]:
        speed[0] = speed[1]
    moving = _filter(speed, fps) > .31
    planted = np.abs(gaps) <= .006
    swings = valid[:, None] & moving[:, None] & planted[:, ::-1] & (gaps > .025)
    if np.min(swings.sum(axis=0)) < max(2, round(.08*fps)):
        return np.zeros(len(gaps), dtype=bool)
    # A cut can start after the maximum lift. Recognise a partial landing
    # only with a descending sole and continuous support on the other side.
    n = min(len(gaps), max(3, round(.12 * fps)))
    for side in range(2):
        other = 1 - side
        for stop in range(2, n):
            if (planted[stop, side] and planted[:stop+1, other].all()
                    and valid[:stop+1].all() and moving[:stop+1].all()
                    and (np.diff(gaps[:stop+1, side]) < 0).all()
                    and (gaps[0, side] - gaps[stop, side]) * fps > .15 * stop):
                swings[:stop, side] = True
                break
    # Only fill short intervals within a witnessed stride. Static holds
    # and frames with neither foot on the ground remain fully checked.
    hits = np.flatnonzero(swings.any(axis=1))
    index = np.arange(len(gaps))
    nearest = np.searchsorted(hits, index)
    distance = np.minimum(abs(index-hits[np.maximum(0,nearest-1)]),
                          abs(index-hits[np.minimum(nearest,len(hits)-1)]))
    return valid & moving & planted.any(axis=1) & (distance <= .38*fps)


def _isolated_support(source, seen, projected, raw, present, data):
    """A brief, still, straight leg cannot establish a hidden swing.

    Require loss of *both* legs on either side and no opposite-leg
    evidence within the run. Do not bridge shot or presence boundaries.
    """
    fps = data['fps']
    witness = observed_points(source, data['width'], data['height'], confidence=.5, margin=0.)
    observed = witness[:, 11:17].reshape(-1, 3, 2).any(1)
    result = np.zeros(len(seen), bool)
    margin = max(2, round(.1*fps))
    for first, end in np.flatnonzero(np.diff(np.r_[False, observed.any(1), False])).reshape(-1, 2):
        if (end-first < 3 or end-first > .5*fps or first < margin or end+margin > len(seen)
                or not present[first-margin:end+margin].all()
                or observed[first-margin:first].any() or observed[end:end+margin].any()):
            continue
        sides = np.flatnonzero(observed[first:end].any(0))
        if len(sides)!=1:
            continue
        side = sides[0]
        run = slice(first,end)
        if (not seen[run,side].all() or not (projected[run,side] < 18.).all()
                or not (raw[run,side] < 50.).all() or not (raw[run,1-side] < 65.).all()):
            continue
        points = source[run,11+side:17:2,:2]
        height = np.median(points[:,2,1]-points[:,0,1])
        if height < max(10., .08*data['height']):
            continue
        span = np.ptp(points, axis=0)
        if (np.max(span[:,0]) < .2*height and np.max(span[:,1]) < .1*height
                and np.linalg.norm(np.diff(points, axis=0), axis=2).max()*fps < 1.5*height):
            result[run] = True
    return result


def _moving_seat(scene, shot, rig):
    """Find a measured suspension in this cut, never infer it from knee flexion alone."""
    if not shot.get('suspended_crop') or rig.get('octap_stage_role') != 'suspended_seat':
        return
    parts = [o for o in scene.objects if o.type == 'MESH' and
             str(o.get('octap_previs_shot_id', '')) == str(shot['id'])]
    seats = [o for o in parts if o.get('octap_stage_part') == 'swing_seat']
    lines = [o for o in parts if o.get('octap_stage_part') == 'suspension']
    if len(seats) == 1 and len(lines) == 2:
        return seats[0], lines


def _on_seat(seat, lines, hip):
    """Confirm both attachments and the actual surface below the hip at this frame."""
    from mathutils import Vector
    if seat.hide_render or any(line.hide_render for line in lines):
        return False
    inv = seat.matrix_world.inverted_safe()
    hit, pos, _, _ = seat.ray_cast(inv @ hip, inv.to_3x3() @ Vector((0., 0., -1.)))
    if not hit or not .045 <= (hip-seat.matrix_world @ pos).length <= .17:
        return False
    ends = [inv @ (line.matrix_world @ Vector((0., 0., -.5))) for line in lines]
    if not np.isfinite(np.asarray(ends)).all() or ends[0].x * ends[1].x >= 0.:
        return False
    for end in ends:
        hit, point, _, _ = seat.closest_point_on_mesh(end)
        if not hit or (end-point).length > .035:
            return False
    return True


def _collect(context,camera,rig,shot,actor,data,blockout,*,source=None,floor=None,external=None):
    from bpy_extras.object_utils import world_to_camera_view
    scene = context.scene
    frames = np.arange(int(shot['first'])+1,int(shot['end'])+1)
    bones = _pose_bones(rig)
    meshes = list(_mesh_samples(rig))
    if not len(frames) or not all(bones) or not meshes:
        return None
    # Hidden sets may still carry the transform from a previous evaluation.
    # Sample the active cut before querying its evaluated support triangles.
    if floor is None and not (frames[0] <= scene.frame_current <= frames[-1]):
        scene.frame_set(int(frames[0]))
    if floor is None and rig.get('octap_derived_portrait_ground') and _ground_object(scene,shot['id']) is None:
        from . import previs_portrait_support
        ground = previs_portrait_support.shared_ground(scene,shot['id'],rig['octap_derived_portrait_ground'])
        surface = _surface_of(ground)
        if surface:
            floor = Floor(np.nan,(), 'evaluated_ground_mesh',surface)
    floor = floor or _floor(scene,shot['id'],blockout,actor)
    source, raw = source if source is not None else _source(shot,actor,data)
    present = np.zeros(len(frames),bool)
    seat = _moving_seat(scene, shot, rig)
    seat_support = np.zeros_like(present)
    joints = np.full((len(frames),len(bones),3),np.nan)
    soles = np.full((len(frames),2,3),np.nan)
    gaps = np.full(len(frames),np.nan)
    camera_centers = np.full((len(frames),3),np.nan)
    leg_rotations = np.zeros((len(frames),6,3,3))
    shells = [None]*len(frames)
    errors = np.full((len(frames),len(bones)),np.nan)
    wh = np.array((data['width'],data['height']))
    visible = observed_points(source,*wh,confidence=.65,margin=0.)
    animation = rig.animation_data
    visibility = None
    if animation and animation.action and not animation.nla_tracks and not animation.drivers:
        visibility = next((curve for curve in action_curves(animation.action,animation.action_slot,
                                                            require_slot=True)
                           if curve.data_path == 'hide_render' and not curve.mute and not curve.modifiers), None)
    for i,frame in enumerate(frames):
        if visibility is not None and visibility.evaluate(float(frame)) >= .5:
            continue
        scene.frame_set(int(frame))
        if rig.hide_render:
            continue
        present[i] = True
        camera_centers[i] = camera.matrix_world.translation
        points = [rig.matrix_world @ bone.head for bone in bones]
        joints[i] = points
        if seat:
            seat_support[i] = _on_seat(*seat, (points[4]+points[7])*.5)
        leg_rotations[i] = [(rig.matrix_world @ bone.matrix).to_3x3().normalized() for bone in bones[4:]]
        soles[i], gaps[i], shells[i] = _world_skin(context,meshes,floor,keep_shell=True)
        for j,src in enumerate(COCO):
            if src is not None and visible[i,src]:
                p = world_to_camera_view(scene,camera,points[j])
                if p.z > 0.:
                    errors[i,j] = np.linalg.norm(np.array((p.x,1.-p.y))*wh-source[i,src,:2])
    legs = joints[:,4:].reshape(-1,2,3,3)
    seen = visible[:,11:17].reshape(-1,3,2).all(1)
    source_legs = source[:,11:17,:2].reshape(-1,3,2,2).transpose(0,2,1,3)
    source_bend = _angle(source_legs)
    evidence_bend = seen & (source_bend>32.) & (raw>26.)
    if rig.get('octap_block_preset') == 'REFERENCE' and not rig.get('octap_custom_character'):
        from . import previs_seated_leg_stability
        evidence_bend = previs_seated_leg_stability.preserve(
            shot, actor, data, present, source, raw, source_bend, seen, evidence_bend)
    angles = _angle(legs)
    upright = (joints[:,1,2]-joints[:,0,2])>.22
    if not floor.measured:
        witnesses = seen & upright[:,None] & ~evidence_bend & (source_bend<25.)
        observed = soles[...,2][witnesses & np.isfinite(soles[...,2])]
        if len(observed)>=max(3,round(.12*data['fps'])):
            floor = Floor(float(np.percentile(observed,30)),source='observed_standing_soles')
            for i in np.flatnonzero(present):
                scene.frame_set(int(frames[i]))
                _,gaps[i],_ = _world_skin(context,meshes,floor)
    floor_z = floor.at(soles.reshape(-1,3)).reshape(-1,2)
    foot_gap = soles[...,2]-floor_z
    rate = data['fps']
    relative = legs[:,:,2,:]-joints[:,None,0,:]
    hip_step = np.linalg.norm(np.diff(joints[:,0,:2],axis=0,prepend=joints[:1,0,:2]),axis=1)*rate
    leg_step = np.linalg.norm(np.diff(relative,axis=0,prepend=relative[:1]),axis=-1).max(1)*rate
    measured_gait = seen.any(1)
    gait = measured_gait & (_filter(np.nan_to_num(hip_step),rate)>.31) & (_filter(np.nan_to_num(leg_step),rate)>.23)
    detail = shot.get('detail_view') or {}
    if detail.get('applied') or camera.get('octap_walk_rate'):
        gait |= _alternating_support(foot_gap, present, hip_step, rate)
    elif (rig.get('octap_block_preset') == 'REFERENCE' and gait.any()
          and not (rig.get('octap_custom_character') or rig.get('octap_walk_support')
                   or shot.get('contact_groups') or shot.get('fixed_support') or shot.get('mobile_support')
                   or actor.get('support') or actor.get('seat_event') or actor.get('seated_profile'))):
        gait &= ~_isolated_support(source, seen, source_bend, raw, present, data)
    lower = np.argmin(np.nan_to_num(foot_gap,nan=np.inf),axis=1)
    support = np.arange(2)[None,:] == lower[:,None]
    support |= (~gait[:,None] & ~evidence_bend)
    root_speed = np.abs(np.diff(joints[:,0,2],prepend=joints[:1,0,2]))*rate
    witnessed_legs = _filter(seen.any(1).astype(float), rate) >= .4
    airborne = _airborne_frames(foot_gap, root_speed, rate) & witnessed_legs
    seated = np.zeros(len(frames),bool)
    if rig.get('octap_seated_contact_id') or rig.get('octap_office_seated_support') or actor.get('seated_profile'):
        thigh = legs[:,:,1,:]-legs[:,:,0,:]
        near_horizontal = np.abs(thigh[...,2]) < .65*np.linalg.norm(thigh,axis=-1)
        seated = (near_horizontal & (angles>35.)).any(1)
    if rig.get('octap_driving_interior_role') == 'driver':
        seated[:] = True
    if external is None:
        from . import previs_support_evidence
        external = previs_support_evidence.evidence(shot, actor, rig, data, source, raw, seen, source_bend, present)
    suspended, lifted = external
    if seat and seat_support.any():
        suspended = suspended | seat_support
        external = suspended, lifted
    free = suspended | lifted
    eligible = present & upright & ~airborne & ~seated & ~free
    support &= eligible[:,None] & ~evidence_bend & np.isfinite(angles) & np.isfinite(foot_gap)
    ground_scope = _physical_approach(shot,actor,frames-shot['first']-1)
    stand=_stance_strength(frames-shot['first']-1,actor.get('seat_event')) if rig.get('octap_sitting_transition') else None
    portrait = None
    evidence = actor.get('continuity_subject') or {}
    if evidence.get('kind') in ('crowd','exchange','edge_torso','over_shoulder') and evidence.get('path') and not actor.get('support'):
        with np.load(evidence['path']) as record:
            portrait = (camera,record['targets'],record['weights'])
    return dict(frames=frames,bones=bones,meshes=meshes,floor=floor,source=(source,raw),portrait=portrait, paired_crop=bool(evidence.get("overlap")),
                present=present,joints=joints,legs=legs,soles=soles,shells=shells,foot_gap=foot_gap,gaps=gaps,
                camera=camera_centers,errors=errors,support=support,gait=gait,angles=angles,leg_rotations=leg_rotations,
                source_bend=source_bend,seen=seen,evidence_bend=evidence_bend,visible_ankles=visible[:,15:17] & present[:,None],
                constructed=construction_mask(shot,actor,frames-shot['first']-1),
                external=external, ground_editable=present & ground_scope & ~free, contact_ground_owned=not ground_scope.all(), stance_strength=stand,
                legacy_ground_weight=legacy_support_envelope(shot,actor,frames-shot['first']-1,rate),
                posture_exempt=present & (seated | airborne | free | ~upright | evidence_bend.all(1)))


def _shoe_gap(shape, chain, shell, floor):
    middle,end = shape
    old_middle,old_end = chain[1:]
    shin_rotation = align(old_end-old_middle,end-middle)
    shin,foot = shell
    skin = np.vstack(((shin-old_end) @ shin_rotation.T+end,foot-old_end+end))
    gaps = skin[:,2]-floor.at(skin)
    return gaps[np.isfinite(gaps)].min(initial=np.inf)


def _ankle_plan(sample):
    legs,soles = sample['legs'],sample['soles']
    hips,ankles = legs[:,:,0,:],legs[:,:,2,:]
    ends = ankles.copy()
    floor = sample['floor']
    heights = floor.at(soles.reshape(-1,3)).reshape(-1,2)
    ends[...,2] += np.where(np.isfinite(heights),heights+.004-soles[...,2],0.)
    cropped = ~sample['seen'] & ~sample['gait'][:,None]
    offset = ends[...,:2]-hips[...,:2]
    diameter = np.linalg.norm(offset,axis=-1)
    fraction = np.minimum(1.,.105/np.maximum(.01,diameter))
    ends[...,:2] = np.where(cropped[...,None],hips[...,:2]+offset*fraction[...,None],ends[...,:2])
    return ends


def _root_plan(sample,data,*,fallback=False):
    floor = sample['floor']
    legs, soles = sample['legs'], sample['soles']
    hips, ankle = legs[:,:,0,:], legs[:,:,2,:]
    lengths = np.linalg.norm(np.diff(legs,axis=2),axis=3)
    gait = sample['gait'][:,None]
    angle = np.where(gait, np.minimum(11.,np.nan_to_num(sample['source'][1],nan=10.)), 8.)
    angle = np.where(sample['seen'] & (sample['source_bend']<15.),np.minimum(8.,angle),angle)
    if fallback:
        angle = np.minimum(angle,8.)
    distance_squared = (lengths**2).sum(2)+2.*lengths.prod(2)*np.cos(np.deg2rad(angle))
    ends = _ankle_plan(sample)
    need = sample['support']
    for i,k in np.argwhere(need):
        end = ends[i,k]
        chain = legs[i,k]
        if not np.isfinite(floor.at(end[None])[0]):
            continue
        # The lowest point of a reference small person is often attached to
        # the shin. Predict its clearance after opening the knee, instead of
        # retaining the old shin-to-sole height under a bent knee.
        lateral = np.linalg.norm(end[:2]-chain[0,:2])
        vertical = np.sqrt(max(0.,distance_squared[i,k]-lateral*lateral))
        for _ in range(3):
            start = chain[0].copy()
            start[2] = end[2]+vertical
            offset = start-chain[0]
            shape = solve_chain(start,chain[1]+offset,chain[2]+offset,end,chain[1]+offset,end[2])
            if shape is None:
                break
            clearance = _shoe_gap(shape,chain,sample['shells'][i][k],floor)
            if not np.isfinite(clearance):
                break
            if abs(clearance-.004)<.0008:
                break
            end[2] += np.clip(.004-clearance,-.14,.14)
    dxdy = np.linalg.norm(ends[...,:2]-hips[...,:2],axis=-1)
    height = ends[...,2]+np.sqrt(np.maximum(0.,distance_squared-dxdy*dxdy))-hips[...,2]
    # Prefer a height inside both legs' useful reach. If an observed step
    # makes the two heights incompatible, retain the current lower foot.
    minimum = np.where(need,height,-np.inf).max(1)
    max_leg_reach = lengths.sum(2)-.0002
    maximum = np.where(need,ends[...,2]+np.sqrt(np.maximum(0.,max_leg_reach**2-dxdy**2))-hips[...,2],np.inf).min(1)
    lowest = np.argmin(np.nan_to_num(soles[...,2],nan=np.inf),axis=1)
    lower_leg = height[np.arange(len(height)),lowest]
    lift = np.where(minimum<=maximum,minimum,np.minimum(maximum,np.where(np.isfinite(lower_leg),lower_leg,minimum)))
    gap = sample['gaps']
    whole = np.where(np.isfinite(gap) & (gap < -GROUND_TOLERANCE),.004-gap,0.)
    lift = np.where(need.any(1),lift,whole)
    bounded = np.clip(lift,-ROOT_LIMIT,ROOT_LIMIT)
    editable = sample['ground_editable']
    lift = _smooth_delta(bounded,editable,data['fps'])
    cropped_stance = editable & need.all(1) & ~sample['seen'].any(1) & ~sample['gait']
    # Let both hidden legs reach the floor without a long squat when their
    # old hips were already moving vertically. Keep the transition eased.
    feasible = cropped_stance & np.isfinite(minimum) & np.isfinite(maximum) & (minimum <= maximum)
    settled_walk = (editable & sample['gait'] & (need.sum(1)==1)
                    & (need & sample['seen'] & (sample['source_bend'] < 22.)
                       & (sample['foot_gap'] < -GROUND_TOLERANCE)).any(1))
    feasible |= settled_walk & np.isfinite(minimum) & np.isfinite(maximum) & (minimum <= maximum)
    lift[feasible] = np.clip(lift[feasible], minimum[feasible], maximum[feasible])
    if sample.get('crowd_ground') is not None:
        from . import previs_crowd_ground
        previs_crowd_ground.bound_descent(lift, sample['crowd_ground'], ROOT_LIMIT, data['fps'])
    xy = np.zeros((len(lift), 2))
    if fallback and not sample['contact_ground_owned'] and not sample.get('paired_crop'):
        # A bounded second stance can find a usable point on a slope in an
        # independent shot. Contact approaches retain their world XY path.
        hip, head = sample['joints'][:, 0], sample['joints'][:, 1]
        ray = .25 * hip + .75 * head - sample['camera']
        xy = np.divide(ray[:, :2] * lift[:, None], ray[:, 2:3], out=xy,
                       where=np.isfinite(ray[:, 2:3]) & (np.abs(ray[:, 2:3]) > .15))
        xy *= np.minimum(1., ROOT_HORIZONTAL_LIMIT / np.maximum(.01, np.linalg.norm(xy, axis=1)))[:, None]
        movable = sample['present'] & ~sample['constructed']
        xy = np.column_stack([_smooth_delta(v, movable, data['fps']) for v in xy.T])
        movable_foot = ~sample['seen'] & ~sample['gait'][:, None]
        ends[..., :2] += np.where(movable_foot[..., None], xy[:, None, :], 0.)
    return np.column_stack((xy,lift)),ends


def _fit_ankle(hip,chain,goal,pole,shell,floor,*,hidden_stance=False,straight_source=False,forward=None):
    middle,old_end = chain[1:]
    offset = hip-chain[0]
    target = goal.copy()
    lengths = np.linalg.norm(np.diff(chain,axis=0),axis=1)
    limit = lengths.sum()-.0002
    desired = (lengths**2).sum()+2.*lengths.prod()*np.cos(np.deg2rad(7.5))
    best = None
    error = np.inf
    for _ in range(6):
        lateral = target[:2]-hip[:2]
        span = np.linalg.norm(lateral)
        vertical_squared = (target[2]-hip[2])**2
        step = np.sqrt(max(0.,limit**2-vertical_squared))
        if hidden_stance:
            # The off-screen shoe can use a natural stance-width adjustment
            # to keep the prescribed knee angle at the measured floor.
            natural = min(.30,np.sqrt(max(0.,desired-vertical_squared)))
            direction = lateral if span>.03 else forward[:2].copy()
            direction /= max(1e-8,np.linalg.norm(direction))
            target[:2] = hip[:2]+direction*natural
            pole = (target+hip)*.5+forward*.25
        elif span>step and span-step<.10:
            target[:2] = hip[:2]+lateral*step/span
        elif straight_source and span>.025:
            natural = np.sqrt(max(0.,desired-vertical_squared))
            correction = np.clip(natural-span,0.,.042)
            target[:2] = hip[:2]+lateral*((span+correction)/span)
        shape = solve_chain(hip,middle+offset,old_end+offset,target,pole,target[2])
        if shape is None:
            return best
        gap = _shoe_gap(shape,chain,shell,floor)
        if not np.isfinite(gap):
            return shape
        correction = .004-gap
        if abs(correction)<error:
            best,error = shape,abs(correction)
        if abs(correction)<.0008:
            return shape
        target[2] += np.clip(correction,-.12,.12)
    return best


def _fit_swing(hip, chain, delta, shell, floor, *, keep_height=True):
    """Keep a swinging shoe's original trajectory, lifting it only to clear the floor."""
    middle, ankle = chain[1:]
    baseline = (middle, ankle) if keep_height else (middle+delta, ankle+delta)
    goal = baseline[1].copy()
    old_gap = _shoe_gap(baseline, chain, shell, floor)
    if not np.isfinite(old_gap):
        return None
    minimum = max(.004, old_gap)
    goal[2] += max(0., minimum-old_gap)
    result = None
    for _ in range(3):
        solved = solve_chain(hip, middle+delta, ankle+delta, goal, middle+delta, goal[2])
        if solved is None:
            break
        result = solved
        clearance = _shoe_gap(solved, chain, shell, floor)
        if not np.isfinite(clearance) or clearance >= minimum-.001:
            break
        goal[2] += min(.08, minimum-clearance)
    return result


def _insert(rig, keys, *, write_root=True):
    for frame,delta,values in keys:
        if write_root:
            rig.delta_location = delta
            rig.keyframe_insert('delta_location', frame=frame, group='地面接触')
        for bone, quaternion in values:
            bone.rotation_quaternion = quaternion
            bone.keyframe_insert('rotation_quaternion',frame=frame,group=bone.name)
    paths = {bone.path_from_id('rotation_quaternion') for _,_,values in keys for bone,_ in values}
    frames = {frame for frame,_,_ in keys}
    anim = rig.animation_data
    for curve in action_curves(anim.action,anim.action_slot):
        if (write_root and curve.data_path == 'delta_location') or curve.data_path in paths:
            for point in curve.keyframe_points:
                if point.co.x in frames:
                    point.interpolation = 'LINEAR'



def _continuous_contact(scene, rig, sample, data, delta, ends):
    """Extend the ground correction into a short approach to confirmed support."""
    from mathutils import Vector

    present = np.flatnonzero(sample['present'])
    runs = [present[part] for part in previs_assembly_motion.contiguous(present)]
    support = sample['support']
    strength = support.astype(float)
    forward = np.zeros_like(delta)
    pelvis = sample['bones'][0]
    anchor = pelvis.bone.matrix_local.to_3x3().inverted() @ Vector((0., -1., 0.))
    for i in present:
        scene.frame_set(int(sample['frames'][i]))
        forward[i] = rig.matrix_world.to_3x3() @ pelvis.matrix.to_3x3() @ anchor
    positions = sample['legs'][:, :, 0, :2] + delta[:, None, :2]
    direction = np.nan_to_num(ends[..., :2] - positions)
    radius = max(1, int(np.ceil(.125 * data['fps'])))
    for run in runs:
        forward[run] = previs_assembly_motion.lowpass(forward[run], radius)
        direction[run] = previs_assembly_motion.lowpass(direction[run], radius)
        for side in range(support.shape[1]):
            hits = np.flatnonzero(support[run, side])
            if not len(hits):
                continue
            nearest = np.searchsorted(hits, np.arange(len(run)))
            distance = np.minimum(abs(np.arange(len(run)) - hits[np.minimum(nearest, len(hits) - 1)]),
                                  abs(np.arange(len(run)) - hits[np.maximum(nearest - 1, 0)]))
            amount = np.clip(1. - distance / (radius + 1), 0., 1.)
            strength[run, side] = amount * amount * (3. - 2. * amount)
    original = sample['source'][0]
    ankles = observed_points(original, data['width'], data['height'], confidence=.5, margin=0.)[:, 15:17]
    hidden_stance = ~ankles.any(1) & support.all(1) & ~sample['gait']
    lengths = np.linalg.norm(direction, axis=2, keepdims=True)
    lateral = np.divide(direction, lengths, out=np.zeros_like(direction), where=lengths > .03)
    return strength, forward / np.linalg.norm(forward, axis=1, keepdims=True).clip(1.e-8), lateral, hidden_stance


def _crop_lift_fraction(before, after, target, height):
    """Limit added head drift when only an inferred floor supports a cropped body."""
    shift = np.asarray(after)-before
    distance = np.linalg.norm(shift)
    if distance<1.e-6:
        return 1.
    # Measure against the current head as well as the source. Do not restrict
    # a correction that is already returning a displaced face towards its mark.
    prior = np.linalg.norm(before-target)
    limit = max(.06*height, prior+.02*height)
    if np.linalg.norm(after-target)<=limit:
        return 1.
    low,high = 0.,1.
    for _ in range(10):
        fraction = .5*(low+high)
        if np.linalg.norm(before+fraction*shift-target)<=limit:
            low = fraction
        else:
            high = fraction
    return low


def _occluded_swing(sample, fps):
    """Bridge a hidden raised ankle only between witnessed single-support spans."""
    support = sample['support']
    lifted = np.zeros_like(support)
    gaps, src = sample['foot_gap'], sample['source'][0]
    valid = sample['ground_editable'] & ~sample['posture_exempt'] & ~sample['constructed']
    valid &= np.isfinite(gaps).all(1)
    for side in (0, 1):
        planted = 1-side
        # The stock pose must visibly rise in the source and stay well clear
        # of the measured surface, even through a gap in two-leg visibility.
        leg = src[:, 15+planted, 1] - src[:, 11+planted, 1]
        height = src[:, 15+planted, 1] - src[:, 15+side, 1]
        seen = sample['visible_ankles'].all(1) & sample['seen'][:,planted]
        raised = seen & (leg > 0.) & (height > .32*leg)
        if raised.sum() < max(2, round(.06*fps)):
            continue
        high = valid & support[:,planted] & (abs(gaps[:,planted]) < .12) & (gaps[:,side] > .20)
        high &= ~seen | raised
        indices = np.flatnonzero(high)
        for run in np.split(indices, np.flatnonzero(np.diff(indices)>1)+1):
            if len(run) < .24*fps or raised[run].sum() < max(2, round(.06*fps)):
                continue
            anchors = run[sample['gait'][run] & ~support[run,side] & sample['seen'][run,planted]]
            for left, right in zip(anchors, anchors[1:]):
                if 1 < right-left <= .5*fps:
                    hidden = np.arange(left+1,right)
                    lifted[hidden,side] = ~sample['visible_ankles'][hidden,side]
    return lifted


def _propose(context,rig,sample,data,*,fallback=False,stabilize=False):
    from mathutils import Vector
    # A temporary solve plan only. Keep the original samples and all
    # acceptance measurements intact when comparing the candidate.
    free = _occluded_swing(sample, data['fps'])
    if free.any():
        sample = dict(sample, support=sample['support'] & ~free, gait=sample['gait'] | free.any(1))
    delta, ends = _root_plan(sample,data,fallback=fallback)
    scene = context.scene
    keys = []
    strength = sample['support']
    if stabilize:
        strength, heading, laterals, hidden = _continuous_contact(scene, rig, sample, data, delta, ends)
    editable = sample['ground_editable']
    standing=sample.get('stance_strength')
    if standing is not None:
        # Preserve the exposure-specific seated knee. Ease both the pelvis
        # correction and the IK target instead of instantly extending the leg.
        strength=strength*standing[:,None]
        delta=delta*standing[:,None]
    foot_gap = sample['foot_gap']
    same_level = (np.ptp(np.where(np.isfinite(foot_gap), foot_gap, 0.), axis=1) < .015)
    stable_stance = (editable & ~sample['gait'] & sample['support'].all(1)
                     & (sample['angles'] <= 10.).all(1) & np.isfinite(foot_gap).all(1) & same_level)
    straight_contact = stable_stance & ((sample['gaps'] < -GROUND_TOLERANCE) | (foot_gap > FOOT_TOLERANCE).all(1))
    if standing is not None:
        straight_contact &= standing>=1.
    delta[straight_contact] = 0.
    delta[straight_contact, 2] = np.clip(.004-sample['gaps'][straight_contact], -.22, .22)
    for i in np.flatnonzero(editable):
        if not (strength[i].any() or np.any(np.abs(delta[i])>1e-6)):
            continue
        frame = int(sample['frames'][i])
        scene.frame_set(frame)
        if (sample.get('portrait') is not None and not sample['visible_ankles'][i].any()
                and not sample['seen'][i].any() and not sample['gait'][i]):
            from bpy_extras.object_utils import world_to_camera_view
            camera,targets,weights = sample['portrait']
            if weights[i]>0:
                def screen(point):
                    p = world_to_camera_view(scene,camera,Vector(point))
                    return np.array([p.x*data['width'],(1-p.y)*data['height']])
                head = sample['joints'][i,1]
                fraction = _crop_lift_fraction(screen(head),screen(head+delta[i]),targets[i,:2],data['height'])
                delta[i] *= 1.-weights[i]*(1.-fraction)
        parent = (rig.parent.matrix_world @ rig.matrix_parent_inverse).to_3x3() if rig.parent else None
        local = parent.inverted_safe() @ Vector(delta[i]) if parent else Vector(delta[i])
        root = rig.delta_location.copy()+local
        values = []
        if straight_contact[i]:
            keys.append((frame, root, values))
            continue
        for k, amount in enumerate(strength[i]):
            chain = sample['legs'][i,k]
            start, middle, old_end = chain
            hip = start+delta[i]
            bones = sample['bones'][4+3*k:7+3*k]
            swinging = sample['gait'][i] and not sample['support'][i,k] and not sample['posture_exempt'][i]
            if swinging:
                if abs(delta[i,2]) > .003 or foot_gap[i,k] < -GROUND_TOLERANCE:
                    goal = _fit_swing(hip,chain,delta[i],sample['shells'][i][k],sample['floor'])
                    if goal is not None:
                        angle = _angle(np.vstack((hip, *goal)))
                        old_angle = sample['angles'][i,k]
                        unbent_source = sample['seen'][i,k] and sample['source_bend'][i,k] < 22.
                        if unbent_source and angle > max(24., old_angle+12.):
                            goal = _fit_swing(hip,chain,delta[i],sample['shells'][i][k],sample['floor'],keep_height=False)
                        if goal is not None:
                            new_middle, new_end = goal
                            rotation = align(middle-start,new_middle-hip), align(old_end-middle,new_end-new_middle)
                            values.extend(zip(bones,_local_quaternions(rig,bones,rotation)))
                continue
            if not amount:
                continue
            end = ends[i,k].copy()
            # Keep the original sole world position during support. A nearly
            # straight leg needs a stable forward bend plane.
            armature = rig.matrix_world.to_3x3()
            pelvis = sample['bones'][0]
            forward = np.array(armature @ pelvis.matrix.to_3x3()
                               @ pelvis.bone.matrix_local.to_3x3().inverted()
                               @ Vector((0.,-1.,0.)))
            hidden_stance = not sample['seen'][i,k] and not sample['gait'][i]
            straight_source = sample['seen'][i,k] and sample['source_bend'][i,k]<15.
            pole = middle + delta[i] + forward * .07
            if stabilize:
                forward = heading[i]
                if hidden[i] and np.linalg.norm(laterals[i, k]) > .5:
                    span = max(.055, np.linalg.norm(end[:2] - hip[:2]))
                    end[:2] = hip[:2] + laterals[i, k] * span
                pole = .5 * (hip + end) + forward * .25
            if amount < 1.:
                # Ease only the added correction as a foot enters or leaves
                # support. Keep every witnessed support frame fully solved.
                translated_middle, translated_end = middle + delta[i], old_end + delta[i]
                end = translated_end + amount * (end - translated_end)
                pole = translated_middle + amount * (pole - translated_middle)
                goal = solve_chain(hip, translated_middle, translated_end, end, pole,
                                   min(translated_end[2], end[2]))
                if (standing is not None and rig.get('octap_seat_fixed_feet')
                        and sample['visible_ankles'][i,k]):
                    from . import previs_seat_view
                    goal = previs_seat_view.keep_support(
                        hip,chain,pole,goal,sample['shells'][i][k],sample['floor'],solve_chain,_shoe_gap)
            else:
                goal = _fit_ankle(hip,sample['legs'][i,k],end,pole,sample['shells'][i][k],sample['floor'],
                                  hidden_stance=hidden_stance,straight_source=straight_source,forward=forward)
            if goal is None:
                continue
            new_middle,new_end = goal
            rotation = align(middle-start,new_middle-hip),align(old_end-middle,new_end-new_middle)
            values.extend(zip(bones,_local_quaternions(rig,bones,rotation)))
        keys.append((frame,root,values))
    return keys


def _smooth_leg_plan(context,rig,sample,data,keys):
    from mathutils import Quaternion, Vector
    if not keys:
        return []
    frames = sample['frames']
    rate = data['fps']
    scene = context.scene
    row_for_frame = {int(frame): i for i,frame in enumerate(frames)}
    by_frame = {frame:(delta,values) for frame,delta,values in keys}
    names = [bone.name for bone in sample['bones'][4:]]
    bones = [rig.pose.bones[name] for name in names]
    vectors = np.zeros((len(frames),len(bones),3))
    originals = {}
    delta = np.zeros((len(frames),3))
    for i in np.flatnonzero(sample['present']):
        frame = int(frames[i])
        scene.frame_set(frame)
        start = rig.delta_location.copy()
        values = {bone.name:bone.rotation_quaternion.copy() for bone in bones}
        originals[frame] = (start,values)
        if frame in by_frame:
            root,targets = by_frame[frame]
            delta[i] = root-start
            for bone,target in targets:
                correction = values[bone.name].rotation_difference(target)
                if correction.w<0:
                    correction.negate()
                vectors[i,names.index(bone.name)] = correction.to_exponential_map()
    for part in range(len(bones)):
        for axis in range(3):
            v = vectors[:, part, axis]
            v[:] = _smooth_delta(v, sample['present'], rate)
    result = []
    touched = np.linalg.norm(vectors,axis=2)>1.e-8
    nearby = np.logical_or.reduce((touched,np.vstack((touched[:1],touched[:-1])),
                                  np.vstack((touched[1:],touched[-1:]))))
    root_changed = np.any(np.abs(delta)>1.e-8,axis=1)
    root_nearby = root_changed | np.r_[False,root_changed[:-1]] | np.r_[root_changed[1:],False]
    for frame,(root,rotations) in originals.items():
        i = row_for_frame[frame]
        if not (root_nearby[i] or nearby[i].any()):
            continue
        values = [(bone,rotations[bone.name] @ Quaternion(Vector(vectors[i,k])))
                  for k,bone in enumerate(bones) if nearby[i,k]]
        result.append((frame,root+Vector(delta[i]),values))
    return result


def _fill_ground(context,rig,sample,data):
    from mathutils import Vector
    gap = sample['gaps']
    editable = sample['ground_editable']
    need = np.where(editable & np.isfinite(gap) & (gap < -GROUND_TOLERANCE),.0035-gap,0.)
    lift = np.minimum(_smooth_delta(need,editable,data['fps'],required=True),.22)
    lift = np.maximum(lift, need)
    stand = sample['support'] & ~sample['gait'][:,None]
    feet_min = np.where(stand,sample['foot_gap'],np.inf).min(1)
    feet_max = np.where(stand,sample['foot_gap'],-np.inf).max(1)
    room = np.minimum(feet_min+.002,gap+.002)
    settle = editable & stand.any(1) & np.isfinite(room) & (room>0.) & (lift<1e-6)
    excess = np.maximum(0.,feet_max-.019)
    drop = np.where(settle & (feet_max>FOOT_TOLERANCE),np.minimum(excess,.035),0.)
    if drop.any():
        allowed = np.where(settle,room,0.)
        lift -= np.minimum(_smooth_delta(drop,editable,data['fps'],required=True),allowed)
    if not np.any(lift):
        return []
    scene = context.scene
    keys = []
    for i in np.flatnonzero(np.abs(lift)>1e-6):
        frame = int(sample['frames'][i])
        scene.frame_set(frame)
        move = Vector((0.,0.,lift[i]))
        if rig.parent:
            move = (rig.parent.matrix_world @ rig.matrix_parent_inverse).to_3x3().inverted_safe() @ move
        keys.append((frame,rig.delta_location.copy()+move,[]))
    _insert(rig,keys)
    return _runs(sample['frames'],np.abs(lift)>1e-6)


def _metrics(sample):
    frames,angles,supported = sample['frames'],sample['angles'],sample['support']
    gait = supported & sample['gait'][:,None]
    stand = supported & ~sample['gait'][:,None]
    ground = sample['gaps']
    foot_gap = sample['foot_gap']
    visible = np.isfinite(sample['errors'])
    knee_failures = []
    for kind, mask, threshold in (('standing',stand,10.),('gait',gait,15.)):
        for side in range(2):
            knee_failures.extend(dict(row, kind=kind, side=SIDES[side])
                                 for row in _runs(frames,mask[:,side]&(angles[:,side]>threshold)))
    ground_failures = [dict(row,reason='penetration') for row in _runs(frames,ground < -GROUND_TOLERANCE)]
    ground_failures += [dict(row,reason='standing_foot_off_floor')
                        for row in _runs(frames,(stand & (foot_gap > FOOT_TOLERANCE)).any(1))]
    suspended, lifted = sample.get('external', ((), ()))
    return dict(suspended_frames=int(np.sum(suspended)), lifted_frames=int(np.sum(lifted)),
                stance_median_deg=float(np.median(angles[stand])) if stand.any() else None,
                gait_median_deg=float(np.median(angles[gait])) if gait.any() else None,
                lowest_gap_mm=float(np.min(ground[np.isfinite(ground)])*1000.) if np.isfinite(ground).any() else None,
                standing_foot_max_gap_mm=float(np.max(foot_gap[stand & np.isfinite(foot_gap)])*1000.)
                if (stand & np.isfinite(foot_gap)).any() else None,
                measured_ground_frames=int(np.isfinite(ground).sum()),
                standing_knee_samples=int(stand.sum()),gait_knee_samples=int(gait.sum()),
                posture_exempt_frames=int(sample['posture_exempt'].sum()),present_frames=int(sample['present'].sum()),
                floor_source=sample['floor'].source,
                floor_z_m=float(sample['floor'].height) if np.isfinite(sample['floor'].height) else None,
                visible_ankle_samples=int(np.count_nonzero(sample['visible_ankles'])),
                source_median_px=float(np.median(sample['errors'][visible])) if visible.any() else None,
                knee_failures=knee_failures,ground_failures=ground_failures)



def _regressed_support(original, previous, candidate):
    fixed = original['support']
    gait = original['gait'][:, None]
    cap = np.where(gait, 15., 10.)
    penetration = (candidate['gaps'] < -GROUND_TOLERANCE) & (previous['gaps'] >= -GROUND_TOLERANCE)
    knee = fixed & (candidate['angles'] > cap) & (previous['angles'] <= cap)
    gap = fixed & ~gait & (candidate['foot_gap'] > FOOT_TOLERANCE) & (previous['foot_gap'] <= FOOT_TOLERANCE)
    return penetration | knee.any(1) | gap.any(1)


def _ground_rank(reference, current):
    """Compare trials on the same evidence and track unsupported measurements."""
    on_ground = np.isfinite(reference['gaps'])
    support = reference['support']
    gait = reference['gait'][:, None]
    stance = support & ~gait
    gap, knees, feet = current['gaps'], current['angles'], current['foot_gap']
    missing = int((on_ground & ~np.isfinite(gap)).sum()) + int((support & ~np.isfinite(knees)).sum())
    missing += int((stance & ~np.isfinite(feet)).sum())
    penetration = np.where(np.isfinite(gap), np.maximum(0., -gap - GROUND_TOLERANCE), 0.)[on_ground]
    knees = np.where(np.isfinite(knees), np.maximum(0., knees - np.where(gait, 15., 10.)), 0.)[support]
    floating = np.where(np.isfinite(feet), np.maximum(0., feet - FOOT_TOLERANCE), 0.)[stance]
    return (missing, int(np.count_nonzero(penetration)), float(penetration.sum()),
            int(np.count_nonzero(knees) + np.count_nonzero(floating)),
            float(knees.sum() / 10. + floating.sum() / FOOT_TOLERANCE))


def _support_windows(reference, previous, candidate):
    """Pick improvements per stance or step without lending a bad step's edits to its neighbours."""
    good = reference['ground_editable'] & ~_regressed_support(reference, previous, candidate)
    fields = ('gaps', 'foot_gap', 'angles', 'support', 'gait')
    support = reference['support'] @ np.array([1, 2])
    phase = np.where(reference['gait'], support, 0)
    splits = np.flatnonzero((phase[1:] != phase[:-1]) | (np.diff(reference['frames']) != 1)) + 1
    chosen = np.zeros_like(good)
    for group in np.split(np.arange(len(phase)), splits):
        viable = group[good[group]]
        for run in np.split(viable, np.flatnonzero(np.diff(viable) > 1) + 1):
            if not len(run):
                continue
            base, old, trial = ({k:s[k][run] for k in fields} for s in (reference, previous, candidate))
            if _ground_rank(base, trial) < _ground_rank(base, old):
                chosen[run] = True
    return chosen


def _added_root_spikes(previous, candidate):
    """Keep source acceleration and prevent a newly introduced one-frame root jump."""
    def excess(sample):
        p = sample['joints'][:, 0]
        delta = np.linalg.norm(np.diff(p, axis=0), axis=1)
        return delta[1:-1] - (delta[:-2]+delta[2:]+.05)
    old, new = excess(previous), excess(candidate)
    jumps = np.flatnonzero(np.isfinite(new) & (new > np.maximum(0., np.nan_to_num(old)) + .001)) + 1
    result = np.zeros(len(previous['frames']), dtype=bool)
    result[jumps] = True
    result[jumps+1] = True
    return result


def _preserves_ground_samples(original, previous, candidate):
    """Check the old support exposures as well as the newly evaluated ground."""
    if (_regressed_support(original, previous, candidate).any()
            or _ground_rank(original, candidate) > _ground_rank(original, previous)):
        return False
    prior, current = _metrics(previous), _metrics(candidate)
    for name, limit, sign in (('lowest_gap_mm', -3., 1), ('standing_foot_max_gap_mm', -20., -1),
                              ('stance_median_deg', -10., -1), ('gait_median_deg', -15., -1)):
        before, after = prior[name], current[name]
        if before is not None and (after is None or sign * after < min(limit, sign * before) - 1.e-6):
            return False
    return True


def _restore_support_spans(scene, rig, sample, use, original, trial, output, rejected, fps):
    """Retain the earlier solution where the eased plan loses ground or knee clearance."""
    frames = sample['frames']
    present = np.flatnonzero(sample['ground_editable'])
    bones = sample['bones'][4:]
    keep = np.ones(len(frames))
    radius = max(1, int(np.ceil(.125 * fps)))
    for part in previs_assembly_motion.contiguous(present):
        run = present[part]
        failed = run[rejected[run]]
        if len(failed):
            closest = np.searchsorted(failed, run)
            distance = np.minimum(abs(run - failed[np.minimum(closest, len(failed) - 1)]),
                                  abs(run - failed[np.maximum(closest - 1, 0)]))
            amount = np.minimum(distance / (radius + 1.), 1.)
            keep[run] = amount * amount * (3. - 2. * amount)
    rewrite = present[keep[present] < 1.]
    use(original)
    previous = {}
    for i in rewrite:
        scene.frame_set(int(frames[i]))
        previous[i] = rig.delta_location.copy(), [bone.rotation_quaternion.copy() for bone in bones]
    use(trial)
    insert = []
    for i in rewrite:
        frame = int(frames[i])
        scene.frame_set(frame)
        root, rot = previous[i]
        insert.append((frame, root.lerp(rig.delta_location, keep[i]),
                       [(bone, pose.slerp(bone.rotation_quaternion, keep[i])) for bone, pose in zip(bones, rot)]))
    use(output)
    _insert(rig, insert)


def _contact_regression(context, cast, data, shot, sample, old_action, new_action, use):
    from . import previs_finish_collision as collision

    cut = str(shot['id'])
    frames = sample['frames'][sample['present']]
    affected = {cut: set(map(int, frames))}
    use(old_action)
    earlier = collision.scan(context, cast, data, frames_by_shot=affected)
    use(new_action)
    later = collision.scan(context, cast, data, frames_by_shot=affected)
    prior = collision._contacts_at(earlier, affected)
    current = collision._contacts_at(later, affected)
    failures = [key[2] for key, distance in current.items() if key not in prior or distance > prior[key] + .001]
    failures.extend(key[1] for key in collision._missing_at(later, affected) - collision._missing_at(earlier, affected))
    return np.isin(sample['frames'], failures)


def _leg_shake(sample, rapid=None):
    valid = sample['present']
    angles, _ = previs_assembly_motion.jitter(sample['leg_rotations'][valid],sample['joints'][valid,0],
                                               sample['frames'][valid], None if rapid is None else rapid[valid])
    return angles



class _GroundActionTrials:
    """Isolate trial keys from unkeyed object and pose values."""

    def __init__(self, scene, rig, bones):
        self.scene = scene
        self.rig = rig
        self.animation = rig.animation_data
        self.original = self.animation.action
        self.slot = self.animation.action_slot
        self.slot_index = next((i for i, slot in enumerate(self.original.slots) if slot == self.slot), None)
        self.root_delta = rig.delta_location.copy()
        self.bone_rotations = [(bone, bone.rotation_quaternion.copy()) for bone in bones]
        self.copies = set()
        self.selected = None
        self.rollback = None

    def __enter__(self):
        return self

    def bind(self, action):
        self.animation.action = action
        if action == self.original:
            slot = self.slot
        elif self.slot_index is not None:
            slot = action.slots[self.slot_index]
        else:
            slot = None
        if self.animation.action_slot != slot:
            self.animation.action_slot = slot
        # Rebinding an action does not reset a property that the action never
        # keys. Restore the take's independent defaults before evaluation.
        self.rig.delta_location = self.root_delta
        for bone, rotation in self.bone_rotations:
            bone.rotation_quaternion = rotation

    def copy(self, action):
        candidate = action.copy()
        candidate.use_fake_user = False
        self.copies.add(candidate)
        return candidate

    def remove(self, action):
        import bpy

        if action in self.copies and not action.users:
            self.copies.remove(action)
            bpy.data.actions.remove(action)

    def discard(self, action):
        self.bind(self.original)
        self.remove(action)

    def retain(self, action):
        self.rollback = action

    def commit(self, action):
        self.selected = action

    def __exit__(self, exc_type, exc, traceback):
        import bpy

        chosen = self.selected if exc_type is None else None
        self.bind(chosen or self.original)
        if chosen is not None and self.rollback is not None:
            self.rollback.use_fake_user = True
        for candidate in tuple(self.copies):
            self.remove(candidate)
        if chosen is not None and not self.original.users:
            bpy.data.actions.remove(self.original)
        self.scene.frame_set(self.scene.frame_current, subframe=self.scene.frame_subframe)



def _lost_portrait(before, after, height):
    """Reject a floor estimate that pushes a measured upper body out of its shot."""
    present = before['present']
    n = np.count_nonzero(present)
    if (n<4 or np.sum(before['visible_ankles'].any(1)&present)>.12*n
            or np.sum(before['seen'].any(1)&present)>.05*n):
        return False
    # The same observed COCO landmarks are evaluated against both actions.
    a = before['errors'][:,1:4]
    b = after['errors'][:,1:4]
    seen = present[:,None] & np.isfinite(a)
    reliable = (seen[:,0] | (seen[:,1] & seen[:,2]))
    if reliable.sum()<max(3,.22*n):
        return False
    compare = seen & reliable[:,None]
    old = np.where(compare,a,0).sum(1)/compare.sum(1).clip(min=1)
    new = np.where(compare,np.where(np.isfinite(b),b,height*2),0).sum(1)/compare.sum(1).clip(min=1)
    worse = (new-old > .20*height) & (new>.36*height) & reliable
    if worse.sum()<max(3,.22*reliable.sum()):
        return False
    return bool(np.median((new-old)[reliable])>.10*height or
                np.mean((new-old)[reliable])>.18*height)


def _measured_fall(shot, actor, sample):
    """A falling person's nearest support need not be either foot."""
    region = actor.get('inferred_fall_range')
    event = (shot.get('occlusion_relink') or {}).get('inferred_fall') or {}
    if (not region or not event.get('measured_leg_sweep')
            or region != [event.get('first'), event.get('end')]
            or event.get('actor') != actor.get('id') or not sample['floor'].measured):
        return False
    first, end = region
    launch = event.get('launch_first')
    obs = event.get('pose_frames') or ()
    if (not all(type(i) is int for i in (launch, first, end))
            or not 0 <= launch < first < end <= shot['end']-shot['first']
            or len({f for f in obs if type(f) is int and first <= f < end}) < 3):
        return False
    active = sample['present']
    return (np.array_equal(sample['frames'][active]-shot['first']-1, np.arange(launch,end))
            and np.all(sample['ground_editable'][active])
            and not sample['visible_ankles'][active][first-launch:].any()
            and np.count_nonzero(sample['seen'][active].any(1)) < .20*(first-launch)
            and np.isfinite(sample['gaps'][active]).all())


def _settle_fall(context, camera, rig, shot, actor, data, blockout, before, baseline, details):
    """Keep the measured fold. Settle the actual mesh on the support plane."""
    from mathutils import Vector

    active = before['present']
    gaps = before['gaps'][active]
    lift = .0035-gaps
    if np.min(lift) < -.15:
        return
    if np.max(lift) > .48:
        return
    if not np.any(lift):
        return dict(details,status='unchanged',reason='保留翻滚时的屈膝',**baseline)
    scene = context.scene
    keys = []
    for frame, distance in zip(before['frames'][active],lift):
        scene.frame_set(int(frame))
        move = Vector((0.,0.,float(distance)))
        if rig.parent:
            move = (rig.parent.matrix_world @ rig.matrix_parent_inverse).to_3x3().inverted_safe() @ move
        keys.append((int(frame),rig.delta_location.copy()+move,[]))
    with _GroundActionTrials(scene,rig,before['bones'][4:]) as actions:
        trial = actions.copy(actions.original)
        actions.bind(trial)
        _insert(rig,keys)
        result = _collect(context,camera,rig,shot,actor,data,blockout,
                          source=before['source'],floor=before['floor'],
                        external=before['external'])
        checked = result['gaps'][active]
        if (not np.isfinite(checked).all() or np.min(checked) < -GROUND_TOLERANCE
                or np.any(checked > .006)):
            return
        actions.commit(trial)
        return dict(details,status='adjusted',before=baseline,reason='翻滚时按身体最低点接地',**_metrics(result))



def _measure_actor(context,camera,rig,shot,actor,data,blockout,*,repair,cast=(),assembly_limit=None,assembly_root_limit=None):
    details = dict(shot_id=str(shot['id']),actor=str(actor['id']),rig=rig.name, fallback=[])
    before = _collect(context,camera,rig,shot,actor,data,blockout)
    if before is None or not before['present'].any():
        return dict(details,status='unmeasured',reason='没有完整的可见骨架与已蒙皮网格')
    baseline = _metrics(before)
    if not repair:
        return dict(details,status='measured',**baseline)
    supported = not baseline['knee_failures'] and not baseline['ground_failures']
    if supported and rig.get('octap_block_preset') != 'REFERENCE':
        return dict(details,status='unchanged',**baseline)
    anim = rig.animation_data
    if (not anim or not anim.action or rig.get('octap_custom_character') or rig.get('octap_rigify_native')
            or (rig.parent and rig.parent_type != 'OBJECT')
            or any(bone.rotation_mode!='QUATERNION' for bone in before['bones'][4:])):
        return dict(details,status='unchanged',reason='保留原骨架控制方式',**baseline)
    if not before['ground_editable'].any():
        return dict(details, status='unchanged', reason='保留独立支撑动作', **baseline)
    if supported:
        from . import previs_reclined_portrait
        arms = previs_reclined_portrait.settle(context, camera, rig, shot, actor, data, blockout,
                                               before, cast, arms_only=True)
        if arms is None:
            return dict(details,status='unchanged',**baseline)
        return dict(details,status='adjusted',before=baseline,reason='躺卧近景按原片校正手臂',**_metrics(arms))
    if _measured_fall(shot, actor, before):
        trial = _settle_fall(context,camera,rig,shot,actor,data,blockout,before,baseline,details)
        if trial is not None:
            return trial
    if rig.get('octap_block_preset') == 'REFERENCE':
        from . import previs_reclined_portrait
        reclined = previs_reclined_portrait.settle(context, camera, rig, shot, actor, data, blockout, before, cast)
        if reclined is not None:
            return dict(details, status='adjusted', before=baseline, reason='躺卧近景按整镜支撑', **_metrics(reclined))
        from . import previs_crowd_ground
        before['crowd_ground'] = previs_crowd_ground.context(shot, actor, before, data['fps'])
    candidate = _propose(context,rig,before,data)
    if not candidate:
        return dict(details,status='unchanged',**baseline)
    source_reference = None
    if assembly_limit is not None and assembly_root_limit is not None:
        from . import previs_finish_ground_smoothing
        source_reference = previs_finish_ground_smoothing.capture_reference(context.scene, camera, rig, before, data)
    with _GroundActionTrials(context.scene, rig, before['bones'][4:]) as actions:
        return _repair_actor(context, camera, rig, shot, actor, data, blockout, cast, before,
                             baseline, candidate, details, source_reference, assembly_limit,
                             assembly_root_limit, actions)


def _repair_actor(context, camera, rig, shot, actor, data, blockout, cast, before, baseline, candidate,
                  details, source_reference, assembly_limit, assembly_root_limit, actions):
    original = actions.original
    use, discard = actions.bind, actions.discard
    prior = baseline['source_median_px']

    def sample():
        return _collect(context,camera,rig,shot,actor,data,blockout,source=before['source'],floor=before['floor'],
                        external=before['external'])

    def attempt(keys, *, smooth=False):
        use(original)
        chosen = _smooth_leg_plan(context, rig, before, data, keys) if smooth else keys
        action = actions.copy(original)
        try:
            use(action)
            fixed = set(before['frames'][~before['ground_editable']])
            _insert(rig, [row for row in chosen if row[0] not in fixed])
            return action, sample()
        except Exception:
            discard(action)
            raise

    def isolated_steps(previous_action, previous, trial, measured):
        selected = _support_windows(before, previous, measured)
        if not selected.any():
            return None
        bones = before['bones'][4:]
        for _ in range(2):
            use(trial)
            keys = []
            for frame in before['frames'][selected]:
                context.scene.frame_set(int(frame))
                keys.append((int(frame), rig.delta_location.copy(),
                             [(bone, bone.rotation_quaternion.copy()) for bone in bones]))
            isolated = actions.copy(previous_action)
            use(isolated)
            _insert(rig, keys)
            result = sample()
            invalid = _regressed_support(before, previous, result) | _added_root_spikes(previous, result)
            if not invalid.any() and _ground_rank(before, result) < _ground_rank(before, previous):
                return isolated, result, _runs(before['frames'], selected)
            discard(isolated)
            if not (invalid & selected).any():
                break
            selected &= ~invalid
            if not selected.any():
                break
        return None

    def settle(action, current):
        trial = actions.copy(action)
        use(trial)
        residual = _fill_ground(context, rig, current, data)
        if residual:
            measured = sample()
            if (not _regressed_support(before, current, measured).any()
                    and _ground_rank(before, measured) < _ground_rank(before, current)):
                actions.remove(action)
                return trial, measured, [dict(row, reason='residual_ground_adjustment') for row in residual]
        use(action)
        actions.remove(trial)
        return action, current, []

    first, raw = attempt(candidate)
    first, raw, residual = settle(first, raw)
    used_fallback = False
    if any(_ground_rank(before, raw)):
        use(original)
        fallback = _propose(context, rig, before, data, fallback=True)
        if fallback:
            trial, measured = attempt(fallback)
            trial, measured, trial_residual = settle(trial, measured)
            if (_ground_rank(before, measured) < _ground_rank(before, raw)
                    and not _regressed_support(before, raw, measured).any()):
                discard(first)
                first, raw, residual = trial, measured, trial_residual
                candidate, used_fallback = fallback, True
            else:
                discard(trial)
    if (_ground_rank(before, raw) >= _ground_rank(before, before)
            or _regressed_support(before, before, raw).any() or _added_root_spikes(before, raw).any()):
        isolated = isolated_steps(original, before, first, raw)
        if isolated is None:
            discard(first)
            return dict(details, status='unchanged', reason='未找到保住原有合格支撑的接地调整', **baseline)
        discard(first)
        first, raw, details['support_step_repairs'] = isolated
        use(first)

    # Smooth only a physically viable result, and keep already accepted supports.
    limit = _leg_shake(before) * 1.5 + .1
    excess = np.maximum(0., _leg_shake(raw) - limit).sum()
    if excess > 1.e-6 and 'support_step_repairs' not in details:
        filtered, smoothed = attempt(candidate, smooth=True)
        filtered, smoothed, filtered_residual = settle(filtered, smoothed)
        improved = np.maximum(0., _leg_shake(smoothed) - limit).sum() < excess
        if improved and _preserves_ground_samples(before, raw, smoothed):
            discard(first)
            first, raw, residual = filtered, smoothed, filtered_residual
            details['leg_offset_smoothed'] = True
        else:
            discard(filtered)
    rapid = previs_assembly_motion.source_rapid(np.arange(len(before['frames'])), before['source'][0],
                                                 (data['width'], data['height']), data['fps'])[:, [1, 4, 7, 2, 5, 8]]
    def refine(action, sample_after):
        if assembly_limit is None:
            return action, sample_after
        from . import previs_finish_ground_smoothing

        candidate_limit = np.asarray(assembly_limit, float)
        if candidate_limit.shape != (6,) or not np.isfinite(candidate_limit).all():
            return action, sample_after
        selected, measured, smoothing = previs_finish_ground_smoothing.refine(
            context, cast, camera, rig, shot, actor, data, before, sample_after, action, source_reference,
            actions, sample, rapid, candidate_limit, assembly_root_limit)
        if smoothing is not None:
            actions.retain(action)
            smoothing['rollback_action'] = action.name
            details['source_ground_smoothing'] = smoothing
        return selected, measured

    first, raw = refine(first, raw)
    observed_limit = _leg_shake(before, rapid) * 1.5 + .1
    old_shake = _leg_shake(raw, rapid)
    old_excess = np.maximum(0., old_shake - observed_limit)
    if not {'source_ground_smoothing', 'support_step_repairs'} & details.keys() and np.any(old_excess > .1):
        use(original)
        steady_keys = _propose(context, rig, before, data, fallback=used_fallback, stabilize=True)
        if steady_keys:
            steady, measured = attempt(steady_keys)
            steady, measured, steady_residual = settle(steady, measured)
            misses = _regressed_support(before, raw, measured)
            if misses.any():
                trial = actions.copy(steady)
                _restore_support_spans(context.scene, rig, before, use, first, steady, trial, misses, data['fps'])
                limited = sample()
                if _preserves_ground_samples(before, raw, limited):
                    discard(steady)
                    steady, measured = trial, limited
                    steady_residual += [dict(row, reason='restored_original_support')
                                        for row in _runs(before['frames'], misses)]
                else:
                    discard(trial)
            new_shake = _leg_shake(measured, rapid)
            new_excess = np.maximum(0., new_shake - observed_limit)
            if (new_excess.sum() < old_excess.sum() - .1
                    and np.all(new_excess <= old_excess + 1.e-5)
                    and _preserves_ground_samples(before, raw, measured)):
                contact = _contact_regression(context, cast, data, shot, before, first, steady, use)
                if contact.any():
                    trial = actions.copy(steady)
                    _restore_support_spans(context.scene, rig, before, use, first, steady, trial,
                                           contact, data['fps'])
                    limited = sample()
                    limited_shake = _leg_shake(limited, rapid)
                    excess_after_contact = np.maximum(0., limited_shake - observed_limit)
                    if (_preserves_ground_samples(before, raw, limited)
                            and excess_after_contact.sum() < old_excess.sum() - .1
                            and np.all(excess_after_contact <= old_excess + 1.e-5)
                            and not _contact_regression(context, cast, data, shot, before, first, trial, use).any()):
                        discard(steady)
                        steady, measured, new_shake = trial, limited, limited_shake
                        steady_residual += [dict(row, reason='restored_original_contact')
                                            for row in _runs(before['frames'], contact)]
                        contact = np.zeros_like(contact)
                    else:
                        discard(trial)
                if not contact.any():
                    discard(first)
                    first, raw, residual = steady, measured, steady_residual
                    details['continuous_support'] = dict(before_deg_per_frame=old_shake.tolist(),
                                                         after_deg_per_frame=new_shake.tolist())
                else:
                    discard(steady)
                    details['fallback'] += [dict(row,reason='restored_after_contact')
                                            for row in _runs(before['frames'],contact)]
            else:
                discard(steady)
    if 'continuous_support' in details:
        first, raw = refine(first, raw)
    from . import previs_finish_hinges
    first, raw = previs_finish_hinges.release_swing_knees(
        context, cast, data, shot, rig, before, first, raw, actions, sample, details)
    from . import previs_walk_stance
    first, raw = previs_walk_stance.restore_stance(
        context, cast, data, shot, rig, before, first, raw, actions, sample, details)
    from . import previs_support_reversals
    first, raw = previs_support_reversals.steady(
        context, cast, data, shot, rig, before, first, raw, actions, sample, details, rapid)
    from . import previs_ground_continuity
    first, raw = previs_ground_continuity.stabilize(
        context, cast, data, shot, actor, rig, before, first, raw, actions, sample, details, rapid)
    if (actor.get('continuity_subject') or {}).get('overlap'):
        from . import previs_portrait_overlap
        if previs_portrait_overlap.displaced(before, raw, rig.get('octap_previs_head_width', .215)):
            return dict(details,status='unchanged',reason='保护近身动作原片位置，画外脚底待核对',**baseline)
    if (actor.get('crop_return') or {}).get('centers'):
        from . import previs_returning_crop
        last = previs_returning_crop.folded_release(before,raw,data['height'],data['fps'])
        if last is not None:
            # Blend back to the supported stance. Keep all original measurements
            # and reject any new penetration, root spike or self/partner contact.
            lifted = actions.copy(first)
            prefix = np.arange(len(before['frames']))<=last
            _restore_support_spans(context.scene,rig,before,use,original,first,lifted,prefix,data['fps'])
            check = sample()
            valid = before['present'] & np.isfinite(raw['gaps'])
            limit = np.minimum(-GROUND_TOLERANCE,raw['gaps'][valid])
            if (np.all(check['gaps'][valid]>=limit-1.e-5)
                    and not _added_root_spikes(before,check).any()
                    and not _contact_regression(context,cast,data,shot,before,first,lifted,use).any()):
                discard(first)
                first,raw = lifted,check
                details['fallback'].append(dict(first=int(before['frames'][0]),last=int(before['frames'][last]),
                                                reason='preserved_observed_knee_release'))
            else:
                discard(lifted)
    if _lost_portrait(before, raw, data['height']):
        return dict(details,status='unchanged',reason='保护原机位可见的头肩，画外脚底待核对',**baseline)
    final, shake = _metrics(raw), _leg_shake(raw)
    use(first)
    details['fallback'] += residual
    if prior is not None and final['source_median_px'] is not None:
        details['source_error_delta_px'] = final['source_median_px']-prior
    details['leg_shake_deg_per_frame'] = shake.tolist()
    actions.commit(first)
    return dict(details,status='adjusted',before=baseline,**final)


def _run(context, measured_cast, data, *, repair, assembly_limits=None, assembly_root_limits=None):
    scene = context.scene
    frame, subframe, active_camera = scene.frame_current, scene.frame_subframe, scene.camera
    rows = []
    blockout = read_json(Path(data['blockout']),{}) if data.get('blockout') else {}
    try:
        for camera, rig, shot, actor in measured_cast:
            if rig is None or rig.name not in scene.objects:
                continue
            key = str(shot['id']), str(actor['id'])
            limit = (assembly_limits or {}).get(key)
            root_limit = (assembly_root_limits or {}).get(key)
            rows.append(_measure_actor(context,camera,rig,shot,actor,data,blockout,repair=repair,
                                       cast=measured_cast,assembly_limit=limit,assembly_root_limit=root_limit))
    finally:
        scene.frame_set(frame,subframe=subframe)
        if scene.camera != active_camera:
            scene.camera = active_camera
    return dict(actors=rows)


def finish(context, measured_cast, data, *, assembly_limits=None, assembly_root_limits=None):
    return _run(context,measured_cast,data,repair=True,assembly_limits=assembly_limits,
                assembly_root_limits=assembly_root_limits)


def measure(context, measured_cast, data):
    return _run(context,measured_cast,data,repair=False)

